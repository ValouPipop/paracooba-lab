"""
Benchmark automatisé : Solo (1 cœur) vs Paracooba (1, 2, 3, 4, 5 workers)
sur des problèmes SAT de factorisation de 32 bits à 62 bits.

Mesure pour chaque exécution :
  - Temps réel (wall-clock time en secondes)
  - Statut (SAT / UNSAT / TIMEOUT / ERROR)
  - CPU cumulé moyen (%), RAM pic cumulée (Mo), Trafic réseau total (Mo) via `docker stats`
  - Speedup (T_solo / T_p), Efficacité parallèle (%), Gain de temps (%), Surcoût (s)

Exporte :
  - results/benchmark_results.csv  (sauvegardé après chaque test)
  - results/courbes_benchmark.png  (graphiques automatiques + seuil de rentabilité)

Exemples d'utilisation :
  python benchmark_runner.py
  python benchmark_runner.py --bits 32 36 40 44 48 --workers 1 2 3 4 5 --timeout 300
  python benchmark_runner.py --plot-only
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CSV_PATH = os.path.join(RESULTS_DIR, "benchmark_results.csv")
RUNS_CSV_PATH = os.path.join(RESULTS_DIR, "benchmark_runs.csv")
PLOT_PATH = os.path.join(RESULTS_DIR, "courbes_benchmark.png")

DEFAULT_BITS = [32, 36, 40, 44, 48, 52, 56, 60, 62]
DEFAULT_WORKERS = [1, 2, 3, 4, 5]

RUNS_CSV_FIELDS = [
    "run_idx",
    "bits",
    "cnf_file",
    "mode",
    "workers",
    "total_cpus",
    "node_mem_mb",
    "wall_time_s",
    "status",
    "exit_code",
    "avg_cpu_pct",
    "peak_ram_mb",
    "net_io_mb",
]

CSV_FIELDS = [
    "bits",
    "cnf_file",
    "mode",
    "workers",
    "total_cpus",
    "node_mem_mb",
    "runs_ok",
    "runs_total",
    "wall_time_s",
    "min_time_s",
    "max_time_s",
    "status",
    "exit_code",
    "avg_cpu_pct",
    "peak_ram_mb",
    "net_io_mb",
    "speedup",
    "efficiency_pct",
    "gain_pct",
    "overhead_s",
]


def parse_size_to_mb(size_str: str) -> float:
    """Convertit '42.5MiB', '1.2GiB', '512kB', '100B' en Mo."""
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]+)\s*$", size_str)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("b",):
        return val / (1024 * 1024)
    if unit in ("kb", "kib"):
        return val / 1024.0
    if unit in ("mb", "mib"):
        return val
    if unit in ("gb", "gib"):
        return val * 1024.0
    return 0.0


class DockerStatsMonitor:
    """Échantillonne `docker stats --no-stream` en arrière-plan pendant un run."""

    def __init__(self, interval=1.5, heartbeat_s=10.0):
        self.interval = interval
        self.heartbeat_s = heartbeat_s
        self._stop = threading.Event()
        self._thread = None
        self.cpu_samples = []
        self.peak_ram_mb = 0.0
        self.max_net_mb = 0.0
        self._t0 = 0.0
        self._last_hb = 0.0

    def start(self):
        self._t0 = time.perf_counter()
        self._last_hb = self._t0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _loop(self):
        cmd = [
            "docker", "stats", "--no-stream",
            "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.NetIO}}",
        ]
        while not self._stop.is_set():
            last_cpu = 0.0
            last_ram = 0.0
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    cwd=BASE_DIR,
                )
                if res.returncode == 0 and res.stdout.strip():
                    total_cpu = 0.0
                    total_ram = 0.0
                    total_net = 0.0
                    found = False
                    for line in res.stdout.strip().splitlines():
                        parts = line.split("|")
                        if len(parts) != 4:
                            continue
                        name, cpu_s, mem_s, net_s = parts
                        if "paracooba" not in name.lower():
                            continue
                        found = True
                        try:
                            total_cpu += float(cpu_s.strip().rstrip("%"))
                        except ValueError:
                            pass
                        mem_used = mem_s.split("/")[0].strip()
                        total_ram += parse_size_to_mb(mem_used)
                        net_parts = net_s.split("/")
                        if len(net_parts) == 2:
                            total_net += parse_size_to_mb(net_parts[0].strip())
                            total_net += parse_size_to_mb(net_parts[1].strip())
                    if found:
                        last_cpu = total_cpu
                        last_ram = total_ram
                        self.cpu_samples.append(total_cpu)
                        self.peak_ram_mb = max(self.peak_ram_mb, total_ram)
                        self.max_net_mb = max(self.max_net_mb, total_net)
            except Exception:
                pass

            now = time.perf_counter()
            if now - self._last_hb >= self.heartbeat_s and not self._stop.is_set():
                self._last_hb = now
                elapsed = now - self._t0
                print(
                    f"    ... en cours ({elapsed:.0f}s) | CPU={last_cpu:.1f}% | RAM={last_ram:.1f} Mo",
                    flush=True,
                )

            self._stop.wait(self.interval)

    @property
    def avg_cpu_pct(self) -> float:
        return sum(self.cpu_samples) / len(self.cpu_samples) if self.cpu_samples else 0.0


def docker_cleanup():
    """Arrête proprement tous les conteneurs du compose entre deux tests."""
    subprocess.run(
        ["docker", "compose", "--profile", "solo", "down", "--remove-orphans"],
        cwd=BASE_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def ensure_benchmarks_exist(bits_list):
    """Vérifie que tous les fichiers factor_<N>bit.cnf existent, sinon les génère."""
    missing = [
        b for b in bits_list
        if not os.path.exists(os.path.join(DATA_DIR, f"factor_{b}bit.cnf"))
    ]
    if missing:
        print(f"[INFO] Fichiers manquants pour bits={missing}, lancement de generate_benchmarks.py...")
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "generate_benchmarks.py")], check=True)


def run_single_test(bits: int, mode: str, workers: int, timeout_s: int | None, total_ram_gb: float, run_label: str = ""):
    """Exécute un test (solo ou paracooba avec N workers) à budget RAM total constant."""
    cnf_name = f"factor_{bits}bit.cnf"
    cnf_container_path = f"/data/{cnf_name}"

    total_cpus = 1 if mode == "solo" else (1 + workers)
    node_mem_mb = int((total_ram_gb * 1024) // total_cpus)

    env = os.environ.copy()
    env["CNF_FILE"] = cnf_container_path
    env["WORKERS"] = str(max(1, workers))
    env["NODE_MEM"] = f"{node_mem_mb}M"

    if mode == "solo":
        cmd = ["docker", "compose", "--profile", "solo", "run", "--rm", "solo"]
        label = f"{bits} bits | SOLO (1 CPU, {node_mem_mb} Mo = {total_ram_gb:g} Go)"
    else:
        cmd = [
            "docker", "compose", "up",
            "--scale", f"worker={workers}",
            "--abort-on-container-exit",
        ]
        label = (
            f"{bits} bits | Paracooba (Master + {workers} worker{'s' if workers > 1 else ''}, "
            f"{total_cpus} CPUs × {node_mem_mb} Mo = {total_ram_gb:g} Go)"
        )

    timeout_label = f"timeout={timeout_s}s" if timeout_s is not None else "sans timeout"
    run_prefix = f"[{run_label}] " if run_label else ""
    print(f"\n>>> Lancement : {run_prefix}{label} ({timeout_label})...", flush=True)
    docker_cleanup()

    monitor = DockerStatsMonitor(interval=1.5)
    monitor.start()
    t0 = time.perf_counter()

    status = "ERROR"
    exit_code = -1
    try:
        proc = subprocess.run(
            cmd,
            cwd=BASE_DIR,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        elapsed = time.perf_counter() - t0
        exit_code = proc.returncode
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")

        if "s SATISFIABLE" in combined_out or exit_code == 10:
            status = "SAT"
        elif "s UNSATISFIABLE" in combined_out or exit_code == 20:
            status = "UNSAT"
        else:
            status = "ERROR"
            tail = "\n".join(combined_out.strip().splitlines()[-10:])
            if tail:
                print(f"    [ERREUR] Extrait de la sortie :\n{tail}")
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        status = "TIMEOUT"
        exit_code = 124
        print(f"    [TIMEOUT] Dépassement des {timeout_s}s -> arrêt des conteneurs.")
    finally:
        monitor.stop()
        docker_cleanup()

    print(
        f"    [FIN] {status} en {elapsed:.2f}s | "
        f"CPU moy={monitor.avg_cpu_pct:.1f}% | "
        f"RAM pic={monitor.peak_ram_mb:.1f} Mo | "
        f"Réseau={monitor.max_net_mb:.2f} Mo"
    )

    return {
        "bits": bits,
        "cnf_file": cnf_name,
        "mode": mode,
        "workers": workers,
        "total_cpus": total_cpus,
        "node_mem_mb": node_mem_mb,
        "wall_time_s": round(elapsed, 3),
        "status": status,
        "exit_code": exit_code,
        "avg_cpu_pct": round(monitor.avg_cpu_pct, 1),
        "peak_ram_mb": round(monitor.peak_ram_mb, 2),
        "net_io_mb": round(monitor.max_net_mb, 3),
        "speedup": "",
        "efficiency_pct": "",
        "gain_pct": "",
        "overhead_s": "",
    }


def enrich_metrics(rows):
    """Calcule Speedup, Efficacité, Gain (%) et Surcoût par rapport au Solo de chaque taille."""
    solo_time = {}
    for r in rows:
        if r["mode"] == "solo" and r["status"] in ("SAT", "UNSAT"):
            solo_time[int(r["bits"])] = float(r["wall_time_s"])

    for r in rows:
        b = int(r["bits"])
        t_p = float(r["wall_time_s"])
        p = int(r["total_cpus"])
        if b in solo_time and r["status"] in ("SAT", "UNSAT") and t_p > 0:
            t_1 = solo_time[b]
            sp = t_1 / t_p
            eff = (sp / p) * 100.0
            gain = ((t_1 - t_p) / t_1) * 100.0
            overhead = p * t_p - t_1
            r["speedup"] = round(sp, 3)
            r["efficiency_pct"] = round(eff, 1)
            r["gain_pct"] = round(gain, 1)
            r["overhead_s"] = round(overhead, 3)
        else:
            r["speedup"] = ""
            r["efficiency_pct"] = ""
            r["gain_pct"] = ""
            r["overhead_s"] = ""
    return rows


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_csv():
    if not os.path.exists(CSV_PATH):
        return []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_runs_csv(raw_runs):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(RUNS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_runs)


def load_runs_csv():
    if not os.path.exists(RUNS_CSV_PATH):
        return []
    with open(RUNS_CSV_PATH, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_runs(raw_runs):
    """Agrège les répétitions par (bits, mode, workers) en prenant la médiane."""
    groups = defaultdict(list)
    order = []
    for r in raw_runs:
        key = (int(r["bits"]), r["mode"], int(r["workers"]))
        if key not in groups:
            order.append(key)
        groups[key].append(r)

    agg = []
    for key in order:
        grp = groups[key]
        ok = [r for r in grp if r["status"] in ("SAT", "UNSAT")]
        src = ok if ok else grp
        times = [float(r["wall_time_s"]) for r in src]
        cpus = [float(r["avg_cpu_pct"]) for r in src]
        rams = [float(r["peak_ram_mb"]) for r in src]
        nets = [float(r["net_io_mb"]) for r in src]
        ref = src[0]
        agg.append({
            "bits": int(ref["bits"]),
            "cnf_file": ref["cnf_file"],
            "mode": ref["mode"],
            "workers": int(ref["workers"]),
            "total_cpus": int(ref["total_cpus"]),
            "node_mem_mb": int(ref["node_mem_mb"]),
            "runs_ok": len(ok),
            "runs_total": len(grp),
            "wall_time_s": round(statistics.median(times), 3),
            "min_time_s": round(min(times), 3),
            "max_time_s": round(max(times), 3),
            "status": ref["status"] if ok else grp[-1]["status"],
            "exit_code": int(ref["exit_code"]) if ok else int(grp[-1]["exit_code"]),
            "avg_cpu_pct": round(statistics.median(cpus), 1),
            "peak_ram_mb": round(statistics.median(rams), 2),
            "net_io_mb": round(statistics.median(nets), 3),
            "speedup": "",
            "efficiency_pct": "",
            "gain_pct": "",
            "overhead_s": "",
        })
    return enrich_metrics(agg)


def print_summary(rows):
    """Affiche le tableau récapitulatif et le seuil de rentabilité par configuration."""
    print("\n" + "=" * 95)
    print("RÉCAPITULATIF DES RÉSULTATS (Solo vs Paracooba 1..5 workers)")
    print("=" * 95)
    header = f"{'Bits':>4} | {'Config':<14} | {'Temps (s)':>9} | {'Statut':<7} | {'Speedup':>8} | {'Effic.':>7} | {'Gain':>8} | {'RAM (Mo)':>8}"
    print(header)
    print("-" * len(header))

    by_bits = defaultdict(list)
    for r in rows:
        by_bits[int(r["bits"])].append(r)

    for b in sorted(by_bits.keys()):
        for r in by_bits[b]:
            cfg = "Solo (1 CPU)" if r["mode"] == "solo" else f"{r['workers']}w ({r['total_cpus']} CPU)"
            sp = f"{r['speedup']}x" if r["speedup"] != "" else "-"
            eff = f"{r['efficiency_pct']}%" if r["efficiency_pct"] != "" else "-"
            gain = f"{r['gain_pct']}%" if r["gain_pct"] != "" else "-"
            print(
                f"{b:>4} | {cfg:<14} | {float(r['wall_time_s']):>9.2f} | {r['status']:<7} | "
                f"{sp:>8} | {eff:>7} | {gain:>8} | {float(r['peak_ram_mb']):>8.1f}"
            )
        print("-" * len(header))

    # Analyse du seuil de rentabilité
    print("\nANALYSE DU SEUIL DE RENTABILITÉ (Speedup > 1.0x) :")
    workers_seen = sorted({int(r["workers"]) for r in rows if r["mode"] == "paracooba"})
    for w in workers_seen:
        profitable = [
            r for r in rows
            if r["mode"] == "paracooba"
            and int(r["workers"]) == w
            and r["speedup"] != ""
            and float(r["speedup"]) > 1.0
        ]
        if profitable:
            first = min(profitable, key=lambda x: int(x["bits"]))
            best = max(profitable, key=lambda x: float(x["speedup"]))
            print(
                f"  - {w} worker(s) : rentable dès {first['bits']} bits "
                f"(Speedup {first['speedup']}x) | Meilleur Speedup : {best['speedup']}x à {best['bits']} bits"
            )
        else:
            print(f"  - {w} worker(s) : jamais plus rapide que le solo sur les tailles mesurées.")

    # Meilleure config par taille
    print("\nCONFIGURATION LA PLUS RAPIDE PAR TAILLE :")
    for b in sorted(by_bits.keys()):
        ok = [r for r in by_bits[b] if r["status"] in ("SAT", "UNSAT")]
        if not ok:
            print(f"  - {b} bits : aucun solveur n'a terminé dans le timeout.")
            continue
        winner = min(ok, key=lambda x: float(x["wall_time_s"]))
        cfg = "Solo" if winner["mode"] == "solo" else f"Paracooba ({winner['workers']} workers)"
        print(f"  - {b} bits : {cfg} en {float(winner['wall_time_s']):.2f}s")


def generate_plots(rows):
    """Génère 3 graphiques de comparaison dans results/courbes_benchmark.png."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib non installé, graphiques ignorés.")
        return

    ok_rows = [r for r in rows if r["status"] in ("SAT", "UNSAT")]
    if not ok_rows:
        print("[INFO] Pas assez de données valides pour tracer les graphiques.")
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    max_runs = max((int(r.get("runs_total") or 1) for r in ok_rows), default=1)
    runs_suffix = f" — médiane sur {max_runs} répétitions" if max_runs > 1 else ""
    fig.suptitle(f"Benchmark SAT : Solo (1 cœur) vs Paracooba (1 à 5 workers){runs_suffix}", fontsize=14, fontweight="bold")

    # Regrouper par série
    series = defaultdict(list)
    for r in ok_rows:
        key = "Solo (1 CPU)" if r["mode"] == "solo" else f"{r['workers']} worker(s)"
        series[key].append(r)

    order = ["Solo (1 CPU)"] + [f"{w} worker(s)" for w in sorted({int(r["workers"]) for r in ok_rows if r["mode"] == "paracooba"})]

    # 1) Temps de résolution (échelle log) vs Bits
    ax1 = axes[0]
    for label in order:
        if label not in series:
            continue
        pts = sorted(series[label], key=lambda x: int(x["bits"]))
        xs = [int(p["bits"]) for p in pts]
        ys = [float(p["wall_time_s"]) for p in pts]
        style = "--o" if label.startswith("Solo") else "-o"
        lw = 2.5 if label.startswith("Solo") else 1.8
        ax1.plot(xs, ys, style, label=label, linewidth=lw)
    ax1.set_yscale("log")
    ax1.set_title("Temps de résolution vs Difficulté")
    ax1.set_xlabel("Taille du problème (bits)")
    ax1.set_ylabel("Temps (secondes, échelle log)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    # 2) Speedup vs Bits (avec seuil de rentabilité = 1.0)
    ax2 = axes[1]
    for label in order:
        if label.startswith("Solo") or label not in series:
            continue
        pts = [p for p in sorted(series[label], key=lambda x: int(x["bits"])) if p["speedup"] != ""]
        if not pts:
            continue
        xs = [int(p["bits"]) for p in pts]
        ys = [float(p["speedup"]) for p in pts]
        ax2.plot(xs, ys, "-o", label=label, linewidth=1.8)
    ax2.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Seuil de rentabilité (1.0x)")
    ax2.set_title("Speedup (T_solo / T_paracooba) vs Difficulté")
    ax2.set_xlabel("Taille du problème (bits)")
    ax2.set_ylabel("Speedup (x)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 3) Scalabilité : Speedup vs Nombre de workers
    ax3 = axes[2]
    bits_all = sorted({int(r["bits"]) for r in ok_rows if r["mode"] == "paracooba" and r["speedup"] != ""})
    for b in bits_all:
        pts = sorted(
            [r for r in ok_rows if int(r["bits"]) == b and r["mode"] == "paracooba" and r["speedup"] != ""],
            key=lambda x: int(x["workers"]),
        )
        if not pts:
            continue
        xs = [int(p["workers"]) for p in pts]
        ys = [float(p["speedup"]) for p in pts]
        ax3.plot(xs, ys, "-o", label=f"{b} bits", linewidth=1.8)
    ax3.axhline(1.0, color="red", linestyle="--", linewidth=1.2)
    ax3.set_title("Scalabilité : Speedup vs Nb de Workers")
    ax3.set_xlabel("Nombre de workers Paracooba")
    ax3.set_ylabel("Speedup (x)")
    ax3.set_xticks(sorted({int(r["workers"]) for r in ok_rows if r["mode"] == "paracooba"}) or DEFAULT_WORKERS)
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"\n[OK] Graphiques sauvegardés dans : {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark automatisé Solo vs Paracooba (1..5 workers).")
    parser.add_argument("--bits", nargs="+", type=int, default=DEFAULT_BITS, help="Tailles en bits à tester (ex: 32 36 40 44 48 52).")
    parser.add_argument("--workers", nargs="+", type=int, default=DEFAULT_WORKERS, help="Nombres de workers Paracooba (ex: 1 2 3 4 5).")
    parser.add_argument("--runs", type=int, default=1, help="Nombre de répétitions par configuration pour calculer la médiane (défaut: 1).")
    parser.add_argument("--timeout", type=int, default=None, help="Timeout max en secondes par exécution (défaut: aucun).")
    parser.add_argument("--total-ram-gb", type=float, default=6.0, help="Budget RAM total en Go divisé équitablement entre les nœuds (défaut: 6 Go).")
    parser.add_argument("--resume", action="store_true", help="Reprend le benchmark en sautant les tests déjà présents dans le CSV.")
    parser.add_argument("--no-early-stop", action="store_true", help="Ne pas s'arrêter même si toutes les configs dépassent le timeout.")
    parser.add_argument("--plot-only", action="store_true", help="Relit le CSV existant et régénère uniquement le résumé + graphiques.")
    parser.add_argument("--max-bits", type=int, default=None, help="Limite max en bits pour --plot-only (sans modifier le CSV).")
    args = parser.parse_args()

    if args.plot_only:
        raw_runs = load_runs_csv()
        rows = aggregate_runs(raw_runs) if raw_runs else load_csv()
        if not rows:
            print(f"[ERREUR] Aucun fichier CSV trouvé à {CSV_PATH}")
            sys.exit(1)
        rows = enrich_metrics(rows)
        if args.max_bits is not None:
            plot_rows = [r for r in rows if int(r["bits"]) <= args.max_bits]
        else:
            save_csv(rows)
            plot_rows = rows
        print_summary(plot_rows)
        generate_plots(plot_rows)
        return

    ensure_benchmarks_exist(args.bits)

    raw_runs = load_runs_csv() if args.resume else []
    done_keys = {
        (int(r["bits"]), r["mode"], int(r["workers"]), int(r["run_idx"]))
        for r in raw_runs
        if r.get("status") in ("SAT", "UNSAT")
    }

    timeout_str = f"{args.timeout}s" if args.timeout is not None else "aucun"
    print("=" * 75)
    print(
        f"Démarrage du benchmark : bits={args.bits} | workers={args.workers} | "
        f"runs={args.runs} | RAM totale={args.total_ram_gb:g} Go | timeout={timeout_str}"
    )
    if args.resume and done_keys:
        print(f"Reprise activée : {len(done_keys)} exécutions déjà terminées seront sautées.")
    print(f"Exécutions individuelles : {RUNS_CSV_PATH}")
    print(f"Résumé agrégé (médiane)  : {CSV_PATH}")
    print("=" * 75)

    try:
        for b in args.bits:
            all_timed_out = True

            # 1) Tests Solo (args.runs répétitions)
            for run_idx in range(1, args.runs + 1):
                if (b, "solo", 0, run_idx) in done_keys:
                    print(f"\n[SKIP] {b} bits | SOLO (run {run_idx}/{args.runs}) déjà présent.")
                    all_timed_out = False
                else:
                    lbl = f"run {run_idx}/{args.runs}" if args.runs > 1 else ""
                    r_solo = run_single_test(b, "solo", 0, args.timeout, args.total_ram_gb, run_label=lbl)
                    r_solo["run_idx"] = run_idx
                    raw_runs.append(r_solo)
                    if r_solo["status"] != "TIMEOUT":
                        all_timed_out = False
                    save_runs_csv(raw_runs)
                    save_csv(aggregate_runs(raw_runs))

            # 2) Tests Paracooba 1..5 workers (args.runs répétitions)
            for w in args.workers:
                for run_idx in range(1, args.runs + 1):
                    if (b, "paracooba", w, run_idx) in done_keys:
                        print(f"[SKIP] {b} bits | Paracooba ({w}w, run {run_idx}/{args.runs}) déjà présent.")
                        all_timed_out = False
                    else:
                        lbl = f"run {run_idx}/{args.runs}" if args.runs > 1 else ""
                        r_para = run_single_test(b, "paracooba", w, args.timeout, args.total_ram_gb, run_label=lbl)
                        r_para["run_idx"] = run_idx
                        raw_runs.append(r_para)
                        if r_para["status"] != "TIMEOUT":
                            all_timed_out = False
                        save_runs_csv(raw_runs)
                        save_csv(aggregate_runs(raw_runs))

            if all_timed_out and not args.no_early_stop:
                print(
                    f"\n[STOP] Toutes les configurations ont dépassé le timeout ({args.timeout}s) à {b} bits. "
                    "Arrêt automatique des tailles supérieures (utilise --no-early-stop ou augmente --timeout)."
                )
                break
    except KeyboardInterrupt:
        print("\n[INTERROMPU] Ctrl+C détecté : nettoyage des conteneurs et sauvegarde des résultats déjà collectés...")
        docker_cleanup()

    rows = aggregate_runs(raw_runs)
    save_runs_csv(raw_runs)
    save_csv(rows)
    print_summary(rows)
    generate_plots(rows)


if __name__ == "__main__":
    main()
