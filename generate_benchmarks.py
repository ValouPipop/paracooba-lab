"""
Générateur de benchmarks DIMACS CNF pour comparer CaDiCaL (séquentiel) vs Paracooba (distribué).
Génère 3 types de problèmes dans ./data/ :
  1. php_12_11.cnf      : Principe des tiroirs (12 pigeons, 11 trous) - UNSAT, très reproductible.
  2. random_3sat_300.cnf: 3-SAT aléatoire au seuil critique (ratio 4.26) - idéal pour Cube-and-Conquer.
  3. factor_28bit.cnf   : Factorisation d'un semi-premier 28 bits (2x14 bits) - SAT, style crypto.
"""

import os
import random

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def write_cnf(filename, num_vars, clauses, comments=None):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        if comments:
            for c in comments:
                f.write(f"c {c}\n")
        f.write(f"p cnf {num_vars} {len(clauses)}\n")
        for cl in clauses:
            f.write(" ".join(map(str, cl)) + " 0\n")
    print(f"[OK] {path} ({num_vars} variables, {len(clauses)} clauses)")


def generate_php(pigeons=12, holes=11):
    """Principe des tiroirs (Pigeonhole Principle) : UNSAT quand pigeons > holes."""
    def var(p, h):
        return p * holes + h + 1

    clauses = []
    # Chaque pigeon doit être dans au moins un trou
    for p in range(pigeons):
        clauses.append([var(p, h) for h in range(holes)])
    # Au plus un pigeon par trou
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-var(p1, h), -var(p2, h)])

    write_cnf(
        f"php_{pigeons}_{holes}.cnf",
        pigeons * holes,
        clauses,
        comments=[
            f"Pigeonhole Principle PHP({pigeons}, {holes}) - UNSAT",
            "Benchmark deterministe : force l'exploration complete de l'espace de recherche.",
        ],
    )


def generate_random_3sat(num_vars=300, ratio=4.26, seed=42):
    """3-SAT aléatoire au seuil de transition de phase (ratio ~4.26)."""
    rng = random.Random(seed)
    num_clauses = int(round(num_vars * ratio))
    clauses = []
    for _ in range(num_clauses):
        vs = rng.sample(range(1, num_vars + 1), 3)
        clause = [v if rng.random() < 0.5 else -v for v in vs]
        clauses.append(clause)

    write_cnf(
        f"random_3sat_{num_vars}.cnf",
        num_vars,
        clauses,
        comments=[
            f"Random 3-SAT at phase transition (n={num_vars}, m={num_clauses}, ratio={ratio}, seed={seed})",
            "Tres adapte pour evaluer le decoupage en cubes (Cube-and-Conquer) de Paracooba.",
        ],
    )


def generate_factorization(p=13457, q=15823, bits=14):
    """
    Encode la multiplication A * B = N (N = p * q) en circuit booléen (Tseitin).
    Trouver une solution SAT revient à factoriser N en deux entiers de `bits` bits.
    """
    N = p * q
    assert p < (1 << bits) and q < (1 << bits)

    clauses = []
    next_var = 1

    def new_var():
        nonlocal next_var
        v = next_var
        next_var += 1
        return v

    def add_and(a, b):
        out = new_var()
        # out <=> (a AND b)
        clauses.append([-a, -b, out])
        clauses.append([a, -out])
        clauses.append([b, -out])
        return out

    def add_xor(a, b):
        out = new_var()
        # out <=> (a XOR b)
        clauses.append([-a, -b, -out])
        clauses.append([a, b, -out])
        clauses.append([a, -b, out])
        clauses.append([-a, b, out])
        return out

    def add_or(a, b):
        out = new_var()
        # out <=> (a OR b)
        clauses.append([a, b, -out])
        clauses.append([-a, out])
        clauses.append([-b, out])
        return out

    def half_adder(a, b):
        return add_xor(a, b), add_and(a, b)

    def full_adder(a, b, cin):
        s1 = add_xor(a, b)
        s = add_xor(s1, cin)
        c1 = add_and(a, b)
        c2 = add_and(s1, cin)
        cout = add_or(c1, c2)
        return s, cout

    A = [new_var() for _ in range(bits)]
    B = [new_var() for _ in range(bits)]

    # Produits partiels P[i][j] = A[i] AND B[j]
    # Somme par colonnes (bit k = i + j)
    columns = [[] for _ in range(2 * bits)]
    for i in range(bits):
        for j in range(bits):
            columns[i + j].append(add_and(A[i], B[j]))

    product_bits = []
    for k in range(2 * bits):
        col = columns[k]
        while len(col) > 1:
            if len(col) >= 3:
                a, b, c = col.pop(0), col.pop(0), col.pop(0)
                s, carry = full_adder(a, b, c)
                col.append(s)
                if k + 1 < 2 * bits:
                    columns[k + 1].append(carry)
                else:
                    # Pas de débordement au-delà de 2*bits
                    clauses.append([-carry])
            else:
                a, b = col.pop(0), col.pop(0)
                s, carry = half_adder(a, b)
                col.append(s)
                if k + 1 < 2 * bits:
                    columns[k + 1].append(carry)
                else:
                    clauses.append([-carry])
        product_bits.append(col[0])

    # Fixer la sortie au produit N
    for k in range(2 * bits):
        bit_val = (N >> k) & 1
        clauses.append([product_bits[k] if bit_val else -product_bits[k]])

    # Empêcher les solutions triviales A=1 ou B=1 (MSB ou au moins un bit > 0)
    clauses.append(A[1:])
    clauses.append(B[1:])

    # Casser la symétrie A <= B ou imposer A[0]=1, B[0]=1 (N est impair)
    clauses.append([A[0]])
    clauses.append([B[0]])

    write_cnf(
        f"factor_{2 * bits}bit.cnf",
        next_var - 1,
        clauses,
        comments=[
            f"Factorisation d'un semi-premier {2 * bits} bits : N = {N} ({bits} bits x {bits} bits) - SAT",
            f"Variables 1..{bits} = bits de A (LSB->MSB), {bits + 1}..{2 * bits} = bits de B (LSB->MSB)",
            "Probleme de type cryptographique (dans la continuite de test.cnf).",
        ],
    )


if __name__ == "__main__":
    generate_php(pigeons=12, holes=11)
    generate_php(pigeons=13, holes=12)
    generate_random_3sat(num_vars=300, ratio=4.26, seed=42)
    generate_factorization(p=13457, q=15823, bits=14)       # 28 bits - SAT (moyen)
    generate_factorization(p=50021, q=61547, bits=16)       # 32 bits - SAT (dur)
    generate_factorization(p=200003, q=245023, bits=18)     # 36 bits - SAT (tres dur)
    generate_factorization(p=800011, q=980027, bits=20)     # 40 bits - SAT (tres long)
    generate_factorization(p=3000017, q=3900067, bits=22)       # 44 bits - SAT (~9s)
    generate_factorization(p=12000017, q=15000017, bits=24)     # 48 bits - SAT (~3min solo)
    generate_factorization(p=45739223, q=57392821, bits=26)     # 52 bits - SAT
    generate_factorization(p=167772161, q=201326611, bits=28)   # 56 bits - SAT
    generate_factorization(p=671088667, q=805306457, bits=30)   # 60 bits - SAT
    generate_factorization(p=1342177283, q=1610612741, bits=31) # 62 bits - SAT
