# Utilise Ubuntu 22.04 comme système d'exploitation de base
FROM ubuntu:22.04

# Désactive les invites interactives pendant l'installation
ENV DEBIAN_FRONTEND=noninteractive

# Installation des dépendances C++ et réseau
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libboost-all-dev \
    iproute2 \
    && rm -rf /var/lib/apt/lists/*

# Clonage et compilation de Paracooba
WORKDIR /opt
RUN git clone https://github.com/maximaximal/Paracooba.git paracooba
WORKDIR /opt/paracooba
RUN mkdir build && cd build && cmake .. && make -j4

# Expose le port par défaut utilisé par Paracooba pour TCP/UDP
EXPOSE 18001

# Le point d'entrée par défaut quand la machine s'allume
ENTRYPOINT ["/opt/paracooba/build/parac"]