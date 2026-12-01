FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-venv \
        clang-20 mlir-20-tools cmake ninja-build \
        libboost-fiber-dev libboost-context-dev \
        graphviz \
    && rm -rf /var/lib/apt/lists/*

ENV CC=clang CXX=clang++

USER vscode
ENV VIRTUAL_ENV=/home/vscode/.venv
ENV PATH="$VIRTUAL_ENV/bin:/usr/lib/llvm-20/bin:$PATH"
RUN python3 -m venv "$VIRTUAL_ENV" \
    && python -m pip install --no-cache-dir "scikit-build-core==1.0.3"
