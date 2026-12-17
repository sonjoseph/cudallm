#!/usr/bin/env bash
# Compile and run nn/c/train.c. Can be called from any directory.
# Override the compiler or flags with: CC=clang CFLAGS="-g -O0" nn/c/run.sh
set -euo pipefail

# train.c opens ./data/*.bin, so it has to run from the repo root.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mkdir -p build
CFLAGS=${CFLAGS:--O3 -march=native -ffast-math}
${CXX:-g++} $CFLAGS -c util.cpp -o build/util.o
${CC:-gcc} $CFLAGS nn/c/train.c build/util.o -o build/train -lm
exec ./build/train
