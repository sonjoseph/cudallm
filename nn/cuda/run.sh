#!/usr/bin/env bash
# Compile and run nn/cuda/train.cu. Can be called from any directory.
# Override the GPU arch or flags with: ARCH=sm_89 NVCCFLAGS="-O2" nn/cuda/run.sh
# Debug under cuda-gdb with:           DEBUG=1 nn/cuda/run.sh
# Check memory errors with:            SANITIZE=1 nn/cuda/run.sh
set -euo pipefail

# train.cu opens ./data/*.bin, so it has to run from the repo root.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

NVCC=${NVCC:-nvcc}
# Default to the GPU in this machine (compute capability 12.0 -> sm_120).
ARCH=${ARCH:-native}

mkdir -p build
if [[ "${DEBUG:-0}" == 1 ]]; then
  # -G: device debug info (disables device optimizations), -g: host debug info.
  NVCCFLAGS=${NVCCFLAGS:--g -G -O0}
else
  NVCCFLAGS=${NVCCFLAGS:--O3 -lineinfo}
fi
$NVCC $NVCCFLAGS -arch="$ARCH" nn/cuda/train.cu -o build/train_cuda -lm

if [[ "${DEBUG:-0}" == 1 ]]; then
  exec cuda-gdb -q ./build/train_cuda
elif [[ "${SANITIZE:-0}" == 1 ]]; then
  exec compute-sanitizer ./build/train_cuda
else
  exec ./build/train_cuda
fi
