#!/usr/bin/env bash
# Compile and run nn/cuda/train.cu. Can be called from any directory.
# Run the cuBLAS version (train_cublas.cu) instead with: nn/cuda/run.sh cublas
# Override the GPU arch or flags with: ARCH=sm_89 NVCCFLAGS="-O2" nn/cuda/run.sh
# Debug under cuda-gdb with:           DEBUG=1 nn/cuda/run.sh
# Check GPU memory errors with:        CSAN=1 nn/cuda/run.sh  (compute-sanitizer)
# Check host memory errors with:       ASAN=1 nn/cuda/run.sh  (AddressSanitizer)
set -euo pipefail

# train.cu opens ./data/*.bin, so it has to run from the repo root.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${1:-}" in
  "")     SRC=nn/cuda/train.cu;        BIN=build/train_cuda;   LIBS="-lm" ;;
  cublas) SRC=nn/cuda/train_cublas.cu; BIN=build/train_cublas; LIBS="-lcublas -lm" ;;
  *) echo "usage: $0 [cublas]" >&2; exit 1 ;;
esac

NVCC=${NVCC:-nvcc}
# Default to the GPU in this machine (compute capability 12.0 -> sm_120).
ARCH=${ARCH:-native}

mkdir -p build
if [[ "${DEBUG:-0}" == 1 ]]; then
  # -G: device debug info (disables device optimizations), -g: host debug info.
  NVCCFLAGS=${NVCCFLAGS:--g -G -O0}
elif [[ "${ASAN:-0}" == 1 ]]; then
  # -fsanitize goes to the host compiler; ASan only checks host code.
  NVCCFLAGS=${NVCCFLAGS:--g -O0 -Xcompiler -fsanitize=address}
  BIN=${BIN}_asan
else
  NVCCFLAGS=${NVCCFLAGS:--O3 -lineinfo}
fi
$NVCC $NVCCFLAGS -arch="$ARCH" "$SRC" -o "$BIN" $LIBS

if [[ "${DEBUG:-0}" == 1 ]]; then
  exec cuda-gdb -q "./$BIN"
elif [[ "${ASAN:-0}" == 1 ]]; then
  # protect_shadow_gap=0 is required or the CUDA driver can't map GPU memory;
  # the others silence false alarms from the uninstrumented CUDA libraries.
  ASAN_OPTIONS=${ASAN_OPTIONS:-protect_shadow_gap=0:replace_intrin=0:detect_leaks=0} \
    exec "./$BIN"
elif [[ "${CSAN:-0}" == 1 ]]; then
  exec compute-sanitizer "./$BIN"
else
  exec "./$BIN"
fi
