#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
ARCH="${CUDA_ARCH:-native}"

if [ "$ARCH" = "native" ] && command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')"
  if [ -n "$CAP" ]; then
    ARCH="sm_${CAP}"
  fi
fi

echo "Building libcomfy_runbare.so with $NVCC (-arch=$ARCH)..."
"$NVCC" -O3 -arch="$ARCH" --shared -Xcompiler -fPIC csrc/comfy_runbare.cu -lcublasLt -o libcomfy_runbare.so
echo "Built $(pwd)/libcomfy_runbare.so"
