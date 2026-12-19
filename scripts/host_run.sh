#!/bin/bash
# Runs the tools on the Linux host (after scripts/host_build.sh), on the GPU with the least memory in use.
#   scripts/host_run.sh convert                 # MNIST IDX ($RT_MNIST_RAW) -> RTD files in data/mnist
#   scripts/host_run.sh train [ARGS...]         # the optimized binary; ARGS go to mnist_flow (see examples/mnist_flow/src/main.rs)
#   scripts/host_run.sh dev [ARGS...]           # the dev binary
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
if command -v nvidia-smi >/dev/null; then
  best=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
  export CUDA_VISIBLE_DEVICES=$best
  echo "using GPU $best"
fi
case "${1:-}" in
  convert)
    : "${RT_MNIST_RAW:?set RT_MNIST_RAW to the folder with the gunzipped MNIST IDX files}"
    bazel-bin/tools/mnist_to_rtd/mnist_to_rtd "$RT_MNIST_RAW" data/mnist
    ;;
  train)
    shift
    mkdir -p outputs
    bazel-bin/examples/mnist_flow/mnist_flow_o3 --data data/mnist --out outputs "$@" 2>&1 | tee outputs/train.log
    ;;
  dev)
    shift
    mkdir -p outputs
    bazel-bin/examples/mnist_flow/mnist_flow --data data/mnist --out outputs "$@" 2>&1 | tee outputs/train.log
    ;;
  *)
    echo "usage: scripts/host_run.sh convert|train|dev [ARGS...]" >&2
    exit 2
    ;;
esac
