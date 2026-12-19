#!/bin/bash
# Builds librtcuda.a from rtcuda.cu with nvcc, and (with `test`) the C test harness.
#
#   ./build.sh          # -> librtcuda.a
#   ./build.sh test     # also builds and runs shim_test
#
# Needs CUDA 12 at $CUDA_HOME (default /usr/local/cuda) and an sm_90 (H100) or newer GPU;
# change ARCH for other GPUs.

set -euo pipefail
cd "$(dirname "$0")"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
ARCH=${ARCH:-sm_90}

"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=$ARCH -Xcompiler -fPIC -lineinfo -c rtcuda.cu -o rtcuda.o
rm -f librtcuda.a
ar rcs librtcuda.a rtcuda.o
echo "built $(pwd)/librtcuda.a"

if [ "${1:-}" = test ]; then
  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter shim_test.c librtcuda.a \
      -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcudart -lcublas -lstdc++ -lm -o shim_test
  ./shim_test
fi
