#!/bin/bash
# Builds the project on the Linux host. Run there, inside the project folder (after scripts/sync.sh).
#   scripts/host_build.sh            # dev binaries and libraries
#   scripts/host_build.sh test       # also run the tests
#   scripts/host_build.sh o3         # the optimized training binary
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/.cargo/bin:$PATH
# Bazel's output root on the big tmpfs, and a moderate number of jobs: other people's jobs share the box.
if [ ! -f user.bazelrc ]; then
  cat > user.bazelrc <<'RC'
startup --output_user_root=/dev/shm/rattle_bazel
build --jobs=48
build --local_resources=cpu=96
RC
fi
case "${1:-}" in
  test)
    bazel build //crates/... //tools/... //examples/mnist_flow:mnist_flow 2>&1 | tail -40
    bazel test //crates/... 2>&1 | tail -40
    ;;
  o3)
    bazel build //examples/mnist_flow:mnist_flow_o3 2>&1 | tail -40
    ;;
  *)
    bazel build //crates/... //tools/... //examples/mnist_flow:mnist_flow 2>&1 | tail -60
    ;;
esac
