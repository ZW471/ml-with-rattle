#!/bin/bash
# Builds the project on the Linux host. Run there, inside the project folder (after scripts/sync.sh).
#   scripts/host_build.sh            # the libraries, the tools and every example's dev binary
#   scripts/host_build.sh test       # the same, then the four test suites
#   scripts/host_build.sh o3         # every example's optimized binary, bazel-bin/examples/NAME/NAME_o3
# Machine-specific settings stay out of this script: put startup options such as a tmpfs output root in
# a user.bazelrc of your own (.bazelrc imports it; it is not checked in), and extra build flags for a
# shared machine, say "--jobs=48 --local_resources=cpu=96", in RT_BAZEL_FLAGS (environment or
# scripts/local.env).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
[ -d "$HOME/.cargo/bin" ] && export PATH="$HOME/.cargo/bin:$PATH"
flags=${RT_BAZEL_FLAGS:-}
examples=$(for d in examples/*/; do n=$(basename "$d"); [ -f "$d/BUILD.bazel" ] && echo "//examples/$n:$n"; done)
examples_o3=$(for d in examples/*/; do n=$(basename "$d"); [ -f "$d/BUILD.bazel" ] && echo "//examples/$n:${n}_o3"; done)
case "${1:-}" in
  test)
    bazel build $flags //crates/... //tools/... $examples 2>&1 | tail -40
    bazel test $flags //crates/... 2>&1 | tail -40
    ;;
  o3)
    bazel build $flags $examples_o3 2>&1 | tail -40
    ;;
  *)
    bazel build $flags //crates/... //tools/... $examples 2>&1 | tail -60
    ;;
esac
