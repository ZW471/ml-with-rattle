#!/bin/bash
# Copies this project to the Linux build host over ssh (tar, since the host may lack rsync).
#   scripts/sync.sh            # whole project except data/, outputs/, bazel-* and build products
#   scripts/sync.sh cuda       # one subfolder
# Reads RT_HOST and RT_REMOTE from the environment or scripts/local.env (see local.env.example).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
: "${RT_HOST:?set RT_HOST, see scripts/local.env.example}"
: "${RT_REMOTE:?set RT_REMOTE, see scripts/local.env.example}"
sub=${1:-.}
COPYFILE_DISABLE=1 tar czf - --exclude='._*' --exclude='./data' --exclude='./outputs' --exclude='./bazel-*' \
    --exclude='*.o' --exclude='*.a' --exclude='shim_test' --exclude='.DS_Store' --exclude='./.git' \
    --exclude='./scripts/local.env' -C . "$sub" |
  ssh -o BatchMode=yes "$RT_HOST" "mkdir -p '$RT_REMOTE' && tar xzf - -C '$RT_REMOTE' && find '$RT_REMOTE' -name '._*' -delete"
echo "synced $sub to $RT_HOST:$RT_REMOTE"
