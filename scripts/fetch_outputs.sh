#!/bin/bash
# Copies the host's outputs/ (plots, logs) back to this machine; with `data`, also data/mnist (the RTD files).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && source scripts/local.env
: "${RT_HOST:?set RT_HOST, see scripts/local.env.example}"
: "${RT_REMOTE:?set RT_REMOTE, see scripts/local.env.example}"
mkdir -p outputs data
ssh -o BatchMode=yes "$RT_HOST" "cd '$RT_REMOTE' && tar czf - outputs $( [ "${1:-}" = data ] && echo data/mnist )" | tar xzf - -C .
echo "fetched outputs/ from $RT_HOST"
