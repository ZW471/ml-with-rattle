#!/bin/bash
# checks_refuse_false.sh DEV: the negative control of the three checks that answer with a `bool`.
#
# Shape::same, rows_in_range and window_fits state equivalences (`result ≡ true ↔ ...`), so a body that
# always answers `false` must not prove; under a one-way clause (`result ≡ true → ...`) it did. This test,
# `bazel test //crates/rt_tensor:checks_refuse_false_test`, takes the crate's dev script DEV, makes each
# body answer `false` in a copy of the sources, keeping its loop so that the invariants in
# proofs/Invariants.antt still fit, and requires the prover to refuse the three by name.
set -eu
dev=$1
export RATTLE_DEV_STATE=$TEST_TMPDIR/state

# The dev script reads the sources from the runfiles, which are links, so edit a copy of those.
cp -r "$TEST_SRCDIR" "$TEST_TMPDIR/runfiles"
cd "$TEST_TMPDIR/runfiles/$TEST_WORKSPACE"
src=crates/rt_tensor/src
only=(--only cpu-rows_in_range --only shape-impl-Shape-same --only window_fits)

# edit FILE SED: rewrites FILE through SED, and stops if that changed nothing.
edit() {
  sed "$2" "$src/$1" > "$TEST_TMPDIR/edited"
  if cmp -s "$src/$1" "$TEST_TMPDIR/edited"; then
    echo "the edit of $1 changed nothing: the body is no longer what this test expects"
    exit 1
  fi
  rm "$src/$1"
  cp "$TEST_TMPDIR/edited" "$src/$1"
}

# As they are, the three checks prove.
if ! "./$dev" "${only[@]}" > "$TEST_TMPDIR/log" 2>&1; then
  cat "$TEST_TMPDIR/log"
  echo "the checks are refused as they are"
  exit 1
fi

edit cpu.rt '/^pub fn rows_in_range/,/^}/s/^    true$/    false/'
edit shape.rt '/pub fn same(/,/^    }/s/^        true$/        false/'
edit lib.rt '/fn window_fits(/,/^}/s/=> a <= c .*/=> false,/'
edit lib.rt '/fn window_fits(/,/^}/s/None => true/None => false/'

# Answering only `false`, each must be refused, with its own goal left open.
if "./$dev" "${only[@]}" > "$TEST_TMPDIR/log" 2>&1; then
  cat "$TEST_TMPDIR/log"
  echo "the checks prove although they always answer false"
  exit 1
fi
for name in cpu-rows_in_range shape-impl-Shape-same window_fits; do
  if ! grep -q "^error: \`$name\` has goals" "$TEST_TMPDIR/log"; then
    cat "$TEST_TMPDIR/log"
    echo "$name proves although it always answers false"
    exit 1
  fi
done
