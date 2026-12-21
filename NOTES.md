# NOTES (pioneer, wave 3 stage 1): contracts on ops.rt (unary, binary+wrappers, axpy_)

## Baseline
- ./dev.sh ops-unary on the untouched tree: passes (72 s).

## Log
- ops.rt: ensures on unary, binary, add, sub, mul, div, axpy_ (shape outside the quantifier, CPU values inside).
  The default tactic proves every `ops-<fn>-returns` goal alone (negative test: a false conjunct on add and
  axpy_ is reported, so the goals are really checked). Enum variant in a clause: ghost import
  `from Rattle.rt_tensor.types use ops-BinOp as BinOpT`, then `BinOpT.Add` (goal prints ops-BinOp-make-Add).
- full ./dev.sh: rt_tensor passes; CRATE=rt_nn ./dev.sh: passes; ./hostbuild.sh: build ok, 4 suites PASSED,
  51 + 51 axioms (95 s, warm).
- Added a device conjunct to every clause: `on_cpu result.storage ≡ on_cpu x.now.storage` (new
  `abbrev pub on_cpu : Storage → Bool` in specs/Lib.antt). Reason: with only the quantified values clause, a
  caller that knows its inputs are on the CPU cannot show the result is, so the clause is vacuous for a
  chain of ops (backward). The tactic proves it alone (negative test `on_cpu result.storage ≡ true` fails).
- Hand-answer template (proofs/OpsTemplate.antt, not committed): checked in the dev loop, then removed.
  Registration: `pub mod` only (a file importing default_tactic and re-exported by `pub from` = import cycle).
  Answers are found by name in any `pub mod` child (Gather test: drop re-export -> still proved; rename ->
  open).
- Recipe experiments (not committed), all proved alone: relu/scale wrappers (`UnOpT.Relu`, `plus_zero`),
  layernorm_rows tuple `result.0/1/2` shape + device, gather_rows `length idx.now.values`; duplicate ghost
  import accepted; `BinOp.Add` (Rust name) in a clause is an error.
- Final: ./dev.sh shape, ./dev.sh, CRATE=rt_nn ./dev.sh pass; ./hostbuild.sh exit=0, 4 suites PASSED,
  51 + 51 axioms. PROVING.md bullet appended; RECIPE.md written.
- Commit attribution: the harness's line (Claude Opus 5.5), not the task text's Fable line.

# NOTES (c_linear, wave 3 stage 2): reductions, movement, scalar fills, Tensor constructors

## Log
- Baseline ./dev.sh ops-sum_mid passes (78 s, cold).
- Batch 1 (reduce_rows, sum_rows, mean_rows, sum_mid, sum_all, gather_rows, scatter_add_rows_, patchify,
  unpatchify): the default tactic proves every clause alone (./dev.sh ops- 19 s). Negative test: a false
  conjunct `length os ≡ length os + 1` inside each values part is reported for the 7 base functions (the
  wrappers sum_rows/mean_rows then prove it from reduce_rows's false clause, as expected).
- Facts: `x-shape-dims-length : length args.x.now.shape.dims ≡ 4` is a range fact; `device : { result :
  Device-Value; }`.
- A bare numeral equation `(0 ≡ 7)` in a clause is an elaboration error (ambiguous numeral type).
- Batch 2: lib.rt clauses (zeros with `zs ≡ replicate shape.numel plus_zero`, full, fill_ (needed by full),
  from_vec, alias, reshape_) are proved by the tactic alone; negative tests report each (goals are named
  `impl-Tensor-zeros-returns` etc.). `vec![0.0f32; n]` gives `vec!from_zero.ensures.elements : result ≡
  specs.vec.replicate len (float_of_bits binary32 0)`, and the tactic matches it with `replicate n plus_zero`.
  `data` is reserved in AnTT: write `«data»` in a clause. `ghost { from Rattle.rt_tensor.types use Device as
  DeviceT }` then `DeviceT.Cpu` works (goal prints `Device-make-Cpu`).
- Open after batch 2: permute4 (local dims list `dim.result ∷ ... ∷ []` vs `x.now.shape.dims`), inverse_perm
  (loop invariant), sum_all_dev and fill_from_scalar (float product step), scatter_add_rows (cols of the
  zeros' d2 shape vs src's cols: cancellation when rows > 0, vacuous when rows = 0).
- Hand answers: proofs/OpsReductions.antt (sum_all_dev, fill_from_scalar: `mul_step`, a copy of bin_scalar's
  Mul case; ranges are `InRange (floats (plain_float binary32)) x` whose `.0` is `T (fits binary32 x)`),
  proofs/OpsMovement.antt (permute4: `dims_four` turns the local array into `x.now.shape.dims`; scatter_add_rows:
  `scatter_width` cases on rows, `eq_of_mul-eq-mul_left`). inverse_perm: record `ops-inverse_perm` at the end of
  proofs/Invariants.antt (its `from ... given` import must go in the header: a `from` line after a declaration
  is an error, and the whole Invariants module then fails, turning every invariant into ⊤).
- `_` placeholders inside a `let` that a later `grind` reads must be filled in (grind waits on metavariables).
- Full ./dev.sh: rt_tensor passes; CRATE=rt_nn ./dev.sh passes; ./hostbuild.sh exit 0, 4 suites PASSED, 51 + 51.
- permute4 now also states that perm is a permutation (PermOk's two parts, inline): invariant `ops-permute4`
  (loop-p) in proofs/Invariants.antt, a Σ over the number k of entries passed (`drop k perm ≡ p-iterator`); the
  slice iterator's state is the list still to come (`next_gives old (some x) new` is `Lift (old ≡ x.now ∷ new)`,
  read with `(rw (known.in-Some.is) at known.next.ensures.value).lower`). The tactic proves init and the returns
  goal's new conjuncts; the preserved goal is answered by hand in proofs/OpsMovement.antt.
- AnTT products are flat: `A × B × C` projects as `.0`, `.1`, `.2` (not `.1.0`), and a Σ `(k : ℕ) × A × B` as `.0`
  (k), `.1`, `.2`.
- Final: ./dev.sh and CRATE=rt_nn ./dev.sh pass after rewrapping the clauses (whitespace only, checked by a
  whitespace-stripped comparison).
