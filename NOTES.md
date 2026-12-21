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

# NOTES (c_rows, wave 3 stage 2): contracts on ops.rt for the row family

Functions: softmax_rows, softmax_causal, softmax_rows_bwd, cross_entropy, cross_entropy_bwd, layernorm_rows,
layernorm_rows_bwd. Pattern: RECIPE.md (shape × device × quantified CPU values with the kernel's clause).

## Log
- Baseline: ./dev.sh ops-softmax_rows on the untouched tree passes (74 s).
- Drafted all seven clauses (cols = `item_or X.now.shape.dims (X.now.shape.ndim - 1) 0`, rows = `X.now.shape.rows`).
  cross_entropy: result.0 = loss (d1(1): ndim/numel/rows), result.1 = probs; loss value through
  `(v : Float) → item_at ls 0 ≡ Some v → CrossEntropyMean ...`. cross_entropy_bwd: dout's value through
  `(d : Float) → item_at ds 0 ≡ Some d → <kernel clause with dout := d>`. Labels: `labels.now.values`.
- Dev loop: softmax_rows, softmax_causal, softmax_rows_bwd, cross_entropy_bwd, layernorm_rows, layernorm_rows_bwd
  proved by the default tactic alone (about 7 s per prefix when warm). Negative test (a false `length os ≡ 7`
  conjunct in each of the five, softmax_rows separately) reports each goal, so they are really checked.
- cross_entropy: the tactic leaves the goal open (the loss is stored with `l[0] = ...`: the arm has
  `end-value : deref_mut-in-Cpu.result.new ≡ set deref_mut-in-Cpu.result.old 0 R` and `check_bound : 0 < length
  ...old`). Hand answer in proofs/OpsRows.antt (`pub mod OpsRows` appended to proofs/Lib.antt, no `pub from`):
  ls ≡ set old 0 R, `set_at` (ElementwiseLists) gives element 0, `float_same` (MoveLemmas) R ≡ v, then the tactic.
  A deliberate error in it is reported (so it is checked).
- Reflowed the layernorm clauses (line breaks only) and dropped an unused import; re-checked.
- Final: ./dev.sh (all of rt_tensor) passes; CRATE=rt_nn ./dev.sh passes (the graph's goals are not disturbed by the
  new facts); ./hostbuild.sh exit=0, the proved build completes, 4 suites PASSED, 51 + 51 axioms.
  PROVING.md bullet "The op layer, the row operations" appended at the end of the derivatives section.
- Commit attribution: the harness's line (Claude Opus 5.5), as the pioneer did, not the task text's Fable line.
