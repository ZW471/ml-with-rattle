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

# NOTES (c_elem, wave 3 stage 2): unary_bwd, the three broadcasts, glu, glu_bwd

## Plan
- add/sub/mul/div already carry binary's clause (pioneer): keep.
- Clauses: unary_bwd (BackwardElement), binary_bcast_row/col/mid (BinElement at the broadcast index), glu
  (GluForward), glu_bwd (GluElement); integer arguments written on the shape fields: rows = a.now.shape.rows,
  cols = item_or dims (ndim - 1) 0, dim(i) = item_or dims i 0, glu's c = cols / 2.

## Log
- baseline ./dev.sh ops-binary_bcast passes (77 s).
- ops.rt: ensures on unary_bwd, binary_bcast_row/col/mid, glu, glu_bwd (ghost imports BackwardElement,
  GluElement, GluForward, get_or as item_or, one per line). The default tactic proves all six
  `ops-<fn>-returns` goals alone, the index expressions with the accessors' results substituted included
  (pitfall 9 did not bite); no proofs/Ops*.antt file.
- Negative tests (one dev run each, all six functions at once): a false conjunct `length os ≡ 7` fails all six;
  swapping the predicate's operands (`BinElement op y x z`, `GluForward b a g`, ...) fails all six. The dev
  loop reports every failing function, not just the first (LINES_MAX cuts the printout; grep the host log).
- full ./dev.sh: passes (19 s); CRATE=rt_nn ./dev.sh: passes (9 s); ./hostbuild.sh: exit 0, 4 suites
  PASSED, 51 + 51 axioms (99 s, cold folder).
