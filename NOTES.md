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

# NOTES (c_flow, wave 3 stage 2): attention_fwd, attention_bwd, modulate, modulate_bwd_cond

- Clauses on ops.rt in the recipe's pattern: shape (attention_fwd: ndim, numel, rows of both results, all that
  Shape::d3 states), device (on_cpu), and the CPU values: lengths, then the kernel's clause with each slice replaced
  by its list and the kernel's integer arguments written on the input shapes (`item_or x.now.shape.dims i 0`; qkv's
  d is `item_or qkv.now.shape.dims 2 0 / 3`, the tactic turns cols' `ndim - 1` into 2 itself). The default tactic
  proves all four alone (about 12 s per --only run, warm).
- Negative tests: a false length conjunct in the values part, and a perturbed argument of each kernel predicate
  (causal -> true, xs and ws swapped, scale_at + 1, of_bits 1), are all refused: the values parts are not vacuous.
- shift_at : i64 against the kernel's Option<usize>: `shift_window` (lib.rt) had no clause. Added
  `cpu_shift : ℕ → ℤ → Option ℕ` (end of specs/Calculus/Modulate.antt: `pos s ↦ some (s % A)`, `negsuc ↦ none`)
  and `ensures { result ≡ cpu_shift (2 ^ usize_bits) shift_at }`. Not rt_nn's `shift_of` (`pos s ↦ some s`): the
  cast `shift_at as usize` is `modulo` by the address space, so on a 32-bit target an offset of 2^32 or more wraps
  and a clause with shift_of would be false there. `cpu_shift-pos` (s < A → cpu_shift A (pos s) ≡ some s) is the
  bridge for the graph; with shift_at = -1 (x's gradient, the gate) cpu_shift reduces to none.
- `2 ^ usize_bits` needs no import in a clause.
- shift_window-returns is answered by hand in proofs/OpsFlow.antt (the two arms of the `if`; the else arm's value
  is `some (converted truncating ...).result`, definitionally `some (modulo z A)`, then `known.target-width`).
  Registered with `pub mod OpsFlow` and a `pub from ... use shift_window-returns` (the file does not import
  default_tactic, so the re-export is fine).
- Open: Shape::d3 states only ndim, numel and rows, so attention_fwd's output dims are not in its clause; the
  graph's attention_sem reads d.d0, d.d1, d.d2 of the output node, so tying the two needs d3 to state its dims.
