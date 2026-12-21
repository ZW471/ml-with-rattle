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
# NOTES (wave 3 stage 2, c_matmul): contracts on matmul, matmul_batched, transpose, sum_cols

## Log
- Baseline: ./dev.sh ops-matmul passes on the untouched tree (78 s cold, then 5 to 20 s warm).
- sum_cols: clause (shape d1(cols), device, lengths, `TermsHyp rows xs → ColsSum rows cols xs os` with rows =
  x.now.shape.rows, cols = item_or dims (ndim - 1) 0): default tactic alone; negative test (`length os ≡ 7`) fails.
- transpose: clause by cases on x.now.shape.ndim (2: TransposedBatched 1 d0 d1, 3: TransposedBatched d0 d1 d2, the
  kernel's argument order), shape by cases, `length os ≡ length xs`: default tactic alone; negative test fails.
- matmul, matmul_batched: the kernel's clause mentions c.old (`ginit beta (entry c0 ...)`), which the op cannot
  name (output() states only the shape). With beta = 0.0 the start is +0 whatever c0 is, so the clause is stated
  for ANY list cs in place of the old values (`(cs : List Float) → GemmFold ... cs os ...`), the strongest form.
  Dimensions via two new abbrevs at the end of specs/Calculus/Gemm.antt: `op_rows t dims i j`, `op_cols t dims i j`
  (cond t (dims j) (dims i) and the swap). Hand answers in proofs/OpsMatMul.antt (registered by `pub mod` only,
  it imports default_tactic): `zero32_eq : F.eq zero32 zero32 ≡ true` is `refl`; `fold_any`/`batch_any` (ginit_zero
  twice); `gemm_moved`/`batch_moved` (subst chains onto the op's lists and dims, then close_fold/close_batch).
  The `if`s give `known.if-trans_a.value-field-0/1` with `branch : inl way | inr way` (way.value-field-0-is,
  way.dim*.ensures.value.1); matmul_batched's `if-ndim-eq3` has `is : ¬ (ndim.result ≡ 3)` in its inr arm.
- Products `A × B × C` project flat: `.0`, `.1`, `.2` (not `.1.0`); `let (a, b, c) = fact in` works.
- matmul's lengths (os M N, xs M K, ys K N): `grind default_tactic` with the lets in scope.
- Full ./dev.sh: rt_tensor passes; CRATE=rt_nn ./dev.sh passes; ./hostbuild.sh: exit=0, 4 suites PASSED, 51 + 51.
- Then: `cs` bound with xs ys os in both product clauses (one shape for both); matmul_batched got lengths too
  (xs B (M K); per ndim case os B (M N), ys B (K N) or K N for a shared b), all `grind default_tactic` with the
  lets in scope. Negative test: `length ys ≡ K N + 1` in the shared case is refused by grind (so the facts in
  scope are not contradictory and the grind calls really check).
- Doc comments say what is stated: d1/d2/d3 give ndim, numel and rows only (no dims), so the clauses state
  `result.shape.ndim`, `.rows`, `.numel`, not `result.shape ≡ ...`.
- Not touched (other owners): lib.rt's reshape_ (the shared-B backward reshapes around sum_cols), shape.rt's d2/d3
  (they do not state dims).
- PROVING.md bullet appended after "Backward residuals, the linear family".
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
# NOTES (g_gaps, wave 3 stage 2): causal attention's backward residual; Pow's derivative finite + residual

## Baseline
- ./dev.sh cpu-un_deriv on the untouched tree: passes (76 s).

## Plan
- (2) DerivModel UnOp.Pow: after the four premises, `(IsFinite r → A × B × C × D) × (room → IsFinite r)`,
  room = (1 + |p0|) x^(p0-1) ≤ 2^120. Prove in PowDerivative.antt (pow_deriv_case), fix pow_deriv_whole/half.
  Residual: new specs/Calculus/ResidualBwdPow.antt via unary_bwd_gen + nearly_dv.
- (1) Causal attention: new specs/Calculus/ResidualBwdCausalAttn.antt: wexc (exact causal weights, +0 past the
  prefix), fold lemma kphi at wexc = att_vjp s true, WNear Ws wexc from fres + zeros, saved_bwd as attn_bwd_spec.
  Constructor-level wrapper in a NodesFlow child module.

## Log
- DerivModel UnOp.Pow strengthened (shared premises, then `(IsFinite r → old four) × (room → IsFinite r)`,
  room = (1 + |p0|) x^(p0-1) ≤ 2^120). PowDerivative.antt: new pow_q_near (x^q within 307800/2^24 of
  x^(p0-1)), pow_finite (rw_close 52 on powf, then mul_val in range), pow_deriv_case returns the pair,
  pow_deriv_whole/half take `.0 R`. ./dev.sh cpu-un_deriv passes (negative test: a wrong subst is reported);
  full ./dev.sh passes (14 s warm).
- New specs/Calculus/ResidualBwdPow.antt (registered after ResidualBwdLinear): pow_bwd_res (2^-5, conjunct .0),
  pow_bwd_res_exact (2^-22 where fl(p0 - 1) is exact, conjunct .2), pow_bwd_res_gen ((4 + 301|p0-1|) 2^-24,
  conjunct .3); hypotheses x^(p0-1) ≤ L on the inputs and (1 + |p0|) L ≤ 2^120 (discharges the room, |D| ≤ |p0| L).
  ./dev.sh shape passes; negative test (.1 for .2) reported.
- New specs/Calculus/ResidualBwdCausalAttn.antt (registered after ResidualBwdPow): wexc (exact causal weights,
  0 past the prefix), mul_mask/mask_mul/mask_mid, kS_exc (inner fold over T = fold over the prefix by sum-mask),
  kdq/kdk/kdv/kgrad/kphi_exc (kphi at wexc ≡ att_vjp s true), ws_near_exc (fres below, both 0 past; 0 ≤ δ from
  fres at token 0), wexc_le1, attn_causal_bwd_spec (saved_bwd, same constant errQK + errV + att_L). Passes
  ./dev.sh shape; negative test (sym on mask_mid) reported. Gotcha: a let-bound λ needs a type (`let w : ℕ → ℝ = λ m. ...`).
- NodesFlow/ResidualBwdAttn.antt (registered `pub mod ResidualBwdAttn` after ResidualFlow in NodesFlow.antt):
  attention_bwd_res (non-causal, attn_bwd_spec on attention_sem ... false), attention_causal_bwd_res,
  attention_causal_bwd_kernels_res; all refl field equations under `unfolding attention_sem`.
- ResidualBwdCausalAttn §5: wkappa_le, ws_idx_lt, causal_weight (attention_weights → zeros past the prefix and
  att_wkappa T dh s B 1 below, any positivity proof via le_prop), attn_causal_bwd_kernels (δ discharged from
  AttnKernel; T, D ≤ 2^20, finite qkv/scale from AttnHyp). Gotcha: `reify` refuses a goal with `_`; annotate
  the `let` (S1 : abs P ≤ 𝟙 = sm_abs ... _ ...).
- Final: ./dev.sh (rt_tensor passes, ~10 s warm), CRATE=rt_nn ./dev.sh passes, ./hostbuild.sh exit=0: build
  completed, 4 suites PASSED, 51 + 51 axioms (124 s, first build in this host folder). PROVING.md bullet appended
  at the end of the Derivatives bullets. Commit attribution: the harness's line (Claude Opus 5.5).
# NOTES (g3_values, wave 3 stage 3): the graph's float clauses, Type 0, in crates/rt_nn

## Design (decided)
- New spec crates/rt_nn/specs/Values.antt (registered `pub mod Values` in specs/Lib.antt):
  1. `Rel_<fn>`: every ops.rt / lib.rt ensures the graph calls, as a relation between tensors (generated by
     scratchpad/agents3/g3_tools/gen_rel.py from ops.rt/lib.rt; text identical, `result` -> `res`, tuple parts
     `res0..`, in-place `X_old`/`X_new`, `item_at`/`item_or` -> `get_elem?`/`get_or`, `2 ^ usize_bits` -> `A`).
  2. `OpRel A op t x y` (by cases on op: the Rel of the function the forward method called; node value t, inputs'
     values x, y (y = x for one input)); `NodeRel A op on ox oy` (Option Node of the node and its two inputs; when
     none is freed, OpRel on their values); `NodeValues A nodes m`; `in0`/`in1`; `NewValues A nodes op t` (push's
     requires); `shapes_kept`; `values_ok A nodes = (∀ m, NodeValues A nodes m) × shapes_kept nodes`.
  3. `GradRel A dev op t x y g p c` (by cases on op and position p), `GradClause A dev nodes id g p c`,
     `grad_plan op f` (positions in push order), `GradList`, `GradsOk A dev nodes id g out`.
  4. `with_grad`, `AccumStep`, `Accumulated old new v c` (accumulate's clause).
  5. Lemmas: in_lt, Keeps, NodeRel-keeps, NodeValues-keeps/-none/-leaf, inputs_at, get?-*, keeps-set, op_at-set,
     shapes_kept-*, values_ok-snoc / -set / -take / -nil.
- A = 2 ^ usize_bits is a parameter (a spec cannot name usize_bits; modulate's shift is `cpu_shift A shift_at`).
- values_ok is NOT a struct invariant: `set_value` replaces any node's value and `adam_update` changes a parameter's
  values in place (after backward, before reset), so a node computed from the old value no longer satisfies its
  clause; no runtime data marks such a node, and Device's derived `==` gives no fact. So every method that keeps it
  says so: `ensures { values_ok A self.old.nodes → values_ok A self.new.nodes }` (forward methods, push, param,
  input, reset, zero_grad, accumulate, local_gradients, backward); set_value and adam_update do not.
- Freed nodes (and nodes with a freed input) are exempt inside NodeRel (the freed flags are premises).

## Log
- Values.antt (definitions + lemmas) elaborates and checks: `CRATE=rt_nn ./dev.sh graph-impl-Graph-param_count` passes.
- push: requires `NewValues (2 ^ usize_bits) self.old.nodes op value` (+ the old two), ensures `values_ok A old → values_ok A new`
  (hand answer proofs/Values.antt: values_ok-snoc). Every forward method's `push-requires` and its new ensures
  (`values_ok A self.old.nodes → values_ok A self.new.nodes`) are proved by the default tactic alone, the Σ-witnesses of
  OpRel (MeanAll's factor, Reshape's shape, ScatterAdd's rows, Unpatchify's channels/h/w) included. Negative test (a
  false conjunct in OpRel's Unary, MeanFactor's n+1, Unpatchify's h ≡ w+1): all three push-requires refused.
- accumulate: ensures `Accumulated self.old.nodes self.new.nodes v.field-0 grad × (values_ok A old → values_ok A new)`
  (hand answer proofs/Values.antt).
- proofs/Invariants.antt: arena_inv = arena_core (the old conjuncts) × (values_ok A nodes0 → values_ok A nodes), nodes0
  the loop-entry state. Adding values_ok-set/-take to default_tactic broke Chain's grinds (budget): reverted; hand answers
  instead: proofs/Chain.antt (backward's 5 loop-id goals, first component now (grind default_tactic, V)), proofs/Values.antt
  (reset/zero_grad loop-i-preserved, reset returns). The inner loop (loop-var) and backward's returns: tactic alone.
- local_gradients now also ensures `self.new.nodes ≡ self.old.nodes` (tactic). Full `CRATE=rt_nn ./dev.sh` passes.
- local_gradients: ensures `... × (self.new.nodes ≡ self.old.nodes) × GradsOk (2 ^ usize_bits) self.old.device self.old.nodes id dout result`.
  Every arm of the outer match (and of Binary's inner match) ends in `return out;` (the last arm, Unpatchify, keeps the
  trailing `out`): one goal per arm, same code. The default tactic proves all arms but: the three broadcast arms
  (proofs/Grads.antt: `bcast_grads`), MatMulBatched (proofs/Grads.antt, by hand: both halves, the ta/ndim/tb branches,
  the per_batch record rebuilt with `mk_tensor`), and Add's both-inputs branch needed Tensor's clone relation.
- `enum Broadcast` is now `pub(crate)` (a spec names it); `bcast`, `reduce` ensure `BcastOf kind op a b result`,
  `ReduceOf kind x result` (tactic); `bcast_backward` ensures `BcastPushed self.now.nodes op a b dout kind out.old out.new`
  (hand answer proofs/Grads.antt, the two halves composed with BcastList-append).
- rt_tensor lib.rt: `impl Clone for Tensor` gets `ghost is_clone = { λ a b. (b.shape ≡ a.shape) × (on_cpu b.storage ≡
  on_cpu a.storage) × (cpu_values b.storage ≡ cpu_values a.storage) }`; `device()` ensures its device from the storage;
  `to_device` the device and (CPU to CPU) the values; `from_slice` its device. Tactic alone (negative tests on clone
  and to_device refused).
- Full ./dev.sh and CRATE=rt_nn ./dev.sh pass.
- ./hostbuild.sh (before the device lemmas): build completed, 4 suites PASSED, 51 + 51 axioms (93 s).
- Device lemmas (OpRel-cpu, cpu_of_leaves) added; PROVING.md row + bullet + one sentence in "The whole graph, in floats".
- FINAL (squashed commit on proofs/g3_values): CRATE=rt_nn ./dev.sh and ./dev.sh pass; ./hostbuild.sh: build completed, 4 suites
  PASSED, 51 + 51 axioms. Commit attribution: the harness's line (Claude Opus 5.5), as the earlier stages did.

## For the theorem agent: the exact predicates (crates/rt_nn/specs/Values.antt, module Rattle.rt_nn.specs.Values)
A : ℕ is the address-space size; graph.rt instantiates it as `2 ^ usize_bits` everywhere. dev : Device is `self.device`.
- `Rel_<fn>` (section 1): the ensures of ops.rt/lib.rt function <fn> as a Type-0 relation, arguments in parameter order,
  results last (`res`, or `res0 res1 ..` for a tuple; in-place `X_old X_new` in place of X). E.g.
  `Rel_unary : UnOp → Tensor → Float → Float → Tensor → Type 0` (op x p0 p1 res), `Rel_matmul : Tensor → Tensor → Bool → Bool
  → Tensor → Type 0` (a b trans_a trans_b res), `Rel_axpy_ : Float → Tensor → Tensor → Tensor → Type 0` (a x y_old y_new),
  `Rel_scatter_add_rows_ : Tensor → Tensor → Tensor → Indices → Type 0` (dtable_old dtable_new dout idx),
  `Rel_modulate : ℕ → Tensor → Tensor → ℕ → ℤ → Float → Tensor → Type 0` (A x cond scale_at shift_at base res),
  `Rel_modulate_bwd_cond A dout x cond_shape scale_at shift_at res`, `Rel_zeros shape device res`, `Rel_alias src shape res`,
  `Rel_reshape_ old new shape`. Each is "shape facts × device facts × (∀ CPU lists → lengths × kernel clause)".
- `OpRel : ℕ → Op → Tensor → Tensor → Tensor → Type 0` (A op t x y): t node value, x = value of input `in0 op`,
  y = value of input `in1 op` (= x for one-input ops). Σ-wrapped: MeanAll `(f : Float) × MeanFactor x.shape.numel f ×
  Rel_sum_all_dev x f t`; Reshape `(sh : Shape) × Rel_alias x sh t`; ScatterAdd `(rows : ℕ) × Rel_scatter_add_rows x idx rows t`;
  Unpatchify `(channels h w : ℕ) × Rel_unpatchify x channels h w p t`; Softmax `SoftRel causal x scale t`.
  `MeanFactor n f = canonicalize f ≡ F.div binary32 (rounded binary32 one32) (rounded binary32 (of_int binary32 (pos n)))`.
- `in0 in1 : Op → ℕ`; `NodeRel A op on ox oy` (Option Node of node, in0, in1: `(n.freed ≡ false) → (x.freed ≡ false) →
  (y.freed ≡ false) → OpRel A op n.value x.value y.value` when all Some); `NodeValues : ℕ → List Node → ℕ → Type 0`
  (A nodes m); `shapes_kept nodes` (unfreed: value.shape ≡ shape); `values_ok A nodes = ((m : ℕ) → NodeValues A nodes m) ×
  shapes_kept nodes`; `NewValues A nodes op t` (push's requires).
- Gradients: `GradRel : ℕ → Device → Op → Tensor → Tensor → Tensor → Tensor → ℕ → Tensor → Type 0` (A dev op t x y g p c:
  t node id's value, x y inputs' values, g dout, p position 0/1, c the contribution); helpers `Same g c`, `BinGrad`,
  `BcastGrad (BcastOf kind) (ReduceOf kind)`, `MatGradA/B`, `BatGradA/B`, `BatProdB`, `D2`. `GradClause A dev nodes id g p c`
  (reads node id, in0, in1 from nodes); `input_at op p`; `opt`; `grad_plan : Op → (ℕ → Bool) → List ℕ`;
  `GradList A dev nodes id g ps qs` (zip of positions and pairs: `q.0.field-0 ≡ input_at (op_at nodes id) p × GradClause
  ... p q.1`); `GradsOk A dev nodes id g out = GradList A dev nodes id g (grad_plan (op_at nodes id) (needs_at nodes)) out`.
- `with_grad n gr`; `AccumStep (Some g) c g' sh = Rel_axpy_ one32 c g g'`, `AccumStep None c g' sh = Rel_reshape_ c g' sh`;
  `Accumulated old new v c = (n : Node) → get_elem? old v ≡ Some n → (g' : Tensor) × (new ≡ set old v (with_grad n (Some g')))
  × AccumStep n.grad c g' n.value.shape`.
- Lemmas: values_ok-snoc/-set/-take/-nil/-regrad/-free, NodeValues-keeps/-none/-leaf, Keeps, inputs_at, in_lt,
  GradClause-of, GradList-append, bcast_grads, OpRel-cpu (`(op ≡ Leaf) ⊎ (on_cpu t.storage ≡ on_cpu x.storage)`),
  cpu_of_leaves (no node freed, leaves on the CPU → every node on the CPU), freed_at-at, lt-of-get, get?-* list lemmas.
## The clauses in graph.rt (A = 2 ^ usize_bits)
- push: requires `... × NewValues A self.old.nodes op value`; ensures `... × (values_ok A self.old.nodes → values_ok A self.new.nodes)`.
- every forward method, param, input, reset, zero_grad, backward: ensures `values_ok A self.old.nodes → values_ok A self.new.nodes`.
- accumulate: ensures `(length) × (persistent) × Accumulated self.old.nodes self.new.nodes v.field-0 grad × (values_ok ... → ...)`.
- local_gradients: ensures `(length) × (persistent) × (self.new.nodes ≡ self.old.nodes) × GradsOk A self.old.device self.old.nodes id dout result`.
- bcast_backward: `BcastPushed self.now.nodes op a.field-0 b.field-0 dout kind out.old out.new`; bcast: `BcastOf kind op a b result`;
  reduce: `ReduceOf kind x result`.
- proofs/Invariants.antt: `arena_inv = arena_core × (values_ok A nodes0 → values_ok A nodes)` (nodes0 the loop-entry state):
  backward's loop-id/loop-var carry it; the theorem gets `values_ok A` of the state after `accumulate(loss, seed)` from
  `values_ok A self.old.nodes` (accumulate's ensures) and can carry its own invariants beside it.
## Open / for the next stage
- values_ok is a hypothesis of a theorem about backward (`values_ok A self.old.nodes → ...`), not a type invariant (set_value,
  adam_update). Leaves' devices are unknown to the prover (Device's derived `==` has no clause): cpu_of_leaves takes them as a
  hypothesis.
- Result dims: Shape::d2/d3/d4 state ndim, numel, rows only; OpRel's Σ witnesses (unpatchify's channels h w, scatter_add's rows)
  are tied to the node's own shape only through the Rel's rows/numel; matmul's/attention's/permute4's output dims are not
  stated (the stage-2 note); BatGradB's per-batch dims (p's dims 1, 2) likewise.
- The theorem must also know that backward does not change the values of the nodes it has not processed (a frame property of its
  loop): values only change by freeing (value := [] d1(0), freed := true) of processed nodes; Accumulated and local_gradients'
  `self.new.nodes ≡ self.old.nodes` give it for the grads' steps.

# NOTES (g3_theorem, wave 3 stage 3): the composed float theorem on Graph::backward

## Tools
- Scratch (pure AnTT, no crate types): host /sg-pretrain/zhiyu/rattle_work/antt_scratch_w3_g3_theorem (copy of the
  w2_compose scratch); scratchpad/agents3/g3t_tools/up.sh [--check FILE] files... uploads crate spec files with
  `Rattle.rt_tensor.specs.Calculus.` renamed to `scratch.` and checks.
- Probe output of backward's goals: scratchpad/agents3/g3t_probe1.txt. Never leave *.bak files under proofs/
  (the BUILD refuses them).

## Facts found
- backward's loop records: loop-id `{ args : { self; loss }; self; self-initial; loss; id; id-initial; target }`,
  `args.self.old` = function entry, `self-initial` = loop entry (after `accumulate(loss, seed)`). loop-var adds
  `grad`, `var-iterator`, `var-iterator-initial` (the IntoIter's model is the List of pairs still to come).
- init facts: `full-seed.ensures` (seed list: length 1, every element float_of_bits binary32 1065353216, device Cpu →
  on_cpu), `assert!if-numel-eq1` (the loss value's numel is 1), `accumulate.ensures`.

## Design (decided)
- Generic part (rt_tensor, scratch-checkable): specs/Calculus/ComposeStep.antt: Compose's walk with the run's
  gradients as data: FwdComputed (leaves + fres only, fwdv given), fwd_close_f / ins_close_f, the exact bound and
  the run's local gradient at one position (at_position_f with H), processed_f (Kept from process, given t' with
  t' id = 0, t' m = t m off the pushed nodes, and an accumulation bound on the pushed ones), Kept-ext.
- rt_nn/specs/Float.antt: gvals/has_grad/vlist; FKept (Kept with t = gvals nodes, the flags = has_grad, every grad
  finite on the CPU, the frame: op/shape/needs of every node, value/freed below the loop position as on entry);
  FloatHyps (generic: any Consts K; per node FwdOkAt / BwdOkAt residual statements; alpha >= acc_err; room);
  step lemmas (skip, keep, process with GradsOk + AccSeq + free), init, final; graph.rt's ensures states
  FloatBound for any C, K; graph_float_bound instantiates K from the residual lemmas (per-op, RunHyps).

## State (end of session 1)
- PROVED (dev loops pass): `backward` ensures `BackwardRan` (specs/Walk.antt, Type 0, carried by both loops: WalkAt,
  InnerAt; answers in proofs/Chain.antt) and `FloatBound` (specs/Float.antt: every curve C, every Consts K, FloatHyps →
  every node's gradient within gamma of bwd's). `accumulate` and `local_gradients` now also ensure the device is kept.
- Generic pieces: rt_tensor specs/Calculus/ComposeStep.antt (Compose's walk one node at a time: FwdComputed,
  fwd_close_f, run_range_f, exact_local, run_local, processed_f, processed_prem, Kept-ext, kept_skip, kept_process;
  scratch-checkable), specs/Calculus/Accumulate.antt (fma1, axpy1, acc_e, acc_size, acc_step), rt_nn specs/FloatRun.antt
  (lists, gvals, GradsOkAll, SameButGrad, acc_same, acc_seq_same, acc_core, acc_one, acc_target), specs/FloatPlan.antt
  (PlanShape, plan_shape for all 55 cases, generated by scratchpad/agents3/g3t_tools/gen_plan.py from Chain's
  inp_below), specs/Float.antt (FloatHyps, FKept, fkept_init, fkept_skip, entry_ok, Bridge + bridge_zero/one/two/of,
  fkept_process, fkept_step, fkept_walk, float_bound, FloatBound, float_bound_of_run).
- specs/FloatBound.antt (DONE): consts_of (P = perturb_of), RunHyps (op-level: fwd_op / bwd_op = FwdOp / BwdOp per node on
  nodes0's values, + unfreed, values_ok, on-CPU, finite, lengths), nodefacts_of, inputs_of, graph_float_hyps (RunHyps →
  FloatHyps), graph_float_bound. NEXT: per family, prove FwdOp/BwdOp from caps (a covered-style predicate by cases on Op
  replacing fwd_op/bwd_op for covered ops) with the residual lemmas.
- FloatIface.antt: perturb_of (every Op's PerturbSem: no_range for causal softmax, permute4, LayerNorm eps <= 0, leaf),
  FwdOp / BwdOp (op-level residual statements on OpRel / GradRel). NOT yet connected: FloatHyps's FwdOkAt / BwdOkAt are
  stated on sem_at nodes0 with GradRel on nodes0's values; the next step is graph_float_bound: for consts with
  P = perturb_of (op_at nodes0 m) ..., derive FwdOkAt/BwdOkAt from FwdOp/BwdOp (transport along get_elem? nodes0 m ≡
  Some n, NodeFacts from values_ok + finiteness + lengths hypotheses), then per family prove FwdOp/BwdOp from the
  residual lemmas (ResidualUnary, ResidualBwdRowsUnary, ResidualMatMul, ...). No operation is covered yet.
- Pitfalls: where-helpers cannot see `let`s of the body (pass them, or make top-level lemmas); a `let` named Q shadows
  the `Q` module alias; Prelude's numerals in `cond b 1 0 ≡ 0` need `◌≡◌ {A = ℕ}`; `pos` is ℤ's constructor (no binder);
  sync.sh does not delete removed files on the host (ssh rm them).
