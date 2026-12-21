# NOTES (f_final): the concrete float bound on Graph::backward

Branch proofs/f_final (worktree of proofs/wave4b-base), host folder /sg-pretrain/zhiyu/rattle_work/ml_with_rattle_w4_f_final.
(The family agents' notes that the merge left here are in their own worktrees: agents3/f_{unary,matmul,linear,rows,flow}.)

## Facts learned
- rt_nn dev loop: `CRATE=rt_nn ./dev.sh graph-impl-Graph-check_sizes` type-checks every spec module (82 s cold, ~10 s warm);
  a full `CRATE=rt_nn ./dev.sh` re-checks graph.rt's goals against changed clauses (negative tests confirmed it).
- Tensor's ghost invariant `sized` is not a spec-level field ("record `Tensor` has no field `sized` — the fields that can be
  named here are `shape`, `storage`"), so `lengths` (every value list has its shape's numel elements) stays a hypothesis.
- Every clause of a definition by cases must have the same number of patterns: a case that binds FwdOp's/BwdOp's arguments
  uses `= λ ls ts nf r. ...`.
- Strengthening `Shape::d4` with four `item_or result.dims k 0 ≡ ...` facts pushed `ops::unpatchify`'s returns goal past
  the default tactic's step limit (also with `steps 12800000`); the list form `result.dims ≡ [ a, b, c, d ]` broke permute4
  too. Fix: a hand answer for `ops-unpatchify-returns` (proofs/OpsMovement.antt), the lengths step by step (`arith_unp`).
- A named clause `ensures dims { ... }` gives its own goal `returns-clause-dims` and the caller's fact `.ensures.dims`
  (REFERENCE.md); not used in the end (Values.antt's Rel_* restate the main clause, so the facts went there).
- Products project flat; a Σ's last component that is an abbrev application is one component (`nf.0.3` = the whole Rel).

## Done
- rt_tensor: shape.rt d2/d3/d4 state their dimensions; ops.rt transpose (and input 2-d or 3-d), permute4 (four dims),
  scatter_add_rows, patchify, unpatchify, matmul_batched (a 3-d, b 2-d or 3-d, b's batch, inner sizes equal, result dims),
  attention_fwd (output's dims 0 and 1): stronger ensures, nothing else changed in those functions. Proofs: OpsMatMul
  (d2/d3 tuple patterns, matmul_batched's six new components), OpsMovement (permute4 +4, scatter_add_rows +2, a hand
  answer for unpatchify). Default tactic for the rest.
- rt_nn Values.antt: Rel_transpose, Rel_permute4, Rel_scatter_add_rows, Rel_patchify, Rel_unpatchify, Rel_matmul_batched,
  Rel_attention_fwd restate the new conjuncts (appended last, so the families' projections stay).
- FloatBwdMatMul.antt: BwdCond_matmul_batched no longer asks `ta ≡ false` for a shared b; bwd_bmm_a proves the transposed-a
  shared-b case (the product t is [nb, M, K] by its clause; BatchA's transposed form; finiteness through the transpose and
  bA1); bwd_bmm_b's indices into the shared clause shifted by one. Negative test reported.
- crates/rt_nn/specs/FloatFinal.antt (registered last in rt_nn specs/Lib.antt):
  - §1 caps for the batched product and attention; shape lemmas from the node's clause (transpose_nd, transpose_dims,
    perm4_dims/permute4_dims, scatter_cols, patchify_batch, unpatchify_dims, bmm_shape_rel/bmm_shape, attention_sizes);
    FwdCond_of / kappa_of / BwdCond_of / kappa'_of by cases on Op (Leaf: ⊤, 0); fwd_of, bwd_of.
  - §2 alpha_c S = 2^-22 S + 2^-148 (alpha_c-ok), consts_concrete, Dc / Gc / gamma_c, FloatCovered A0 nodes0 persistent L B M D G
    (each node's conditions where its margin M m - D m is positive; backward only at nodes that need a gradient).
  - §3 ConcreteHyps, needs_of_input, on_cpu_c (cpu_of_leaves), nodefacts_c, concrete_float_hyps (FloatHyps built directly so
    BwdOkAt's needs premise exempts the nodes without needs_grad; the margin's sign from half_pos).
  - §4 graph_float_bound_concrete, FloatBoundConcrete, concrete_bound_of_run, vel_near, deriv_near, graph_float_chain_concrete.
- graph.rt: backward's ensures gains `× FloatBoundConcrete (2 ^ usize_bits) ...` (+ its ghost import); rt_nn proofs/Chain.antt
  answers it with concrete_bound_of_run.
- FloatIface.antt header comment fixed; docs/PROVING.md: status row, composed-bound bullet rewritten with the final statement
  and hypothesis list, stale family sentences fixed, the "whole graph, in floats" item rewritten.
- Negative tests (each refused): alpha_c with 2^-23; a false transpose dims conjunct in Rel_transpose (Grads.antt, graph.rt
  transpose and local_gradients fail); a wrong index in the new bwd_bmm_a case; backward's answer without the new component.

## Open
- `lengths` (Tensor's `sized`, not nameable in specs), `finite`, `leaves_cpu`: run-time facts kept as hypotheses.
- Cross-entropy labels natural numbers (`FwdCond_ce`): ops::cross_entropy asserts it in an inline loop, its clause does not
  state it (a loop invariant would be needed).
- The sign caps 0 ≤ B, 0 ≤ G (products, gather): no lemma that the walk's bounds are nonnegative (PerturbSem has no sign fields).
- Nothing evaluates gamma_c for a given model.

## Verification
- hostbuild (before the last comment-only changes): exit 0, 538 actions, 4 suites PASSED, 51 + 51 axioms.
