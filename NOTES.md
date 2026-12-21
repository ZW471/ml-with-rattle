# NOTES f_rows (wave 4): FwdOp / BwdOp for Softmax (plain, causal), CrossEntropy, LayerNorm

## Files
- crates/rt_nn/specs/FloatFwdRows.antt: FwdCond_softmax / kappa_softmax (plain + causal), FwdCond_ce / kappa_ce,
  FwdCond_layernorm / kappa_layernorm; fwd_softmax, fwd_softmax_causal, fwd_ce, fwd_layernorm.
- crates/rt_nn/specs/FloatBwdRows.antt: BwdCond_softmax / kappa'_softmax (plain + causal), BwdCond_ce / kappa'_ce,
  BwdCond_layernorm / kappa'_layernorm; bwd_softmax, bwd_softmax_causal, bwd_ce, bwd_layernorm.
- registered after FloatBound in rt_nn specs/Lib.antt's module list.
- crates/rt_tensor/specs/Calculus/NodesCausal/Perturb.antt (pub mod Perturb in NodesCausal.antt):
  softmax_causal_perturb + softmax_causal_perturb-range; FloatIface's softmax_perturb_of true line switched to it
  (+ one import line after the NodesRows import).
- Clause strengthenings (3):
  - SoftmaxFwdElement (specs/Calculus/SoftmaxFwd.antt): third conjunct 0 <= val r <= 1; proved in
    proofs/SoftmaxFwdMath.antt (softmax_unit, fold_inv, fl_near_one, fl_le_one, fl_ge_one, le_one_of_RW52,
    ge_one_of_RW52, fl_unit_up, made_val), wired in proofs/SoftmaxFwd.antt cpu-softmax_row-returns.
  - CrossEntropyElement (specs/Calculus.antt): two new conjuncts CrossEntropyClose (Nearly 2^-22 2^-148 in every case,
    for p in [0,1], plus val r = 0 when p - t = 0); proved in proofs/CrossEntropyBwd.antt (ce_close) with
    proofs/CrossEntropyClose.antt (ce_close_err, registered after CrossEntropyBwd's re-export in proofs/Lib.antt).
  - residual on it: ResidualBwdRows.antt section 2b (ce_close_err, ce_branch_close, ce_elem_close, ce_bwd_close_spec,
    ce_bwd_close_res), inserted before the GLU section.
- cpu.rt: doc comments of softmax_row and cross_entropy_bwd only (no code change).

## Log
- all 8 lemmas proved; full ./dev.sh and CRATE=rt_nn ./dev.sh pass; negative tests reported in each new file.
- hostbuild started (see dev_output in report).

## Open / notes for the merge
- FloatIface.antt's header comment (lines 2-4) and PROVING.md's previous bullet still say the causal softmax has no
  PerturbSem (left: append-only / one-line rule).
- LayerNorm with eps <= 0 (perturb_of gives no_range): not covered (no exported lemma that no_range's Range is empty).
- Commit attribution: the harness's line (Claude Opus 5.5), not the task text's Fable line.
