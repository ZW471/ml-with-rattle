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
# NOTES (wave 4, f_flow): FwdOp / BwdOp for Op.Attention (causal or not) and Op.Modulate

## Plan
- rt_tensor generic helpers: specs/Calculus/FloatFlow.antt (registered at the end of Calculus.antt):
  capped_of, within_nonneg, modx_finite, modc_finite, ws_bounded, attn_grad_finite, noncausal_weight.
- NodesFlow child NodesFlow/FloatAttn.antt: attention_bwd_kernels_res (both flags; false via attn_bwd_spec +
  noncausal_weight, true = attention_causal_bwd_kernels_res).
- rt_nn: specs/FloatFwdFlow.antt (FwdCond_modulate, FwdCond_attention, kappa_*, fwd_modulate, fwd_attention),
  specs/FloatBwdFlow.antt (BwdCond_*, kappa'_*, bwd_modulate, bwd_attention); pub mod lines at the end of Lib.antt.
- No clause strengthening needed (ModOut/AttnFwdOut/AttnGradFull/CondClause have no nonzero premises).

## Conditions (why each)
- Attention: batch and token counts of the node = qkv's (d0 = q0, d1 = q1): ops::attention_fwd's clause states only
  ndim, numel, rows of its output (ops.rt off limits) and the Shape invariant (rows = d0 d1) cannot be named in a spec
  (`s.valid` is not a field there). d2 = q2 / 3 is derived (`dims_third`, the element counts; d0 = 0 vacuous via
  `attk_empty`/`attg_empty`). B <= 2^15, T, D <= 2^20, scale finite, |scale| <= 2^10 (AttnFwdHyp / AttnHyp);
  G <= 2^15 (AttnHyp's Bounded g).
- Modulate: B <= 2^20, Fine base (ModHyp), shift_at < A0 when nonnegative (cpu_shift A0 = shift_of); bwd:
  G <= 2^20 (Capped dout), T <= 2^20 (GradHyp), disjoint windows (kernel clause's condition).

## Log
- baseline: ./dev.sh shape 12 s, CRATE=rt_nn ./dev.sh 10 s (warm). No scratch project needed.
- rt_tensor FloatFlow.antt + NodesFlow/FloatAttn.antt: all lemmas pass (./dev.sh shape, negative test reported).
- rt_nn FloatFwdFlow.antt: fwd_modulate, fwd_attention pass (negative test: wrong kappa reported).
- rt_nn FloatBwdFlow.antt: bwd_modulate (p = 0, 1, absurd), bwd_attention pass (negative test reported).
- hostbuild1 (before dims refinement): build completed, 4 suites PASSED, 51 + 51 axioms.
- Refinement: dropped the d2 = q2/3 condition (derived). Full ./dev.sh and CRATE=rt_nn ./dev.sh pass.
- PROVING.md bullet appended after "The composed bound on backward's floats".

- Tidy (FloatFlow header/imports). Final: ./dev.sh and CRATE=rt_nn ./dev.sh pass; ./hostbuild.sh exit=0, build
  completed, 4 suites PASSED, 51 + 51 axioms.
- Commit attribution: the harness's line (Claude Opus 5.5), not the task text's Fable line.

## Status: DONE; nothing open.
