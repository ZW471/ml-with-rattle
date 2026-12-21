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
