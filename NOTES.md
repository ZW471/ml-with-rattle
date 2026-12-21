# NOTES: softmax_ce_fwd (value clauses for softmax_rows, softmax_causal, cross_entropy forward)

Branch proofs/softmax_ce_fwd (from main 6f54a6c). Host folder ml_with_rattle_w1_softmax_ce_fwd, scratch
antt_scratch_w1_softmax_ce_fwd (copied from antt_scratch_softmax: Sums, SoftmaxMath with Glue copies).

## Design
- softmax_rows -> per-row helper softmax_row(orow, row, cols, scale) (same ops, max loop by index).
- softmax_causal -> per-row helper softmax_causal_row(orow, row, cols, limit, scale) =
  softmax_row on orow[..limit], row[..limit] then fill(orow[limit..], 0.0) (zeros written after the prefix
  instead of interleaved; float ops identical, same order).
- cross_entropy: ensures SoftmaxRowsFwd ... one probs.new (inherits softmax_rows's clause at scale 1.0).
- row_loss: ensures (old NaN clause) x RowLossValue.
- Spec: crates/rt_tensor/specs/Calculus/SoftmaxFwd.antt. Clause shape NearlyF eps 0 1 F r.
- Math: main chain on an abstract row v (rounded products / logits), max m = v k*, d = fl(v - m),
  E RoundsWithin 52 exp(d), S = fsum E n; then softmax (inv, y) and loss (ln, +m, -picked).
  Scale's product rounding as a separate perturbation lemma (D = u Z + eta).

## Status
- (start) nothing proved yet.
- Scratch (local copy: ../sfscratch, pushed by ../sfscratch/push.sh to host antt_scratch_w1_softmax_ce_fwd/src;
  WIP copies in scratch_wip/): PROVED SmReal (t_exp_neg, exp_small, exp_shift), SmFloat (diff_facts, exp_term,
  nonneg_of_RoundsWithin copy, abs_tri), SmSum (qs_ext, qs_rat, qs_le_const, sum_close, sum_ge_term, to_real,
  rat_err, sum_chain: fsum of the exps finite, 1 <= Gamma, |S - Gamma| <= (13/4 n + 2) u Gamma).
- PROVED in scratch: SmReal (ratio_err, pert_err, log_close, log_small), SmSoftmax (prod_facts, pert_term,
  pert_sums, eS_small, eS_real, sm_eps_real, softmax_core: y within (5n+16+3Z)2^-24 of Rows.softmax),
  SmLoss (sum_le_n, lse_shift, abs_sub_le, ce_eps_real, loss_core: L within (5n+80+4X)2^-24 of lse - x_l).
- Next: port Sm* into crate proofs (SoftmaxFwdReal/Sum/Math.antt), then glue goals in SoftmaxFwd.antt
  (max_take/max_keep, exp loop, scale loop, returns), causal row, rows lifting, row_loss loops, cross_entropy.
