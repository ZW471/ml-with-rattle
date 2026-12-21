# NOTES for r_bwd_rows (wave 3 stage 1)

Task: crates/rt_tensor/specs/Calculus/ResidualBwdRows.antt: BwdRes lemmas for Op.Unary, Glu, Softmax, CrossEntropy, LayerNorm, Attention.

## Log
- Scratch: host /sg-pretrain/zhiyu/rattle_work/antt_scratch_w3_r_bwd_rows; local staging /private/tmp/claude-501/s/038583958324/scratchpad/r_bwd_rows_work/scratch_src (tocopy.sh copies crate specs with scratch. renames; push.sh; check.sh File).
- dev.sh shape ~75 s.
- Kernel reads: Unary x; Glu x; Softmax saved y (node's own value), same kernel causal or not; CE saved probs; LN x + saved mean,rstd; Attention saved weights + qkv.
- Plan: ResidualBwdRowsBase.antt (saved_bwd general lemma, row/list lemmas, real helpers), ResidualBwdRows.antt (per-op).
- softmax (non-causal) done in scratch + dev shape passes (commit WIP)
- CE done in scratch (29 decls)
- GLU done in scratch (38 decls)
- unary generic (unary_bwd_gen with abstract P, UnaryElement) done in scratch (41 decls). Per-op instances: TODO (crate-only DerivModel; could stand-in UnOp in scratch).
- Next: LayerNorm in new file ResidualBwdRowsLn.antt: ln_k formula (with J = rat (Q.inv (Q.nat cols)) total), rat_qs, ln_exact (ℚ→ℝ), clause bound, Lipschitz in (mu, rs), vjp via LnSpec.
- Clause hyps that cannot be avoided: CE p ≠ t (val p - t ≠ 0), GLU dout ≠ 0 (first gradient), unary DerivModel premises.
- LayerNorm done in scratch (ResidualBwdRowsLn, 26 decls): ln_bwd_res
- Unary instances (crate-only ResidualBwdRowsUnary.antt): neg, add_scalar, scale, relu, abs, exp, sin, square, sigmoid, silu done (dev shape passes). TODO maybe: clamp, cos, tanh, log, sqrt, rsqrt, recip, pow.
- full dev loop passes at b86672c; hostbuild1 started after clamp/log commit
- hostbuild1 PASSED (51 axioms) at b93bb39
- Attn stage A-C (kS lips, kphi_ex, kphi_lip) done in scratch (33 decls). Next: clause translation (QqG→kdq etc.), error bounds, assembly.
- Attn DONE in scratch (62 decls): attn_bwd_spec (generic S with hnin/tpf/hvj, non-causal)
