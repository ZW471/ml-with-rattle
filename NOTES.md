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
