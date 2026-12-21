# NOTES (polish): removing derivable hypotheses from the concrete float bound

Branch proofs/polish (worktree of proofs/final-base), host folder /sg-pretrain/zhiyu/rattle_work/ml_with_rattle_w4_polish.
Committed with the work, as the other agents did (the merge drops it).

## Facts learned
- `CRATE=rt_nn ./dev.sh graph-impl-Graph-check_sizes` type-checks every rt_nn spec module in ~5 s warm (78 s cold);
  a negative test (a false `refl` appended to a new module) was refused, so the loop does check new modules.
- New spec modules are registered by `pub mod X` in crates/rt_nn/specs/Lib.antt (order = dependency order); the
  BUILD has no srcs list.
- `val` of a non-finite float is 0, so FwdRes (a bound on `vals`) never gives finiteness: finiteness needs its own
  lemmas (`*_fin` in ResidualUnary/ResidualRows, `matmul_out_finite`, `matmul_batched_out_finite`; none for the sums,
  the index maps, scatter_add, attention, modulate).
- The forward family lemmas (FwdOp) never read the output's finiteness (NodeFacts index 5); FloatBwdRows (softmax
  backward) does, on the saved output.

## Plan / status
1. (task 1a) lengths for non-leaf nodes: DONE in specs/FloatLengths.antt (`len_of_op` by cases, `lengths_of_leaves`
   induction like cpu_of_leaves); ConcreteHyps.lengths -> lengths_leaves (leaves only); FloatFinal `lengths_c`.
2. (task 4) stale comments: FloatIface header was already fixed by f_final; fixed FloatBwdLinear (header, §7, §9, §11,
   §12), FloatFwdLinear (header, unpatchify), FloatFwdMatMul (header) which said the clauses do not state dimensions.
3. (task 1b) finiteness for non-leaf nodes: DONE. ComposeStep `FwdComputedTo` (fres below a bound) + `run_range_to`;
   FloatIface `NodeFactsP P` (P in the output-finiteness slot; NodeFacts = P := AllFinite ts, NodeFactsF = P := ⊤; the
   helpers that read NodeFacts take `{P : Type 0}` and old call sites still elaborate) and `FinOp` (NodeFactsF, 0 < M,
   Range → AllFinite ts); `fin_<op>` beside every `fwd_<op>` (residual layer: ResidualLinear §10 moved-fin/transpose/
   gather/sums/scatter, ResidualPermute permute4_fin, ResidualMove patch fins, ResidualFlow modulate_fin/attention_fin,
   NodesFlow/ResidualFlow *_fwd_fin); FloatFinal `fin_of` by cases, `finite_step`/`finite_below`/`finite_c` (strong
   induction; the domain from the range gives mean n ≥ 1, permute4's permutation, attention's token/heads, modulate's
   windows). No new condition in FloatCovered. ConcreteHyps: `finite_leaves`, `lengths_leaves` for
   (m < persistent) ⊎ (ar ≡ 0), the arena's leaves. Negative test: dropping the ar ≡ 0 case is refused.
4. (task 2) cross-entropy labels: DONE. ops.rt cross_entropy ensures gains `length labels ≡ rows` and every label in
   [0, cols) (the gather/scatter form); loop `for &l in labels.values()` gets `ops-cross_entropy.loop-l` in
   proofs/Invariants.antt (fields of the loop state: this-call, args, logits, labels, rows, cols, l-iterator,
   l-iterator-initial, target; the iterator is a list: `drop k l-iterator-initial ≡ l-iterator`); proofs/OpsRows.antt:
   `ops-cross_entropy-loop-l-preserved` by hand (drop_cons_z; the cast `l as usize < cols` → `l <ℤ pos cols` by the
   default tactic), the returns tuple gains two `grind default_tactic`. Negative test (bound cols - 1) refused.
   Values.antt Rel_cross_entropy appends the two facts (.7, .8); FloatFwdRows' ce_clause_of pattern widened to 9.
   FloatFinal: `FwdCaps_ce` (FwdCond_ce but the labels) for both FwdCond_of and BwdCond_of; `ce_labels` from the
   node's clause via `index-at to_nat`. (A name clash: importing Integer's `pos` shadows variables named pos; use
   `use RattleIntegers.Integer as Int`.)
5. (task 3) sign caps: DONE but one. FloatFinal `BwdCaps_matmul`, `BwdCaps_matmul_batched`, `BwdCaps_gather` drop
   0 ≤ B / 0 ≤ G; bwd_of derives them inside the residual (binding the BwdOp arguments): `sign_of_within` from the
   operands' range (B) or the upstream bound gw (G) when there is a coordinate; with no operand coordinate, the
   family lemma at B' = 0 (`matmul_perturb-range`/`matmul_batched_perturb-range` with `within_none`, `cap_at_zero`
   for the shared operand's cap) and a vacuous BwdRes (nin p = 0, `pos2_zero`); gather with an empty output: lemma
   at G' = 0, then no index → `gather_kappa_none` (ring), no column → vacuous. Left: `d0 (d1 d2) ≡ 0 → 0 ≤ G` of the
   batched product (operand gradients are sums of no terms with a 2^-149 underflow term each; kappa' at G < 0 can be
   below it). Not done: the global Gat ≥ 0 (needs JB, LJ ≥ 0 for every family's perturbation data, kappa'_of ≥ 0 by
   cases, and B ≥ 0 at nodes without operand coordinates).

## Final hypothesis list (ConcreteHyps after the polish)
1. arena: persistent ≤ length, ordered, flags_ok, sizes_ok; values_ok.
2. loss < length, numel_at L ≡ 1. 3. no gradient on entry. 4. no node freed. 5. dev ≡ Cpu.
6. leaves_cpu: every node of op Leaf on the CPU.
7. finite_leaves, 8. lengths_leaves: for the parameters and the nodes without inputs only ((m < persistent) ⊎ ar ≡ 0).
9. consistent, 10. range (B m, M m), 11. 0 < M m, 12. Din + Din ≤ M, 13. leaves exact.
14. FloatCovered: caps only, plus 0 ≤ G at a batched product with an empty output.
15. room (Sat ≤ 2^125).

## Verification
- CRATE=rt_nn ./dev.sh and ./dev.sh pass (full loops) at every step; negative tests: weakening finite_leaves,
  a false label bound in cross_entropy's ensures, a false refl in a new module — each refused.
- ./hostbuild.sh (final): exit 0, proved build 538 actions (first run) / 47 re-run, 4 suites PASSED, 51 + 51 axioms;
  rt_nn verdict regenerated after the last FloatFinal sync.
