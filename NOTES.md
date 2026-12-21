# NOTES (gemm agent, branch proofs/gemm)

## Facts found
- f32x8 ops are LANE-WISE IEEE: Rattle.core.specs.Numbers.Simd: `floats result` = map forget_nan_bits lanes;
  FloatLane f32 = float binary32 with mul_add = RattleIeee.Arithmetic.mul_add (one rounding). (rattle tests/library/simd/contracts)
- RattleFloats.Proofs.FloatOps.mul_add_val f x y z X Y Z range : HasVal (F.mul_add f x y z) (fl f (val x * val y + val z))
- Kernel: axpy SIMD lane = mul_add (x lane) a (y lane); scalar tail = mul_add a (x[i]) (y[i]) (operand order differs!)
- ops.rs calls gemm/gemm_batched with alpha 1.0, beta 0.0.

## Plan
1. axpy clause (per element fma), 2. gemm_nn_serial row/elem fold, 3. gemm_nn_rows (join), 4. transpose2d, gemm,
5. gemm_batched_range/gemm_batched, 6. numeric bound of the fold (pure AnTT, scratch project).

## Status
- DONE (dev loop passes --only cpu-): axpy (FmaElement), scale_in_place (ScaleElement), gemm_row (RowCell),
  gemm_nn_serial (GemmCell = canonicalize r ≡ canonicalize (cell ...)). Files: specs/Calculus/Gemm.antt,
  proofs/GemmFloats|GemmLists|GemmLanes|GemmSimd|GemmFold|GemmRow.antt. Scratch: ~/..scratchpad/gemm_scratch (mirror).
- Code restructure: gemm_nn_serial -> loop calling gemm_row(crow, arow, b, n, k, alpha, beta); beta scaling -> scale_in_place.
- NEXT: numeric bound on gacc (scratch, pure Q), gemm_nn_rows (join closures with ensures), transpose2d + gemm, batched.
- DONE: gemm_nn_rows via join (closure requires/ensures; .lower on closure posts). proofs/GemmJoin.antt, GemmThreads.antt.
- DONE in scratch (gemm_scratch/GemmErr.antt, GemmClose.antt): cell_close_q (ℚ bound) and cell_close (ℝ, CellClose)
  for one element: CellHyp A0 B0 C0 ... → canonicalize r ≡ canonicalize (gacc alpha (ginit beta c) a b k) → CellClose.
  Bound: (k+1) 2^-23 (|βc| + |α| Σ|a b|) + 2^-149 (k + 1 + Σ|b|). Hyp: k ≤ 2^20, A0,B0,C0,kA0B0 ≤ 2^120, |α a_p| ≤ A0, |b_p| ≤ B0, |βc| ≤ C0 (c finite if β≠0).
- NEXT: move GemmErr/GemmClose into crate; value clause on gemm_nn_serial? / gemm (layouts via transpose2d); batched.
