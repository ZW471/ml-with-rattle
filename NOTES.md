# NOTES (gemm agent, branch proofs/gemm) — final state
- All GEMM-family clauses proved; `./dev.sh` passes ("rt_tensor passes its trial").
- Exact folds: FmaElement (axpy), ScaleElement (scale_in_place), RowCell (gemm_row), GemmRows (gemm_nn_serial, gemm_nn_rows),
  Transposed (transpose2d), GemmFold (gemm), BatchFold (gemm_batched_range, gemm_batched).
- Values: GemmClose / BatchClose via CellHyp → CellClose: (k+1) 2^-23 (|βc| + |α| Σ|ab|) + 2^-149 (k+1+Σ|b|).
- Files: specs/Calculus/Gemm.antt; proofs/Gemm{Floats,Lists,Lanes,Simd,Fold,Row,Err,Close,Join,Threads,Layout,Transpose,Batch,Batched}.antt.
- Scratch mirror: scratchpad/gemm_scratch (scratch.* module names), host: antt_scratch_w1_gemm.
