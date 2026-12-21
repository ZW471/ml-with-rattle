# Proving ml-with-rattle

This page says what "proved" means for this repository, exactly which claims the build checks, and what
cannot be proved with Rattle as it stands. The rule throughout: the README claims only what `bazel build`
checks. No GPU kernel, launch or allocation changed for the proofs, so the measured GPU numbers stay valid;
the CPU reference kernels that were reshaped for the proofs compute the same values in the same order,
which the CUDA-versus-CPU parity test and the gradient checks confirm.

For three concrete bugs that tests missed, a Triton kernel that silently overwrites a neighbouring
tensor, the 32-bit index overflow PyTorch fixed in 2019, and a scatter with an edge past the last node,
each next to the compiler refusing the same mistake in Rattle, see the
[proofs page](https://zw471.github.io/ml-with-rattle/proofs.html#bugs) of the site.

## What Rattle can prove

Rattle has two layers of guarantees.

1. **A verdict.** A crate or program built with `proved = True` (the default of Rattle's rules) is
   checked by the compiler and the AnTT proof checker to have **no undefined behaviour for any input
   and any thread schedule**: no out-of-bounds write, no use after free, no double free, no data race,
   no uninitialized read. Code in Rattle's Rust dialect (`.rs` files, or `.rt` files with
   `#![dialect(Rust)]`) needs no contracts for this: its arithmetic, indexing and casts are checked at
   run time, so a bad index or an overflow aborts the process instead of corrupting memory, and the
   proof covers the rest. Such a verdict says the program is *safe*; it may still panic, loop, or
   compute the wrong number.
2. **Contracts.** A `.rt` file in the dialect may also carry `requires`, `ensures`, `#[never_panics]`
   and ghost invariants written in AnTT, Rattle's proof language. `requires` and `ensures` are checked
   at every call the compiler sees; `#[never_panics]` on a dialect function is a proof that none of its
   run-time checks can ever fire, that is, that no index is ever out of bounds and no integer operation
   ever overflows. Specifications live in `specs/`, loop invariants and answers to open goals in
   `proofs/`. A clause sees a `usize` as a natural number, a `Vec<f32>` as a list, and a float as
   `Float`, about which the default tactic proves nothing.

A program that calls C, as this one calls cuBLAS and the CUDA kernels, gets a **conditional verdict**:
the imports' declared types and contracts are axioms, printed in full in `NAME.verdict.axioms`, and the
verdict holds if every axiom does. A `safe fn` with no clause is assumed to be safe at any arguments,
to return valid values of its types, and not to exit.

## What is proved

| Claim | Status | How it is checked |
|---|---|---|
| Every Rattle crate and example is free of undefined behaviour | **Proved** | `bazel build //...` with `proved = True` everywhere (`crates/*/BUILD.bazel`, `examples/examples.bzl`, `tools/*/BUILD.bazel`); each binary gets `NAME.verdict` |
| The assumptions are explicit | **Proved** | `NAME.verdict.axioms` lists the 51 C entry points of `cuda/rtcuda.cu` with their types; nothing else is assumed |
| The tests are proved too | **Proved** | `rattle_test` harnesses build with `proved = True` and `axioms = ["rt_tensor"]` |
| Shape rules are compile-time obligations | **Proved** | `Shape` carries an invariant (the element count is the product of the dimensions, and rows times cols); every CPU kernel in `cpu.rt` has a `requires` clause on its slice lengths and shape rules, and every call in `ops.rs` is proved to meet it. `Tensor` carries an invariant too: on the CPU the storage holds exactly `numel` values |
| The CPU reference kernels never index out of bounds or overflow | **Proved**, one exception | `#[never_panics]` on every kernel of `cpu.rt`, the GEMM family with its fork-join splits and the attention kernels included. `permute4` keeps its lengths as a contract but its index bound as a run-time check (see below) |
| The autograd arena keeps its discipline | **Proved** | `Graph` carries an invariant: the parameters are the first `persistent` nodes, every node's inputs are earlier nodes, no parameter is ever freed, every parameter needs a gradient and is a leaf, every operation's `needs_grad` flag is the or of its inputs', and every node's recorded shape agrees with its operation and its inputs' shapes. `push` requires that an operation's inputs exist and that its flag is what they give, checks the sizes at run time, and ensures that the new node has the operation it was given (so `param` appends a leaf), `reset` is proved to truncate to the parameters, and `backward`'s loops carry the invariant |
| No NaN out of finite inputs for cross-entropy and Adam | **Proved** for one element of Adam and one row of the loss, under stated ranges for Adam | `cpu::adam_step`, one element of Adam: with the inputs in stated ranges (magnitudes up to 2^30, rates in [0, 1], a second moment in [0, 2^60], eps in [2^-30, 2^30]) every intermediate value is finite, so the three results are finite, hence not NaN, and the second moment stays non-negative. `cpu::row_loss`, one row of the cross-entropy: with finite logits and a non-empty row, `ln s + m - picked` is not NaN. Both are hand-written proofs in `crates/rt_tensor/proofs/` from Rattle's IEEE library; nothing else is claimed about floats (see below for what is not) |
| The backward formulas are derivatives | **Proved** over the reals for every unary op, GLU, a softmax row, a cross-entropy row, a LayerNorm row and one head of attention, coordinate by coordinate and along any differentiable curve of the inputs | `crates/rt_tensor/specs/Calculus/`: each backward formula, read over AnTT's real numbers, is proved to be the derivative of its forward formula (`DerivAt` from `reals.Analysis`), with the kinks of ReLU, `abs` and clamp excluded; `Curves.antt` restates every op along a curve of all its inputs at once (the form that composes through a graph) and composes two layers; `Attention.antt` does the same for attention's dQ, dK and dV; the build checks these theorems |
| `backward` computes the gradient of the loss | **Proved** over the reals, for every operation of the graph | `crates/rt_nn/specs/Chain.antt`'s `graph_chain_rule`: for a graph with the arena's invariants (exactly those `Graph` carries, among them that every parameter is a leaf and that every node's sizes agree with its operation), along any differentiable curve of the parameters (inputs fixed, every other node its operation's real formula on its inputs, divisors and logarithms' arguments in their domains, a `permute4`'s entries a permutation of the four axes, ReLU, `abs` and clamp away from their kinks at the point), the loss has the derivative that the gradients `backward` leaves on the parameters give, dotted with the parameters' velocities. The gradients are those of a real model of `backward`'s walk (`Arena.antt`'s `bwd`: the seed on the loss, the nodes from the loss down, each handing its inputs the local gradients of `Nodes*.antt`), and `backward`'s loop invariant carries that model's invariant (`ChainAt`), so the build checks the induction along the loop itself; the float tensors are related to the real model only by the kernels' clauses above |
| The unary kernels compute those formulas | **Proved** for all 18 unary ops, both ways, with a stated rounding error each | `un_scalar` and `un_deriv` carry clauses (`ForwardModel`, `DerivModel`) that say, op by op, how the f32 result relates to the real formula: exactly, as the correctly rounded value, within a part in 2^e, or (where a subtraction cancels, and for `powf`'s rounded exponent) a mixed absolute-and-relative bound; `unary_bwd` is proved to write the rounded product of the upstream gradient and that derivative value in every element |
| `powf`'s derivative is sharp where its exponent is exact | **Proved**, and in general within a part of the exponent's own rounding error | `DerivModel`'s `Pow` case, for a positive `x`, a `p0` of magnitude at most `2^10` and a finite result, each part plus `2^-139`: within a part in `2^22` of `p0 x^e` for the exponent `e = fl(p0 - 1)` that the kernel computes; within a part in `2^22` of the derivative `D = p0 x^(p0 - 1)` itself where `e = p0 - 1`, which holds for every whole `p0` of magnitude at most `2^23` and every `p0` from 1/2 to `2^23` (`specs/Calculus/PowExponent.antt`); within `(4 + 301 abs(p0 - 1)) 2^-24` of `D` relatively for any `p0`; and, as before, within `2^-5` of `D` relatively. Proved from the library's `powf` clause and two roundings (`proofs/PowDerivative.antt`) |
| The GLU, cross-entropy, softmax, LayerNorm and attention backward kernels compute their formulas | **Proved**, element by element, for the whole slice | `glu_bwd`, `cross_entropy_bwd`, `softmax_rows_bwd`, `layernorm_rows_bwd` and `attention_bwd` carry clauses (`GluElement`, `CrossEntropyElement`, `SoftmaxRowsGrad`, `LayerNormBwdElement`, `AttnGradFull`) on every element they write: within a part in 2^21 of `d σ(b)` and a mixed bound for `d a σ(b)(1 - σ(b))`; within a part in 2^22 of `dout / rows * (p - [c = label])`; for a softmax row of `n` columns, within `(n + 4) 2^-23` of the size of the terms of `s y_c (g_c - Σ_j g_j y_j)` plus an underflow part; for a LayerNorm row, within `(n + 10) 2^-23` of the size of the terms of `rs (g_c - mean g - xhat_c mean (g xhat))` plus an underflow part; for attention with `t` tokens and heads of `dh` columns, every query and key gradient within `(6 t + 3 dh + 15) 2^-24` of the size of its terms and every value gradient within `(2 t + 2) 2^-24` of the size of its terms, each plus an underflow part, of the bilinear maps `dS K`, `dS^T Q` and `P^T G` with `dS` the softmax backward of the saved weights; proved through loop invariants over the rows and columns (and, for attention, over the batch items, heads and query rows) and a proved bound on the rounded sum of `n` floats (`proofs/Sums.antt`; for attention its general form `dot_gen`, `proofs/AttentionSums.antt`) |
| The data-movement kernels move every float where they say, and `scatter_add_rows` adds within a stated error | **Proved**, element by element, for the whole output | `transpose2d`, `transpose_batched`, `permute4` (for any permutation with which it returns), `patchify` and `unpatchify` (and their image and plane helpers) and `gather_rows` carry clauses (`Transposed`, `TransposedBatched`, `Permuted4`, `Patchified`, `Unpatchified`, `Gathered`, `specs/Calculus/Movement.antt`, which writes out each index map) that every output element is the input element at its mapped position, the same float; `scatter_add_rows` adds, and its clause (`ScatterAdded`) says that with at most `2^20` indices and every element of the source rows and of the table finite and at most `2^64` in magnitude, every table element ends finite, with the value of the kernel's fold of rounded additions (its old value, then the source rows that name its row, in order) and within `2 n 2^-24` of the size of its terms plus `2 n 2^-150` of the exact sum, for `n` indices; proved through invariants on every loop (the positions written so far hold their floats, the others the old ones) and, for the eight-lane addition, the lane facts of `f32x8` |
| The elementwise kernels compute their IEEE operations, and `glu` its formula | **Proved**, element by element, for the whole slice, the 8-lane SIMD paths included | `binary`, `binary_scalar`, `binary_bcast_row`, `binary_bcast_col` and `binary_bcast_mid` carry the exact float equation `BinElement` (`specs/Calculus/Elementwise.antt`) on every element: for finite operands the element is the IEEE sum, difference, product or quotient of its two operands (for a quotient, of a divisor other than 0); `add_in_place` writes the IEEE sum of the old element and `x[i]`, and `axpy` the IEEE fused multiply-add `a x[i] + y[i]`, rounded once, for finite operands; `unary` writes in every element what `ForwardModel` says of `un_scalar`'s result for its input, its SIMD lanes included; `glu` writes `a σ(b)` to within `2^-21 |a| σ(b) + 2^-150`, finite, for a finite `a` and a finite `b ≥ -64` (`GluForward`). Rattle's core library specifies every `f32x8` operation lane by lane, and the proofs read each lane |
| The reduction kernels compute their sums | **Proved**, for every element they write | `sum_all`, `reduce_rows` (sum, mean, maximum, sum of squares), `reduce_cols_sum` and `reduce_mid_sum` carry clauses (`SumAllNear`, `ReduceModel`, `ColsSum`, `MidSum` in `specs/Calculus/Reductions.antt`) that relate each result to the exact real sum of its inputs: for at most `2^20` terms, each finite and at most `2^50` in magnitude, the result is finite and within `ε Σ_k |x_k| + τ` of `Σ_k x_k`, with `ε = n 2^-24` and `τ = n 2^-149` for a column sum over `n` rows and a sum over the middle axis of length `n`, and `ε = (n + 136) 2^-27` (about `(n / 8 + 17) 2^-24`) and `τ = (n + 10) 2^-149` for `sum_all` and a row's sum, which add eight SIMD lanes over the blocks of eight, then the lanes in order, then the rest; a row's mean (`n ≥ 1`) is within `(n + 152) 2^-27` of the mean of the magnitudes plus `2^-145` of the exact mean, its sum of squares within `(n + 2) 2^-24` of the exact sum of squares (measured against itself) plus `n 2^-148`, and the maximum of a row of finite values, not empty, is one of the row's floats and no value of the row is above it. `sum_all` also states the fold in its own order exactly (`SumAllValue`) |
| The GEMM family computes its products | **Proved**, element by element, for both layouts of each operand, every batch item and both fork-join splits | `gemm`, `gemm_batched` and their helpers (`gemm_nn_rows`, `gemm_batched_range`, `gemm_nn_serial`, its row `gemm_row`, `scale_in_place`, `axpy`, `transpose2d`) carry clauses (`specs/Calculus/Gemm.antt`): every element of C is the float of its fold (`GemmFold`, `BatchFold`): beta C to start (exactly 0 when beta is 0, C itself when beta is 1, the rounded product otherwise), then for p = 0, 1, … one fused multiply-add, rounded once, of the rounded factor alpha op(A)[i, p] and op(B)[p, j], skipped where that factor is 0; and with at most 2^20 terms, alpha and beta finite, every \|alpha op(A)[i, p]\| at most A0, every op(B)[p, j] finite and at most B0, \|beta C[i, j]\| at most C0 (C finite where beta is not 0), and A0, B0, C0 and k A0 B0 at most 2^120, every element is finite and within `(k + 1) 2^-23 (\|beta C\| + \|alpha\| Σ_p \|op(A)[i, p] op(B)[p, j]\|) + 2^-149 (k + 1 + Σ_p \|op(B)[p, j]\|)` of `beta C + alpha Σ_p op(A)[i, p] op(B)[p, j]` (`GemmClose`, `BatchClose`), op(A) and op(B) read through `NodesMatMul.lay_at`, each batch item's operands at its offsets |
| The forward softmax and cross-entropy kernels compute their formulas | **Proved**, element by element over the whole slice, row by row for the loss and for the mean over the rows | `softmax_rows`, `softmax_causal` and `cross_entropy` carry clauses (`SoftmaxRowsFwd`, `SoftmaxCausalFwd` in `specs/Calculus/SoftmaxFwd.antt`) and `row_loss` a value clause beside its NaN clause (`RowLossValue`): for a row of `n ≤ 2^20` finite inputs `x_j` and a finite scale `s` with every exact product `|x_j s| ≤ Z ≤ 2^20`, every output is finite and within `(5 n + 16 + 3 Z) 2^-24` of `exp(s x_c) / Σ_k exp(s x_k)` over the reals (`Rows.softmax`), and within `(5 n + 16) 2^-24` when the scale is exactly 1; a causal row's masked entries are exactly `+0`, and when the whole row satisfies the hypotheses its unmasked prefix satisfies the same clause as a row of its own; `cross_entropy`'s `probs` carry `softmax_rows`' clause at scale 1.0, so within `(5 n + 16) 2^-24`; for `n ≤ 2^20` finite logits of magnitude at most `X ≤ 2^20` and a label `k < n`, a row's loss is finite and within `(5 n + 80 + 4 X) 2^-24` of `ln Σ_j exp x_j - x_k` (`log` of `reals.Analysis.Log`); and the mean `cross_entropy` returns, over `0 < rows ≤ 2^20` such rows of `cols` logits with every label inside its row, is finite and within `(5 cols + 80 + 4 X + (2 rows + 2)(2 X + 23)) 2^-24` of `NodesRows.ce_loss`, the mean of the rows' cross-entropies (`CrossEntropyMean`). Proved through the loops' invariants (the running maximum, the fold of the exponentials, the scaled elements) and over ℝ (`proofs/SoftmaxFwd*.antt`, `CrossEntropyFwdMath.antt`, `CrossEntropyMeanMath.antt`, `CrossEntropy.antt`, `CrossEntropyFwd.antt`) |
| The attention forward kernel computes the softmax of the scaled scores and the weighted values | **Proved**, element by element, for every saved weight and every output, under stated ranges | `attention_fwd` carries the clause `AttnFwdOut` (`specs/Calculus/AttentionFwd.antt`), read off its row helper `attention_row` (`RowFwdOut`): with at most `2^20` tokens and channels, every `qkv` entry finite and at most `2^15` in magnitude and the scale finite and at most `2^10`, for every batch item, head and query row `i` (seeing the `n` tokens `0..i` when causal, all `t` otherwise), every saved weight past the `n` tokens is 0, and every other one is finite, in `[0, 1]` (the range the backward clause's `AttnHyp` asks of the weights), and for every bound `M` on the sizes `|s| Σ_e |Q_ie K_je|` of the row's scores within `(24 dh + 7 n + 100) 2^-24 (1 + M) P_ij + 2^10 ((2 dh + 7) 2^-24 (1 + M))² + 2^-125` of `P_ij`, the softmax over the reals of the scaled scores `s Q_i · K_j` (`Rows.softmax`); every output column `c` of the head is finite and within `(30 dh + 11 n + 128) 2^-24 (1 + M) Σ_j P_ij |V_jc| + (2^11 ((2 dh + 7) 2^-24 (1 + M))² + 2^-124) Σ_j |V_jc| + 2^-128` of `Σ_j P_ij V_jc`; both also in the uniform shape `ε C + τ`, with `2^6 (2 dh + 7) 2^-24 (1 + M)` and `2^7 (2 dh + 7) 2^-24 (1 + M) Σ_j |V_jc|` in place of the squares. The second-order term covers the scores' own rounding when it is large; proved through the error analysis of the scores (`dot_gen`), the subtraction of the maximum and the library's `exp` (`exp_near` over the reals), the fold of the exponentials and its rounded inverse, and the output fold (`proofs/AttnFwdScore.antt`, `AttnFwdExp.antt`, `AttnFwdSoftmax.antt`, `AttnFwdReal.antt`, `AttnFwdRow.antt`, `AttnFwdOut.antt`), loop invariants over the row's four loops (`AttnFwdLoops.antt`) and the kernel's three (`AttnFwdKernel.antt`) |
| The LayerNorm forward, `modulate` and its condition gradient compute their formulas | **Proved**, element by element, under stated ranges | `layernorm_rows`, `modulate` and `modulate_bwd_cond` (and `sum_all`, whose clause names its lane-wise order) carry clauses on every value they write: each is the IEEE result of the kernel's own operations, and for finite inputs of magnitude at most 2^20, rows and token counts of at most 2^20 and a normal `eps` of magnitude at most 2^20, within a stated mixed bound of the exact formula: the mean, 1 / sqrt(variance + eps) and (x - mean) / sqrt(variance + eps) of a LayerNorm row, x (base + scale) + shift for `modulate`, and the token sums of g x and of g for its condition gradient (a position in both windows excepted); "Derivatives" below has the bounds |
| The graph's tensors satisfy the op layer's clauses, node by node, and so do the gradients `backward` hands on | **Proved**, as a property every method but `set_value` and `adam_update` keeps (not a type invariant: those two change values in place) | `crates/rt_nn/specs/Values.antt`: `values_ok` says that every node whose value and inputs' values are not freed satisfies the whole `ensures` of the op-layer function its forward method called, on its value and its inputs' values (`OpRel`), and keeps the shape it was made with; `push` requires the new node's clause, which the default tactic proves in every forward method from the op layer's contracts, and `push`, every forward method, `param`, `input`, `reset`, `zero_grad`, `accumulate`, `local_gradients` and `backward` ensure that `values_ok` before implies `values_ok` after. `local_gradients` ensures `GradsOk`: its list names exactly the inputs that need a gradient, in the order its arm pushes them, and every gradient satisfies the `ensures` of the functions its arm called, on the upstream gradient and the saved tensors; `accumulate` ensures `Accumulated`: the node's new gradient is the fused multiply-add of 1.0, the contribution and the old gradient, element by element, or the contribution reshaped, and nothing else changes |
| The f32 gradients `backward` leaves are within an explicit bound of the derivative, given each kernel's residual | **Proved** for every operation, with every kernel's residual a hypothesis (the next row derives them) | `crates/rt_nn/specs/Float.antt`: `backward` ensures `BackwardRan` (its result is a run of `Walk.antt`'s relational model of its loop: the seed, then for each node from the loss down a skip, a parameter's gradient put back, or `local_gradients`' pairs handed to `accumulate` one by one and the value freed) and `FloatBound`: for every curve C of the graph's values on entry and every constants K of `Compose.antt`, under `FloatHyps` every node's gradient after `backward` (the real values of its f32 list, 0 for none) is within `gamma` of the gradient the real model `bwd` leaves, which `graph_chain_rule` proves is the derivative of the loss along C. `FloatHyps`: the arena's invariants, the loss of one element, no gradient on entry, the graph's device the CPU, the exact model at C.t0 in the range (B m, M m) of each node's perturbation data with positive margins `Din + Din <= M`, the leaves' values the model's, every forward kernel within `kappa m (Din m)` of its formula on its input lists (`FwdOkAt`), every backward kernel's gradient for an input that needs one a finite CPU list of the input's size within `kappa'` of the local gradient for any finite upstream gradient of the node's size and shape at most the walk's bound (`BwdOkAt`), `alpha` at least `2^-22 S + 2^-148`, and the sizes accumulated at most `2^125`. The proof carries Compose's `Kept` along `backward`'s loop step by step (`ComposeStep.antt`, `FloatRun.antt`, `FloatPlan.antt`, `Calculus/Accumulate.antt`) |
| The f32 gradients `backward` leaves are within an explicit bound of the derivative, every kernel's residual derived from its clause | **Proved** for every operation, on the CPU, under stated caps on the sizes, bounds and parameters | `crates/rt_nn/specs/FloatFinal.antt`: `backward` also ensures `FloatBoundConcrete`: for every curve C of the graph's values and every ranges `(B m, M m)` of its nodes' exact inputs, under `ConcreteHyps` (the arena's invariants and the graph's clauses, a loss of one element, no gradient and no node freed on entry, the CPU, every leaf on the CPU, every value finite and of its shape's size, the exact model in range with its margins and the leaves exact, every node's conditions `FloatCovered`, and the accumulated sizes at most `2^125`) every node's f32 gradient is within `gamma_c` of the real model's, Compose's recursion with the constants `consts_concrete`: each node's `kappa` and `kappa'` its operation's explicit constant at the range and gradient bound the walk offers there, and `alpha = 2^-22 S + 2^-148`. `graph_float_chain_concrete` adds the derivative of the loss along any curve of the parameters. Every residual is its family's lemma (`FloatFwd*.antt`, `FloatBwd*.antt`) on the node's clause; the shape facts the families asked for come from the op layer's clauses, which now state the results' dimensions |
| Proving does not change the measured performance | **Checked** | The GPU path is unchanged. The proved builds link a verdict image of their own; run back to back on one GPU, the proved GPT and MLP binaries time the same within noise, and the CPU-only MLP path runs 3 to 5% slower. The CPU GEMM is unchanged except that its thread-count heuristic uses saturating multiplication |

So the claim the README makes is: *every line of Rattle in this repository is proved memory-safe by the
compiler, with the C shim's 51 entry points as the only, printed, assumptions; the CPU reference kernels,
which define what the GPU must compute, are proved never to index out of bounds or overflow, every shape
rule is a compile-time obligation on every call the compiler sees, the autograd arena's discipline is a
proved invariant, two numeric facts hold of the reference kernels (an Adam step on inputs in stated
ranges gives finite results, and a row's cross-entropy loss of finite logits is not NaN), the backward
formulas of the unary ops, GLU, softmax, cross-entropy, LayerNorm and attention are proved to be the
derivatives of their forward formulas over the reals, the unary, GLU, cross-entropy, softmax, LayerNorm
and attention backward kernels are proved to compute those formulas to within a stated rounding error,
element by element, and over the reals `backward` is proved to leave on the parameters the gradient of
the loss along any differentiable curve of the parameters, for every operation of the graph.*

## What is proved, in detail

### Shapes and preconditions

- `crates/rt_tensor/src/shape.rt` (dialect, with contracts). `Shape` keeps `dims`, `ndim`, `numel` and
  `rows` with the invariant `1 ≤ ndim ≤ 4`, `numel = product (take ndim dims)`, `rows = product (take
  (ndim - 1) dims)` and `numel = rows * dims[ndim - 1]`. `new` computes the counts with checked
  multiplication and is proved to establish the invariant (its loop has an invariant in
  `proofs/Invariants.antt`); `ndim`, `dims`, `numel`, `cols`, `rows`, `same`, `leading`, `with_cols`
  and the constructors `d1`..`d4` have `ensures` clauses, and the accessors are `#[never_panics]`.
- `crates/rt_tensor/src/lib.rt`. `Tensor` has the invariant "CPU storage holds `numel` values"; `zeros`,
  `full`, `from_vec`, `from_slice`, `to_device`, `reshape`, `alias`, `reshape_`, `fill_` and the
  crate-private `output` are proved to keep it and to return the shape they were given. `Indices` has
  `ensures` on `len` and `values`.
- `crates/rt_tensor/src/cpu.rt`. Every kernel has a `requires` clause stating the lengths of its slices
  in terms of its size arguments (and the shape rules it needs: `0 < cols` for the causal softmax,
  `h * (d / h) = d` for attention, the strides of a batched GEMM, the windows of a modulation). The
  checks that `ops.rs` performs on the public API (shapes come from data) are what discharges them: the
  proof shows that after the assert the kernel's contract holds. Three kernels take their size arguments
  in a form that states the rule directly: `modulate` takes the shift window as an `Option`, `patchify`
  takes the patch counts beside the image size, and `gather_rows`/`scatter_add_rows` take the table's
  row count and require every index to be in range, which `rows_in_range` checks once and whose result
  is a proved fact about the list of indices. The public `scatter_add` op, a segment sum over a
  data-dependent index, is built from these two kernels: the index range is the one run-time check, and
  under it the kernel is proved never to write outside its slices, for any `rows` and `cols`.

### The CPU reference kernels

- Every kernel of `cpu.rt` is `#[never_panics]`, except `permute4`. In this dialect every index and
  every `+`, `*`, `-` and `/` is a run-time check, so the mark is a proof that none of them can fire.
- The SIMD loops (`binary`, `unary`, `axpy`, `sum_all`, the serial GEMM) carry the invariant `i ≤ n` in
  `proofs/Invariants.antt`; `transpose2d` carries the length of the vector it fills; the modulation
  kernel carries its running base index. Every other kernel was reshaped so that each loop level works
  on a slice of the level above (a batch item, a head, a token, a plane, a band of rows, a row), and a
  slice `&x[k * S..(k + 1) * S]` of a slice of length `K * S` with `k < K` is what the default tactic
  proves on its own.
- The fork-join GEMM (`gemm_nn_rows`, `gemm_batched_range`) is proved too: `split_at_mut` and
  `thread::join` cost no extra proof lines beyond the recursive calls' contracts.
- Arithmetic that cannot be bounded by a slice's length (`m * n * k` for the thread-count heuristic)
  uses `saturating_mul`; the decision it feeds is the same wherever the plain product would not overflow.
- `permute4` is the exception: the bound of `x[base + o3 * step]` holds because `perm` is a permutation
  of `0..4`, which `ops::permute4` checks at run time; proving it needs the mixed-radix argument for the
  24 permutations, which the tactic does not do. Its lengths are a contract; the index stays a checked
  index, so a bad call aborts and never touches memory.
- Floats carry no claims beyond the two clauses under "Numerics" below and the clauses of the unary and
  backward kernels under "Derivatives": the kernels' arithmetic is otherwise checked for memory safety only.

### The autograd arena

- `crates/rt_nn/src/graph.rt` (dialect, with contracts). `Graph` has the invariant `persistent ≤ nodes.len()
  × ordered nodes × unfreed_below persistent nodes × flags_ok nodes × needs_below persistent nodes
  × leaves_below persistent nodes × sizes_ok nodes`: the
  parameters are a prefix, every node's inputs (`specs/Lib.antt`'s `inputs_below`, one case per `Op`
  variant) are nodes below its own index, none of the first `persistent` nodes has been freed, every
  operation's `needs_grad` flag is the or of its inputs' flags (`needs_from`, one case per variant; a
  leaf's flag is free), every parameter needs a gradient, every parameter is a leaf (`leaves_below`,
  with `set`/`take`/append lemmas like `needs_below`'s), and every node's sizes agree with its operation
  (`sizes_ok`, in `specs/Chain.antt`: `size_rule`, one case per variant, read from the shape each node
  records when it is made, `Node::shape`, which outlives the value that `backward` frees; with `set`,
  `take` and append lemmas like `flags_ok`'s). `push` checks the new node's rule at run time
  (`check_sizes`: one arm per variant, the same products `ops.rs` has just checked, so it can fail only
  for an input that `backward` freed; the default tactic proves 25 arms from their asserts, and
  `proofs/Sizes.antt` the `permute4` arm, whose entries are read by index), requires that the operation's
  inputs exist and that its flag is what they give, which each forward method proves from having
  indexed them and computed the flag, and ensures that the new node's operation is the one it was given
  (`op_at`); `param` is proved to extend the prefix by one leaf; `reset` is proved
  to leave exactly `persistent` nodes; `backward`, `reset` and `zero_grad` carry the invariant through
  their loops (`proofs/Invariants.antt`); every method that changes a node's gradient or value is proved
  to keep the operation, the flag and the freed flag it does not touch (`specs/Lib.antt`'s lemmas on
  `set`, `take` and append). The flags matter for the chain rule: a node without `needs_grad` depends
  on no parameter, so dropping its contribution, as `backward` does, loses nothing.
- What this gives: a gradient is complete before `backward` propagates it (the order), the optimizer's
  parameters keep their values through `backward` (the prefix is never freed), and `reset` drops exactly
  the step's nodes. A reshape's alias refers to an earlier node (the order); that its owner is still
  alive when the alias is read follows from the same walk (an alias has the higher index, so `backward`
  frees it first), but that is a property of the forward-backward-reset protocol, not of the type, and
  is not stated as a contract.

### Numerics

Rattle's floats have an IEEE semantics in AnTT (`RattleIeee`), every f32 operation in the dialect comes
with its IEEE value as a fact, and `RattleFloats` gives a finite float its value as a rational, with
rounding as a monotone function `fl` on the rationals. The two clauses below are proved on that basis, by
hand, in `crates/rt_tensor/proofs/Numerics.antt` and `Loss.antt` (the lemmas) and `Adam.antt` and
`CrossEntropy.antt` (the goals). The default tactic proves nothing about floats; it did, however, close
the invariant of the maximum loop of `row_loss` on its own.

- **Adam, one element.** The body of `adam`'s loop is the helper `cpu::adam_step(p, g, m, v, lr, b1, b2,
  eps, wd, c1, c2) -> (m', v', p')`, the same eighteen operations in the same order. Its `ensures`: if
  `|p|, |g|, |m|, |lr|, |wd|, |c1| ≤ 2^30`, `0 ≤ v ≤ 2^60`, `0 ≤ c2 ≤ 2^30`, `0 ≤ b1, b2 ≤ 1` and
  `2^-30 ≤ eps ≤ 2^30` (as IEEE comparisons, so every input is finite), then `m'`, `v'` and `p'` are
  finite and `0 ≤ v'`. The proof tracks a power-of-two bound on the magnitude of every intermediate
  value (`Sized`): a bound passes through `+`, `-`, `*`, `/` and `sqrt` by `RattleFloats`'s `*_val`
  lemmas and the monotonicity of `fl`, and a power of two is a value of the format, so rounding leaves
  the bound alone; the signs of the second-moment chain follow from `fl` being odd. The ranges are
  needed: *finite inputs alone do not give a NaN-free step.* In f32, `m = f32::MAX` with `c1 = 2^30`
  makes `mi * c1` infinite; a gradient of `2^100` then makes `vi`, so the root and the denominator,
  infinite too, and `inf / inf` is a NaN; with a small gradient instead the update is infinite, and
  `lr = 0` gives `0 * inf`, a NaN. In both cases every input is finite, the rates are in [0, 1], `v ≥ 0`,
  `c2 ≥ 0` and `eps > 0` (checked in f32 arithmetic). The ranges are generous for any real training run
  (about 10^9), but they are hypotheses, and the clause is an implication, so `adam` itself keeps its
  contract and owes nothing at the call.
- **Cross-entropy, one row.** The body of `cross_entropy`'s loop over rows is `cpu::row_loss(row, label)
  -> f32`: the maximum `m` of the row, then `s`, the sum of `exp(v - m)` over the row, then
  `s.ln() + m - picked`; the same operations in the same order (the two loops now run over indices
  instead of an iterator). Its `ensures`: if every logit of the row is finite and the row is not empty,
  the result is not NaN. The proof: the maximum is `-inf` before the first logit and finite after it;
  each `v - m` is a number, so `exp` of it is a number or `+inf` with the sign `+` (never `-0`), and the
  sum of two such values is one again, so `s` stays one (a loop invariant, `Plus s`); `ln` of a value
  that is at least `+0` is a number or an infinity (`ln (+0) = -inf`); adding the finite `m` and
  subtracting the finite `picked` keeps that. The `exp` and `ln` models of Rattle's library
  (`Rattle.core.specs.Numbers.Elementary`, with `OfExponentials` and `OfLogarithms`) give exactly the
  sign and NaN facts this needs; no model fact was missing.
- **What is not claimed.** Both clauses are per element and per row. `adam` has no slice-level clause
  (it would need the hypotheses for every element and a loop invariant over the arrays), and
  `cross_entropy` has none: a row's loss may be `±inf` in principle (an `exp` can overflow, `ln` of a sum
  that overflowed is `+inf`), and a sum of row losses of unlike infinite signs would be a NaN, so the
  mean over rows is not covered. No magnitude bounds are proved for the loss, nothing about the GPU
  kernels (C), and nothing about the floats of the other kernels beyond the clauses under "Derivatives"
  below, which bound the unary and backward kernels' errors. The README's row says exactly this.
- **Run time.** Nothing changed at run time: the helpers are the loop bodies, extracted, with the same
  operations in the same order, and the optimized build inlines them; the CUDA kernels, launches and
  allocations are untouched, so the measured GPU numbers stand. The parity test and the gradient checks
  pass, as before.

### Derivatives

The claim "a backward kernel is the derivative of its forward" has two layers, and the repository
proves them separately: the mathematics, over AnTT's real numbers, and the floating point, as a
relation between each kernel's f32 result and its real formula. Both are checked by `bazel build`.

- **The mathematics** is in `crates/rt_tensor/specs/Calculus/` (`Basic`, `Sigmoid`, `Softmax`,
  `Piecewise`, `Unary`, `Rows`, `LayerNorm`, `Attention`), proved from AnTT's `reals` library, which is axiom-free
  and part of every crate's logic: `reals.Analysis.Partial` has the derivative at a point of a
  function on a domain, `DerivAt f x h d`, with the sum, product and chain rules and the derivatives of
  `exp`, `log`, `sqrt`, `pow`, `sin`, `cos` and `1 / x`. For each unary op, the forward formula read
  over the reals has the backward formula as its derivative at every point of its domain: `neg`, `exp`,
  `log` (x > 0), `sqrt` and `1 / sqrt x` (x > 0), `x * x`, `x * p0`, `x + p0`, `powf` (x > 0), `sin`,
  `cos`, `1 / x` (x ≠ 0), the sigmoid `1 / (1 + exp (-x))` (derivative `s * (1 - s)`), SiLU `x *
  sigmoid x` (derivative `s * (1 + x * (1 - s))`), `tanh` as `sinh / cosh` (derivative `1 - t * t`),
  and the piecewise ones away from their kinks: ReLU (1 above 0, 0 below), `abs` (±1), clamp (1
  strictly between the bounds, 0 strictly outside). GLU's two partial derivatives are proved
  (`glu_a_deriv`, `glu_b_deriv`). For the row kernels the statement is the one-variable form of the
  gradient: with every other coordinate fixed, the weighted output `Σ_j g_j softmax(x)_j` of a row of
  `n` logits has, as a function of the i-th logit, the derivative `scale * y_i * (g_i - Σ_j g_j y_j)`
  (`softmax_vjp`, with `y` the softmax of the row and the kernel's exact formula); the cross-entropy of
  a row, `ln Σ exp - x_label`, has the derivative `y_i - [i = label]` (`ce_row_vjp`); and LayerNorm's
  weighted output, with the row's other sums as constants, has the derivative `rs * (g_i - mean g -
  xhat_i * mean (g * xhat))` (`layernorm_core`, under the hypothesis that the variance plus eps is
  positive). The maximum that the kernels subtract before `exp` cancels in the reals, so the theorems
  are about the formulas without it.
- **The floating point** is in `crates/rt_tensor/specs/Calculus.antt`: `ForwardModel op p0 p1 x r` and
  `DerivModel op p0 p1 x r` say, op by op, how the result `r` of `un_scalar` and of `un_deriv` relates to
  the real formula at the real value of `x`, and both functions carry them as `ensures` (one goal per
  `match` arm, through an explicit `return`); the `sigmoid` helper has its own clause, `SigmoidModel`,
  which is all the arms that call it see. Four kinds of relation occur. *Exact*: the result is the
  formula's value as a rational (`-x`, ReLU as `max x 0`, `abs`, clamp as `min (max x p0) p1`; the
  derivatives of `neg`, `x * p0` and `x + p0`, and of ReLU, `abs` and clamp away from their kinks).
  *Correctly rounded* (`Rounds binary32 y r`: `r` is the f32 nearest to the real `y`): `x * x`, `x * p0`,
  `x + p0`, `1 / x`, and the derivatives `2 * x` and `1 / x` of `x * x` and `ln`. *Within a part in 2^e*
  (`RoundsWithin binary32 e y r`: `r` is the rounding of a rational within `2^-e` of `y`, relatively):
  with `e = 52`, the relation Rattle's own library states for its elementary functions, `exp`, `sin`,
  `cos`, `ln` (as `log` of the real), `tanh` (as the library's `tanh`, which `specs/Calculus/Unary.antt`
  proves is the one whose derivative it takes) and `powf` (as `pow` of the real, for `x > 0` and an
  exponent other than 0), and the derivatives `exp`, `cos` and `-sin`; with `e = 2000`, `sqrt` (the IEEE
  root is the rounding of a 2271-place root, `proofs/GlueSqrt.antt`); with `e = 23`, `1 / sqrt x` and the
  derivatives `0.5 / sqrt x` and `-1 / (x * x)`, one division after one rounded operand; with `e = 22`,
  the sigmoid `1 / (1 + exp (-x))`, and with `e = 21`, `x * sigmoid x` and the Rsqrt derivative
  `-0.5 * r * r * r` (five roundings, the `-0.5 *` proved exact). *Nearly* (`Nearly ε τ c y r`: `r` is
  finite and its value is within `ε c + τ` of `y`, a mixed absolute-and-relative bound measured against
  the size `c` of the terms before a cancellation) for the three formulas that subtract nearly equal
  values: the tanh derivative `1 - t * t` is within `2^-21` of `1 - tanh² x` absolutely (`c = 1`); the
  sigmoid derivative `s * (1 - s)` is within `2^-20 σ + 2^-149` of `σ (1 - σ)`; the SiLU derivative
  `s * (1 + x * (1 - s))` is within `2^-20 σ (1 + |x|) + 2^-148` of `σ (1 + x (1 - σ))`. The hypotheses
  are finiteness of the inputs; for the rounded ones that the exact result is not zero (a `-0` is not a
  rounding); for everything through the sigmoid, `Tame x`: `-64 ≤ x`, so that `exp (-x) ≤ 3^64` cannot
  overflow (the kernel is right well below that, but a bound on `exp` over the reals is what the proof
  has); for the Rsqrt derivative that `x` is normal and at most `2^124`, and for `-1 / (x * x)` that
  `2^-63 ≤ |x| ≤ 2^63`, so that no intermediate product leaves the normal range, where a rounding's error
  is relative. `powf`'s derivative `p0 * x.powf(p0 - 1.0)` rounds its exponent before `powf` sees it,
  which moves the result by the factor `x^(fl(p0 - 1) - (p0 - 1))`, so its clause is a set of `Nearly`
  bounds (the bullet on `powf` below): for `x > 0`, `|p0| ≤ 2^10` and a finite result, within
  `2^-22 |D| + 2^-139` of the real derivative `D = p0 x^(p0 - 1)` wherever the exponent `p0 - 1.0` is
  exact (every whole `p0`, every `p0` from 1/2 up), and within `(4 + 301 |p0 - 1|) 2^-24 |D| + 2^-139`
  of it for any `p0`, which is at most `2^-5` (`proofs/PowDerivative.antt`). `unary_bwd`'s clause
  (`BackwardElement`) says that every element of `dx` is the IEEE product of the upstream gradient and
  a value `d` that `DerivModel` describes. Every one of the eighteen unary ops has both clauses. The
  error analyses are in
  `proofs/Glue.antt` (the relative-error algebra and the error algebra of the mixed bounds),
  `proofs/Reals.antt` (bounds on `exp`, `tanh` and the sigmoid over the reals), `proofs/Chains.antt`
  (the sqrt step and the three cancellation chains), `proofs/Steps.antt` (a step's value), and the goal
  answers in `proofs/SigmoidKernel.antt`, `ForwardCompound.antt` and `DerivCompound.antt`.
- **`powf`'s derivative, sharp.** The kernel computes `p0 * x.powf(p0 - 1.0)`: the exponent is
  rounded to `e = fl(p0 - 1)` (`pow_exponent` in `specs/Calculus/PowExponent.antt`), the library's `powf`
  is within a part in `2^52` of `x^e` and rounds, and the product with `p0` rounds once more.
  `DerivModel`'s `Pow` case has four parts, for a finite `x > 0`, a finite `p0` with `|p0| ≤ 2^10` and a
  finite result `r`, with `D = p0 x^(p0 - 1)`, each with `2^-139` for the underflow of the two roundings:
  `r` is within `2^-5 |D|` of `D` (the bound kept from before; the proof reaches about 0.018, from the
  exponent's error of at most `1026 2^-24` and `|ln x| ≤ 150`); against the exponent the kernel computes
  it is sharp, within `2^-22 |p0 x^e|` of `p0 x^e` (`pow_value_err`: `2^-23` and a little more);
  where that exponent is exact, `val e = val p0 - 1`, it is within `2^-22 |D|` of `D` itself; and for
  any such `p0` it is within `(4 + 301 |p0 - 1|) 2^-24 |D|` of `D` (`pow_deriv_err_gen`: the same chain
  as the first part with the exponent's error kept as `2^-24 |p0 - 1|` plus the underflow error). The
  exponent is exact whenever `p0 - 1` is a value of binary32 (`pow_exponent_of`), in particular for
  every whole `p0` with `|p0| ≤ 2^23` (`pow_exponent_whole`) and every `p0` from `1/2` to `2^23`
  (`pow_exponent_half`, Sterbenz's argument: `p0 - 1` is a whole number of the finer of the steps of
  `p0` and of 1, and at most `p0` in size). Those lemmas are in `specs/` so that another crate can use
  them; `pow_deriv_whole` and `pow_deriv_half` in `proofs/PowDerivative.antt` show the use, so a caller
  with `x^2`, `x^3`, `x^-1` or `x^0.5` gets the part in `2^22`. For other exponents, such as `0.1` or
  `-0.7`, `p0 - 1.0` is inexact, and the factor `x^(e - (p0 - 1))` is the kernel's own error, which the
  last part bounds.
- **Two row kernels, element by element.** `glu_bwd`'s loop body is the helper `glu_elem_bwd(a, b, d)
  -> (d * s, d * a * s * (1.0 - s))` with `s = sigmoid(b)`, the same operations in the same order; its
  clause `GluElement` says that for a tame `b` and a finite nonzero `d` the first gradient is within a
  part in `2^21` of `d σ(b)`, and for finite `a`, `d` with `|d a| ≤ 2^127` the second is within
  `2^-20 |d a| σ(b) + 2^-148` of `d a σ(b) (1 - σ(b))`, the cancellation of `1.0 - s` measured against
  `|d a| σ(b)`; `glu_bwd` itself is proved, with invariants over both loops and the row's mutable
  subslices, to write such a pair at every position (`proofs/GluBackward.antt`, `GluSlices.antt`).
  `cross_entropy_bwd` writes `f * (probs[i] - target)` with `f = dout / rows as f32`; its clause
  `CrossEntropyElement` says that for `rows ≤ 2^24` (so the cast is exact), a finite `dout` with a
  normal quotient `dout / rows`, a finite non-negative `p` and a nonzero exact difference, every element
  is the rounding of a rational within a part in `2^22` of `dout / rows * (p - t)`, with `t = 1` in the
  label's column and `0` elsewhere, for a label that is not negative (`proofs/CrossEntropyBwd.antt`,
  invariants over both loops).
- **The two row kernels that sum.** `softmax_rows_bwd` and `layernorm_rows_bwd` sum `n` rounded terms
  before the per-element formula, so their clauses carry the sum's error. Each kernel's row body is a
  helper (`softmax_row_bwd`, `layernorm_row_bwd`), the same operations in the same order, and the sum
  is stated as the fold `fsum` of `specs/Calculus/Folds.antt` (`+0`, then one rounded addition per
  term). `proofs/Sums.antt` proves, by one induction over ℚ, that the fold of `n` finite floats is
  finite and within `((1 + u)^n - 1) Σ|x_k| + (1 + u)^n n 2^-150` of the exact sum, with `u = 2^-24`
  (`fsum_close`), and the same for a sum of rounded products (`dot_close`); for `n ≤ 2^20` terms of total
  magnitude at most `2^100` that is `2 n u Σ|x_k| + 2 n 2^-150` (`fsum_close_simple`). A softmax row's
  clause (`SoftmaxRowGrad`, `specs/Calculus/SoftmaxGrad.antt`) says that for `n ≤ 2^20` columns, finite
  `g_j` and scale `s` of magnitude at most `2^50` and finite `y_j` of magnitude at most 1 (a softmax
  output), every element is finite and within `(n + 4) 2^-23 |s| |y_c| (|g_c| + Σ_j |g_j y_j|) +
  2^-149 (1 + (2n + 2) |s| + |g_c| + Σ_j |g_j y_j|)` of `s y_c (g_c - Σ_j g_j y_j)`, the formula of
  `softmax_vjp` over the reals; the difference `g_c - dot` can cancel, so the error is measured against
  the size of the terms before the cancellation. A LayerNorm row's clause (`LayerNormBwdElement`,
  `specs/Calculus/LayerNormBwd.antt`), stated on the rational values, says that for `n < 2^20` columns
  and `mu`, `rs`, `g_j`, `x_j` finite and at most `2^20` in magnitude, every element is finite and
  within `(n + 10) 2^-23 C + τ` of `rs ((g_c - M1) - X_c M2)` with `X_j = (x_j - mu) rs`, `M1 = Σ g_j /
  n`, `M2 = Σ g_j X_j / n`, the formula of `layernorm_core`, where `C = |rs| (|g_c| + A + |X_c| B)` is
  the size of the terms before the two cancellations (`A`, `B` the means of `|g_j|` and `|g_j X_j|`) and
  `τ = 2^-120 (1 + |rs|) (1 + |X_c|) (1 + A + B)` matters only near the subnormal range. Both kernels
  are proved to write such elements in every row: the row's two loops carry the fold so far and the
  elements so far as invariants (`proofs/Invariants.antt`), and the kernel's loop over rows lifts the
  row's clause through the mutable subslice's facts (`proofs/SoftmaxMath.antt`, `SoftmaxGrad.antt`;
  `LayerNormErr.antt`, `LayerNormRow.antt`, `LayerNormBwd.antt`, `LayerNormRows.antt`).
- **Along a curve.** `specs/Calculus/Curves.antt` restates every op's theorem for inputs that all move
  at once: each input is a curve `t ↦ x t` with a velocity `v` at `t0`, and the op's output has, at
  `t0`, the derivative that the backward formula dotted with the velocities gives (`curve_exp`,
  `curve_sigmoid`, ..., `curve_glu`, `softmax_curve`, `ce_curve`, `layernorm_curve`); the ops with a
  domain need the curve to stay in it, and the kinks are excluded as before. Since the output is again a
  curve with a known velocity, the next op applies to it: `unary_softmax_curve` composes a unary op on
  every coordinate with a softmax row. This is the form the chain rule through the whole graph uses.
- **Attention, over the reals.** `specs/Calculus/Attention.antt` models one head of one batch item: `n`
  tokens of width `m`, the scores `Q_i · K_j`, the weights `P` as the softmax of the scaled scores
  (`Rows.softmax`), the output `P V`, and the weighted output `Σ_i Σ_e G_ie O_ie` for an upstream gradient
  `G`. The backward the kernel computes is written as the softmax backward composed with the two bilinear
  maps: `dP = G V^T`, `dS_ij = s P_ij (dP_ij - Σ_k dP_ik P_ik)` (the vector-Jacobian product of
  `Rows.softmax_vjp`, row by row), `dQ = dS K`, `dK = dS^T Q`, `dV = P^T G`. `attention_dV`, `attention_dQ`
  and `attention_dK` prove that each is the derivative of the weighted output when one entry of `V`, `Q`
  or `K` varies and the others stay fixed (`DerivAt` in one variable, through `softmax_curve` for a row
  whose scores all move affinely, `softmax_vjp` for a column of scores, and the sums' algebra), and
  `attention_curve` restates the whole thing along a curve of `Q`, `K` and `V` at once: the derivative is
  `Σ dQ · vQ + Σ dK · vK + Σ dV · vV`, the form that composes through a graph. The finite sums needed Fubini
  (`sum-swap`) and the one-hot sum, proved there from `reals.Field.Sum`.
- **Attention, the kernel.** `attention_bwd` sums rounded terms over the head's columns (`dP`), over the
  tokens (`dot`, `dQ`) and across the query rows (`dK`, `dV`, which accumulate while the kernel walks the
  rows), so its clause is built in three layers. The row helper `attention_row_bwd` (one query row of one
  head, the same operations in the same order, with `row_dot` for the dot products and `axpy_into` for
  the accumulations, each with its own clause) is proved to turn the batch item's gradients into exactly
  what `RowOut` in `specs/Calculus/AttentionBwd.antt` says: every token's value window of the head gains
  the rounded product `W_ij y_c` by a rounded addition, its key window gains the rounded product
  `dS_ij q_ic` the same way (or keeps its float where `dS_ij` is zero, which the kernel skips), row `i`'s
  query window ends at the fold `Σ_j dS_ij k_jc`, and every other position keeps its float; `dS_ij` is the
  float that the three rounded operations of `(scale W_ij) (dP_ij - dot_i)` give, with `dP_ij` and `dot_i`
  the folds `fsum`. The kernel's three loops (batch items, heads, query rows) carry
  the state of every head's three windows (`HeadDone`, `HeadZero`, `HeadPart`): the windows of the heads
  done hold the final folds, those not yet reached hold the zeros `fill` wrote, and the current head's
  key and value windows hold the folds over the rows done so far. The kernel's clause (`AttnGradFull`)
  says that under `AttnHyp` (at most `2^20` tokens and channels, every token and output gradient finite
  and at most `2^15` in magnitude, every weight at most 1, the scale at most `2^10`) every gradient
  written has the value of its fold, and that value is within the stated error of the exact formula
  (`WithinQ`, `WithinK`, `WithinV`): for a query or key gradient `(6 t + 3 dh + 15) 2^-24` of the size of
  its terms (`Σ_j |s W_ij| (Σ_e |G V| + Σ_k Σ_e |G V| |W|) |K_jc|`, the terms before the cancellation in
  `dP_ij - dot_i`) plus the underflow parts `2^-147 Σ_j (1 + Σ_e |G V| + Σ_k Σ_e |G V| |W|) |K_jc|`,
  `2^-105 |s| Σ_j |K_jc|` and `2^-128`, and for a key gradient the same with the sums over the query rows
  `i` and `|Q_ic|` in place of `|K_jc|`; for a value gradient `(2 t + 2) 2^-24 Σ_i |W_ij G_ic| + 3 t 2^-150`. The error
  chain (`proofs/AttentionErr.antt`) is the dot-product bound `dot_gen` of `proofs/AttentionSums.antt`
  (a general form of `Sums.dot_close`: `n ≤ 2^20` terms bounded by `A` and `B` with `n A B ≤ 2^123`) at
  each of the five sums (`dP`, `dot` and `dV` directly, `dQ` and `dK` through `acc_err`), with the softmax
  backward step `dS_err` in between, over ℚ. The lifting is in
  `proofs/AttentionRow.antt` (the goals of `fill`, `row_dot` and `axpy_into`), `proofs/AttentionLoops.antt`
  (the row helper's four loops, two levels of lending for the windows), `proofs/AttentionKernel.antt` (the
  three loops of the kernel) and the pure lemmas `Splices.antt`,
  `AttentionRowMath.antt`, `AttentionGlobal.antt` (the row's folds on its slices are the kernel's folds on
  its lists) and `AttentionKernelMath.antt`. What the clause does not say: nothing when `d < h` (then
  `d = 0` by the kernel's divisibility contract, every slice is empty and the clause holds vacuously), and
  nothing outside the stated ranges, which every model here meets by a wide margin.
- **The reductions.** `sum_all`, `reduce_rows`, `reduce_cols_sum` and `reduce_mid_sum` add floats with one
  rounding per addition, so their clauses are about folds over ℚ: `qfold s x` (`specs/Calculus/Reductions.antt`)
  is the value of the partial sums from a start of value `s`, each the rounding `fl` of the previous one plus the
  next term. `sum_all` keeps eight SIMD lanes: in a goal an `f32x8` is the list of its eight lanes, `splat` is
  `replicate 8`, `from_slice` is `take 8` of the subslice, `a + b` and `+=` give `map canonicalize r ≡ zip_with
  add a b`, `copy_to_slice` puts the lanes in front of `drop 8` of the slice, and `reduce_sum` is `canonicalize r
  ≡ foldl add (-0) lanes`, a left fold from `-0`. So `sum_all`'s order is three folds (`lane`: lane `l` sums
  `x[l], x[8 + l], ...` over the `k` whole blocks; `head`: the eight lanes in order; `tail`: the `t < 8` terms
  past the blocks), and its loops carry their values (`LanesAt`, the fold `tail` so far; `proofs/ReductionLanes.antt`).
  The bound is Jeannerod and Rump's argument for a recursive sum, by one induction over ℚ (`fold_tight`,
  `proofs/ReductionTight.antt`): a partial sum is a value the format holds (`Held`), so rounding it plus a term
  that is small against the sum so far costs at most that term (`RattleFloats.Proofs.Held.fl_nearest`), and a
  larger term pays `u` of the sum, which the term covers; from a start within `E0` of `S0`, `n ≤ 2^22` terms stay
  within `E0 + n u (C + Σ|x|) + 2 n η` of `S0 + Σ x`, with no factor `(1 + u)^n`. A plain fold is then within
  `n 2^-24 Σ|x| + n 2^-149` (`fold0_tight`); `sum_all`'s lanes, their sum (`head_tight`, with the blocks
  reindexed, `qs_blocks`) and its tail compose to `(n + 136) 2^-27 Σ|x| + (n + 10) 2^-149` (`simd_tight`); the
  mean adds one rounded division by the exact `n as f32` (`mean_tight`) and the sum of squares the rounded squares
  (`sq_tight`). The cruder `(1 + u)^n` bounds (`proofs/ReductionSums.antt`) keep every partial sum below `2^127`,
  so every addition is the rounding of the exact sum, and `proofs/ReductionReal.antt` turns each rational bound into
  the clause's real one. Three kernels were reshaped, with the same operations in the same order: `reduce_rows`
  calls `reduce_row` (a `match` with an explicit `return` per arm), whose loops moved into `row_max` and
  `row_sumsq`; `reduce_cols_sum` fills with the crate's `fill`, whose clause is plain; `reduce_mid_sum` calls
  `reduce_cols_sum` on each outer block, which adds the same terms to the same zeros. `add_in_place`, eight lanes
  then one at a time, has a clause per element (`AddElement`: the rounding of `y[e] + x[e]`,
  `proofs/ReductionAdd.antt`), which the column and middle sums lift through their loops (`proofs/Reductions.antt`,
  `ReductionMid.antt`). The hypotheses are what the bounds need: at most `2^20` terms (rows, middle length or row
  length) of magnitude at most `2^50`, so that no partial sum overflows; the mean needs a row that is not empty, the
  maximum finite values. `sum_all_dev`'s factor is applied in `ops.rs`, outside the kernels, and its one extra
  rounding is not stated.
- **The GEMM family, element by element.** `gemm`'s serial product walks a row of C with SIMD: the
  f32x8 operations reach a goal lane by lane (`Rattle.core.specs.Numbers.Simd`: `floats (lanes r) ≡
  zip_with3 lane.mul_add …`, every lane one IEEE operation on the elements at its position), and no lane
  is ever summed into another, so every element of C sees one sequence: its start, then one fused
  multiply-add per term in the order of p. The row body moved into `gemm_row` and the beta scaling into
  `scale_in_place`, the same operations in the same order. The clauses state a float up to its canonical
  NaN (`FmaElement`, `ScaleElement`, `RowCell`, `GemmRows`: a lane may carry any NaN's bits), and the SIMD
  lane's `x * a + y` and the scalar tail's `a * x + y` meet through the commutativity of `mul_add`'s
  factors (`proofs/GemmFloats.antt`). The fold is `gacc` (beta C from `ginit`, then `gstep`: skip a zero
  factor, else `mul_add`, one rounding of the exact `f b + s`); `axpy`'s and `scale_in_place`'s loops keep
  `Done` below the index and `Kept` from it (`proofs/GemmLists.antt`, `GemmLanes.antt`, `GemmSimd.antt`),
  `gemm_nn_serial` lifts the row's clause through the lent row (`GemmFold.row_lift`, `GemmRow.antt`), the
  fork-join splits carry it through their closures' clauses, which `thread::join` returns
  (`GemmJoin.rows_join`, `GemmBatch.batch_join`, `GemmThreads.antt`, `GemmBatched.antt`), and `gemm` reads a
  transposed operand through `transpose2d`'s clause (`Transposed`: entry (c, r) of the result is entry (r, c)
  of x), so its folds are the folds with `NodesMatMul.lay_at`'s layouts (`GemmLayout.antt`,
  `GemmTranspose.antt`). The error (`proofs/GemmErr.antt`, by one induction over ℚ like `Sums.sum_inv`):
  the fold of fused multiply-adds from a start `s0` is within `((1 + u)^k - 1)(|s0| + Σ_p |f_p b_p|) + (1 +
  u)^k k η` of `s0 + Σ_p f_p b_p`; the start is within `u |beta c| + η` of `beta c` (exact for beta 0 and 1),
  every factor within `u |alpha a_p| + η` of `alpha a_p`, which moves the exact terms by at most `u |alpha
  a_p b_p| + η |b_p|`; together, for `k ≤ 2^20`, `(k + 1) 2^-23` of the size of the terms plus `2^-149 (k +
  1 + Σ_p |b_p|)` (`cell_close_q`), and the same over ℝ (`proofs/GemmClose.antt`, `cell_close`), the form
  `CellClose` that the clauses state, the exact formula being `NodesMatMul`'s `mm_cellv` scaled by alpha
  plus beta C. What the clauses do not say: nothing outside the stated ranges, and, for a batch whose
  `stride_c` exceeds `m n`, nothing about the positions between the items' windows (the kernel leaves them
  alone; every caller in `ops.rs` uses `stride_c = m n`).
- **Attention, the forward kernel.** `attention_row` (one query row of one head) computes each score as `row_dot`
  of the query and key windows times the scale (`scoreF`: the fold `fsum` of the rounded products, then one rounding),
  keeps their maximum `m`, writes `exp(s_j - m)` (the library's `exp` of the rounded difference) below the limit and 0
  above it, folds the exponentials into `sum`, rounds `1.0 / sum` once and multiplies (`wF`), then folds the rounded
  products of the weights and the value windows into the output from the zeros of `fill` (`axpy_into`); the row's
  inner loops became calls of `row_dot`, `fill` and `axpy_into`, the same operations in the same order. The error
  analysis is over ℚ and ℝ: a score is within `(2 dh + 4) u A_j + 2^33 η` of the exact `s Q_i · K_j` (`A_j = |s| Σ_e
  |Q_ie K_je|`, through `dot_gen`); the exponent `fl(s_j - m)` is then within `G = (2 dh + 7) u (1 + M)` of the exact
  `s Q_i · K_j - m` for any bound `M` on the `A_k`; where `G ≤ 1/16`, `exp_near` (`reals.Analysis.Exp`) turns that into
  a relative error `2 u + 9/4 G` on every exponential, the fold of `n` non-negative terms adds `2 n u`, the inverse and
  the product one rounding each, and the exact exponential of the maximum's token is at least `1 - G`, so the exact sum
  is at least `7/8` (`proofs/AttnFwdRow.antt`, `weight_ok`); where `G > 1/16` the weight and the softmax are both in
  `[0, 1]`, so `2^10 G²` covers the difference. The clause is unconditional under the ranges: finiteness of every
  float holds for any scores in range (the sum is at least `3/4` because the maximum's exponential is about 1), and
  the bound is relative to `P_ij` wherever the scores' rounding is small. The exact weights are `Rows.softmax` of the real scores,
  the form `Attention.attn` and `NodesFlow.row_w` use, shifted by `m` (`softmax_shift`, `exp-add`). The output's error
  is `dot_gen` on the computed weights plus the weights' errors weighted by `|V_jc|` (`AttnFwdOut.antt`). The row's
  four loops carry the scores and the maximum, the exponentials (`RoundsWithin` 2^-52 of `exp` of the rounded
  difference) and the fold, the weights `wF` (the third loop starts from the exponentials, its `wrow-initial`), and the
  output fold; the kernel's three loops lend the outputs per batch item and the weights per head and carry which rows
  are done (`WRowDone`, `ORowDone`), with the head's window of the output token lent through two levels
  (`Splices.lend2_same`, `lend2_in`). A weight is at most 1: the fold of the exponentials is at least each of them, so
  `e_j fl(1 / sum) ≤ 1 + 2^-24`, and `1 + 2^-24` rounds to 1, the even neighbour (`proofs/AttnFwdTie.antt`, computed on
  the format's grid). Each clause also has the uniform shape `ε C + τ`: where `G ≤ 1/16` the square `2^10 G²` is at
  most `2^6 G`, and where `G > 1/16` the weight and the softmax differ by at most 1, so `2^6 G` alone covers it (for an
  output, `2^7 G Σ_j |V_jc|`, from the fold's size `5/4 Σ_j |V_jc|` and the exact output's `Σ_j |V_jc|`). What the clause
  does not say: nothing outside the stated ranges, and nothing about the GPU kernel.
- **The LayerNorm forward, `modulate` and its condition gradient.** `sum_all` sums in its own order, eight
  lanes over every eighth element, the lanes folded in turn from -0, then the elements past the last block
  of eight; `simd_sum` (`specs/Calculus/LaneSum.antt`) is that order, and `sum_all`'s clause says its result
  is that fold. `proofs/LaneSumErr.antt` bounds it with one induction for any tree of rounded additions
  (`Acc`: a finite float within `(G_d - 1) A + G_d c 2^-150` of an exact sum `S` with `|S| ≤ A`, `G_d = (1 +
  u)^d`): for `n ≤ 2^20` finite terms of magnitude at most `2^20` the sum is finite and within `2 (n + 8) u
  Σ|x_j| + 2 (n + 8) 2^-150` of the exact sum. `layernorm_rows`'s row body is the helper `layernorm_row`
  (the same operations in the same order; the variance loop indexes the row instead of iterating over it),
  whose clauses say that the mean, rstd and every output are the IEEE results of the kernel's operations
  (`FloatRow`) and how far they are from the exact formulas (`RowClose`, `specs/Calculus/LayerNormFwd.antt`).
  For a row of `1 ≤ n ≤ 2^20` finite inputs of magnitude at most `2^20` (`RowHyp`), the mean is finite and
  within `(n + 9) 2^-23 a + 2^-145` of `m = Σx_j / n`, where `a = Σ|x_j| / n` (`MeanClose`). With `eps`
  finite and `2^-126 ≤ eps ≤ 2^20` (`EpsHyp`: a normal float), rstd is finite and within `(n + 12) 2^-23 R (1 +
  (a R)^2) + 2^-100 R^3` of `R = 1 / sqrt(V + eps)`, `V = Σ(x_j - m)^2 / n` (`RstdClose`; the term `(a R)^2` is
  the mean's rounding error squared in the variance, which matters when the row is nearly constant: `a R` is
  the ratio of the mean magnitude to the deviation), and output `c` is finite and within `(3n + 32) 2^-23
  (|x_c| + a) R (1 + (a R)^2) + 2^-96 (1 + |x_c| + a) (1 + R + R^3)` of `(x_c - m) R` (`OutClose`). The kernel's
  clause gives these for every row's `mean`, `rstd` and outputs. The real part works with AnTT's `inv_sqrt`
  over the rationals and two lemmas proved here: a relative change `ρ ≤ 1/4` of the argument changes `1 /
  sqrt` by at most `2/3 ρ` of itself, and growing the argument by `e^2` lowers it by at most `e^2 R^3 / 2`
  (`proofs/LayerNormFwdReal.antt`); the chain is `proofs/LayerNormFwdErr.antt`, `LayerNormFwdSteps.antt` and
  `LayerNormFwdValues.antt`, the row's loops `LayerNormFwdRow.antt` and the kernel's lifting
  `LayerNormFwdRows.antt`. `modulate` writes `x (base + cs) + shift`, three roundings (`shift` is the literal
  `0.0` without a shift window); its clause `ModOut` (`specs/Calculus/Modulate.antt`) gives every element's
  IEEE equation and, for finite inputs of magnitude at most `2^20` (`ModHyp`), a value within `2^-22 (|x|
  (|base| + |cs|) + |shift|) + 2^-148 (1 + |x|)` of the exact `x (base + cs) + shift`; its three loops carry
  the outputs written so far in the order of their flat index (`proofs/ModulateErr.antt`,
  `ModulateKernel.antt`). `modulate_bwd_cond`'s body for one batch item is the helper `modulate_bwd_row`;
  the kernel's clause says that a position of the scale window that is not also in the shift window holds
  the fold over the tokens of the rounded products `g x` (`ScaleGrad`: for `t ≤ 2^20` tokens and finite `g`,
  `x` of magnitude at most `2^20`, finite and within `(t + 1) 2^-23 Σ|g x| + t 2^-148` of `Σ g x`), a position of
  the shift window only the fold of the `g` (`ShiftGrad`: within `t 2^-23 Σ|g| + t 2^-149` of `Σ g`), and a
  position outside both windows `0.0` (`proofs/ModulateBwdErr.antt`, `ModulateBwdKernel.antt`). A position in
  both windows, which overlapping windows would give and no model here uses, gets the two kinds of terms
  interleaved and is not described; nor is a LayerNorm row with a subnormal `eps`.
- **The whole graph.** `crates/rt_tensor/specs/Calculus/Arena.antt` proves the chain rule through an
  arena of nodes for any set of operations given in dot-product form: a node's semantics (`NodeSem`)
  names its inputs by position, its coordinate counts, its real forward and backward formulas, and the
  lemma that along curves of its inputs the upstream-weighted output has the derivative "sum over the
  inputs of velocity dotted with the local gradient". The model `bwd` replays `Graph::backward`: the
  seed 1 on the loss, the nodes walked from the loss down, a node without `needs_grad` or without a
  received gradient skipped, a parameter's gradient kept, every other node's gradient consumed and
  handed to the inputs that need one as the operation's local gradients. The invariant `Inv` says that
  the loss's velocity is the unprocessed nodes' velocities dotted with their gradients plus the finished
  parameters' dot products; `inv_init` and `inv_step` (the uniqueness of a derivative turns two
  derivatives of one weighted output into the identity the step needs) prove it along the walk, and
  `chain_rule` reads it off at the end. `Velocity.antt` builds the velocity field of the forward pass
  from the parameters' velocities (`velF`, the operations' lemmas at one-hot upstream gradients), so
  `chain_rule_params` states the theorem from those alone. `Sums.antt` holds the sum lemmas (exchange,
  the rectangle of a row-major tensor, one-hot and threshold sums) and the uniqueness of a derivative
  on a total domain. The operations' semantics are `NodesUnary.antt` (the template), `NodesUnaryDom.antt`
  (all eighteen unary ops: the smooth ones, those with a domain, and ReLU, `abs` and clamp with the
  kink avoided at the point), `NodesBinary.antt` (the four elementwise ops and the three broadcasts,
  division included), `NodesMatMul.antt` (`matmul` in its four layouts and `matmul_batched` with a
  shared or batched second operand), `NodesLinear.antt` (the sums and means, `reshape`, `transpose`,
  `gather`, `scatter_add`), `NodesRows.antt` (a softmax row, cross-entropy, GLU, LayerNorm, from
  `Curves.antt`), `NodesFlow.antt` (`modulate`, attention in both the causal and the plain case as
  the softmax theorem composed with the two bilinear maps, `patchify`, `unpatchify`), `NodesCausal.antt`
  (the causal softmax rows) and `NodesPermute.antt` (`permute4` for any permutation of the four axes),
  so every `Op` variant has a semantics. `crates/rt_nn/specs/Chain.antt` builds the arena from a `Graph`'s
  own node list (`sem_of`: the semantics of each `Op` from the node's and its inputs' shapes),
  derives the theorem's structural hypotheses from the arena's invariants, states `ChainAt`, the
  model's invariant at a position of the walk, which `backward`'s loop carries (its init and its four
  preservation goals are answered in `proofs/Chain.antt` by the model's step, the arena part by the
  default tactic), and proves `graph_chain_rule`. Its hypotheses: the arena's invariants exactly as
  `Graph` carries them (`persistent ≤ length nodes`, `ordered`, `flags_ok`, `needs_below`,
  `leaves_below` and `sizes_ok`), from which come every parameter being a leaf and every input
  position's coordinate count being the input node's (`shapes_agree`, derived by `shapes_of_sizes`:
  `sizes_of_rule` turns each operation's size rule into its semantics' counts through the `-n` and
  `-nin` lemmas of the `Nodes*` constructors); and the curve, `Curve`: the values of every node as
  functions of t, the parameters moving with velocities `w`, the inputs (leaves that are not
  parameters) not moving, every other node equal to its operation's real formula on its inputs at every
  t, with the domain conditions (`C.dom`: a divisor is not 0, a logarithm's argument positive, a
  LayerNorm row's variance plus eps positive, labels and indices in range, a `permute4`'s entries a
  permutation of the four axes, the shape facts an operation's formula uses) and the kinks avoided at t0
  (`C.sm`). The conclusion: the loss (one
  coordinate) has, at t0, the derivative sum over the parameters of `w` dotted with the gradient the
  model leaves on them. It is a theorem about the real formulas of `local_gradients`, as `Nodes*.antt`
  states them; the f32 tensors `backward` computes are related to those formulas only by the kernel
  clauses above, one kernel at a time, and the model's walk is tied to the code's by the loop invariant
  and by mirroring its branches, not by a proof about the floats.
- **The causal softmax and every permutation.** `specs/Calculus/NodesCausal.antt`'s `softmax_causal_sem`
  is the causal softmax over the rows of a `[rows, cols]` tensor as `softmax_causal` computes it: row `r`
  sees its columns `j ≤ r % cols`, its output there is the softmax of the scaled scores of that prefix
  of `r % cols + 1` columns (`psoft`) and exactly 0 past it (`cprob`), and its backward is what
  `softmax_rows_bwd` computes from that output, `s y_c (g_c - Σ_j g_j y_j)` over the whole row
  (`cgrad`), which is the softmax backward of the prefix and 0 on the masked columns (`crow-dot`,
  `cmask-point`); its curve lemma is `Curves.softmax_curve` on each row's prefix, the masked terms
  dropped by `sum-mask` (`causal-rows`, `causal-vjp-rows`), with `0 < cols` as its domain condition, as
  for the plain softmax. `specs/Calculus/NodesPermute.antt`'s `permute4_sem` takes the input's four
  sizes `d` and the permutation `p` (`perm`'s entries): the output has the sizes `d (p j)`, a flat index
  is read as four digits and written back (`dig`, `enc`, inverse to each other on the indices in range:
  `enc-dig`, `dig-enc`, `dig-lt`, `enc-lt`), output index `k` reads the input at the index whose digit
  `a` is the output's digit `pinv p a` (`pπ`), and the gradient at input index `c` is `dout` at the
  index whose digit `j` is the input's digit `p j` (`pσ`, what `permute4` with `ops::inverse_perm`
  computes). For a permutation (`PermOk`: every entry below 4 and no two equal, what `ops::permute4`
  checks; the node's domain condition) `pinv` is its inverse on both sides (`pinv-right`, the pigeonhole
  principle on four values by `omega`, and `pinv-left`), so `pπ` and `pσ` are inverse bijections between
  the output's and the input's indices (`perm-πσ`, `perm-σπ`), and the curve lemma is the dot product
  reindexed by them (`sum-perm2`, with the two counts kept apart, so no product identity over the 24
  permutations is needed). `Chain.antt` uses it for every `perm`, `[0, 2, 1, 3]` included, so the
  theorem no longer asks that every operation be covered.
- **The sizes, by the invariant.** The arena theorem needs every input position's coordinate count to
  be the input node's (`Hyps.sizes`). `specs/Chain.antt`'s `size_rule` states, one case per `Op`
  variant, the products of sizes that make it so (for `matmul` with `a` transposed or not, `M N`, `M K`
  and `K N` against the three element counts; for a broadcast, the small operand's count; for
  `permute4`, the product of the input's sizes in the permutation's order against the output's count
  and in their own order against the input's), read from the shape each node records
  (`Node::shape`); `Graph::push` checks it (`check_sizes`), `sizes_ok` carries it over the whole node
  list as part of `Graph`'s invariant, preserved through append, `set` and `take` as `flags_ok` is
  (`size_rule-ext`, `sizes_ok-snoc`, `sizes_ok-set`, `sizes_ok-take`), and `shapes_of_sizes` turns it
  into the counts the theorem uses (`sizes_of_rule`, with the constructors' `-n` and `-nin` lemmas).
- **The data-movement kernels.** `specs/Calculus/Movement.antt` writes out each kernel's index map, and
  the kernels carry clauses that the output element at every position is the input element at the mapped
  position, stated as an equation between the two lists' elements, so the same float bit for bit:
  `transpose2d` and `transpose_batched` (`out[b, j, i] = x[b, i, j]`); `permute4` (`Permuted4`: output
  `(o0, o1, o2, o3)` at its row-major position `out4` is the input element at `src4 = Σ_j o_j
  stride(perm[j])`, the input position whose dimension `perm[j]` is `o_j`; the clause holds whenever the
  kernel returns, for any `perm` it accepts, and its index stays a run-time check as before);
  `patchify` and `unpatchify` (`Patchified`, `Unpatchified`: pixel `(oy, ox)` of channel `c` of patch
  `(py, px)` of image `b` sits at `patch_at` among the patches `[batch, hp * wp, channels * p * p]` and at
  `pixel_at` in the images `[batch, channels, hp * p, wp * p]`), with clauses on their image and plane
  helpers (`patchify_plane` writes one channel into the whole batch item, so its clause also says that the
  other channels' cells keep their floats, `OthersKept`); and `gather_rows` (output row `i` is table row
  `idx[i]`). `rows_as_bands` and `cols_as_cells` keep their count clauses. Every loop carries what it has
  written so far and, where a kernel writes part of its output, that the rest keeps its floats; a block
  lent as `&mut x[k * S..(k + 1) * S]` comes back through three lemmas (`proofs/MoveLemmas.antt`:
  `block_read`, `block_same`, `block_other`, also through the three levels of lending in `patchify_plane`,
  `proofs/Patches.antt`), and two positions `r * w + c` with `c < w` are equal only for the same row and
  column, so no write lands on an element already in place (`proofs/Gather.antt`, `Transpose.antt`,
  `Permute.antt`, `Patchify.antt`, `Unpatchify.antt`). `scatter_add_rows` adds instead of copying: its row
  addition is `scatter_add_row`, the body of `add_in_place` with the same operations in the same order
  (eight lanes of `f32x8` at a time, then one at a time), whose clause (`RowAdded`) says that an element
  with finite operands whose exact sum is at most `2^127` holds the rounded sum, read off the vector sum's
  lane fact (each lane the IEEE sum, up to a NaN's bits) and the store of `copy_to_slice`
  (`proofs/Lanes.antt`). The kernel's clause (`ScatterAdded`): with at most `2^20` indices and every
  element of `dout` and of the table finite and at most `2^64` in magnitude, every table element `(r, c)`
  ends finite with the value of `sfold`, the kernel's fold on values (the old value, then for each source
  row `i` in order whose index is `r` one rounded addition of `dout[i, c]`), within `2 n 2^-24 S + 2 n
  2^-150` of the exact sum `old + Σ_i [idx_i = r] dout[i, c]` over ℝ (the form of `scatter_add_sem` in
  `NodesLinear.antt`), where `S` is the sum of the magnitudes of those terms and `n` the number of indices
  (`proofs/ScatterMath.antt`, one induction over ℚ like `Sums.sum_inv`, then over ℝ; `proofs/Scatter.antt`).
  The scatter clauses are about values: they say nothing about a NaN's bits, which the vector sum does not
  fix, nor about the sign of a zero.
- **The elementwise kernels.** `binary`, `binary_scalar`, the three broadcasts, `add_in_place`, `axpy`,
  `unary` and `glu` carry clauses on every element they write (`specs/Calculus/Elementwise.antt`). The
  ones that do one IEEE operation per element state it as an exact float equation, from which
  `RattleFloats`' `*_val` lemmas give the value wherever the exact result is in range:
  `BinElement op a b r` says that for finite `a` and `b` the element `r` is `F.add`, `F.sub`, `F.mul` or
  `F.div` of `a` and `b` (a division also needs `val b ≠ 0`, since `0 / 0` is the one NaN of finite
  operands); `binary` and `binary_scalar` state it at every index, the row, column and middle broadcasts
  at `a[r cols + c]` with `b[c]`, `a[r cols + c]` with `b[r]`, and `a[(o mid + m) inner + i]` with
  `b[o inner + i]`; `add_in_place` writes `F.add` of the old `y[i]` and `x[i]` (`AddElement`), `axpy` the
  fused multiply-add `mul_add a x[i] y[i]` (`AxpyFma`), each for finite operands. `unary` writes in every
  element what `ForwardModel` (above) says for its input. The 8-lane SIMD loops are not opaque: Rattle's
  core library specifies each `f32x8` operation lane by lane (`F8::from_slice(&a[i..])` is
  `take 8 (drop i a)`, `F8::splat` a `replicate`, `+`, `-`, `*`, `/` and `mul_add` give lanes that, with
  NaNs made canonical, are the IEEE operation on the operands' lanes, `-x`, `abs` and `simd_max` give
  exactly `F.neg`, `with_sign false` and the greater of two floats, and `copy_to_slice` through
  `&mut out[i..]` leaves `take i out ++ (r ++ drop 8 (drop i out))`), so each lane is proved to satisfy
  the scalar clause (`bin_simd`, `un_simd`; `simd_unary`'s clause says which ops run on lanes). The SIMD
  paths of `add_in_place` and `axpy` compute `x + y` and `x a + y`, the scalar tails `y + x` and
  `a x + y`: `proofs/ElementwiseIeee.antt` proves IEEE addition commutative, and the product inside a
  fused multiply-add too, for finite operands, from the definitions of `RattleIeee`, and that a fused
  multiply-add by `1.0` is the IEEE sum for any operands (`mul_add_one`), so `axpy` with `a = 1.0`, the
  call by which `Graph::backward` accumulates gradients, writes `F.add` of its operands when they are
  finite. The loops carry `Upto` (the elements before `i` satisfy the clause) and, where the output is
  also an input, `KeptFrom` (the elements from `i` on are the old ones); the broadcasts lift `binary`'s
  clause through the rows they lend (`proofs/ElementwiseLoops.antt`, `ElementwiseBcast.antt`,
  `ElementwiseLists.antt`, `ElementwiseOps.antt`). `glu`'s element is the helper
  `glu_elem(a, b) = a * sigmoid(b)`, the same operations in the same order as before; its clause
  `GluForward a b r` says that for a finite `a` and a finite `b` of at least `-64` (`Tame`), `r` is finite
  and `|r - a σ(b)| ≤ 2^-21 |a| σ(b) + 2^-150`, the `Nearly` shape with the product's own size: the
  kernel's sigmoid is within a part in `2^22` and in `(0, 1]`, so `|a s| ≤ |a|` keeps the product in
  range, and one rounding adds a part in `2^24` plus the underflow `2^-150` (`proofs/GluForward.antt`; the
  loops, as in `glu_bwd`, in `GluForwardRows.antt`). `fill` keeps its clause (every element is the value).
- **What the kinks say.** At `x = 0` the kernel returns 0 for ReLU's and `abs`'s derivative, and at a
  bound it returns 1 for clamp's; no derivative exists there, and the clauses say nothing about those
  points. With `p0 == p1` clamp is constant, so its derivative is 0, but the kernel returns 1 at `x ==
  p0`: a one-point discrepancy the clauses do not cover. `powf`'s derivative at `x = 0` with `p0 = 0` is
  `0 * inf`, a NaN, where the function is constant; the theorem and the clause need `x > 0`.
- **The forward softmax and cross-entropy kernels.** A row of `softmax_rows` is the helper `softmax_row`, the same operations in the same order (its maximum loop now runs over indices instead of an iterator); a row of `softmax_causal` is `softmax_causal_row`: `softmax_row` on the first `r % cols + 1` columns, then `fill` with `+0` on the rest (the kernel used to write the zeros while it summed the prefix; the float operations are the same, in the same order). The clause of a row (`SoftmaxFwdHyp → SoftmaxFwdElement`, `specs/Calculus/SoftmaxFwd.antt`): for at most `2^20` columns, a finite scale `s` and finite inputs whose exact products with it satisfy `|x_j s| ≤ Z ≤ 2^20`, every element is finite and within `(5 n + 16 + 3 Z) 2^-24` of `Rows.softmax`, `exp(s x_c) / Σ_k exp(s x_k)`; the error is absolute because an output lies in `[0, 1]`. The chain: the maximum loop keeps the largest rounded product `m` (`MaxV`, `proofs/SoftmaxFwdMax.antt`); each exponential is `exp` of the rounded difference `P_k - m`, which is `-t` to within `u t + η` with `t` the distance to the maximum, and since `t e^-t ≤ 1/2` it is within `u + 2η` of `exp(P_k - m)` absolutely (`exp_shift`, with the library's `Near32` part in `2^52`, `exp_term`); their fold `fsum` from `+0` is within `(13/4 n + 2) u` of the exact sum `Γ ≥ 1` relatively (`sum_chain`); the rounded inverse and the rounded products add a few units (`ratio_err`); and the rounding of the products with the scale moves the quotient by at most `(13/5)(u Z + η)` (`pert_err`); the maximum cancels over the reals. The loss (`RowLossValue`): for `n ≤ 2^20` finite logits of magnitude at most `X ≤ 2^20` and a label `k < n`, `ln s + m - picked` is finite and within `(5 n + 80 + 4 X) 2^-24` of `ln Σ_j exp x_j - x_k`: `ln` of the fold is within `4/3` of the sum's relative error of `ln Γ` (`log_close`), `ln`'s own rounding is a part in `2^52` of a value at most 21 (`log_small`), the two last roundings add `u` times the sizes, and `ln Σ_j exp x_j = m + ln Σ_j exp (x_j - m)` (`lse_shift`). The sum loop does not keep its exponentials, so its invariant names them (a function of the positions, extended at each step), and the label test `c as i32 == label` is exact for `c < 2^20` (`from_bits-to_bits`). The clause has a second part for a scale of value 1, as `cross_entropy` passes: the products are then the inputs (`fl-val`), the perturbation is 0, and the bound is `(5 n + 16) 2^-24` (`softmax_core_D` with `D = 0`, `softmax_exact`). The mean it returns (`CrossEntropyMean`): its loop over the rows carries the fold of the rows' losses, each with `row_loss`'s clause (named by the invariant, since they are not kept); read on the flat logits a row's real loss is `NodesRows.ce_row`, it lies in `[0, 2 X + 21]` (`loss_bound`), and the fold divided by the row count, cast exactly for `rows ≤ 2^24`, is within the rows' error plus `(2 rows + 2) 2^-24 (2 X + 22)` of `NodesRows.ce_loss` (`mean_core`). The proofs: `proofs/SoftmaxFwdReal.antt` (over ℝ), `SoftmaxFwdTerm.antt`, `SoftmaxFwdSum.antt`, `SoftmaxFwdMath.antt`, `CrossEntropyFwdMath.antt`, `CrossEntropyMeanMath.antt`, and the goals in `SoftmaxFwd.antt`, `CrossEntropy.antt` and `CrossEntropyFwd.antt`.
- **Run time.** Nothing changed: the clauses are contracts, the `return`s compile to the same code, and
  the CUDA path is untouched.
- **The composed bound, over the reals.** `crates/rt_tensor/specs/Calculus/Compose.antt` compares a
  computed run of the arena (`Run`: every node's computed value, the local gradients the backward kernels
  compute, the gradients the accumulation leaves) with the exact model, given each node's perturbation
  data at the range `(B m, M m)` of its exact inputs and the kernels' residuals as hypotheses (`kappa m D`
  for a forward kernel whose inputs are within `D`, `kappa' id D G` for a backward kernel whose upstream
  gradient is at most `G`, `alpha id m S` for an accumulation of terms at most `S`). `fwd_close` proves
  every node's computed value within `delta m` of the exact one, with `delta` 0 on a parameter or an input
  and `LF Din + kappa m Din` otherwise (`Din` the largest `delta` of the node's inputs, the margins
  `Din + Din <= M` assumed). `bwd_close` proves the gradients the run's walk leaves within `gamma` of those
  `bwd` leaves, the gradients `graph_chain_rule` proves are the derivative: `gamma` and the bound `GB` on
  the exact gradients come from a walk that mirrors `bwd`, starting from `GB = 1` on the loss, in which a
  processed node with bounds `g` and `e` adds to each input it pushes to `JB g` to `GB` and
  `LJ g Din + JB e + kappa' id Din (g + e)` to `gamma` per position, plus one `alpha` per accumulation.
- **Perturbation data, the unary operations.** `specs/Calculus/PerturbUnary.antt` gives the `NodeSem`
  of each of the eighteen unary operations, as `sem_of` builds it, its `PerturbSem` (`neg_perturb`, ...,
  `clamp_perturb`), all from one construction, `unary_perturb`, out of the node's view (`UnaryView`: its
  sizes and its formulas coordinate by coordinate, appended to `NodesUnary.antt` and `NodesUnaryDom.antt`,
  since no other module may unfold their constructors) and a record of one-coordinate bounds
  (`UnaryBounds`); the one-variable analysis is in `PerturbUnaryReal.antt`, by algebra from `1 + x ≤
  exp x` and the identities of the inverses. A coordinate is in range when `|x| ≤ B`; for the operations
  with a domain also `1 ≤ (x - m) B` (`1 ≤ (|x| - m) B` for `1 / x`), that is `x ≥ m + 1 / B`, since a
  constant is a total function of `B` and `m` and none can bound `1 / m`, while this second distance
  `1 / B` survives every move by less than `m` and bounds `1 / x` on the moved range; for the piecewise
  ones, at least `m` from every kink, so that a move by `d ≤ m / 2` keeps the side and `LJ = 0`. The
  constants FB, LF, JB, LJ are, for `neg`, `B`, 1, 1, 0. For `exp`, `e^B` and then `e^(B + m)` three
  times. For `x * x`, `B²`, `2 (B + m)`, `2 (B + m)`, 2. For `x * p0`, `B |p0|`, `|p0|`, `|p0|`, 0. For
  `x + p0`, `B + |p0|`, 1, 1, 0. For the sigmoid, 1, 1, 1, 1. For SiLU, `B`, `B + m + 1`, `B + m + 1`,
  `B + m + 2`. For `tanh`, proved equal to `2 σ(2x) - 1`, 1, 4, 1, 8. For `sin`, 1, 1, 1, 1. For `cos`, 1,
  1, 1, 1. For `log`, `B`, `B`, `B`, `B²`. For `sqrt`, `B`, `B`, `B`, `B³`. For `1 / sqrt x`, `B`, `B³`,
  `B³`, `2 B⁵`. For `powf`, `e^(|p0| B)`, `e^(|p0| (B + m)) |p0| B`, `|p0| e^(|p0 - 1| (B + m))`, `|p0|
  e^(|p0 - 1| (B + m)) |p0 - 1| B`. For `1 / x`, `B`, `B²`, `B²`, `2 B³`. For ReLU, `B`, 1, 1, 0. For
  `abs`, `B`, 1, 1, 0. For clamp, `B + |p0| + |p1|`, 1, 1, 0.
- **Perturbation bounds of the binary operations.** `specs/Calculus/PerturbBinary.antt` (its scalar facts
  in `PerturbBinaryLemmas.antt`) instantiates `PerturbSem` of `Perturb.antt` for all sixteen binary nodes
  that `sem_of` builds: add, sub, mul and div, elementwise and broadcast along the rows, the columns and the
  middle dimension. The range asks every input coordinate to be at most B in size (with B ≥ 0); a division
  also asks every divisor coordinate b to be at least m in size with B (|b| - m) ≥ 1, that is |b| ≥ m + 1 / B,
  so that B bounds 1 / b as well, since the constants must be total functions of B and m and B / m is not
  one. Add and sub have FB = 2 B, LF = 2 (both inputs move by d, so the output moves by 2 d), JB = 1 and
  LJ = 0. Mul has FB = B², LF = 2 B + m, JB = B + m and LJ = 1, the moved operand being at most B + m / 2.
  Div has FB = B², LF = B + B³, JB = B + (B + m) B² and LJ = B² + 2 B⁴. A broadcast keeps FB and LF and
  multiplies JB and LJ by the number of outputs that share a coordinate of the small operand (rows for a
  row broadcast, cols for a column one, M for a middle one), since that operand's gradient sums their local
  gradients. NodesBinary's constructors are opened to other modules by `binary_open`, and the instances by
  `perturb_binary_open`.
- **Perturbation data of the products.** `crates/rt_tensor/specs/Calculus/PerturbMatMul.antt` gives
  both product semantics their `PerturbSem` (`Perturb.antt`), with the range "both operands at most `B`
  in magnitude" (a product has no kinks and no domain, so the margin `m` only bounds the change `d ≤
  m / 2`). `matmul_perturb` (any `ta` and `tb`, so all four layouts) has `FB = K B²`, `LF = K (2 B +
  m)`, `JB = [M N > 0] (M + N) (B + m)` and `LJ = [M N > 0] (M + N)`, where `[M N > 0]` (`ind`) is 1 for
  a non-empty output and 0 otherwise: with no output coordinate nothing bounds the upstream bound `g`
  from below, and the gradients are then 0. `matmul_batched_perturb` (a batched or a shared `b`) has the
  same `FB` and `LF`, and `JB = [Bn M N > 0] (C + N) (B + m)`, `LJ = [Bn M N > 0] (C + N)` with `C = M`
  for a batched `b` and `C = Bn M` for a shared one, whose gradient sums the batches'. The bounds are
  term by term (`sum_within`: n terms of size c sum to at most n c; `prod_near`: `x y - x' y' = x (y -
  y') + (x - x') y - (x - x') (y - y')`); `matmul_perturb-range` and `-FB`, `-LF`, `-JB`, `-LJ` (and the
  batched ones) state the range and the constants for the record's users, and `NodesMatMul.antt`
  exports the constructors' other fields as lemmas (`matmul_sem-n`, `-nin`, `-dom`, `-sm`, `-fwd`,
  `-vjp`, and the batched ones), since a constructor unfolds only in its own module.
- **Perturbation data of the linear operations.** `crates/rt_tensor/specs/Calculus/PerturbLinear.antt`
  gives the nine semantics of `NodesLinear.antt` their `PerturbSem` (`Perturb.antt`), with the range
  `InsRange` (every input coordinate at most `B` in size, and the inputs in the domain, whose conditions
  here are on sizes and on the fixed indices, never on the values; there are no kinks, so the margin `m`
  plays no part) and constants that do not depend on `m`. `sum_all` of `n` coordinates has `FB = n B`,
  `LF = n`, `JB = 1`, `LJ = 0`. `mean_all` of `n > 0` coordinates has `FB = B`, `LF = 1`, `JB = 1 / n`
  (`inv_count n`), `LJ = 0`. `sum_rows` of `[rows, cols]` has `FB = cols B`, `LF = cols`, `JB = 1`,
  `LJ = 0`. `sum_cols` has `FB = rows B`, `LF = rows`, `JB = 1`, `LJ = 0`. `sum_mid` of `[O, M, I]` has
  `FB = M B`, `LF = M`, `JB = 1`, `LJ = 0`. `reshape` has `FB = B`, `LF = 1`, `JB = 1`, `LJ = 0`.
  `transpose` has `FB = B`, `LF = 1`, `JB = 1`, `LJ = 0`. `gather` of `count` rows of a table has
  `FB = B`, `LF = 1`, `JB = count` (the rows that can read one table row), `LJ = 0`. `scatter_add` of
  `count` source rows has `FB = count B`, `LF = count`, `JB = 1`, `LJ = 0`. The instances are
  `unfoldable`, and `NodesLinear.antt` gained one bundle, `linear_sems`, that opens its constructors (and
  the private helpers their bodies name) to the modules that need their formulas.
- **Perturbation data, the flow operations.** `specs/Calculus/PerturbFlow.antt` builds the `PerturbSem`
  record of `Perturb.antt` for each operation of `NodesFlow.antt` from a `NodeSem` and the equations of its
  fields, and `specs/Calculus/NodesFlow/Perturb.antt`, a module below `NodesFlow` (the only place the
  constructors unfold), applies it to each constructor; none of these operations has a kink or a domain
  edge, so the margin `m` only bounds the perturbed point by `M = R + m`, with `R` the bound on the inputs.
  The index maps (`permute4` with `[0, 2, 1, 3]`, `patchify`, `unpatchify`) have `FB = R`, `LF = 1`,
  `JB = 1` and `LJ = 0`. Modulate, for `x` and the conditioning row at most `R`, both windows inside the
  row and `T D > 0` (so that a bound on the upstream gradient is not negative), has `FB = R (|base| + R) +
  R`, `LF = |base| + R + M + 1`, `JB = |base| + M + T (M + 1)` and `LJ = 1 + T`. Attention, for qkv at most
  `R`, has `FB = R`, `LF = 1 + 18 K M`, `JB = T (1 + 2 K M)` and `LJ = T K (22 + 54 K M)` with `K = |s| dh M`
  and `dh = D / H`, through a Lipschitz bound of the softmax row proved there: scaled logits that move by at
  most `η` move the weights by at most `9 η` in all (`softmax-L1`; each weight by at most `9 η` times itself
  when `η ≤ 1`, `softmax-rel`, from `exp`'s bounds near 0).
- **Perturbation data of the row operations.** `crates/rt_tensor/specs/Calculus/PerturbRows.antt` gives
  the `PerturbSem` (`Perturb.antt`) of each row operation of `NodesRows`, built by `softmax_perturb_of`,
  `ce_perturb_of`, `glu_perturb_of` and `layernorm_perturb_of` from a record that reads the operation off
  a node's semantics (`SoftmaxSpec`, `CESpec`, `GluSpec`, `LnSpec`, every field `refl` for the constructor
  where it unfolds); the range is every input coordinate at most B in size plus the domain's shape facts,
  and with the margin m, the scale s, the row width n and eps the constants are these. A softmax row with
  the scale s: FB = 1, LF = 6 |s|, JB = 2 |s|, LJ = 24 s² (for logits within d every weight moves by at most
  6 |s| d, from e^(s x') ≤ e^(s x) (1 + 2 |s| d) when |s| d ≤ 1/2, and their dot product with a g of size
  at most G by at most 12 |s| d G). Cross-entropy: FB = ln (n + 1) + 2B, LF = 2, JB = 1, LJ = 6 (the
  log-sum-exp is 1-Lipschitz and lies between the label's logit and it plus ln n + 2B). GLU: FB = B,
  LF = B + 1, JB = B + m + 1, LJ = B + 1 (the sigmoid and its derivative s (1 - s) are 1-Lipschitz).
  LayerNorm, for eps > 0, with K = 1 / sqrt eps (`layernorm_perturb_with` takes any K ≥ 1 / sqrt eps) and
  O = (2B + m) K: FB = 2 B K, LF = JB = K (2 + O²), LJ = 3 O K² (2 + O²), with no margin, since the variance
  is not negative (Cauchy-Schwarz) and so var + eps ≥ eps.
- **Forward residuals of the reductions and the index maps.** `crates/rt_tensor/specs/Calculus/ResidualLinear.antt`
  (with `NodesPermute/ResidualPermute.antt` and `NodesFlow/ResidualMove.antt`, modules below the constructors
  they read) turns each kernel's clause into the forward residual `FwdRes` of `Residual.antt` for the `NodeSem`
  that `sem_of` builds, for input lists whose coordinates are at most `B` in size (`Within`, as `InsRange` and
  `run_range` give it); the positions of the clauses are read as the semantics' flat indices (`vals-move`,
  `elem-at`, `row_at-get`). Transpose (`TransposedBatched`, and `Transposed` for 2-d), reshape (an alias, the
  same list), permute4 for any permutation (`Permuted4`; the clause's sum of strides is the semantics' in
  another order, `perm4-sum`), gather (`Gathered`), patchify and unpatchify (`Patchified`, `Unpatchified`;
  `patch_π` takes a patch position to its pixel position, `patch-π-at`) copy floats, so their residual is 0.
  `sum_rows` (`ReduceModel` of `ReduceOp::Sum`) has the residual `(cols + 136) 2^-27 cols B + (cols + 10)
  2^-149`. `sum_cols` (`ColsSum`) has `rows 2^-24 rows B + rows 2^-149`. `sum_mid` (`MidSum`) has `M 2^-24 M B
  + M 2^-149`. `sum_all` (`SumAllNear`, then the op layer's product with 1.0, which is exact) has `(n + 136)
  2^-27 n B + (n + 10) 2^-149`. `mean_all` (`sum_all`'s result times the factor `1.0 / n as f32` of value
  `fl(1/n)`, rounded once, `MulTo`) has `((n + 136) 2^-27 + 3 2^-24) B + 2 (n + 10) 2^-149 + 2^-150`, from the
  factor's relative error, the product's and the sum's over the reals (`mean-real`). `scatter_add` into
  the table of zeros (`ScatterAdded`) has `2 n 2^-24 n B + 2 n 2^-150` for `n` source rows. The sums ask
  for finite inputs (`AllFinite`), at most `2^20` terms and `B ≤ 2^50` (`2^64` for `scatter_add`); `sum_all`
  and `mean_all` take the op layer's product (`MulTo`, which `F.mul` meets, `MulTo-mul`) and the factor's
  value as hypotheses, and `gather` and `scatter_add` that the index list holds `pos (ix i)` at `i`, which
  `index-at` derives from the kernels' `requires`.
- **Run time.** The clauses are contracts and the `return`s compile to the same code; the CUDA path is
  untouched. Two host-side additions come with the size invariant: every node keeps a copy of its
  shape, and `push` checks the new node's sizes (`check_sizes`, a few integer products per node, which
  can fail only for an input whose value `backward` has freed). The gradient checks, the parity test
  and short runs of the examples pass.
- **The op layer on the CPU values, first operations.** `crates/rt_tensor/src/ops.rt` gives `unary`,
  `binary` (and its wrappers `add`, `sub`, `mul`, `div`) and `axpy_` a clause that says three things: the
  result's shape (the input's), that the result is on its inputs' device (`on_cpu`, `specs/Lib.antt`), and,
  for any lists of values the tensors hold on the CPU (`cpu_values`), that the lengths agree and that
  every element satisfies the kernel's own clause, so a caller owes nothing. `unary`: every element is
  `ForwardModel` of its input, the relation `un_scalar` carries above (exact, correctly rounded, or the
  rounding of a value within a part in `2^52`, `2^2000`, `2^23`, `2^22` or `2^21` of the formula, op by
  op). `binary`, `add`, `sub`, `mul` and `div`: every element is the IEEE sum, difference, product or
  quotient of its two finite operands, one rounding (`BinElement`; a divisor other than 0). `axpy_`: every
  new element of `y` is the fused multiply-add of `a`, the element of `x` and the old element, rounded
  once (`FmaElement`). The default tactic proves the seven clauses alone, from the match arm's storage
  equations, the `has_elements` facts of the slices the kernel saw and the `Tensor` invariant; the code
  of the operations is unchanged.
- **Residuals of the elementwise kernels.** `crates/rt_tensor/specs/Calculus/ResidualUnary.antt` (its float
  glue in `ResidualGlue.antt`) turns the clauses of `unary`, `binary`, the three broadcasts and `glu`, read on
  a node's lists, into the forward residual `FwdRes` of `Residual.antt`, the `fres` hypothesis of
  `Compose.antt`, for the semantics `sem_of` builds: given the clause, the lists' lengths, finite inputs and a
  bound `B` on the inputs' values, `X_res` puts every output within the residual of the exact formula and
  `X_fin` says it is finite. `-x`, ReLU, `|x|` and clamp have the residual 0, their results being the formulas'
  values. `x * x`, `x * p0`, `x + p0` and `1 / x` are correctly rounded, so their residual is `2^-24 Y + 2^-150`
  with `Y` = `B²`, `B |p0|`, `B + |p0|` and `B` (for `1 ≤ |x| B`). exp, log, sqrt, `1 / sqrt x`, powers, SiLU,
  tanh, sin, cos and the sigmoid are within a part in `2^e` (`e` = 52, 52, 2000, 23, 52, 21, 52, 52, 52, 22), so
  theirs is `(2^-e + 2^-24 + 2^-e 2^-24) Y + 2^-150` with `Y` = `e^B`, `B`, `B`, `B`, `e^(|p0| B)`, `B`, 1, 1, 1, 1
  (log, sqrt, `1 / sqrt x` and powers for `1 ≤ x B`). Add and sub, elementwise or broadcast along the rows, the
  columns or the middle dimension, are one rounding of an exact IEEE operation, `2^-24 (2 B) + 2^-150`, and mul
  and div (for `1 ≤ B |b|`) `2^-24 B² + 2^-150`. GLU's mixed bound gives `2^-21 B + 2^-150`. A rounded result
  needs `Y ≤ 2^127`, and the lemmas ask for what the clauses ask beyond the bound: finite scalars `p0` (and
  `p1` for clamp), inputs other than 0 for `x * x`, `x * p0` (and `p0` itself), SiLU, tanh and sin, `x + p0`
  other than 0, `p0` other than 0 for powers, and inputs of at least -64 for the sigmoid, SiLU and GLU
  (`tames_of` gives these from `B ≤ 64`).
- **Residuals of the products.** `crates/rt_tensor/specs/Calculus/ResidualMatMul.antt` turns the clauses
  of `gemm` and `gemm_batched` (`GemmClose`, `BatchClose`), with alpha of value 1 and beta of value 0 as
  `ops::matmul` and `ops::matmul_batched` pass them, into the forward residual `FwdRes` of `Residual.antt`.
  `Op::MatMul` (`matmul_fwd_res`, `matmul_sem` in all four layouts) has, for `K ≤ 2^20`, finite operands
  at most `B` in magnitude and `K B² ≤ 2^120`, the constant `mm_kappa K B = (K + 1) 2^-23 K B² + 2^-149
  (K + 1 + K B)`: the clause's relative bound on the size of the terms, at most `K B²`, plus its underflow
  term, with `Σ_p |b_p| ≤ K B`. `Op::MatMulBatched` (`matmul_batched_fwd_res`, `matmul_batched_sem` with
  a shared or a batched `b`, strides `M K`, `bstride` and `M N`) has the same constant under the same
  hypotheses. The clause's rational bounds are the largest magnitudes of an element's terms (`qmax`), at
  most `B`; the operands' finiteness is a hypothesis of its own, since an infinity's value is 0 and a bound
  on the values does not exclude it, and `matmul_out_finite` and `matmul_batched_out_finite` give the
  outputs' finiteness for the nodes that read them.
- **The forward residuals of the row operations.** `crates/rt_tensor/specs/Calculus/ResidualRows.antt` turns
  the forward clauses of the row kernels into the `fres` hypotheses of `Compose.antt` (`Residual.FwdRes` of the
  node's `sem_of` semantics on its input lists), for finite inputs whose values are at most B, at most 2^20
  columns and, for the loss, at most 2^20 rows. A softmax output with the scale s, plain or causal (`softmax_res`, `softmax_causal_res`), is
  within (5 cols + 16 + 3 B |s|) 2^-24 of `softmax_sem` or `softmax_causal_sem` when B |s| ≤ 2^20, the masked
  entries exactly. The cross-entropy loss (`cross_entropy_res`) is within (5 cols + 80 + 4 B) 2^-24 + (2 rows +
  2)(2 B + 23) 2^-24 of the mean of the rows' log-sum-exp less the label's logit, when B ≤ 2^20 and no label is
  negative. A LayerNorm output (`layernorm_res`) is within (3 cols + 32) 2^-23 · 2 B (K + B² K³) + 2^-96 (1 + 2 B)
  (1 + K + K³), with K = 1 / sqrt eps, of `layernorm_sem`, when B ≤ 2^20 and eps is finite, at most 2^20 and at
  least 2^-126; the real mean, variance and 1 / sqrt (var + eps) of the node are the clause's rational ones. The
  same file proves the outputs finite under the same hypotheses (`*_fin`) and bounds what the forward kernels save
  for the backward ones: cross-entropy's probabilities within (5 cols + 16) 2^-24 of the softmax, LayerNorm's means
  within (cols + 9) 2^-23 B + 2^-145 and its reciprocal deviations within (cols + 12) 2^-23 (K + B² K³) + 2^-100 K³.
  The clauses' rational bounds on the inputs are the largest input (times |s| for the softmax), and
  `NodesCausal.antt` gained `causal_open`, an opener like `rows_open`, since `softmax_causal_sem` unfolds nowhere else.
- **Forward residuals, the flow operations.** `crates/rt_tensor/specs/Calculus/ResidualFlow.antt` turns the
  clauses of `modulate` and `attention_fwd` into the forward residual `FwdRes` of `Residual.antt`, the `fres` of
  `Compose.antt`, on the lists the op layer hands over and for inputs within `R`, the bound `run_range` gives;
  NodesFlow's constructors unfold only below it, so the lemmas take a `NodeSem` with the equations of its fields
  and `NodesFlow/ResidualFlow.antt` applies them to `modulate_sem` and `attention_sem` (`modulate_fwd_res`,
  `attention_fwd_res`). Modulate: for finite inputs within `R ≤ 2^20` and a base finite and at most `2^20`, every
  output is within `2^-22 (R (|base| + R) + R) + 2^-148 (1 + R)` of `x (base + scale) + shift`. Attention: for
  finite qkv within `R ≤ 2^15`, at most `2^20` tokens and channels and a finite scale at most `2^10`, every output
  is within `ε_O (1 + K) R + 2^7 ε_G (1 + K) T R + 2^-124 T R + 2^-128` of the formula, where `K = |s| dh R²` bounds
  the scores' sizes (the clause's rational bound on them is the largest size itself, `qmax`), `ε_O = (30 dh + 11 T
  + 128) 2^-24` and `ε_G = (2 dh + 7) 2^-24`. The saved weights, which the semantics does not model, are 0 past
  the tokens a row sees and otherwise within `ε_W (1 + K) P + 2^6 ε_G (1 + K) + 2^-125` of the softmax `P` of the
  exact scores, `ε_W = (24 dh + 7 T + 100) 2^-24` (`attention_weights`), for the backward pass.
- **Backward residuals of the row, attention and unary operations.** `crates/rt_tensor/specs/Calculus/ResidualBwdRows.antt`
  (with `ResidualBwdRowsBase.antt`, `ResidualBwdRowsLn.antt`, `ResidualBwdRowsAttn.antt` and `ResidualBwdRowsUnary.antt`)
  proves the backward residual `BwdRes` of `Residual.antt` of each of these operations from its kernel's clause (and
  the hypotheses that clause names), a bound G on the upstream gradient and B on the inputs; a kernel that reads a
  saved tensor goes through one general step, `saved_bwd`: the clause bounds the result against the kernel's formula
  on the saved values, the forward residual puts the saved values within δ of the exact function of the inputs, the
  formula moves boundedly between the two, and at the exact values it is the node's local gradient. With u = 2^-24,
  n the row width and s the scale, the constants are these. Softmax rows (`softmax_bwd_res`, saved outputs within δ;
  `softmax_like_bwd` takes any node whose output is at most 1 and whose local gradient is that formula on its output,
  as the causal softmax's `cprob` and `cgrad` are, `cprob_le1`): (n + 4) 2^-23 |s| (n + 1) G + 2^-149 (1 + (2 n + 2) |s|
  + (n + 1) G) + |s| (2 n + 1) G δ. Cross-entropy (`ce_bwd_res`, |dout| ≤ G, saved probabilities within δ, none equal
  to its target, as the clause asks): (2^-22 + u + 2^-22 u) G (2 + δ) + 2^-150 + G δ. GLU (`glu_bwd_res`, nonzero
  upstream gradients and tame gates, as the clause asks): (2^-21 + u + 2^-21 u) G + 2^-150 + 2^-20 G B + 2^-148.
  LayerNorm (`ln_bwd_res`, saved mean and 1 / σ within δm and δr, K ≥ 1 / sqrt eps, X = (2 B + δm) (K + δr) and
  dX = (2 B + δm) δr + (K + δr) δm): (n + 10) 2^-23 (K + δr) (2 G + X² G) + 2^-120 (1 + K + δr) (1 + X) (1 + G + G X)
  + 2 G δr + δr X² G + 2 (K + δr) X G dX. Attention without the mask (`attn_bwd_spec`, for any node with attention's
  coordinate counts and local gradient `att_vjp`; saved weights within δ of `row_w`; dh = D / H, P = dh G B, S = |s|
  (P + T P)): (6 T + 3 dh + 15) u T S B + 2^-147 T (1 + P + T P) B + 2^-105 |s| T B + 2^-128 + (2 T + 2) u T G
  + 3 T 2^-150 + T B |s| ((P + T P) δ + T P δ) + T G δ. A unary operation (`unary_bwd_gen`, a derivative value at most
  FB in size and within E of the derivative): u G FB + 2^-150 + G E, with, per op in `ResidualBwdRowsUnary.antt` and
  ee e M = (2^-e + u + 2^-e u) M + 2^-150, (FB, E) = (1, 0) for neg, x + p0, ReLU, abs and clamp; (|p0|, 0) for
  x * p0; (e^B + E, ee 52 e^B) for exp; (1 + E, ee 52 1) for sin and cos; (2 B + E, ee 52 (2 B)) for x * x; (L + E,
  ee 52 L) for ln with L x ≥ 1; (L / 2 + E, ee 23 (L / 2)) for sqrt with L sqrt x ≥ 1; (L³ / 2 + E, ee 21 (L³ / 2)) for
  1 / sqrt x; (L² + E, ee 23 L²) for 1 / x with L |x| ≥ 1; (1 + E, 2^-20 + 2^-149) for the sigmoid; (1 + B + E,
  2^-20 (1 + B) + 2^-148) for SiLU; (1 + E, 2^-21) for tanh. `powf` is not covered: its clause asks that the
  derivative value itself be finite.
- **Backward residuals, the linear family.** `crates/rt_tensor/specs/Calculus/ResidualBwdLinear.antt` (with its
  helpers `ResidualBwdLinearGlue`, `-Elem`, `-Gemm`, `-Batch`, `-Move`, `-Sum`, `-Div` and `-Flow`) proves `BwdRes S ls
  dout p gs κ'` (`Residual.antt`) for every input position of the operations whose gradients `local_gradients` builds
  from copies, products, reductions and index maps, from the clauses of the kernels its arm calls, with the inputs at
  most B and dout at most G in size and the floats finite and within the caps the clauses ask (2^20 to 2^127). Reshape,
  Add's two inputs, Sub's a and a broadcast's a under add and sub receive dout itself, and Sub's b its negation, so
  κ' = 0. Mul's two inputs and a broadcast's a under mul take one rounded product, κ' = 2^-24 G B + 2^-150
  (`kappa_mul`), and Div's a one rounded quotient, κ' = 2^-24 G I + 2^-150 with I a bound on the divisor's
  reciprocals (`kappa_div`). Div's b takes three roundings and a negation, κ' = `kappa_divb G A I` (κ1 = 2^-24 G A +
  2^-150, κ2 = `kappa_div` (G A + κ1) I + κ1 I, κ' = `kappa_div` (G A I + κ2) I + κ2 I). A broadcast's b sums n terms:
  under add and sub κ' = n 2^-24 n G + n 2^-149 for `sum_cols` and `sum_mid` (`kappa_fold`) and (n + 136) 2^-27 n G +
  (n + 10) 2^-149 for `sum_rows` (`kappa_all`), under mul and div the same fold on the rounded terms plus n times their
  κ'. MatMul's input with K' terms (N for a, M for b, whatever ta and tb) is within (K' + 1) 2^-23 K' B G + 2^-149 (K' +
  1 + K' (B + G)) (`kappa_mm`, from `GemmClose` at alpha 1.0 and beta 0.0); MatMulBatched the same per item, through a
  transpose for ta with a shared b, and a shared b's gradient adds the column sum over the nb items, κ' = nb 2^-24 nb
  (M B G + κ) + nb 2^-149 + nb κ (`kappa_mmb`). SumAll, SumRows, SumCols and SumMid broadcast dout exactly (dout[0]
  times 1.0, 0 + dout), κ' = 0, and MeanAll's two roundings give 2^-24 G φ + 2^-150 + G (2^-24 / n + 2^-150) with φ =
  (1 + 2^-24) / n + 2^-150 (`kappa_mean`). Transpose, ScatterAdd (`gather_rows`), Patchify (`unpatchify`), Unpatchify
  (`patchify`) and Permute4 copy, κ' = 0; Gather (`scatter_add_rows` into zeros) adds n rows, κ' = 2 n 2^-24 n G + 2 n
  2^-150 (`kappa_gather`). Modulate's x is within 2^-22 G (|base| + B) + 2^-148 (1 + G) (`kappa_modx`), its cond, for
  disjoint windows, within (T + 1) 2^-23 T G B + T 2^-148 + T 2^-23 T G + T 2^-149 (`kappa_modc`). The constructors of
  `NodesFlow` and `NodesPermute` do not unfold outside their modules, so the lemmas of Modulate, Patchify, Unpatchify
  and Permute4 are stated for any semantics with those local gradients (the `vjp` and `nin` equations, `refl` where the
  constructor unfolds), and Permute4's takes the copy in its index map's form (`pσ`): the kernel's `Permuted4` through
  `inverse_perm`'s list is not reindexed to it yet.
- **The op layer on the CPU values, the elementwise backward, the broadcasts and GLU.** `ops.rt` gives
  `unary_bwd`, `binary_bcast_row`, `binary_bcast_col`, `binary_bcast_mid`, `glu` and `glu_bwd` the clause of
  `unary` above: the result's shape (for `glu`, x's dimension count and rows, and rows times half its last
  dimension of values), that the result is on its inputs' device, and, for any lists the tensors hold on the
  CPU, their lengths and the kernel's own clause, its integer arguments written on the input's shape fields
  (`rows`, the last dimension `item_or dims (ndim - 1) 0`, `dim(i)` as `item_or dims i 0`, and for GLU the
  half width `h`, the last dimension over 2). `unary_bwd`: every element is the IEEE product of the upstream
  gradient and a value `DerivModel` describes for the input (`BackwardElement`). The row, column and middle
  broadcasts: the element at `r cols + c`, `r cols + c` and `(o mid + m) inner + i` is `BinElement` of a's
  element there and `b[c]`, `b[r]` and `b[o inner + i]`, one IEEE operation on finite operands. `glu`: the
  element at `r h + j` is within `2^-21 |a| σ(b) + 2^-150` of `a σ(b)` for `a = x[r, j]` and `b = x[r, h + j]`
  of at least -64 (`GluForward`). `glu_bwd`: the gradients at `x[r, j]` and `x[r, h + j]` are within a part in
  `2^21` of `d σ(b)` and within `2^-20 |d a| σ(b) + 2^-148` of `d a σ(b) (1 - σ(b))`, with `d = dout[r, j]`
  (`GluElement`). The default tactic proves the six clauses alone, the accessors' `ensures` (`rows`, `cols`,
  `dim`, `with_cols`) carrying the shape fields into the kernels' indices; `add`, `sub`, `mul` and `div` keep
  `binary`'s clause, and the code of the operations is unchanged.
- **The op layer on the CPU values, the products, the transpose and the column sum.** `ops::matmul`,
  `matmul_batched`, `transpose` and `sum_cols` get clauses of the same three parts. `matmul`: with m, k and n read
  off the operands' dimensions as the `if`s on `trans_a` and `trans_b` choose them (`op_rows`, `op_cols` in
  `specs/Calculus/Gemm.antt`), every element on the CPU is the float of its fold from +0, one fused multiply-add per
  term whose rounded factor is not 0, and under `CellHyp` within (k + 1) 2^-23 of the size of its terms plus 2^-149
  (k + 1 + Σ |op(B)|) of the exact product (`GemmFold`, `GemmClose` at alpha 1.0 and beta 0.0, all four layouts);
  with beta 0.0 the old values are never read, so the clause holds for any list in their place. `matmul_batched`:
  the same for every batch item (`BatchFold`, `BatchClose`), b's stride k n for a 3-d `b` and 0 for a shared 2-d
  one. `transpose`: entry (b, j, i) of the result is x's entry (b, i, j), the same float (`TransposedBatched`, one
  batch item for a 2-d `x`). `sum_cols`: for at most 2^20 rows of finite values at most 2^50 in size, every element
  is finite and within rows 2^-24 of the sum of the magnitudes, plus rows 2^-149, of its column's exact sum
  (`TermsHyp`, `ColsSum`). The default tactic proves `transpose` and `sum_cols` alone; `proofs/OpsMatMul.antt`
  answers the products (the `if` arms' dimensions, the kernel's fold moved onto the op's lists, `ginit_zero`,
  `close_fold`, `close_batch`). The code of the operations is unchanged.
- **The op layer on the CPU values, reductions and data movement.** `ops.rt` gives the same three-part clause
  (shape, device through `on_cpu`, and on the `cpu_values` lists their lengths and the kernel's own clause) to the
  reductions and copies the graph calls. `reduce_rows`, `sum_rows`, `mean_rows`: every element is `ReduceModel` of
  its row (`row_at`; a sum is `sum_all`'s fold, within (n + 136) 2^-27 of the sum of the magnitudes). `sum_mid`:
  `MidSum`, a fold from +0 within mid 2^-24. `sum_all`: `SumAllValue` and `SumAllNear` under `SumHyp`. `sum_all_dev`:
  its one element is the IEEE product of the factor and a float of which `sum_all`'s clause holds, one more rounding
  (`BinElement` of `Mul`), and `fill_from_scalar`'s every element that of the scalar's one value and the factor.
  `permute4`: `perm` is a permutation of 0..4 (`PermOk`'s two parts) and the values move as `Permuted4` says over x's
  own dimensions; `inverse_perm`: perm[j] maps back to j for every j whose image no other entry shares.
  `gather_rows`: `Gathered`, with every index below the table's rows. `scatter_add_rows_`: `ScatterAdded`, the fold
  of rounded additions, and `scatter_add_rows` the same over `rows * cols` copies of +0. `patchify`, `unpatchify`:
  `Patchified`, `Unpatchified`, the same floats. In `lib.rt`, `Tensor::zeros` holds `replicate n` +0, `full` and
  `fill_` n copies of the value, `from_vec` its vector, and `alias` and `reshape_` the values they had. The default
  tactic proves these alone but for `sum_all_dev` and `fill_from_scalar` (`proofs/OpsReductions.antt`: a product
  step of finite operands is the IEEE product), `permute4` (`proofs/OpsMovement.antt`: the kernel's dimension array is
  x's, and the check's loop keeps the entries it has passed below 4, distinct and marked) and `scatter_add_rows` (the
  zeros' width is src's when there is a row); the loops of `permute4` and `inverse_perm` have their invariants in
  `proofs/Invariants.antt`, and the code is unchanged.
- **The op layer, the row operations.** `ops.rt` gives `softmax_rows`, `softmax_causal`, `softmax_rows_bwd`,
  `cross_entropy`, `cross_entropy_bwd`, `layernorm_rows` and `layernorm_rows_bwd` the clause of the first operations:
  the results' shapes (one dimension for the loss, the means and the reciprocal deviations), that every result is on
  its inputs' device, and, for any lists of values the tensors hold on the CPU, their lengths and the kernel's own
  clause on those lists, with the shape's row count and last dimension for the kernel's `rows` and `cols`.
  `softmax_rows`: for rows of at most `2^20` finite inputs with `|x s| ≤ Z ≤ 2^20` and a finite scale, every element
  is finite and within `(5 n + 16 + 3 Z) 2^-24` of the softmax of its scaled row (`SoftmaxRowsFwd`). `softmax_causal`:
  the masked elements are `+0` and each row's unmasked prefix is within that bound, for the prefix's length, of the
  softmax of the prefix (`SoftmaxCausalFwd`). `softmax_rows_bwd`: for rows in `SoftmaxRowsHyp`'s range every element
  is finite and within `(n + 4) 2^-23` of the size of its terms, plus an underflow part, of
  `s y_c (g_c - Σ_j g_j y_j)` (`SoftmaxRowsGrad`). `cross_entropy`: the probabilities are `softmax_rows`'s at scale
  `one`, and the loss tensor's one value is within `(5 cols + 80 + 4 X) 2^-24 + (2 rows + 2)(2 X + 23) 2^-24` of the
  mean of the rows' cross-entropies, for logits at most `X ≤ 2^20` and labels inside their rows (`CrossEntropyMean`).
  `cross_entropy_bwd`: with `dout` the one value of the `dout` tensor, every element is, under the kernel's
  hypotheses, the rounding of a value within a part in `2^22` of `dout / rows (p - t)`, `t` being 1 in the label's
  column and 0 elsewhere (`CrossEntropyElement`). `layernorm_rows`: for rows of at most `2^20` finite inputs at most
  `2^20` in magnitude and a normal `eps` at most `2^20`, every mean, reciprocal deviation and output is within
  `(n + 9)`, `(n + 12)` and `(3 n + 32)` `2^-23` of the size of its terms, plus a part near the subnormals, of its
  row's exact one (`MeanClose`, `RstdClose`, `OutClose`). `layernorm_rows_bwd`: every element is finite and within
  `(n + 10) 2^-23` of the size of its terms, plus a part near the subnormals, of the exact formula on its rows of
  `dout` and `x` with the row's saved mean and reciprocal deviation (`LayerNormBwdElement`). The default tactic proves
  six of the clauses alone; `cross_entropy` stores its loss with `l[0] = ...`, so its answer (`proofs/OpsRows.antt`)
  reads element 0 of the stored list (`set_at`) and lets the tactic finish. The code of the operations is unchanged.
- **The op layer, the flow operations.** `attention_fwd`, `attention_bwd`, `modulate` and `modulate_bwd_cond`
  (`crates/rt_tensor/src/ops.rt`) state their results' shapes, that the results are on their inputs' device, and, on
  the CPU values, the lengths and the kernel's own clause, with the kernel's sizes read off the input shapes (b, t and
  d from `qkv` [b, t, 3 d] or `x` [b, t, d], c the columns of `cond`). `attention_fwd`: the output [b, t, d] and the
  saved weights [b heads, t, t] (their `ndim`, `numel` and `rows`, all that `Shape::d3` states) satisfy `AttnFwdOut`
  under `AttnFwdHyp`, the row clause of `attention_row` on the tokens each query row sees, causal or not.
  `attention_bwd`: the gradient has qkv's shape and satisfies `AttnGradFull` under `AttnHyp`, every query, key and
  value gradient the fold of the kernel's rounded terms, a query's or key's within (6 t + 3 dh + 15) 2^-24 and a
  value's within (2 t + 2) 2^-24 of the size of its terms, plus an underflow part, of the exact formula. `modulate`:
  every element is `ModOut`, the IEEE result of x (base + scale) + shift, and for finite inputs of magnitude at most
  2^20 within 2^-22 of the size of its terms plus 2^-148 (1 + |x|) of the exact value, with the shift window that
  `cpu_shift` (`specs/Calculus/Modulate.antt`) gives for `shift_at`: none for a negative offset, so x's gradient,
  which `local_gradients` takes with `shift_at = -1`, is `ModOut` without a shift, else the offset as a `usize` (it
  wraps only from 2^32 on, on a 32-bit target; `cpu_shift-pos`). `modulate_bwd_cond`: a position of the scale window
  holds `ScaleGrad`, one of the shift window `ShiftGrad` (the folds of g x and of g over the tokens, within (t + 1)
  2^-23 and t 2^-23 of the sum of their terms' magnitudes, plus t 2^-148 and t 2^-149), any other +0. The default
  tactic proves the four clauses alone; `shift_window`'s new clause (the window `cpu_shift (2 ^ usize_bits) shift_at`)
  is answered in `proofs/OpsFlow.antt`, its cast being `modulo` by the address space. The code is unchanged.
- **The residuals on the constructors, and what a range holds.** The constructors of `NodesFlow`, `NodesPermute` and
  `NodesCausal` unfold only below their modules, so each has a child `Glue.antt` that reads their fields there (`refl`):
  `modulate_sem-dom`, `-fwd`, `-vjp`, `-vjp-x`, `-vjp-cond`; `attention_sem-dom`, `-fwd`, `-vjp` (with any proof of
  0 < T); `patchify_sem-fwd`, `-vjp` and `unpatchify_sem-fwd`, `-vjp`; `permute4_sem-dom`, `-fwd`, `-vjp`;
  `softmax_causal_sem-dom`, `-fwd` (the masked rows `cprob`) and `-vjp` (`cgrad`). Each also applies the generic
  backward residuals to its constructors, with what the domain holds read from the domain proof: `modulate_bwd_x_res`
  and `modulate_bwd_cond_res` (κ' = `kappa_modx`, `kappa_modc`), `patchify_bwd_res` and `unpatchify_bwd_res` (κ' = 0),
  `attention_bwd_res` (`attn_bwd_spec` on `attention_sem` without the mask), `softmax_causal_bwd_res` (`softmax_like_bwd`
  on the masked rows, with the plain rows' constant) and `permute4_bwd_res`, now from the kernel's own clause:
  `permute4(dout, inverse_perm(perm))` with dout's dims d (p j) and the inverse q[p j] = j puts output (o0, ..., o3) at
  `out4` = enc d o and reads dout at `src4`, the sum of o_a times dout's stride of axis q a, which is pσ d p (enc d o)
  (`src4-inv`, the four terms in another order), so `Permuted4` gives the gradient exactly (`permute4_bwd-elems`, κ' =
  0). For `Compose.run_range`, every perturbation record whose `Range` does not unfold elsewhere says what a point in
  range holds: `X_perturb-within` (the input at most B) for the eighteen unary records and `X_perturb-range` (each
  coordinate's range, what `pos_range_of` and `nz_range_of` take) for the eight with a domain or a kink;
  `matmul_perturb-within` and `matmul_batched_perturb-within` (both operands at most B); `modulate_perturbsem-range`
  and `attention_perturbsem-range` (`mod_range`, `att_range`, through PerturbFlow's `modulate_perturb-range` and
  `attention_perturb-range`); and `softmax_perturb-range`, `cross_entropy_perturb-range`, `glu_perturb-range` and
  `layernorm_perturb-range` (the input at most B, 0 < cols, and for cross-entropy 0 < rows and every label below cols).
- **Two backward gaps closed: `powf` and causal attention.** `DerivModel`'s `Pow` case gains a fifth part: for
  a finite `x > 0` and a finite `p0` with `|p0| ≤ 2^10`, the derivative value is finite when `(1 + |p0|) x^(p0 - 1)
  ≤ 2^120` (`pow_finite` in `proofs/PowDerivative.antt`: `x^e` is within `307800 2^-24` of `x^(p0 - 1)` relatively,
  `pow_q_near`, so `powf`'s result is finite and its product with `p0` is in range); the four bounds keep their
  finiteness premise. `specs/Calculus/ResidualBwdPow.antt` then proves Pow's backward residual for inputs with
  `x^(p0 - 1) ≤ L` and `(1 + |p0|) L ≤ 2^120`: u G FB + 2^-150 + G E with FB = |p0| L + E and E = 2^-5 |p0| L +
  2^-139 (`pow_bwd_res`), 2^-22 |p0| L + 2^-139 where `p0 - 1.0` is exact (`pow_bwd_res_exact`), or (4 + 301 |p0 -
  1|) 2^-24 |p0| L + 2^-139 (`pow_bwd_res_gen`). `specs/Calculus/ResidualBwdCausalAttn.antt` proves causal
  attention's: `attention_bwd` folds over all T tokens with the saved weights, and at the exact prefix weights
  extended by 0 (`wexc`) its formulas are the causal local gradient `att_vjp s true` (`kphi_exc`: a term with a
  zero weight is 0, and the folds over T are the folds over the prefix); the saved weights are within δ of those
  below each prefix and exactly 0 past it, so `attn_causal_bwd_spec` has the non-causal constant errQK + errV + att_L.
  `attn_causal_bwd_kernels` takes δ and the zeros from the forward kernel's clause (`attention_weights`), δ =
  `att_wkappa T dh s B 1`, which makes the constant explicit in T, dh, s, B and G; `NodesFlow/ResidualBwdAttn.antt`
  states both cases on `attention_sem` itself (`attention_bwd_res`, `attention_causal_bwd_res`,
  `attention_causal_bwd_kernels_res`).

- **The graph's float clauses.** `crates/rt_nn/specs/Values.antt` restates the `ensures` of every op-layer function
  `graph.rt` calls as a relation between tensors (`Rel_<function>`: the clause's text, with `result` named) and gives
  each node its forward clause, `OpRel A op t x y`, by cases on the operation: the relation of the function its
  forward method called, between the node's value `t` and its inputs' values `x` and `y` (`y` is `x` for one input),
  with the arguments the method did not keep named (`reshape`'s shape, `scatter_add`'s rows, `unpatchify`'s channels
  and sides, `mean_all`'s factor `f`, whose `canonicalize` is the IEEE quotient of 1.0 by `n as f32`); `A` is
  `2 ^ usize_bits`, through which `modulate`'s shift offset is cast. `NodeValues A nodes m` reads node m and its two
  inputs from the list and states `OpRel` on their values when none of the three is freed, and `values_ok A nodes`
  says that every node satisfies it and that every node not freed keeps the shape it was made with (the one
  `dims_at` reads). `push` requires the new node's clause against the list (`NewValues`), which the default tactic
  proves in every forward method from the op layer's `ensures`; `push` (`values_ok-snoc`), every forward method,
  `param`, `input`, `reset` (`values_ok-take`), `zero_grad`, `accumulate`, `local_gradients` and `backward` ensure
  `values_ok A old → values_ok A new`, `backward` and the two clearing loops through their loop invariants (a
  replaced gradient keeps every clause, `values_ok-regrad`; a freed node and the nodes that read it are exempt,
  `values_ok-free`). It is not a type invariant: `set_value` replaces a node's value and `adam_update` changes a
  parameter's values in place after `backward`, so a node computed from the old values no longer satisfies its
  clause, and nothing at run time marks it. `local_gradients` ensures `GradsOk A dev nodes id dout result`: the list
  holds one pair per position of `grad_plan` (the inputs that need a gradient, in the order the arm pushes them:
  a's then b's for an addition, a product, a quotient, both matrix products and a modulation, b's then a's for a
  subtraction and every broadcast, the one input of every other operation), each pair naming that position's input and carrying a gradient
  that satisfies `GradRel`, by cases on the operation and the position: the relations of the functions the arm
  calls, on the upstream gradient, the inputs' values and the node's own or saved tensors (the softmax's output,
  cross-entropy's probabilities, attention's weights, LayerNorm's means and reciprocal deviations), every tensor in
  between named (the three steps of a divisor's gradient, the zeros of the reductions, the broadcasts' reductions,
  a shared operand's per-batch products and their reshapes, `inverse_perm`'s result). A gradient handed on as it is,
  or its clone, has the upstream gradient's shape, device and values (`Same`): `Tensor`'s `Clone` now states that
  relation as its `is_clone`, from `to_device`'s new clause (the copy is on the device asked for, and a copy from the
  CPU to the CPU has the same values). `accumulate` ensures `Accumulated`: node v gains a gradient g' and nothing
  else changes, g' being, where v had a gradient g, `axpy_(1.0, c, g)`'s result (every element the fused multiply-add
  of 1.0, the contribution's element and the old one, rounded once) and otherwise the contribution reshaped to the
  node's value's shape, with its values. Every relation keeps its function's device conjunct, so every node's value
  is on its first input's device (`OpRel-cpu`), and on a graph with no node freed whose parameters and inputs are on
  the CPU every value is (`cpu_of_leaves`); that a leaf is on the graph's device is not stated, since `Device`'s
  derived `==` gives a proof nothing. The default tactic proves every forward method's new clause, 25 of the 29 arm
  goals of `local_gradients`, `bcast` and `reduce`; `proofs/Values.antt`, `proofs/Grads.antt` and `proofs/Chain.antt`
  answer `push`, `accumulate`, the clearing loops, `bcast_backward`, the three broadcast arms, the batched product's
  arm and the values part of `backward`'s loop. Each arm of `local_gradients` ends in `return out;`, the same code
  with one goal per arm, and `graph.rt`'s `Broadcast` is `pub(crate)` so that a clause can name it.

- **The composed bound on `backward`'s floats.** `backward` ensures, beside its arena's invariants, `BackwardRan`
  (`specs/Walk.antt`): its result comes from the node list on entry by the seed (one element 1.0 accumulated into
  the loss) and then `L + 1` iterations, each at node `L - k`: a node without `needs_grad` is skipped, otherwise its
  gradient is taken and the node is skipped if it had none, gets it back if it is a parameter, and else hands the
  pairs `local_gradients` returned (`GradsOk`) to `accumulate` one after the other (`AccSeq`) and is freed unless it
  is the loss. Both loops carry it (`WalkAt`, `InnerAt`), with `accumulate` and `local_gradients` ensuring that they
  keep the graph's device. `specs/Float.antt` proves, for every such run, `float_bound`: for the arena on entry, any
  curve C and any constants K of `Compose.antt`, under `FloatHyps` (the arena's invariants, the loss of one element, no
  gradient on entry, the CPU, the exact model at C.t0 in range with margins, the leaves exact, every forward kernel
  within `kappa` of its formula, `FwdOkAt`, every backward kernel's gradient within `kappa'` of the local gradient,
  `BwdOkAt`, `alpha` at least two FMAs' error and the accumulated sizes at most `2^125`), every node's gradient after
  `backward` is within `gamma A K L a` of `(bwd A C L (L + 1)).g a`, which `graph_chain_rule` proves is the derivative
  of the loss along C; `backward` ensures it (`FloatBound`, at its logic level 2). The proof carries Compose's `Kept`
  along the walk with the run's gradients as data (`FKept`; `ComposeStep.antt`, `Calculus/Accumulate.antt`,
  `FloatRun.antt`, `FloatPlan.antt`). `FloatIface.antt` states the residuals per operation (`FwdOp`, `BwdOp`, with
  every node's perturbation data `perturb_of`), `FloatBound.antt` the theorem at that level (`graph_float_bound` under
  `RunHyps`), and the family modules prove every operation's `FwdOp` and `BwdOp` from its clauses (the bullets
  below). `specs/FloatFinal.antt` assembles the concrete theorem, which `backward` ensures too
  (`FloatBoundConcrete`):

  `graph_float_bound_concrete`: for the graph with the node list `nodes0` on entry to `backward`, `persistent`
  parameters, the loss `L` and the graph's device, for any curve C of its values and any ranges `B m`, `M m` of its
  nodes' exact inputs, under `ConcreteHyps`, every result of `backward` leaves on every node `a` (every parameter
  among them) a gradient whose real values (0 for none) are within `gamma_c nodes0 persistent L B M a` of
  `(bwd A C L (L + 1)).g a`. `gamma_c` is Compose's `gamma` for the constants `consts_concrete nodes0 persistent B M`:
  node m's forward residual `kappa m D` is its operation's constant (`kappa_of`, the family's `kappa_<op>`) at the
  range `(B m + D, M m - D)`, its backward residual `kappa' m D G` the operation's backward constant (`kappa'_of`)
  there with an upstream gradient at most G, and `alpha S = 2^-22 S + 2^-148` (`alpha_c`, two FMAs by 1.0), so gamma
  is an explicit recursion in B, M and the nodes' sizes and parameters. With `graph_chain_rule`,
  `graph_float_chain_concrete` adds that along any curve of the parameters with velocities `w` (inputs fixed, every
  other node its formula) the loss has the derivative `Σ_a Σ_c w a c (bwd …).g a c`, and the f32 gradients give
  `Σ_a Σ_c w a c gvals a c` within `Σ_a Σ_c |w a c| gamma_c a` of it. `ConcreteHyps` is the whole hypothesis list:
  - the arena as `Graph` keeps it (`persistent ≤ length nodes0`, `ordered`, `flags_ok`, `sizes_ok`) and the graph's
    clauses (`values_ok`), which every method keeps;
  - on entry: the loss a node of one element, no node with a gradient, no node freed, the graph's device the CPU;
  - every leaf's value on the CPU (`push` asserts the graph's device but no clause records it; the clauses carry it
    from the leaves to every node, `cpu_of_leaves`);
  - the leaves' lists, the parameters' and the nodes' without inputs: finite (a fact of the data) and of their
    shapes' element counts (Tensor's ghost invariant `sized` says so, but a spec cannot name a ghost field). Every
    other node's are derived: the counts from the lengths the forward clauses state (`FloatLengths.antt`), the
    finiteness by an induction over the nodes that runs the forward bounds alongside (`finite_c`: a node's inputs
    are in range by the forward bounds below it, `run_range_to`, and its kernel's clause under its forward condition
    makes its output finite, `fin_of` and the families' `fin_<op>`);
  - the exact model at C.t0: every node with inputs its formula there, its inputs in the range `(B m, M m)` of its
    perturbation data with `0 < M m` and `Din m + Din m ≤ M m` (`Din` for these constants), and the leaves' values
    the stored ones;
  - `FloatCovered`: every node's family conditions, forward at every node with inputs at the range
    `(B m + Din m, M m - Din m)`, backward at every node from the parameters up to the loss that needs a gradient at
    that range and the walk's gradient bound there (`Gat`), each where that range's margin is positive (so the
    families' `0 < M` comes free). They are caps on the bounds, sizes and parameters (the bullets below give each
    operation's). A cross-entropy's labels come from its clause (`ops::cross_entropy` checks each label against the
    columns and now says so), and the signs `0 ≤ B` and `0 ≤ G` of the products and the gather from the range of the
    operands and the bound on the upstream gradient wherever the node has an operand or an output coordinate; where
    it has none, the residual at the bound 0 serves (its gradients have no coordinate either, or, for a gather with
    no index, the same constant). One sign stays: `0 ≤ G`, the walk's bound, at a batched product with an empty
    output, whose operands' gradients, sums of no terms, still carry an underflow term;
  - room for the accumulations: every size an accumulation adds at most `2^125` (`Sat`).

  The families' shape conditions are not hypotheses: `Shape::d2`, `d3` and `d4` state their dimensions, and
  `ops::transpose` (also that its input is 2-d or 3-d), `permute4`, `scatter_add_rows`, `patchify`, `unpatchify`,
  `matmul_batched` (also that `a` is 3-d and `b` 2-d or 3-d with `a`'s batch and the inner sizes equal, as it asserts)
  and `attention_fwd` state their results' (stronger `ensures`, with `Values.antt`'s `Rel_*` restating them), and
  `FloatFinal.antt` reads each condition off the node's own clause (`transpose_dims`, `permute4_dims`, `scatter_cols`,
  `patchify_batch`, `unpatchify_dims`, `bmm_shape`, `attention_sizes`). `unpatchify`'s goal, which the default tactic
  proved alone before, is answered by hand (`proofs/OpsMovement.antt`): `d4`'s four more facts take the tactic past
  its limit. No operation is left uncovered: with the product's dimensions in its clause, `bwd_matmul_batched` covers
  a transposed `a` with a shared 2-d `b` too, through the transposed product `BatGradA` names.
- **The products' residuals from their clauses.** `crates/rt_nn/specs/FloatFwdMatMul.antt` and `FloatBwdMatMul.antt`
  prove `FwdOp` and `BwdOp` (`FloatIface.antt`) for `Op.MatMul` in its four layouts and `Op.MatMulBatched` with a
  shared 2-d or a batched 3-d `b`, from the clauses of `ops::matmul`, `ops::matmul_batched` and of the products
  `local_gradients` runs (`OpRel`, `GradRel`), through `ResidualMatMul.antt` and `ResidualBwdLinear.antt`. `MatMul`
  forward (`fwd_matmul`, `FwdCond_matmul`): for `1 ≤ K ≤ 2^20` terms and `K B² ≤ 2^120`, the constant `mm_kappa K B =
  (K + 1) 2^-23 K B² + 2^-149 (K + 1 + K B)`; with one term the clause's list lengths fix the node's `M` and `N`.
  Backward (`bwd_matmul`, `BwdCond_matmul`): for the node's `M` and `N` from 1 to `2^20` and `0 ≤ B, G ≤ 2^40` (the
  cap the GEMM lemmas put on the operands and `dout`), every gradient is a finite list of its input's size within
  `kappa_mm N B G + kappa_mm M B G`, with `kappa_mm k B G = (k + 1) 2^-23 k B G + 2^-149 (k + 1 + k (B + G))` (a's
  gradient sums `N` terms, b's `M`). `MatMulBatched` (`fwd_matmul_batched`, `bwd_matmul_batched`): the same caps on
  `K`, `M` and `N` per item, and the node's sizes as the op makes them (`BMMShape`: a 3-d `[nb, M, K]` or `[nb, K,
  M]`, `b` a shared `[K, N]` or `[N, K]` or a batch `[nb, K, N]` or `[nb, N, K]`, the node `[nb, M, N]`).
  `ops::matmul_batched` asserts these and builds `Shape::d3(batch, m, n)`, and its clause now states them (the
  result's dimensions, `a` 3-d, `b` 2-d or 3-d with `a`'s batch, the inner sizes equal), so `FloatFinal.antt` reads
  `BMMShape` off the node's clause (`bmm_shape`). A shared `b`'s gradient is the column sum of the per-item gradients:
  the condition adds `1 ≤ nb ≤ 2^20` (with no item the reshaped sum's width is not fixed) and `M B G + kappa_mm M B G
  ≤ 2^50` (`sum_cols`' cap), and b's constant is `kappa_mmb nb M B G = nb 2^-24 nb (M B G + κ) + nb 2^-149 + nb κ`, `κ
  = kappa_mm M B G`; the backward constant is `kappa_mm N B G` plus b's. A transposed `a` with a shared `b`, whose
  gradient `local_gradients` computes as the transpose of a per-item product (`BatGradA`'s intermediate `t`), is
  covered since `ops::matmul_batched`'s clause states its result's dimensions (`[nb, M, K]` for `t`; `bA3` of
  `ResidualBwdLinearBatch.antt`), and the same clause gives `BMMShape` (`FloatFinal.antt`). No kernel clause changed:
  the GEMM clauses exclude no case.

- **The op-level residuals of the elementwise family.** `crates/rt_nn/specs/FloatFwdUnary.antt`, `FloatBwdUnary.antt`
  and `FloatBwdBinary.antt` prove `FwdOp` and `BwdOp` of `FloatIface.antt` for `Op.Unary` (all eighteen `UnOp`s),
  `Op.Binary`, `Op.BcastRow`, `Op.BcastCol`, `Op.BcastMid` (add, sub, mul, div, both positions) and `Op.Glu`, from the op
  layer's clauses (`OpRel`, `GradRel`), the range of each node's perturbation data and the residual lemmas, under
  Type-0 conditions on the range's bound B and margin M, the upstream gradient's bound G and the node's parameters
  (`FwdCond_unary`, `FwdCond_binary` for the four binary variants, `FwdCond_glu`, `BwdCond_unary`, `BwdCond_binary`,
  `BwdCond_bcast` with the reduction's term count, `BwdCond_glu`), with explicit constants (`kappa_unary`,
  `kappa_binary`, `kappa_glu`, `kappa'_unary`, `kappa'_binary`, `kappa'_bcast`, `kappa'_glu`). Forward: 0 for -x,
  ReLU, |x| and the clamp (finite bounds); one rounding, 2^-24 Y + 2^-150, for x x, x p0, x + p0 (finite p0) and 1 / x
  (Y = B B, B |p0|, B + |p0|, B, each at most 2^127); a part in 2^e, rel e Y + 2^-150 with rel e = 2^-e + 2^-24 +
  2^-e 2^-24, for exp (Y = e^B ≤ 2^127), log, sqrt (e = 2000) and 1 / sqrt x (Y = B ≤ 2^127), powers (finite p0,
  Y = e^(|p0| B) ≤ 2^127), SiLU (B ≤ 64, Y = B), tanh, sin, cos (Y = 1, no condition) and the sigmoid (B ≤ 64); the
  ops with a domain ask a positive margin; 2^-24 (B + B) + 2^-150 for add and sub and 2^-24 B B + 2^-150 for mul and
  div (a positive margin), elementwise and broadcast alike; 2^-21 B + 2^-150 for GLU (B ≤ 64). Backward: each
  gradient is a finite CPU list of the input's size; for a unary op `un_err G FB E` = 2^-24 G FB + 2^-150 + G E,
  with the derivative value's bound FB and error E at B (L = B for log, sqrt, 1 / sqrt x and 1 / x, L =
  e^(|p0 - 1| B) for powers, whose clause asks |p0| ≤ 2^10 and (1 + |p0|) L ≤ 2^120), a positive margin, the
  derivative clause's caps (B ≤ 2^100 for exp, x x and log, B ≤ 2^100 with B^3 ≤ 2^100 for 1 / sqrt x, B ≤ 2^50 with
  B B ≤ 2^100 for 1 / x, B ≤ 64 under the sigmoid) and G FB ≤ 2^120; `glu_err G B` for GLU (B ≤ 64, G and G B at
  most 2^120); 0 for add and sub, 2^-24 G B + 2^-150 for mul (G, B ≤ 2^60), the larger of the quotient's and the
  divisor's chain's constant for div (`DivbHyp G B B`, a positive margin); for a broadcast, the larger of the big
  input's constant and the small input's, the reduction's fold error (`kappa_fold` over the rows or the middle axis,
  `kappa_all` over the columns) of terms at most G, G B + κ or G B^3 + κ plus the count times κ, for at most 2^20
  terms of at most 2^50. No condition says that a value is other than 0: `ForwardModel` now states the exact result
  where the formula is 0 (a finite float of value 0 for x x, SiLU, tanh and sin at 0, x p0 = 0 and x + p0 = 0, and
  1.0 for `x.powf(0)`), `DerivModel` too (Square and Cos at 0; Tanh's `1.0 - t * t` is exactly 1 at 0), and
  `GluElement` for a 0 upstream gradient (`proofs/ZeroCases.antt`: a product or a sum of value 0 is a 0, the
  library's `sin` and `tanh` keep a 0), so the residual lemmas no longer ask for nonzero inputs, upstream gradients
  or exponents; the unary backward residuals and GLU's also give the gradients finite (`UnBwd`, `glu_bwd_fin`).

- **The linear family's residuals, from the clauses.** `crates/rt_nn/specs/FloatFwdLinear.antt` and
  `FloatBwdLinear.antt` prove `FwdOp` and `BwdOp` for SumAll, MeanAll, SumRows, SumCols, SumMid, Transpose, Reshape,
  Permute4, Gather, ScatterAdd, Patchify and Unpatchify from the forward method's clause (`OpRel`) and the clause of
  the gradient `local_gradients` hands on (`GradRel`), each under a Type-0 condition (`FwdCond_<op>`, `BwdCond_<op>`)
  and with an explicit constant (`kappa_<op>`, `kappa'_<op>`); the backward lemmas also show the gradient a finite CPU
  list of the input's size. With n the input's count, R, C and M its rows, columns and middle size, N the index count,
  u = 2^-24 and eta = 2^-150. Forward, for B <= 2^50: SumAll (n + 136) 2^-27 n B + (n + 10) 2^-149 and MeanAll ((n +
  136) 2^-27 + 3 u) B + 2 (n + 10) 2^-149 + eta for n <= 2^20 (the factor `1.0 / n as f32` is the rounding of 1 / n,
  `mean-factor`), SumRows (C + 136) 2^-27 C B + (C + 10) 2^-149 for C <= 2^20, SumCols R 2^-24 R B + R 2^-149 for R <=
  2^20, SumMid M 2^-24 M B + M 2^-149 for M <= 2^20; ScatterAdd 2 N u N B + 2 N eta for N <= 2^20 and B <= 2^64; 0 for
  the copies: Transpose of a 2-d or 3-d input, Reshape, Permute4, Gather and Patchify with no other condition, and
  Unpatchify when the output's dimensions are those the semantics reads (its d0 the input's, d1 p^2 the input's d2,
  and a 4-d shape's row and element counts), which `ops::unpatchify`'s clause now states (`FloatFinal.antt`'s
  `unpatchify_dims`). Backward: MeanAll u G ((1 + u) / n + eta) + eta + G (u / n + eta) (`kappa_mean`) for n <= 2^20
  and G <= 2^60; Gather 2 N u N G + 2 N eta (`kappa_gather`) for N <= 2^20 and 0 <= G <= 2^64; SumAll, SumRows,
  SumCols and SumMid u G + eta for G <= 2^127, since `s * 1.0` and `0 + g` are exact only on values of binary32 and
  `BwdOp` gives the upstream gradient's floats finite, not of the format; 0 for the copies: Reshape and Unpatchify
  with no condition, and Transpose, Permute4, Patchify and ScatterAdd when the node's own dimensions are those the
  backward kernel reads off dout (the input's transposed or permuted, its batch size, the source's columns), which the
  forward clauses now state (`FloatFinal.antt` reads them off). `perturb_of`'s Permute4 case is now the general
  `permute4_perturb` (`specs/Calculus/NodesPermute/Perturb.antt`: the input at most B and p a permutation; FB = B, LF
  = 1, JB = 1, LJ = 0), and the index maps' ranges are read through `index_perturb-range`, `patchify_perturb-range`
  and `unpatchify_perturb-range`.

- **The row operations' residuals at the op level.** `specs/FloatFwdRows.antt` and `specs/FloatBwdRows.antt` (rt_nn)
  prove `FwdOp` and `BwdOp` of `FloatIface.antt` for `Op.Softmax` (plain and causal), `Op.CrossEntropy` and
  `Op.LayerNorm`, from the forward method's clause (`OpRel`), the clause of the gradient `local_gradients` hands on
  (`GradRel`) and the residual lemmas, each under a Type-0 condition on the node's sizes, its parameters and the bounds B
  (of the range) and G (of the upstream gradient), with an explicit constant; n is the number of columns. Softmax, plain
  and causal: `FwdCond_softmax` (n at most 2^20, a finite scale s, B |s| at most 2^20), `kappa_softmax` =
  (5 n + 16 + 3 B |s|) 2^-24; `BwdCond_softmax` adds |s| and G at most 2^50, `kappa'_softmax` = (n + 4) 2^-23 |s| (n + 1) G
  + 2^-149 (1 + (2 n + 2) |s| + (n + 1) G) + |s| (2 n + 1) G δ, δ the forward constant. The causal softmax has
  perturbation data now (`NodesCausal/Perturb.antt`, `softmax_causal_perturb`: the plain softmax's on each row's prefix and
  0 on the masked entries, with the same constants), which `perturb_of` gives it. Cross-entropy: `FwdCond_ce` (at most
  2^20 rows and columns of logits, every row's label a natural number, B at most 2^20), `kappa_ce` =
  (5 n + 80 + 4 B) 2^-24 + (2 rows + 2) 2^-24 (2 B + 23); `BwdCond_ce` is the same condition, `kappa'_ce` = 2^-22 G
  + 2^-148 + G (5 n + 16) 2^-24. LayerNorm: `FwdCond_layernorm` (n at most 2^20, eps finite, at most 2^20 and at least
  2^-126, B at most 2^20), `kappa_layernorm` = (3 n + 32) 2^-23 (2 B) (K + B² K³) + 2^-96 (1 + 2 B) (1 + K + K³) with
  K = 1 / sqrt eps; `BwdCond_layernorm` (n below 2^20, eps as above, B and G at most 2^20, and the caps B + dm and K + dr
  at most 2^20 on the saved statistics, whose residuals are dm = (n + 9) 2^-23 B + 2^-145 and dr = (n + 12) 2^-23
  (K + B² K³) + 2^-100 K³), `kappa'_layernorm` = `ln_err` n G (K + dr) X + `ln_lip` G (K + dr) X dX dr, with
  X = (2 B + dm) (K + dr) and dX = (2 B + dm) dr + (K + dr) dm. No condition asks a value to be nonzero, which took two
  stronger clauses. `SoftmaxFwdElement` now says too that every softmax output lies in [0, 1] (the largest exponential
  rounds to 1, the fold from +0 is at least each of its terms, and 1 / sum, in (0, 1], rounds up by at most 2^-25, so
  each product rounds to at most 1: `proofs/SoftmaxFwdMath.antt`, `softmax_unit`), which `softmax_rows_bwd`'s hypotheses
  ask of the saved outputs and `cross_entropy_bwd`'s of the saved probabilities. `CrossEntropyElement` gains
  `CrossEntropyClose`: for a probability in [0, 1], every element `cross_entropy_bwd` writes is finite and within 2^-22
  of the size of dout / n (p - t) plus 2^-148, in every case, a zero difference (the element is then a signed 0, which
  the clause states too) and a quotient below the normal range included (`proofs/CrossEntropyClose.antt` and
  `CrossEntropyBwd.antt`, `ce_close`; `ce_bwd_close_res` is the residual on it).
- **The flow operations' residuals, from their clauses.** `crates/rt_nn/specs/FloatFwdFlow.antt` and
  `FloatBwdFlow.antt` prove `FwdOp` and `BwdOp` for `Op.Modulate` and `Op.Attention` (causal or not) from the clauses
  the forward methods and `local_gradients` hold (`OpRel`, `GradRel`), through the residual lemmas on the
  constructors: for these two operations, what `RunHyps` asks of each node (`fwd_op`, `bwd_op`) follows from a
  condition on the node's parameters, sizes and bounds alone. Modulate (`fwd_modulate`, `bwd_modulate`): under
  `FwdCond_modulate` (the range's `B ≤ 2^20`, the base finite and at most `2^20`, and a nonnegative shift offset below
  the address space `A0`, so that the CPU path's window `cpu_shift A0` is the semantics' `shift_of`) the output is
  within `kappa_modulate` = `2^-22 (B (|base| + B) + B) + 2^-148 (1 + B)`; under `BwdCond_modulate` (also `G ≤ 2^20`,
  at most `2^20` tokens, and the scale and shift windows disjoint, the condition of `modulate_bwd_cond`'s clause) both
  gradients are within `kappa'_modulate` = `2^-22 G (|base| + B) + 2^-148 (1 + G)` (x's `kappa_modx`) `+ (T + 1) 2^-23
  T G B + T 2^-148 + T 2^-23 T G + T 2^-149` (the conditioning row's `kappa_modc`). Attention (`fwd_attention`,
  `bwd_attention`): under `FwdCond_attention` (`B ≤ 2^15`, at most `2^20` tokens `T` and channels `D`, a finite scale
  `s` at most `2^10`, and the node's batch and token counts those of qkv, which `ops::attention_fwd`'s clause now
  states, `FloatFinal.antt`'s `attention_sizes`; the channels follow from the element counts, `dims_third`) the output
  is within `att_kappa T (D / H) s B`; under `BwdCond_attention` (also `G ≤ 2^15`) the gradient is within
  `kappa'_attention` = `errQK + errV + att_L` at `δ = att_wkappa T (D / H) s B 1`. What the clauses give besides the
  residuals is in `crates/rt_tensor/specs/Calculus/FloatFlow.antt`: every gradient the three backward kernels write is
  finite (`modx_finite` from `ModOut`'s value part, `modc_finite` from `ScaleGrad`, `ShiftGrad` and the zeros,
  `attn_grad_finite` from `AttnGradFull`'s values), the saved weights are finite and at most 1 (`ws_bounded`, the
  backward clause's `Bounded 1`) and, without the mask, within `δ` of the exact softmax weights (`noncausal_weight`);
  `NodesFlow/FloatAttn.antt` gives attention's backward residual from the two kernels' clauses for either flag
  (`attention_bwd_kernels_res`). No clause needed strengthening: none of these kernels excludes a zero input.

## What is not proved yet, and how it is covered instead

- **The ranges.** `powf`'s derivative is within a part in `2^22` of the derivative only where its
  exponent `p0 - 1.0` is exact (every whole `p0`, every `p0` from 1/2 up); for other exponents the
  kernel's rounded exponent moves the result by up to `301 |p0 - 1| 2^-24` relatively, and the clause
  says that much: the kernel, not the proof, is what limits it. Its clauses assume `|p0| ≤ 2^10` and a
  finite result. The row kernels' and attention's clauses hold
  under stated ranges (at most `2^20` columns and tokens, inputs below `2^50` for softmax, `2^20` for
  LayerNorm, `2^15` for attention's tokens and output gradients with weights at most 1 and a scale at most
  `2^10`), which every model here meets by a wide margin; outside them nothing is claimed. The attention
  clause is on the kernel's own folds and says nothing about the saved weights being a softmax: that is the
  forward's business, and the forward kernels carry no float clause.
- **The whole graph, in floats, beyond its hypotheses.** The f32 gradients `backward` leaves are proved within
  `gamma_c` of the real gradients, for every operation, on the CPU (`graph_float_bound_concrete`, which `backward`
  ensures, and `graph_float_chain_concrete` with the chain rule); what the theorem still assumes is `ConcreteHyps`
  above. Some of it is a run-time fact that no clause states: every value finite, every leaf on the CPU, every CPU
  list of its shape's size (Tensor's invariant, which a spec cannot name), a cross-entropy's labels natural numbers.
  Some is the exact model's: the curve (the parameters on a differentiable curve, the inputs fixed, every other node
  its real formula, the domain conditions and kinks as `C.dom` and `C.sm` say), the ranges `(B m, M m)` of the
  nodes' exact inputs and their margins. The rest are caps on the sizes, bounds and parameters, which the models
  here meet by a wide margin, and the room for the accumulations; nothing yet evaluates `gamma_c` for a given model
  (it is a recursion over the graph that the theorem names, not a number the build prints), and the CUDA path is
  outside the theorem. The finite-difference tests cover the floats in practice.
- **The CUDA kernels and cuBLAS.** They are C, outside Rattle's logic; their types are the verdict's
  axioms and the parity test is their check.
- **Dependent tensor types** in the sense of `Tensor<B, T, D>` with dimensions as type-level values.
  Rattle's dependent types live in its contract language, so shapes are tracked by `requires` and
  `ensures`, which gives the same compile-time guarantee for every call the compiler can see, without
  turning every shape into a generic parameter.

## Working on the proofs

- `bazel build //crates/...` is the proof. `bazel run //crates/rt_tensor:rt_tensor.dev` (or
  `//crates/rt_nn:rt_nn.dev`) reports open goals with the facts they may use; copy names from its
  output, never guess them. A function's goals are named after it (`cpu-gemm`, `shape-impl-Shape-new`,
  `graph-impl-Graph-backward`), its loops after their variables (`loop-i`, `loop-i-2`,
  `loop-j-then-beta-ne`).
- Specifications go in `crates/NAME/specs/Lib.antt`, loop invariants in `crates/NAME/proofs/Invariants.antt`,
  the default tactic's lemma list in `crates/NAME/proofs/Lib.antt`; all are AnTT. A spec imports the
  crate's types from `Rattle.NAME.types` (a submodule's as `graph-Op`, its variants as `Op.Binary`), and a
  clause imports a spec name with `ghost { from Rattle.NAME.specs use ... };`.
- What the default tactic does well: slices and indices of the form `k * S + c` below `K * S`, lengths of
  slices and vectors, equalities between products that need only reassociation, and the lemmas of the
  ruleset. What it needs help with: facts that must be produced rather than checked (give them as
  `requires` of a small `#[never_panics]` helper whose `ensures` states them), lengths with two
  representations (state one, derive the other in a helper such as `rows_as_bands`), and loops over
  accumulators (an invariant in `Invariants.antt`).
- Floats: a value's facts come from `RattleFloats` (`val`, `fl`, `IsFinite`, `HasVal`), the IEEE
  operations from `RattleIeee`, the sign and NaN lemmas from `RattleSep.Proofs.Ieee`, and the `exp`/`ln`
  models from `Rattle.core.specs.Numbers.Elementary`; `docs/rattle_notes/11_contracts_and_proofs.md`
  ("Floats") says how a goal states a float operation and which lemmas close it. State the hypotheses of
  a numeric claim as implications in the `ensures`, so that the kernel's callers owe nothing.
- Derivatives: the theorems over the reals live in `specs/Calculus/` and import `reals.Analysis` (no
  build change: `reals` is in every crate's logic). Prove such a theorem first in a standalone AnTT
  project that mounts `std`, `native` and `reals` (the checker answers in seconds), then move the file
  under `specs/`. A new operation gets a `NodeSem` in a `Nodes*.antt` module (follow `unary_sem` in
  `NodesUnary.antt`: the formulas, the chain rule in dot-product form, and the `-ar`/`-inp` lemmas on
  its positions, and `-n`/`-nin` on its counts), a case of `sem_of`, `inp_below`, `flags_of`,
  `leaf_of_ar0`, `size_rule`, `size_rule-ext` and `sizes_of_rule` in `crates/rt_nn/specs/Chain.antt`, an
  arm of `Graph::check_sizes` that asserts its size rule, and nothing else: the arena theorem is generic. A kernel's clause about a real formula is a `Type 0` relation on the f32 result
  (`Rounds`, `RoundsWithin`, or an equation on `val`), never an equation between reals, which is `Type
  1`; an explicit `return` in a `match` arm gives that arm its own goal, so a hand proof covers only the
  arms that need one. A row kernel's clause goes on a per-row helper with the same operations in the
  same order, proved through invariants on the row's loops (the fold so far, the elements so far), and
  the kernel's own clause lifts it through the mutable subslice's facts (`proofs/SoftmaxGrad.antt`,
  `LayerNormRows.antt`); a kernel whose accumulations cross the rows (attention) carries the state of
  every window through its outer loops (`proofs/AttentionKernel.antt`). `docs/rattle_notes/11_contracts_and_proofs.md` ("Derivatives and the reals")
  has the details and the pitfalls.
- Never pass a build by weakening a contract, strengthening a `requires` or adding `proved = False`.
  If a goal cannot be closed, the status table above says so.
- The `_o3` binaries are the measured ones. Proving adds proof steps beside the same compile steps and
  links a verdict image; it changes no GPU kernel, launch or allocation.
