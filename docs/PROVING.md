# Proving ml-with-rattle

This page says what "proved" means for this repository, exactly which claims the build checks, and what
cannot be proved with Rattle as it stands. The rule throughout: the README claims only what `bazel build`
checks. No GPU kernel, launch or allocation changed for the proofs, so the measured GPU numbers stay
valid; the CPU reference kernels that were reshaped for the proofs compute the same values in the same
order, which the CUDA-versus-CPU parity test and the gradient checks confirm.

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
| Shape rules are compile-time obligations | **Proved** | `Shape` carries an invariant (the element count is the product of the dimensions, and rows times cols), and so does `Tensor` (on the CPU the storage holds exactly `numel` values); every CPU kernel in `cpu.rt` has a `requires` clause on its slice lengths and shape rules, and every call in `ops.rt` is proved to meet it; every operation of `ops.rt` that the graph calls states its result's shape, and `Shape::d2`, `d3` and `d4` state their dimensions |
| The CPU reference kernels never index out of bounds or overflow | **Proved**, one exception | `#[never_panics]` on 76 of the 77 functions of `cpu.rt`, the GEMM family with its fork-join splits and the attention kernels included. `permute4` keeps its lengths as a contract but its index bound as a run-time check (see below) |
| The autograd arena keeps its discipline | **Proved** | `Graph` carries an invariant: the parameters are the first `persistent` nodes, every node's inputs are earlier nodes, no parameter is ever freed, every parameter needs a gradient and is a leaf, every operation's `needs_grad` flag is the or of its inputs', and every node's recorded shape agrees with its operation and its inputs' shapes. `push` requires that an operation's inputs exist and that its flag is what they give, checks the sizes at run time, and ensures that the new node has the operation it was given (so `param` appends a leaf), `reset` is proved to truncate to the parameters, and `backward`'s loops carry the invariant. Beside it, every method but `set_value` and `adam_update` keeps the op layer's clauses on the nodes' values (`values_ok`) |
| No NaN out of finite inputs for Adam and the loss | **Proved** for one element of Adam and one row of the loss, under stated ranges for Adam | `cpu::adam_step`, one element of Adam: with the inputs in stated ranges (magnitudes up to 2^30, rates in [0, 1], a second moment in [0, 2^60], eps in [2^-30, 2^30]) every intermediate value is finite, so the three results are finite, hence not NaN, and the second moment stays non-negative. `cpu::row_loss`, one row of the cross-entropy: with finite logits and a non-empty row, `ln s + m - picked` is not NaN. Both are hand-written proofs in `crates/rt_tensor/proofs/` from Rattle's IEEE library. Under the ranges of the value clauses below, a row's loss and the mean over the rows are finite too (`RowLossValue`, `CrossEntropyMean`) |
| The backward formulas are derivatives | **Proved** over the reals, for every operation of the graph, coordinate by coordinate and along any differentiable curve of the inputs | `crates/rt_tensor/specs/Calculus/` (`Basic`, `Sigmoid`, `Softmax`, `Piecewise`, `Unary`, `Rows`, `LayerNorm`, `Attention`, `Curves`) and the operations' real semantics (`Nodes*.antt`): each backward formula, read over AnTT's real numbers, is the derivative of its forward formula (`DerivAt` of `reals.Analysis`), with the kinks of ReLU, `abs` and clamp excluded, and every operation is stated along a curve of all its inputs at once, the form that composes through a graph |
| `backward` computes the gradient of the loss (the chain rule) | **Proved** over the reals, for every operation of the graph | `graph_chain_rule` (`crates/rt_nn/specs/Chain.antt`): for a graph with `Graph`'s own invariant, along any differentiable curve of the parameters (the inputs fixed, every other node its operation's real formula on its inputs, in its domain, and off its kinks at the point), the loss has the derivative that the gradients `backward` leaves on the parameters give, dotted with the parameters' velocities. The gradients are those of a real model of `backward`'s walk (`Arena.antt`'s `bwd`), and `backward`'s loop invariant carries that model's invariant (`ChainAt`), so the build checks the induction along the loop itself |
| Every forward kernel computes its formula | **Proved**, element by element, each with a stated error under stated ranges | Every forward kernel of `cpu.rt` carries a clause on every element it writes: the IEEE operation itself (`binary`, `binary_scalar`, the three broadcasts, `add_in_place`, `axpy`), the same float (`transpose2d`, `transpose_batched`, `permute4`, `patchify`, `unpatchify`, `gather_rows`), the correctly rounded value or a value within a part in 2^e of the real formula (`unary`, op by op), a mixed absolute-and-relative bound (`glu`, `modulate`), or a fold of rounded operations within a stated bound of the exact sum (`sum_all`, `reduce_rows`, `reduce_cols_sum`, `reduce_mid_sum`, `scatter_add_rows`, `gemm`, `gemm_batched`, `softmax_rows`, `softmax_causal`, `cross_entropy` and the mean it returns, `layernorm_rows`, `attention_fwd`). "The kernel clauses" and "The kernels that sum" below give every bound with its hypotheses |
| Every backward kernel computes its formula | **Proved**, element by element, each with a stated error under stated ranges | `un_deriv` and `unary_bwd` (all eighteen unary ops, `powf` included), `glu_bwd`, `cross_entropy_bwd`, `softmax_rows_bwd`, `layernorm_rows_bwd`, `modulate_bwd_cond` and `attention_bwd` carry clauses on every element they write, against the formulas proved to be derivatives; the other operations' gradients are products, sums and copies that the forward kernels' clauses cover |
| The f32 gradients `backward` leaves are within an explicit worst-case bound of the derivative, under range hypotheses (the final theorem) | **Proved** for every operation of the graph, on the CPU, under the hypotheses listed in "The hypotheses of the final theorem" below. Like every worst-case rounding bound it grows exponentially with depth: it is informative only for small graphs, its hypotheses are out of reach for the shipped models, and it covers the CPU path only | `graph_float_bound_concrete` (`crates/rt_nn/specs/FloatFinal.antt`), which `Graph::backward` ensures (`FloatBoundConcrete`): after `backward`, every node's f32 gradient, every parameter's among them, is within `gamma_c` of the gradient of the real model, an explicit recursion over the graph in the ranges of the nodes' exact inputs and the operations' constants. `graph_float_chain_concrete` adds that the real gradient is the derivative of the loss along any curve of the parameters, so the derivative the f32 gradients give along velocities `w` is within `Σ \|w\| gamma_c` of the true one. On CUDA the `ensures` holds vacuously (`dev ≡ Cpu` is a hypothesis). For mnist_mlp, mnist_flow and tiny_shakespeare the hypotheses fail by orders of magnitude for any realistic weights. Where they hold, `gamma_c` is far above the gradients (about 4.8 for batch-1 logistic regression, whose gradients are at most 1). See "What the composed bound says, and what it does not" |
| Proving does not change the measured performance | **Checked** | The GPU path is unchanged. The proved builds link a verdict image of their own; run back to back on one GPU, the proved GPT and MLP binaries time the same within noise, and the CPU-only MLP path runs 3 to 5% slower. The CPU GEMM is unchanged except that its thread-count heuristic uses saturating multiplication |

So the claim the README makes is: *every line of Rattle in this repository is proved memory-safe by the
compiler, with the C shim's 51 entry points as the only, printed, assumptions; the CPU reference kernels,
which define what the GPU must compute, are proved never to index out of bounds or overflow (all but
`permute4`, whose index bound stays a run-time check), every shape rule is a compile-time obligation on
every call the compiler sees, and the autograd arena's discipline is a proved invariant; one element of an
Adam step on inputs in stated ranges gives finite results, and a row's cross-entropy loss of finite logits
is not NaN; every CPU kernel of the forward and the backward pass is proved to compute its real formula to
within a stated rounding error, element by element, under stated ranges; every backward formula is proved
to be the derivative of its forward over the reals, and `backward` is proved to compose them into the
gradient of the loss along any differentiable curve of the parameters, for every operation of the graph;
and on the CPU the f32 gradients `backward` leaves are proved to be within an explicit, composable
worst-case bound of that gradient, under the hypotheses the theorem lists: ranges with margins for every
node's exact inputs, caps on sizes, bounds and parameters, and run-time facts about the leaves that no
clause states. Like every worst-case rounding bound it grows exponentially with depth: it is informative
only for small graphs (about 4.8 for batch-1 logistic regression), its hypotheses are out of reach for the
shipped examples, and it covers the CPU path only. What the shipped models rest on is the proved
per-kernel clauses and the chain rule over the reals.*

## What is proved, in detail

### Shapes and preconditions

- `crates/rt_tensor/src/shape.rt` (dialect, with contracts). `Shape` keeps `dims`, `ndim`, `numel` and
  `rows` with the invariant `1 ≤ ndim ≤ 4`, `numel = product (take ndim dims)`,
  `rows = product (take (ndim - 1) dims)` and `numel = rows * dims[ndim - 1]`. `new` computes the counts
  with checked multiplication and is proved to establish the invariant (its loop has an invariant in
  `proofs/Invariants.antt`); `ndim`, `dims`, `numel`, `cols`, `rows`, `same`, `leading`, `with_cols` and
  the constructors `d1`..`d4` have `ensures` clauses (`d2`, `d3` and `d4` state every dimension), and the
  accessors are `#[never_panics]`.
- `crates/rt_tensor/src/lib.rt`. `Tensor` has the invariant "CPU storage holds `numel` values" (the ghost
  field `sized`); `zeros`, `full`, `from_vec`, `from_slice`, `to_device`, `reshape`, `alias`, `reshape_`,
  `fill_` and the crate-private `output` are proved to keep it and to return the shape they were given.
  `Indices` has `ensures` on `len` and `values`.
- `crates/rt_tensor/src/cpu.rt`. Every kernel has a `requires` clause stating the lengths of its slices
  in terms of its size arguments (and the shape rules it needs: `0 < cols` for the causal softmax,
  `h * (d / h) = d` for attention, the strides of a batched GEMM, the windows of a modulation). The
  checks that `ops.rt` performs on the public API (shapes come from data) are what discharges them: the
  proof shows that after the assert the kernel's contract holds. Three kernels take their size arguments
  in a form that states the rule directly: `modulate` takes the shift window as an `Option`, `patchify`
  takes the patch counts beside the image size, and `gather_rows`/`scatter_add_rows` take the table's
  row count and require every index to be in range, which `rows_in_range` checks once and whose result
  is a proved fact about the list of indices. The public `scatter_add` op, a segment sum over a
  data-dependent index, is built from these two kernels: the index range is the one run-time check, and
  under it the kernel is proved never to write outside its slices, for any `rows` and `cols`.
- `crates/rt_tensor/src/ops.rt`. Every operation the graph calls states its result's shape in its
  `ensures`, and where a later proof needs it, what it asserts about its inputs: `transpose` that its
  input is 2-d or 3-d, `permute4` that `perm` is a permutation of `0..4`, `matmul_batched` that `a` is 3-d
  and `b` 2-d or 3-d with `a`'s batch and equal inner sizes; `transpose`, `permute4`, `scatter_add_rows`,
  `patchify`, `unpatchify`, `matmul_batched` and `attention_fwd` state their results' dimensions. The rest
  of each clause is about values ("The composed float bound" below).
- The three checks of `rt_tensor` whose `bool` answer a proof relies on are proved in both directions.
  `Shape::same`, `rows_in_range` and the crate-private `window_fits` (the shift window of a modulation)
  each state an equivalence, `result ≡ true ↔ ...`: the answer is `true` exactly when the two shapes have
  the same dimensions, when every index is in range, when the window fits its row. `Shape::same` also
  states that a `true` answer makes the element counts equal. What a `true` answer states is what the
  kernels' contracts use after the op's assert; the other direction says that the check answers `false`
  only on an input that breaks the rule. With the one-way form (`result ≡ true → ...`) a body that always
  answered `false` proved as well; with the equivalence the prover refuses it, and `bazel test
  //crates/...` keeps that refusal as a test: `checks_refuse_false_test` makes the three bodies answer
  `false` in a copy of the crate and requires the dev loop to refuse each by name.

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
  index, so a bad call aborts and never touches memory. Its value clause (`Permuted4`) holds whenever it
  returns.
- Every kernel also states what it computes on the floats ("Derivatives" below). Only `adam`'s loop has
  no clause beyond its body's, `adam_step`'s.

### The autograd arena

- `crates/rt_nn/src/graph.rt` (dialect, with contracts). `Graph` has the invariant `persistent ≤
  nodes.len() × ordered nodes × unfreed_below persistent nodes × flags_ok nodes × needs_below persistent
  nodes × leaves_below persistent nodes × sizes_ok nodes`: the parameters are a prefix, every node's
  inputs (`specs/Lib.antt`'s `inputs_below`, one case per `Op` variant) are nodes below its own index,
  none of the first `persistent` nodes has been freed, every operation's `needs_grad` flag is the or of
  its inputs' flags (`needs_from`, one case per variant; a leaf's flag is free), every parameter needs a
  gradient, every parameter is a leaf (`leaves_below`), and every node's sizes agree with its operation
  (`sizes_ok`, in `specs/Chain.antt`: `size_rule`, one case per variant, read from the shape each node
  records when it is made, `Node::shape`, which outlives the value that `backward` frees). Each predicate
  has `set`, `take` and append lemmas in the default tactic's ruleset.
- `push` checks the new node's size rule at run time (`check_sizes`: one arm per variant, the same
  products `ops.rt` has just checked, so it can fail only for an input that `backward` freed; the default
  tactic proves 25 of its 26 arms from their asserts, and `proofs/Sizes.antt` the `permute4` arm, whose
  entries are read by index), requires that the operation's inputs exist and that its flag is what they
  give, which each forward method proves from having indexed them and computed the flag, and ensures that
  the new node's operation is the one it was given (`op_at`); `param` is proved to extend the prefix by
  one leaf; `reset` is proved to leave exactly `persistent` nodes; `backward`, `reset` and `zero_grad`
  carry the invariant through their loops (`proofs/Invariants.antt`); every method that changes a node's
  gradient or value is proved to keep the operation, the flag and the freed flag it does not touch. The
  flags matter for the chain rule: a node without `needs_grad` depends on no parameter, so dropping its
  contribution, as `backward` does, loses nothing.
- What this gives: a gradient is complete before `backward` propagates it (the order), the optimizer's
  parameters keep their values through `backward` (the prefix is never freed), and `reset` drops exactly
  the step's nodes. A reshape's alias refers to an earlier node (the order); that its owner is still
  alive when the alias is read follows from the same walk (an alias has the higher index, so `backward`
  frees it first), but that is a property of the forward-backward-reset protocol, not of the type, and
  is not stated as a contract.
- Beside the invariant, every method but `set_value` and `adam_update` keeps the graph's float clauses
  (`values_ok`, "The composed float bound" below); those two change values in place, so `values_ok` is a
  property the other methods keep, not a type invariant.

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
  finite and `0 ≤ v'`. The proof tracks a power-of-two bound on the magnitude of every intermediate value
  (`Sized`): a bound passes through `+`, `-`, `*`, `/` and `sqrt` by `RattleFloats`'s `*_val` lemmas and
  the monotonicity of `fl`, and a power of two is a value of the format, so rounding leaves the bound
  alone; the signs of the second-moment chain follow from `fl` being odd. The ranges are needed: *finite
  inputs alone do not give a NaN-free step.* In f32, `m = f32::MAX` with `c1 = 2^30` makes `mi * c1`
  infinite; a gradient of `2^100` then makes `vi`, so the root and the denominator, infinite too, and
  `inf / inf` is a NaN; with a small gradient instead the update is infinite, and `lr = 0` gives
  `0 * inf`, a NaN. In both cases every input is finite, the rates are in [0, 1], `v ≥ 0`, `c2 ≥ 0` and
  `eps > 0` (checked in f32 arithmetic). The ranges are generous for any real training run (about 10^9),
  but they are hypotheses, and the clause is an implication, so `adam` itself keeps its contract and owes
  nothing at the call.
- **Cross-entropy, one row.** The body of `cross_entropy`'s loop over rows is
  `cpu::row_loss(row, label) -> f32`: the maximum `m` of the row, then `s`, the sum of `exp(v - m)` over
  the row, then `s.ln() + m - picked`; the same operations in the same order (the two loops run over
  indices instead of an iterator). Its first `ensures`: if every logit of the row is finite and the row is
  not empty, the result is not NaN. The proof: the maximum is `-inf` before the first logit and finite
  after it; each `v - m` is a number, so `exp` of it is a number or `+inf` with the sign `+` (never `-0`),
  and the sum of two such values is one again, so `s` stays one (a loop invariant, `Plus s`); `ln` of a
  value that is at least `+0` is a number or an infinity (`ln (+0) = -inf`); adding the finite `m` and
  subtracting the finite `picked` keeps that. The `exp` and `ln` models of Rattle's library
  (`Rattle.core.specs.Numbers.Elementary`, with `OfExponentials` and `OfLogarithms`) give exactly the sign
  and NaN facts this needs. Its second `ensures`, the value, is under "The kernels that sum" below.
- **What is not claimed.** `adam` has no slice-level clause (it would need the hypotheses for every
  element and a loop invariant over the arrays), and the optimizer's step is not part of the gradient
  theorems below. The NaN clause of a row asks only for finite logits, and a row's loss may then be `±inf`
  (an `exp` can overflow); the value clauses of `row_loss` and `cross_entropy` (at most `2^20` logits of
  magnitude at most `2^20` per row, at most `2^20` rows) give a finite loss and a finite mean.

### Derivatives

The claim "`backward` computes the gradient" has three layers, and the repository proves each of them:
the mathematics, over AnTT's real numbers (every backward formula is the derivative of its forward, and
the chain rule holds through the whole arena); the floating point, as a relation between each kernel's
f32 result and its real formula; and the composition, a worst-case bound on how far the f32 gradients
`backward` leaves can be from the real ones, built from the kernels' clauses and the operations'
perturbation data. All three are checked by `bazel build`, and the third is a bound whose hypotheses only
small, shallow, unbatched graphs can meet. The subsections below take them in that order and end with the
final theorem's hypotheses, a worked example, and what the composed bound says and what it does not.

#### The mathematics

- **The library.** The theorems are in `crates/rt_tensor/specs/Calculus/`, proved from AnTT's `reals`
  library, which is axiom-free and part of every crate's logic: `reals.Analysis.Partial` has the
  derivative at a point of a function on a domain, `DerivAt f x h d`, with the sum, product and chain
  rules and the derivatives of `exp`, `log`, `sqrt`, `pow`, `sin`, `cos` and `1 / x`.
- **The unary ops** (`Basic`, `Sigmoid`, `Piecewise`, `Unary`). For each, the forward formula read over
  the reals has the backward formula as its derivative at every point of its domain: `neg`, `exp`, `log`
  (x > 0), `sqrt` and `1 / sqrt x` (x > 0), `x * x`, `x * p0`, `x + p0`, `powf` (x > 0), `sin`, `cos`,
  `1 / x` (x ≠ 0), the sigmoid `1 / (1 + exp (-x))` (derivative `s * (1 - s)`), SiLU `x * sigmoid x`
  (derivative `s * (1 + x * (1 - s))`), `tanh` as `sinh / cosh` (derivative `1 - t * t`), and the
  piecewise ones away from their kinks: ReLU (1 above 0, 0 below), `abs` (±1), clamp (1 strictly between
  the bounds, 0 strictly outside). GLU's two partial derivatives are `glu_a_deriv` and `glu_b_deriv`.
- **The rows** (`Softmax`, `Rows`, `LayerNorm`). The statement is the one-variable form of the gradient:
  with every other coordinate fixed, the weighted output `Σ_j g_j softmax(x)_j` of a row of `n` logits
  has, as a function of the i-th logit, the derivative `scale * y_i * (g_i - Σ_j g_j y_j)` (`softmax_vjp`,
  with `y` the softmax of the row and the kernel's exact formula); the cross-entropy of a row,
  `ln Σ exp - x_label`, has the derivative `y_i - [i = label]` (`ce_row_vjp`); and LayerNorm's weighted
  output, with the row's other sums as constants, has the derivative `rs * (g_i - mean g - xhat_i * mean
  (g * xhat))` (`layernorm_core`, under the hypothesis that the variance plus eps is positive). The
  maximum that the kernels subtract before `exp` cancels in the reals, so the theorems are about the
  formulas without it.
- **Attention** (`Attention.antt`). One head of one batch item: `n` tokens of width `m`, the scores
  `Q_i · K_j`, the weights `P` as the softmax of the scaled scores (`Rows.softmax`), the output `P V`, and
  the weighted output `Σ_i Σ_e G_ie O_ie` for an upstream gradient `G`. The backward the kernel computes
  is the softmax backward composed with the two bilinear maps: `dP = G V^T`,
  `dS_ij = s P_ij (dP_ij - Σ_k dP_ik P_ik)` (`Rows.softmax_vjp`, row by row), `dQ = dS K`, `dK = dS^T Q`,
  `dV = P^T G`. `attention_dV`, `attention_dQ` and `attention_dK` prove that each is the derivative of the
  weighted output when one entry of `V`, `Q` or `K` varies and the others stay fixed, and
  `attention_curve` restates the whole along a curve of `Q`, `K` and `V` at once. The finite sums needed
  Fubini (`sum-swap`) and the one-hot sum, proved there from `reals.Field.Sum`.
- **Along a curve** (`Curves.antt`). A graph moves every input at once, so every op's theorem is restated
  for inputs that are curves `t ↦ x t` with velocities `v` at `t0`: the op's output has, at `t0`, the
  derivative that the backward formula dotted with the velocities gives (`curve_exp`, `curve_sigmoid`,
  ..., `curve_glu`, `softmax_curve`, `ce_curve`, `layernorm_curve`); the ops with a domain need the curve
  to stay in it, and the kinks are excluded as before. The output is again a curve with a known velocity,
  so the next op applies to it (`unary_softmax_curve` composes two layers). Why a curve and not partial
  derivatives: `reals.Analysis.Partial` has `DerivAt` in one variable only, and a sum of partials is the
  total derivative only under a joint differentiability the library does not define.
- **What the kinks say.** At `x = 0` the kernel returns 0 for ReLU's and `abs`'s derivative, and at a
  bound it returns 1 for clamp's; no derivative exists there, and nothing is claimed at those points. With
  `p0 == p1` clamp is constant, so its derivative is 0, but the kernel returns 1 at `x == p0`: a one-point
  discrepancy the clauses do not cover. `powf`'s derivative at `x = 0` with `p0 = 0` is `0 * inf`, a NaN,
  where the function is constant; the theorem and the clause need `x > 0`.

#### The kernel clauses

A kernel's clause relates every f32 element it writes to a real formula. It is a `Type 0` relation (a
clause cannot state an equation between reals, which is `Type 1`), stated in `specs/Calculus.antt` and the
clause modules of `specs/Calculus/`, carried by the kernel's `ensures`, and proved in
`crates/rt_tensor/proofs/`. Where a kernel's loop body needed a clause of its own, the body became a
helper with the same operations in the same order. The clauses come in five kinds; the first four are
below, the fifth, a fold with a bound, is the next subsection.

- **The IEEE operation itself, or the same float.** `binary`, `binary_scalar` and the row, column and
  middle broadcasts state `BinElement` (`specs/Calculus/Elementwise.antt`) at every index: for finite
  operands the element is `F.add`, `F.sub`, `F.mul` or `F.div` of its two operands (a quotient also needs
  a divisor other than 0, since `0 / 0` is the one NaN of finite operands), with `a[r cols + c]` and
  `b[c]`, `a[r cols + c]` and `b[r]`, and `a[(o mid + m) inner + i]` and `b[o inner + i]` for the three
  broadcasts. `add_in_place` writes `F.add` of the old `y[i]` and `x[i]` (`AddElement`), `scatter_add_row`
  the same (`RowAdded`), `scale_in_place` one rounded product (`ScaleElement`), and `axpy` one fused
  multiply-add rounded once (`FmaElement`); with `a = 1.0`, the call by which `Graph::backward`
  accumulates gradients, that is `F.add` of its finite operands (`mul_add_one`). `RattleFloats`' `*_val`
  lemmas give the value wherever the exact result is in range. The data-movement kernels copy floats,
  stated as an equation between the two lists' elements (`specs/Calculus/Movement.antt`, which writes out
  each index map): `transpose2d` and `transpose_batched` (`Transposed`, `TransposedBatched`:
  `out[b, j, i] = x[b, i, j]`), `permute4` (`Permuted4`: output `(o0, o1, o2, o3)` at its row-major
  position `out4` is the input element at `src4 = Σ_j o_j stride(perm[j])`), `patchify` and `unpatchify`
  (`Patchified`, `Unpatchified`: pixel `(oy, ox)` of channel `c` of patch `(py, px)` of image `b` sits at
  `patch_at` among the patches and at `pixel_at` in the images; `patchify_plane` also says that the other
  channels' cells keep their floats, `OthersKept`), and `gather_rows` (`Gathered`: output row `i` is table
  row `idx[i]`). Of the unary ops, `-x`, ReLU (`max x 0`), `abs` and clamp (`min (max x p0) p1`) are exact
  (`ForwardModel`), and so are the derivatives of `neg`, `x * p0` and `x + p0`, and of ReLU, `abs` and
  clamp away from their kinks (`DerivModel`).
- **Correctly rounded** (`Rounds binary32 y r`: `r` is the f32 nearest to the real `y`). `x * x`,
  `x * p0`, `x + p0` and `1 / x`, and the derivatives `2 * x` of `x * x` and `1 / x` of `ln`. Where the
  exact value is 0 (`x * x` and the derivative `2 * x` at 0, `x p0 = 0`, `x + p0 = 0`), no rounding of a
  real describes the result, a 0 that may carry a sign, so the clause states a finite float of value 0
  (`proofs/ZeroCases.antt`).
- **Within a part in `2^e`** (`RoundsWithin binary32 e y r`: `r` is the rounding of a rational within
  `2^-e` of `y`, relatively). With `e = 52`, the relation Rattle's library states for its elementary
  functions: `exp`, `sin`, `cos`, `ln` (as `log` of the real), `tanh` (as the library's `tanh`, which
  `specs/Calculus/Unary.antt` proves is the one whose derivative it takes) and `powf` (as `pow` of the
  real, for `x > 0`; `x.powf(0)` is exactly `1.0`), and the derivatives `exp`, `cos` and `-sin`; with
  `e = 2000`, `sqrt` (the IEEE root is the rounding of a 2271-place root, `proofs/GlueSqrt.antt`); with
  `e = 23`, `1 / sqrt x` and the derivatives `0.5 / sqrt x` and `-1 / (x * x)`, one division after one
  rounded operand; with `e = 22`, the sigmoid `1 / (1 + exp (-x))` (`SigmoidModel`, which also says the
  result is in `(0, 1]`); with `e = 21`, `x * sigmoid x` and the Rsqrt derivative `-0.5 * r * r * r` (five
  roundings, the `-0.5 *` proved exact). `tanh`, `sin` and SiLU at 0, and the derivative `-sin` of `cos`
  at 0, have the zero case above. The hypotheses are finiteness of the inputs; for everything through the
  sigmoid, `Tame x`: `-64 ≤ x`, so that `exp (-x) ≤ 3^64` cannot overflow; for the Rsqrt derivative that
  `x` is normal and at most `2^124`, and for `-1 / (x * x)` that `2^-63 ≤ |x| ≤ 2^63`, so that no
  intermediate product leaves the normal range, where a rounding's error is relative.
- **A mixed bound** (`Nearly ε τ c y r`: `r` is finite and its value is within `ε c + τ` of `y`, where `c`
  is the size of the terms before a cancellation). The tanh derivative `1 - t * t` is within `2^-21` of
  `1 - tanh² x` absolutely (`c = 1`); the sigmoid derivative `s * (1 - s)` within `2^-20 σ + 2^-149` of
  `σ (1 - σ)`; the SiLU derivative `s * (1 + x * (1 - s))` within `2^-20 σ (1 + |x|) + 2^-148` of
  `σ (1 + x (1 - σ))`. `glu`'s element `glu_elem(a, b) = a * sigmoid(b)` is, for a finite `a` and a tame
  `b`, finite and within `2^-21 |a| σ(b) + 2^-150` of `a σ(b)` (`GluForward`: the kernel's sigmoid is
  within a part in `2^22` and in `(0, 1]`, so `|a s| ≤ |a|` keeps the product in range). `glu_bwd`'s
  element pair `glu_elem_bwd(a, b, d) = (d * s, d * a * s * (1.0 - s))` is, for a tame `b` and a finite
  `d` other than 0, within a part in `2^21` of `d σ(b)` (a finite 0 where `d` is 0), and for finite `a`,
  `d` with `|d a| ≤ 2^127` within `2^-20 |d a| σ(b) + 2^-148` of `d a σ(b) (1 - σ(b))` (`GluElement`).
  `cross_entropy_bwd` writes `f * (probs[i] - target)` with `f = dout / rows as f32`;
  `CrossEntropyElement` says, for a label that is not negative and `t` 1 in its column and 0 elsewhere,
  that for `rows ≤ 2^24` (so the cast is exact), a finite `dout` with a normal quotient, a finite `p` that
  is not negative and a nonzero exact difference the element is the rounding of a rational within a part
  in `2^22` of `dout / rows * (p - t)`, and in every case (`CrossEntropyClose`, for a `p` in `[0, 1]`)
  that it is finite and within `2^-22` of the size of `dout / rows * (p - t)` plus `2^-148`, a signed 0
  where the difference is 0. `modulate` writes `x (base + cs) + shift`, three roundings (`shift` is the
  literal `0.0` without a shift window); `ModOut` (`specs/Calculus/Modulate.antt`) gives every element's
  IEEE equation and, for finite inputs of magnitude at most `2^20`, a value within `2^-22 (|x| (|base| +
  |cs|) + |shift|) + 2^-148 (1 + |x|)` of the exact `x (base + cs) + shift`.
- **`powf`'s derivative.** The kernel computes `p0 * x.powf(p0 - 1.0)`, so `powf` sees the exponent
  rounded, `e = fl(p0 - 1)` (`pow_exponent` in `specs/Calculus/PowExponent.antt`). `DerivModel`'s `Pow`
  case has, for a finite `x > 0`, a finite `p0` with `|p0| ≤ 2^10` and a finite result `r`, with
  `D = p0 x^(p0 - 1)`, four mixed bounds, each with `2^-139` for the underflow of the two roundings: `r`
  is within `2^-5 |D|` of `D` (the proof reaches about 0.018, from the exponent's error of at most
  `1026 2^-24` and `|ln x| ≤ 150`); within `2^-22 |p0 x^e|` of `p0 x^e`, the kernel's own exponent
  (`pow_value_err`); where that exponent is exact, within `2^-22 |D|` of `D` itself; and for any such
  `p0`, within `(4 + 301 |p0 - 1|) 2^-24 |D|` of `D` (`pow_deriv_err_gen`, which is at most `2^-5`). A
  fifth part makes `r` finite when `(1 + |p0|) x^(p0 - 1) ≤ 2^120` (`pow_finite`). The exponent is exact
  whenever `p0 - 1` is a value of binary32 (`pow_exponent_of`), in particular for every whole `p0` with
  `|p0| ≤ 2^23` (`pow_exponent_whole`) and every `p0` from `1/2` to `2^23` (`pow_exponent_half`,
  Sterbenz's argument: `p0 - 1` is a whole number of the finer of the steps of `p0` and of 1, and at most
  `p0` in size). Those lemmas are in `specs/` so that another crate can use them; `pow_deriv_whole` and
  `pow_deriv_half` in `proofs/PowDerivative.antt` show the use, so `x^2`, `x^3`, `x^-1` or `x^0.5` get the
  part in `2^22`. For other exponents, such as `0.1` or `-0.7`, the factor `x^(e - (p0 - 1))` is the
  kernel's own error, which the general part bounds.
- **The backward element.** `unary_bwd`'s clause (`BackwardElement`) says that every element of `dx` is
  the IEEE product of the upstream gradient and a value `d` that `DerivModel` describes. Every one of the
  eighteen unary ops has both clauses, `ForwardModel` on `un_scalar` and `DerivModel` on `un_deriv` (one
  goal per `match` arm, through an explicit `return`), and `unary` writes `ForwardModel` of its input in
  every element, its SIMD lanes included.
- **SIMD lanes.** The 8-lane loops are not opaque: Rattle's core library specifies each `f32x8` operation
  lane by lane (`F8::from_slice(&a[i..])` is `take 8 (drop i a)`, `F8::splat` a `replicate`, `+`, `-`,
  `*`, `/` and `mul_add` give lanes that, with NaNs made canonical, are the IEEE operation on the
  operands' lanes, `-x`, `abs` and `simd_max` give exactly `F.neg`, `with_sign false` and the greater of
  two floats, and `copy_to_slice` through `&mut out[i..]` leaves
  `take i out ++ (r ++ drop 8 (drop i out))`), so each lane is proved to satisfy the scalar clause
  (`bin_simd`, `un_simd`; `simd_unary`'s clause says which ops run on lanes). The SIMD paths of
  `add_in_place` and `axpy` compute `x + y` and `x a + y`, the scalar tails `y + x` and `a x + y`:
  `proofs/ElementwiseIeee.antt` proves IEEE addition commutative, and the product inside a fused
  multiply-add too, for finite operands.
- **The proofs.** The float-to-real lemmas are in `proofs/Glue.antt` (relative errors, and the error
  algebra of the mixed bounds), `proofs/Reals.antt` (bounds on `exp`, `tanh` and the sigmoid over the
  reals), `proofs/Steps.antt` (a step's value) and `proofs/Chains.antt` (the sqrt step and the three
  cancellation chains); the goal answers of the unary kernels in `ForwardExact`, `ForwardRounded`,
  `ForwardCompound`, `DerivExact`, `DerivRounded`, `DerivCompound`, `SigmoidKernel`, `Backward`,
  `PowDerivative` and `ZeroCases.antt`; of the elementwise kernels in `ElementwiseLists`,
  `ElementwiseIeee`, `ElementwiseOps`, `ElementwiseLoops` and `ElementwiseBcast.antt` (the loops carry
  `Upto`, the elements before `i` satisfy the clause, and where the output is also an input `KeptFrom`,
  the elements from `i` on are the old ones); of GLU in `GluForward`, `GluForwardRows`, `GluBackward` and
  `GluSlices.antt` (the row's mutable subslices); of `cross_entropy_bwd` in `CrossEntropyBwd` and
  `CrossEntropyClose.antt`; of `modulate` in `ModulateErr` and `ModulateKernel.antt`; of the data movement
  in `MoveLemmas.antt` (a block lent as `&mut x[k * S..(k + 1) * S]` comes back through `block_read`,
  `block_same` and `block_other`, and two positions `r * w + c` with `c < w` are equal only for the same
  row and column), `Patches`, `Gather`, `Transpose`, `Permute`, `Patchify`, `Unpatchify` and `Lanes.antt`.

#### The kernels that sum

A kernel that adds `n` rounded terms has a clause about a fold: the value of the kernel's own order of
rounded operations, and how far it is from the exact real sum. `u` is the unit error `2^-24` and `η` the
underflow error `2^-150`.

- **The bound of a rounded sum.** `specs/Calculus/Folds.antt` defines the fold the row kernels compute,
  `fsum` (`+0`, then one rounded addition per term), and `specs/Calculus/Reductions.antt` the fold on
  values, `qfold` (each partial sum the rounding `fl` of the previous one plus the next term).
  `proofs/Sums.antt` proves, by one induction over ℚ, that the fold of `n` finite floats is finite and
  within `((1 + u)^n - 1) Σ|x_k| + (1 + u)^n n 2^-150` of the exact sum (`fsum_close`), the same for a sum
  of rounded products (`dot_close`), and for `n ≤ 2^20` terms of total magnitude at most `2^100`
  `2 n u Σ|x_k| + 2 n 2^-150` (`fsum_close_simple`); `proofs/AttentionSums.antt` has the general form
  `dot_gen` (`n ≤ 2^20` terms bounded by `A` and `B` with `n A B ≤ 2^123`). `proofs/ReductionTight.antt`
  proves the sharper bound with no factor `(1 + u)^n`, Jeannerod and Rump's argument for a recursive sum:
  a partial sum is a value the format holds (`Held`), so rounding it plus a term that is small against the
  sum so far costs at most that term (`RattleFloats.Proofs.Held.fl_nearest`), and a larger term pays `u`
  of the sum, which the term covers; from a start within `E0` of `S0`, `n ≤ 2^22` terms stay within
  `E0 + n u (C + Σ|x|) + 2 n η` of `S0 + Σ x` (`fold_tight`).
- **The reductions.** `sum_all`, `reduce_rows` (sum, mean, maximum, sum of squares), `reduce_cols_sum` and
  `reduce_mid_sum` carry clauses (`SumAllNear`, `ReduceModel`, `ColsSum`, `MidSum`) that relate each
  result to the exact real sum of its inputs: for at most `2^20` terms, each finite and at most `2^50` in
  magnitude, the result is finite and within `ε Σ_k |x_k| + τ` of `Σ_k x_k`, with `ε = n 2^-24` and
  `τ = n 2^-149` for a column sum over `n` rows and a sum over the middle axis of length `n`, and
  `ε = (n + 136) 2^-27` (about `(n / 8 + 17) 2^-24`) and `τ = (n + 10) 2^-149` for `sum_all` and a row's
  sum, which add eight SIMD lanes over the blocks of eight, then the lanes in order, then the rest; a
  row's mean (`n ≥ 1`) is within `(n + 152) 2^-27` of the mean of the magnitudes plus `2^-145` of the
  exact mean, its sum of squares within `(n + 2) 2^-24` of the exact sum of squares (measured against
  itself) plus `n 2^-148`, and the maximum of a row of finite values, not empty, is one of the row's
  floats and no value of the row is above it. `sum_all` also states the fold in its own order exactly
  (`SumAllValue`, `simd_sum` of `specs/Calculus/LaneSum.antt`). In a goal an `f32x8` is the list of its
  eight lanes, so `sum_all`'s order is three folds (`lane`: lane `l` sums `x[l], x[8 + l], ...` over the
  whole blocks; `head`: the eight lanes in order, from `-0`; `tail`: the terms past the blocks), and its
  loops carry their values (`LanesAt`, `proofs/ReductionLanes.antt`). The cruder `(1 + u)^n` bounds
  (`proofs/ReductionSums.antt`) keep every partial sum below `2^127`, so every addition is the rounding of
  the exact sum, and `proofs/ReductionReal.antt` turns each rational bound into the clause's real one.
  `reduce_rows` calls `reduce_row` (a `match` with an explicit `return` per arm), whose loops moved into
  `row_max` and `row_sumsq`; `reduce_cols_sum` fills with the crate's `fill`, whose clause is plain;
  `reduce_mid_sum` calls `reduce_cols_sum` on each outer block, which adds the same terms to the same
  zeros (`proofs/Reductions.antt`, `ReductionAdd.antt`, `ReductionMid.antt`, `ReductionGlue.antt`,
  `ReductionLists.antt`). `proofs/LaneSumErr.antt` bounds `simd_sum` once more for any tree of rounded
  additions, for `layernorm_rows`: for `n ≤ 2^20` finite terms of magnitude at most `2^20` the sum is
  within `2 (n + 8) u Σ|x_j| + 2 (n + 8) 2^-150` of the exact sum.
- **`scatter_add_rows`.** Its row addition is `scatter_add_row`, the body of `add_in_place` (eight lanes
  of `f32x8` at a time, then one at a time). Its clause (`ScatterAdded`): with at most `2^20` indices and
  every element of `dout` and of the table finite and at most `2^64` in magnitude, every table element
  `(r, c)` ends finite with the value of `sfold`, the kernel's fold on values (the old value, then for
  each source row `i` in order whose index is `r` one rounded addition of `dout[i, c]`), within
  `2 n 2^-24 S + 2 n 2^-150` of the exact sum `old + Σ_i [idx_i = r] dout[i, c]`, where `S` is the sum of
  the magnitudes of those terms and `n` the number of indices (`proofs/ScatterMath.antt`,
  `proofs/Scatter.antt`). The clause is about values: it says nothing about a NaN's bits, which the vector
  sum does not fix, nor about the sign of a zero.
- **The GEMM family.** `gemm`, `gemm_batched` and their helpers (`gemm_nn_rows`, `gemm_batched_range`,
  `gemm_nn_serial`, its row `gemm_row`, `scale_in_place`, `axpy`, `transpose2d`) carry clauses
  (`specs/Calculus/Gemm.antt`): every element of C is the float of its fold (`GemmFold`, `BatchFold`):
  beta C to start (exactly 0 when beta is 0, C itself when beta is 1, the rounded product otherwise), then
  for p = 0, 1, ... one fused multiply-add, rounded once, of the rounded factor alpha op(A)[i, p] and
  op(B)[p, j], skipped where that factor is 0; and with at most 2^20 terms, alpha and beta finite, every
  |alpha op(A)[i, p]| at most A0, every op(B)[p, j] finite and at most B0, |beta C[i, j]| at most C0 (C
  finite where beta is not 0), and A0, B0, C0 and k A0 B0 at most 2^120 (`CellHyp`), every element is
  finite and within `(k + 1) 2^-23 (|beta C| + |alpha| Σ_p |op(A)[i, p] op(B)[p, j]|) + 2^-149 (k + 1 +
  Σ_p |op(B)[p, j]|)` of `beta C + alpha Σ_p op(A)[i, p] op(B)[p, j]` (`GemmClose`, `BatchClose`), op(A)
  and op(B) read through `NodesMatMul.lay_at`, each batch item's operands at its offsets. The SIMD lanes
  of `axpy` are never summed into each other, so every element sees one sequence; the clauses state a
  float up to its canonical NaN (`FmaElement`, `ScaleElement`, `RowCell`, `GemmRows`), and the SIMD lane's
  `x * a + y` and the scalar tail's `a * x + y` meet through the commutativity of `mul_add`'s factors
  (`proofs/GemmFloats.antt`). The fork-join splits carry the clause through their closures' clauses, which
  `thread::join` returns, and `gemm` reads a transposed operand through `transpose2d`'s clause. The error
  is one induction over ℚ (`proofs/GemmErr.antt`, `cell_close_q`) and its real form (`GemmClose.antt`);
  the goals are answered in `GemmLists`, `GemmLanes`, `GemmSimd`, `GemmFold`, `GemmRow`, `GemmJoin`,
  `GemmThreads`, `GemmBatch`, `GemmBatched`, `GemmLayout` and `GemmTranspose.antt`. For a batch whose
  `stride_c` exceeds `m n` nothing is said about the positions between the items' windows (the kernel
  leaves them alone; every caller in `ops.rt` uses `stride_c = m n`).
- **The forward softmax and the loss.** A row of `softmax_rows` is the helper `softmax_row`; a row of
  `softmax_causal` is `softmax_causal_row`, `softmax_row` on the first `r % cols + 1` columns and then
  `fill` with `+0`. A row's clause (`SoftmaxFwdHyp → SoftmaxFwdElement`,
  `specs/Calculus/SoftmaxFwd.antt`): for at most `2^20` columns, a finite scale `s` and finite inputs
  whose exact products with it satisfy `|x_j s| ≤ Z ≤ 2^20`, every element is finite, in `[0, 1]`, and
  within `(5 n + 16 + 3 Z) 2^-24` of `Rows.softmax`, `exp(s x_c) / Σ_k exp(s x_k)`, and within
  `(5 n + 16) 2^-24` when the scale is exactly 1; the error is absolute because an output lies in
  `[0, 1]`. A causal row's masked entries are exactly `+0`, and its unmasked prefix satisfies the same
  clause as a row of its own. The chain: the maximum loop keeps the largest rounded product `m`
  (`proofs/SoftmaxFwdMax.antt`); each exponential is `exp` of the rounded difference, within `u + 2η` of
  `exp(P_k - m)` absolutely since `t e^-t ≤ 1/2` (`exp_shift`, `exp_term`); their fold is within
  `(13/4 n + 2) u` of the exact sum `Γ ≥ 1` relatively (`sum_chain`); the rounded inverse and products add
  a few units (`ratio_err`), and the products with the scale at most `(13/5)(u Z + η)` (`pert_err`); the
  maximum cancels over the reals. A weight is at most 1 because the largest exponential rounds to 1, the
  fold is at least each of its terms, and `1 / sum`, in `(0, 1]`, rounds up by at most `2^-25`
  (`softmax_unit`). `row_loss`'s value clause (`RowLossValue`): for `n ≤ 2^20` finite logits of magnitude
  at most `X ≤ 2^20` and a label `k < n`, `ln s + m - picked` is finite and within
  `(5 n + 80 + 4 X) 2^-24` of `ln Σ_j exp x_j - x_k`. `cross_entropy`'s probabilities carry
  `softmax_rows`' clause at scale 1.0, and the mean it returns over `0 < rows ≤ 2^20` such rows of `cols`
  logits, every label inside its row, is finite and within `(5 cols + 80 + 4 X) 2^-24 + (2 rows + 2) 2^-24
  (2 X + 23)` of `NodesRows.ce_loss`, the mean of the rows' cross-entropies (`CrossEntropyMean`; a row's
  real loss lies in `[0, 2 X + 21]`, `loss_bound`). The proofs: `proofs/SoftmaxFwdReal.antt` (over ℝ),
  `SoftmaxFwdTerm`, `SoftmaxFwdSum`, `SoftmaxFwdMath`, `CrossEntropyFwdMath`, `CrossEntropyMeanMath.antt`,
  and the goals in `SoftmaxFwd`, `CrossEntropy` and `CrossEntropyFwd.antt`.
- **The backward softmax and LayerNorm.** `softmax_rows_bwd` and `layernorm_rows_bwd` sum `n` rounded
  terms before the per-element formula; each row body is a helper (`softmax_row_bwd`,
  `layernorm_row_bwd`). A softmax row's clause (`SoftmaxRowGrad`, `specs/Calculus/SoftmaxGrad.antt`): for
  `n ≤ 2^20` columns, finite `g_j` and scale `s` of magnitude at most `2^50` and finite `y_j` of magnitude
  at most 1 (a softmax output), every element is finite and within `(n + 4) 2^-23 |s| |y_c| (|g_c| + Σ_j
  |g_j y_j|) + 2^-149 (1 + (2n + 2) |s| + |g_c| + Σ_j |g_j y_j|)` of `s y_c (g_c - Σ_j g_j y_j)`, the
  formula of `softmax_vjp`; the difference `g_c - dot` can cancel, so the error is measured against the
  size of the terms before the cancellation. A LayerNorm row's clause (`LayerNormBwdElement`,
  `specs/Calculus/LayerNormBwd.antt`): for `n < 2^20` columns and `mu`, `rs`, `g_j`, `x_j` finite and at
  most `2^20` in magnitude, every element is finite and within `(n + 10) 2^-23 C + τ` of
  `rs ((g_c - M1) - X_c M2)` with `X_j = (x_j - mu) rs`, `M1 = Σ g_j / n`, `M2 = Σ g_j X_j / n`, the
  formula of `layernorm_core`, where `C = |rs| (|g_c| + A + |X_c| B)` is the size of the terms before the
  two cancellations (`A`, `B` the means of `|g_j|` and `|g_j X_j|`) and `τ = 2^-120 (1 + |rs|) (1 + |X_c|)
  (1 + A + B)` matters only near the subnormal range. The row's two loops carry the fold so far and the
  elements so far, and the kernel's loop over rows lifts the row's clause through the mutable subslice's
  facts (`proofs/SoftmaxMath.antt`, `SoftmaxGrad.antt`; `LayerNormErr.antt`, `LayerNormRow.antt`,
  `LayerNormBwd.antt`, `LayerNormRows.antt`).
- **The forward LayerNorm and the modulation's condition gradient.** `layernorm_rows`' row body is
  `layernorm_row`, whose clauses say that the mean, rstd and every output are the IEEE results of the
  kernel's operations (`FloatRow`) and how far they are from the exact formulas (`RowClose`,
  `specs/Calculus/LayerNormFwd.antt`). For a row of `1 ≤ n ≤ 2^20` finite inputs of magnitude at most
  `2^20`, the mean is finite and within `(n + 9) 2^-23 a + 2^-145` of `m = Σx_j / n`, where
  `a = Σ|x_j| / n` (`MeanClose`). With `eps` finite and `2^-126 ≤ eps ≤ 2^20` (`EpsHyp`: a normal float),
  rstd is finite and within `(n + 12) 2^-23 R (1 + (a R)^2) + 2^-100 R^3` of `R = 1 / sqrt(V + eps)`,
  `V = Σ(x_j - m)^2 / n` (`RstdClose`; `(a R)^2` is the mean's rounding error squared in the variance,
  which matters when the row is nearly constant), and output `c` is finite and within `(3n + 32) 2^-23
  (|x_c| + a) R (1 + (a R)^2) + 2^-96 (1 + |x_c| + a) (1 + R + R^3)` of `(x_c - m) R` (`OutClose`). The
  real part works with AnTT's `inv_sqrt` over the rationals (`proofs/LayerNormFwdReal.antt`); the chain is
  `LayerNormFwdErr`, `LayerNormFwdSteps` and `LayerNormFwdValues.antt`, the row's loops
  `LayerNormFwdRow.antt` and the kernel's lifting `LayerNormFwdRows.antt`. `modulate_bwd_cond`'s body for
  one batch item is `modulate_bwd_row`; a position of the scale window that is not also in the shift
  window holds the fold over the tokens of the rounded products `g x` (`ScaleGrad`: for `t ≤ 2^20` tokens
  and finite `g`, `x` of magnitude at most `2^20`, finite and within `(t + 1) 2^-23 Σ|g x| + t 2^-148` of
  `Σ g x`), a position of the shift window only the fold of the `g` (`ShiftGrad`: within
  `t 2^-23 Σ|g| + t 2^-149` of `Σ g`), and a position outside both windows `0.0`
  (`proofs/ModulateBwdErr.antt`, `ModulateBwdKernel.antt`).
- **Attention, forward.** `attention_row` (one query row of one head) computes each score as `row_dot` of
  the query and key windows times the scale, keeps their maximum `m`, writes `exp(s_j - m)` below the
  limit and 0 above it, folds the exponentials into `sum`, rounds `1.0 / sum` once and multiplies, then
  folds the rounded products of the weights and the value windows into the output from the zeros of `fill`
  (`axpy_into`). Its clause (`RowFwdOut`, lifted to the kernel as `AttnFwdOut`,
  `specs/Calculus/AttentionFwd.antt`): with at most `2^20` tokens and channels, every `qkv` entry finite
  and at most `2^15` in magnitude and the scale finite and at most `2^10`, for every batch item, head and
  query row `i` (seeing the `n` tokens `0..i` when causal, all `t` otherwise), every saved weight past the
  `n` tokens is 0, every other one is finite, in `[0, 1]`, and, for every bound `M` on the sizes
  `|s| Σ_e |Q_ie K_je|` of the row's scores, within `(24 dh + 7 n + 100) 2^-24 (1 + M) P_ij + 2^10 ((2
  dh + 7) 2^-24 (1 + M))² + 2^-125` of `P_ij`, the softmax over the reals of the scaled scores
  `s Q_i · K_j`; every output column `c` of the head is finite and within `(30 dh + 11 n + 128) 2^-24 (1 +
  M) Σ_j P_ij |V_jc| + (2^11 ((2 dh + 7) 2^-24 (1 + M))² + 2^-124) Σ_j |V_jc| + 2^-128` of
  `Σ_j P_ij V_jc`; both also in the uniform shape `ε C + τ`, with `2^6 (2 dh + 7) 2^-24 (1 + M)` and
  `2^7 (2 dh + 7) 2^-24 (1 + M) Σ_j |V_jc|` in place of the squares. The second-order term covers the
  scores' own rounding when it is large. A weight is at most 1 because `1 + 2^-24` rounds to 1, the even
  neighbour (`proofs/AttnFwdTie.antt`). The proofs: `AttnFwdScore`, `AttnFwdExp`, `AttnFwdSoftmax`,
  `AttnFwdReal`, `AttnFwdRow`, `AttnFwdOut.antt` (the error analysis, with `exp_near` of
  `reals.Analysis.Exp`), `AttnFwdLoops.antt` (the row's four loops) and `AttnFwdKernel.antt` (the kernel's
  three).
- **Attention, backward.** `attention_bwd` sums rounded terms over the head's columns (`dP`), over the
  tokens (`dot`, `dQ`) and across the query rows (`dK`, `dV`, which accumulate while the kernel walks the
  rows), so its clause is built in three layers. The row helper `attention_row_bwd` (one query row of one
  head, with `row_dot` and `axpy_into`, each with its own clause) turns the batch item's gradients into
  exactly what `RowOut` in `specs/Calculus/AttentionBwd.antt` says; the kernel's three loops (batch items,
  heads, query rows) carry the state of every head's three windows (`HeadDone`, `HeadZero`, `HeadPart`).
  The kernel's clause (`AttnGradFull`) says that under `AttnHyp` (at most `2^20` tokens and channels,
  every token and output gradient finite and at most `2^15` in magnitude, every weight at most 1, the
  scale at most `2^10`) every gradient written has the value of its fold, and that value is within the
  stated error of the exact formula (`WithinQ`, `WithinK`, `WithinV`): for a query or key gradient
  `(6 t + 3 dh + 15) 2^-24` of the size of its terms (`Σ_j |s W_ij| (Σ_e |G V| + Σ_k Σ_e |G V| |W|)
  |K_jc|`, the terms before the cancellation in `dP_ij - dot_i`) plus the underflow parts `2^-147 Σ_j (1 +
  Σ_e |G V| + Σ_k Σ_e |G V| |W|) |K_jc|`, `2^-105 |s| Σ_j |K_jc|` and `2^-128`, and for a key gradient the
  same with the sums over the query rows `i` and `|Q_ic|` in place of `|K_jc|`; for a value gradient `(2
  t + 2) 2^-24 Σ_i |W_ij G_ic| + 3 t 2^-150`. The error chain (`proofs/AttentionErr.antt`) is `dot_gen` at
  each of the five sums, with the softmax backward step `dS_err` in between, over ℚ; the lifting is in
  `AttentionRow.antt`, `AttentionLoops.antt` (two levels of lending for the windows),
  `AttentionKernel.antt` and the pure lemmas `Splices.antt`, `AttentionRowMath.antt`,
  `AttentionGlobal.antt` and `AttentionKernelMath.antt`. Nothing is said when `d < h` (then `d = 0` by the
  kernel's divisibility contract, every slice is empty and the clause holds vacuously).
- **What these clauses do not say.** Nothing outside their stated ranges, which every model here meets by
  a wide margin; nothing about a LayerNorm row with a subnormal `eps`; nothing about a position in both of
  a modulation's windows (overlapping windows, which no model here uses); and nothing about the GPU
  kernels.

#### The chain rule through the graph

- **The arena, generically.** `crates/rt_tensor/specs/Calculus/Arena.antt` proves the chain rule through
  an arena of nodes for any set of operations given in dot-product form. A node's semantics (`NodeSem`)
  names its inputs by position, its coordinate counts, its domain (`Dom`) and what its backward formula
  needs at the point (`Sm`, the kinks avoided), its real forward and backward formulas, and the lemma that
  along curves of its inputs the upstream-weighted output has the derivative "sum over the inputs of
  velocity dotted with the local gradient". The model `bwd` replays `Graph::backward`: the seed 1 on the
  loss, the nodes walked from the loss down, a node without `needs_grad` or without a received gradient
  skipped, a parameter's gradient kept, every other node's gradient consumed and handed to the inputs that
  need one as the operation's local gradients. The invariant `Inv` says that the loss's velocity is the
  unprocessed nodes' velocities dotted with their gradients plus the finished parameters' dot products;
  `inv_init` and `inv_step` (the uniqueness of a derivative turns two derivatives of one weighted output
  into the identity the step needs) prove it along the walk, and `chain_rule` reads it off at the end.
  `Velocity.antt` builds the forward pass's velocity field from the parameters' velocities (`velF`), so
  `chain_rule_params` states the theorem from those alone. `Sums.antt` holds the sum lemmas (exchange, the
  rectangle of a row-major tensor, one-hot and threshold sums) and the uniqueness of a derivative on a
  total domain.
- **Every operation's semantics.** `NodesUnary.antt` (the template) and `NodesUnaryDom.antt` (all eighteen
  unary ops: the smooth ones, those with a domain, and ReLU, `abs` and clamp with the kink avoided at the
  point), `NodesBinary.antt` (the four elementwise ops and the three broadcasts, division included),
  `NodesMatMul.antt` (`matmul` in its four layouts and `matmul_batched` with a shared or batched second
  operand), `NodesLinear.antt` (the sums and means, `reshape`, `transpose`, `gather`, `scatter_add`),
  `NodesRows.antt` (a softmax row, cross-entropy, GLU, LayerNorm, from `Curves.antt`), `NodesFlow.antt`
  (`modulate`, attention in both the causal and the plain case as the softmax theorem composed with the
  two bilinear maps, `patchify`, `unpatchify`), `NodesCausal.antt` (the causal softmax: row `r` sees its
  columns `j ≤ r % cols`, its output there is the softmax of that prefix and exactly 0 past it, and its
  backward is what `softmax_rows_bwd` computes from that output, the prefix's softmax backward and 0 on
  the masked columns) and `NodesPermute.antt` (`permute4` for any permutation of the four axes: a flat
  index is read as four digits and written back, `dig` and `enc`; output and input indices correspond
  through inverse bijections `pπ` and `pσ`, so the lemma is the dot product reindexed, with the two counts
  kept apart so that no product identity over the 24 permutations is needed; that `p` is a permutation,
  what `ops::permute4` checks, is the node's domain condition). So every `Op` variant has a semantics.
- **The graph's arena.** `crates/rt_nn/specs/Chain.antt` builds the arena from a `Graph`'s own node list
  (`sem_of`: the semantics of each `Op` from the node's and its inputs' shapes) and derives the theorem's
  structural hypotheses from the arena's invariants: every input below its user (`inp_below`), the flags
  (`flags_of`), a node without inputs a leaf (`leaf_of_ar0`), and every input position's coordinate count
  the input node's. That last one comes from the size rules: `size_rule` states, one case per `Op`
  variant, the products of sizes that make the counts agree (for `matmul` with `a` transposed or not,
  `M N`, `M K` and `K N` against the three element counts; for a broadcast, the small operand's count; for
  `permute4`, the product of the input's sizes in the permutation's order against the output's count),
  read from the shape each node records (`Node::shape`); `Graph::push` checks it (`check_sizes`),
  `sizes_ok` carries it over the whole node list as part of `Graph`'s invariant (`size_rule-ext`,
  `sizes_ok-snoc`, `sizes_ok-set`, `sizes_ok-take`), and `shapes_of_sizes` turns it into the counts the
  theorem uses (`sizes_of_rule`, with the constructors' `-n` and `-nin` lemmas). `ChainAt` is the model's
  invariant at a position of the walk, which `backward`'s loop carries; its init and its four preservation
  goals are answered in `crates/rt_nn/proofs/Chain.antt` by the model's step, the arena part by the
  default tactic.
- **The theorem.** `graph_chain_rule`: for the node list `nodes` with `persistent` parameters, under the
  arena's invariants exactly as `Graph` carries them (`persistent ≤ length nodes`, `ordered`, `flags_ok`,
  `needs_below`, `leaves_below`, `sizes_ok`), for a curve `C` of the values (the values of every node as
  functions of t, with every node's domain conditions at every t, `C.dom`: a divisor is not 0, a
  logarithm's argument positive, a LayerNorm row's variance plus eps positive, labels and indices in
  range, a `permute4`'s entries a permutation, the shape facts an operation's formula uses; and the kinks
  avoided at t0, `C.sm`) on which the parameters move with velocities `w`, the inputs (leaves that are not
  parameters) do not move, and every other node is its operation's real formula on its inputs at every t,
  the loss `L` (one coordinate) has at t0 the derivative `Σ_a Σ_c w a c (bwd …).g a c` over the
  parameters. It is a theorem about the real formulas of `local_gradients`, as `Nodes*.antt` states them;
  the model's walk is tied to the code's by the loop invariant and by mirroring its branches. The f32
  tensors are the subject of the next subsection.

#### The composed float bound

The chain rule is about real formulas, and the kernels' clauses are about one kernel at a time. The final
theorem joins them: it bounds how far the f32 gradients `backward` leaves can be from the real model's,
through every node of the graph. It is built in the steps below. Like every worst-case rounding bound it
grows exponentially with depth, so read "What the composed bound says, and what it does not" below before
taking it as a statement about a trained model.

- **The op layer.** `crates/rt_tensor/src/ops.rt` gives every operation the graph calls a clause in three
  parts: the result's shape; that the result is on its inputs' device (`on_cpu`, `specs/Lib.antt`); and,
  for any lists of values its tensors hold on the CPU (`cpu_values`), their lengths and the kernel's own
  clause on those lists, with the kernel's integer arguments written on the inputs' shape fields. The
  values part is quantified over the lists, so a caller owes nothing, and on the GPU it holds vacuously.
  `matmul` and `matmul_batched` pass beta 0.0, so their clauses hold for any list in place of the output's
  old values; `cross_entropy_bwd` reads the one value of its `dout` tensor; `modulate`'s shift offset
  reaches the kernel as the window `cpu_shift` (`specs/Calculus/Modulate.antt`), its cast being `modulo`
  by the address space. In `lib.rt`, `Tensor::zeros`, `full`, `fill_`, `from_vec`, `alias` and `reshape_`
  state their values, and `Tensor`'s `Clone` and `to_device` state that a copy keeps the shape, the device
  and (CPU to CPU) the values. The default tactic proves most of these clauses alone;
  `proofs/OpsMatMul.antt`, `OpsReductions.antt`, `OpsMovement.antt`, `OpsRows.antt` and `OpsFlow.antt`
  answer the rest. The code of the operations is unchanged.
- **The graph's float clauses.** `crates/rt_nn/specs/Values.antt` restates the `ensures` of every op-layer
  function `graph.rt` calls as a relation between tensors (`Rel_<function>`) and gives each node its
  forward clause, `OpRel`, by cases on the operation, with the arguments the forward method did not keep
  named (`reshape`'s shape, `scatter_add`'s rows, `unpatchify`'s sizes, `mean_all`'s factor). `values_ok`
  says that every node whose value and inputs' values are not freed satisfies its clause and keeps the
  shape it was made with. `push` requires the new node's clause, which the default tactic proves in every
  forward method from the op layer's contracts, and every method but `set_value` and `adam_update` ensures
  `values_ok` before implies `values_ok` after. `local_gradients` ensures `GradsOk`: its list names
  exactly the inputs that need a gradient, in the order its arm pushes them (`grad_plan`), each gradient
  with the clauses of the functions its arm called on the upstream gradient and the saved tensors
  (`GradRel`). `accumulate` ensures `Accumulated`: the node's new gradient is the fused multiply-add of
  1.0, the contribution and the old gradient, element by element, or the contribution reshaped.
  `crates/rt_nn/specs/Walk.antt` states `backward` as a relation between node lists, `BackwardRan`: the
  seed, then for each node from the loss down a skip, a parameter's gradient put back, or
  `local_gradients`' pairs handed to `accumulate` one by one and the value freed; both of `backward`'s
  loops carry it (`WalkAt`, `InnerAt`), and `backward` ensures it. Every node's value is on its first
  input's device (`OpRel-cpu`), so on a graph with no node freed whose leaves are on the CPU every value
  is (`cpu_of_leaves`). The hand answers are in `crates/rt_nn/proofs/Values.antt`, `Grads.antt` and
  `Chain.antt`.
- **Perturbation data.** A bound on a composition needs to know how far each operation's real formula
  moves when its inputs move. `specs/Calculus/Perturb.antt`'s `PerturbSem` gives a node, for inputs in a
  range (`Range B m`: every input coordinate at most `B` in size, and at least a margin `m` from the edges
  of the domain and from the kinks), four constants: `FB` bounds the output, `LF` is the forward formula's
  Lipschitz constant for moves `d ≤ m / 2`, `JB` bounds the local gradient per unit of upstream gradient,
  and `LJ` is the local gradient's Lipschitz constant in the inputs per unit of upstream gradient; a point
  within `d < m` of one in range is in range with `B + d` and `m - d`. Every operation has its record
  (`PerturbUnary.antt` with the one-variable bounds of `PerturbUnaryReal.antt`, `PerturbBinary.antt` with
  `PerturbBinaryLemmas.antt`, `PerturbMatMul.antt`, `PerturbLinear.antt`, `PerturbRows.antt` with
  `PerturbRowsInst.antt`, `PerturbFlow.antt`, and the child modules `NodesFlow/Perturb.antt`,
  `NodesCausal/Perturb.antt` and `NodesPermute/Perturb.antt`), and `crates/rt_nn/specs/FloatIface.antt`'s
  `perturb_of` picks each node's (for a leaf, and for a LayerNorm whose `eps` is not positive, `no_range`:
  nothing is in range). The constants are total functions of `B` and `m`, and none can bound `1 / m`, so
  an operation with a domain keeps its inputs a further `1 / B` from the edge (`x ≥ m + 1 / B` for `log`,
  `sqrt`, `1 / sqrt x` and `powf`, `|x| ≥ m + 1 / B` for `1 / x` and a divisor), which bounds the
  reciprocal by `B` on the whole moved range. The constants:

  | Operation | Range, beyond every input at most `B` | `FB` | `LF` | `JB` | `LJ` |
  |---|---|---|---|---|---|
  | `-x` | | `B` | 1 | 1 | 0 |
  | `exp` | | `e^B` | `e^(B+m)` | `e^(B+m)` | `e^(B+m)` |
  | `x * x` | | `B²` | `2 (B + m)` | `2 (B + m)` | 2 |
  | `x * p0` | | `B abs(p0)` | `abs(p0)` | `abs(p0)` | 0 |
  | `x + p0` | | `B + abs(p0)` | 1 | 1 | 0 |
  | sigmoid, `sin`, `cos` | | 1 | 1 | 1 | 1 |
  | SiLU | | `B` | `B + m + 1` | `B + m + 1` | `B + m + 2` |
  | `tanh` | | 1 | 4 | 1 | 8 |
  | `log` | `x ≥ m + 1/B` | `B` | `B` | `B` | `B²` |
  | `sqrt` | `x ≥ m + 1/B` | `B` | `B` | `B` | `B³` |
  | `1 / sqrt x` | `x ≥ m + 1/B` | `B` | `B³` | `B³` | `2 B⁵` |
  | `powf` | `x ≥ m + 1/B` | `e^(abs(p0) B)` | `e^(abs(p0) (B+m)) abs(p0) B` | `abs(p0) e^(abs(p0-1) (B+m))` | `abs(p0) e^(abs(p0-1) (B+m)) abs(p0-1) B` |
  | `1 / x` | `abs(x) ≥ m + 1/B` | `B` | `B²` | `B²` | `2 B³` |
  | ReLU, `abs` | `abs(x) ≥ m` | `B` | 1 | 1 | 0 |
  | clamp | `abs(x - p0)`, `abs(x - p1) ≥ m` | `B + abs(p0) + abs(p1)` | 1 | 1 | 0 |
  | add, sub | | `2 B` | 2 | 1 | 0 |
  | mul | | `B²` | `2 B + m` | `B + m` | 1 |
  | div | `abs(b) ≥ m + 1/B` | `B²` | `B + B³` | `B + (B + m) B²` | `B² + 2 B⁴` |
  | `matmul` (`K` terms, `[M, N]` out) | | `K B²` | `K (2 B + m)` | `[M N > 0] (M + N) (B + m)` | `[M N > 0] (M + N)` |
  | `matmul_batched` (`nb` items) | | `K B²` | `K (2 B + m)` | `[nb M N > 0] (C + N) (B + m)` | `[nb M N > 0] (C + N)` |
  | `sum_all` of `n` | | `n B` | `n` | 1 | 0 |
  | `mean_all` of `n > 0` | | `B` | 1 | `1 / n` | 0 |
  | `sum_rows`, `sum_cols`, `sum_mid` of `k` terms each | | `k B` | `k` | 1 | 0 |
  | `reshape`, `transpose`, `permute4`, `patchify`, `unpatchify` | `permute4`: a permutation | `B` | 1 | 1 | 0 |
  | `gather` of `count` rows | | `B` | 1 | `count` | 0 |
  | `scatter_add` of `count` rows | | `count B` | `count` | 1 | 0 |
  | softmax, scale `s`, plain or causal | `0 < cols` | 1 | `6 abs(s)` | `2 abs(s)` | `24 s²` |
  | cross-entropy, `n` columns | labels in range | `ln (n + 1) + 2 B` | 2 | 1 | 6 |
  | GLU | | `B` | `B + 1` | `B + m + 1` | `B + 1` |
  | LayerNorm, `K = 1/sqrt(eps)`, `O = (2B + m) K` | `eps > 0` | `2 B K` | `K (2 + O²)` | `K (2 + O²)` | `3 O K² (2 + O²)` |
  | modulate, `T` tokens, `R = B + m` | windows inside the row, `T D > 0` | `B (abs(base) + B) + B` | `abs(base) + B + R + 1` | `abs(base) + R + T (R + 1)` | `1 + T` |
  | attention, `T` tokens, `K = abs(s) dh (B + m)` | the shapes' facts | `B` | `1 + 18 K (B + m)` | `T (1 + 2 K (B + m))` | `T K (22 + 54 K (B + m))` |

  A broadcast keeps its elementwise op's `FB` and `LF` and multiplies `JB` and `LJ` by the number of
  outputs that share a coordinate of the small operand (`rows`, `cols` or the middle size), since that
  operand's gradient sums their local gradients. For the products, `[M N > 0]` is 1 for a non-empty output
  and 0 otherwise (with no output coordinate nothing bounds the upstream bound from below, and the
  gradients are then 0), and `C` is `M` for a batched `b` and `nb M` for a shared one, whose gradient sums
  the items'. The softmax's constants come from a Lipschitz bound of the weights (`nx_lip`: exponents that
  move by `δ` move the weights by at most `6 δ`); attention's from one proved in `PerturbFlow.antt`
  (scaled logits that move by at most `d ≤ 1` move each weight by at most `9 d` times itself,
  `softmax-rel`, and by `9 d` in all for any `d`, `softmax-L1`); LayerNorm's from the variance being
  non-negative (Cauchy-Schwarz), so `var + eps ≥ eps`.
- **Residuals.** `specs/Calculus/Residual.antt` states what the composition needs of a kernel: a forward
  residual `FwdRes` (the output list within `κ` of the node's real formula on its input lists) and a
  backward residual `BwdRes` (the gradient handed to an input position within `κ'` of the node's local
  gradient from the upstream gradient's list). The `Residual*.antt` files prove them from the kernels'
  clauses, for input lists at most `B` in size: forward, `ResidualUnary.antt` with `ResidualGlue.antt`
  (the elementwise kernels), `ResidualMatMul.antt`, `ResidualLinear.antt` (sums and copies),
  `ResidualRows.antt` and `ResidualFlow.antt`; backward, `ResidualBwdRows.antt` (with
  `ResidualBwdRowsBase`, `-Ln`, `-Attn` and `-Unary`), `ResidualBwdPow.antt`, `ResidualBwdCausalAttn.antt`
  and `ResidualBwdLinear.antt` (with `-Glue`, `-Elem`, `-Gemm`, `-Batch`, `-Move`, `-Sum`, `-Div` and
  `-Flow`). A float's value is 0 when it is not finite, so a bound on values never gives finiteness: the
  lemmas also prove the outputs finite where the next node needs it. A kernel that reads a saved tensor (a
  softmax's output, cross-entropy's probabilities, LayerNorm's statistics, attention's weights) goes
  through one step, `saved_bwd`: the forward residual puts the saved values within `δ` of the exact ones,
  the formula moves boundedly between the two, and at the exact values it is the node's local gradient.
  The constructors of `NodesFlow`, `NodesPermute` and `NodesCausal` unfold only below their modules, so
  the generic lemmas take any `NodeSem` with the equations of its fields, and child modules apply them
  where the equations are `refl` (`NodesFlow/Glue.antt`, `ResidualFlow.antt`, `ResidualMove.antt`,
  `ResidualBwdAttn.antt`, `FloatAttn.antt`; `NodesPermute/Glue.antt`, `ResidualPermute.antt`;
  `NodesCausal/Glue.antt`). `specs/Calculus/FloatFlow.antt` adds what the flow clauses give besides the
  residuals (the backward kernels' gradients finite, the saved weights finite and at most 1).
- **The composition.** `specs/Calculus/Compose.antt` compares a computed run of the arena with the exact
  model of `Arena.antt`, given each node's perturbation data at the range `(B m, M m)` of its exact inputs
  and the residuals as hypotheses (`κ m D` for a forward kernel whose inputs are within `D`, `κ' id D G`
  for a backward kernel whose upstream gradient is at most `G`, `α S` for an accumulation of terms at most
  `S`). Forward (`fwd_close`): every node's computed value is within `δ m` of the exact one, `δ` being 0
  on a leaf (a parameter or an input) and `LF Din + κ m Din` otherwise, with `Din m` the largest `δ` of
  node `m`'s inputs. Backward (`bwd_close`): a walk that mirrors `bwd` carries a bound `gb` on the exact
  gradients and `eb` on the run's error, from `gb = 1` on the loss and 0 elsewhere and `eb = 0`.
  Processing node `id` with `g = gb id`, `e = eb id` and `D = Din id`, each local gradient the run
  computes is within `Eh = LJ g D + JB e + κ' id D (g + e)` of the exact one and at most `Hh = JB g + Eh`
  in size, with `JB` and `LJ` at `(B id, M id)`; every input `m` it pushes to gains `JB g` in `gb m` and
  `Eh + α (gb m + eb m + Hh)` in `eb m` (each summed over the positions that push to `m`, and one `α` per
  accumulation); node `id`'s own bounds become 0. `gamma a` is `eb a` after the walk, and `GB a` (`gb a`)
  bounds the exact gradient. `ComposeStep.antt` runs the walk one node at a time with the run's values as
  data, as `backward`'s loop knows them; `Accumulate.antt` proves that `axpy_(1.0, c, g)` puts every
  element within `2^-24 Y + 2^-150` of the exact sum for sizes at most `Y ≤ 2^127`, and two accumulations
  in a row within `2 (2^-23 S + 2^-149)`.
- **Along `backward`'s loop.** `crates/rt_nn/specs/Float.antt` proves `float_bound`: for the arena of the
  graph on entry, any curve C and any constants K, under `FloatHyps` (each node's residuals as hypotheses
  on its tensors, `FwdOkAt` and `BwdOkAt`), every run that `BackwardRan` allows leaves every node's
  gradient within `gamma` of the gradient `bwd` leaves. The proof carries Compose's `Kept` along the walk
  with the run's gradients as data (`FKept`); `FloatRun.antt` reads the run's floats as reals and analyses
  a run of accumulations, and `FloatPlan.antt` matches the positions `local_gradients` hands gradients to
  with the semantics'. `backward` ensures it, as `FloatBound`. `FloatBound.antt` restates it with each
  operation's residuals at the op level (`graph_float_bound` under `RunHyps`, with `FwdOp` and `BwdOp` of
  `FloatIface.antt` on the nodes' clauses `OpRel` and `GradRel`).
- **Every operation's residuals.** The family modules of `crates/rt_nn/specs/` prove `FwdOp` and `BwdOp`
  for every operation from the forward method's clause and the clause of the gradient `local_gradients`
  hands on, each under a condition on the node (`FwdCond_<op>`, `BwdCond_<op>`: caps on its sizes, on the
  range's `B` and margin, on the upstream bound `G` and on its parameters) with an explicit constant
  (`kappa_<op>`, `kappa'_<op>`); the backward lemmas also show every gradient a finite CPU list of its
  input's size, and beside every forward lemma `fwd_<op>` a lemma `fin_<op>` (`FinOp`) shows the output
  finite when the inputs are finite and in range. With `u = 2^-24`, `η = 2^-150` and
  `rel e = 2^-e + u + 2^-e u`:
  - *`FloatFwdUnary.antt`, `FloatBwdUnary.antt`, `FloatBwdBinary.antt`: the eighteen unary ops, the four
    binary ops elementwise and broadcast, GLU.* Forward: 0 for `-x`, ReLU, `abs` and clamp; `u Y + η` for
    `x * x`, `x * p0`, `x + p0` and `1 / x` with `Y = B²`, `B abs(p0)`, `B + abs(p0)`, `B`; `rel e Y + η`
    for `exp` (`e = 52`, `Y = e^B`), `log` (52, `B`), `sqrt` (2000, `B`), `1 / sqrt x` (23, `B`), `powf`
    (52, `e^(abs(p0) B)`), SiLU (21, `B`), `tanh`, `sin`, `cos` (52, 1) and the sigmoid (22, 1);
    `2 u B + η` for add and sub and `u B² + η` for mul and div; `2^-21 B + η` for GLU. Their caps:
    `Y ≤ 2^127`, `B ≤ 64` under the sigmoid (SiLU, the sigmoid, GLU's gate), a positive margin where a
    domain or a divisor's gap is read off the range, finite parameters. Backward: for a unary op
    `u G FB + η + G E` (`un_err`), with the kernel's derivative value at most `FB` and within `E` of the
    derivative: `(1, 0)` for `-x`, `x + p0`, ReLU, `abs` and clamp; `(abs(p0), 0)` for `x * p0`;
    `(Y + E, E)` with `E = rel 52 Y + η` and `Y = e^B`, `2 B`, 1, 1, `B` for `exp`, `x * x`, `sin`, `cos`
    and `log`; `E = rel 23 Y + η` with `Y = B / 2`, `B²` for `sqrt` and `1 / x`, and `E = rel 21 Y + η`
    with `Y = B³ / 2` for `1 / sqrt x`; `(1 + E, E)` with `E = 2^-20 + 2^-149` for the sigmoid and `2^-21`
    for `tanh`; `(1 + B + E, E)` with `E = 2^-20 (1 + B) + 2^-148` for SiLU; and for `powf`
    `(abs(p0) L + E, E)` with `L = e^(abs(p0 - 1) B)` and `E = (4 + 301 abs(p0 - 1)) 2^-24 abs(p0) L +
    2^-139`, the general part of its clause. Their caps: a positive margin (the kinks and the domain are
    read off the range), `B ≤ 2^100` for `x * x`, `log` and `sqrt`, `e^B ≤ 2^100` for `exp`, `B ≤ 2^100`
    and `B³ ≤ 2^100` for `1 / sqrt x`, `B ≤ 2^50` and `B² ≤ 2^100` for `1 / x`, `B ≤ 64` under the
    sigmoid, `abs(p0) ≤ 2^10` and `(1 + abs(p0)) L ≤ 2^120` for `powf`, finite parameters, and
    `G FB ≤ 2^120`. GLU: `2^-21 G + u G + 2^-21 u G + η + 2^-20 G B + 2^-148` (`glu_err`) for `B ≤ 64` and
    `G`, `G B ≤ 2^120`. Add and sub: 0; mul: `u G B + η` for `G, B ≤ 2^60`; div: the larger of the
    quotient's `u G B + η` and the divisor's chain's `kappa_divb G B B` (the range's `B` bounds the
    divisors' reciprocals too), for a positive margin and `G, B ≤ 2^60`. A broadcast: the larger of the
    big input's constant and the small input's, the reduction's fold error (`n 2^-24 n T + n 2^-149` over
    the rows or the middle axis, `(n + 136) 2^-27 n T + (n + 10) 2^-149` over the columns) of terms at
    most `T = G`, `G B + κ` or `G B³ + κ`, plus `n κ`, for at most `2^20` terms of at most `2^50`.
  - *`FloatFwdMatMul.antt`, `FloatBwdMatMul.antt`: `matmul` in its four layouts, `matmul_batched` with a
    shared or batched `b`.* Forward: `mm_kappa K B = (K + 1) 2^-23 K B² + 2^-149 (K + 1 + K B)` for
    `1 ≤ K ≤ 2^20` terms and `K B² ≤ 2^120`. Backward: `kappa_mm N B G + kappa_mm M B G`, with `kappa_mm k
    B G = (k + 1) 2^-23 k B G + 2^-149 (k + 1 + k (B + G))` (a's gradient sums `N` terms, b's `M`), for
    `M` and `N` from 1 to `2^20` and `0 ≤ B, G ≤ 2^40`; a shared `b`'s gradient sums the items' as a
    column sum, which adds `kappa_mmb nb M B G = nb 2^-24 nb (M B G + κ) + nb 2^-149 + nb κ`
    (`κ = kappa_mm M B G`) for `1 ≤ nb ≤ 2^20` and `M B G + κ ≤ 2^50`; otherwise `matmul_batched` has
    `matmul`'s caps per item (`K`, `M` and `N` at most `2^20`, `K B² ≤ 2^120`, `0 ≤ B, G ≤ 2^40`).
  - *`FloatFwdLinear.antt`, `FloatBwdLinear.antt`: the sums, means, copies, gather, scatter and patches.*
    Forward, for `B ≤ 2^50` and at most `2^20` terms: `sum_all` of `n`
    `(n + 136) 2^-27 n B + (n + 10) 2^-149` and `mean_all` `((n + 136) 2^-27 + 3 u) B + 2 (n + 10)
    2^-149 + η`; `sum_rows` (`C` columns) `(C + 136) 2^-27 C B + (C + 10) 2^-149`; `sum_cols` (`R` rows)
    `R u R B + R 2^-149`; `sum_mid` (middle `M`) `M u M B + M 2^-149`; `scatter_add` of `N` rows
    `2 N u N B + 2 N η` for `B ≤ 2^64`; 0 for the copies (`transpose`, `reshape`, `permute4`, `gather`,
    `patchify`, `unpatchify`). Backward: `u G + η` for the four sums (`s * 1.0` and `0 + g` are exact only
    on values of the format, and nothing says the upstream gradient's floats are) for `G ≤ 2^127`;
    `mean_all` `u G ((1 + u) / n + η) + η + G (u / n + η)` for `n ≤ 2^20` and `G ≤ 2^60`; `gather`
    `2 N u N G + 2 N η` for `N ≤ 2^20` and `0 ≤ G ≤ 2^64`; 0 for the copies.
  - *`FloatFwdRows.antt`, `FloatBwdRows.antt`: softmax (plain and causal), cross-entropy, LayerNorm*, with
    `n` the columns. Softmax: forward `(5 n + 16 + 3 B abs(s)) 2^-24` for `n ≤ 2^20`, a finite scale `s`
    and `B abs(s) ≤ 2^20`; backward `(n + 4) 2^-23 abs(s) (n + 1) G + 2^-149 (1 + (2 n + 2) abs(s) + (n +
    1) G) + abs(s) (2 n + 1) G δ`, `δ` the forward constant, for `abs(s), G ≤ 2^50`. Cross-entropy:
    forward `(5 n + 80 + 4 B) 2^-24 + (2 rows + 2) 2^-24 (2 B + 23)` for at most `2^20` rows and columns,
    every row's label a natural number and `B ≤ 2^20`; backward `2^-22 G + 2^-148 + G (5 n + 16) 2^-24`
    under the same condition. LayerNorm, with `K = 1 / sqrt eps`: forward `(3 n + 32) 2^-23 (2 B) (K + B²
    K³) + 2^-96 (1 + 2 B) (1 + K + K³)` for `n ≤ 2^20`, `eps` finite with `2^-126 ≤ eps ≤ 2^20` and
    `B ≤ 2^20`; backward `ln_err n G (K + dr) X + ln_lip G (K + dr) X dX dr`, with the saved statistics'
    residuals `dm = (n + 9) 2^-23 B + 2^-145` and `dr = (n + 12) 2^-23 (K + B² K³) + 2^-100 K³`,
    `X = (2 B + dm) (K + dr)` and `dX = (2 B + dm) dr + (K + dr) dm`, for `n < 2^20`, `B, G ≤ 2^20` and
    `B + dm`, `K + dr ≤ 2^20`.
  - *`FloatFwdFlow.antt`, `FloatBwdFlow.antt`: modulation, attention (plain and causal).* Modulate:
    forward `2^-22 (B (abs(base) + B) + B) + 2^-148 (1 + B)` for `B ≤ 2^20`, a finite `base` at most
    `2^20` and a non-negative shift offset below the address space; backward `2^-22 G (abs(base) + B) +
    2^-148 (1 + G) + (T + 1) 2^-23 T G B + T 2^-148 + T 2^-23 T G + T 2^-149` under the forward caps,
    `G ≤ 2^20`, at most `2^20` tokens and disjoint scale and shift windows. Attention, with `T` tokens,
    `dh = D / H` and `K = abs(s) dh B²`: forward `ε_O (1 + K) B + 2^7 ε_G (1 + K) T B + 2^-124 T B +
    2^-128`, `ε_O = (30 dh + 11 T + 128) 2^-24`, `ε_G = (2 dh + 7) 2^-24`, for `B ≤ 2^15`, at most `2^20`
    tokens and channels and a finite scale at most `2^10`; backward `errQK + errV + att_L` at the saved
    weights' residual `δ = att_wkappa T dh s B 1` (`ResidualBwdRowsAttn.antt`; with `P = dh G B` and
    `S = abs(s) (P + T P)`: `(6 T + 3 dh + 15) u T S B + 2^-147 T (1 + P + T P) B + 2^-105 abs(s) T B +
    2^-128 + (2 T + 2) u T G + 3 T 2^-150 + T B abs(s) ((P + T P) δ + T P δ) + T G δ`) for `G ≤ 2^15` as
    well.

  No condition asks a value to be other than 0: the clauses state the exact result where a formula is 0
  (`ForwardModel`, `DerivModel`, `GluElement`, `CrossEntropyClose`). No condition is a shape fact:
  `Shape::d2`, `d3` and `d4` state their dimensions, the op layer's clauses state the results' dimensions
  ("Shapes and preconditions"), and `FloatFinal.antt` reads each family's shape condition off the node's
  own clause (`transpose_dims`, `permute4_dims`, `scatter_cols`, `patchify_batch`, `unpatchify_dims`,
  `bmm_shape`, `attention_sizes`). Every case is covered, a transposed `a` with a shared 2-d `b` included
  (its gradient is the transpose of a per-item product whose dimensions `matmul_batched`'s clause states).
- **The final theorem.** `crates/rt_nn/specs/FloatFinal.antt` assembles the families: `FwdCond_of`,
  `kappa_of`, `BwdCond_of` and `kappa'_of` take them by cases on the operation, and `consts_concrete`
  makes Compose's constants from them: node `m`'s forward residual `κ m D` is `kappa_of` at the range
  `(B m + D, M m - D)`, its backward residual `κ' m D G` is `kappa'_of` at that range with an upstream
  gradient at most `G`, and `α S = 2^-22 S + 2^-148` (`alpha_c`, proved at least two fused multiply-adds'
  error, `errk 2 S`). `gamma_c` is Compose's `gamma` for these constants: an explicit recursion in `B`,
  `M` and the nodes' sizes and parameters. The theorem, `graph_float_bound_concrete`: take the graph with
  the node list `nodes0` on entry to `backward`, `persistent` parameters, the loss `L` and the device
  `dev`; take any curve `C` of its values and any ranges `B, M : ℕ → ℝ` of its nodes' exact inputs, under
  `ConcreteHyps A0 dev nodes0 persistent L C B M` (the next subsection). Then for every node list `nodes`
  that `BackwardRan` allows, every node `a` and every coordinate `c < numel_at nodes0 a`:

  ```
  |(bwd (arena_of nodes0 persistent) C L (L + 1)).g a c - gvals nodes a c| ≤ gamma_c nodes0 persistent L B M a
  ```

  That is, the real value of the f32 gradient `backward` leaves (0 where there is none) is within
  `gamma_c` of the gradient the real model leaves, at every node, every parameter among them.
  `Graph::backward` ensures it for every `C`, `B` and `M` (`FloatBoundConcrete`, a conjunct of its
  `ensures`). With `graph_chain_rule`'s hypotheses (`needs_below`, `leaves_below`, the parameters' curves
  differentiable with velocities `w`, the inputs constant, every node with inputs its formula at every t),
  `graph_float_chain_concrete` concludes three things: the loss has at t0 the derivative
  `Σ_a Σ_c w a c (bwd …).g a c` over the parameters; the bound above; and `|Σ_a Σ_c w a c (bwd …).g a c -
  Σ_a Σ_c w a c gvals nodes a c| ≤ Σ_a Σ_c |w a c| gamma_c a`, so the derivative the f32 gradients give
  along `w` is within that sum of the true one.

#### The hypotheses of the final theorem

`ConcreteHyps` (`crates/rt_nn/specs/FloatFinal.antt`, section 3) is the whole list for
`graph_float_bound_concrete`; the curve `C` brings two more through its type (`Arena.antt`'s `Curve`), and
`graph_float_chain_concrete` adds `graph_chain_rule`'s. Item by item:

- **The arena as `Graph` keeps it** (`pl`, `ord`, `flags`, `sizes`, `values`):
  `persistent ≤ length nodes0`, `ordered`, `flags_ok` and `sizes_ok`, from `Graph`'s invariant, and the
  graph's clauses `values_ok`, which every method but `set_value` and `adam_update` keeps.
- **On entry to `backward`** (`loss`, `loss_one`, `no_grad`, `unfreed`, `cpu`): the loss `L` is a node of
  one element; no node has a gradient; no node is freed; the graph's device is the CPU.
- **Every leaf's value on the CPU** (`leaves_cpu`): `push` asserts that every value is on the graph's
  device, but no clause records it; the clauses carry it from the leaves to every other node
  (`cpu_of_leaves`).
- **The leaves' lists finite and of their shapes' sizes** (`finite_leaves`, `lengths_leaves`): for every
  parameter and every node without inputs, the CPU list is finite and has its shape's element count.
  Finiteness is a fact of the data. The count is `Tensor`'s ghost invariant `sized`, which a spec cannot
  name. Neither is asked of any other node. `finite_c` derives finiteness by an induction that runs the
  forward bounds alongside: a node's inputs are in range by `ComposeStep.antt`'s `run_range_to`, and its
  kernel's clause (`fin_of`) makes its output finite. `lengths_c` (`FloatLengths.antt`) derives the
  counts from the lengths the forward clauses state.
- **The exact model at `C.t0`** (`consistent`, `leaves`): every node with inputs is its real formula on
  its exact inputs, and the leaves' stored values are `C.y` at `t0`. So `C.y` at `t0` is the real forward
  pass from the stored parameters and inputs.
- **The ranges and their margins** (`range`, `margin_pos`, `margin`): every node `m` with inputs has its
  exact inputs in the range `(B m, M m)` of its perturbation data (`perturb_of`), with `0 < M m` and
  `Din m + Din m ≤ M m`, `Din` the composition's bound on the forward errors of `m`'s inputs: the computed
  inputs must lie within half the margin of the exact ones. For a LayerNorm whose `eps` is not positive
  nothing is in range, so the theorem says nothing about a graph with one. For a cross-entropy the range
  also holds `0 < rows`, `0 < cols` and every label below `cols` (`ce_range`), so the labels, which the
  node's clause gives too (`ce_labels`), are still asked through `range`.
- **The operations' conditions** (`covered`, `FloatCovered`): forward, `FwdCond_of` at every node with
  inputs, at the range `(B m + Din m, M m - Din m)` that the walk offers there; backward, `BwdCond_of` at
  every node from the parameters up to the loss that needs a gradient, at that range and at the walk's
  bound `Gat` on the gradient that reaches it; each only where that range's margin is positive, which the
  margins give, so the families' `0 < M` comes free. These are the families' caps on sizes, bounds and
  parameters, listed under "Every operation's residuals" above (for instance at most `2^20` terms in a sum
  or a row, inputs at most `2^15` for attention and `2^20` for the row operations, an `eps` between
  `2^-126` and `2^20`, `abs(p0) ≤ 2^10` for `powf`), and one condition that is not a cap: `0 ≤ G` (the
  walk's bound `Gat`) at a `matmul_batched` node whose output has no coordinate. That node's operands'
  gradients are sums of no terms but still carry the GEMM clause's underflow term, so its residual is
  false for a negative `G`; removing the condition needs `Gat ≥ 0` over Compose's recursion. The
  families' other conditions that are not caps come from the node's own clause: a cross-entropy's labels
  (`ops::cross_entropy`'s `ensures`, `ce_labels`), and the signs `0 ≤ B` and `0 ≤ G` of the two products
  and `0 ≤ G` of `gather` (`sign_of_within` where the node has an operand or output coordinate, the
  residual at the bound 0 where it has none). The caps apply at the widened ranges and at `Gat`, which
  every node passes on to its inputs multiplied by its `JB` (a broadcast's includes its row count, a
  matmul's is `(M + N) (B + m)`), and that is where the shipped models' graphs fail them ("What the
  composed bound says, and what it does not").
- **Room for the accumulations** (`room`): every size an accumulation adds (`Sat`) is at most `2^125`.
- **Through the curve's type**: every node's domain conditions at every `t` (`C.dom`: a divisor not 0, a
  logarithm's argument positive, a LayerNorm row's variance plus `eps` positive, labels and indices in
  range, a `permute4`'s entries a permutation, the shape facts its formula uses) and its kinks avoided at
  `t0` (`C.sm`: ReLU, `abs` and clamp). The ranges imply both at the exact point (`PerturbSem.dom`,
  `.sm`).
- **For `graph_float_chain_concrete`**: `needs_below` and `leaves_below` (from `Graph`'s invariant), the
  parameters' curves differentiable at `t0` with velocities `w`, the inputs constant, and every node with
  inputs its formula at every `t`.

No shape fact is a hypothesis: every one is read off the nodes' own clauses. No operation or case is left
out: every `Op` variant has its semantics, its perturbation data and both residuals.

#### The bound for a small graph

Nothing in the build evaluates `gamma_c` for a given model: it is a recursion the theorem names, not a
number the build prints. Its definitions can be read by hand, though. Take the smallest graph with a
parameter: `w` (node 0, a parameter of `n` coordinates), `s = g.square(w)` (node 1, `Op.Unary` with
`UnOp.Square`) and the loss `L = g.sum_all(s)` (node 2). Write `u = 2^-24`, `η = 2^-150` and
`α(S) = 4 u S + 4 η`; let `B1` bound the `|w_i|` and `M1 > 0` be node 1's margin (`x * x` has no domain
and no kink, and its input is a parameter, so `Din 1 = 0` and the margin conditions ask only `0 < M1`).

- Node 2 (`sum_all`: `JB = 1`, `LJ = 0`, `kappa'_sum_all = u G + η`) is reached with `gb = 1`, `eb = 0`.
  Its local gradient's error is `Eh2 = u + η`, its size `Hh2 = 1 + Eh2`, and node 1 receives `gb1 = 1` and
  `eb1 = Eh2 + α(Hh2)`, about `5 u`.
- Node 1 (`x * x`: `JB = 2 (B1 + M1)`, `LJ = 2`, and `kappa'_unary` with the derivative's bound `2 B1 + E`
  and error `E = (2^-52 + u + 2^-52 u) 2 B1 + η`, about `2 u B1`) has `Eh1 = 2 (B1 + M1) eb1 + u (1 + eb1)
  (2 B1 + E) + η + (1 + eb1) E`, about `(14 B1 + 10 M1) u`, and hands `w` the bounds `gb0 = 2 (B1 + M1)`
  and `eb0 = Eh1 + α(2 (B1 + M1) + Eh1)`.
- Node 0 is a parameter, so its gradient is kept: `gamma_c` of `w` is `eb0`, about `(22 B1 + 18 M1) 2^-24`
  to first order in `u`.

The margin `M1` can be as small as one likes, so every coordinate of the f32 gradient of `Σ w_i²` is
within about `22 B1 2^-24` of `2 w_i`: eleven units of `2^-24` of the largest coordinate `2 B1`. The
conditions the theorem asks here are `B1² ≤ 2^127` (node 1 forward), `n ≤ 2^20` and `B2 + Din 2 ≤ 2^50`
with `B2 ≥ B1²` (node 2 forward), `B1 ≤ 2^100` and the gradient's room `(1 + eb1) (2 B1 + E) ≤ 2^120`
(node 1 backward), the margin `M2 ≥ 2 (u B1² + η)` of node 2, and the room `2^125` for the accumulations:
for up to `2^20` coordinates with `|w_i| ≤ 2^24` they all hold. This graph is small and smooth, so it
meets every hypothesis. The bound charges every clause its worst case; for this graph the kernels in fact
return `2 w_i` exactly (doubling is exact, and both accumulations land in empty gradients), so it is an
upper bound, not an estimate.

#### What the composed bound says, and what it does not

This is a proved, explicit, composable worst-case error bound under range hypotheses, the first
end-to-end rounding bound for the graph, and it is logically non-vacuous: small smooth graphs meet every
hypothesis (the example above; batch-1 logistic regression). Like every worst-case bound of its kind it
grows exponentially with depth, for three reasons. Its residuals are a priori worst-case bounds
(`mm_kappa = (K + 1) 2^-23 K B² + ...`, LayerNorm's `K³` terms). Every node has one `JB` and one `LJ` for
all its inputs, so a broadcast's row count and a matmul's fan-in multiply the walk's gradient bound `Gat`
at every layer. And every margin must be at least twice the forward error below it. So it is informative
only for small graphs: evaluated by hand as above, `gamma_c` is about 4.8 for batch-1 logistic regression,
whose gradients are at most 1. For a 784-256-10 ReLU MLP at
batch 1 it is about 10^7 (W2) and 2·10^10 (W1) with every bound at 8 (a point the margins in fact
exclude), and about 4·10^4 and 10^7 at the tightest bounds the data allow, against gradients of about 1.

Its hypotheses are out of reach for the shipped examples: for mnist_mlp, mnist_flow and tiny_shakespeare
they fail by orders of magnitude for any realistic weights. In mnist_mlp the ReLU margins would exclude every
first-layer pre-activation within about 0.3 of 0, and `Gat` exceeds the matmul cap `2^40`. In mnist_flow
and tiny_shakespeare LayerNorm's forward residual puts GLU's input bound far above 64, and `Gat` exceeds
LayerNorm's `2^20` and attention's `2^15` caps. It covers the CPU path only: `backward` ensures
`FloatBoundConcrete` on every device, but `dev ≡ Cpu` is a hypothesis, so on CUDA, where every published
run is made, the clause holds vacuously.

What the shipped models rest on is the proved per-kernel clauses and the chain rule over the reals; the
composed bound adds no guarantee about their f32 gradients.

#### Run time

Nothing changed at run time but these. The loop bodies that carry a clause became helpers with the same
operations in the same order (among them `adam_step`, `row_loss`, `glu_elem`, `glu_elem_bwd`,
`softmax_row`, `softmax_causal_row`, `softmax_row_bwd`, `layernorm_row`, `layernorm_row_bwd`, `gemm_row`,
`scale_in_place`, `reduce_row`, `row_max`, `row_sumsq`, `scatter_add_row`, `modulate_bwd_row`,
`attention_row`, `attention_row_bwd` with `row_dot` and `axpy_into`), and the optimized build inlines
them; a few loops run over indices instead of an iterator; `softmax_causal` writes its zeros after the
prefix instead of while it sums it, `reduce_cols_sum` fills with the crate's `fill`, and `reduce_mid_sum`
calls `reduce_cols_sum` on each outer block, the same float operations in the same order. Every node keeps
a copy of its shape, and `push` checks the new node's sizes (`check_sizes`, a few integer products per
node, which can fail only for an input whose value `backward` has freed). The `return`s that give `match`
arms their own goals compile to the same code. The CUDA kernels, launches and allocations are untouched.
The gradient checks, the parity test and short runs of the examples pass.

## What is not proved yet, and how it is covered instead

- **The CUDA kernels and cuBLAS.** They are C, outside Rattle's logic; their types are the verdict's
  axioms and the parity test is their check. The final theorem is about the CPU path. `backward` ensures
  `FloatBoundConcrete` on every device, but `dev ≡ Cpu` is one of its hypotheses, so on CUDA, where every
  published run is made (mnist_flow's GEMMs in TF32), it holds vacuously. The GPU computes the same
  operations, which the parity test compares with the CPU's.
- **What the final theorem assumes.** It holds under the hypotheses listed in "The hypotheses of the final
  theorem", and some of them are facts about a given model that nothing in the build establishes:
  - *the ranges with their margins*: whoever applies the theorem supplies `B m` and `M m` for every node,
    with `Din + Din ≤ M`; nothing computes them from a model's data, and nothing evaluates `gamma_c` for a
    given model (the worked example above is by hand);
  - *the run-time facts about the leaves that no clause states*: every leaf's value on the CPU, and the
    leaves' lists (the parameters and the nodes without inputs) finite and of their shapes' sizes. The
    clauses carry finiteness and the sizes to every other node;
  - *LayerNorm's `eps`*: the theorem covers a LayerNorm only for a normal `eps` between `2^-126` and
    `2^20` (`EpsHyp`); for `eps ≤ 0` nothing is in range, and a subnormal `eps` fails its forward
    condition;
  - *`powf`'s derivative where its exponent rounds*: the composed bound uses the general part of its
    clause, `(4 + 301 |p0 - 1|) 2^-24` relatively (at most `2^-5` for `|p0| ≤ 2^10`), which is the
    kernel's own error from rounding `p0 - 1.0`, not a gap in the proof; where the exponent is exact
    (every whole `p0`, every `p0` from 1/2 up) the clause gives a part in `2^22`, which the family's
    constant does not use;
  - *the caps* on sizes, bounds and parameters, at the widened ranges and the walk's bound `Gat`.
- **The f32 gradients of the shipped models.** The composed bound is proved and non-vacuous, but like
  every worst-case rounding bound it grows exponentially with depth: it is informative only for small
  graphs (`gamma_c` about 4.8 for batch-1 logistic regression, whose gradients are at most 1), its
  hypotheses are out of reach for mnist_mlp, mnist_flow and tiny_shakespeare for any realistic weights,
  and it covers the CPU path only, where no published run is made. What the shipped models rest on is the
  proved per-kernel clauses and the chain rule over the reals. "What the composed bound says, and what it
  does not" gives the numbers and the reasons.
- **`permute4`'s index bound.** It stays a run-time check (see "The CPU reference kernels"): a bad call
  aborts and never touches memory.
- **Adam beyond one element.** `adam` has no slice-level clause, and the optimizer's step is outside the
  gradient theorems.
- **The graph's clauses after `set_value` and `adam_update`.** `values_ok` is a property the other methods
  keep, not a type invariant, so the theorem applies to a `backward` that follows the forward pass that
  made the values, as every training step here runs them, not to a graph whose values were changed in
  place since.
- **The kinks.** At a kink the kernel returns a value (0 for ReLU's and `abs`'s derivative at 0, 1 for
  clamp's at a bound) and nothing is claimed there; the theorems ask the curve to avoid the kinks at `t0`.
- **The floats in practice.** The central finite-difference gradient checks and the CUDA-versus-CPU parity
  test still run on every change, and they are what checks the CUDA path.
- **Dependent tensor types** in the sense of `Tensor<B, T, D>` with dimensions as type-level values.
  Rattle's dependent types live in its contract language, so shapes are tracked by `requires` and
  `ensures`, which gives the same compile-time guarantee for every call the compiler can see, without
  turning every shape into a generic parameter.

## Working on the proofs

- `bazel build //crates/...` is the proof. `bazel run //crates/rt_tensor:rt_tensor.dev` (or
  `//crates/rt_nn:rt_nn.dev`) reports open goals with the facts they may use; copy names from its output,
  never guess them. `-- --only PREFIX` checks the functions whose names start with `PREFIX`, and those
  they use (a prefix that matches no function is an error, but a pass does not list what it checked, so
  test a new clause once with a false conjunct and watch it fail); every spec module is elaborated on
  every run, so `--only graph-impl-Graph-check_sizes` is a cheap check of the rt_nn specs. A function's
  goals are named after it (`cpu-gemm`, `shape-impl-Shape-new`,
  `graph-impl-Graph-backward`), its loops after their variables (`loop-i`, `loop-i-2`,
  `loop-j-then-beta-ne`).
- Where things go, by stage. In `crates/rt_tensor/`: `specs/Lib.antt` (shapes, lists, `cpu_values`,
  `on_cpu`, `AllFinite`) and `specs/Calculus.antt` (the unary kernels' models, and the list of the modules
  of `specs/Calculus/`, in dependency order). `specs/Calculus/` holds, in order of the stages: the
  mathematics over the reals (`Basic`, `Sigmoid`, `Softmax`, `Piecewise`, `Unary`, `Rows`, `LayerNorm`,
  `Attention`, `Curves`, `PowExponent`); the predicates of the kernels' float clauses (`Folds`,
  `Elementwise`, `Reductions`, `LaneSum`, `Gemm`, `Movement`, `SoftmaxFwd`, `SoftmaxGrad`, `LayerNormFwd`,
  `LayerNormBwd`, `Modulate`, `AttentionFwd`, `AttentionBwd`); the chain rule through an arena (`Arena`,
  `Velocity`, `Sums`) and every operation's semantics (`Nodes*.antt`, with the child folders `NodesFlow/`,
  `NodesCausal/` and `NodesPermute/` for what must unfold their constructors); and the composed bound
  (`Perturb*.antt`, `Residual*.antt`, `Compose`, `ComposeStep`, `Accumulate`, `FloatFlow`). `proofs/`
  holds the loop invariants (`Invariants.antt`), the default tactic's lemma list (`Lib.antt`, which also
  registers every proofs module) and the answers to the kernels' and the op layer's goals with their error
  chains over ℚ and ℝ. In `crates/rt_nn/`: `specs/Lib.antt` (the arena's order and flags), `Chain.antt`,
  `Values.antt`, `FloatIface.antt`, `Walk.antt`, `FloatRun.antt`, `FloatPlan.antt`, `Float.antt`,
  `FloatBound.antt`, the families `FloatFwd*.antt` and `FloatBwd*.antt`, `FloatLengths.antt` and
  `FloatFinal.antt`, registered in that order by `pub mod` lines in `specs/Lib.antt`; `proofs/` the
  answers to `graph.rt`'s goals (`Chain`, `Values`, `Grads`, `Sizes`). A spec imports the crate's types
  from `Rattle.NAME.types` (a submodule's as `graph-Op`, its variants as `Op.Binary`), and a clause
  imports a spec name with `ghost { from Rattle.NAME.specs use ... };`.
- A new operation needs, beyond its kernels (`cuda/rtcuda.cu`, `cuda.rt`, `cpu.rt` with its `requires`,
  `#[never_panics]` and a clause on the floats it writes, proved in `proofs/`): its entry point in
  `ops.rt` with the three-part `ensures` (shape, device, the kernel's clause on the CPU values); if it is
  differentiable, an `Op` variant with a forward method, a `local_gradients` arm, a `check_sizes` arm
  with its `size_rule` case, and cases of `inputs_below`, `needs_from` and `needs_from-ext`
  (`rt_nn/specs/Lib.antt`); its `Rel_<fn>`, `OpRel`, `GradRel`, `grad_plan`, `in0`, `in1`, `in_lt` and
  `OpRel-cpu` cases (`Values.antt`) and its `plan_shape` case (`FloatPlan.antt`); a `NodeSem` in a
  `Nodes*.antt` module (follow `unary_sem` in `NodesUnary.antt`: the formulas, the chain rule in
  dot-product form, and the `-ar`, `-inp`, `-n` and `-nin` lemmas) with its cases of `sem_of`,
  `inp_below`, `flags_of`, `leaf_of_ar0`, `size_rule-ext` and `sizes_of_rule` in `Chain.antt`; its
  `PerturbSem` and a `perturb_of` case (`FloatIface.antt`); its residual lemmas (`FwdRes`, `BwdRes`) from
  its kernels' clauses; its `FwdOp`, `FinOp` and `BwdOp` lemmas (`fwd_<op>`, `fin_<op>`, `bwd_<op>`) with
  their conditions and constants in a `FloatFwd*`/`FloatBwd*` module; and its cases of `FwdCond_of`,
  `kappa_of`, `BwdCond_of`, `kappa'_of`, `fwd_of`, `bwd_of` and `fin_of` in `FloatFinal.antt` and of
  `len_of_op` in `FloatLengths.antt`. Then a line in `cuda_matches_cpu` and a gradient check in
  `rt_nn/src/tests.rs`.
- What the default tactic does well: slices and indices of the form `k * S + c` below `K * S`, lengths of
  slices and vectors, equalities between products that need only reassociation, and the lemmas of the
  ruleset; the op layer's clauses, which copy the kernels' clauses onto the tensors' lists, it proves
  alone almost everywhere. What it needs help with: facts that must be produced rather than checked (give
  them as `requires` of a small `#[never_panics]` helper whose `ensures` states them), lengths with two
  representations (state one, derive the other in a helper such as `rows_as_bands`), loops over
  accumulators (an invariant in `Invariants.antt`), and anything about floats.
- Floats: a value's facts come from `RattleFloats` (`val`, `fl`, `IsFinite`, `HasVal`), the IEEE
  operations from `RattleIeee`, the sign and NaN lemmas from `RattleSep.Proofs.Ieee`, and the `exp`/`ln`
  models from `Rattle.core.specs.Numbers.Elementary`. State the hypotheses of a numeric claim as
  implications in the `ensures`, so that the kernel's callers owe nothing. A kernel's clause about a real
  formula is a `Type 0` relation on the f32 result (`Rounds`, `RoundsWithin`, `Nearly`, or an equation on
  `val`), never an equation between reals; an explicit `return` in a `match` arm gives that arm its own
  goal, so a hand proof covers only the arms that need one. A row kernel's clause goes on a per-row helper
  with the same operations in the same order, proved through invariants on the row's loops (the fold so
  far, the elements so far), and the kernel's own clause lifts it through the mutable subslice's facts; a
  kernel whose accumulations cross the rows (attention) carries the state of every window through its
  outer loops.
- Derivatives and the composition: the theorems over the reals import `reals.Analysis` (no build change:
  `reals` is in every crate's logic). Prove a theorem first in a standalone AnTT project: the `antt`
  checker built in the Rattle checkout checks a scratch project that mounts `std`, `native` and `reals`
  (and `RattleFloats`, `RattleIeee`, `RattleIntegers` and `RattleSep` for float lemmas) in seconds,
  against a minute and more for the dev loop; then move the file under `specs/` or `proofs/` and fix its
  imports. The standalone checker cannot mount `Rattle.core.specs` nor see the crate's types (`Op`,
  `Tensor`), so the generic parts (`Arena`, `Compose`, the residual lemmas over an abstract `NodeSem`) are
  written to be checked there, and what dispatches on `Op` only in the dev loop. A plain `pub` definition
  unfolds only in its own module and the modules below it: export the fields a later stage needs as lemmas
  (`-ar`, `-inp`, `-n`, `-nin`, `-fwd`, `-vjp`, `-dom`), add an opener (`binary_open`, `linear_sems`,
  `rows_open`, `causal_open`), or put the lemma in a child module.
  `docs/rattle_notes/11_contracts_and_proofs.md` ("Floats" and "Derivatives, the reals and the chain
  rule") has the details and the pitfalls.
- Never pass a build by weakening a contract, strengthening a `requires` or adding `proved = False`.
  If a goal cannot be closed, the status table above says so.
- The `_o3` binaries are the measured ones. Proving adds proof steps beside the same compile steps and
  links a verdict image; it changes no GPU kernel, launch or allocation.
