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
| The autograd arena keeps its discipline | **Proved** | `Graph` carries an invariant: the parameters are the first `persistent` nodes, every node's inputs are earlier nodes, and no parameter is ever freed. `push` requires that an operation's inputs exist, `reset` is proved to truncate to the parameters, and `backward`'s loops carry the invariant |
| No NaN out of finite inputs for cross-entropy and Adam | **Proved** for one element of Adam and one row of the loss, under stated ranges for Adam | `cpu::adam_step`, one element of Adam: with the inputs in stated ranges (magnitudes up to 2^30, rates in [0, 1], a second moment in [0, 2^60], eps in [2^-30, 2^30]) every intermediate value is finite, so the three results are finite, hence not NaN, and the second moment stays non-negative. `cpu::row_loss`, one row of the cross-entropy: with finite logits and a non-empty row, `ln s + m - picked` is not NaN. Both are hand-written proofs in `crates/rt_tensor/proofs/` from Rattle's IEEE library; nothing else is claimed about floats (see below for what is not) |
| Gradients are derivatives | **Not provable** with Rattle today | see "What is not provable" |
| Proving does not change the measured performance | **Checked** | The GPU path is unchanged. The proved builds link a verdict image of their own; run back to back on one GPU, the proved GPT and MLP binaries time the same within noise, and the CPU-only MLP path runs 3 to 5% slower. The CPU GEMM is unchanged except that its thread-count heuristic uses saturating multiplication |

So the claim the README makes is: *every line of Rattle in this repository is proved memory-safe by the
compiler, with the C shim's 51 entry points as the only, printed, assumptions; the CPU reference kernels,
which define what the GPU must compute, are proved never to index out of bounds or overflow, every shape
rule is a compile-time obligation on every call the compiler sees, the autograd arena's discipline is a
proved invariant, and two numeric facts hold of the reference kernels: an Adam step on inputs in stated
ranges gives finite results, and a row's cross-entropy loss of finite logits is not NaN.*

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
- Floats carry no claims beyond the two clauses under "Numerics" below: the kernels' arithmetic is otherwise
  checked for memory safety only.

### The autograd arena

- `crates/rt_nn/src/graph.rt` (dialect, with contracts). `Graph` has the invariant `persistent ≤ nodes.len()
  × ordered nodes × unfreed_below persistent nodes`: the parameters are a prefix, every node's inputs
  (`specs/Lib.antt`'s `inputs_below`, one case per `Op` variant) are nodes below its own index, and
  none of the first `persistent` nodes has been freed. `push` requires that the operation's inputs
  exist, which each forward method proves from having indexed them; `param` is proved to extend the
  prefix by one; `reset` is proved to leave exactly `persistent` nodes; `backward`, `reset` and
  `zero_grad` carry the invariant through their loops (`proofs/Invariants.antt`); every method that
  changes a node's gradient or value is proved to keep the operation and the freed flag it does not
  touch (`specs/Lib.antt`'s lemmas on `set`, `take` and append).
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
  mean over rows is not covered. No magnitude bounds are proved for the loss, no bound on the error of
  any kernel, nothing about the GPU kernels (C), and nothing about the other kernels' floats. The
  README's row says exactly this.
- **Run time.** Nothing changed at run time: the helpers are the loop bodies, extracted, with the same
  operations in the same order, and the optimized build inlines them; the CUDA kernels, launches and
  allocations are untouched, so the measured GPU numbers stand. The parity test and the gradient checks
  pass, as before.

## What is not provable today, and how it is covered instead

- **Gradients proved to be gradients.** This needs a specification of the derivative of each operation
  over the reals and a proof that the floating-point backward kernel computes it; no real-analysis
  library exists for AnTT yet. The backward kernels are checked by central finite differences on every
  op (`crates/rt_nn/src/tests.rs`) and by the CUDA-versus-CPU parity test. The README says exactly that.
- **Numerical error bounds** beyond the two clauses above. The tools exist (`RattleFloats` has `fl_error`
  and the `Rounds`/`RoundsWithin` relations), but every bound would be a hand-written proof per kernel.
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
- Never pass a build by weakening a contract, strengthening a `requires` or adding `proved = False`.
  If a goal cannot be closed, the status table above says so.
- The `_o3` binaries are the measured ones. Proving adds proof steps beside the same compile steps and
  links a verdict image; it changes no GPU kernel, launch or allocation.
