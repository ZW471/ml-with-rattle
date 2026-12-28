# AGENTS.md: how to work in this repository

This file is for coding agents (and people in a hurry). It says what is here, how to build and test it,
and how to extend it without breaking the conventions. Read it before touching the code.

## What this is

A proved machine-learning library built with [Rattle](https://github.com/anthropics/rattle), Anthropic's
Rust-like verified-systems language, written in its Rust dialect with the proofs on: a tiny torch (`rt_tensor`,
`rt_nn`), a tiny matplotlib (`rt_plot`), a binary tensor format and loaders (`rt_data`), a CUDA/cuBLAS
shim in C (`cuda/`), and seven examples that train real models on a GPU. Licensed under Apache 2.0, like Rattle. Everything is small on purpose:
read a crate in one sitting, then change it.

## Map

| Path | What it is | Start reading at |
|---|---|---|
| `crates/rt_tensor/src/lib.rt` | `Tensor` (f32, row-major, up to 4 dims, with a proved invariant on its storage), `Storage::{Cpu, Cuda}`, `Device`, `Indices` | `impl Tensor` |
| `crates/rt_tensor/src/shape.rt` | `Shape`: up to four dimensions with their element and row counts, proved by an invariant and `ensures` clauses | `Shape::new` |
| `crates/rt_tensor/src/ops.rt` | Every tensor operation: shape checks, output allocation, dispatch to CPU or CUDA; each clause states the result's shape, its device and, for the values on the CPU, the kernel's clause | the function list (`grep "pub fn"`) |
| `crates/rt_tensor/src/cpu.rt` | CPU kernels: f32x8 SIMD, fork-join threads, plain reference loops for the fused ops; every kernel has a `requires` clause and is proved never to index out of bounds or overflow (all but `permute4`), and states what it computes on the floats, element by element | `gemm`, `softmax_rows`, `attention_fwd` |
| `crates/rt_tensor/specs/`, `proofs/` | AnTT, by stage. `specs/Lib.antt`: shapes, lists, `cpu_values`, `on_cpu`. `specs/Calculus.antt`: the unary kernels' float models (`ForwardModel`, `DerivModel`, the mixed bound `Nearly`) and the list of the `Calculus/` modules. `specs/Calculus/`: the mathematics over AnTT's reals (`Basic`, `Sigmoid`, `Softmax`, `Piecewise`, `Unary`, `Rows`, `LayerNorm`, `Attention`, `Curves`: every backward formula is a derivative); the predicates of the kernels' float clauses (`Elementwise`, `Folds`, `Reductions`, `Gemm`, `Movement`, `SoftmaxFwd`, `SoftmaxGrad`, `LayerNormFwd`, `LayerNormBwd`, `Modulate`, `AttentionFwd`, `AttentionBwd`); the chain rule through an arena (`Arena`, `Velocity`, `Sums`) and every operation's real semantics (`Nodes*.antt`, with the child folders `NodesFlow/`, `NodesCausal/`, `NodesPermute/` for what must unfold their constructors); the composed float bound (`Perturb*.antt`: each operation's bounds and Lipschitz constants; `Residual*.antt`: each kernel's residual from its clause; `Compose.antt`, `ComposeStep.antt`, `Accumulate.antt`). `proofs/`: the loop invariants (`Invariants.antt`), the default tactic's lemma list (`Lib.antt`) and the hand answers with their error chains over ℚ and ℝ (`Glue`, `Sums`, the `*Err`, `*Math` and `*Real` files; `Ops*.antt` for `ops.rt`). The same layout in `crates/rt_nn` | `specs/Calculus.antt`, `specs/Calculus/Arena.antt` |
| `crates/rt_tensor/src/cuda.rt` | The `extern "C"` declarations of the shim and thin checked wrappers; `DevBuf` (owned or alias) | the `unsafe extern "C"` block |
| `crates/rt_tensor/src/io.rs` | `Tensor::save`/`load` and `to_rtd`/`from_rtd`: one tensor to and from an RTD file | |
| `cuda/rtcuda.cu`, `cuda/rtcuda.h` | The shim: one stream, a size-class pool, cuBLAS GEMMs, fused kernels, attention, an optional profiler | `rtc_attention_fwd`, `k_softmax_rows` |
| `crates/rt_nn/src/graph.rt` | Autograd: an arena `Graph` of nodes, `Var` handles, every forward op, `backward`, `reset`; its invariant (parameters first, inputs before their users, parameters never freed, the `needs_grad` flags as the inputs give them, every node's sizes as its operation gives them) is proved, `backward`'s loop carries the chain rule's invariant, and `backward` ensures the float bound on its gradients (on the CPU, under `ConcreteHyps`: a worst-case bound that the shipped models' graphs cannot meet; `docs/PROVING.md` says what it does not cover) | `enum Op`, `backward`, `local_gradients` |
| `crates/rt_nn/specs/`, `proofs/` | The proofs about a `Graph`: `Chain.antt` (each `Op`'s semantics `sem_of`, `ChainAt`, the chain rule `graph_chain_rule`), `Values.antt` (the graph's float clauses `OpRel`, `GradRel`, `values_ok`), `Walk.antt` (`backward` as a relation, `BackwardRan`), `Float.antt` and `FloatBound.antt` (the composed bound along `backward`'s loop), `FloatIface.antt` and the families `FloatFwd*.antt`, `FloatBwd*.antt` (every operation's residuals, conditions and constants), `FloatLengths.antt` (every node's list of its shape's size, from the leaves'), `FloatFinal.antt` (the final theorem `graph_float_bound_concrete` and its hypotheses `ConcreteHyps`); `proofs/` the answers to `graph.rt`'s goals | `graph_float_bound_concrete`, `graph_chain_rule` |
| `crates/rt_nn/src/layers.rs` | `Linear`, `LayerNorm`, `Embedding`, `Attention`, `GluMlp`, `Mlp`, `argmax_rows` | `Attention::forward` |
| `crates/rt_nn/src/optim.rs`, `checkpoint.rs` | AdamW with cosine schedule; parameters to and from an RTD bundle (one named record per parameter, with its shape; the older flat file still loads) | |
| `crates/rt_plot/src/` | `Canvas` (pixels, lines, text, `blit`), `LinePlot`, `ImageGrid`, the 5x8 font, the PNG encoder | `figure.rs` |
| `crates/rt_data/src/` | The RTD format and `Bundle` (named tensors in one file; `idx.rs` imports MNIST), `Mnist`, `Shuffler`, `Args` | `lib.rs` |
| `examples/*/src/main.rs` | mnist_flow (ViT + flow matching, `model.rs`), mnist_mlp, mnist_ae, tiny_shakespeare (GPT), sbm_gnn (a graph network over a planted-partition graph, with `scatter_add`), autograd_demo, bench | `main` of each |
| `examples/examples.bzl` | `rt_example(name, deps)`: a dev binary plus an `_o3` optimized twin | |
| `scripts/` | `sync.sh` / `host_build.sh` / `host_run.sh` / `fetch_outputs.sh` for a remote Linux host; `torch/` PyTorch twins, `torch/export_weights.py` (a twin's weights to and from a checkpoint) and `torch/rtd.py` (RTD from NumPy); `compare_tables.py` | |
| `scripts/site/` | The GitHub Pages site in `docs/`: `python3 scripts/site/build_site.py` regenerates every page from `README.md` (through `index.tpl.html`), `docs/API_ML.md`, `docs/API_PLOT.md` and `examples/*/README.md`; `validate.py` checks the result | `build_site.py` |
| `docs/API_ML.md`, `docs/API_PLOT.md` | Reference for the ML API and the plotting API | |
| `docs/DESIGN.md` | Why things are built the way they are, the models behind the examples | |
| `docs/rattle_notes/` | What Rattle's Rust dialect does and does not allow, with compile errors and fixes | `README.md` there |

## Build and test

Rattle compiles only on x86-64 Linux. You need the Rattle compiler bootstrapped in a sibling checkout
(`../rattle/rattle`, see `MODULE.bazel`), Bazelisk, the pinned Rust nightly, gcc, and CUDA 12 with an
NVIDIA GPU (`cuda/BUILD.bazel` builds for `sm_90`; change `-arch` for other GPUs).

```bash
bazel build //crates/... //tools/... //examples/...     # everything, about a minute when warm
bazel test //crates/...                                 # four suites, each test in its own process, and the checks' negative control
bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --out outputs/mnist_mlp          # any example
RTC_PROFILE=1 bazel-bin/examples/tiny_shakespeare/tiny_shakespeare_o3 --steps 100 --out /tmp/p   # per-kernel GPU time
```

From another machine, copy `scripts/local.env.example` to `scripts/local.env`, then `scripts/sync.sh`
copies the tree over ssh, `scripts/host_build.sh` builds there and `scripts/fetch_outputs.sh` brings
`outputs/` back. The tests are the contract: `rt_tensor`'s `cuda_matches_cpu` compares every CUDA op
with its CPU version on random inputs, and `rt_nn`'s tests check every gradient against central
differences. Run them before and after any change to an op.

## Conventions

- **Rust dialect, proofs on.** Every file is in Rattle's Rust dialect: plain `.rs` files where no
  contract is needed, and `.rt` files with `#![dialect(Rust)]` where one is (`lib.rt`, `shape.rt`,
  `cpu.rt`, `ops.rt`, `cuda.rt`, `graph.rt`). The dialect keeps every index and integer operation
  checked at run time; a `requires`/`ensures` clause, a `ghost` invariant or `#[never_panics]` is a
  proof obligation on top. Every crate, tool and example builds with `proved = True`: the build is the
  proof, and it fails if a change breaks a contract or the memory safety. Binaries and test harnesses
  above the CUDA crate list `axioms = ["rt_tensor"]` (the C imports' types are the verdict's
  assumptions, printed in `NAME.verdict.axioms`), `cc_deps = []` and `foreign_stack = 2 << 20` (8 MiB
  traps at startup).
  Never pass a build by setting `proved = False`, weakening an `ensures` or strengthening a `requires`.
  `docs/PROVING.md` says exactly what is proved and how to work on the proofs.
- **Contracts, where they go.** A CPU kernel states the lengths of its slices (and any shape rule it
  needs) in a `requires` clause, is `#[never_panics]`, and states in its `ensures` what it computes on
  the floats, element by element: the IEEE operation, a rounding of the real formula, a mixed bound, or a
  fold within a bound of the exact sum (a predicate in `specs/Calculus/`, proved in `proofs/`, with the
  hypotheses as implications so that callers owe nothing; a loop body that needs a clause of its own
  becomes a helper with the same operations in the same order). `ops.rt` keeps the public API's run-time
  asserts, the compiler proves that after them the kernel's contract holds, and each op's `ensures`
  states the result's shape, its device (`on_cpu`) and the kernel's clause on the tensors' CPU values
  (`cpu_values`). A check that answers with a `bool` (`Shape::same`, `rows_in_range`, `window_fits`)
  states an equivalence, `result ≡ true ↔ (...)`: a one-way clause also proves for a body that always
  answers `false`. A loop that walks an accumulator or a SIMD stride needs an invariant in
  `proofs/Invariants.antt`; a loop that slices `&x[k * S..(k + 1) * S]` out of a slice of length
  `K * S` needs nothing. A claim that a formula is a derivative is a theorem over AnTT's reals in
  `specs/Calculus/`; the graph's theorems (the chain rule, the float bound) live in
  `crates/rt_nn/specs/` and read the op layer's clauses through `Values.antt`
  (`docs/rattle_notes/11_contracts_and_proofs.md`, "Floats" and "Derivatives, the reals and the chain
  rule"). `bazel run //crates/rt_tensor:rt_tensor.dev` (or `rt_nn.dev`) lists the open goals with the
  facts they may use.
- **One op set, two devices.** An op lives in a kernel in `cuda/rtcuda.cu` plus its declaration in
  `rtcuda.h`, the declaration and wrapper in `cuda.rt`, a CPU version in `cpu.rt` (with its `requires`
  clause, `#[never_panics]` and a clause on the floats it writes), and the shape-checked entry point in
  `ops.rt` (with its `ensures`: shape, device, the kernel's clause on the CPU values). If it is
  differentiable it also needs an `Op` variant with a forward method, a `local_gradients` arm and a
  `check_sizes` arm with its `size_rule` case; cases of `inputs_below`, `needs_from` and
  `needs_from-ext` (`rt_nn/specs/Lib.antt`), of `Rel_<fn>`, `OpRel`, `GradRel`, `grad_plan`, `in0`,
  `in1`, `in_lt` and `OpRel-cpu` (`Values.antt`) and of `plan_shape` (`FloatPlan.antt`); a `NodeSem` in
  a `Nodes*.antt` module of `rt_tensor/specs/Calculus/` with its cases of `sem_of`, `inp_below`,
  `flags_of`, `leaf_of_ar0`, `size_rule-ext` and `sizes_of_rule` (`rt_nn/specs/Chain.antt`); a
  `PerturbSem` and its `perturb_of` case (`FloatIface.antt`); residual lemmas from its kernels' clauses
  (`specs/Calculus/Residual*.antt`); `FwdOp`, `FinOp` and `BwdOp` lemmas with their conditions and
  constants in a `FloatFwd*`/`FloatBwd*` module; and its cases in `FloatFinal.antt` (`FwdCond_of`,
  `kappa_of`, `BwdCond_of`, `kappa'_of`, `fwd_of`, `bwd_of`, `fin_of`) and of `len_of_op` in
  `FloatLengths.antt`. `docs/PROVING.md` ("Working on the proofs") has the list. Then a line in
  `cuda_matches_cpu` and a gradient check in `rt_nn/src/tests.rs`. The CPU version is the reference and
  may be a plain loop.
- **The graph is an arena.** Parameters first (`g.param`), inputs and ops append nodes, `g.backward`
  walks them in reverse and frees intermediate values as it goes (read what you need before calling
  it; the loss, inputs and parameters stay), `g.reset()` truncates to the parameters. `g.reshape` on
  CUDA is an alias of the same memory, not a copy.
- **Keep launches few and the pipeline unbroken.** No host round trips inside a step: losses are
  device scalars (`sum_all_dev`), cross-entropy takes integer labels and is one op, attention is one op
  over the fused `[batch, tokens, 3 * dim]` projection (strided batched GEMMs per head, nothing
  permuted). Prefer a fused kernel over a chain of elementwise ops when something is hot.
- **Memory.** Device buffers come from the shim's pool (eight size classes per power of two).
  `rtc_bytes_peak()` reports the peak in whole blocks; the examples print it in their `summary` line.
- **Style.** Small, readable functions with doc comments; asserts with messages on every shape rule;
  `0.0f32`-style literals in kernels (untyped floats default to f64); no new dependencies. Read
  `docs/rattle_notes/08_errors_pitfalls.md` when the compiler refuses something that is valid Rust.

## Extending

- **A new layer:** a struct of `Var` handles built with `g.param(&sub(name, "weight"), ...)` in a
  `new(g, name, ...)`, a `forward(&self, g, x) -> Var` made of existing graph ops. See `GluMlp`. No
  autograd code is needed; the names are what checkpoints and the PyTorch converter go by.
- **A new model or example:** a folder under `examples/` with `BUILD.bazel` calling `rt_example` and a
  `main.rs` using `rt_data::Args` for flags; print one `summary example=... device=... seconds=...
  throughput=... unit=... peak_mib=... metric=... value=...` line so `scripts/compare_tables.py` can
  table it, and add a PyTorch twin under `scripts/torch/` with the same model and hyperparameters.
  Give it `--save PATH` and `--load PATH` through `rt_nn::checkpoint` like the others, and list its
  parameters, in creation order, in `scripts/torch/export_weights.py` so the twin's weights convert.
- **A new plot type:** build on `Canvas` (`figure.rs` shows how `LinePlot` lays out axes, ticks and
  legends); write PNGs through `Canvas::save`.
- **A new data format or dataset:** `rt_data` reads and writes RTD (an 8 + 8 x ndim byte header: magic,
  dtype, ndim, then one u64 per dimension), bundles of named RTD tensors (`Bundle`), and converts from
  IDX and text; follow `tools/mnist_to_rtd`.

## Measuring

Every example prints its training wall time, throughput and peak device memory; the PyTorch twins
print the same fields (`--compile` for `torch.compile`). `scripts/compare_tables.py LOG_DIR` turns a
folder of logs into the README tables. Run both sides on the same GPU, back to back, and say so.

## Contributing

Contributions from people and from agents are equally welcome: a kernel, an op, a layer, an example, a
note on Rattle, a fix to these docs. Keep the diff small, keep the tests passing, keep the code
readable, and say in the pull request what you measured.
