# Proving ml-with-rattle

This page says what "proved" means for this repository today, what the plan is for proving more, and
what cannot be proved with Rattle as it stands. The rule throughout: the README claims only what
`bazel build` checks, and nothing in this plan changes a kernel, a launch count or a byte of the
optimized binaries, so the measured numbers stay valid.

## What Rattle can prove

Rattle has two layers of guarantees.

1. **A verdict.** A crate or program built with `proved = True` (the default of Rattle's rules) is
   checked by the compiler and the AnTT proof checker to have **no undefined behaviour for any input
   and any thread schedule**: no out-of-bounds write, no use after free, no double free, no data race,
   no uninitialized read. Code in Rattle's Rust dialect (`.rs` files, or `#![dialect(Rust)]`) needs no
   contracts for this: its arithmetic, indexing and casts are checked at run time, so a bad index or an
   overflow aborts the process instead of corrupting memory, and the proof covers the rest. Such a
   verdict says the program is *safe*; it may still panic, loop, or compute the wrong number.
2. **Contracts.** In plain Rattle (a `.rt` file without the dialect attribute) every `+`, `*`, `[i]`,
   `as` and float operator is a proof obligation with no run-time check, and functions carry
   `requires`, `ensures`, `#[never_panics]` and `#[total]` clauses written in AnTT, Rattle's proof
   language. Specifications live in `specs/`, loop invariants and answers to open goals in `proofs/`.
   The default tactic closes most goals; the rest are short lemmas. A clause sees a `u32` as a natural
   number and a `Vec<f32>` as a list; it sees floats as `Float`, which the default tactic does not
   reason about.

A program that calls C, as this one calls cuBLAS and the CUDA kernels, gets a **conditional verdict**:
the imports' declared types and contracts are axioms, printed in full in `NAME.verdict.axioms`, and the
verdict holds if every axiom does. A `safe fn` with no clause is assumed to be safe at any arguments,
to return valid values of its types, and not to exit.

## Where we stand

| Claim | Status | How it is checked |
|---|---|---|
| Every Rattle crate and example is proved free of undefined behaviour | **Done** | `bazel build //...` with `proved = True` everywhere (`crates/*/BUILD.bazel`, `examples/examples.bzl`, `tools/*/BUILD.bazel`); each binary gets `NAME.verdict` |
| The assumptions are explicit | **Done** | `NAME.verdict.axioms` lists the 51 C entry points of `cuda/rtcuda.cu` with their types; nothing else is assumed |
| The tests are proved too | **Done** | `rattle_test` harnesses build with `proved = True` and `axioms = ["rt_tensor"]` |
| Proving does not change the measured performance | **Checked** | The README's numbers come from the unproved O3 binaries. A proved build links a verdict image of its own (0.4% more code, atomics kept atomic since C may start threads); run back to back on one GPU, the proved GPT and MLP binaries time the same within noise, and the CPU-only MLP path runs 3 to 5% slower. No kernel changed |
| Shape rules as compile-time obligations | Planned (tier 1) | see below |
| Index arithmetic of the CPU reference kernels proved in bounds and overflow-free | Planned (tier 2) | |
| The graph's alias and freeing discipline as a type invariant | Planned (tier 3) | |
| Numerics: no NaN out of finite inputs for cross-entropy and Adam | Planned (tier 4), narrow | |
| Gradients proved to be derivatives | **Not feasible** with Rattle's proof system today | see "What is not provable" |

So the claim the README makes is: *every line of Rattle in this repository is proved memory-safe by
the compiler, with the C shim's 51 entry points as the only, printed, assumptions.* PyTorch cannot make
that claim about a line of its C++.

## The plan

The order follows Rattle's own advice for large programs: settle the claim, keep the fast code as it
is, prove the plain version first, keep the mathematics in small lemmas.

### Tier 1: shapes and preconditions (specification layer)

Goal: the shape rules that are run-time asserts today (`matmul` inner dimensions, `attention`'s
`dim % heads == 0`, broadcast ranks, `modulate`'s column windows, `patchify`'s divisibility) become
`requires` clauses on the kernels, and the proofs show that every caller meets them.

- Move `Shape` into a plain-Rattle module with `#[total]` methods and `ensures` clauses: `numel` is the
  product of the dims, `rows * cols == numel`, the constructors' dims are what was passed.
- Give each CPU kernel entry point in `cpu.rs` a `requires` clause on the lengths of its slices
  (`x.len() == rows * cols`, and so on) and `#[never_panics]`.
- `ops.rs` keeps its run-time asserts for the public API (shapes come from data), and the proof shows
  that after the assert the kernel's `requires` holds. This is where "the shape rule is checked once"
  becomes a theorem instead of a convention.
- No kernel changes: only clauses and the module attribute change, so the binaries stay the same.

### Tier 2: the CPU reference kernels, in plain Rattle

Goal: the loops and index arithmetic of `cpu.rs` proved free of out-of-bounds access and overflow,
with loop invariants in `proofs/Invariants.antt`. The CPU kernels define what every CUDA kernel must
compute (the parity test compares them), so proving them is proving the semantics the GPU is held to.

- Order: `fill`, `binary` and the broadcasts, `unary`, `reduce_*`, `gather_rows`/`scatter_add_rows`,
  `patchify`/`unpatchify`, `transpose`/`permute4`, `modulate`, `attention_fwd`/`attention_bwd`,
  `softmax`/`layernorm`, then the SIMD `gemm` and the threaded splits (`split_at_mut` plus
  `thread::join` costs few proof lines, per Rattle's notes).
- Floats: plain Rattle asks for a proof that no float operation produces a NaN, which is not true of a
  neural network (a loss can overflow). The float arithmetic therefore stays in `Simd` lanes, which
  have no NaN goals, or in `MaybeNan<f32>`; only the index arithmetic and the loop structure are proved.
- Risk to performance: none for the GPU path (the CUDA kernels are C). For the CPU path a kernel keeps
  its code and gains clauses; if a proof needs the code reshaped, the change is measured with
  `examples/bench` before it lands.

### Tier 3: the autograd arena

Goal: the rules that `AGENTS.md` states in words become a type invariant of `Graph`: a reshape's alias
points at a lower node that is still alive, a value is freed only once its consumers are done,
parameters are the persistent prefix, and `reset` truncates to it. Expressed as a ghost field on
`Graph` with a `Model` (the list of nodes with their shapes, aliases and `freed` flags) and `ensures`
clauses on `param`, `input`, `reshape`, `backward` and `reset`. This is a rewrite of `graph.rs` into
plain Rattle, roughly 650 lines, with the same code paths.

### Tier 4: narrow numeric lemmas

Where Rattle's floating-point library (`RattleIeee`, `rattle/logic/floats`) reaches: `cross_entropy`'s
log-sum-exp returns a finite value for finite inputs (the maximum is subtracted first), `Adam`'s update
is finite when its inputs are (`sqrt(v) + eps > 0`). These are single-function lemmas, proved after the
tiers above, if the library's lemmas suffice.

## What is not provable today, and how it is covered instead

- **Gradients proved to be gradients.** This needs a specification of the derivative of each operation
  over the reals and a proof that the floating-point backward kernel computes it; Rattle's tactics do
  not reason about floats, and no real-analysis library exists for AnTT yet. The backward kernels are
  checked by central finite differences on every op (`crates/rt_nn/src/tests.rs`) and by the
  CUDA-versus-CPU parity test. The README says exactly that.
- **Numerical error bounds** beyond the narrow lemmas above.
- **The CUDA kernels and cuBLAS.** They are C, outside Rattle's logic; their types are the verdict's
  axioms and the parity test is their check.
- **Dependent tensor types** in the sense of `Tensor<B, T, D>` with dimensions as type-level values.
  Rattle's dependent types live in its contract language, so shapes are tracked by `requires` and
  `ensures` (tier 1), which gives the same compile-time guarantee for every call the compiler can see,
  without turning every shape into a generic parameter.

## Working on the proofs

- `bazel build //crates/...` is the proof. `bazel run //crates/rt_tensor:rt_tensor.dev` reports open
  goals with the facts they may use; copy names from its output, never guess them.
- Specifications go in `crates/NAME/specs/`, invariants and answers in `crates/NAME/proofs/`; both are
  AnTT. The first lines of every AnTT file import the prelude's names (see Rattle's skill in
  `skills/rattle/SKILL.md` of the Rattle repository).
- Never pass a build by weakening a contract, strengthening a `requires` or adding `proved = False`.
  If a goal cannot be closed, the status table above says so.
- The `_o3` binaries are the measured ones. Proving adds proof steps beside the same compile steps
  and links a verdict image; it changes no kernel, launch or allocation, and the GPU timings are the
  same within noise (`docs/PROVING.md`, "Where we stand").
