<h1 align="center">ml-with-rattle</h1>

<p align="center">
  <b>A tiny torch, a tiny matplotlib, and a ViT flow-matching model that draws MNIST digits,<br>
  all written in <a href="https://github.com/anthropics/rattle">Rattle</a>, Anthropic's Rust-like verified-systems language.</b>
</p>

<p align="center">
  <img alt="language: Rattle" src="https://img.shields.io/badge/language-Rattle-7b3fe4">
  <img alt="GPU: CUDA 12 via a C shim" src="https://img.shields.io/badge/GPU-CUDA%2012%20%2B%20cuBLAS-76b900">
  <img alt="tests: 4 suites passing" src="https://img.shields.io/badge/tests-4%20suites%20passing-brightgreen">
  <img alt="proofs: off" src="https://img.shields.io/badge/proofs-off%20(Rust%20dialect)-lightgrey">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-blue">
</p>

<p align="center">
  <img src="docs/images/samples.png" width="46%" alt="Ten generated digits per class">
  &nbsp;&nbsp;
  <img src="docs/images/loss.png" width="50%" alt="Training loss">
</p>

<p align="center"><i>Left: ten generated digits per class after 30 epochs (50 Euler steps, guidance 2.5).
Right: the flow-matching loss, plotted by the library's own plotting crate and written by its own PNG encoder.</i></p>

---

## Why

Rattle is a new language with Rust's syntax, a dependent type theory for contracts, and a verified
backend. It has no machine-learning ecosystem at all: no tensors, no autograd, no plotting, no CUDA
bindings. This repository builds the whole stack from scratch, compactly, and uses it to train a
diffusion-style generative model on a GPU. Everything here, from the SIMD matmul to the bitmap font
that labels the plots, is Rattle code, except for a 700-line CUDA/cuBLAS shim in C.

## Highlights

- **`rt_tensor`, a simplified torch core.** f32 tensors of up to four dimensions on the CPU or a CUDA
  device, with one op set and one meaning on both: elementwise ops and broadcasts, GEMM and batched
  GEMM, reductions, fused softmax and LayerNorm, layout ops (permute, patchify, gather), a fused Adam
  step. CPU kernels use 8-lane SIMD and fork-join threads; CUDA kernels run through cuBLAS and a small
  set of fused kernels behind a C FFI with a caching device allocator.
- **`rt_nn`, autograd without reference counting.** The graph is an arena: parameters are the first
  nodes, every op appends one, `backward` walks them in reverse, `reset` truncates. Layers are plain
  structs of handles: `Linear`, `LayerNorm`, `Embedding`, multi-head `Attention`, GLU and SiLU MLPs,
  plus AdamW with a cosine schedule. Every op's gradient is checked against finite differences.
- **`rt_plot`, a simplified matplotlib.** A raster canvas, a 5x8 bitmap font, line plots with nice
  ticks, log axes and legends, image grids with labels, and a dependency-free PNG encoder.
- **`rt_data` and the RTD format.** A 16-byte-header binary tensor format, an MNIST IDX importer and a
  shuffling batcher. MNIST converts in 0.14 s.
- **The demo.** A ViT with adaLN-Zero conditioning on class and time (as in DiT), trained by flow
  matching, sampled with Euler steps and classifier-free guidance. 3.7M parameters, 30 epochs in
  325 s on one shared H100, a final loss within 2% of a PyTorch re-implementation of the same model.

## What's in the box

| Path | Crate | Contents |
|---|---|---|
| `crates/rt_tensor` | `rt_tensor` | `Tensor`, `Shape`, `Device`, the op set, CPU kernels (`cpu.rs`), CUDA bindings (`cuda.rt`), a PRNG |
| `crates/rt_nn` | `rt_nn` | `Graph`/`Var` autograd, layers, `Adam`, `cosine_schedule` |
| `crates/rt_plot` | `rt_plot` | `Canvas`, `LinePlot`, `ImageGrid`, PNG encoding |
| `crates/rt_data` | `rt_data` | `Rtd` read/write, IDX import, `Mnist`, `Shuffler` |
| `cuda/` | C | `rtcuda.cu` (the shim), `rtcuda.h`, `shim_test.c` (80 checks against a C reference), `build.sh` |
| `tools/mnist_to_rtd` | binary | Converts the four MNIST IDX files to RTD |
| `examples/mnist_flow` | binary | The model (`model.rs`), training, sampling and plotting (`main.rs`) |
| `docs/DESIGN.md` | | Architecture notes |
| `docs/rattle_notes/` | | Ten reference notes on writing Rattle in its Rust dialect, distilled from the compiler and library sources |

```mermaid
flowchart LR
    subgraph data[rt_data]
        idx[MNIST IDX] --> rtd[(RTD files)] --> batch[Shuffler / Batch]
    end
    subgraph tensor[rt_tensor]
        ops[ops: matmul, softmax, layernorm, ...] --> cpu[CPU kernels<br/>f32x8 SIMD + threads]
        ops --> cuda[cuda.rt FFI] --> shim[rtcuda.cu<br/>cuBLAS + fused kernels]
    end
    subgraph nn[rt_nn]
        graph[Graph arena autograd] --> layers[Linear, LayerNorm, Attention, GLU MLP] --> adam[AdamW]
    end
    subgraph plot[rt_plot]
        canvas[Canvas + font] --> png[PNG encoder]
    end
    batch --> demo[mnist_flow: ViT + flow matching]
    nn --> demo
    tensor --> nn
    demo --> plot
```

## Quick start

Rattle compiles only to x86-64 Linux, so you need a Linux machine with an NVIDIA GPU (the shim is
built for `sm_90`; change `-arch` in `cuda/BUILD.bazel` for other GPUs).

1. Clone [anthropics/rattle](https://github.com/anthropics/rattle) **next to this folder** as
   `../rattle` and bootstrap its compiler (`cd rattle/rattle && ./bootstrap.sh`; a few hours).
   `MODULE.bazel` refers to it as `../rattle/rattle`.
2. Install [Bazelisk](https://bazel.build/install/bazelisk) as `bazel`, rustup with the nightly that
   `rattle/antt/rust-toolchain.toml` pins (the C image is linked by rules_rust), gcc, and CUDA 12.
3. Build, test, convert and train:

```bash
scripts/host_build.sh            # libraries, tools, the dev binary (about a minute)
scripts/host_build.sh test       # the four test suites, each test in its own process
scripts/host_build.sh o3         # the optimized training binary
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert   # -> data/mnist/*.rtd
scripts/host_run.sh train --epochs 30 --batch 256                  # picks the least-loaded GPU
```

`outputs/` then holds `real.png`, `loss.png`, one sample grid per epoch and `samples_final.png`.
Developing from a Mac or another machine: copy `scripts/local.env.example` to `scripts/local.env`,
then `scripts/sync.sh` pushes the tree over ssh and `scripts/fetch_outputs.sh` brings the plots back.

Useful options of `mnist_flow`: `--device cpu|cuda`, `--epochs`, `--batch`, `--lr`, `--dim`, `--depth`,
`--heads`, `--patch`, `--steps` (Euler steps), `--cfg` (guidance), `--limit` (train on a subset),
`--tf32 0|1`, `--seed`.

## The model

An MNIST image is 49 patches of 4x4 pixels. Tokens get a learned positional embedding and pass through
six transformer blocks of width 192 with four heads and a GLU feed-forward. The conditioning vector
`c = SiLU(MLP(sinusoidal(t)) + Embedding(y))` modulates every block through adaLN-Zero: each branch is
`x += gate * Branch(LN(x) * (1 + scale) + shift)` with `shift, scale, gate` linear in `c` and
initialized to zero, so every block starts as the identity. Labels are dropped 10% of the time for
classifier-free guidance.

Training uses flow matching: `x_t = (1 - t) x0 + t x1` with Gaussian `x0`, uniform `t`, and the
velocity target `x1 - x0`; sampling integrates `dx/dt = v` from `t = 0` to `1` in 50 Euler steps with
`v = v_null + w (v_y - v_null)`.

| | |
|---|---|
| Parameters | 3,747,088 |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.95), weight decay 0.01, 5% warmup, cosine decay |
| Throughput (one shared H100) | about 22 steps/s at batch 256, 5,700 images/s |
| Time for 30 epochs | 325 s |
| Final loss | 0.159 (PyTorch copy of the model, `scripts/torch_reference.py`: 0.162) |

<p align="center">
  <img src="docs/images/samples_epoch_01.png" width="31%" alt="samples after epoch 1">
  <img src="docs/images/samples_epoch_05.png" width="31%" alt="samples after epoch 5">
  <img src="docs/images/samples_no_guidance.png" width="31%" alt="final samples without guidance">
</p>
<p align="center"><i>After one epoch, after five, and the final model sampled without guidance.</i></p>

## A taste of the API

```rust
let mut g = Graph::new(Device::Cuda);
let layer = Linear::new(&mut g, 784, 10, true, &mut rng);      // parameters live in the graph
let mut adam = Adam::new(&g, 1e-3, 0.9, 0.95, 1e-8, 0.01);
for step in 0..steps {
    let x = g.input(Tensor::from_slice(Shape::d2(256, 784), &images, Device::Cuda));
    let y = g.input(Tensor::from_slice(Shape::d2(256, 10), &targets, Device::Cuda));
    let pred = layer.forward(&mut g, x);
    let loss = g.mse(pred, y);
    g.backward(loss);
    adam.step(&mut g, cosine_schedule(step, steps, 100, 1e-3, 0.05));
    g.reset();                                                // drops every activation, keeps the parameters
}
let mut plot = LinePlot::new(900, 500);
plot.set_title("loss").set_log_y(true).add_series(&steps, &losses, Rgb::cycle(0), "train");
plot.render().save("loss.png").unwrap();
```

## Design notes

- **One op set, two devices.** Every operation in `rt_tensor::ops` checks shapes, allocates its result
  and dispatches to `cpu.rs` or to the shim. The CPU kernels are the reference: a test compares every
  CUDA op against them on random inputs.
- **The CUDA shim is boring on purpose.** Device buffers cross the FFI as 64-bit addresses, slices as
  pointer-and-length pairs, errors as return codes. A size-class pool makes per-op allocation free of
  `cudaMalloc`. Row-major GEMM maps onto column-major cuBLAS by swapping operands.
- **Autograd as an arena.** No `Rc<RefCell>` web: nodes are created in topological order, so the
  backward pass is a reverse loop; gradients accumulate with `axpy`; `reset()` frees a whole step's
  activations at once. Parameters are the persistent prefix of the arena.
- **Proofs are off.** The code is written in Rattle's Rust dialect, where overflow and bad indices
  panic instead of being proof obligations. Nothing here is verified; the point was to see how far an
  unverified Rattle program gets on a GPU, and to leave notes for the next person.

## Writing Rattle

`docs/rattle_notes/` has what we learned the hard way, with pointers into the compiler and library
sources: which Rust features exist, how `.rs` files and `#![dialect(Rust)]` behave, the `Simd` API,
`thread::join` over disjoint slices, the Bazel rules and C FFI, and a long list of compile errors and
their fixes. A few things that bit us:

- A `.rs` root makes the whole crate unconfined, so `println!` works anywhere; `extern "C"` blocks go
  in a `.rt` module with `#![dialect(Rust)]`.
- The shim's archive comes after `-lc` on the image's link line, so `atexit` (which glibc keeps in a
  static archive) needs `-Wl,-u,atexit`.
- `foreign_stack` is reserved out of the main thread's 8 MiB stack: asking for 8 MiB traps at startup.
- `std` has no random numbers; `rng.rs` is a xorshift with Box-Muller.

## Limitations and ideas

PNG files are written with stored (uncompressed) deflate blocks. The CPU path spawns threads per
matmul instead of keeping a pool. The six adaLN projections per block could be one GEMM with a
column-slice op. Kernel launches are not batched, so small models are launch-bound. None of the code
is proved; Rattle's contracts and `proved = True` are the obvious next step for the kernels.

## Acknowledgments

Built on [anthropics/rattle](https://github.com/anthropics/rattle) (Apache-2.0). The MNIST data is
Yann LeCun's. Written with the help of Claude Code.

## License

[MIT](LICENSE).
