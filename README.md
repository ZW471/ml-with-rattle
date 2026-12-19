<h1 align="center">ml-with-rattle</h1>

<p align="center">
  <b>A tiny torch and a tiny matplotlib, written in <a href="https://github.com/anthropics/rattle">Rattle</a>,<br>
  Anthropic's Rust-like verified-systems language.</b>
</p>

<p align="center">
  <img alt="language: Rattle" src="https://img.shields.io/badge/language-Rattle-7b3fe4">
  <img alt="GPU: CUDA 12 via a C shim" src="https://img.shields.io/badge/GPU-CUDA%2012%20%2B%20cuBLAS-76b900">
  <img alt="tests: 4 suites passing" src="https://img.shields.io/badge/tests-4%20suites%20passing-brightgreen">
  <img alt="proofs: off" src="https://img.shields.io/badge/proofs-off%20(Rust%20dialect)-lightgrey">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-blue">
</p>

<p align="center">
  <img src="docs/images/hero.png" width="96%" alt="Generated digits, the Euler integration from noise to digit, and the training loss">
</p>

<p align="center"><i>One of the examples, a vision transformer trained by flow matching to draw MNIST digits:
ten samples per class, the Euler integration from noise to digit, and the training curve.
Every pixel of this figure, the plot included, was produced by the code in this repository.</i></p>

---

## Machine learning in Rattle

Rattle is a new language with Rust's syntax, a dependent type theory for contracts, and a verified
backend. It has no machine-learning ecosystem: no tensors, no autograd, no plotting, no CUDA bindings.
This repository builds that stack from scratch, small enough to read in an afternoon, and uses it to
train real models on a GPU. Everything from the SIMD matmul to the bitmap font that labels the plots
is Rattle code, except for a 700-line CUDA/cuBLAS shim in C.

- **`rt_tensor`, a simplified torch core.** f32 tensors of up to four dimensions on the CPU or a CUDA
  device, with one op set and one meaning on both: elementwise ops and broadcasts, GEMM and batched
  GEMM, reductions, fused softmax and LayerNorm, layout ops (permute, patchify, gather), a fused Adam
  step. CPU kernels use 8-lane SIMD and fork-join threads; CUDA kernels run through cuBLAS and a small
  set of fused kernels behind a C FFI with a caching device allocator.
- **`rt_nn`, autograd without reference counting.** The graph is an arena: parameters are the first
  nodes, every op appends one, `backward` walks them in reverse, `reset` truncates. Layers are plain
  structs of handles: `Linear`, `LayerNorm`, `Embedding`, multi-head `Attention`, GLU and SiLU MLPs,
  plus AdamW with a cosine schedule and checkpoints. Every op's gradient is checked against finite
  differences.
- **`rt_plot`, a simplified matplotlib.** A raster canvas, a 5x8 bitmap font, line and scatter plots
  with nice ticks, log axes and legends, image grids with labels, and a dependency-free PNG encoder.
- **`rt_data` and the RTD format.** A 16-byte-header binary tensor format, an MNIST IDX importer, a
  text-to-tokens converter and a shuffling batcher. MNIST converts in 0.14 s.

## What's in the box

| Path | Crate | Contents |
|---|---|---|
| `crates/rt_tensor` | `rt_tensor` | `Tensor`, `Shape`, `Device`, the op set, CPU kernels (`cpu.rs`), CUDA bindings (`cuda.rt`), a PRNG |
| `crates/rt_nn` | `rt_nn` | `Graph`/`Var` autograd, layers, `Adam`, `cosine_schedule`, `checkpoint` |
| `crates/rt_plot` | `rt_plot` | `Canvas`, `LinePlot`, `ImageGrid`, PNG encoding |
| `crates/rt_data` | `rt_data` | `Rtd` read/write, IDX import, `Mnist`, `Shuffler`, an argument parser |
| `cuda/` | C | `rtcuda.cu` (the shim), `rtcuda.h`, `shim_test.c` (80 checks against a C reference), `build.sh` |
| `tools/mnist_to_rtd`, `tools/text_to_rtd` | binaries | Convert the MNIST IDX files, or a text file's characters, to RTD |
| `examples/` | binaries | [Six examples](#examples): the flow-matching ViT, an MLP classifier, a 2-d autoencoder, a character-level GPT, a hand-built autograd check, and a CPU-versus-CUDA benchmark |
| `scripts/torch/` | Python | PyTorch twins of every example, for the [comparison tables](#rattle-versus-pytorch-on-one-h100) |
| `docs/DESIGN.md` | | Architecture notes, including the models used by the examples |
| `docs/rattle_notes/` | | Ten reference notes on writing Rattle in its Rust dialect, distilled from the compiler and library sources |

```mermaid
flowchart LR
    subgraph data[rt_data]
        idx[MNIST IDX / text] --> rtd[(RTD files)] --> batch[Shuffler / Batch]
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
    batch --> ex[examples: ViT flow matching, MLP, autoencoder, GPT, ...]
    nn --> ex
    tensor --> nn
    ex --> plot
```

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

## Examples

Each example is a self-contained program over the four crates, built with the same command and run as
`bazel-bin/examples/NAME/NAME_o3 --out outputs/NAME` (`--device cpu` for the CPU kernels). Each has a
PyTorch twin in `scripts/torch/` with the same model, initialization, batch, steps and optimizer, used
for the [comparison tables](#rattle-versus-pytorch-on-one-h100) below.

| Example | What it does | Outputs |
|---|---|---|
| `mnist_flow` | A ViT (6 blocks, width 192, adaLN-Zero conditioning on class and time, as in DiT) trained by flow matching to generate MNIST digits, sampled with 50 Euler steps and classifier-free guidance; 3.7M parameters, 30 epochs in about 5 minutes on an H100. The figure at the top is its output. Details in [`docs/DESIGN.md`](docs/DESIGN.md#the-model-a-vit-with-adaln-zero-conditioning-trained-by-flow-matching) | `hero.png`, `trajectory.png`, one sample grid per epoch, `loss.png`, `model.rtd` |
| `mnist_mlp` | A 784-512-256-10 ReLU classifier trained with cross-entropy; test accuracy after every epoch | `loss.png`, `accuracy.png` |
| `mnist_ae` | A 784-256-64-**2**-64-256-784 autoencoder; the 2-d latent space of the test set colored by digit, reconstructions, and the decoder's manifold over a grid of latent points | `latent.png`, `reconstructions.png`, `manifold.png`, `loss.png` |
| `tiny_shakespeare` | A character-level GPT (4 blocks, width 192, causal attention, GLU feed-forward) on tiny Shakespeare, with a validation loss and a temperature sample; the text is stored as RTD tokens | `loss.png`, `sample.txt` |
| `autograd_demo` | A graph built by hand from matmul, SiLU, LayerNorm, softmax and MSE; every gradient checked against finite differences, CPU against CUDA, then timed | stdout |
| `bench` | Square matmuls from 256 to 4096, an attention layer's forward and backward pass, and an MLP training step, CPU versus CUDA | `bench.md`, `gemm.png` |

<p align="center">
  <img src="docs/images/samples_epoch_01.png" width="31%" alt="samples after epoch 1">
  <img src="docs/images/samples_epoch_05.png" width="31%" alt="samples after epoch 5">
  <img src="docs/images/samples_no_guidance.png" width="31%" alt="final samples without guidance">
</p>
<p align="center"><i>The flow-matching model after one epoch, after five, and the final model sampled without guidance.</i></p>

<p align="center">
  <img src="docs/images/ae_latent.png" width="42%" alt="2-d latent space of the autoencoder">
  &nbsp;
  <img src="docs/images/ae_manifold.png" width="34%" alt="the decoder over a grid of latent points">
</p>
<p align="center">
  <img src="docs/images/ae_reconstructions.png" width="48%" alt="originals above reconstructions">
  &nbsp;
  <img src="docs/images/mlp_accuracy.png" width="48%" alt="classifier accuracy per epoch">
</p>
<p align="center"><i>The autoencoder's latent space and decoder manifold, its reconstructions (originals above), and the classifier's accuracy.</i></p>

After 3,000 steps the GPT writes things like this (temperature 0.8):

```
CORIOLANUS:
You know thou might me, and wilt thou art,
To sin with my son a little to make
The death of thy son's means patience;
But let us all the own battle days,
And there and here were by the dead,
Not with the town of the beast course o' the happier.

POMPEY:
I have born been willingly to hear it be;
And there yet them, to holds you shall and pay.
```

<p align="center">
  <img src="docs/images/gpt_loss.png" width="48%" alt="GPT loss">
  &nbsp;
  <img src="docs/images/bench_gemm.png" width="48%" alt="matmul throughput">
</p>

## Rattle versus PyTorch on one H100

Every example was run back to back with its PyTorch twin on the same GPU (an H100 80GB shared with other
people's jobs, so treat the timings as roughly reproducible, not exact). Both sides use the same model,
initialization scheme, batch, steps, optimizer and schedule, in plain fp32. The PyTorch twins run in
eager mode: no `torch.compile`, no fused attention kernel. The parameter counts match exactly (for
instance 1,534,464 for the GPT) and so do the final losses. "Peak device memory" is
`torch.cuda.max_memory_allocated()` for PyTorch and the shim's `rtc_bytes_peak()` for Rattle, which
counts whole pool blocks (power-of-two size classes, every intermediate kept until `reset`), so it is
an upper bound on what the tensors need.

| Example | Implementation | Wall time | Throughput | Peak device memory | Result |
|---|---|---|---|---|---|
| ViT flow matching on MNIST, 30 epochs | Rattle | 306.5 s | 5,863 images/s | 6,358 MiB | final loss 0.159 |
| | PyTorch | 102.9 s | 17,471 images/s | 1,510 MiB | final loss 0.162 |
| MLP classifier on MNIST, 10 epochs | Rattle | 1.1 s | 543,974 images/s | 21 MiB | test accuracy 98.14% |
| | PyTorch | 2.2 s | 277,544 images/s | 288 MiB | test accuracy 98.07% |
| 2-d autoencoder on MNIST, 20 epochs | Rattle | 2.4 s | 499,147 images/s | 30 MiB | test MSE 0.155 |
| | PyTorch | 5.4 s | 220,223 images/s | 329 MiB | test MSE 0.153 |
| char-level GPT, 3,000 steps of 64 x 128 tokens | Rattle | 80.5 s | 305,426 tokens/s | 2,384 MiB | validation loss 1.559 |
| | PyTorch | 21.7 s | 1,133,432 tokens/s | 568 MiB | validation loss 1.554 |
| toy graph, 1,000 forward + backward passes | Rattle | 0.15 s | 6,513 iterations/s | under 1 MiB | max gradient error 4.5e-3 |
| | PyTorch | 0.33 s | 3,012 iterations/s | 64 MiB | max gradient error 4.3e-3 |

Wall time is the training loop only (evaluation, sampling and plotting excluded; the toy graph's time is
for the CUDA loop, its CPU loop takes 2.5 us per pass in Rattle and 280 us in PyTorch).

The benchmark program, Rattle on the left and PyTorch on the right. The CPU runs use 32 threads on both
sides; PyTorch's CPU matmul is MKL.

| Benchmark | Rattle CPU | Rattle CUDA | PyTorch CPU | PyTorch CUDA |
|---|---|---|---|---|
| matmul 256 x 256 x 256 | 2.2 ms, 15 GFLOP/s | 0.020 ms, 1,704 GFLOP/s | 0.03 ms, 1,315 GFLOP/s | 0.023 ms, 1,436 GFLOP/s |
| matmul 512 x 512 x 512 | 2.5 ms, 107 GFLOP/s | 0.026 ms, 10,156 GFLOP/s | 0.12 ms, 2,326 GFLOP/s | 0.031 ms, 8,728 GFLOP/s |
| matmul 1024 x 1024 x 1024 | 8.6 ms, 250 GFLOP/s | 0.067 ms, 32,103 GFLOP/s | 0.64 ms, 3,334 GFLOP/s | 0.072 ms, 30,024 GFLOP/s |
| matmul 2048 x 2048 x 2048 | 51.2 ms, 335 GFLOP/s | 0.349 ms, 49,170 GFLOP/s | 4.0 ms, 4,245 GFLOP/s | 0.353 ms, 48,622 GFLOP/s |
| matmul 4096 x 4096 x 4096 | skipped | 2.668 ms, 51,523 GFLOP/s | skipped | 2.674 ms, 51,405 GFLOP/s |
| attention forward + backward, [64, 128, 256], 4 heads | 276.6 ms | 2.82 ms | 7.4 ms | 0.92 ms |
| MLP 784-512-256-10 training step, batch 256 | 16.8 ms | 0.31 ms | 2.1 ms | 0.74 ms |

What the numbers say:

- **The GPU matmuls are identical**, because both call cuBLAS; the CUDA side of Rattle costs nothing on
  the big kernels.
- **Small models run faster in Rattle.** A 0.3 ms MLP step against 0.74 ms, and twice the images per
  second on the classifier and the autoencoder: there is no interpreter, no autograd engine and no
  dispatcher between the program and the kernels, so each step is a tight sequence of launches.
- **Attention-heavy models run about 3 times slower.** Rattle's attention is the textbook five kernels
  plus layout copies; PyTorch's softmax, LayerNorm and batched matmuls are better fused and its
  allocator reuses blocks. The same gap shows on the GPT and the ViT.
- **The CPU kernels are far behind MKL** (335 against 4,245 GFLOP/s at 2048): `cpu.rs` is a 60-line
  SIMD loop without cache blocking. It is a reference implementation, not a BLAS.
- **Rattle uses 3 to 4 times the device memory** on the transformer models: no in-place ops, every
  activation kept for the backward pass, one-hot targets, and pool rounding. The small models use less
  than PyTorch because the pool starts empty and PyTorch's allocator reserves in 2 MiB blocks.

Reproduce with `scripts/compare_tables.py LOG_DIR` over the programs' logs; the PyTorch twins take the
MNIST IDX folder or the text file as their first argument.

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
scripts/host_build.sh            # libraries, tools, the dev binaries (about a minute)
scripts/host_build.sh test       # the four test suites, each test in its own process
scripts/host_build.sh o3         # the optimized binaries
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert   # -> data/mnist/*.rtd
scripts/host_run.sh train --epochs 30 --batch 256                  # mnist_flow on the least-loaded GPU
```

`outputs/` then holds `hero.png`, `trajectory.png`, `loss.png`, one sample grid per epoch and the
trained parameters as `model.rtd` (`--load model.rtd --epochs 0` only samples). The GPT first needs
`bazel-bin/tools/text_to_rtd/text_to_rtd input.txt data/tinyshakespeare`.
Developing from a Mac or another machine: copy `scripts/local.env.example` to `scripts/local.env`,
then `scripts/sync.sh` pushes the tree over ssh and `scripts/fetch_outputs.sh` brings the plots back.

Useful options of `mnist_flow`: `--device cpu|cuda`, `--epochs`, `--batch`, `--lr`, `--dim`, `--depth`,
`--heads`, `--patch`, `--steps` (Euler steps), `--cfg` (guidance), `--limit` (train on a subset),
`--tf32 0|1`, `--seed`, `--save`, `--load`.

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

More in [`docs/DESIGN.md`](docs/DESIGN.md), including the models behind the examples.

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

PNG files are written with stored (uncompressed) deflate blocks. The CPU matmul is an order of
magnitude slower than MKL (no cache blocking), and the CPU path spawns threads per matmul instead of
keeping a pool. Attention is about 3 times slower than PyTorch's on the GPU and transformer training
uses 3 to 4 times the device memory (no in-place ops, no fused attention, power-of-two pool blocks).
The six adaLN projections per block could be one GEMM with a column-slice op. Kernel launches are not
batched, so small models are launch-bound. None of the code is proved; Rattle's contracts and
`proved = True` are the obvious next step for the kernels.

## Acknowledgments

Built on [anthropics/rattle](https://github.com/anthropics/rattle) (Apache-2.0). The MNIST data is
Yann LeCun's. Written with the help of Claude Code.

## License

[MIT](LICENSE).
