# ml_with_rattle: design

A compact machine-learning stack written in [Rattle](https://github.com/anthropics/rattle), with a
simplified torch (`rt_tensor`, `rt_nn`), a simplified matplotlib (`rt_plot`), a binary tensor
format (`rt_data`), a CUDA shim in C (`cuda/`), and a demo that trains a ViT flow-matching model to
generate MNIST digits conditioned on the digit class (`examples/mnist_flow`).

Rattle compiles only to x86-64 Linux, so everything is built and run on a Linux host with an H100
(see `scripts/`). The Rattle code is written in Rattle's Rust dialect and built with proofs off.

## Layout

| Path | Crate | Contents |
|---|---|---|
| `crates/rt_tensor` | `rt_tensor` | `Tensor` (f32, row-major, up to 4 dims), `Device` (`Cpu`, `Cuda`), CPU kernels (SIMD and threads), CUDA bindings to `cuda/rtcuda.cu`, a PRNG |
| `crates/rt_nn` | `rt_nn` | Reverse-mode autograd (`Graph`, `Var`), layers (`Linear`, `LayerNorm`, attention, GLU MLP), `Adam` |
| `crates/rt_plot` | `rt_plot` | A raster `Canvas`, line plots with axes and tick labels, image grids, a 5x7 bitmap font, a PNG encoder |
| `crates/rt_data` | `rt_data` | The RTD tensor file format (read and write), MNIST IDX import, a shuffling batcher |
| `cuda/` | (C) | `rtcuda.cu`: memory pool, cuBLAS GEMM, fused kernels; `shim_test.c` checks every entry point |
| `tools/mnist_to_rtd` | binary | Converts the four MNIST IDX files to `.rtd` |
| `examples/mnist_flow` | binary | The ViT flow-matching model, training loop, sampling with classifier-free guidance, plots |

## rt_tensor

```
pub enum Device { Cpu, Cuda }
pub struct Shape { dims: [usize; 4], ndim: usize }      // row-major, numel = product
pub enum Storage { Cpu(Vec<f32>), Cuda { ptr: u64, len: usize } }
pub struct Tensor { shape: Shape, storage: Storage }
```

Every operation is a function `fn op(args..) -> Tensor` (out-of-place) with the same semantics on both
devices, so the CPU path is the reference implementation for the CUDA path and tests compare them.
The op set is exactly what the demo needs:

- Layout: `reshape` (free), `transpose_batched` ([b, r, c] -> [b, c, r]), `permute4`, `patchify`
  ([B, C, H, W] -> [B, (H/p)(W/p), C p p]) and `unpatchify`, `gather_rows` (embedding lookup) and
  its adjoint `scatter_add_rows`, `concat_rows`, `slice_rows`.
- Arithmetic: `add`, `sub`, `mul`, `div` with equal shapes, plus broadcasts of a `[cols]` vector over
  rows, a `[rows]` vector over columns, and a `[outer, inner]` tensor over the middle axis of
  `[outer, mid, inner]` (used by adaLN modulation).
- Unary: neg, exp, log, sqrt, rsqrt, square, relu, silu, tanh, sin, cos, scale, add-scalar, pow,
  clamp, abs, sigmoid, reciprocal, each with its derivative; `glu` over the last dim.
- Matmul: `matmul(a, b, trans_a, trans_b)` for 2-d operands and `matmul_batched` for
  `[batch, m, k] x [batch, k, n]` (stride 0 broadcasts a shared operand). CUDA uses cuBLAS
  (`cublasSgemm`, `cublasSgemmStridedBatched`); the CPU kernel is an i-k-j loop with
  `Simd<f32, 16>` accumulation over the output row and rows split across threads.
- Reductions: `sum_rows`, `max_rows`, `mean_rows`, `sumsq_rows`, `sum_cols`, `sum_mid`, `sum_all`.
- Fused: `softmax_rows(x, scale)`, `layernorm_rows(x, eps)` (returns normalized, mean, rstd), and
  their backward kernels; `adam_step`.

CUDA buffers are `u64` device addresses handed to the C shim; the shim keeps a size-class pool so
per-op allocation costs no `cudaMalloc`. The shim's functions return an error code; the Rattle side
checks it and panics with the message from `rtc_last_message`.

## rt_nn: autograd

The graph is an arena, not a web of reference-counted nodes:

```
pub struct Graph { nodes: Vec<Node>, persistent: usize, device: Device }
pub struct Var(usize);                         // an index into nodes; Copy
struct Node { value: Tensor, grad: Option<Tensor>, op: Op, needs_grad: bool }
enum Op { Leaf, Add(Var, Var), MatMul { a: Var, b: Var, ta: bool, tb: bool }, Unary { x: Var, kind, p0, p1 }, .. }
```

- `graph.param(tensor)` creates a persistent leaf (a parameter). Non-persistent nodes are everything a
  forward pass creates; `graph.reset()` truncates back to the parameters and drops their activations.
- Each forward op appends a node that records its inputs and what the backward pass needs (saved
  outputs for softmax and sigmoid, the row statistics for LayerNorm).
- `graph.backward(loss)` seeds `d loss = 1` and walks the nodes from last to first, so every node's
  gradient is complete before it is propagated (nodes are created in topological order).
- Gradients accumulate with `axpy`, so a value used twice gets the sum of both contributions.

Layers are plain structs of `Var`s with a `forward(&self, g: &mut Graph, x: Var) -> Var` method:
`Linear`, `LayerNorm` (affine via broadcast ops on top of the fused normalization),
`Attention` (multi-head, fused softmax), `GluMlp` (`Linear -> GLU -> Linear`), and `Embedding`.
`Adam` owns `m` and `v` tensors per parameter and applies the fused `adam_step` kernel with
decoupled weight decay and bias correction.

## The model: a ViT with adaLN-Zero conditioning, trained by flow matching

- Input: an MNIST image scaled to [-1, 1], as 49 patches of 4x4 pixels (1 x 28 x 28, patch 4).
- Tokens: `Linear(16 -> D)` plus a learned positional embedding [49, D].
- Conditioning vector `c = SiLU(MLP(sinusoidal(t)) + Embedding(y))`, where `y` is the digit or the
  null class 10 (dropped with probability 0.1 during training for classifier-free guidance).
- Each of the `L` blocks: `Linear(D -> 6D)` from `c` gives shift/scale/gate pairs for attention and
  MLP branches, initialized to zero so every block starts as the identity (adaLN-Zero, as in DiT).
  `x += gate1 * Attn(LN(x) * (1 + scale1) + shift1)`; `x += gate2 * GluMlp(LN(x) * (1 + scale2) + shift2)`.
- Output: final LayerNorm with adaLN modulation, `Linear(D -> 16)`, unpatchify to the velocity field.
- Flow matching: `x_t = (1 - t) x0 + t x1` with `x0 ~ N(0, I)`, `t ~ U(0, 1)`, target `v = x1 - x0`,
  loss `mean((model(x_t, t, y) - v)^2)`.
- Sampling: Euler integration of `dx/dt = v` from `t = 0` to `1` in `N` steps with guidance
  `v = v_null + w (v_y - v_null)`.

Defaults: D = 192, L = 6, 4 heads, GLU hidden 2D, batch 256, 30 epochs. A step is a few dozen cuBLAS calls.

| | |
|---|---|
| Parameters | 3,747,088 |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.95), weight decay 0.01, 5% warmup, cosine decay |
| Throughput (one shared H100) | about 22 steps/s at batch 256, 5,800 images/s |
| Time for 30 epochs | about 310 s |
| Final loss | 0.159 (PyTorch copy of the model, `scripts/torch_reference.py`: 0.162) |

The program writes a sample grid per epoch, `trajectory.png` (the Euler integration of five digits, one
snapshot every tenth of the way), `hero.png` (samples, trajectory and loss curve composed on one canvas
with `Canvas::blit`), and the parameters as one RTD tensor (`rt_nn::checkpoint`), which `--load` restores.

## rt_data: the RTD format

A tiny row-major tensor container, little-endian throughout:

```
offset 0   magic  "RTD1"
offset 4   dtype  u8   (0 = u8, 1 = f32, 2 = i32)
offset 5   ndim   u8
offset 6   pad    u16  (zero)
offset 8   dims   ndim x u64
then       data   numel x sizeof(dtype) bytes
```

MNIST becomes `train_images.rtd` ([60000, 28, 28] u8), `train_labels.rtd` ([60000] u8) and the same
for the 10000 test images. `rt_data::Mnist::load(dir)` reads them, and `Batcher` yields shuffled
batches as f32 tensors with the images scaled to [-1, 1].

## rt_plot

A `Canvas` of RGB bytes with `fill`, `line` (Bresenham), `rect`, `text` (a 5x7 bitmap font of ASCII
32..126), and two figure builders:

- `line_plot(xs, ys, title, xlabel, ylabel)`: axes box, nice tick values, tick labels, the series.
- `image_grid(images, rows, cols, labels)`: grayscale thumbnails with an optional label under each.

`save_png` writes 8-bit RGB PNG files: IHDR, one IDAT holding a zlib stream of stored (uncompressed)
deflate blocks with an Adler-32 trailer, IEND, each chunk with a CRC-32.

## The other examples

`examples/mnist_mlp` (classifier with cross-entropy), `examples/mnist_ae` (autoencoder with a 2-d latent,
scatter and manifold plots), `examples/tiny_shakespeare` (character-level GPT with causal attention,
tokens stored as RTD i32 by `tools/text_to_rtd`), `examples/autograd_demo` (a hand-built graph checked
against finite differences) and `examples/bench` (CPU versus CUDA timings) share `examples/examples.bzl`,
which declares a dev binary and an `_o3` twin for each. Every program prints one `summary ...` line that
`scripts/compare_tables.py` turns into the README's comparison tables; `scripts/torch/` holds the
PyTorch twins, written with the same models, schedules and measurement points.

Cross-entropy is composed from existing ops (softmax, clamp, log, multiply by one-hot targets, sum,
scale); the causal mask is an additive `-1e9` upper triangle broadcast over the flattened score rows.

## Testing

- `cuda/shim_test.c` checks every shim function against a C reference, including derivatives by
  finite differences.
- `rt_tensor` tests compare every CUDA op with the CPU op on random inputs.
- `rt_nn` tests check every op's backward against central finite differences on CPU, and train a tiny
  MLP on a toy problem until the loss drops.
- `rt_plot` and `rt_data` tests check the PNG CRCs and an RTD round trip.
