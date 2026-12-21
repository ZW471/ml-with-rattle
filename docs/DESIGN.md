# ml-with-rattle: design

A compact machine-learning stack written in [Rattle](https://github.com/anthropics/rattle): a
simplified torch (`rt_tensor`, `rt_nn`), a simplified matplotlib (`rt_plot`), a binary tensor format
with loaders (`rt_data`), a CUDA/cuBLAS shim in C (`cuda/`), and seven examples, the largest a ViT trained
by flow matching to draw MNIST digits (`examples/mnist_flow`).

Rattle compiles only to x86-64 Linux, so everything is built and run on a Linux host with an H100 (see
`scripts/`). The code is written in Rattle's Rust dialect and built with proofs on: every crate and
binary carries the compiler's verdict that it has no undefined behaviour, with the C shim's entry
points as its printed assumptions (`PROVING.md` has the exact claims). The
reference pages are `API_ML.md` and `API_PLOT.md`; this page says why things are the way they are.

## Layout

| Path | Crate | Contents |
|---|---|---|
| `crates/rt_tensor` | `rt_tensor` | `Tensor` (f32, row-major, up to 4 dims), `Device` (`Cpu`, `Cuda`), the op set, CPU kernels (SIMD and threads), CUDA bindings to `cuda/rtcuda.cu`, a PRNG |
| `crates/rt_nn` | `rt_nn` | Reverse-mode autograd (`Graph`, `Var`), layers (`Linear`, `LayerNorm`, `Embedding`, `Attention`, GLU and SiLU MLPs), `Adam`, checkpoints |
| `crates/rt_plot` | `rt_plot` | A raster `Canvas`, `LinePlot` (axes, ticks, log scale, legends, markers), `ImageGrid`, a 5x8 bitmap font, a PNG encoder |
| `crates/rt_data` | `rt_data` | The RTD tensor file format (read and write), MNIST IDX import, `Mnist` and `Shuffler`, an `Args` parser |
| `cuda/` | (C) | `rtcuda.cu`: one stream, a size-class pool, cuBLAS GEMMs, fused kernels, attention, an optional profiler; `shim_test.c` checks the basic entry points against a C reference |
| `tools/mnist_to_rtd`, `tools/text_to_rtd` | binaries | MNIST IDX files, or a text file's characters, to `.rtd` |
| `examples/` | binaries | `mnist_flow`, `mnist_mlp`, `mnist_ae`, `tiny_shakespeare`, `sbm_gnn`, `autograd_demo`, `bench`; `examples.bzl` gives each a dev binary and an `_o3` twin |

## rt_tensor

```
pub enum Device { Cpu, Cuda }
pub struct Shape { dims: [usize; 4], ndim: usize, numel: usize, rows: usize }   // row-major; the counts are an invariant
pub enum Storage { Cpu(Vec<f32>), Cuda(DevBuf) }          // DevBuf: a pool block, or an alias of one
pub struct Tensor { shape: Shape, storage: Storage }
```

Every operation is a function `fn op(args..) -> Tensor` in `ops.rt` that checks shapes, allocates the
output and dispatches to `cpu.rt` or to the shim. The two implementations have one meaning, so the CPU
path (which may be a plain loop) is the reference for the CUDA path and `cuda_matches_cpu` compares
them on random inputs. The op set is what the examples need:

- Elementwise: `add`, `sub`, `mul`, `div` for equal shapes, and the same ops broadcasting a `[cols]`
  vector over rows, a `[rows]` vector over columns, or an `[outer, inner]` tensor over the middle axis
  of `[outer, mid, inner]`; unary ops (`relu`, `silu`, `sigmoid`, `exp`, `log`, `tanh`, `square`,
  `neg`, `scale`, `add_scalar`, `clamp`, ...) each with a derivative kernel; `glu` over the last dim.
- Matmul: `matmul(a, b, trans_a, trans_b)` for 2-d operands and `matmul_batched` for
  `[batch, m, k] x [batch, k, n]` (a 2-d `b` is shared by every batch). CUDA calls `cublasSgemm` and
  `cublasSgemmStridedBatched` (row-major is handled by swapping the operands); the CPU kernel is an
  i-k-j loop with `f32x8` accumulation over the output row and the rows split across threads.
- Reductions: `reduce_rows` (sum, max, mean, sum of squares), `sum_cols`, `sum_mid`, `sum_all` (to the
  host) and `sum_all_dev` (a device scalar, which is what losses use so that no step waits on the host).
- Fused: `softmax_rows(x, scale)` and `softmax_causal` (the causal mask built into the kernel, no mask
  tensor), `layernorm_rows` (returns the normalized rows plus the mean and reciprocal deviation for the
  backward pass), `cross_entropy(logits, labels)` with integer labels, `attention_fwd/bwd` over a fused
  `[batch, tokens, 3 * dim]` projection, `modulate` (adaLN's `x * (1 + scale) + shift` with the
  vectors read at column offsets of one condition matrix), `adam_`, and their backward kernels.
- Layout: `transpose`, `permute4`, `patchify` ([B, C, H, W] -> [B, (H/p)(W/p), C p p]) and
  `unpatchify`, `gather_rows` (embedding lookup), its adjoint `scatter_add_rows_`, and `scatter_add_rows`,
  the segment sum over an index that graph networks take over their edges, whose gradient is a gather.

`Tensor::reshape` copies; `Tensor::alias` gives the same CUDA memory another shape without a copy (the
owner must outlive it), which is what the graph uses for its reshapes.

The shim runs everything on one non-blocking stream, so calls stay ordered and no step is ever
drained by a copy on the legacy stream. Device buffers come from a pool with eight size classes per
power of two (a block is at most 12.5% larger than requested), so an allocation never calls
`cudaMalloc` after warm-up. Attention is `H` strided batched GEMMs per step straight on the
`[B, T, 3D]` layout (leading dimension `3D`, head offset `h * D / H`), which is why no permute or
copy appears anywhere in the attention path. Column sums (every bias and LayerNorm gradient) use a
two-stage reduction over 32 x 8 thread blocks: the first version of that kernel, one thread per column
looping over all rows, took 70% of the GPU time of a GPT step. `RTC_PROFILE=1` records an event per
launch and `cuda_profile_report()` prints the time per entry point, which is how that was found.

## rt_nn: autograd

The graph is an arena, not a web of reference-counted nodes:

```
pub struct Graph { nodes: Vec<Node>, persistent: usize, device: Device }
pub struct Var(usize);                        // an index into nodes; Copy
struct Node { value: Tensor, grad: Option<Tensor>, op: Op, needs_grad: bool, freed: bool }
enum Op { Leaf, Binary { op, a, b }, MatMul { a, b, ta, tb }, Attention { qkv, heads, scale, weights }, .. }
```

- `g.param(name, tensor)` creates a persistent leaf with a unique name; parameters come before any op. Everything a forward
  pass creates is non-persistent, and `g.reset()` truncates back to the parameters.
- Each forward op appends a node that records its inputs and whatever the backward pass needs (the
  softmax output, LayerNorm's statistics, attention's weights, cross-entropy's probabilities).
- `g.backward(loss)` seeds `d loss = 1` and walks the nodes from last to first, so a node's gradient is
  complete before it is propagated. Gradients that pass straight through (reshapes, additions) are
  moved, not copied; the others accumulate with `axpy`. Once a node has propagated its gradient, its
  value is dropped (parameters, inputs and the loss keep theirs), so the peak memory of a step is close
  to the forward pass's activations rather than activations plus gradients. Read values before
  `backward`; reading a freed node panics with a message.
- `g.reshape` is an alias on CUDA (free); `g.cross_entropy(logits, &labels)`, `g.attention(qkv, heads,
  causal)`, `g.modulate(x, cond, shift_at, scale_at)` and `g.gate(x, cond, gate_at)` are single ops with
  single backward kernels, which keeps the launch count of a transformer step low.

Layers are plain structs of `Var`s with `forward(&self, g: &mut Graph, x: Var) -> Var`: `Linear`,
`LayerNorm` (affine via broadcast ops on top of the fused normalization), `Embedding` (a gather),
`Attention` (one `Linear(dim, 3 dim)`, the attention op, one output `Linear`; `new_causal` for language
models), `GluMlp` and `Mlp`. `Adam` owns `m` and `v` per parameter and applies the fused Adam kernel with
decoupled weight decay and bias correction; 1-d parameters get no weight decay. `checkpoint::save` and
`load` move every parameter to and from an RTD bundle: one named f32 record per parameter, in creation
order, with its shape, so `load` refuses another architecture with a message. `load` also reads the older
flat file of all values, and `scripts/torch/export_weights.py` fills a bundle from a PyTorch `state_dict`.

## The model: a ViT with adaLN-Zero conditioning, trained by flow matching

- Input: an MNIST image scaled to [-1, 1], as 49 patches of 4x4 pixels (1 x 28 x 28, patch 4).
- Tokens: `Linear(16 -> D)` plus a learned positional embedding [49, D].
- Conditioning vector `c = SiLU(MLP(sinusoidal(t)) + Embedding(y))`, where `y` is the digit or the
  null class 10 (dropped with probability 0.1 during training for classifier-free guidance).
- Each of the `L` blocks: one zero-initialized `Linear(D -> 6D)` from `c` gives shift, scale and gate
  for the attention and the MLP branch (adaLN-Zero, as in DiT), so every block starts as the identity:
  `x += gate1 * Attn(LN(x) * (1 + scale1) + shift1)`; `x += gate2 * GluMlp(LN(x) * (1 + scale2) + shift2)`.
- Output: a final LayerNorm with shift and scale from `Linear(D -> 2D)`, `Linear(D -> 16)`,
  unpatchify to the velocity field.
- Flow matching: `x_t = (1 - t) x0 + t x1` with `x0 ~ N(0, I)`, `t ~ U(0, 1)`, target `v = x1 - x0`,
  loss `mean((model(x_t, t, y) - v)^2)`.
- Sampling: Euler integration of `dx/dt = v` from `t = 0` to `1` in `N` steps with guidance
  `v = v_null + w (v_y - v_null)`.

Defaults: D = 192, L = 6, 4 heads, GLU hidden 2D, batch 256, 30 epochs.

| | |
|---|---|
| Parameters | 3,710,032 (the PyTorch twin, `scripts/torch_reference.py`, has the same count) |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.95), weight decay 0.01, 5% warmup, cosine decay |
| Throughput (one idle H100) | about 77 steps/s at batch 256, 19,600 images/s in fp32; 110 steps/s, 28,000 images/s with TF32, the default |
| Time for 30 epochs | 92 s in fp32 (PyTorch eager 88 s, `torch.compile` 68 s); 64 s with TF32 (PyTorch with TF32: 75 s and 51 s) |
| Final loss | 0.158 (PyTorch: 0.162) |

The program writes a sample grid per epoch, `trajectory.png` (the Euler integration of five digits, one
snapshot every tenth of the way), `hero.png` (samples, trajectory and loss curve composed on one canvas
with `Canvas::blit`), and the parameters as an RTD bundle (`rt_nn::checkpoint`), which `--load` restores.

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
for the 10000 test images. `Mnist::load(dir, "train")` reads a split, `Mnist::batch` gives f32 images
scaled to [-1, 1] with their labels, and `Shuffler` hands out a permutation in batches, epoch by epoch.
`tools/text_to_rtd` stores a text's characters as `[n] i32` tokens plus a `vocab.rtd` for the GPT.

An RTD bundle (`rt_data::Bundle`) puts several named tensors in one file: the magic `RTDB`, a record
count, then per record its name, its size and one RTD tensor. It is the checkpoint format, the
equivalent of a saved `state_dict`, and `scripts/torch/rtd.py` reads and writes both formats from NumPy
so weights move between PyTorch and Rattle in either direction.

## rt_plot

A `Canvas` of RGB bytes with `fill`, `line` (Bresenham), `rect`, `text` (a 5x8 bitmap font of ASCII
32..126, any integer scale), `blit` (one canvas onto another), and two figure builders:

- `LinePlot`: a builder with a title, axis labels, nice tick values, an optional log y axis, series
  with colors and legend labels, and scatter markers; `render()` gives the canvas.
- `ImageGrid`: grayscale thumbnails on a grid with an optional label under each.

`Canvas::save` writes 8-bit RGB PNG files: IHDR, one IDAT holding a zlib stream of stored
(uncompressed) deflate blocks with an Adler-32 trailer, IEND, each chunk with a CRC-32. The files are
large (3 bytes per pixel); the ones in `docs/images` were recompressed afterwards.

## The other examples

`examples/mnist_mlp` (a classifier with cross-entropy), `examples/mnist_ae` (an autoencoder with a 2-d
latent, scatter and manifold plots), `examples/tiny_shakespeare` (a character-level GPT with causal
attention), `examples/sbm_gnn` (a graph network over a planted-partition graph, its message passing a
gather and a `scatter_add`), `examples/autograd_demo` (a hand-built graph checked against finite differences, CPU
against CUDA) and `examples/bench` (CPU versus CUDA timings) share `examples/examples.bzl`. Every
program prints one `summary ...` line that `scripts/compare_tables.py` turns into the README's
comparison tables; `scripts/torch/` holds the PyTorch twins, written with the same models, schedules
and measurement points (and a `--compile` flag).

## Testing

- `cuda/shim_test.c` checks the basic shim functions against a C reference.
- `rt_tensor` tests compare every CUDA op with the CPU op on random inputs (including the fused
  attention, cross-entropy, causal softmax and modulation), and check the CPU ops against naive
  formulas.
- `rt_nn` tests check every op's backward against central finite differences on the CPU, compare the
  fused ops with the same computation spelled out with basic ops, fit a linear map with Adam, and
  round-trip a checkpoint.
- `rt_plot` and `rt_data` tests check the PNG CRCs and an RTD round trip.

## Limitations and next steps

PNG files are written with stored (uncompressed) deflate blocks. The CPU matmul is an order of magnitude
slower than MKL (no cache blocking), the CPU attention is a plain loop, and the CPU path spawns threads
per matmul instead of keeping a pool. On the GPU the transformers are level with eager PyTorch in fp32 (the GPT
5% faster, the ViT 4% slower) and 13 to 36% behind `torch.compile`; the obvious next steps are a `compile` of the training step that records
one step's launches into a CUDA graph and replays it (the shim already runs everything on one stream),
the bias folded into the GEMM epilogue, one batched GEMM over all heads instead of one per head, and a
multi-tensor Adam. Everything is proved memory-safe, the CPU kernels carry contracts and are proved in
bounds (all but `permute4`), and the arena's discipline is a type invariant (`PROVING.md`); of the float
numerics, two clauses are proved (one Adam element is finite on bounded inputs, one cross-entropy row is
not NaN), and every CPU kernel of the forward and the backward pass is proved to compute its real formula
to within a stated rounding error. Over the reals, every backward formula is proved to be a derivative, and
`backward` is proved to compute the gradient of the loss, for every operation of the graph; on the CPU its
f32 gradients are proved to be within an explicit worst-case bound of that gradient, under the hypotheses
`PROVING.md` lists. Only small, shallow, unbatched graphs can meet those hypotheses, and the bound is far
from tight even there: it says nothing about the examples here, whose hypotheses fail by orders of
magnitude, nor about CUDA, where it holds vacuously.
