# The machine-learning API

Reference for `rt_tensor` (tensors and ops), `rt_nn` (autograd, layers, optimizer, checkpoints) and
`rt_data` (the RTD format and bundles of named tensors, MNIST, batching, arguments). Signatures are copied from the source; when
this page and the source disagree, the source is right. The plotting crate is in
[`API_PLOT.md`](API_PLOT.md). Working programs that use everything below are in `examples/*/src/main.rs`.

## Rules that bite

1. **Parameters come first.** `Graph::param` panics once any op or input has been added. Build every
   layer (and the `Adam` that snapshots them) before the first forward pass.
2. **Read values before `backward`.** `backward` frees every intermediate node's value once its
   gradient has been propagated. Parameters, inputs and the loss keep theirs; anything else read after
   `backward` panics with "node N was freed by backward".
3. **`Graph::reshape` is an alias on CUDA, `Tensor::reshape` is a copy.** The graph's reshape shares
   device memory with its input; `Tensor::alias` does the same outside a graph and requires the
   original to outlive the alias. On the CPU both copy.
4. **Integer labels are `&[i32]`.** `Graph::cross_entropy` and `Embedding::forward` take `&[i32]`;
   the lower-level `ops::cross_entropy` and `ops::gather_rows` take `&Indices`.
5. **`Attention` expects `[batch, tokens, dim]`.** A 2-d input panics. `Linear` accepts any leading
   dimensions.
6. **Call `rt_tensor::cuda_init(0)` before creating a CUDA tensor**, after checking `cuda_available()`.
7. **One graph, one device.** Every tensor pushed into a `Graph` is moved to `g.device`; ops on
   tensors of different devices panic.

## rt_tensor

### Devices and CUDA control

```rust
pub enum Device { Cpu, Cuda }
```

| Function | Meaning |
|---|---|
| `Device::parse(name: &str) -> Option<Device>` | `"cpu"`, or `"cuda"`/`"gpu"`. |
| `cuda_available() -> bool` | Whether a CUDA device is present. |
| `cuda_init(device: i32)` | Selects the device and creates the cuBLAS handle; panics on failure. |
| `cuda_set_tf32(enabled: bool)` | Lets cuBLAS use TF32 tensor cores (about 1e-3 relative error). |
| `cuda_sync()` | Waits for all CUDA work; panics on an asynchronous error. Call before reading wall time. |
| `cuda_profile_report()` | Prints the per-kernel GPU-time profile when `RTC_PROFILE=1`, then starts a new one. |
| `cuda_bytes_in_use() -> usize`, `cuda_bytes_peak() -> usize` | Device memory held by live tensors, now and at the peak (pool blocks). |
| `cpu_threads() -> usize` | Threads the CPU kernels may use. |

### Shapes

`Shape` is row-major with one to four dimensions (`Copy`).

| Function | Meaning |
|---|---|
| `Shape::new(dims: &[usize]) -> Shape` | Panics outside 1..=4 dimensions. |
| `Shape::d1(a)`, `d2(a, b)`, `d3(a, b, c)`, `d4(a, b, c, d)` | Shorthands. |
| `ndim()`, `dim(i)`, `dims() -> &[usize]`, `to_vec() -> Vec<usize>` | Inspection. |
| `numel()` | Product of the dimensions. |
| `cols()` | The last dimension. |
| `rows()` | Product of all but the last dimension. Most ops treat a tensor as `[rows, cols]`. |
| `same(&other) -> bool`, `text() -> String` | Equality of dimensions; `"[2, 3]"`. |

### Tensors

`pub struct Tensor { pub shape: Shape, pub storage: Storage }`, where `Storage` is `Cpu(Vec<f32>)` or a
CUDA buffer. All values are f32. `Clone` makes a deep copy on the same device.

| Function | Meaning |
|---|---|
| `Tensor::zeros(shape, device)`, `Tensor::full(shape, value, device)` | Constant tensors. |
| `Tensor::from_vec(shape, data: Vec<f32>) -> Tensor` | A CPU tensor that takes ownership of `data`. |
| `Tensor::from_slice(shape, data: &[f32], device) -> Tensor` | Copies `data` to `device` (uploads on CUDA). |
| `Tensor::randn(shape, std, rng: &mut Rng, device)` | Normal(0, std), drawn on the CPU and moved. |
| `Tensor::rand_uniform(shape, low, high, rng, device)` | Uniform in [low, high). |
| `device()`, `numel()` | |
| `to_vec(&self) -> Vec<f32>` | The values copied to the host. The usual way to read results. |
| `cpu_data(&self) -> &[f32]`, `cpu_data_mut(&mut self) -> &mut [f32]` | Borrow a CPU tensor's values; panic on CUDA. |
| `dev_ptr(&self) -> u64` | The device address of a CUDA tensor. |
| `to_device(&self, device) -> Tensor` | A copy on `device` (always a copy, even on the same device). |
| `reshape(&self, shape) -> Tensor` | A copy under a new shape of the same size. |
| `alias(&self, shape) -> Tensor` | Same memory under a new shape on CUDA (the original must outlive it); a copy on the CPU. |
| `reshape_(&mut self, shape)` | Changes the shape in place. |
| `fill_(&mut self, value)`, `copy_from(&mut self, other: &Tensor)` | In-place writes; `copy_from` needs equal size and device. |
| `sum(&self) -> f32`, `mean(&self) -> f32` | Reductions to the host. |
| `to_rtd(&self) -> Rtd`, `Tensor::from_rtd(rtd: &Rtd, device) -> Result<Tensor, String>` | To and from an `rt_data::Rtd` record (f32, with the shape; u8 and i32 records convert; more than four dimensions fail). |
| `save(&self, path: &str) -> Result<(), String>`, `Tensor::load(path: &str, device) -> Result<Tensor, String>` | One tensor to and from an RTD file, like `torch.save` and `torch.load`. |

`Indices` holds integer row indices for gathers, scatters and cross-entropy, with a host copy and, on
CUDA, a device copy: `Indices::new(values: Vec<i32>, device)`, `len()`, `values() -> &[i32]`,
`device()`, `dev_ptr()`.

`Rng` (`rt_tensor::Rng`) is a deterministic xorshift64* generator: `Rng::new(seed: u64)`,
`next_u64()`, `uniform() -> f32` in [0, 1), `uniform_range(low, high)`, `below(n: usize) -> usize`,
`normal() -> f32` (Box-Muller), `fill_uniform(&mut [f32], low, high)`,
`fill_normal(&mut [f32], mean, std)`, `shuffle<T>(&mut [T])`.

### The op set (`rt_tensor::ops`)

Every op is out of place (except those ending in `_`), checks shapes and devices, and has the same
meaning on the CPU and on CUDA. "Rows" means all dimensions but the last.

**Elementwise.** `BinOp` is `Add | Sub | Mul | Div`. `UnOp` is `Neg, Exp, Log, Sqrt, Rsqrt, Square,
Relu, Silu, Tanh, Sin, Cos, Scale, AddScalar, Pow, Clamp, Abs, Sigmoid, Recip`; `Scale`, `AddScalar`
and `Pow` read `p0` (`Pow` is `x^p0`), `Clamp` clamps to `[p0, p1]`, the rest ignore both.

| Function | Shapes | Meaning |
|---|---|---|
| `binary(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor` | equal shapes | `a op b` |
| `add`, `sub`, `mul`, `div(a: &Tensor, b: &Tensor) -> Tensor` | equal shapes | shorthands |
| `unary(op: UnOp, x: &Tensor, p0: f32, p1: f32) -> Tensor` | any | `f(x)` |
| `unary_bwd(op: UnOp, dout: &Tensor, x: &Tensor, p0: f32, p1: f32) -> Tensor` | any | `dout * f'(x)` |
| `relu`, `silu`, `exp`, `square(x: &Tensor) -> Tensor` | any | shorthands |
| `scale(x: &Tensor, factor: f32)`, `add_scalar(x: &Tensor, term: f32)` | any | `x * factor`, `x + term` |
| `glu(x: &Tensor) -> Tensor` | `[.., 2c] -> [.., c]` | `x[.., :c] * sigmoid(x[.., c:])` |
| `glu_bwd(dout: &Tensor, x: &Tensor) -> Tensor` | | gradient of `glu` |
| `axpy_(a: f32, x: &Tensor, y: &mut Tensor)` | equal sizes | `y += a * x` in place |

**Broadcasts.**

| Function | Shapes | Meaning |
|---|---|---|
| `binary_bcast_row(op, a, b) -> Tensor` | `a [.., c]`, `b` has `c` values | `a[.., j] op b[j]` (a bias over rows) |
| `binary_bcast_col(op, a, b) -> Tensor` | `b` has one value per row of `a` | `a[r, ..] op b[r]` |
| `binary_bcast_mid(op, a, b) -> Tensor` | `a [o, m, i]`, `b [o, i]` | `a[o, m, i] op b[o, i]` (adaLN modulation) |

**Matrix products** (cuBLAS on CUDA).

| Function | Shapes | Meaning |
|---|---|---|
| `matmul(a, b, trans_a: bool, trans_b: bool) -> Tensor` | 2-d; `op(a) [m, k]`, `op(b) [k, n]` -> `[m, n]` | `trans_a` means `a` is stored as `[k, m]` |
| `matmul_batched(a, b, trans_a, trans_b) -> Tensor` | `a [batch, m, k]`; `b [batch, k, n]` or a shared 2-d `[k, n]` -> `[batch, m, n]` | strided batched GEMM; a 2-d `b` is broadcast with stride 0 |

**Reductions.** `ReduceOp` is `Sum | Max | Mean | SumSq`.

| Function | Shapes | Meaning |
|---|---|---|
| `reduce_rows(op: ReduceOp, x) -> Tensor` | `[.., c] -> [..]` (1-d input gives `[1]`) | reduce the last dimension |
| `sum_rows(x)`, `mean_rows(x)` | same | shorthands; there is no `max_rows`, use `reduce_rows(ReduceOp::Max, x)` |
| `sum_cols(x) -> Tensor` | `[.., c] -> [c]` | sum over every dimension but the last |
| `sum_mid(x) -> Tensor` | `[o, m, i] -> [o, i]` | sum over the middle axis |
| `sum_all(x) -> f32` | any | sum on the host (a device-to-host copy) |

**Softmax and LayerNorm** (fused, over the last dimension).

| Function | Shapes | Meaning |
|---|---|---|
| `softmax_rows(x, scale: f32) -> Tensor` | any | `softmax(x * scale)` per row |
| `softmax_rows_bwd(dout, y, scale) -> Tensor` | | gradient given the output `y` |
| `layernorm_rows(x, eps: f32) -> (Tensor, Tensor, Tensor)` | `x`, then `[rows]`, `[rows]` | normalized rows (no affine), means, reciprocal std devs |
| `layernorm_rows_bwd(dout, x, mean, rstd) -> Tensor` | | gradient for `x` |

**Layout.**

| Function | Shapes | Meaning |
|---|---|---|
| `transpose(x) -> Tensor` | `[r, c] -> [c, r]`, `[b, r, c] -> [b, c, r]` | swap the last two dimensions |
| `permute4(x, perm: [usize; 4]) -> Tensor` | 4-d | output dimension `j` is input dimension `perm[j]` |
| `inverse_perm(perm: [usize; 4]) -> [usize; 4]` | | for backward passes |
| `patchify(img, p: usize) -> Tensor` | `[B, C, H, W] -> [B, (H/p)(W/p), C p p]` | non-overlapping patches |
| `unpatchify(patches, channels, h, w, p) -> Tensor` | the inverse | |

**Gather and scatter.**

| Function | Shapes | Meaning |
|---|---|---|
| `gather_rows(table: &Tensor, idx: &Indices) -> Tensor` | `table [vocab, c]` -> `[len, c]` | `out[i] = table[idx[i]]`; indices are bounds-checked on the host |
| `scatter_add_rows_(dtable: &mut Tensor, dout: &Tensor, idx: &Indices)` | the adjoint | `dtable[idx[i]] += dout[i]` in place |
| `scatter_add_rows(src: &Tensor, idx: &Indices, rows: usize) -> Tensor` | `src [len, c]` -> `[rows, c]` | `out[idx[i]] += src[i]` into zeros: the segment sum over an index (torch_scatter's `scatter(src, index, dim=0, reduce="sum", dim_size=rows)`); rows no index names stay zero; indices are bounds-checked on the host |

**Fused ops.**

| Function | Shapes | Meaning |
|---|---|---|
| `cross_entropy(logits: &Tensor, labels: &Indices) -> (Tensor, Tensor)` | `[rows, classes]`, `rows` labels -> `[1]`, probs `[rows, classes]` | mean cross-entropy against integer labels, plus the softmax for the backward pass |
| `cross_entropy_bwd(dout, probs, labels) -> Tensor` | `dout [1]` | `dout / rows * (probs - onehot(labels))` |
| `attention_fwd(qkv: &Tensor, heads: usize, scale: f32, causal: bool) -> (Tensor, Tensor)` | `qkv [B, T, 3D]` -> out `[B, T, D]`, weights `[B * heads, T, T]` | multi-head attention over a fused projection: each token's query, key and value side by side, no permutes |
| `attention_bwd(dout, weights, qkv, heads, scale) -> Tensor` | -> `[B, T, 3D]` | gradient for `qkv` |
| `modulate(x: &Tensor, cond: &Tensor, scale_at: usize, shift_at: i64, base: f32) -> Tensor` | `[B, T, D]`, `[B, C]` -> `[B, T, D]` | `x * (base + cond[:, scale_at..+D]) + cond[:, shift_at..+D]`; a negative `shift_at` means no shift |
| `modulate_bwd_cond(dout: &Tensor, x: &Tensor, cond_shape: Shape, scale_at: usize, shift_at: i64) -> Tensor` | -> `[B, C]` | the gradient for `cond`: token sums of `dout * x` and of `dout` in their windows, zero elsewhere |
| `softmax_causal(x, scale) -> Tensor` | `[batch * T, T]` | row `i` of each `T x T` block sees columns `0..=i`; masked entries are 0 |
| `sum_all_dev(x, factor: f32) -> Tensor` | any -> `[1]` | `factor * sum(x)` kept on the device (no host round trip) |
| `fill_from_scalar(shape, scalar: &Tensor, factor: f32) -> Tensor` | `scalar` has one element | a tensor of `shape` filled with `factor * scalar` on the device |
| `adam_(p, g, m, v, lr, b1, b2, eps, wd, c1, c2)` | equal sizes | one fused AdamW step in place; `c1`, `c2` are the bias corrections `1/(1 - beta^t)` |

## rt_nn

### Graph and Var

`Graph` is an arena of nodes; `Var(pub usize)` is a `Copy` handle to one. Parameters are the
persistent prefix; every input and op appends a node; `reset` truncates back to the parameters.

| Function | Meaning |
|---|---|
| `Graph::new(device: Device) -> Graph` | An empty graph; `g.device` is public. |
| `param(&mut self, name: &str, value: Tensor) -> Var` | A trainable leaf with a unique name (what checkpoints record), moved to the graph's device. Panics after the first op, or on a repeated name. |
| `param_name(&self, v: Var) -> &str`, `param_names() -> Vec<String>`, `param_named(&self, name: &str) -> Option<Var>` | Names in creation order; a parameter by name. |
| `input(&mut self, value: Tensor) -> Var` | A constant leaf for this step (no gradient). |
| `value(&self, v: Var) -> &Tensor` | The node's value; panics if `backward` freed it. |
| `shape(&self, v: Var) -> Shape` | The node's shape. |
| `grad(&self, v: Var) -> Option<&Tensor>` | The gradient after `backward` (kept for parameters only). |
| `needs_grad(&self, v)`, `param_count()`, `params() -> Vec<Var>`, `parameter_values() -> usize` | Parameter bookkeeping; `parameter_values` counts scalars. |
| `set_value(&mut self, v: Var, value: Tensor)` | Replaces a node's value; the shape must match. |
| `backward(&mut self, loss: Var)` | `loss` must have one element. Seeds 1, walks nodes from `loss` down, accumulates gradients with `axpy`, keeps parameter gradients, frees intermediate values. |
| `reset(&mut self)` | Drops every non-parameter node and all gradients. Call once per step. |
| `zero_grad(&mut self)` | Drops all gradients and keeps the nodes. |
| `adam_update(&mut self, v, m, vel, lr, b1, b2, eps, wd, c1, c2)` | Used by `Adam::step`. |

Forward ops. Each appends a node and returns its handle; shape rules are those of the tensor op it
calls.

| Graph op | Shapes / meaning |
|---|---|
| `binary(op: BinOp, a: Var, b: Var)`, `add`, `sub`, `mul`, `div(a, b)` | equal shapes |
| `bcast_row(op, a, b)`, `bcast_col(op, a, b)`, `bcast_mid(op, a, b)` | the three broadcasts above |
| `unary(op: UnOp, x, p0, p1)` | any `UnOp` |
| `relu`, `silu`, `sigmoid`, `exp`, `square`, `neg`, `log`, `tanh(x)` | elementwise |
| `scale(x, factor: f32)`, `add_scalar(x, term: f32)`, `clamp(x, low: f32, high: f32)` | elementwise |
| `glu(x)` | `[.., 2c] -> [.., c]` |
| `matmul(a, b, ta: bool, tb: bool)`, `matmul_batched(a, b, ta, tb)` | as `ops::matmul*` |
| `sum_all(x)`, `mean_all(x)` | any -> `[1]`, on the device |
| `sum_rows(x)`, `sum_cols(x)`, `sum_mid(x)` | as the tensor reductions |
| `softmax(x, scale: f32)` | rows |
| `softmax_causal(x, scale: f32)` | `[batch * T, T]` |
| `attention(qkv: Var, heads: usize, causal: bool)` | `[B, T, 3D] -> [B, T, D]`, scale fixed to `1/sqrt(D/heads)` |
| `modulate(x: Var, cond: Var, shift_at: usize, scale_at: usize)` | `[B, T, D]` with cond `[B, C]` -> `[B, T, D]`: adaLN in one op, `x * (1 + cond[:, scale_at..+D]) + cond[:, shift_at..+D]`; `cond` holds several modulation vectors side by side |
| `gate(x: Var, cond: Var, gate_at: usize)` | `[B, T, D]` with cond `[B, C]` -> `[B, T, D]`: `x * cond[:, gate_at..+D]`, the gate of an adaLN-Zero branch |
| `layernorm(x, eps: f32)` | rows, no affine part |
| `cross_entropy(logits: Var, labels: &[i32])` | `[n, classes]` -> `[1]`, mean over rows |
| `mse(prediction: Var, target: Var)` | equal shapes -> `[1]`, `mean((p - t)^2)` |
| `transpose(x)`, `permute4(x, perm: [usize; 4])` | layout |
| `reshape(x, shape: Shape)` | same element count; an alias on CUDA |
| `gather(table: Var, idx: Indices)` | `[vocab, c] -> [len, c]` |
| `scatter_add(src: Var, idx: Indices, rows: usize)` | `[len, c] -> [rows, c]`, `out[idx[i]] += src[i]` into zeros; the gradient is a gather |
| `patchify(x, p: usize)`, `unpatchify(x, channels, h, w, p)` | images and patches |

Missing a function? Use `unary` with the right `UnOp` (`Sqrt`, `Abs`, `Pow`, `Sin`, ...); every
`UnOp` has a backward. Ops that only add or reshape pass their gradient on without a copy.

### Layers

Layers are plain structs of public `Var`s. Constructors take the layer's name and call `g.param` with
PyTorch's names under it (`weight`, `bias`; `qkv`, `o`; `up`, `down`; `first`, `second`), so a model
named `blocks.0.attention` yields `blocks.0.attention.qkv.weight`; `sub(prefix, child)` joins names.
Constructors must run before the first op.

| Item | Meaning |
|---|---|
| `Linear::new(g: &mut Graph, name: &str, in_dim, out_dim, bias: bool, rng: &mut Rng) -> Linear` | `y = x W + b`, `W [in, out]`, uniform init in `+-1/sqrt(in)`, zero bias. |
| `Linear::zeros(g, name, in_dim, out_dim, bias) -> Linear` | All-zero init (adaLN-Zero). |
| `Linear::forward(&self, g, x: Var) -> Var` | `x [.., in] -> [.., out]`; leading dimensions are flattened and restored with reshapes. |
| `LayerNorm::new(g, name, dim, affine: bool) -> LayerNorm` | `eps = 1e-5`; with `affine`, `gamma = 1` (named `weight`), `beta = 0` (`bias`). |
| `LayerNorm::forward(&self, g, x) -> Var` | Normalizes the last dimension. |
| `Embedding::new(g, name, count, dim, std: f32, rng) -> Embedding` | A `[count, dim]` table (`weight`) drawn from Normal(0, std). |
| `Embedding::forward(&self, g, indices: &[i32]) -> Var` | `[indices.len(), dim]` (2-d; reshape for a batch of sequences). |
| `Attention::new(g, name, dim, heads, rng) -> Attention` | Fused `qkv: Linear(dim, 3 dim)`, `attention`, `o: Linear(dim, dim)`. |
| `Attention::new_causal(g, name, dim, heads, rng)` | Same with `causal = true` (each token sees itself and earlier tokens). |
| `Attention::forward(&self, g, x) -> Var` | `x [batch, tokens, dim]` only. |
| `GluMlp::new(g, name, dim, hidden, rng)`, `forward` | `down(glu(up(x)))`, `up: dim -> 2 hidden`, `down: hidden -> dim`. |
| `Mlp::new(g, name, in_dim, hidden, out_dim, rng)`, `forward` | `second(silu(first(x)))`. |
| `argmax_rows(values: &[f32], classes: usize) -> Vec<usize>` | Host helper: the arg max of each row of a flattened `[n, classes]` array. |

### Adam and the schedule

| Function | Meaning |
|---|---|
| `Adam::new(g: &Graph, lr, beta1, beta2, eps, weight_decay) -> Adam` | Zero moments for every parameter that exists **now**. |
| `Adam::step(&mut self, g: &mut Graph, lr: f32)` | One AdamW step with bias correction on every parameter that has a gradient. The `lr` argument is used; the `lr` field is not read by `step`. 1-d parameters (biases, norm scales) get no weight decay. |
| `cosine_schedule(step, total, warmup, peak: f32, floor: f32) -> f32` | Linear warmup over `warmup` steps, then cosine decay from `peak` to `floor * peak`. |

### Checkpoints (`rt_nn::checkpoint`)

A checkpoint is an RTD bundle (`rt_data::Bundle`, below) with one f32 record per parameter under the
parameter's name, each with its shape: what `torch.save(model.state_dict())` writes. `load` matches by
name, in any order, and checks every shape first. Bundles from before parameters had names
(`param.0`, `param.1`, ...) load by position, and the oldest flat files still load too.

| Function | Meaning |
|---|---|
| `save(g: &Graph, path: &str) -> Result<(), String>` | Every parameter as a bundle of f32 records under its name, with its shape. |
| `load(g: &mut Graph, path: &str) -> Result<(), String>` | Overwrites every parameter, matched by name; fails, naming the first difference, if the count, a name or a shape differs, and changes nothing then. Also reads the positional and the flat older formats. |
| `to_bundle(g: &Graph) -> Bundle`, `from_bundle(g: &mut Graph, bundle: &Bundle) -> Result<(), String>` | The same, in memory. |
| `record_name(index: usize) -> String` | `"param.{index}"`, the record names of the older positional bundles. |
| `save_flat(g: &Graph, path: &str) -> Result<(), String>` | The older format: all values in one 1-d f32 RTD tensor, without shapes. |

`scripts/torch/export_weights.py` converts a PyTorch twin's `state_dict` to such a bundle and back
(`Linear` weights transposed, since rt_nn keeps `[in, out]`; the GPT's position table flattened), and
`scripts/torch/rtd.py` reads and writes both file formats from NumPy.

### Common flows

A training step (from `examples/mnist_mlp`):

```rust
use rt_data::mnist::Shuffler;
use rt_data::Mnist;
use rt_nn::{argmax_rows, cosine_schedule, Adam, Graph, Linear};
use rt_tensor::{Device, Rng, Shape, Tensor};

rt_tensor::cuda_init(0);
let device = Device::Cuda;
let train = Mnist::load("data/mnist", "train")?;
let mut rng = Rng::new(1);
let mut g = Graph::new(device);
let fc1 = Linear::new(&mut g, "fc1", 784, 256, true, &mut rng);   // every parameter first, named
let fc2 = Linear::new(&mut g, "fc2", 256, 10, true, &mut rng);
let mut adam = Adam::new(&g, 1e-3, 0.9, 0.999, 1e-8, 0.0); // after the parameters
let mut shuffler = Shuffler::new(train.count, 256, 1);
let total = 10 * shuffler.batches_per_epoch();
for step in 0..total {
    let indices: Vec<usize> = shuffler.next_batch().to_vec();
    let batch = train.batch(&indices);
    let x = g.input(Tensor::from_slice(Shape::d2(batch.size, 784), &batch.images, device));
    let h = fc1.forward(&mut g, x);
    let h = g.relu(h);
    let logits = fc2.forward(&mut g, h);
    let loss = g.cross_entropy(logits, &batch.labels);         // labels: Vec<i32>
    let loss_value = g.value(loss).to_vec()[0];                // read before backward if you
    let predicted = argmax_rows(&g.value(logits).to_vec(), 10); // need intermediate values
    g.backward(loss);
    adam.step(&mut g, cosine_schedule(step, total, total / 20, 1e-3, 0.05));
    g.reset();
}
```

Evaluation. There is no no-grad mode: build the forward pass, read the output, then `reset` (no
`backward`, so nothing is freed and nothing is kept):

```rust
let x = g.input(Tensor::from_slice(Shape::d2(n, 784), &images, device));
let logits = model.forward(&mut g, x);
let predicted = argmax_rows(&g.value(logits).to_vec(), 10);
g.reset();
```

Sequence models flatten tokens to rows (from `examples/tiny_shakespeare`):

```rust
let embedded = embed.forward(&mut g, &tokens);                          // [batch * block, dim]
let flat = g.reshape(embedded, Shape::d2(batch, block * dim));
let positioned = g.bcast_row(BinOp::Add, flat, position);               // position: [block * dim]
let h = g.reshape(positioned, Shape::d3(batch, block, dim));            // Attention needs 3-d
let h2 = attention.forward(&mut g, h);                                  // Attention::new_causal
let logits = g.reshape(head.forward(&mut g, h2), Shape::d2(batch * block, vocab));
let loss = g.cross_entropy(logits, &targets);                           // targets: [batch * block] i32
```

Saving and loading, a model or one tensor:

```rust
rt_nn::checkpoint::save(&g, "outputs/model.rtdb")?;
// Later: build the same model in the same order, then
let mut g = Graph::new(device);
let model = Classifier::new(&mut g, 784, 512, 10, &mut rng);
rt_nn::checkpoint::load(&mut g, "outputs/model.rtdb")?;
// One tensor, like torch.save and torch.load:
g.value(model.first.w).save("w.rtd")?;
let w = Tensor::load("w.rtd", device)?;
```

## rt_data

### The RTD format

One row-major tensor per file, little-endian:

```text
offset 0   magic  "RTD1"
offset 4   dtype  u8   (0 = u8, 1 = f32, 2 = i32)
offset 5   ndim   u8
offset 6   pad    u16  (zero)
offset 8   dims   ndim x u64
then       data   numel x size_of(dtype) bytes
```

`pub enum DType { U8, F32, I32 }` with `code()`, `from_code(u8) -> Result<DType, String>`, `size()`.
`pub struct Rtd { pub dtype: DType, pub dims: Vec<usize>, pub bytes: Vec<u8> }`:

| Function | Meaning |
|---|---|
| `Rtd::from_u8(dims: &[usize], data: Vec<u8>)`, `from_f32(dims, data: &[f32])`, `from_i32(dims, data: &[i32])` | Build; panic if the data does not match the shape. |
| `numel()`, `as_u8() -> &[u8]` | `as_u8` panics for other dtypes. |
| `to_f32() -> Vec<f32>`, `to_i32() -> Vec<i32>` | Convert from any dtype (floats truncate to i32). |
| `encode() -> Vec<u8>`, `Rtd::decode(bytes: &[u8]) -> Result<Rtd, String>` | Bytes in memory; `decode` checks the magic and the length. |
| `save(&self, path) -> std::io::Result<()>`, `Rtd::load(path) -> Result<Rtd, String>` | Files. |

```rust
let t = Tensor::randn(Shape::d2(3, 4), 1.0, &mut rng, Device::Cpu);
t.save("w.rtd")?;                                 // Tensor::to_rtd(&self) -> Rtd, then Rtd::save
let back = Tensor::load("w.rtd", Device::Cuda)?;  // Rtd::load, then Tensor::from_rtd(&rtd, device)
```

### Bundles

Several named tensors in one file, in order (`rt_data::Bundle`), the way `torch.save` stores a
`state_dict`: the magic `"RTDB"`, a `u32` record count, then per record a `u32` name length, the
UTF-8 name, a `u64` size and one RTD tensor exactly as `Rtd::encode` writes it.
`pub struct Bundle { pub entries: Vec<(String, Rtd)> }`:

| Function | Meaning |
|---|---|
| `Bundle::new()`, `push(&mut self, name: &str, rtd: Rtd)`, `len()` | Build in order; names should be unique (`get` finds the first). |
| `get(&self, name: &str) -> Option<&Rtd>`, `names() -> Vec<String>` | Look up by name; the names in file order. |
| `encode() -> Vec<u8>`, `Bundle::decode(bytes: &[u8]) -> Result<Bundle, String>` | Bytes in memory; `decode` checks the magic, every length, and that nothing follows the last record. |
| `save(&self, path) -> std::io::Result<()>`, `Bundle::load(path) -> Result<Bundle, String>` | Files. |
| `Bundle::has_magic(bytes: &[u8]) -> bool` | Whether bytes start like a bundle, so a reader can accept either format (as `rt_nn::checkpoint::load` does). |

`Rtd::decode` on a bundle, and `Bundle::decode` on a single tensor, fail with a message that says which
to use.

`rt_data::idx` imports IDX files: `parse_idx(bytes) -> Result<Rtd, String>` (u8, i32 and f32),
`load_idx(path)`, and `convert_mnist(idx_dir, out_dir) -> Result<Vec<String>, String>`, which
`tools/mnist_to_rtd` calls.

### MNIST and batches

| Item | Meaning |
|---|---|
| `Mnist::load(dir: &str, prefix: &str) -> Result<Mnist, String>` | Reads `{dir}/{prefix}_images.rtd` (`[count, rows, cols]` u8) and `{dir}/{prefix}_labels.rtd`; `prefix` is `"train"` or `"test"`. |
| fields `images: Vec<u8>`, `labels: Vec<u8>`, `count`, `rows`, `cols` | Raw data. |
| `pixels() -> usize` | `rows * cols`. |
| `image_into(&self, index, out: &mut [f32])` | One image scaled to [-1, 1]. |
| `batch(&self, indices: &[usize]) -> Batch` | `Batch { images: Vec<f32>, labels: Vec<i32>, size }`, images in [-1, 1], ready for `Tensor::from_slice` and `cross_entropy`. |
| `Shuffler::new(count, batch_size, seed: u64)` (in `rt_data::mnist`) | Deals out `0..count` in shuffled order. |
| `Shuffler::next_batch(&mut self) -> &[usize]` | The next `batch_size` indices; reshuffles at the end of an epoch. |
| `Shuffler::batches_per_epoch() -> usize` | `count / batch_size`; the last partial batch is dropped. |

### Args

`rt_data::Args` parses `--name value` pairs: `Args::from_env()`, `text(name, default) -> String`,
`usize(name, default)`, `f32(name, default)` (both exit with code 2 on a bad number), and
`flag(name) -> bool` (present at all).

```rust
let args = Args::from_env();
let device = Device::parse(&args.text("device", "cuda")).unwrap();
let epochs = args.usize("epochs", 10);
```
