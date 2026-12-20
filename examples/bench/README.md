# bench: how fast the kernels are

Three measurements, each on the CPU (32 threads) and on CUDA: square f32 matrix products of size 256,
512, 1024, 2048 and 4096; the forward and backward pass of one attention layer over 64 sequences of 128
tokens with 256 channels and 4 heads; and one training step of the MLP classifier at batch 256. It is
the example to run after changing a kernel.

![matmul throughput against matrix size](../../docs/images/bench_gemm.png)

*Matmul throughput against matrix size, on a log scale. The CUDA line is cuBLAS through the shim and
reaches about 51 TFLOP/s at 4096, the same as PyTorch's call. The CPU line is this repository's own SIMD
loop, which levels off around 350 GFLOP/s because it does no cache blocking; its job is to define what
the CUDA kernels must compute.*

## What it measures

- **Matmul throughput.** Multiplying two n by n matrices takes n^3 multiply-adds, that is 2 n^3
  floating-point operations, so dividing by the time gives a throughput in GFLOP/s that can be compared
  across sizes and against other libraries. Each size is timed as the best of several repeats after a
  warm-up, with a device synchronization around each; on the CPU the sizes above `--cpu-max` are skipped
  (too slow to be worth timing).
- **An attention layer**, forward and backward: the `Attention` layer of `rt_nn` over a fused qkv
  projection, the same shape as one layer of the GPT example with a longer context.
- **An MLP training step**: forward, cross-entropy, backward and the Adam update of the 784-512-256-10
  classifier, the whole `mnist_mlp` step.

Every time is the wall clock around the op with the device synchronized, so it includes the launch
overhead, which is the point: it is what a training step pays.

## How to run

```bash
scripts/host_build.sh o3
bazel-bin/examples/bench/bench_o3 --out outputs/bench
```

| Flag | Default | Meaning |
|---|---|---|
| `--sizes a,b,c` | 256,512,1024,2048,4096 | the matmul sizes |
| `--cpu-max N` | 2048 | the largest size timed on the CPU |
| `--repeats N` | 5 | repeats per measurement (CUDA uses 4 times as many) |
| `--no-cuda` | | CPU only |
| `--out DIR` | `outputs/bench` | where the table and the plot go |

## What it writes

- `bench.md`: the measurements as a markdown table, and the same table on stdout together with the raw
  `bench ...` lines that `scripts/compare_tables.py` reads.
- `gemm.png`: the figure above.

## Against PyTorch

[`scripts/torch/bench.py`](../../scripts/torch/bench.py) runs the same three measurements with PyTorch
(its CPU matmul is MKL); `--compile` wraps the matmul, the attention layer and the MLP in `torch.compile`:

```bash
python3 scripts/torch/bench.py [--sizes 256,512,1024,2048,4096] [--cpu-max 2048] [--repeats 5] [--compile]
```

The side-by-side table is in the [main README](../../README.md#rattle-versus-pytorch-on-one-h100). In
short: the GPU matmuls are identical because both sides call cuBLAS; the attention layer's forward and
backward take 0.75 ms in Rattle against 0.82 ms in eager PyTorch; the MLP step 0.18 ms against 0.75 ms;
and the CPU matmul reaches 349 GFLOP/s at 2048 against MKL's 2,183.

## Where to look

- [`src/main.rs`](src/main.rs): `time_gemm`, `time_attention`, `time_mlp_step` and the table and plot
  in `main`.
- [`crates/rt_tensor/src/cpu.rt`](../../crates/rt_tensor/src/cpu.rt) for the CPU kernels being timed
  (`gemm` and its fork-join split, `attention_fwd`, `attention_bwd`) and
  [`cuda/rtcuda.cu`](../../cuda/rtcuda.cu) for the CUDA side.
