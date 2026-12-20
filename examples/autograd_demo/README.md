# autograd_demo: the gradients checked against finite differences

A small computation graph built by hand, with no layer types, whose every gradient is checked against
a central finite difference and whose CPU and CUDA results are checked against each other. It is the
example that shows the autograd arena at its simplest, and the one to run when touching `backward`.

![analytic gradients against central finite differences, one point per parameter element](../../docs/images/autograd_gradients.png)

*One point per parameter element: the analytic gradient from `backward` along the x axis, its finite
difference along the y axis, colored by parameter. A correct backward pass puts every point on the line
y = x. The largest relative difference is 4.5e-3, which is what float32 arithmetic and a step of 1e-3
allow.*

## What it computes

The graph, in `Toy::forward` of [`src/main.rs`](src/main.rs): an input x of shape [4, 3] times `w1`
[3, 5], plus a bias `b1`, SiLU, LayerNorm scaled by `gamma`, times `w2` [5, 4], softmax over the rows,
and the mean squared error against a fixed target. The four parameters have 15 + 5 + 5 + 20 = 45
elements. `Graph::backward` produces d loss / d theta for each of them analytically.

The check measures each of those 45 slopes directly, without autograd: it moves one element up by
eps = 1e-3, runs the forward pass, moves it down by eps, runs it again, and divides the difference of
the two losses by 2 eps. That central difference agrees with the derivative up to a term of order
eps squared, plus the float32 rounding of two nearly equal losses, which is why the tolerance is a few
parts in a thousand rather than zero. The program prints the largest absolute and relative difference
per parameter and `gradient check passed` if all are below the tolerance.

Then it rebuilds the same graph on CUDA, compares the device gradients with the CPU's (they agree to
about 2e-8, the rounding difference between the two kernel implementations), and times 1,000 forward
and backward passes on each device.

## How to run

```bash
scripts/host_build.sh o3
bazel-bin/examples/autograd_demo/autograd_demo_o3 --out outputs/autograd_demo [--iterations 1000]
```

It needs no data. The output folder receives `gradients.png`; everything else goes to stdout: the
loss, each gradient tensor, the per-parameter check, the device comparison and the timings.

## Against PyTorch

[`scripts/torch/autograd_demo.py`](../../scripts/torch/autograd_demo.py) builds the same graph with
`torch.autograd`, runs the same finite-difference check and times the same 1,000 passes:

```bash
python3 scripts/torch/autograd_demo.py [--iterations 1000] [--compile]
```

| Implementation | 1,000 passes on CUDA | Throughput | Peak device memory | Max gradient error |
|---|---|---|---|---|
| Rattle | 0.10 s | 10,371 iterations/s | 5 KiB | 4.5e-03 |
| PyTorch | 0.33 s | 3,012 iterations/s | 64 MiB | 4.3e-03 |
| PyTorch (torch.compile) | 0.55 s | 1,829 iterations/s | 82 MiB | 4.3e-03 |

The tensors here are a few hundred bytes, so the time is pure per-op overhead: about 96 us per pass
in Rattle against 330 us in PyTorch. On the CPU a pass takes 2.5 us in Rattle and about 300 us in
PyTorch. The 64 MiB on the PyTorch side is mostly the cuBLAS workspace,
which its allocator counts and Rattle's pool does not.

## Where to look

- [`src/main.rs`](src/main.rs): `Toy` (the parameters and `forward`), the finite-difference loop, the
  CUDA comparison and the timing loop, all in `main`.
- [`crates/rt_nn/src/graph.rt`](../../crates/rt_nn/src/graph.rt): the arena, `backward` and
  `local_gradients`, which this example exercises end to end; the gradient tests of every op are in
  [`crates/rt_nn/src/tests.rs`](../../crates/rt_nn/src/tests.rs).
