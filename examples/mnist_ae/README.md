# mnist_ae: an autoencoder with a two-dimensional bottleneck

A 784-256-64-**2**-64-256-784 autoencoder trained to reconstruct MNIST digits: every image has to pass
through two numbers, which makes the middle layer a map of the digits that can be drawn and looked at.
Twenty epochs take 2.1 s on an H100.

![2-d latent space of the autoencoder](../../docs/images/ae_latent.png)

*Every test image encoded to its two numbers, colored by its digit. The encoder never saw a label, yet
the ones and the sevens get regions of their own, while the rounder digits (0, 3, 5, 8) overlap, which is
what two numbers can hold.*

## What it trains

- **The model** (`Autoencoder` in [`src/main.rs`](src/main.rs)): an encoder of three `Linear` layers
  (784 to 256 to 64 to 2) and a decoder that mirrors it (2 to 64 to 256 to 784), SiLU between the layers
  and tanh at the output, so a reconstruction lives in [-1, 1] like the input pixels; 435,858 parameters.
- **The loss** is the mean squared error between the reconstruction and the input (`Graph::mse`).
- **The optimizer** is Adam (betas 0.9 and 0.999) with a linear warmup and a cosine decay from the peak
  rate of 1e-3, at batch 256. The reported metric is the reconstruction error on the test set.

## How to run

```bash
scripts/host_build.sh o3
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert       # -> data/mnist/*.rtd
bazel-bin/examples/mnist_ae/mnist_ae_o3 --data data/mnist --out outputs/mnist_ae
```

| Flag | Default | Meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | where the tensors live |
| `--epochs N`, `--batch N`, `--lr F` | 20, 256, 1e-3 | the training run |
| `--seed N` | 1 | the random seed |
| `--save PATH` | `OUT/model.rtdb` | where the parameters go after training |
| `--load PATH` | none | parameters to start from; with `--epochs 0` the run only evaluates them and draws the figures |

## What it writes

- `latent.png`: the figure above, the test set encoded to the plane.
- `manifold.png`: the decoder run on a 12 by 12 grid of points of that plane.
- `reconstructions.png`: ten test images above their reconstructions.
- `loss.png`: the training loss per step, on a log scale.
- `model.rtdb`: the parameters, an RTD bundle written by `rt_nn::checkpoint`.

## The figures

![the decoder over a grid of latent points](../../docs/images/ae_manifold.png)

*The decoder evaluated on a 12 by 12 grid of latent points: walking across the plane morphs one digit
into the next, the ones into sevens along the top, twos and eights into ones down the left.*

![originals above reconstructions](../../docs/images/ae_reconstructions.png)

*Test images above, their reconstructions below. What survives the bottleneck is a plausible digit with
the right slant, not this particular stroke: the 2 and the 8 come back as the digits nearest to them on
the map.*

## Against PyTorch

[`scripts/torch/mnist_ae.py`](../../scripts/torch/mnist_ae.py) is the same network, loss and schedule:

```bash
python3 scripts/torch/mnist_ae.py /path/to/idx [--epochs 20] [--batch 256] [--lr 1e-3] [--device cuda] [--compile]
```

| Implementation | Wall time | Throughput | Peak device memory | Test MSE |
|---|---|---|---|---|
| Rattle | 2.1 s | 569,503 images/s | 25 MiB | 0.155 |
| PyTorch | 5.4 s | 220,223 images/s | 329 MiB | 0.153 |
| PyTorch (torch.compile) | 7.3 s | 163,221 images/s | 364 MiB | 0.153 |

As with the classifier, the model is too small for the GPU to be the bottleneck, so the time is the
per-step overhead, which Rattle does not have. See the
[main README](../../README.md#rattle-versus-pytorch-on-one-h100).

## Where to look

- [`src/main.rs`](src/main.rs): `Autoencoder` with `encode`, `decode` and `forward`; `encode_set`, which
  runs the test set through the encoder for the latent plot; the manifold grid at the end of `main`,
  which feeds a grid of latent points to the decoder and tiles the images with `rt_plot`'s `Canvas`.
