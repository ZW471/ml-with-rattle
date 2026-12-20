# mnist_flow: a vision transformer that draws digits

A vision transformer trained by flow matching to generate MNIST digits of a requested class, sampled
by Euler integration with classifier-free guidance. It is the repository's headline example: the figure
at the top of the [main README](../../README.md) is its `hero.png`. Thirty epochs take about a minute on
an H100, 92 s in plain fp32 against 88 s for the PyTorch twin in eager mode and 68 s with `torch.compile`;
with TF32 tensor cores on both sides, the example's default, 64 s against 75 s and 51 s.

![five samples integrated from noise to a digit, one column per time step](../../docs/images/trajectory.png)

*Five samples on their way from noise to a digit: each row is one sample, each column its state at the
time printed under it. The digit is recognizable by t = 0.5 and only sharpens after that.*

## What it trains

- **The model** ([`src/model.rs`](src/model.rs)): a ViT over the 28 by 28 image cut into 4 by 4 patches
  (49 tokens of 16 pixels each), 6 blocks of width 192 with 4 heads and an MLP of hidden size 384;
  3,710,032 parameters. The conditioning is adaLN-Zero as in DiT: a class embedding and sinusoidal time
  features are summed into one condition vector, and in every block one zero-initialized linear layer
  turns it into six modulation vectors, the shift, scale and gate of the attention branch and of the MLP
  branch (`Graph::modulate` and `Graph::gate` read them at their column offsets, so the whole block's
  conditioning is one matmul and two fused ops).
- **The objective** is flow matching. For a data image x (pixels scaled to [-1, 1]) and a Gaussian noise
  image z, pick a time t uniformly in [0, 1], feed the mixture (1 - t) z + t x together with t and the
  class, and regress the velocity x - z with the mean squared error. In 10% of the examples the class is
  replaced by a null class, which is what makes guidance possible at sampling time.
- **Sampling** integrates the learned velocity field from t = 0 (noise) to t = 1 (image) in 50 Euler
  steps. At each step the velocity is evaluated twice, with the requested class and with the null class,
  and the guided velocity is v_null + cfg (v_class - v_null) with cfg = 2.5 by default; `--cfg 1`
  switches guidance off.
- **The optimizer** is Adam (betas 0.9 and 0.95, weight decay 0.01) with a linear warmup over the first
  5% of the steps and a cosine decay to 5% of the peak rate of 1e-3, at batch 256. The PyTorch twin
  uses the same schedule.

## How to run

```bash
scripts/host_build.sh o3                                              # the optimized binaries
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert       # -> data/mnist/*.rtd
bazel-bin/examples/mnist_flow/mnist_flow_o3 --data data/mnist --out outputs/mnist_flow
bazel-bin/examples/mnist_flow/mnist_flow_o3 --data data/mnist --out outputs/mnist_flow \
    --load outputs/mnist_flow/model.rtdb --epochs 0                   # only sample from a saved model
```

| Flag | Default | Meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | where the tensors live; the CPU path is the proved reference kernels |
| `--epochs N`, `--batch N`, `--lr F` | 30, 256, 1e-3 | the training run |
| `--dim N`, `--depth N`, `--heads N`, `--patch N`, `--mlp N` | 192, 6, 4, 4, 2 x dim | the architecture (`--load` needs the same) |
| `--steps N`, `--cfg F` | 50, 2.5 | Euler steps and guidance strength when sampling |
| `--limit N` | 0 (all) | train on the first N images only, for quick experiments |
| `--log-every N`, `--sample-every N` | 50, 0 | print the loss every N steps; write a sample grid every N steps |
| `--tf32 0\|1` | 1 | let cuBLAS use TF32 tensor cores (about 1e-3 relative error); the comparison table was measured with `--tf32 0` |
| `--seed N` | 1 | the random seed of the initialization, the noise and the batches |
| `--save PATH` | `OUT/model.rtdb` | where the parameters go after training |
| `--load PATH` | none | parameters to start from; with `--epochs 0` the run only samples from them |

## What it writes

- `hero.png`: the final sample grid, the trajectory and the loss curve in one image.
- `samples_epoch_NN.png`: ten samples per class after every epoch; `samples_final.png` and
  `samples_final_no_cfg.png` (the final model with guidance 2.5 and with none).
- `trajectory.png`: five samples at eleven moments of the integration.
- `loss.png`: the training loss per step; `real.png`: a grid of real digits to compare with.
- `model.rtdb`: the parameters, an RTD bundle written by `rt_nn::checkpoint` (one named record per parameter, with its shape).

## The figures

![samples after epoch 1](../../docs/images/samples_epoch_01.png) ![samples after epoch 5](../../docs/images/samples_epoch_05.png) ![final samples without guidance](../../docs/images/samples_no_guidance.png)

*Ten samples per class (the requested digit is printed under each image) after one epoch, after five,
and from the final model sampled without guidance. Guidance trades variety for fidelity to the class:
without it the digits are more varied and a few are ambiguous.*

![flow-matching training loss](../../docs/images/loss.png)

*The training loss per step over 30 epochs. The final value, 0.158, is the mean squared error of the
predicted velocity; the PyTorch twin ends at 0.162.*

## Against PyTorch

[`scripts/torch_reference.py`](../../scripts/torch_reference.py) is the same model, conditioning,
objective, optimizer and schedule in PyTorch, with the fused qkv projection and one adaLN projection
per block on both sides and the attention written out (no flash kernels). The parameter counts match
exactly.

```bash
python3 scripts/torch_reference.py /path/to/idx outputs/torch_flow --epochs 30 --lr 1e-3 [--compile]
```

| Implementation | Wall time | Throughput | Peak device memory | Final loss |
|---|---|---|---|---|
| Rattle | 91.7 s | 19,593 images/s | 1,909 MiB | 0.158 |
| PyTorch | 87.9 s | 20,434 images/s | 1,517 MiB | 0.162 |
| PyTorch (torch.compile) | 67.6 s | 26,590 images/s | 1,282 MiB | 0.164 |

Measured back to back on one shared H100; the [main README](../../README.md#rattle-versus-pytorch-on-one-h100)
says how, and what the numbers mean.

## Where to look

- [`src/model.rs`](src/model.rs): `Config`, `AdaLn` (the conditioning), `Block`, `FlowVit`, `time_features`.
- [`src/main.rs`](src/main.rs): the training loop in `main`, `sample` (the guided Euler integration),
  `save_samples`, `save_trajectory`, `save_hero`.
- [`docs/DESIGN.md`](../../docs/DESIGN.md#the-model-a-vit-with-adaln-zero-conditioning-trained-by-flow-matching)
  for why the model is built this way.
