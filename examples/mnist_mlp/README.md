# mnist_mlp: a classifier

The smallest example that trains: a 784-512-256-10 network with ReLU between the layers, trained with
cross-entropy on MNIST. Ten epochs take 0.9 s on an H100 and reach 98.1% test accuracy. It is the
example to read first, and the one to copy when starting something new.

![classifier accuracy per epoch](../../docs/images/mlp_accuracy.png)

*Accuracy on the training set and on the test set after each epoch. The training curve passes the test
curve after epoch 4: the network begins to memorize, harmlessly at this size.*

## What it trains

- **The model** (`Classifier` in [`src/main.rs`](src/main.rs)): three `Linear` layers, 784 to 512 to 256
  to 10, with a ReLU after the first two; 535,818 parameters. The input is the flattened image with
  pixels scaled to [-1, 1].
- **The loss** is `Graph::cross_entropy`, which takes the integer labels directly (no one-hot tensor),
  computes the softmax and the mean negative log-likelihood in one op, and keeps the probabilities for
  the backward pass.
- **The optimizer** is Adam (betas 0.9 and 0.999, no weight decay) with a linear warmup over the first 5%
  of the steps and a cosine decay to 5% of the peak rate of 1e-3, at batch 256. After every epoch the
  program measures the accuracy on the 10,000 test images and on the training set.

## How to run

```bash
scripts/host_build.sh o3
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert       # -> data/mnist/*.rtd (train and test)
bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --data data/mnist --out outputs/mnist_mlp
```

| Flag | Default | Meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | where the tensors live |
| `--epochs N`, `--batch N`, `--lr F` | 10, 256, 1e-3 | the training run |
| `--hidden N` | 512 | the first hidden width; the second is half of it |
| `--seed N` | 1 | the random seed |
| `--save PATH` | `OUT/model.rtdb` | where the parameters go after training |
| `--load PATH` | none | parameters to start from; with `--epochs 0` the run only measures their test accuracy and writes nothing else |

## What it writes

- `loss.png`: the training loss per step, on a log scale.
- `accuracy.png`: the figure above.
- `model.rtdb`: the parameters, an RTD bundle written by `rt_nn::checkpoint`.
- The summary line on stdout (`summary example=mnist_mlp ...`) that `scripts/compare_tables.py` reads.

## Against PyTorch

[`scripts/torch/mnist_mlp.py`](../../scripts/torch/mnist_mlp.py) is the same network, loss, optimizer
and schedule:

```bash
python3 scripts/torch/mnist_mlp.py /path/to/idx [--epochs 10] [--batch 256] [--lr 1e-3] [--device cuda] [--compile]
```

| Implementation | Wall time | Throughput | Peak device memory | Test accuracy |
|---|---|---|---|---|
| Rattle | 0.90 s | 639,287 images/s | 18 MiB | 98.11% |
| PyTorch | 2.2 s | 277,544 images/s | 288 MiB | 98.07% |
| PyTorch (torch.compile) | 2.6 s | 232,174 images/s | 287 MiB | 98.02% |

Rattle is 2.4 times faster here because nothing sits between the program and the kernels: a step is a
fixed sequence of launches with no interpreter, autograd engine or dispatcher in between, which is the
whole cost of a model this small. `torch.compile` cannot remove that overhead from PyTorch, so it does
not help. See the [main README](../../README.md#rattle-versus-pytorch-on-one-h100).

Weights move both ways. `scripts/torch/export_weights.py to-rattle mnist_mlp mlp.pt mlp.rtdb` turns the
twin's `state_dict` (written with `--save mlp.pt`) into a checkpoint this example loads with
`--load mlp.rtdb --epochs 0`, transposing the three weight matrices on the way; `to-torch` goes back.
A two-epoch PyTorch model scored 95.49% on the test set in PyTorch and 95.49% after the move, and a
one-epoch Rattle model scored 93.15% in both frameworks.

## Where to look

- [`src/main.rs`](src/main.rs): `Classifier` (the layers and `forward`), `accuracy`, and the training
  loop in `main`, which is the pattern every example follows: `g.input`, forward, `g.backward`,
  `adam.step`, `g.reset`.
