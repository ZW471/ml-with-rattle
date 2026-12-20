# sbm_gnn: a graph network that finds planted communities

A two-layer graph neural network on a random graph with planted communities, trained to label each node
with its community from noisy features, next to the same network without the graph. It is the example
for `Graph::scatter_add`: message passing is a gather of every edge's source row, a `scatter_add` at its
destination, and a division by the degree. 200 full-batch epochs take 1.4 s on the CPU and reach 98.0%
test accuracy; the perceptron on the features alone reaches 47.6%.

![accuracy per epoch of the graph network and of the perceptron without the graph](../../docs/images/gnn_accuracy.png)

*Test accuracy per epoch on the held-out half of the nodes. The graph network passes 95% within 20
epochs; the perceptron on each node's own features peaks at 57% and then overfits the 1,000 training
nodes, down to 48%, because the features alone do not separate five blocks whose means differ by about
the size of the noise.*

## What it trains

- **The graph** (`Sbm::generate` in [`src/main.rs`](src/main.rs)) is a stochastic block model: 2,000
  nodes in five blocks of 400, an average of ten undirected edges per node, 15% of them between blocks,
  stored in both directions as parallel source and destination lists (20,000 directed edges). Each
  node's 16 features are its block's mean vector (standard normal) plus Gaussian noise of standard
  deviation 3. A random half of the nodes is the training set, the other half the test set.
- **The model** (`Gnn`): two GraphSAGE-mean layers, `h' = W_self h + W_neigh mean(h_j over the edges
  j -> i) + b`, 16 to 64 to 5 with a ReLU between them, 2,757 parameters. The mean over the neighbours
  is `g.gather(h, src)` (one row per edge), `g.scatter_add(messages, dst, nodes)` (the rows summed at
  their destinations into a `[nodes, dim]` tensor of zeros) and a `bcast_col` multiply by 1 / degree.
  The gradient of `scatter_add` is a gather and that of a gather is a scatter-add, so the backward
  pass runs the same two kernels the other way round.
- **The loss** is `Graph::cross_entropy` over the training nodes, selected with a gather of their
  logits. **The optimizer** is Adam (betas 0.9 and 0.999) with a linear warmup over the first 5% of
  the epochs and a cosine decay to 5% of the peak rate of 1e-2.
- **The baseline** (`Baseline`) is the same depth and width without the graph: a perceptron on each
  node's own features, trained the same way, for the comparison in the figure.

![node features in the plane of the block means: raw, after one round of neighbour averaging, after two](../../docs/images/gnn_features.png)

*Every node's features projected onto the plane in which the five blocks' means differ most (the two
leading directions of the block means; the plane comes from the data, not from any model), one color per
block. Left: the raw features, which the perceptron sees, one mixed cloud. Middle: after one round of
averaging over the neighbours, which is what the first message-passing layer sees. Right: after two
rounds, five separate clusters. Each round divides the noise by about three, the square root of the
degree, and mixes in the 15% of neighbours from other blocks; the network learns the rest.*

## How to run

```bash
scripts/host_build.sh o3
bazel-bin/examples/sbm_gnn/sbm_gnn_o3 --out outputs/sbm_gnn
```

No dataset is needed: the graph is generated from the seed, and written to the output folder for the
PyTorch twin.

| Flag | Default | Meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | where the tensors live |
| `--nodes N`, `--communities N`, `--degree N`, `--mix F` | 2000, 5, 10, 0.15 | the graph: nodes, blocks, mean undirected degree, fraction of edges between blocks |
| `--features N`, `--noise F` | 16, 3.0 | the feature dimension and the noise around the block means |
| `--hidden N` | 64 | the width of the first layer |
| `--epochs N`, `--lr F` | 200, 1e-2 | full-batch epochs and the peak learning rate |
| `--seed N` | 1 | the random seed of the graph, the features, the split and the initialization |
| `--save PATH` | `OUT/model.rtdb` | where the parameters go after training |
| `--load PATH` | none | parameters to start from; with `--epochs 0` the run only measures their accuracy |

## What it writes

- `accuracy.png` and `features.png`: the two figures above (the feature plane is computed from the block
  means of the raw features, before any training); `loss.png`: the training loss of both models.
- `src.rtd` and `dst.rtd` (i32, one entry per directed edge), `features.rtd` (f32 `[nodes, 16]`),
  `labels.rtd` and `train.rtd` (i32): the graph, for the PyTorch twin or anything else that reads RTD.
- `model.rtdb`: the parameters, an RTD bundle written by `rt_nn::checkpoint`.
- The summary line on stdout (`summary example=sbm_gnn ...`); its throughput counts the edge messages
  of both layers per second of training.

## Against PyTorch

[`scripts/torch/sbm_gnn.py`](../../scripts/torch/sbm_gnn.py) is the same network, loss, optimizer and
schedule, with `index_add_` as the scatter-add, and it reads the graph the Rattle example wrote:

```bash
python3 scripts/torch/sbm_gnn.py outputs/sbm_gnn [--epochs 200] [--hidden 64] [--lr 1e-2] [--device cuda] [--compile]
```

On the same graph both reach 98.0% test accuracy, and the weights move both ways:
`scripts/torch/export_weights.py to-rattle sbm_gnn gnn.pt gnn.rtdb` followed by `--load gnn.rtdb --epochs 0`
gives the PyTorch model's 98.0% in Rattle, and `to-torch` gives the Rattle model's 98.0% in PyTorch. This
example is not in the [benchmark tables](../../README.md#rattle-versus-pytorch-on-one-h100); the numbers
above are accuracies, measured on the CPU, not timings.

## Where to look

- [`src/main.rs`](src/main.rs): `Sbm::generate` (the graph and the features), `SageLayer::forward` (the
  three ops of message passing), `train` (the full-batch loop shared by both models) and `main`.
- [`crates/rt_tensor/src/cpu.rt`](../../crates/rt_tensor/src/cpu.rt): `gather_rows` and
  `scatter_add_rows`, whose contracts require every index to be a row below the table's row count, and
  [`ops.rs`](../../crates/rt_tensor/src/ops.rs), where `rows_in_range` checks the indices once on the
  host. The [proofs page](https://zw471.github.io/ml-with-rattle/proofs.html#bugs) shows what the
  compiler says without either.
