# tiny_shakespeare: a character-level GPT

A GPT with 4 blocks, width 192, 4 heads, causal attention and a GLU feed-forward (1,534,464
parameters), trained to predict the next character of the tiny Shakespeare text. Three thousand steps
of 64 windows of 128 characters take 18.9 s on an H100, 19.8 s for the PyTorch twin in eager mode and
16.8 s with `torch.compile`.

![GPT training and validation loss](../../docs/images/gpt_loss.png)

*The training loss of every step (one batch each, hence the noise) and the validation loss every 250
steps. The gap that opens after step 1,500 is the model starting to memorize a 1 MB corpus; the final
validation loss is 1.56 nats per character, the PyTorch twin's 1.55.*

## What it trains

- **The data**: the text is turned once into tokens by `tools/text_to_rtd`, which assigns every byte
  that occurs an index (65 of them for this corpus) and writes `tokens.rtd` and `vocab.rtd`. The first
  90% of the tokens are the training text, the rest the validation text. A training batch is 64 random
  windows of 128 characters, each paired with the same window shifted by one character.
- **The model** (`Gpt` in [`src/main.rs`](src/main.rs)): a token embedding plus a learned position
  embedding, then 4 pre-LayerNorm blocks, each with multi-head causal attention over a fused qkv
  projection (`Graph::attention`, one op with the causal mask built in) and a GLU feed-forward
  (`Graph::glu`), then a final LayerNorm and a linear layer to the vocabulary.
- **The loss** is the next-character cross-entropy over all 64 x 128 positions of the batch, as one op on
  integer labels. Every 250 steps the program measures it on 8 batches of the validation text.
- **The optimizer** is Adam with decoupled weight decay 0.01 (betas 0.9 and 0.95), a linear warmup over
  the first 5% of the steps and a cosine decay to a tenth of the peak rate of 1e-3.
- **Sampling**: at the end, the model continues the last block of the validation text by 600 characters,
  drawing each next character from the softmax of the logits divided by the temperature (0.8).

## How to run

```bash
scripts/host_build.sh o3
bazel-bin/tools/text_to_rtd/text_to_rtd input.txt data/tinyshakespeare      # the 1 MB tiny Shakespeare text
bazel-bin/examples/tiny_shakespeare/tiny_shakespeare_o3 --data data/tinyshakespeare --out outputs/tiny_shakespeare
```

| Flag | Default | Meaning |
|---|---|---|
| `--device cuda\|cpu` | `cuda` | where the tensors live |
| `--steps N`, `--batch N`, `--block N` | 3000, 64, 128 | training steps, windows per batch, characters per window |
| `--dim N`, `--depth N`, `--heads N` | 192, 4, 4 | the architecture |
| `--lr F` | 1e-3 | the peak learning rate |
| `--eval-every N` | 250 | how often the validation loss is measured |
| `--sample-chars N`, `--temperature F` | 600, 0.8 | the sample written at the end |
| `--seed N` | 1 | the random seed |
| `--save PATH` | `OUT/model.rtdb` | where the parameters go after training |
| `--load PATH` | none | parameters to start from; with `--steps 0` the run only measures their validation loss and writes a sample |

## What it writes

- `loss.png`: the figure above.
- `model.rtdb`: the parameters, an RTD bundle written by `rt_nn::checkpoint`.
- `sample.txt`: the 600-character continuation. After 3,000 steps it reads like this:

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

## Against PyTorch

[`scripts/torch/tiny_shakespeare.py`](../../scripts/torch/tiny_shakespeare.py) is the same model with
the attention written out explicitly, the same loss, optimizer and schedule:

```bash
python3 scripts/torch/tiny_shakespeare.py input.txt [--steps 3000] [--batch 64] [--block 128] [--device cuda] [--compile]
```

| Implementation | Wall time | Throughput | Peak device memory | Validation loss |
|---|---|---|---|---|
| Rattle | 18.9 s | 1,301,484 tokens/s | 821 MiB | 1.562 |
| PyTorch | 19.8 s | 1,242,451 tokens/s | 568 MiB | 1.548 |
| PyTorch (torch.compile) | 16.8 s | 1,463,226 tokens/s | 516 MiB | 1.550 |

The transformer is where the GPU does real work, so the two eager implementations are close; every hot
path in Rattle is one graph op with a short kernel sequence (attention over the fused projection,
cross-entropy on integer labels, device-side losses). `torch.compile` stays ahead by fusing the
remaining elementwise chains (bias, residual, LayerNorm) into generated kernels. Rattle keeps every
activation that the backward pass needs until it has been used, hence the higher peak memory. See the
[main README](../../README.md#rattle-versus-pytorch-on-one-h100).

## Where to look

- [`src/main.rs`](src/main.rs): `Gpt` (`new` and `forward`), `windows` (the random batches), `evaluate`
  (the validation loss), `sample` (the temperature sampling) and the training loop in `main`.
- [`tools/text_to_rtd`](../../tools/text_to_rtd/src/main.rs) for the token files, and
  [`crates/rt_nn/src/layers.rs`](../../crates/rt_nn/src/layers.rs) for `Attention` and `GluMlp`.
