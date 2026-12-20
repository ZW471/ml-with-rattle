"""PyTorch twin of examples/tiny_shakespeare: a character-level GPT with explicit (unfused) causal
attention, pre-LayerNorm blocks with a GLU feed-forward, AdamW with the same cosine schedule, a
validation loss every 250 steps, and a temperature sample.

    python3 scripts/torch/tiny_shakespeare.py INPUT.txt [--steps 3000] [--batch 64] [--block 128] [--device cuda] [--compile]
                                              [--save state_dict.pt] [--load state_dict.pt]

`--save` and `--load` write and read the model's state_dict; scripts/torch/export_weights.py converts one to
and from an ml-with-rattle checkpoint, and `--load X --steps 0` only measures the validation loss and samples.
"""
import argparse
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import cosine_schedule, set_lr, summary


class Block(nn.Module):
    def __init__(self, dim, heads, block):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)     # q, k and v in one matmul
        self.o = nn.Linear(dim, dim)
        self.heads = heads
        self.norm2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 4 * dim)      # GLU: 2 * hidden with hidden = 2 * dim
        self.down = nn.Linear(2 * dim, dim)
        self.register_buffer("mask", torch.triu(torch.full((block, block), -1e9), diagonal=1), persistent=False)

    def attention(self, x):
        b, t, d = x.shape
        h = self.heads
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) + self.mask[:t, :t]
        weights = torch.softmax(scores / math.sqrt(d // h), dim=-1)
        return self.o((weights @ v).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        a, g = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(a * torch.sigmoid(g))


class Gpt(nn.Module):
    def __init__(self, vocab, block, dim, depth, heads):
        super().__init__()
        self.tokens = nn.Embedding(vocab, dim)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.position = nn.Parameter(torch.randn(block, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, block) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        h = self.tokens(idx) + self.position[None, :idx.shape[1]]
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def windows(text, batch, block, device):
    offsets = torch.randint(0, text.shape[0] - block - 1, (batch,))
    xs = torch.stack([text[o:o + block] for o in offsets]).to(device)
    ys = torch.stack([text[o + 1:o + block + 1] for o in offsets]).to(device)
    return xs, ys


@torch.no_grad()
def evaluate(model, text, batch, block, batches, device):
    total = 0.0
    for _ in range(batches):
        xs, ys = windows(text, batch, block, device)
        total += F.cross_entropy(model(xs).view(-1, model.head.out_features), ys.view(-1)).item()
    return total / batches


@torch.no_grad()
def sample(model, prompt, count, temperature, vocab_bytes, device):
    context = prompt[-model.position.shape[0]:].clone().to(device)
    out = []
    for _ in range(count):
        logits = model(context[None])[0, -1] / temperature
        pick = torch.multinomial(torch.softmax(logits, dim=0), 1).item()
        out.append(pick)
        context = torch.cat([context[1:], torch.tensor([pick], device=device)])
    return bytes(vocab_bytes[t] for t in out).decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    parser.add_argument("--save", default="", help="write the trained state_dict here (torch.save)")
    parser.add_argument("--load", default="", help="start from this state_dict; with no training steps, only evaluate")
    args = parser.parse_args()
    torch.manual_seed(1)
    device = args.device
    raw = open(args.text, "rb").read()
    vocab_bytes = sorted(set(raw))
    index = {b: i for i, b in enumerate(vocab_bytes)}
    tokens = torch.tensor([index[b] for b in raw], dtype=torch.long)
    split = len(tokens) * 9 // 10
    train, val = tokens[:split], tokens[split:]
    model = Gpt(len(vocab_bytes), args.block, args.dim, args.depth, args.heads).to(device)
    if args.load:
        model.load_state_dict(torch.load(args.load, map_location=device))
        print("loaded the parameters from", args.load)
    base = model  # the plain module, for state_dict, before torch.compile wraps it
    print("parameters", sum(p.numel() for p in model.parameters()))
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    warmup = max(10, args.steps // 20)
    if args.compile:
        model = torch.compile(model)
        for _ in range(2):  # compile before the clock starts; gradients dropped, no optimizer step
            xs, ys = windows(train, args.batch, args.block, device)
            F.cross_entropy(model(xs).view(-1, len(vocab_bytes)), ys.view(-1)).backward()
        model.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.time()
    eval_seconds = 0.0
    val_loss = 0.0
    for step in range(args.steps):
        xs, ys = windows(train, args.batch, args.block, device)
        set_lr(opt, cosine_schedule(step, args.steps, warmup, args.lr, 0.1))
        loss = F.cross_entropy(model(xs).view(-1, len(vocab_bytes)), ys.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            if device == "cuda":
                torch.cuda.synchronize()
            eval_started = time.time()
            val_loss = evaluate(model, val, args.batch, args.block, 8, device)
            eval_seconds += time.time() - eval_started
            print(f"step {step + 1}/{args.steps} train loss {loss.item():.4f} val loss {val_loss:.4f} {time.time() - started:.1f} s", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - started - eval_seconds
    if args.steps == 0:
        val_loss = evaluate(model, val, args.batch, args.block, 8, device)
        print(f"val loss {val_loss:.4f}")
    if args.save:
        torch.save(base.state_dict(), args.save)
        print("saved the parameters to", args.save)
    print("--- sample ---")
    print(sample(model, val, 600, 0.8, vocab_bytes, device))
    print("---")
    summary("tiny_shakespeare", device, seconds, args.steps * args.batch * args.block / seconds, "tokens/s", "val_loss", val_loss,
            "compiled" if args.compile else "eager")


if __name__ == "__main__":
    main()
