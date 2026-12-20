"""A PyTorch reference of examples/mnist_flow: the same ViT, conditioning, flow-matching objective,
optimizer and schedule, so the Rattle run's loss curve and samples can be compared against it.

    python3 scripts/torch_reference.py IDX_DIR OUT_DIR [--epochs 3] [--batch 256] [--compile] [--tf32]
"""
import argparse
import math
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_idx(path):
    with open(path, "rb") as f:
        data = f.read()
    zero, code, ndim = struct.unpack(">HBB", data[:4])
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data[4 + 4 * ndim:], dtype=np.uint8).reshape(dims)


def time_features(t, count=128):
    half = count // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    angles = (t * 1000.0)[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class Modulation(nn.Module):
    """adaLN-Zero: one zero-initialized Linear gives `count` modulation vectors side by side."""

    def __init__(self, dim, count):
        super().__init__()
        self.proj = nn.Linear(dim, count * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond):
        return self.proj(cond).chunk(self.proj.out_features // cond.shape[-1], dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale)[:, None, :] + shift[:, None, :]


class Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)  # q, k and v in one matmul
        self.o = nn.Linear(dim, dim)
        self.heads = heads
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.up = nn.Linear(dim, 2 * hidden)
        self.down = nn.Linear(hidden, dim)
        self.adaln = Modulation(dim, 6)  # shift1, scale1, gate1, shift2, scale2, gate2

    def attention(self, x):
        b, t, d = x.shape
        h = self.heads
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // h)
        out = scores.softmax(dim=-1) @ v
        return self.o(out.transpose(1, 2).reshape(b, t, d))

    def forward(self, h, cond):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(cond)
        h = h + gate1[:, None, :] * self.attention(modulate(self.norm1(h), shift1, scale1))
        up = self.up(modulate(self.norm2(h), shift2, scale2))
        a, g = up.chunk(2, dim=-1)
        h = h + gate2[:, None, :] * self.down(a * torch.sigmoid(g))
        return h


class FlowVit(nn.Module):
    def __init__(self, image=28, patch=4, dim=192, depth=6, heads=4, hidden=384, classes=10, time_feats=128):
        super().__init__()
        self.patch, self.image, self.classes = patch, image, classes
        tokens = (image // patch) ** 2
        self.patch_embed = nn.Linear(patch * patch, dim)
        self.position = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(time_feats, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.class_embed = nn.Embedding(classes + 1, dim)
        nn.init.normal_(self.class_embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, hidden) for _ in range(depth))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod_out = Modulation(dim, 2)
        self.out = nn.Linear(dim, patch * patch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, y):
        p = self.patch
        b = x.shape[0]
        patches = x.unfold(2, p, p).unfold(3, p, p).reshape(b, -1, p * p)  # [b, tokens, p*p]
        h = self.patch_embed(patches) + self.position[None]
        cond = F.silu(self.time_mlp(time_features(t)) + self.class_embed(y))
        for block in self.blocks:
            h = block(h, cond)
        shift, scale = self.mod_out(cond)
        out = self.out(modulate(self.norm_out(h), shift, scale))  # [b, tokens, p*p]
        n = self.image // p
        out = out.view(b, n, n, p, p).permute(0, 1, 3, 2, 4).reshape(b, 1, self.image, self.image)
        return out


def cosine(step, total, warmup, peak, floor=0.05):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def sample(model, labels, steps=50, cfg=2.5, device="cuda"):
    n = labels.shape[0]
    x = torch.randn(n, 1, 28, 28, device=device)
    null = torch.full_like(labels, model.classes)
    dt = 1.0 / steps
    for s in range(steps):
        t = torch.full((n,), s * dt, device=device)
        v = model(x, t, labels)
        if cfg != 1.0:
            v_null = model(x, t, null)
            v = v_null + cfg * (v - v_null)
        x = x + dt * v
    return x.clamp(-1, 1)


def save_grid(images, path, rows=10, cols=10):
    from PIL import Image
    images = ((images.squeeze(1).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    h = w = 28
    canvas = np.full((rows * (h + 2), cols * (w + 2)), 255, dtype=np.uint8)
    for i in range(min(rows * cols, images.shape[0])):
        r, c = divmod(i, cols)
        canvas[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = images[i]
    Image.fromarray(canvas).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("idx_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    parser.add_argument("--tf32", action="store_true", help="let cuBLAS use TF32 tensor cores for matmuls, as mnist_flow --tf32 1 does")
    args = parser.parse_args()
    torch.manual_seed(1)
    device = "cuda"
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    images = read_idx(f"{args.idx_dir}/train-images-idx3-ubyte").astype(np.float32) / 127.5 - 1.0
    labels = read_idx(f"{args.idx_dir}/train-labels-idx1-ubyte").astype(np.int64)
    x_all = torch.from_numpy(images).to(device)[:, None]
    y_all = torch.from_numpy(labels).to(device)
    model = FlowVit().to(device)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    steps_per_epoch = x_all.shape[0] // args.batch
    total = args.epochs * steps_per_epoch
    warmup = max(10, total // 20)
    if args.compile:
        model = torch.compile(model)
        for _ in range(2):  # compile before the clock starts; gradients dropped, no optimizer step
            x1, y = x_all[:args.batch], y_all[:args.batch]
            t = torch.rand(x1.shape[0], device=device)
            x0 = torch.randn_like(x1)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
            F.mse_loss(model(xt, t, y), x1 - x0).backward()
        model.zero_grad(set_to_none=True)
    log = open(f"{args.out_dir}/torch_loss.csv", "w")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.time()
    sample_seconds = 0.0
    step = 0
    for epoch in range(args.epochs):
        perm = torch.randperm(x_all.shape[0], device=device)
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            x1 = x_all[idx]
            y = y_all[idx].clone()
            y[torch.rand(y.shape[0], device=device) < 0.1] = 10
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=device)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
            lr = cosine(step, total, warmup, args.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            loss = F.mse_loss(model(xt, t, y), x1 - x0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            log.write(f"{step},{loss.item():.6f}\n")
            if (step + 1) % 50 == 0:
                print(f"step {step + 1}/{total} epoch {epoch + 1} loss {loss.item():.4f} lr {lr:.2e} {time.time() - started:.0f}s", flush=True)
            step += 1
        model.eval()
        torch.cuda.synchronize()
        sample_started = time.time()
        labels_grid = torch.arange(10, device=device).repeat_interleave(10)
        save_grid(sample(model, labels_grid), f"{args.out_dir}/torch_samples_epoch_{epoch + 1:02d}.png")
        sample_seconds += time.time() - sample_started
        model.train()
    log.close()
    torch.cuda.synchronize()
    seconds = time.time() - started - sample_seconds
    print(f"summary example=mnist_flow device=cuda seconds={seconds:.1f} throughput={total * args.batch / seconds:.0f} unit=images/s "
          f"peak_mib={torch.cuda.max_memory_allocated() / 1048576.0:.0f} metric=final_loss value={loss.item():.4f} "
          f"variant={'compiled' if args.compile else 'eager'}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
