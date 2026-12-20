"""PyTorch twin of examples/bench: square matmuls, an attention layer's forward + backward, and an
MLP training step, on the CPU (32 threads, like rt_tensor's cap) and on CUDA. Plain fp32, explicit
attention; --compile wraps the matmul, the attention layer and the MLP in torch.compile.

    python3 scripts/torch/bench.py [--sizes 256,512,1024,2048,4096] [--cpu-max 2048] [--repeats 5] [--compile]
"""
import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def fmt_ms(seconds):
    """Milliseconds with three significant digits for small times, like the Rattle bench."""
    ms = seconds * 1e3
    if ms < 1.0:
        return f"{ms:.3f} ms"
    if ms < 10.0:
        return f"{ms:.2f} ms"
    return f"{ms:.1f} ms"


def best_of(fn, repeats, device):
    fn()
    fn()  # two warm-up calls, enough for torch.compile to build its graphs
    sync(device)
    best = float("inf")
    for _ in range(repeats):
        started = time.time()
        fn()
        sync(device)
        best = min(best, time.time() - started)
    return best


def time_gemm(n, device, repeats):
    a = torch.rand(n, n, device=device) * 2 - 1
    b = torch.rand(n, n, device=device) * 2 - 1
    product = maybe_compile(lambda x, y: x @ y)
    return best_of(lambda: product(a, b), repeats, device)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)  # q, k and v in one matmul
        self.o = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):
        b, t, d = x.shape
        h = self.heads
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        weights = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // h), dim=-1)
        return self.o((weights @ v).transpose(1, 2).reshape(b, t, d))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)  # q, k and v in one matmul
        self.o = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):
        b, t, d = x.shape
        h = self.heads
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        weights = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // h), dim=-1)
        return self.o((weights @ v).transpose(1, 2).reshape(b, t, d))


COMPILE = False


def maybe_compile(model):
    """The model, or its torch.compile when --compile was given (the default mode, as in the other twins)."""
    return torch.compile(model) if COMPILE else model


def variant():
    return "compiled" if COMPILE else "eager"


def time_attention(batch, tokens, dim, heads, device, repeats):
    model = Attention(dim, heads).to(device)
    compiled = maybe_compile(model)
    x = (torch.rand(batch, tokens, dim, device=device) * 2 - 1).requires_grad_(True)

    def step():
        for p in model.parameters():
            p.grad = None
        compiled(x).sum().backward()

    return best_of(step, repeats, device)


def time_mlp_step(batch, device, repeats):
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    compiled = maybe_compile(model)
    x = torch.rand(batch, 784, device=device) * 2 - 1
    y = torch.randint(0, 10, (batch,), device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(compiled(x), y).backward()
        opt.step()

    return best_of(step, repeats, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="256,512,1024,2048,4096")
    parser.add_argument("--cpu-max", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--compile", action="store_true", help="torch.compile the matmul, the attention layer and the MLP")
    args = parser.parse_args()
    global COMPILE
    COMPILE = args.compile
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cuda = torch.cuda.is_available()
    print(f"CPU threads: {torch.get_num_threads()}; CUDA: {'yes' if cuda else 'no'}\n")
    print("| Benchmark | CPU | CUDA |\n|---|---|---|")
    for n in [int(s) for s in args.sizes.split(",")]:
        flops = 2.0 * n ** 3
        if n <= args.cpu_max:
            s = time_gemm(n, "cpu", 2 if n >= 2048 else args.repeats)
            print(f"bench gemm n={n} device=cpu variant={variant()} seconds={s:.5f} gflops={flops / s / 1e9:.1f}")
            cpu_text = f"{fmt_ms(s)}, {flops / s / 1e9:.0f} GFLOP/s"
        else:
            cpu_text = "skipped"
        if cuda:
            s = time_gemm(n, "cuda", args.repeats * 4)
            print(f"bench gemm n={n} device=cuda variant={variant()} seconds={s:.6f} gflops={flops / s / 1e9:.1f}")
            cuda_text = f"{fmt_ms(s)}, {flops / s / 1e9:.0f} GFLOP/s"
        else:
            cuda_text = "no device"
        print(f"| matmul {n} x {n} x {n} (f32) | {cpu_text} | {cuda_text} |")
    cpu_attention = time_attention(64, 128, 256, 4, "cpu", 2)
    print(f"bench attention device=cpu variant={variant()} seconds={cpu_attention:.5f}")
    if cuda:
        s = time_attention(64, 128, 256, 4, "cuda", args.repeats * 4)
        print(f"bench attention device=cuda variant={variant()} seconds={s:.6f}")
        cuda_attention = fmt_ms(s)
    else:
        cuda_attention = "no device"
    print(f"| attention forward + backward, [64, 128, 256], 4 heads | {fmt_ms(cpu_attention)} | {cuda_attention} |")
    cpu_step = time_mlp_step(256, "cpu", 3)
    print(f"bench mlp_step device=cpu variant={variant()} seconds={cpu_step:.5f}")
    if cuda:
        s = time_mlp_step(256, "cuda", args.repeats * 4)
        print(f"bench mlp_step device=cuda variant={variant()} seconds={s:.6f}")
        cuda_step = fmt_ms(s)
    else:
        cuda_step = "no device"
    print(f"| MLP 784-512-256-10 training step, batch 256 | {fmt_ms(cpu_step)} | {cuda_step} |")


if __name__ == "__main__":
    main()
