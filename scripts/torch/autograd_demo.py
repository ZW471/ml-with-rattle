"""PyTorch twin of examples/autograd_demo: the same toy graph (linear, SiLU, LayerNorm scale, linear,
softmax, MSE), a finite-difference check of every gradient, and the time per forward + backward.

    python3 scripts/torch/autograd_demo.py [--iterations 1000] [--compile]
"""
import argparse
import time

import torch
import torch.nn.functional as F


def loss_of(params, x, target):
    w1, b1, gamma, w2 = params
    h = F.silu(x @ w1 + b1)
    n = F.layer_norm(h, (h.shape[1],), eps=1e-5) * gamma
    y = torch.softmax(n @ w2, dim=1)
    return F.mse_loss(y, target)


def run(device, iterations, params, x, target, fn=loss_of):
    params = [p.detach().to(device).requires_grad_(True) for p in params]
    x, target = x.to(device), target.to(device)
    for _ in range(2):  # warm-up (and compilation, with --compile)
        fn(params, x, target).backward()
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.time()
    for _ in range(iterations):
        for p in params:
            p.grad = None
        fn(params, x, target).backward()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--compile", action="store_true", help="time a torch.compile'd loss function")
    args = parser.parse_args()
    torch.manual_seed(7)
    x = torch.rand(4, 3) * 2 - 1
    target = torch.rand(4, 4)
    target = target / target.sum(dim=1, keepdim=True)
    params = [torch.rand(3, 5) * 1.6 - 0.8, torch.rand(5) * 0.6 - 0.3, torch.rand(5) + 0.5, torch.rand(5, 4) * 1.6 - 0.8]
    params = [p.requires_grad_(True) for p in params]
    loss = loss_of(params, x, target)
    print(f"loss = {loss.item():.6f}")
    loss.backward()
    eps = 1e-3
    worst = 0.0
    for name, p in zip(["w1", "b1", "gamma", "w2"], params):
        analytic = p.grad.clone()
        numeric = torch.zeros_like(p)
        flat = p.data.view(-1)
        for k in range(flat.numel()):
            old = flat[k].item()
            flat[k] = old + eps
            lp = loss_of(params, x, target).item()
            flat[k] = old - eps
            lm = loss_of(params, x, target).item()
            flat[k] = old
            numeric.view(-1)[k] = (lp - lm) / (2 * eps)
        rel = ((analytic - numeric).abs() / (1e-6 + torch.maximum(analytic.abs(), numeric.abs()))).max().item()
        worst = max(worst, rel)
        print(f"  {name:<5} {p.numel():>3} values: max |analytic - numeric| = {(analytic - numeric).abs().max().item():.2e}, max relative = {rel:.2e}")
    print("gradient check", "passed" if worst < 2e-2 else "FAILED")
    fn = torch.compile(loss_of) if args.compile else loss_of
    variant = "compiled" if args.compile else "eager"
    cpu_seconds = run("cpu", args.iterations, params, x, target, fn)
    print(f"CPU: {args.iterations} iterations of forward + backward in {cpu_seconds:.3f} s ({1e6 * cpu_seconds / args.iterations:.1f} us each)")
    print(f"summary example=autograd_demo device=cpu seconds={cpu_seconds:.3f} throughput={args.iterations / cpu_seconds:.0f} unit=iterations/s peak_mib=0 metric=max_relative_error value={worst:.2e} variant={variant}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        cuda_seconds = run("cuda", args.iterations, params, x, target, fn)
        print(f"CUDA: {args.iterations} iterations of forward + backward in {cuda_seconds:.3f} s ({1e6 * cuda_seconds / args.iterations:.1f} us each)")
        print(f"summary example=autograd_demo device=cuda seconds={cuda_seconds:.3f} throughput={args.iterations / cuda_seconds:.0f} unit=iterations/s "
              f"peak_mib={torch.cuda.max_memory_allocated() / 1048576.0:.1f} metric=max_relative_error value={worst:.2e} variant={variant}")


if __name__ == "__main__":
    main()
