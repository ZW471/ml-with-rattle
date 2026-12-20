"""PyTorch twin of examples/mnist_mlp: a 784-512-256-10 ReLU MLP, cross-entropy, Adam with the same
cosine schedule, test accuracy after each epoch.

    python3 scripts/torch/mnist_mlp.py IDX_DIR [--epochs 10] [--batch 256] [--lr 1e-3] [--device cuda] [--compile]
                                       [--save state_dict.pt] [--load state_dict.pt]

`--save` and `--load` write and read the model's state_dict; scripts/torch/export_weights.py converts one to
and from an ml-with-rattle checkpoint, and `--load X --epochs 0` only measures the test accuracy.
"""
import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import cosine_schedule, load_mnist, set_lr, summary


def accuracy(model, images, labels):
    correct = 0
    with torch.no_grad():
        for start in range(0, images.shape[0], 1000):
            logits = model(images[start:start + 1000])
            correct += (logits.argmax(dim=1) == labels[start:start + 1000]).sum().item()
    return correct / images.shape[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("idx_dir")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    parser.add_argument("--save", default="", help="write the trained state_dict here (torch.save)")
    parser.add_argument("--load", default="", help="start from this state_dict; with no training steps, only evaluate")
    args = parser.parse_args()
    torch.manual_seed(1)
    device = args.device
    data = load_mnist(args.idx_dir, device)
    x_train, y_train = data["train"]
    x_test, y_test = data["test"]
    model = nn.Sequential(nn.Linear(784, args.hidden), nn.ReLU(), nn.Linear(args.hidden, args.hidden // 2), nn.ReLU(),
                          nn.Linear(args.hidden // 2, 10)).to(device)
    if args.load:
        model.load_state_dict(torch.load(args.load, map_location=device))
        print("loaded the parameters from", args.load)
    base = model  # the plain module, for state_dict, before torch.compile wraps it
    print("parameters", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = x_train.shape[0] // args.batch
    total = args.epochs * steps_per_epoch
    warmup = max(10, total // 20)
    if args.compile:
        model = torch.compile(model)
        for b in range(2):  # compile before the clock starts; gradients dropped, no optimizer step
            F.cross_entropy(model(x_train[b * args.batch:(b + 1) * args.batch]), y_train[b * args.batch:(b + 1) * args.batch]).backward()
        model.zero_grad(set_to_none=True)
        accuracy(model, x_test[:1000], y_test[:1000])  # and the evaluation graph
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.time()
    step = 0
    test_accuracy = 0.0
    for epoch in range(args.epochs):
        perm = torch.randperm(x_train.shape[0], device=device)
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            set_lr(opt, cosine_schedule(step, total, warmup, args.lr, 0.05))
            loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        test_accuracy = accuracy(model, x_test, y_test)
        print(f"epoch {epoch + 1}/{args.epochs} loss {loss.item():.4f} test acc {100 * test_accuracy:.2f}% {time.time() - started:.1f} s", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - started
    if args.epochs == 0:
        test_accuracy = accuracy(model, x_test, y_test)
        print(f"test acc {100 * test_accuracy:.2f}%")
    if args.save:
        torch.save(base.state_dict(), args.save)
        print("saved the parameters to", args.save)
    summary("mnist_mlp", device, seconds, total * args.batch / seconds, "images/s", "test_accuracy", test_accuracy,
            "compiled" if args.compile else "eager")


if __name__ == "__main__":
    main()
