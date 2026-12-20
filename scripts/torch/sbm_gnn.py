"""PyTorch twin of examples/sbm_gnn: the same two-layer GraphSAGE-mean network on the graph the Rattle
example generated (read from its RTD files), Adam with the same cosine schedule, and the test accuracy.

    python3 scripts/torch/sbm_gnn.py DATA_DIR [--epochs 200] [--hidden 64] [--lr 1e-2] [--device cuda] [--compile]
                                      [--save state_dict.pt] [--load state_dict.pt]

DATA_DIR is the Rattle example's --out folder, which holds src.rtd, dst.rtd, features.rtd, labels.rtd
and train.rtd. `--save` and `--load` write and read the model's state_dict; scripts/torch/export_weights.py
converts one to and from an ml-with-rattle checkpoint, and `--load X --epochs 0` only measures the accuracy.
"""
import argparse
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rtd
from common import cosine_schedule, set_lr, summary


class SageLayer(nn.Module):
    """W_self h_i + W_neigh mean_{j -> i} h_j + b: a gather along the edges, an index_add_ (scatter-add)
    at their destinations, and a scale by 1 / in-degree."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_w = nn.Linear(in_dim, out_dim)
        self.neigh_w = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h, src, dst, inv_degree):
        summed = torch.zeros_like(h).index_add_(0, dst, h[src])
        return self.self_w(h) + self.neigh_w(summed * inv_degree[:, None])


class Gnn(nn.Module):
    def __init__(self, features, hidden, communities):
        super().__init__()
        self.layer1 = SageLayer(features, hidden)
        self.layer2 = SageLayer(hidden, communities)

    def forward(self, x, src, dst, inv_degree):
        return self.layer2(F.relu(self.layer1(x, src, dst, inv_degree)), src, dst, inv_degree)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    parser.add_argument("--save", default="", help="write the trained state_dict here (torch.save)")
    parser.add_argument("--load", default="", help="start from this state_dict; with no training steps, only evaluate")
    args = parser.parse_args()
    torch.manual_seed(1)
    device = args.device
    d = args.data_dir
    src = torch.from_numpy(rtd.read(f"{d}/src.rtd")).long().to(device)
    dst = torch.from_numpy(rtd.read(f"{d}/dst.rtd")).long().to(device)
    x = torch.from_numpy(rtd.read(f"{d}/features.rtd")).to(device)
    labels = torch.from_numpy(rtd.read(f"{d}/labels.rtd")).long().to(device)
    train = torch.from_numpy(rtd.read(f"{d}/train.rtd")).long().to(device)
    nodes, features = x.shape
    communities = int(labels.max().item()) + 1
    degree = torch.zeros(nodes, device=device).index_add_(0, dst, torch.ones(dst.shape[0], device=device))
    inv_degree = 1.0 / degree.clamp(min=1.0)
    in_train = torch.zeros(nodes, dtype=torch.bool, device=device)
    in_train[train] = True
    test = (~in_train).nonzero().squeeze(1)
    print(f"graph: {nodes} nodes in {communities} blocks, {src.shape[0]} directed edges; {train.shape[0]} training nodes")
    model = Gnn(features, args.hidden, communities).to(device)
    if args.load:
        model.load_state_dict(torch.load(args.load, map_location=device))
        print("loaded the parameters from", args.load)
    base = model  # the plain module, for state_dict, before torch.compile wraps it
    print("parameters", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    warmup = max(10, args.epochs // 20)

    def accuracies(logits):
        predicted = logits.argmax(dim=1)
        return (predicted[train] == labels[train]).float().mean().item(), (predicted[test] == labels[test]).float().mean().item()

    if args.compile:
        model = torch.compile(model)
        for _ in range(2):  # compile before the clock starts; gradients dropped, no optimizer step
            F.cross_entropy(model(x, src, dst, inv_degree)[train], labels[train]).backward()
        model.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.time()
    train_accuracy = test_accuracy = 0.0
    for epoch in range(args.epochs):
        set_lr(opt, cosine_schedule(epoch, args.epochs, warmup, args.lr, 0.05))
        logits = model(x, src, dst, inv_degree)
        loss = F.cross_entropy(logits[train], labels[train])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (epoch + 1) % 20 == 0 or epoch + 1 == args.epochs:
            train_accuracy, test_accuracy = accuracies(logits.detach())
            print(f"gnn epoch {epoch + 1}/{args.epochs} loss {loss.item():.4f} train acc {100 * train_accuracy:.2f}% test acc {100 * test_accuracy:.2f}% {time.time() - started:.1f} s", flush=True)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - started
    with torch.no_grad():
        train_accuracy, test_accuracy = accuracies(model(x, src, dst, inv_degree))
    print(f"gnn train acc {100 * train_accuracy:.2f}% test acc {100 * test_accuracy:.2f}%")
    if args.save:
        torch.save(base.state_dict(), args.save)
        print("saved the parameters to", args.save)
    messages = args.epochs * src.shape[0] * 2
    summary("sbm_gnn", device, seconds, messages / seconds if args.epochs else 0.0, "edges/s", "test_accuracy", test_accuracy,
            "compiled" if args.compile else "eager")


if __name__ == "__main__":
    main()
