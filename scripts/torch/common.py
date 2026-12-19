"""Shared pieces of the PyTorch comparison scripts: MNIST IDX reading, the learning-rate schedule the
Rattle examples use, and the summary line that the README tables are built from."""
import math
import struct

import numpy as np
import torch


def read_idx(path):
    with open(path, "rb") as f:
        data = f.read()
    _zero, _code, ndim = struct.unpack(">HBB", data[:4])
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data[4 + 4 * ndim:], dtype=np.uint8).reshape(dims)


def load_mnist(idx_dir, device):
    """Images scaled to [-1, 1] as [n, 784] and labels as int64, for the train and test sets."""
    out = {}
    for split, prefix in (("train", "train"), ("test", "t10k")):
        images = read_idx(f"{idx_dir}/{prefix}-images-idx3-ubyte").astype(np.float32) / 127.5 - 1.0
        labels = read_idx(f"{idx_dir}/{prefix}-labels-idx1-ubyte").astype(np.int64)
        out[split] = (torch.from_numpy(images.reshape(len(images), -1)).to(device), torch.from_numpy(labels).to(device))
    return out


def cosine_schedule(step, total, warmup, peak, floor):
    """Linear warmup, then cosine decay to floor * peak (the same as rt_nn::cosine_schedule)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def peak_mib(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1048576.0
    return 0.0


def summary(example, device, seconds, throughput, unit, metric, value, variant="eager"):
    print(f"summary example={example} device={device} seconds={seconds:.1f} throughput={throughput:.0f} unit={unit} "
          f"peak_mib={peak_mib(device):.0f} metric={metric} value={value:.4f} variant={variant}", flush=True)
