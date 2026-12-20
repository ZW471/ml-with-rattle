"""Converts the weights of a PyTorch twin (scripts/torch/*.py) to an ml-with-rattle checkpoint, and back.

    python3 scripts/torch/export_weights.py to-rattle MODEL state_dict.pt model.rtdb
    python3 scripts/torch/export_weights.py to-torch MODEL model.rtdb state_dict.pt
    python3 scripts/torch/export_weights.py show FILE          # the records of a .rtdb, or the keys of a .pt

MODEL is mnist_mlp, mnist_ae, tiny_shakespeare or sbm_gnn. The twins write their state_dict with `--save PATH`
and read one with `--load PATH`; the Rattle examples take the same two flags, and `--epochs 0` (or
`--steps 0` for the GPT) only evaluates what was loaded. So, for the MLP:

    python3 scripts/torch/mnist_mlp.py IDX_DIR --save mlp.pt
    python3 scripts/torch/export_weights.py to-rattle mnist_mlp mlp.pt mlp.rtdb
    bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --data data/mnist --out /tmp/mlp --load mlp.rtdb --epochs 0

How the mapping works. rt_nn has no parameter names: a checkpoint is an RTD bundle with one record per
parameter, "param.0", "param.1", ... in the order the model created them, each with its shape (see
rt_nn::checkpoint). For each model this file lists the PyTorch parameters in that order, with the layout
change each needs:

  - Linear: rt_nn keeps W as [in, out] and computes x W; PyTorch keeps weight as [out, in]. Transpose.
    Biases are [out] on both sides.
  - LayerNorm: weight then bias, both [dim]: unchanged (rt_nn's gamma and beta).
  - Embedding: the table [count, dim]: unchanged.
  - Attention: the fused qkv Linear (dim -> 3 dim, columns [q | k | v], each head a contiguous block of
    dim / heads columns) then the output Linear. The twins use the same fused layout, so only the Linear
    rule applies.
  - GluMlp: the up Linear (dim -> 2 hidden; the first half is the value, the second the gate, as F.glu)
    then the down Linear.
  - The GPT's position embedding is a parameter [block, dim] in PyTorch and flat [block * dim] in rt_nn.
    Flatten (row-major, so the orders agree).

To convert another model, write its list in the same way: the twin's parameter names in the order the
Rattle model calls `g.param` (through its layers' `new`), with `T` for every Linear weight.
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rtd

T, SAME, FLAT = "transpose", "same", "flatten"


def linear(prefix):
    return [(prefix + ".weight", T), (prefix + ".bias", SAME)]


def layernorm(prefix):
    return [(prefix + ".weight", SAME), (prefix + ".bias", SAME)]


def mnist_mlp(_depth):
    """examples/mnist_mlp: first, second, out (each a Linear with a bias)."""
    return linear("0") + linear("2") + linear("4")


def mnist_ae(_depth):
    """examples/mnist_ae: enc1, enc2, enc3, dec1, dec2, dec3."""
    spec = []
    for layer in ("0.0", "0.2", "0.4", "1.0", "1.2", "1.4"):
        spec += linear(layer)
    return spec


def tiny_shakespeare(depth):
    """examples/tiny_shakespeare: tokens, position, then per block norm1, attention (qkv, o), norm2,
    mlp (up, down); then the final norm and the head (no bias)."""
    spec = [("tokens.weight", SAME), ("position", FLAT)]
    for i in range(depth):
        block = "blocks.%d." % i
        spec += layernorm(block + "norm1") + linear(block + "qkv") + linear(block + "o")
        spec += layernorm(block + "norm2") + linear(block + "up") + linear(block + "down")
    spec += layernorm("norm") + [("head.weight", T)]
    return spec


def sbm_gnn(_depth):
    """examples/sbm_gnn: two GraphSAGE-mean layers, each a Linear with a bias for the node itself and a
    Linear without one for the neighbours' mean."""
    return linear("layer1.self_w") + [("layer1.neigh_w.weight", T)] + linear("layer2.self_w") + [("layer2.neigh_w.weight", T)]


MODELS = {"mnist_mlp": mnist_mlp, "mnist_ae": mnist_ae, "tiny_shakespeare": tiny_shakespeare, "sbm_gnn": sbm_gnn}


def depth_of_state_dict(state_dict):
    return len({key.split(".")[1] for key in state_dict if key.startswith("blocks.")})


def depth_of_bundle(bundle):
    # tokens, position, 12 per block, norm (2), head (1).
    return max(0, (len(bundle) - 5) // 12)


def to_rattle(model, state_path, out_path):
    import torch

    state_dict = torch.load(state_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise SystemExit("%s does not hold a state_dict (save one with model.state_dict())" % state_path)
    state_dict = {key[len("_orig_mod."):] if key.startswith("_orig_mod.") else key: value for key, value in state_dict.items()}
    spec = MODELS[model](depth_of_state_dict(state_dict))
    missing = [name for name, _ in spec if name not in state_dict]
    if missing:
        raise SystemExit("the state_dict lacks %s; is this the %s twin?" % (", ".join(missing), model))
    extra = [key for key in state_dict if key not in {name for name, _ in spec}]
    if extra:
        print("ignoring %s (not parameters of the Rattle model)" % ", ".join(extra))
    records = []
    for i, (name, kind) in enumerate(spec):
        array = state_dict[name].detach().cpu().float().numpy()
        if kind == T:
            array = array.T
        elif kind == FLAT:
            array = array.reshape(-1)
        records.append(("param.%d" % i, np.ascontiguousarray(array, dtype=np.float32)))
    rtd.write_bundle(out_path, records)
    print("wrote %s: %d tensors, %d values" % (out_path, len(records), sum(a.size for _, a in records)))


def to_torch(model, bundle_path, out_path):
    import torch

    bundle = rtd.read_bundle(bundle_path)
    spec = MODELS[model](depth_of_bundle(bundle))
    if len(bundle) != len(spec):
        raise SystemExit("%s holds %d tensors, but the %s twin has %d parameters" % (bundle_path, len(bundle), model, len(spec)))
    state_dict = {}
    for i, (name, kind) in enumerate(spec):
        record = "param.%d" % i
        if record not in bundle:
            raise SystemExit("%s has no record %s" % (bundle_path, record))
        array = bundle[record]
        if kind == T:
            array = array.T
        elif kind == FLAT:
            # The GPT's position table: [block * dim] back to [block, dim], dim from the token table.
            array = array.reshape(-1, bundle["param.0"].shape[1])
        state_dict[name] = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    torch.save(state_dict, out_path)
    print("wrote %s: %d parameters, %d values" % (out_path, len(state_dict), sum(v.numel() for v in state_dict.values())))


def show(path):
    if path.endswith(".pt") or path.endswith(".pth"):
        import torch

        for key, value in torch.load(path, map_location="cpu").items():
            print("%-32s %-10s %s" % (key, str(value.dtype).replace("torch.", ""), list(value.shape)))
        return
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"RTD1":
        array = rtd.decode(data)
        print("%-32s %-10s %s" % ("(one tensor)", array.dtype, list(array.shape)))
        return
    for name, array in rtd.decode_bundle(data).items():
        print("%-32s %-10s %s" % (name, array.dtype, list(array.shape)))


def main():
    parser = argparse.ArgumentParser(description="convert PyTorch twin weights to and from ml-with-rattle checkpoints")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("to-rattle", help="a twin's state_dict (.pt) to an RTD bundle (.rtdb)")
    p.add_argument("model", choices=sorted(MODELS))
    p.add_argument("state_dict")
    p.add_argument("out")
    p = commands.add_parser("to-torch", help="an RTD bundle (.rtdb) to a twin's state_dict (.pt)")
    p.add_argument("model", choices=sorted(MODELS))
    p.add_argument("bundle")
    p.add_argument("out")
    p = commands.add_parser("show", help="list the tensors of a .rtdb, .rtd or .pt file")
    p.add_argument("path")
    args = parser.parse_args()
    if args.command == "to-rattle":
        to_rattle(args.model, args.state_dict, args.out)
    elif args.command == "to-torch":
        to_torch(args.model, args.bundle, args.out)
    else:
        show(args.path)


if __name__ == "__main__":
    main()
