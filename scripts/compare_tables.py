"""Turns the `summary ...` lines of the example runs and their PyTorch twins into the markdown tables of
the README's comparison section.

    python3 scripts/compare_tables.py LOG_DIR

LOG_DIR holds rt_<example>.log and torch_<example>.log files (see scripts/host_run.sh and
scripts/torch/*.py), and optionally torchc_<example>.log files from the twins run with --compile
(summary lines with variant=compiled), shown as an extra "PyTorch (torch.compile)" row; each contains one or more lines like
`summary example=mnist_mlp device=cuda seconds=12.3 throughput=48000 unit=images/s peak_mib=21 metric=test_accuracy value=0.98`.
rt_bench.log, torch_bench.log and (optional) torchc_bench.log hold the `bench ...` lines of the benchmark
programs; they become the second table, with the compiled PyTorch runs as its last column.
"""
import glob
import os
import re
import sys

EXAMPLES = [
    ("mnist_flow", "ViT flow matching on MNIST, 30 epochs"),
    ("mnist_mlp", "MLP classifier on MNIST, 10 epochs"),
    ("mnist_ae", "2-d autoencoder on MNIST, 20 epochs"),
    ("tiny_shakespeare", "char-level GPT, 3,000 steps of 64 x 128 tokens"),
    ("autograd_demo", "toy graph, 1,000 forward + backward passes"),
]

METRIC_NAMES = {
    "final_loss": "final loss",
    "test_accuracy": "test accuracy",
    "test_mse": "test MSE",
    "val_loss": "validation loss",
    "max_relative_error": "max gradient error",
}


def parse(path):
    rows = []
    for line in open(path):
        if not line.startswith("summary "):
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        rows.append(fields)
    return rows


def fmt_seconds(seconds):
    return f"{seconds:.2f} s" if seconds < 1.0 else f"{seconds:.1f} s"


def fmt_peak(mib):
    """Peak device memory: whole MiB when large, KiB when under one MiB."""
    if mib >= 10:
        return f"{mib:,.0f} MiB"
    if mib >= 1:
        return f"{mib:.1f} MiB"
    return f"{mib * 1024:.0f} KiB"


def fmt_metric(name, value):
    v = float(value)
    if name == "test_accuracy":
        return f"{100 * v:.2f}%"
    if name == "max_relative_error":
        return f"{v:.1e}"
    return f"{v:.3f}"


def main():
    log_dir = sys.argv[1]
    print("| Example | Implementation | Wall time | Throughput | Peak device memory | Result |")
    print("|---|---|---|---|---|---|")
    for example, title in EXAMPLES:
        for impl, prefix, variant in (("Rattle", "rt", None), ("PyTorch", "torch", "eager"),
                                      ("PyTorch (torch.compile)", "torchc", "compiled")):
            path = f"{log_dir}/{prefix}_{example}.log"
            if not os.path.exists(path):
                if prefix != "torchc":  # the compiled runs are optional
                    print(f"| {title} | {impl} | (no log) | | | |")
                continue
            rows = [r for r in parse(path) if r.get("device", "").lower() == "cuda"
                    and (variant is None or r.get("variant", "eager") == variant)]
            if not rows:
                print(f"| {title} | {impl} | (no summary) | | | |")
                continue
            r = rows[-1]
            metric = METRIC_NAMES.get(r["metric"], r["metric"])
            print(f"| {title} | {impl} | {fmt_seconds(float(r['seconds']))} | {float(r['throughput']):,.0f} {r['unit']} | "
                  f"{fmt_peak(float(r['peak_mib']))} | {metric} {fmt_metric(r['metric'], r['value'])} |")
    # The benchmark table: Rattle and PyTorch side by side, the compiled PyTorch runs as a last column.
    print()
    print(bench_table(log_dir))


BENCHES = [
    ("gemm", "256"), ("gemm", "512"), ("gemm", "1024"), ("gemm", "2048"), ("gemm", "4096"),
    ("attention", None), ("mlp_step", None),
]
BENCH_TITLES = {
    "gemm": "matmul {n} x {n} x {n}",
    "attention": "attention forward + backward, [64, 128, 256], 4 heads",
    "mlp_step": "MLP 784-512-256-10 training step, batch 256",
}


def fmt_ms(seconds):
    ms = seconds * 1e3
    if ms < 1.0:
        return f"{ms:.3f} ms"
    if ms < 10.0:
        return f"{ms:.2f} ms"
    return f"{ms:.1f} ms"


def bench_cell(rows, kind, n, device):
    """The cell for one benchmark on one device: time, and for a matmul its rate; 'skipped' if the log has none."""
    for r in rows:
        if r.get("kind") == kind and r.get("device", "").lower() == device and (n is None or r.get("n") == n):
            text = fmt_ms(float(r["seconds"]))
            if "gflops" in r:
                text += f", {float(r['gflops']):,.0f} GFLOP/s"
            return text
    return "skipped"


def parse_bench(path):
    rows = []
    for line in open(path):
        if not line.startswith("bench "):
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        fields["kind"] = line.split()[1]
        rows.append(fields)
    return rows


def bench_table(log_dir):
    """The side-by-side table of examples/bench and scripts/torch/bench.py (torchc_bench.log, from --compile, is optional)."""
    logs = {}
    for prefix in ("rt", "torch", "torchc"):
        path = f"{log_dir}/{prefix}_bench.log"
        if os.path.exists(path):
            logs[prefix] = parse_bench(path)
    columns = [("Rattle CPU", "rt", "cpu"), ("Rattle CUDA", "rt", "cuda"),
               ("PyTorch CPU (eager)", "torch", "cpu"), ("PyTorch CUDA (eager)", "torch", "cuda")]
    if "torchc" in logs:
        columns.append(("PyTorch CUDA (torch.compile)", "torchc", "cuda"))
    lines = ["| Benchmark | " + " | ".join(c[0] for c in columns) + " |", "|---|" + "---|" * len(columns)]
    for kind, n in BENCHES:
        title = BENCH_TITLES[kind].format(n=n)
        cells = [bench_cell(logs.get(prefix, []), kind, n, device) for _, prefix, device in columns]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)

if __name__ == "__main__":
    main()
