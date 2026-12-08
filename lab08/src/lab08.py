import copy
import io
import platform
import random
import statistics
import time
import warnings
from importlib.metadata import version as pkg_version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

warnings.filterwarnings("ignore")

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
LAB07_MODELS = ROOT.parent / "lab07" / "results" / "models"
DATA = ROOT.parent / "data"
MODELS.mkdir(parents=True, exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def select_backend():
    supported = torch.backends.quantized.supported_engines
    wanted = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
    backend = wanted if wanted in supported else supported[0]
    torch.backends.quantized.engine = backend
    return backend, wanted, supported


def print_versions(backend, wanted, supported):
    lines = [f"python=={platform.python_version()}"]
    for p in ["torch", "torchvision", "numpy", "pandas", "matplotlib", "onnx", "onnxruntime"]:
        lines.append(f"{p}=={pkg_version(p)}")
    lines += [f"cpu={platform.processor()}", f"quantized_engines_supported={supported}",
              f"backend_for_this_cpu={wanted}", f"backend_used={backend}"]
    (RESULTS / "versions.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cnn(c1, c2, hidden):
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(c2 * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def load(name, c1, c2, hidden):
    model = cnn(c1, c2, hidden)
    model.load_state_dict(torch.load(LAB07_MODELS / name, map_location="cpu"))
    return model.eval()


def get_data():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train = datasets.FashionMNIST(str(DATA), train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(str(DATA), train=False, download=True, transform=tf)
    return train, test


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    return sum((model(x).argmax(1) == y).sum().item() for x, y in loader) / len(loader.dataset)


def size_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1024


def timeit(fn, warmup=20, runs=200):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


@torch.no_grad()
def latency_ms(model, x):
    model.eval()
    return timeit(lambda: model(x))


def measure(name, model, test_loader, x1, xb, backend="-"):
    row = {"variant": name, "accuracy": accuracy(model, test_loader), "size_kb": size_kb(model),
           "latency_b1_ms": latency_ms(model, x1), "latency_b256_ms": latency_ms(model, xb), "backend": backend}
    print(row)
    return row


# ===== Task 1 =====
def quantize_tensor(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = w.abs().max(1, keepdim=True).values / qmax
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q, q * scale


def manual_quantization(w):
    rows = []
    for bits in [8, 4, 2]:
        for per_channel in [False, True]:
            q, w_hat = quantize_tensor(w, bits, per_channel)
            rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                         "mse": (w - w_hat).pow(2).mean().item(),
                         "max_abs_err": (w - w_hat).abs().max().item()})
    return pd.DataFrame(rows)


# ===== Task 2 =====
def dynamic_quant(model):
    return tq.quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8).eval()


# ===== Task 3 =====
class QuantCNN(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.quant = tq.QuantStub()
        self.body = copy.deepcopy(body)
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        return self.dequant(self.body(self.quant(x)))


@torch.no_grad()
def static_quant(model, calib_loader, backend):
    m = QuantCNN(model).eval()
    tq.fuse_modules(m.body, [["0", "1"], ["3", "4"], ["7", "8"]], inplace=True)
    m.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(m, inplace=True)
    for x, _ in calib_loader:
        m(x)
    tq.convert(m, inplace=True)
    return m.eval()


# ===== Task 4 =====
def export_onnx(model, path, x):
    batch = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(model, (x,), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_shapes=({0: batch},), dynamo=True, external_data=False, verbose=False)
    onnx.checker.check_model(onnx.load(str(path)))


@torch.no_grad()
def validate_onnx(model, sess, loader):
    max_diff, correct = 0.0, 0
    for x, y in loader:
        ref = model(x).numpy()
        out = sess.run(None, {"input": x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(ref - out).max()))
        correct += int((out.argmax(1) == y.numpy()).sum())
    return {"max_abs_diff": max_diff, "within_1e-4": max_diff < 1e-4, "ort_accuracy": correct / len(loader.dataset)}


# ===== Task 5 =====
def plot_tradeoffs(table):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for _, r in table.iterrows():
        for a, col in [(ax[0], "latency_b1_ms"), (ax[1], "size_kb")]:
            a.scatter(r[col], r.accuracy, s=50)
            a.annotate(r.variant, (r[col], r.accuracy), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax[0].set_xlabel("latency, batch 1 (ms)")
    ax[1].set_xlabel("size (KB, log)")
    ax[1].set_xscale("log")
    for a in ax:
        a.set_ylabel("test accuracy")
        a.grid(alpha=.3)
    ax[0].set_title("Accuracy vs latency")
    ax[1].set_title("Accuracy vs size")
    plt.tight_layout()
    plt.savefig(RESULTS / "variants_tradeoff.png", dpi=150)
    plt.close()


def main():
    set_seed()
    backend, wanted, supported = select_backend()
    print_versions(backend, wanted, supported)
    train_ds, test_ds = get_data()
    test_loader = DataLoader(test_ds, batch_size=1000)
    x1 = test_ds[0][0].unsqueeze(0)
    xb = torch.stack([test_ds[i][0] for i in range(256)])

    baseline = load("baseline.pt", 32, 64, 300)
    pruned = load("pruned_global_90.pt", 32, 64, 300)
    distilled = load("student_distilled.pt", 16, 32, 64)

    # ===== Task 1 =====
    print("\n=== Task 1 ===")
    manual = manual_quantization(baseline[7].weight.detach())
    manual.to_csv(RESULTS / "manual_quant.csv", index=False)
    print(manual.to_string(index=False))

    # ===== Task 2 =====
    print("\n=== Task 2 ===")
    base_row = measure("baseline", baseline, test_loader, x1, xb)
    dyn_row = measure("dynamic quant", dynamic_quant(baseline), test_loader, x1, xb, backend)
    pd.DataFrame([base_row, dyn_row]).to_csv(RESULTS / "dynamic_quant.csv", index=False)

    # ===== Task 3 =====
    print("\n=== Task 3 ===")
    idx = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(SEED))[:500].tolist()
    calib_loader = DataLoader(Subset(train_ds, idx), batch_size=50)
    static_row = measure("static quant", static_quant(baseline, calib_loader, backend), test_loader, x1, xb, backend)
    pd.DataFrame([base_row, static_row]).to_csv(RESULTS / "static_quant.csv", index=False)

    # ===== Task 4 =====
    print("\n=== Task 4 ===")
    path = MODELS / "baseline.onnx"
    export_onnx(baseline, path, x1)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_row = {**validate_onnx(baseline, sess, test_loader),
                "torch_b1_ms": base_row["latency_b1_ms"], "ort_b1_ms": timeit(lambda: sess.run(None, {"input": x1.numpy()})),
                "torch_b256_ms": base_row["latency_b256_ms"], "ort_b256_ms": timeit(lambda: sess.run(None, {"input": xb.numpy()}))}
    pd.DataFrame([onnx_row]).to_csv(RESULTS / "onnx_validation.csv", index=False)
    print(onnx_row)

    # ===== Task 5 =====
    print("\n=== Task 5 ===")
    rows = [base_row,
            measure("pruned", pruned, test_loader, x1, xb),
            measure("distilled", distilled, test_loader, x1, xb),
            dyn_row, static_row,
            measure("pruned+quant", static_quant(pruned, calib_loader, backend), test_loader, x1, xb, backend),
            measure("distilled+quant", static_quant(distilled, calib_loader, backend), test_loader, x1, xb, backend)]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "variants.csv", index=False)
    print(table.to_string(index=False))
    plot_tradeoffs(table)


if __name__ == "__main__":
    main()
