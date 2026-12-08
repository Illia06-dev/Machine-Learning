# Lab 5 — Frameworks and automatic differentiation

## 1. Goal
Build a scalar automatic-differentiation engine, verify it against PyTorch autograd and numerical gradients, train a
tiny network with it on `make_moons` and compare its speed with PyTorch, then inspect a PyTorch graph, compare eager
and traced execution and measure the cost of non-contiguous tensors.

## 2. Method
- **Engine (`Value`):** stores `data`, `grad`, parent nodes `_prev`, op name `_op` and a local derivative rule
  `_backward`, created during the forward pass. Ops: `+`, `*`, `**k`, `relu` (+ `sigmoid`, `log` for BCE; `-` and
  `/` are built from them). Every op creates a node linked to its parents, so the forward pass builds the graph.
- **Backward:** topological sort (iterative DFS) → output grad = 1 → nodes visited in reverse topological order →
  every rule uses `+=`, so gradients are accumulated, not overwritten.
- **Gradient check:** f = ((a*b + c)**2).relu().sum() on vectors of length 5 (float64), compared with PyTorch
  autograd and with central differences (h = 1e-6).
- **make_moons:** `make_moons(n_samples=1000, noise=0.1, random_state=42)`, network 2 → 8 (ReLU) → 1 (sigmoid), BCE,
  full-batch SGD lr = 0.5, 100 epochs; the same model in PyTorch. One warm-up run, then median of 5 runs.
- **PyTorch inspection:** model Linear(64,256)–ReLU–Linear(256,256)–ReLU–Linear(256,1); `grad_fn` graph and
  `torch.fx.symbolic_trace`; eager vs `torch.jit.trace` (10 warm-up calls, median of 50); shape / dtype / stride /
  contiguity of a 4096×4096 tensor and its transpose, timing of operations on both layouts.
- Seed 42. Versions: `results/versions.txt`. Full output: `results/output.txt`.

## 3. Results

### Gradient check — `results/grad_check.json`
Forward value: ours = torch = 11.5854099160.

| comparison | max abs difference |
|---|---|
| ours vs PyTorch autograd | 0.0e+00 |
| ours vs central differences (h = 1e-6) | 2.0e-09 |

Both < 1e-6 → **PASSED**.

### make_moons, 2 → 8 → 1 — `results/moons_timing.json`
| implementation | median time (5 runs) | final loss | accuracy |
|---|---|---|---|
| our engine | 160.99 s | 0.2307 | 0.893 |
| PyTorch | 0.047 s | 0.2466 | 0.881 |

PyTorch is **~3 400× faster**. Loss curves: `results/moons_loss.png`.

### PyTorch graph
`grad_fn` chain: `SumBackward0 → AddmmBackward0 → ReluBackward0 → AddmmBackward0 → ...`; leaves are
`AccumulateGrad` (parameters), `TBackward0` is the weight transpose in Linear. `torch.fx.symbolic_trace` shows the
same 5 modules as a static graph.

### Eager vs traced (after warm-up, median of 50 calls, CPU)
`torch.compile` is unavailable on this Windows machine (`InductorError`: no C++ compiler for the Inductor backend),
so `torch.jit.trace` was used, as allowed by the task.

| batch | eager | jit.trace |
|---|---|---|
| 8 | 0.061 ms | 0.061 ms |
| 512 | 0.339 ms | 0.362 ms |
| 8192 | 9.287 ms | 9.452 ms |

### Shape, dtype, contiguity
`a`: (4096, 4096), float32, stride (4096, 1), contiguous. `a.t()` is a view: same storage, stride (1, 4096), not
contiguous. `.contiguous()` creates a copy with stride (4096, 1).

| operation | contiguous | non-contiguous |
|---|---|---|
| `x + 1` | 11.83 ms | 11.79 ms |
| `x.sum(dim=1)` | 4.19 ms | 13.42 ms |
| `a + x` (mixing layouts) | 16.19 ms | 94.56 ms |
| `.contiguous()` copy | — | 38.06 ms |

### When compilation helps
Compilation and tracing remove per-op Python overhead and (for torch.compile) fuse element-wise ops into fewer
kernels. They help when the same model runs many times with fixed shapes (training loops, inference serving), when
the model consists of many small or element-wise ops, and when the one-time compile cost is amortised. They do not
help when time is dominated by large matmuls, for one-off runs, or when shapes and Python control flow change often
(recompilation, graph breaks; tracing records only one branch of an `if`). In this test the model has only 5 modules
and its time is dominated by the three matmuls, so `jit.trace` gave no gain at any batch size. On GPU and for bigger
models with many small ops the benefit is usually larger.

## 4. Conclusions
1. **The engine is correct.** Its gradients are identical to PyTorch autograd (difference 0) and agree with numerical
   gradients to 2e-9. Gradient accumulation with `+=` matters because one value is used in several places, and the
   reverse topological order guarantees that a node's gradient is complete before it is passed on.
2. **A scalar engine is correct but extremely slow.** Training on 1 000 points takes 161 s with our engine and
   0.047 s with PyTorch (~3 400×), with the same final loss and accuracy (0.89 vs 0.88). Our engine creates a Python
   object for every scalar operation and runs a Python closure for every node in backward, while PyTorch runs one
   vectorised C++ kernel per layer.
3. **Memory layout costs more than tracing saves.** Tracing gave no speed-up for this small matmul-bound model, but
   the layout of the data changed the speed a lot: a reduction over a strided dimension is 3.2× slower and mixing two
   layouts is 5.8× slower, because memory is read with jumps of 4096 floats and cache locality is lost. For repeated
   heavy operations it is better to call `.contiguous()` once.
