# Lab 8 — Quantization and export

**Device:** CPU, Intel Core (x86-64), Windows 11   **Dataset:** FashionMNIST (60 000 train / 10 000 test)
**Models:** from Lab 7 — baseline CNN (0.96 M params), global-pruned 90% CNN, distilled student (0.11 M params).

All code is in `src/lab08.py`. Results are in `results/`. Latency = median of 200 runs after 20 warm-up runs.

## 1. Goal
Quantize weights by hand and measure the error at 8, 4 and 2 bits; apply post-training dynamic and static
quantization; export the model to ONNX and check numerical agreement; combine pruning and distillation with
quantization and choose a deployment variant for Cloud, Edge, Mobile and TinyML.

## 2. Method
- **Manual quantization:** symmetric, zero-point 0, scale = max|W| / (2^(b−1) − 1), per-tensor and per-channel,
  MSE between W and its reconstruction.
- **Dynamic quantization:** `quantize_dynamic` on all `nn.Linear` layers (int8 weights, activations quantized at run
  time).
- **Static quantization:** fused Conv+ReLU and Linear+ReLU, `QuantStub`/`DeQuantStub`, calibration on 500 random
  training images, then `convert`.
- **ONNX:** `torch.onnx.export` with a dynamic batch axis, `onnx.checker`, ONNX Runtime on the CPU.
- **Measurements:** accuracy on the 10 000 test images, size of the saved state dict, latency at batch 1 and
  batch 256 (20 warm-up runs, median of 200). Seed 42.

## 3. Results

---

### Task 1. Manual quantization of one weight tensor
Tensor: `fc1.weight` of the baseline (300 × 3136). Symmetric quantization, zero-point 0,
scale = max(|W|) / (2^(b−1) − 1) (127 for 8-bit, 7 for 4-bit, 1 for 2-bit), q = clamp(round(W / scale)),
reconstruction Ŵ = q · scale. Per-channel = one scale per output row. File: `results/manual_quant.csv`.

| bits | scaling | MSE | max abs error |
|---|---|---|---|
| 8 | per-tensor | 6.79e-07 | 0.00143 |
| 8 | per-channel | 1.46e-07 | 0.00143 |
| 4 | per-tensor | 1.87e-04 | 0.02599 |
| 4 | per-channel | 4.79e-05 | 0.02599 |
| 2 | per-tensor | 9.82e-04 | 0.18196 |
| 2 | per-channel | 8.43e-04 | 0.18163 |

- Each bit removed roughly doubles the step size, so the error grows quickly: 8 → 4 bit increases MSE ~275×.
  2-bit has only 3 levels (−s, 0, +s), and almost all weights round to 0.
- Per-channel scaling gives 3.9–4.6× lower MSE at 8 and 4 bits. One large weight in a row then only affects that
  row's scale, and rows with small weights get a finer step. The max error is the same, because the row with the
  largest weight has the same scale in both cases.
- At 2 bits per-channel helps little: with 3 levels the error is dominated by the coarse grid itself.

---

### Task 2. Post-training dynamic quantization
Backend: **onednn**. The manual asks for fbgemm on Intel/AMD, but this PyTorch build (2.15, Windows) supports only
`onednn` (`torch.backends.quantized.supported_engines = ['onednn']`), which is the x86 backend from Intel.
Recorded in `results/versions.txt`. Dynamic quantization converts `nn.Linear` layers to int8 weights; activations
are quantized on the fly. Conv layers stay fp32. File: `results/dynamic_quant.csv`.

| variant | accuracy | size, KB | latency b=1, ms | latency b=256, ms |
|---|---|---|---|---|
| baseline fp32 | 0.9111 | 3 765 | 0.37 | 40.6 |
| dynamic int8 | 0.9116 | 1 001 | 0.52 | 45.3 |

Size drops 3.8× (fc1 holds 98% of the weights). Accuracy is unchanged. Latency does not improve: most compute is in
the conv layers, which stay fp32, and for batch 1 the overhead of computing activation scales at runtime is larger
than the gain from the int8 matmul.

---

### Task 3. Static quantization
Conv+ReLU and Linear+ReLU are fused, `QuantStub`/`DeQuantStub` added, qconfig `onednn` (per-channel weights,
histogram observer for activations). Calibration: 500 random training images (seed 42). File: `results/static_quant.csv`.

| variant | accuracy | size, KB | latency b=1, ms | latency b=256, ms |
|---|---|---|---|---|
| baseline fp32 | 0.9111 | 3 765 | 0.37 | 40.6 |
| static int8 | 0.9102 | 956 | 0.67 | 7.7 |

Accuracy drops only 0.09 pp, size is 3.9× smaller, and batch-256 latency is 5.3× faster because conv layers now also
run in int8. For batch 1 the fixed cost of quantize/dequantize and int8 kernel launch dominates.

**Why the calibration subset must represent real data.** In static quantization the scale and zero-point of every
activation are fixed during calibration from the min/max (histogram) the observers see. If the calibration images
are not like real inputs (e.g. blank images, noise, one class only, different normalization), the observed ranges
are wrong: too narrow ranges clip real activations at runtime, and too wide ranges waste the 256 levels and lose
precision. Both errors are then frozen into the model, so accuracy drops on real data.

---

### Task 4. ONNX export
The baseline was exported with `torch.onnx.export` (dynamic batch axis), checked with `onnx.checker` and run in
ONNX Runtime (CPUExecutionProvider) on the full test set. File: `results/onnx_validation.csv`, model `results/models/baseline.onnx`.

| check | value |
|---|---|
| max abs difference vs PyTorch (10 000 images) | 5.7e-06 |
| within 1e-4 | **yes** |
| accuracy PyTorch / ORT | 0.9111 / 0.9111 |
| latency b=1, PyTorch / ORT | 0.37 ms / 0.13 ms |
| latency b=256, PyTorch / ORT | 40.6 ms / 15.8 ms |

ONNX Runtime gives the same outputs and is 2.6–2.9× faster than eager PyTorch thanks to graph optimizations
(operator fusion, constant folding) and no Python overhead.

---

### Task 5. Variant comparison
"quant" = static int8 (better latency than dynamic in Tasks 2–3). Pruned = global 90% unstructured from Lab 7.
File: `results/variants.csv`.

| variant | accuracy | size, KB | latency b=1, ms | latency b=256, ms |
|---|---|---|---|---|
| baseline | 0.9111 | 3 765 | 0.37 | 40.6 |
| pruned | 0.9233 | 3 765 | 0.31 | 50.6 |
| distilled | 0.9007 | 417 | 0.19 | 22.6 |
| dynamic quant | 0.9116 | 1 001 | 0.52 | 45.3 |
| static quant | 0.9102 | 956 | 0.67 | 7.7 |
| pruned+quant | 0.9226 | 956 | 0.83 | 6.5 |
| distilled+quant | 0.9009 | 114 | 0.72 | 5.4 |

![](results/variants_tradeoff.png)

- Pruning keeps the dense format, so it gives no size or latency gain alone; after quantization it gives the best
  accuracy at int8 size.
- Distilled+quant is the smallest model (33× smaller than baseline) with only −1 pp accuracy.
- Quantization and pruning/distillation combine without extra loss (≤ 0.07 pp).

**Deployment choice**

| target | variant | reason |
|---|---|---|
| Cloud | pruned+quant (or baseline in ONNX Runtime) | highest accuracy (0.923); best throughput for large batches (6.5 ms / 256) |
| Edge | pruned+quant | same accuracy, 956 KB fits easily, fast batched inference on an x86/ARM CPU |
| Mobile | distilled+quant | 114 KB, low memory and energy, accuracy 0.901 |
| TinyML | distilled+quant | the only variant close to MCU limits (~100 KB of flash); int8 is required on MCUs without an FPU |

## 4. Conclusions
1. **Bit width and scale granularity set the error.** Going from 8 to 4 bits raises the MSE about 275×, and 2 bits
   (3 levels) destroys most weights. Per-channel scales cut the error about 4× at 8 and 4 bits, so per-channel int8
   is practically lossless.
2. **Quantization reduces size reliably, but speed depends on what is quantized and on the batch.** Both int8
   variants are about 4× smaller with the same accuracy. Dynamic quantization did not speed the model up because the
   conv layers stay fp32; static quantization made batch 256 5.3× faster, while at batch 1 the quantize/dequantize
   overhead made both int8 models slower than fp32.
3. **Export and combination give the best deployment options.** The ONNX model matches PyTorch within 5.7e-6 and runs
   2.6–2.9× faster in ONNX Runtime. Quantization combines with pruning and distillation without extra accuracy loss:
   pruned+quant keeps the highest accuracy (0.923), and distilled+quant is the smallest model (114 KB) for Mobile and
   TinyML.
