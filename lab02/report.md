# Lab 2: A neural network from scratch

## 1. Goal
Build a two-hidden-layer neural network in NumPy only: forward pass, cross-entropy loss, backpropagation derived
by hand, numerical gradient check, mini-batch training for several learning rates and widths, and a timing
breakdown of the forward and backward passes.

## 2. Method
- **Data:** `load_digits` (1797 images 8×8), inputs divided by 16, labels one-hot encoded, stratified 70/30 split
  with `random_state=42` (1257 train / 540 test). Seeds: `random` and `numpy` = 42.
- **Network design:**

| Layer | Operation | Weight shape | Bias shape |
|---|---|---|---|
| 1 | Z1 = X·W1 + b1, A1 = ReLU(Z1) | (64, W) | (W,) |
| 2 | Z2 = A1·W2 + b2, A2 = ReLU(Z2) | (W, W) | (W,) |
| 3 | Z3 = A2·W3 + b3, P = softmax(Z3) | (W, 10) | (10,) |

  W = 16 → 1 482 parameters, W = 64 → 8 970 parameters. Weights from N(0, 0.01) (std 0.01), biases 0.
- **Loss:** L = −(1/m) Σ y·log(P).
- **Gradients (chain rule):** dZ3 = (P − Y)/m; dW3 = A2ᵀ·dZ3, db3 = Σ dZ3; dA2 = dZ3·W3ᵀ, dZ2 = dA2 ⊙ [Z2 > 0];
  dW2 = A1ᵀ·dZ2, db2 = Σ dZ2; dA1 = dZ2·W2ᵀ, dZ1 = dA1 ⊙ [Z1 > 0]; dW1 = Xᵀ·dZ1, db1 = Σ dZ1.
- **Gradient check:** 10 random weights from W1, W2 and W3 (with a non-zero gradient), each nudged by ±1e-5,
  central difference compared with the analytic gradient, relative error |a − n| / (|a| + |n|), on 32 training
  samples. The check is done on the trained W = 64 network: at initialisation all gradients are about 1e-6 and
  are below the precision of the finite difference.
- **Training:** shuffle every epoch, mini-batch 32, 50 epochs, plain SGD, train loss logged after every epoch,
  lr ∈ {0.001, 0.01, 0.1}, W ∈ {16, 64}.
- **Timing:** batch 32, one warm-up, median of 100 runs of `forward` and of `backward` with `time.perf_counter`.

Code: `src/lab02.py`. Versions: `results/versions.txt`.

## 3. Results

**Forward pass and loss sanity check (untrained network)**

| W | output shape | max \|row sum − 1\| | initial loss | ln(10) |
|---|---|---|---|---|
| 16 | (32, 10) | 2.2e-16 | 2.3026 | 2.3026 |
| 64 | (32, 10) | 2.2e-16 | 2.3026 | 2.3026 |

**Gradient check:** **10/10** weights with relative error < 1e-6 (largest 1.6e-8). File: `results/gradient_check.csv`.

**Training (50 epochs)** — `results/accuracy.csv`

| W | lr | final train loss | test accuracy |
|---|---|---|---|
| 16 | 0.001 | 2.3025 | 0.1019 |
| 16 | 0.01 | 2.3025 | 0.1019 |
| 16 | 0.1 | 0.8992 | 0.6722 |
| 64 | 0.001 | 2.3025 | 0.1019 |
| 64 | 0.01 | 2.3023 | 0.1019 |
| 64 | 0.1 | 0.1432 | **0.9444** |

![Loss curves](results/loss_curves.png)

**Timing (batch 32, median of 100)** — `results/timing.csv`

| W | forward, µs | backward, µs | backward / forward |
|---|---|---|---|
| 16 | 23.0 | 24.5 | 1.07 |
| 64 | 34.2 | 43.6 | 1.27 |

## 4. Conclusions
1. **The hand-derived gradients are correct.** All 10 checked weights match the numerical slope with relative error
   below 1e-6. The check only works when the gradients are large enough: with N(0, 0.01) weights the gradients at
   initialisation are about 1e-6, the same size as the error of the finite difference, so the check was made on the
   trained network.
2. **With N(0, 0.01) initialisation the learning rate decides everything.** With such small weights the activations
   become very small after every layer, so the output is almost uniform (loss = ln 10) and the gradients are tiny.
   With lr 0.001 and 0.01 the loss stays at 2.30 for all 50 epochs and the network predicts one class (10.2%). Only
   lr 0.1 leaves the plateau: W = 64 at epoch 19 (94.4% in the end), W = 16 only at epoch 38 (67.2%), so the wider
   network also learns faster.
3. **Backward is the larger pass because it has more matrix multiplications.** Forward needs 3 matmuls; backward
   needs 5 (dW3, dA2, dW2, dA1, dW1), so about 1.7× the FLOPs. The measured ratio is smaller (1.07–1.27) because at
   batch 32 the matrices are tiny and the fixed cost of each NumPy call and of softmax/exp is a large part of the time.
   The ratio grows with W (1.07 → 1.27) as the matmuls take a larger share.
