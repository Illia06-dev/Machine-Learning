# Lab 7: Compression: pruning and distillation

**Device:** CPU (laptop)   **Dataset:** Fashion-MNIST (60 000 train / 10 000 test)

All code is in `src/lab07.py`, results in `results/`. Library versions: `results/versions.txt`.

## 1. Goal
Train an oversized CNN, compress it with unstructured (global and layer-wise) and structured magnitude pruning and
with knowledge distillation, and check honestly what each method gives in accuracy, size, latency, compute and
energy.

## 2. Method
- **Baseline:** CNN Conv(1→32) – ReLU – MaxPool – Conv(32→64) – ReLU – MaxPool – Linear(3136→300) – ReLU –
  Linear(300→10), 962 926 parameters, Adam lr 1e-3, batch 128, 5 epochs, seed 42.
- **Unstructured pruning:** weights of all Conv and Linear layers ranked by |w|; sparsity targets
  0, 0.25, 0.5, 0.75, 0.9, 0.95; **global** (one threshold for the whole network) and **layer-wise** (the same
  fraction in each layer); masks fixed with `torch.nn.utils.prune`, then 3 epochs of fine-tuning (Adam lr 1e-4).
- **Structured pruning:** whole conv filters removed by L2 norm at 10%, 25%, 50% (with their biases), same
  fine-tuning. For 50% the zero filters were also physically removed to get a smaller dense model.
- **Latency:** batch 1, 10 warm-up runs, median of 100 runs. **Size:** `torch.save` of the state dict, dense vs
  sparse COO format.
- **Distillation:** teacher = baseline; student = CNN 16 → 32 channels, hidden 64, 105 866 parameters; loss
  `alpha·CE(student, labels) + (1 − alpha)·T²·KL(softmax(student/T) ‖ softmax(teacher/T))`, T = 4, alpha = 0.5,
  5 epochs; the same student trained without the teacher for comparison.
- **Energy:** estimated as MACs × 4.6 pJ (one fp32 multiply + add).

## 3. Results

### Baseline
| params | accuracy | size, KB | latency, ms |
|---|---|---|---|
| 962 926 | 0.9111 | 3 765 | 0.27 |

### Accuracy vs sparsity (after 3 epochs of fine-tuning) — `results/sparsity_curves.csv`
| target | global | layer-wise | structured (filters) |
|---|---|---|---|
| 0 | 0.9280 | 0.9280 | 0.9280 |
| 0.10 | – | – | 0.9275 |
| 0.25 | 0.9276 | 0.9275 | 0.9249 |
| 0.50 | 0.9270 | 0.9247 | 0.9188 |
| 0.75 | 0.9268 | 0.9064 | – |
| 0.90 | 0.9233 | 0.8464 | – |
| 0.95 | 0.9135 | 0.7633 | – |

The row "0" is the baseline fine-tuned for the same 3 extra epochs, so it is the fair reference (0.928).

![Accuracy vs sparsity](results/sparsity_curves.png)

### Storage and latency (global pruning) — `results/storage_latency.csv`
| sparsity | dense, KB | sparse COO, KB | latency, ms |
|---|---|---|---|
| 0 | 3 765 | 18 805 | 0.211 |
| 0.25 | 3 765 | 14 105 | 0.236 |
| 0.50 | 3 765 | 9 405 | 0.183 |
| 0.75 | 3 765 | 4 705 | 0.244 |
| 0.90 | 3 765 | 1 885 | 0.208 |
| 0.95 | 3 765 | 946 | 0.208 |

Structured 50% with the filters physically removed: 478 510 parameters, 1 872 KB, latency 0.185 ms, the same
outputs as the masked model.

**Why unstructured sparsity rarely speeds up dense CPU kernels.** Pruned weights are only set to zero; the tensor
keeps its shape, so the dense GEMM/convolution kernel still multiplies every zero. A sparse kernel must read an index
for each non-zero and access the input irregularly, which breaks vectorisation and cache reuse; it becomes faster than
a dense kernel only at very high sparsity, and PyTorch has no fast sparse convolution on CPU. The same holds for
storage: COO keeps two int64 indices per value, so it is larger than the dense tensor until sparsity is above about
80% (only 0.9 and 0.95 are smaller than dense). Latency stays at 0.18–0.24 ms for all sparsities (differences are
noise). Only structured pruning that actually removes filters makes the dense tensors smaller.

### Distillation — `results/distillation.csv`
| model | params | accuracy | size, KB | latency, ms |
|---|---|---|---|---|
| teacher (baseline) | 962 926 | 0.9111 | 3 765 | 0.269 |
| student plain | 105 866 | 0.9009 | 417 | 0.134 |
| student distilled | 105 866 | 0.9007 | 417 | 0.133 |

### Summary by efficiency pillars — `results/pillars_summary.csv`
| model | **data:** training images processed | **model:** params | **model:** non-zero weights | **model:** size, KB | **model:** accuracy | **compute:** MACs | **compute:** non-zero MACs | **compute:** latency, ms | **energy:** est. µJ / inference |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 300 000 | 962 926 | 962 926 | 3 765 | 0.9111 | 4.78 M | 4.78 M | 0.242 | 22.0 |
| global pruned 90% | 480 000 | 962 926 | 96 658 | 3 765 | 0.9233 | 4.78 M | 1.80 M | 0.196 | 22.0 |
| structured 50% (filters removed) | 480 000 | 478 510 | 478 510 | 1 872 | 0.9188 | 1.49 M | 1.49 M | 0.185 | 6.9 |
| student plain | 300 000 | 105 866 | 105 866 | 417 | 0.9009 | 1.12 M | 1.12 M | 0.185 | 5.1 |
| student distilled | 600 000 | 105 866 | 105 866 | 417 | 0.9007 | 1.12 M | 1.12 M | 0.235 | 5.1 |

"Data" counts images passed through a network during training (5 epochs = 300 000; pruning adds 3 fine-tuning
epochs; distillation also runs the teacher on every image). Energy for the 90% pruned model stays at 22 µJ because a
dense kernel still executes all 4.78 M MACs.

## 4. Conclusions
1. **Global pruning keeps accuracy far better than layer-wise.** At 90% sparsity global pruning loses only 0.5 pp
   against the fine-tuned reference (0.923 vs 0.928), layer-wise loses 8 pp (0.846). The global threshold removes
   most weights from the large Linear(3136→300) layer, which is very redundant, and keeps the small conv layers,
   while layer-wise pruning cuts 90% from every layer, including the conv layers the model needs.
2. **Unstructured sparsity saves storage only with a sparse format, and saves no time.** The dense file is 3 765 KB
   at any sparsity, the COO file is smaller only above ~80% sparsity, and latency does not change because dense CPU
   kernels still multiply the zeros. Structured pruning is the only pruning that gave a smaller and faster dense model
   (half the parameters, 3.2× fewer MACs, 0.185 ms) at 0.9 pp accuracy cost.
3. **The small student is the most efficient model; distillation did not add accuracy here.** With 9× fewer parameters
   and 4.3× fewer MACs it loses only 1 pp against the teacher. The distilled and the plain student are equal
   (0.9007 vs 0.9009) because the teacher itself is weak (0.911, only 5 epochs), so its soft labels carry little extra
   information, while distillation doubles the data-pillar cost (600 000 images processed).
