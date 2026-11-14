# Bellman-Ford: textbook vs library EAP / EAP-IG

Textbook scores: `TextbookScores.py` (|.| taken after summing over the test graphs); `-lib`: MINAR library scores, as in the notebooks. Zero corruption of x and edge weights, MSE loss, 250 test graphs, greedy circuits.

## 1. K = 10 circuits of the final models

Published circuit = `EAP-IG-lib` at K = 10. Loss = multiplicative test loss / reachable nodes. Spine = the 8 edges of the hand-identified seed-0 path x -> ... -> output.

| method | edges | circuit loss (mean over seeds) | model loss | ablated loss (median) | Jaccard vs published (per seed) | identical (seeds) | seed-0 spine | smallest sufficient K (per seed) |
|---|---|---|---|---|---|---|---|---|
| Weight | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 1.00, 1.00, 1.00, 1.00, 1.00 | 5/5 | 8/8 | 10, 10, 10, 10, 10 |
| Weight Grad | 10, 10, 10, 10, 10 | 1033.1145 | 0.0578 | 3.585e+04 | 0.67, 0.67, 0.67, 0.67, 0.67 | 0/5 | 8/8 | 12, 12, 12, 12, 12 |
| EAP | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 1.00, 1.00, 1.00, 1.00, 1.00 | 5/5 | 8/8 | 10, 10, 10, 10, 10 |
| EAP-IG | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 1.00, 1.00, 1.00, 1.00, 1.00 | 5/5 | 8/8 | 10, 10, 10, 10, 10 |
| Weight Grad (lib) | 10, 10, 10, 10, 10 | 1033.1145 | 0.0578 | 3.585e+04 | 0.67, 0.67, 0.67, 0.67, 0.67 | 0/5 | 8/8 | 12, 12, 12, 12, 12 |
| EAP (lib) | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 1.00, 1.00, 1.00, 1.00, 1.00 | 5/5 | 8/8 | 10, 10, 10, 10, 10 |
| EAP-IG (lib) | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 1.00, 1.00, 1.00, 1.00, 1.00 | 5/5 | 8/8 | 10, 10, 10, 10, 10 |

## 2b. Smallest sufficient circuit over training (edges; mean [min-max] over seeds)

| method | epoch 1000 | epoch 2000 | epoch 3000 |
|---|---|---|---|
| Weight | 58.2 [49-67] | 28.0 [22-37] | 12.6 [10-16] |
| Weight Grad | 81.2 [65-92] | 33.2 [28-38] | 14.2 [12-17] |
| EAP | 61.2 [50-69] | 28.2 [24-32] | 12.8 [10-17] |
| EAP-IG | 61.2 [50-69] | 28.2 [24-32] | 12.8 [10-17] |
| Weight Grad (lib) | 81.2 [65-92] | 33.2 [28-38] | 14.2 [12-17] |
| EAP (lib) | 61.8 [54-74] | 31.2 [23-48] | 17.4 [10-40] |
| EAP-IG (lib) | 61.8 [54-74] | 31.2 [23-48] | 17.4 [10-40] |
| Weight Grad (lib, notebook norm.) | 77.2 [65-91] | 33.0 [28-38] | 14.4 [12-17] |
| EAP-IG (lib, notebook norm.) | 62.8 [54-74] | 31.2 [23-48] | 17.8 [10-42] |

Notebook reproduction (`-graphnorm` rows = MINAR library scores with the per-graph normalization circuit_sizes.ipynb was run with): 30/30 rows identical in K, edges and loss.

## 2a. K sweep

Figures: `figures/k_sweep_seed{s}`. Circuit loss at K = 10 (loss / test graphs, as in cell 16), mean over seeds:

| method | K=5 | K=10 | K=15 | K=20 |
|---|---|---|---|---|
| Weight | 7.3e+06 | 2.294 | 2.294 | 2.294 |
| Weight Grad | 7.3e+06 | 4.366e+04 | 2.444 | 2.444 |
| EAP | 7.3e+06 | 2.294 | 2.444 | 2.444 |
| EAP-IG | 7.3e+06 | 2.294 | 2.444 | 2.444 |
| Weight Grad (lib) | 7.3e+06 | 4.366e+04 | 2.444 | 2.444 |
| EAP (lib) | 7.3e+06 | 2.294 | 2.384 | 2.432 |
| EAP-IG (lib) | 7.3e+06 | 2.294 | 2.384 | 2.432 |
