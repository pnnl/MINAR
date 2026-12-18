# Bellman-Ford circuits

Scores: MINAR weight, weight_grad, EAP and EAP-IG (20 steps), zero corruption of x and the edge weights, MSE loss, the 250 test graphs, |sum over graphs| / total nodes. Greedy circuits.

## 1. K = 10 circuits of the final models

Loss = multiplicative test loss / reachable nodes. Spine = the 8 edges of the hand-identified seed-0 path x -> ... -> output.

| method | edges | circuit loss (mean over seeds) | model loss | ablated loss (median) | seed-0 spine | smallest sufficient K (per seed) |
|---|---|---|---|---|---|---|
| Weight | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 8/8 | 10, 10, 10, 10, 10 |
| Weight Grad | 10, 10, 10, 10, 10 | 1033.1145 | 0.0578 | 3.585e+04 | 8/8 | 12, 12, 12, 12, 12 |
| EAP | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 8/8 | 10, 10, 10, 10, 10 |
| EAP-IG | 10, 10, 10, 10, 10 | 0.0543 | 0.0578 | 3.585e+04 | 8/8 | 10, 10, 10, 10, 10 |

Methods whose K = 10 circuit equals the EAP-IG circuit on every seed: Weight, EAP, EAP-IG.

## 2b. Smallest sufficient circuit over training (edges; mean [min-max] over seeds)

| method | epoch 1000 | epoch 2000 | epoch 3000 |
|---|---|---|---|
| Weight | 53.2 [43-62] | 26.2 [21-28] | 13.6 [10-24] |
| Weight Grad | 72.8 [57-87] | 30.4 [27-36] | 13.8 [12-17] |
| EAP | 56.2 [46-63] | 25.8 [22-30] | 12.2 [10-17] |
| EAP-IG | 56.2 [46-63] | 25.8 [22-30] | 12.2 [10-17] |

Rows without a sufficient circuit up to K = 100: 0.

## 2a. K sweep

Figures: `figures/k_sweep_seed{s}`. Circuit loss (loss / test graphs, as in cell 16), mean over seeds:

| method | K=5 | K=10 | K=15 | K=20 |
|---|---|---|---|---|
| Weight | 7.3e+06 | 2.294 | 2.294 | 2.294 |
| Weight Grad | 7.3e+06 | 4.366e+04 | 2.444 | 2.444 |
| EAP | 7.3e+06 | 2.294 | 2.444 | 2.444 |
| EAP-IG | 7.3e+06 | 2.294 | 2.444 | 2.444 |
