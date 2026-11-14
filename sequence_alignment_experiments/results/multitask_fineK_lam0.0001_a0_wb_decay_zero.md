# Fine-K comparison: lam0.0001_a0_wb_decay, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 12384; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| LCS | Weight | 3100 | 2800 | 2200 |
| LCS | Weight Grad | 3979 (drops) | 5250 (drops) | 5747 (drops) |
| LCS | EAP | 2482 | 2238 | 12000 |
| LCS | EAP-IG | 1875 (drops) | 2293 | 1878 (drops) |
| Smith-Waterman | Weight | 2900 (drops) | 2800 | 2600 |
| Smith-Waterman | Weight Grad | 4987 | 6500 | 11750 |
| Smith-Waterman | EAP | 3283 (drops) | 3363 (drops) | 8499 |
| Smith-Waterman | EAP-IG | 2785 (drops) | 2862 (drops) | 2400 |
| Needleman-Wunsch | Weight | 4000 | 3299 (drops) | 3300 (drops) |
| Needleman-Wunsch | Weight Grad | 6750 | 5248 (drops) | 7500 |
| Needleman-Wunsch | EAP | 4674 | 3884 (drops) | 4376 |
| Needleman-Wunsch | EAP-IG | 3100 | 4690 (drops) | 4391 |

## Val agreement >= 0.99

| task | method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| LCS | Weight | 3600 | 3099 (drops) | 2500 (drops) |
| LCS | Weight Grad | 4781 | 5250 (drops) | 12000 |
| LCS | EAP | 2681 | 2848 | 12000 |
| LCS | EAP-IG | 3595 | 2991 | 3100 |
| Smith-Waterman | Weight | 3800 | 3800 (drops) | 3399 (drops) |
| Smith-Waterman | Weight Grad | 8000 | 8250 | 11750 |
| Smith-Waterman | EAP | 4365 | 3862 | 8499 |
| Smith-Waterman | EAP-IG | 4984 | 4479 (drops) | 3299 (drops) |
| Needleman-Wunsch | Weight | 4397 | 4992 | 3894 |
| Needleman-Wunsch | Weight Grad | 7750 | 7750 (drops) | 11500 |
| Needleman-Wunsch | EAP | 4674 | 6750 (drops) | 7500 |
| Needleman-Wunsch | EAP-IG | 3598 | 9250 | 4490 |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| LCS | EAP-IG (1875) | EAP (2238) | EAP-IG (1878) |
| Smith-Waterman | EAP-IG (2785) | Weight (2800) | EAP-IG (2400) |
| Needleman-Wunsch | EAP-IG (3100) | Weight (3299) | Weight (3300) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 0 | 0 | 9 | 0 | 2.21 |
| EAP | 2 | 0 | 7 | 0 | 1.81 |
| EAP-IG | 6 | 0 | 3 | 0 | 0.97 |
