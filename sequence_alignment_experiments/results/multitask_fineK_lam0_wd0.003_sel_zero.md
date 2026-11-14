# Fine-K comparison: lam0_wd0.003_sel, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 12384; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 6000 |
| LCS | Weight Grad | 6972 |
| LCS | EAP | 4277 |
| LCS | EAP-IG | 3465 |
| Smith-Waterman | Weight | 6250 (drops) |
| Smith-Waterman | Weight Grad | 6500 |
| Smith-Waterman | EAP | 5493 |
| Smith-Waterman | EAP-IG | 4896 (drops) |
| Needleman-Wunsch | Weight | 8500 |
| Needleman-Wunsch | Weight Grad | 10750 (drops) |
| Needleman-Wunsch | EAP | 9249 |
| Needleman-Wunsch | EAP-IG | 5244 |

## Val agreement >= 0.99

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 7750 |
| LCS | Weight Grad | 9750 |
| LCS | EAP | 6989 |
| LCS | EAP-IG | 5246 |
| Smith-Waterman | Weight | 8000 (drops) |
| Smith-Waterman | Weight Grad | 8499 (drops) |
| Smith-Waterman | EAP | 7000 (drops) |
| Smith-Waterman | EAP-IG | 10000 |
| Needleman-Wunsch | Weight | 9000 |
| Needleman-Wunsch | Weight Grad | 10750 (drops) |
| Needleman-Wunsch | EAP | 9750 |
| Needleman-Wunsch | EAP-IG | 7000 (drops) |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 |
|---|---|
| LCS | EAP-IG (3465) |
| Smith-Waterman | EAP-IG (4896) |
| Needleman-Wunsch | EAP-IG (5244) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 0 | 0 | 3 | 0 | 1.16 |
| EAP | 2 | 0 | 1 | 0 | 0.89 |
| EAP-IG | 3 | 0 | 0 | 0 | 0.66 |
