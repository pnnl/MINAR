# Fine-K comparison: lam0_wd0.001_sel, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 12384; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 6750 |
| LCS | Weight Grad | 8499 |
| LCS | EAP | 6495 |
| LCS | EAP-IG | 4987 (drops) |
| Smith-Waterman | Weight | 6750 |
| Smith-Waterman | Weight Grad | 11000 |
| Smith-Waterman | EAP | 9000 |
| Smith-Waterman | EAP-IG | 6235 |
| Needleman-Wunsch | Weight | 9750 |
| Needleman-Wunsch | Weight Grad | 7992 (drops) |
| Needleman-Wunsch | EAP | 12250 |
| Needleman-Wunsch | EAP-IG | 6240 |

## Val agreement >= 0.99

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 7500 |
| LCS | Weight Grad | 9500 (drops) |
| LCS | EAP | 6994 (drops) |
| LCS | EAP-IG | 12384 |
| Smith-Waterman | Weight | 9500 |
| Smith-Waterman | Weight Grad | 11250 |
| Smith-Waterman | EAP | 9250 |
| Smith-Waterman | EAP-IG | 7750 |
| Needleman-Wunsch | Weight | 10000 |
| Needleman-Wunsch | Weight Grad | 8750 (drops) |
| Needleman-Wunsch | EAP | 12250 |
| Needleman-Wunsch | EAP-IG | 7496 |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 |
|---|---|
| LCS | EAP-IG (4987) |
| Smith-Waterman | EAP-IG (6235) |
| Needleman-Wunsch | EAP-IG (6240) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 1 | 0 | 2 | 0 | 1.24 |
| EAP | 1 | 0 | 2 | 0 | 1.18 |
| EAP-IG | 3 | 0 | 0 | 0 | 0.77 |
