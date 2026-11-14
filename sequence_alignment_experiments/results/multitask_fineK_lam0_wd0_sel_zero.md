# Fine-K comparison: lam0_wd0_sel, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 12384; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 6500 |
| LCS | Weight Grad | 6999 |
| LCS | EAP | 4000 |
| LCS | EAP-IG | 3596 (drops) |
| Smith-Waterman | Weight | 6750 |
| Smith-Waterman | Weight Grad | 9491 |
| Smith-Waterman | EAP | 7999 |
| Smith-Waterman | EAP-IG | 12250 |
| Needleman-Wunsch | Weight | 8500 |
| Needleman-Wunsch | Weight Grad | 8500 |
| Needleman-Wunsch | EAP | 9250 |
| Needleman-Wunsch | EAP-IG | 4295 |

## Val agreement >= 0.99

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 7000 (drops) |
| LCS | Weight Grad | 8500 (drops) |
| LCS | EAP | 6738 |
| LCS | EAP-IG | 7750 |
| Smith-Waterman | Weight | 8250 |
| Smith-Waterman | Weight Grad | 12000 |
| Smith-Waterman | EAP | 12000 |
| Smith-Waterman | EAP-IG | 12250 |
| Needleman-Wunsch | Weight | 8500 (drops) |
| Needleman-Wunsch | Weight Grad | 9500 (drops) |
| Needleman-Wunsch | EAP | 11000 (drops) |
| Needleman-Wunsch | EAP-IG | 5995 (drops) |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 |
|---|---|
| LCS | EAP-IG (3596) |
| Smith-Waterman | Weight (6750) |
| Needleman-Wunsch | EAP-IG (4295) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 0 | 1 | 2 | 0 | 1.16 |
| EAP | 1 | 0 | 2 | 0 | 0.96 |
| EAP-IG | 2 | 0 | 1 | 0 | 0.96 |
