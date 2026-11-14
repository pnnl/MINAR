# Fine-K comparison: lam0_wd0.0001_sel, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 12384; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 6500 |
| LCS | Weight Grad | 6000 (drops) |
| LCS | EAP | 4195 (drops) |
| LCS | EAP-IG | 6500 (drops) |
| Smith-Waterman | Weight | 6500 (drops) |
| Smith-Waterman | Weight Grad | 12000 |
| Smith-Waterman | EAP | 12000 |
| Smith-Waterman | EAP-IG | 12000 |
| Needleman-Wunsch | Weight | 7750 (drops) |
| Needleman-Wunsch | Weight Grad | 8000 |
| Needleman-Wunsch | EAP | 12250 |
| Needleman-Wunsch | EAP-IG | 4892 |

## Val agreement >= 0.99

| task | method | seed 0 |
|---|---|---|
| LCS | Weight | 7500 |
| LCS | Weight Grad | 8500 |
| LCS | EAP | 5249 (drops) |
| LCS | EAP-IG | 11750 |
| Smith-Waterman | Weight | 8250 |
| Smith-Waterman | Weight Grad | 12000 |
| Smith-Waterman | EAP | 12000 |
| Smith-Waterman | EAP-IG | 12000 |
| Needleman-Wunsch | Weight | 9750 |
| Needleman-Wunsch | Weight Grad | 8500 (drops) |
| Needleman-Wunsch | EAP | 12250 |
| Needleman-Wunsch | EAP-IG | 7000 |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 |
|---|---|
| LCS | EAP (4195) |
| Smith-Waterman | Weight (6500) |
| Needleman-Wunsch | EAP-IG (4892) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 1 | 0 | 2 | 0 | 1.27 |
| EAP | 1 | 0 | 2 | 0 | 1.36 |
| EAP-IG | 1 | 1 | 1 | 0 | 1.16 |
