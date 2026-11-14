# Fine-K comparison: lam0.0001_a1_wb_decay, zero corruption, validation split

Circuits from the cached greedy orders, K = 250..3000 in steps of 50; 200 validation pairs. Cells: circuit size (edges after pruning) at the first K whose val agreement with the full model reaches the level; "-" = not reached by K = 3000; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) stops after agreement >= 0.999 at 3 consecutive Ks.

## Val agreement >= 0.9

| task | method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| LCS | Weight | 1150 | 800 | 800 |
| LCS | Weight Grad | 1900 | 1700 | - |
| LCS | EAP | 1650 | 745 | - |
| LCS | EAP-IG | 750 | 893 (drops) | 599 |
| Smith-Waterman | Weight | 1150 | 1000 | 850 |
| Smith-Waterman | Weight Grad | 2650 | 2650 | - |
| Smith-Waterman | EAP | 1450 | 1200 | - |
| Smith-Waterman | EAP-IG | 1200 | 1050 | 1250 |
| Needleman-Wunsch | Weight | 1350 | 1000 (drops) | 1050 |
| Needleman-Wunsch | Weight Grad | 2931 | 2649 | 2700 |
| Needleman-Wunsch | EAP | 1350 | 1300 (drops) | 1400 |
| Needleman-Wunsch | EAP-IG | 1400 | 1600 | 1000 |

## Val agreement >= 0.99

| task | method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| LCS | Weight | 1350 | 1000 (drops) | 950 |
| LCS | Weight Grad | 2000 | 2348 | - |
| LCS | EAP | 1650 | 1341 | - |
| LCS | EAP-IG | 900 (drops) | 1700 | 800 (drops) |
| Smith-Waterman | Weight | 1300 | 1200 | 1150 |
| Smith-Waterman | Weight Grad | 2900 | 2700 | - |
| Smith-Waterman | EAP | 1800 | 1450 (drops) | - |
| Smith-Waterman | EAP-IG | 1650 | 1450 | 1250 |
| Needleman-Wunsch | Weight | 1350 | 1250 | 1200 |
| Needleman-Wunsch | Weight Grad | 2931 | 2693 | 2796 |
| Needleman-Wunsch | EAP | 1600 (drops) | 1600 | 1550 |
| Needleman-Wunsch | EAP-IG | 1550 | 1800 | 1450 |

## Smallest circuit per seed and task (val agreement >= 0.9)

| task | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| LCS | EAP-IG (750) | EAP (745) | EAP-IG (599) |
| Smith-Waterman | Weight (1150) | Weight (1000) | Weight (850) |
| Needleman-Wunsch | Weight, EAP (1350) | Weight (1000) | EAP-IG (1000) |

## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)

| method | smaller | same | larger | never reached | mean size ratio vs Weight |
|---|---|---|---|---|---|
| Weight Grad | 0 | 0 | 7 | 2 | 2.30 |
| EAP | 1 | 1 | 5 | 2 | 1.21 |
| EAP-IG | 3 | 0 | 6 | 0 | 1.07 |
