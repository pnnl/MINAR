# Multi-task DPGNN: summary

## Sweep (seed 0)

Chosen: **lam0.0001_a0.5** (sparsest config within 0.5 pt of the baseline on every task (val) and >= baseline mean test acc); baseline: lam0_wd0

| config | LCS val / test acc | Smith-Waterman val / test acc | Needleman-Wunsch val / test acc | mean test acc | weights abs<1e-2 |
|---|---|---|---|---|---|
| lam0_wd0 | 1.0000 / 0.8565 | 0.9804 / 0.6845 | 0.9798 / 0.5972 | 0.7127 | 0.104 |
| lam0_wd0.01 | 0.9995 / 0.7637 | 0.9822 / 0.6867 | 0.9610 / 0.4941 | 0.6482 | 0.093 |
| lam1e-06_a0.5 | 0.9999 / 0.8549 | 0.9927 / 0.8025 | 0.9791 / 0.5962 | 0.7512 | 0.154 |
| lam1e-06_a1 | 1.0000 / 0.9330 | 0.9908 / 0.8262 | 0.9748 / 0.6563 | 0.8051 | 0.181 |
| lam1e-05_a0.5 | 0.9999 / 0.8230 | 0.9981 / 0.8481 | 0.9746 / 0.5593 | 0.7435 | 0.490 |
| lam1e-05_a1 | 1.0000 / 0.8439 | 0.9922 / 0.8466 | 0.9828 / 0.6161 | 0.7689 | 0.542 |
| lam0.0001_a0 | 0.9998 / 0.9289 | 0.9944 / 0.8371 | 0.9838 / 0.7348 | 0.8336 | 0.573 |
| lam0.0001_a0.5 | 0.9998 / 0.8469 | 0.9802 / 0.7313 | 0.9914 / 0.6099 | 0.7294 | 0.811 |
| lam0.0001_a1 | 0.9997 / 0.7174 | 0.9907 / 0.7712 | 0.9872 / 0.6258 | 0.7048 | 0.870 |
| lam0.001_a0.5 | 0.9964 / 0.6446 | 0.9433 / 0.6704 | 0.9293 / 0.4572 | 0.5907 | 0.948 |
| lam0.001_a1 | 0.9977 / 0.7044 | 0.9345 / 0.6410 | 0.9412 / 0.4952 | 0.6135 | 0.955 |

## Sweep with the penalty on weights and biases (seed 0)

Outward search from lam0.0001_a0.5 (`sweep_multitask_bias.py`), configs in the order they finished; stopped before its final step. Chosen: **lam0.0001_a1_wb, after a 10-epoch lr 3e-5 continuation (config lam0.0001_a1_wb_decay; `select_decay_config.py`, README "Configs and choices")**; baseline: lam0_wd0.

| config | parent | LCS val / test acc | Smith-Waterman val / test acc | Needleman-Wunsch val / test acc | mean test acc | weights abs<1e-2 | biases abs<1e-2 | passes | better than parent |
|---|---|---|---|---|---|---|---|---|---|
| lam0_wd0 (baseline) | - | 1.0000 / 0.8565 | 0.9804 / 0.6845 | 0.9798 / 0.5972 | 0.7127 | 0.104 | 0.025 | - | - |
| lam0.0003_a0.5_wb | lam0.0001_a0.5_wb | 0.9999 / 0.7812 | 0.9858 / 0.7752 | 0.9599 / 0.4997 | 0.6854 | 0.907 | 0.688 | no | no |
| lam0.0001_a0.25_wb | lam0.0001_a0.5_wb | 1.0000 / 0.8893 | 0.9941 / 0.7400 | 0.9778 / 0.6984 | 0.7759 | 0.693 | 0.463 | yes | yes |
| lam0.0001_a0.5_wb | - | 1.0000 / 0.9012 | 0.9590 / 0.6738 | 0.9906 / 0.7443 | 0.7731 | 0.812 | 0.556 | no | yes |
| lam3e-05_a0.5_wb | lam0.0001_a0.5_wb | 0.9996 / 0.8753 | 0.9857 / 0.7578 | 0.9614 / 0.5349 | 0.7227 | 0.609 | 0.469 | no | no |
| lam0.0001_a0.75_wb | lam0.0001_a0.5_wb | 0.9995 / 0.7820 | 0.9946 / 0.8168 | 0.9828 / 0.7398 | 0.7795 | 0.831 | 0.650 | yes | yes |
| lam0.0001_a0.5_wd0.001_wb | lam0.0001_a0.5_wb | 0.9999 / 0.8277 | 0.9756 / 0.6810 | 0.9784 / 0.6230 | 0.7106 | 0.791 | 0.500 | no | no |
| lam3e-05_a0.25_wb | lam0.0001_a0.25_wb | 0.9900 / 0.7759 | 0.9887 / 0.7787 | 0.9880 / 0.7014 | 0.7520 | 0.537 | 0.363 | no | no |
| lam0.0001_a1_wb | lam0.0001_a0.75_wb | 0.9995 / 0.9559 | 0.9871 / 0.8341 | 0.9833 / 0.6287 | 0.8062 | 0.869 | 0.700 | yes | yes |
| lam3e-05_a0.75_wb | lam0.0001_a0.75_wb | 0.9991 / 0.8236 | 0.9953 / 0.8021 | 0.9882 / 0.6682 | 0.7646 | 0.640 | 0.531 | yes | no |
| lam0.0003_a0.75_wb | lam0.0001_a0.75_wb | 0.9991 / 0.9715 | 0.9639 / 0.6585 | 0.9846 / 0.6100 | 0.7467 | 0.916 | 0.719 | no | no |
| lam0.0001_a0.75_wd0.001_wb | lam0.0001_a0.75_wb | 0.9998 / 0.8447 | 0.9863 / 0.7480 | 0.9866 / 0.7256 | 0.7728 | 0.818 | 0.550 | yes | no |
| lam0.0001_a0_wb | lam0.0001_a0.25_wb | 0.9998 / 0.9092 | 0.9899 / 0.8329 | 0.9792 / 0.6219 | 0.7880 | 0.507 | 0.338 | yes | no |
| lam0.0001_a0.25_wd0.001_wb | lam0.0001_a0.25_wb | 0.9999 / 0.8969 | 0.9871 / 0.7635 | 0.9912 / 0.7464 | 0.8023 | 0.745 | 0.494 | yes | yes |
| lam0.0003_a0.25_wb | lam0.0001_a0.25_wb | 0.9998 / 0.8824 | 0.9613 / 0.7002 | 0.9878 / 0.6799 | 0.7541 | 0.867 | 0.637 | no | no |
| lam3e-05_a1_wb | lam0.0001_a1_wb | 0.9997 / 0.9839 | 0.9933 / 0.8483 | 0.9711 / 0.6485 | 0.8269 | 0.722 | 0.562 | no | no |
| lam0.0003_a1_wb | lam0.0001_a1_wb | 0.9980 / 0.7500 | 0.9786 / 0.7552 | 0.9655 / 0.6599 | 0.7217 | 0.919 | 0.800 | no | no |
| lam0.0001_a1_wd0.001_wb | lam0.0001_a1_wb | 0.9991 / 0.8755 | 0.9837 / 0.8022 | 0.9832 / 0.6597 | 0.7791 | 0.867 | 0.725 | yes | no |

## lam0.0001_a1_wb_decay, gap corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1000 / 1500 | 0.809 @ 1500 | 12384, 12384, 12384 |
| LCS | Weight Grad | 12384 / 12384 | 0.715 @ 2979 | 12384, 12384, 12384 |
| LCS | EAP | 12384 / 12384 | 0.700 @ 1993 | 12384, 12384, 12384 |
| LCS | EAP-IG | 996 / 12384 | 0.783 @ 1497 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 12384 / 12384 | 0.715 @ 2974 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 12384 / 12384 | 0.741 @ 997 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 996 / 12384 | 0.778 @ 996 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 1000 / 1500 | 0.877 @ 1500 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad | 12384 / 12384 | 0.806 @ 8000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP | 12384 / 12384 | 0.689 @ 999 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG | 12384 / 12384 | 0.657 @ 1500 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | 12384 / 12384 | 0.806 @ 2986 | 12384, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | 12384 / 12384 | 0.685 @ 741 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 12384 / 12384 | 0.669 @ 1000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight | 1500 / 2000 | 0.963 @ 2000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad | 2977 / 6000 | 0.963 @ 6000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP | 12384 / 12384 | 0.419 @ 2991 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG | 12384 / 12384 | 0.419 @ 2992 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 2981 / 2981 | 0.963 @ 8000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP (per sample) | 12384 / 12384 | 0.419 @ 2988 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 12384 / 12384 | 0.419 @ 2000 | 12384, 12384, 12384 |

## lam0.0001_a1_wb_decay, random corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1000 / 1500 | 0.809 @ 1500 | 12384, 12384, 12384 |
| LCS | Weight Grad | 12384 / 12384 | 0.715 @ 2975 | 12384, 12384, 12384 |
| LCS | EAP | 12384 / 12384 | 0.700 @ 2984 | 12384, 12384, 12384 |
| LCS | EAP-IG | 12384 / 12384 | 0.700 @ 2983 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 12384 / 12384 | 0.744 @ 1500 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 12384 / 12384 | 0.700 @ 2991 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 12384 / 12384 | 0.700 @ 2993 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 1000 / 1500 | 0.877 @ 1500 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad | 12384 / 12384 | 0.806 @ 2984 | 12384, 12384, 12384 |
| Smith-Waterman | EAP | 12384 / 12384 | 0.657 @ 2000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG | 12384 / 12384 | 0.685 @ 1500 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | 12384 / 12384 | 0.806 @ 2990 | 12384, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | 12384 / 12384 | 0.682 @ 1000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 12384 / 12384 | 0.698 @ 1000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight | 1500 / 2000 | 0.963 @ 2000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad | 2975 / 2975 | 0.963 @ 2975 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP | 12384 / 12384 | 0.419 @ 2986 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG | 12384 / 12384 | 0.419 @ 3961 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 2980 / 2980 | 0.963 @ 2980 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP (per sample) | 12384 / 12384 | 0.423 @ 2000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 12384 / 12384 | 0.423 @ 2000 | 12384, 12384, 12384 |

## lam0.0001_a1_wb_decay, zero corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1000 / 1500 | 0.809 @ 1500 | 12384, 12384, 12384 |
| LCS | Weight Grad | 12384 / 12384 | 0.715 @ 2977 | 12384, 12384, 12384 |
| LCS | EAP | 12384 / 12384 | 0.715 @ 2000 | 12384, 12384, 12384 |
| LCS | EAP-IG | 748 / 12384 | 0.809 @ 2000 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 12384 / 12384 | 0.715 @ 2979 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 12384 / 12384 | 0.715 @ 1497 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 748 / 12384 | 0.809 @ 2000 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 1000 / 1500 | 0.877 @ 1500 | 3000, 12384, 12384 |
| Smith-Waterman | Weight Grad | - / - | 0.806 @ 2984 | 3000, 12384, 12384 |
| Smith-Waterman | EAP | - / - | 0.806 @ 2000 | 3000, 12384, 12384 |
| Smith-Waterman | EAP-IG | 1500 / 2000 | 0.877 @ 2000 | 3000, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | - / - | 0.806 @ 2986 | 3000, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | - / - | 0.806 @ 2000 | 3000, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 1000 / 1500 | 0.877 @ 1500 | 3000, 12384, 12384 |
| Needleman-Wunsch | Weight | 1500 / 2000 | 0.963 @ 2000 | 10000, 6000, 4000 |
| Needleman-Wunsch | Weight Grad | 2971 / 2971 | 0.963 @ 2971 | 10000, 6000, 4000 |
| Needleman-Wunsch | EAP | 1500 / 2000 | 0.963 @ 2988 | 10000, 6000, 4000 |
| Needleman-Wunsch | EAP-IG | 1500 / 2992 | 0.963 @ 2992 | 10000, 6000, 4000 |
| Needleman-Wunsch | Weight Grad (per sample) | 2979 / 2979 | 0.962 @ 2979 | 10000, 6000, 4000 |
| Needleman-Wunsch | EAP (per sample) | 1500 / 1500 | 0.963 @ 2989 | 10000, 6000, 4000 |
| Needleman-Wunsch | EAP-IG (per sample) | 1500 / 1500 | 0.963 @ 2000 | 10000, 6000, 4000 |

## lam0.0001_a0.5, gap corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1995 / 2999 | 0.808 @ 2999 | 12384, 10000, 10000 |
| LCS | Weight Grad | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | EAP-IG | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | Weight Grad (per sample) | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP (per sample) | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | EAP-IG (per sample) | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | Weight | 1995 / 3999 | 0.943 @ 2999 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad (per sample) | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP (per sample) | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG (per sample) | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Needleman-Wunsch | Weight | 2999 / 3999 | 0.965 @ 2999 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad | 5997 / 8000 | 0.965 @ 8000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 4000 / 6000 | 0.965 @ 6000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP (per sample) | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |

## lam0.0001_a0.5, random corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1995 / 2999 | 0.808 @ 2999 | 12384, 10000, 10000 |
| LCS | Weight Grad | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | EAP-IG | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | Weight Grad (per sample) | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP (per sample) | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| LCS | EAP-IG (per sample) | 8000 / 10000 | 0.808 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | Weight | 1995 / 3999 | 0.943 @ 2999 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad (per sample) | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP (per sample) | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG (per sample) | 10000 / 10000 | 0.943 @ 10000 | 12384, 10000, 10000 |
| Needleman-Wunsch | Weight | 2999 / 3999 | 0.965 @ 2999 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad | 6000 / 8000 | 0.965 @ 8000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 4000 / 5999 | 0.965 @ 5999 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP (per sample) | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 10000 / 10000 | 0.965 @ 10000 | 12384, 10000, 12384 |

## lam0.0001_a0.5, zero corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 1995 / 2999 | 0.808 @ 2999 | 12384, 10000, 10000 |
| LCS | Weight Grad | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP-IG | 1994 / 10000 | 0.808 @ 2998 | 12384, 10000, 10000 |
| LCS | Weight Grad (per sample) | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP (per sample) | 8000 / 10000 | 0.808 @ 8000 | 12384, 10000, 10000 |
| LCS | EAP-IG (per sample) | 1491 / 10000 | 0.808 @ 2999 | 12384, 10000, 10000 |
| Smith-Waterman | Weight | 1995 / 3999 | 0.943 @ 2999 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG | 1997 / 4000 | 0.943 @ 4000 | 12384, 10000, 10000 |
| Smith-Waterman | Weight Grad (per sample) | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP (per sample) | 8000 / 8000 | 0.943 @ 8000 | 12384, 10000, 10000 |
| Smith-Waterman | EAP-IG (per sample) | 1497 / 2000 | 0.943 @ 2999 | 12384, 10000, 10000 |
| Needleman-Wunsch | Weight | 2999 / 3999 | 0.965 @ 2999 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad | 5997 / 8000 | 0.965 @ 8000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP | 2999 / 3999 | 0.965 @ 5997 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG | 2997 / 5997 | 0.965 @ 5997 | 12384, 10000, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 3998 / 6000 | 0.965 @ 6000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP (per sample) | 3000 / 4000 | 0.965 @ 4000 | 12384, 10000, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 2999 / 2999 | 0.965 @ 2999 | 12384, 10000, 12384 |

## lam0_wd0, gap corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 8000 / 10000 | 0.809 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad | 7989 / 12384 | 0.806 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP | 7983 / 12384 | 0.791 @ 9987 | 12384, 12384, 12384 |
| LCS | EAP-IG | 5996 / 12384 | 0.789 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 8000 / 12384 | 0.809 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 5989 / 12384 | 0.790 @ 7984 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 3993 / 12384 | 0.791 @ 5998 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 8000 / 12384 | 0.942 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad | 10000 / 12384 | 0.896 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP | 12384 / 12384 | 0.764 @ 7969 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG | 12384 / 12384 | 0.763 @ 5997 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | 7998 / 12384 | 0.905 @ 7998 | 12384, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | 12384 / 12384 | 0.765 @ 7975 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 12384 / 12384 | 0.763 @ 5999 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight | 10000 / 12384 | 0.940 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad | 10000 / 12384 | 0.931 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP | 12384 / 12384 | 0.382 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG | 12384 / 12384 | 0.435 @ 7996 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 7999 / 12384 | 0.957 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP (per sample) | 12384 / 12384 | 0.315 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 12384 / 12384 | 0.445 @ 7998 | 12384, 12384, 12384 |

## lam0_wd0, random corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 8000 / 10000 | 0.809 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad | 8000 / 12384 | 0.801 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP | 8000 / 12384 | 0.786 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP-IG | 5995 / 12384 | 0.789 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 5990 / 12384 | 0.809 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 2984 / 12384 | 0.790 @ 8000 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 2990 / 12384 | 0.789 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 8000 / 12384 | 0.942 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad | 12384 / 12384 | 0.860 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP | 12384 / 12384 | 0.762 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG | 12384 / 12384 | 0.728 @ 9999 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | 7997 / 12384 | 0.910 @ 7997 | 12384, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | 12384 / 12384 | 0.760 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 12384 / 12384 | 0.738 @ 8000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight | 10000 / 12384 | 0.940 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad | 12384 / 12384 | 0.715 @ 9999 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP | 12384 / 12384 | 0.302 @ 2985 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG | 12384 / 12384 | 0.320 @ 3988 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 12384 / 12384 | 0.672 @ 8000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP (per sample) | 12384 / 12384 | 0.252 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 12384 / 12384 | 0.239 @ 10000 | 12384, 12384, 12384 |

## lam0_wd0, zero corruption (seeds [0, 1, 2])

| task | method | min circuit size with agreement >= 0.9 (val / test) | best char. score (val) @ size, excluding the full graph (12384) | early-stop K per seed |
|---|---|---|---|---|
| LCS | Weight | 8000 / 10000 | 0.809 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad | 7989 / 12384 | 0.806 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP | 5988 / 12384 | 0.808 @ 9993 | 12384, 12384, 12384 |
| LCS | EAP-IG | 5990 / 12384 | 0.808 @ 10000 | 12384, 12384, 12384 |
| LCS | Weight Grad (per sample) | 5979 / 12384 | 0.808 @ 10000 | 12384, 12384, 12384 |
| LCS | EAP (per sample) | 3990 / 9994 | 0.809 @ 7987 | 12384, 12384, 12384 |
| LCS | EAP-IG (per sample) | 2992 / 7996 | 0.809 @ 7996 | 12384, 12384, 12384 |
| Smith-Waterman | Weight | 8000 / 12384 | 0.942 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad | 10000 / 12384 | 0.904 @ 10000 | 12384, 12384, 12384 |
| Smith-Waterman | EAP | 7967 / 12384 | 0.901 @ 7967 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG | 7996 / 12384 | 0.902 @ 7996 | 12384, 12384, 12384 |
| Smith-Waterman | Weight Grad (per sample) | 7998 / 12384 | 0.905 @ 7998 | 12384, 12384, 12384 |
| Smith-Waterman | EAP (per sample) | 5970 / 12384 | 0.911 @ 7985 | 12384, 12384, 12384 |
| Smith-Waterman | EAP-IG (per sample) | 12384 / 12384 | 0.872 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight | 10000 / 12384 | 0.940 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad | 12384 / 12384 | 0.752 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP | 12384 / 12384 | 0.722 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG | 7995 / 12384 | 0.943 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | Weight Grad (per sample) | 10000 / 12384 | 0.958 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP (per sample) | 12384 / 12384 | 0.639 @ 10000 | 12384, 12384, 12384 |
| Needleman-Wunsch | EAP-IG (per sample) | 7997 / 12384 | 0.952 @ 10000 | 12384, 12384, 12384 |

## edge_attr edges in the greedy orders

The 96 edges from the 3 DP-direction features `edge_attr`. gap / random corruption leave edge_attr unchanged, so EAP / EAP-IG (which multiply by the clean - corrupted activation difference) score them exactly 0; zero corruption zeroes edge_attr. Means over seeds and tasks; rank is 1-based in the greedy order of 12384 edges.

| config | corruption | method | median rank | in top 2000 | score exactly 0 |
|---|---|---|---|---|---|
| lam0.0001_a1_wb_decay | gap | Weight | 4954 | 0.29 | - |
| lam0.0001_a1_wb_decay | gap | Weight Grad | 4985 | 0.25 | 0.04 |
| lam0.0001_a1_wb_decay | gap | EAP | 12278 | 0.00 | 1.00 |
| lam0.0001_a1_wb_decay | gap | EAP-IG | 12282 | 0.00 | 1.00 |
| lam0.0001_a1_wb_decay | random | Weight | 4954 | 0.29 | - |
| lam0.0001_a1_wb_decay | random | Weight Grad | 5208 | 0.25 | 0.04 |
| lam0.0001_a1_wb_decay | random | EAP | 12238 | 0.00 | 1.00 |
| lam0.0001_a1_wb_decay | random | EAP-IG | 12238 | 0.00 | 1.00 |
| lam0.0001_a1_wb_decay | zero | Weight | 4954 | 0.29 | - |
| lam0.0001_a1_wb_decay | zero | Weight Grad | 5109 | 0.24 | 0.04 |
| lam0.0001_a1_wb_decay | zero | EAP | 4745 | 0.27 | 0.04 |
| lam0.0001_a1_wb_decay | zero | EAP-IG | 4986 | 0.27 | 0.03 |
| lam0.0001_a0.5 | gap | Weight | 5918 | 0.21 | - |
| lam0.0001_a0.5 | gap | Weight Grad | 7964 | 0.21 | 0.59 |
| lam0.0001_a0.5 | gap | EAP | 8515 | 0.00 | 1.00 |
| lam0.0001_a0.5 | gap | EAP-IG | 8515 | 0.00 | 1.00 |
| lam0.0001_a0.5 | random | Weight | 5918 | 0.21 | - |
| lam0.0001_a0.5 | random | Weight Grad | 8144 | 0.20 | 0.59 |
| lam0.0001_a0.5 | random | EAP | 8514 | 0.00 | 1.00 |
| lam0.0001_a0.5 | random | EAP-IG | 8514 | 0.00 | 1.00 |
| lam0.0001_a0.5 | zero | Weight | 5918 | 0.21 | - |
| lam0.0001_a0.5 | zero | Weight Grad | 8094 | 0.19 | 0.59 |
| lam0.0001_a0.5 | zero | EAP | 7883 | 0.21 | 0.59 |
| lam0.0001_a0.5 | zero | EAP-IG | 7909 | 0.21 | 0.58 |
| lam0_wd0 | gap | Weight | 1248 | 0.61 | - |
| lam0_wd0 | gap | Weight Grad | 7172 | 0.11 | 0.07 |
| lam0_wd0 | gap | EAP | 12140 | 0.00 | 1.00 |
| lam0_wd0 | gap | EAP-IG | 12145 | 0.00 | 1.00 |
| lam0_wd0 | random | Weight | 1248 | 0.61 | - |
| lam0_wd0 | random | Weight Grad | 7297 | 0.10 | 0.07 |
| lam0_wd0 | random | EAP | 12165 | 0.00 | 1.00 |
| lam0_wd0 | random | EAP-IG | 12170 | 0.00 | 1.00 |
| lam0_wd0 | zero | Weight | 1248 | 0.61 | - |
| lam0_wd0 | zero | Weight Grad | 7702 | 0.09 | 0.07 |
| lam0_wd0 | zero | EAP | 5349 | 0.19 | 0.07 |
| lam0_wd0 | zero | EAP-IG | 5489 | 0.19 | 0.06 |
