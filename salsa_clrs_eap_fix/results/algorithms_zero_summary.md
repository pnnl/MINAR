# Circuit-selection algorithms (zero corruption, seeds 0, 1, 2)

Rerun of `new_experiments/salsa-clrs_ablations.ipynb` with the corrected scores (|score| after summing). Top-K and longest-path circuits are grown incrementally (`run_circuit_algorithms.py`, checked against MINAR by `verify_algorithms.py`); greedy circuits are those of `run_circuits.py`. All are pruned and evaluated with zero-weight ablation on evaluation samples 128..255. `char` = characterization score, `agree` = 1 - Fid^-, `abl` = Fid^+, `edges` = circuit edges after pruning; means over seeds.

## Mean characterization score over tasks, K = 1000..10000 and seeds

| method | Longest Path | Top-K | Greedy |
|---|---|---|---|
| Weight Grad | 0.440 (n=210) | 0.417 (n=210) | 0.437 (n=210) |
| EAP | 0.470 (n=210) | 0.460 (n=210) | 0.464 (n=210) |
| EAP-IG | 0.477 (n=210) | 0.472 (n=210) | 0.475 (n=210) |

## K = 1000

| task | method | Longest Path | Top-K | Greedy |
|---|---|---|---|---|
| BFS | Weight Grad | char 0.43 / agree 0.58 / abl 0.39 / 1153 edges | char 0.28 / agree 0.58 / abl 0.20 / 272 edges | char 0.51 / agree 0.60 / abl 0.45 / 762 edges |
| BFS | EAP | char 0.51 / agree 0.62 / abl 0.45 / 1199 edges | char 0.49 / agree 0.60 / abl 0.45 / 544 edges | char 0.50 / agree 0.63 / abl 0.44 / 728 edges |
| BFS | EAP-IG | char 0.44 / agree 0.62 / abl 0.36 / 1193 edges | char 0.49 / agree 0.61 / abl 0.42 / 655 edges | char 0.42 / agree 0.62 / abl 0.35 / 863 edges |
| DFS | Weight Grad | char 0.43 / agree 0.32 / abl 0.66 / 1144 edges | char 0.41 / agree 0.31 / abl 0.60 / 272 edges | char 0.41 / agree 0.31 / abl 0.61 / 714 edges |
| DFS | EAP | char 0.42 / agree 0.32 / abl 0.64 / 1169 edges | char 0.43 / agree 0.32 / abl 0.68 / 669 edges | char 0.43 / agree 0.32 / abl 0.68 / 783 edges |
| DFS | EAP-IG | char 0.43 / agree 0.32 / abl 0.65 / 1167 edges | char 0.42 / agree 0.32 / abl 0.64 / 567 edges | char 0.43 / agree 0.32 / abl 0.66 / 779 edges |
| Dijkstra | Weight Grad | char 0.37 / agree 0.42 / abl 0.34 / 1166 edges | char 0.14 / agree 0.43 / abl 0.10 / 95 edges | char 0.36 / agree 0.44 / abl 0.32 / 695 edges |
| Dijkstra | EAP | char 0.49 / agree 0.56 / abl 0.45 / 1290 edges | char 0.39 / agree 0.47 / abl 0.34 / 547 edges | char 0.44 / agree 0.46 / abl 0.42 / 764 edges |
| Dijkstra | EAP-IG | char 0.51 / agree 0.51 / abl 0.51 / 1253 edges | char 0.48 / agree 0.48 / abl 0.48 / 563 edges | char 0.58 / agree 0.59 / abl 0.57 / 789 edges |
| Prim | Weight Grad | char 0.39 / agree 0.29 / abl 0.65 / 1204 edges | char 0.11 / agree 0.28 / abl 0.12 / 77 edges | char 0.36 / agree 0.28 / abl 0.54 / 699 edges |
| Prim | EAP | char 0.43 / agree 0.33 / abl 0.63 / 1293 edges | char 0.46 / agree 0.33 / abl 0.74 / 608 edges | char 0.45 / agree 0.34 / abl 0.69 / 792 edges |
| Prim | EAP-IG | char 0.46 / agree 0.34 / abl 0.73 / 1277 edges | char 0.48 / agree 0.34 / abl 0.80 / 599 edges | char 0.48 / agree 0.35 / abl 0.78 / 819 edges |
| B-F | Weight Grad | char 0.45 / agree 0.46 / abl 0.48 / 1177 edges | char 0.17 / agree 0.46 / abl 0.12 / 90 edges | char 0.35 / agree 0.46 / abl 0.28 / 570 edges |
| B-F | EAP | char 0.46 / agree 0.46 / abl 0.49 / 1283 edges | char 0.37 / agree 0.47 / abl 0.32 / 443 edges | char 0.40 / agree 0.46 / abl 0.38 / 647 edges |
| B-F | EAP-IG | char 0.51 / agree 0.48 / abl 0.60 / 1270 edges | char 0.38 / agree 0.46 / abl 0.32 / 486 edges | char 0.42 / agree 0.46 / abl 0.39 / 745 edges |
| Art. Pts. | Weight Grad | char 0.25 / agree 0.85 / abl 0.15 / 1146 edges | char 0.25 / agree 0.85 / abl 0.15 / 359 edges | char 0.25 / agree 0.85 / abl 0.15 / 671 edges |
| Art. Pts. | EAP | char 0.25 / agree 0.85 / abl 0.15 / 1163 edges | char 0.25 / agree 0.85 / abl 0.15 / 698 edges | char 0.25 / agree 0.85 / abl 0.15 / 774 edges |
| Art. Pts. | EAP-IG | char 0.25 / agree 0.85 / abl 0.15 / 1167 edges | char 0.25 / agree 0.85 / abl 0.15 / 662 edges | char 0.25 / agree 0.85 / abl 0.15 / 816 edges |
| Bridges | Weight Grad | char 0.35 / agree 0.84 / abl 0.25 / 1126 edges | char 0.32 / agree 0.82 / abl 0.21 / 237 edges | char 0.24 / agree 0.82 / abl 0.15 / 597 edges |
| Bridges | EAP | char 0.40 / agree 0.79 / abl 0.35 / 1154 edges | char 0.33 / agree 0.77 / abl 0.26 / 639 edges | char 0.36 / agree 0.76 / abl 0.33 / 727 edges |
| Bridges | EAP-IG | char 0.32 / agree 0.82 / abl 0.22 / 1162 edges | char 0.36 / agree 0.82 / abl 0.24 / 715 edges | char 0.34 / agree 0.82 / abl 0.23 / 807 edges |

## K = 10000

| task | method | Longest Path | Top-K | Greedy |
|---|---|---|---|---|
| BFS | Weight Grad | char 0.52 / agree 0.82 / abl 0.41 / 10286 edges | char 0.51 / agree 0.82 / abl 0.40 / 9096 edges | char 0.51 / agree 0.82 / abl 0.39 / 9438 edges |
| BFS | EAP | char 0.55 / agree 0.86 / abl 0.42 / 10326 edges | char 0.55 / agree 0.85 / abl 0.41 / 9807 edges | char 0.55 / agree 0.86 / abl 0.42 / 9871 edges |
| BFS | EAP-IG | char 0.56 / agree 0.90 / abl 0.42 / 10327 edges | char 0.56 / agree 0.90 / abl 0.42 / 9889 edges | char 0.56 / agree 0.89 / abl 0.42 / 9947 edges |
| DFS | Weight Grad | char 0.44 / agree 0.33 / abl 0.69 / 10226 edges | char 0.44 / agree 0.32 / abl 0.69 / 8987 edges | char 0.44 / agree 0.32 / abl 0.69 / 9258 edges |
| DFS | EAP | char 0.50 / agree 0.39 / abl 0.70 / 10245 edges | char 0.49 / agree 0.38 / abl 0.70 / 9797 edges | char 0.49 / agree 0.38 / abl 0.70 / 9884 edges |
| DFS | EAP-IG | char 0.50 / agree 0.39 / abl 0.70 / 10240 edges | char 0.50 / agree 0.40 / abl 0.70 / 9637 edges | char 0.49 / agree 0.39 / abl 0.70 / 9924 edges |
| Dijkstra | Weight Grad | char 0.61 / agree 0.67 / abl 0.56 / 10482 edges | char 0.66 / agree 0.66 / abl 0.65 / 8978 edges | char 0.64 / agree 0.67 / abl 0.63 / 9457 edges |
| Dijkstra | EAP | char 0.66 / agree 0.79 / abl 0.56 / 10635 edges | char 0.64 / agree 0.77 / abl 0.55 / 9873 edges | char 0.64 / agree 0.77 / abl 0.55 / 9920 edges |
| Dijkstra | EAP-IG | char 0.64 / agree 0.83 / abl 0.53 / 10633 edges | char 0.63 / agree 0.82 / abl 0.51 / 9916 edges | char 0.63 / agree 0.83 / abl 0.52 / 9958 edges |
| Prim | Weight Grad | char 0.54 / agree 0.42 / abl 0.75 / 10507 edges | char 0.55 / agree 0.44 / abl 0.75 / 9099 edges | char 0.55 / agree 0.43 / abl 0.75 / 9548 edges |
| Prim | EAP | char 0.62 / agree 0.56 / abl 0.68 / 10645 edges | char 0.60 / agree 0.53 / abl 0.68 / 9834 edges | char 0.60 / agree 0.54 / abl 0.68 / 9914 edges |
| Prim | EAP-IG | char 0.60 / agree 0.54 / abl 0.68 / 10637 edges | char 0.58 / agree 0.52 / abl 0.66 / 9851 edges | char 0.58 / agree 0.52 / abl 0.66 / 9933 edges |
| B-F | Weight Grad | char 0.60 / agree 0.63 / abl 0.60 / 10548 edges | char 0.60 / agree 0.63 / abl 0.59 / 8976 edges | char 0.61 / agree 0.64 / abl 0.61 / 9571 edges |
| B-F | EAP | char 0.62 / agree 0.72 / abl 0.54 / 10662 edges | char 0.62 / agree 0.72 / abl 0.55 / 9732 edges | char 0.62 / agree 0.73 / abl 0.55 / 9764 edges |
| B-F | EAP-IG | char 0.63 / agree 0.71 / abl 0.57 / 10661 edges | char 0.63 / agree 0.70 / abl 0.57 / 9900 edges | char 0.63 / agree 0.71 / abl 0.58 / 9946 edges |
| Art. Pts. | Weight Grad | char 0.25 / agree 0.85 / abl 0.15 / 10239 edges | char 0.25 / agree 0.81 / abl 0.15 / 8633 edges | char 0.25 / agree 0.80 / abl 0.15 / 9035 edges |
| Art. Pts. | EAP | char 0.25 / agree 0.79 / abl 0.15 / 10273 edges | char 0.24 / agree 0.76 / abl 0.15 / 9783 edges | char 0.24 / agree 0.75 / abl 0.15 / 9908 edges |
| Art. Pts. | EAP-IG | char 0.25 / agree 0.75 / abl 0.15 / 10259 edges | char 0.25 / agree 0.75 / abl 0.15 / 9809 edges | char 0.25 / agree 0.74 / abl 0.15 / 9948 edges |
| Bridges | Weight Grad | char 0.39 / agree 0.78 / abl 0.33 / 10218 edges | char 0.44 / agree 0.87 / abl 0.36 / 8770 edges | char 0.45 / agree 0.87 / abl 0.37 / 8984 edges |
| Bridges | EAP | char 0.34 / agree 0.88 / abl 0.23 / 10249 edges | char 0.38 / agree 0.88 / abl 0.27 / 9782 edges | char 0.37 / agree 0.88 / abl 0.26 / 9892 edges |
| Bridges | EAP-IG | char 0.39 / agree 0.88 / abl 0.29 / 10246 edges | char 0.40 / agree 0.88 / abl 0.30 / 9774 edges | char 0.40 / agree 0.88 / abl 0.30 / 9957 edges |

## Construction time (all 10 K, CPU)

| algorithm | mean s per (task, method) | max | total s per seed |
|---|---|---|---|
| Top-K | 0.6 | 0.9 | 12 |
| Longest Path | 17.9 | 26.8 | 375 |

## Matched circuit size

Each (task, method, seed, algorithm) curve is interpolated linearly in the pruned edge count onto 1000, 1500, ..., 10000 edges, without extrapolation. A cell is a (task, method, seed, edge count) that all three algorithms reach: 1037 cells, from 1500 to 9500 edges (longest path starts at 1100–1300 edges, top-K below 1000). Every algorithm is averaged over the same cells. Figures: `figures/characterization_scores_algorithms_matched_*`, `figures/characterization_diff_algorithms_matched_*`, `figures/fidelity_algorithms_matched_*`.

### Characterization score

| method | tasks | Longest Path | Top-K | Greedy |
|---|---|---|---|---|
| Weight Grad | all | 0.435 | 0.445 | 0.445 |
| Weight Grad | weighted | 0.504 | 0.519 | 0.519 |
| Weight Grad | unweighted | 0.383 | 0.389 | 0.388 |
| EAP | all | 0.466 | 0.466 | 0.468 |
| EAP | weighted | 0.547 | 0.553 | 0.555 |
| EAP | unweighted | 0.406 | 0.401 | 0.402 |
| EAP-IG | all | 0.475 | 0.478 | 0.478 |
| EAP-IG | weighted | 0.571 | 0.586 | 0.587 |
| EAP-IG | unweighted | 0.403 | 0.397 | 0.396 |
| **all methods** | all | 0.460 | 0.464 | 0.464 |
| **all methods** | weighted | 0.542 | 0.554 | 0.555 |
| **all methods** | unweighted | 0.398 | 0.396 | 0.396 |

### Fidelity (all tasks)

| method | Longest Path: 1 − Fid⁻ / Fid⁺ | Top-K: 1 − Fid⁻ / Fid⁺ | Greedy: 1 − Fid⁻ / Fid⁺ |
|---|---|---|---|
| Weight Grad | 0.586 / 0.480 | 0.602 / 0.471 | 0.602 / 0.471 |
| EAP | 0.649 / 0.462 | 0.651 / 0.465 | 0.651 / 0.466 |
| EAP-IG | 0.657 / 0.473 | 0.661 / 0.475 | 0.662 / 0.475 |
| **all methods** | 0.632 / 0.471 | 0.639 / 0.470 | 0.640 / 0.471 |

### Best algorithm per cell

Margin = characterization score minus the better of the other two algorithms in the same cell.

| algorithm | cells best | mean margin when best | mean margin otherwise |
|---|---|---|---|
| Longest Path | 483 of 1037 | +0.027 | -0.026 |
| Top-K | 271 of 1037 | +0.007 | -0.017 |
| Greedy | 283 of 1037 | +0.006 | -0.017 |

### Per task and method (characterization score)

| task | method | Longest Path | Top-K | Greedy | cells | edge range |
|---|---|---|---|---|---|---|
| BFS | Weight Grad | 0.490 | 0.538 | 0.539 | 47 | 1500–9000 |
| BFS | EAP | 0.558 | 0.530 | 0.536 | 51 | 1500–9500 |
| BFS | EAP-IG | 0.555 | 0.558 | 0.558 | 51 | 1500–9500 |
| DFS | Weight Grad | 0.427 | 0.428 | 0.428 | 47 | 1500–9000 |
| DFS | EAP | 0.458 | 0.455 | 0.455 | 51 | 1500–9500 |
| DFS | EAP-IG | 0.449 | 0.451 | 0.451 | 50 | 1500–9500 |
| Dijkstra | Weight Grad | 0.515 | 0.550 | 0.552 | 47 | 1500–9000 |
| Dijkstra | EAP | 0.572 | 0.580 | 0.585 | 51 | 1500–9500 |
| Dijkstra | EAP-IG | 0.575 | 0.607 | 0.607 | 51 | 1500–9500 |
| Prim | Weight Grad | 0.467 | 0.487 | 0.488 | 47 | 1500–9000 |
| Prim | EAP | 0.519 | 0.521 | 0.521 | 51 | 1500–9500 |
| Prim | EAP-IG | 0.541 | 0.546 | 0.545 | 51 | 1500–9500 |
| B-F | Weight Grad | 0.531 | 0.520 | 0.517 | 46 | 1500–9000 |
| B-F | EAP | 0.549 | 0.558 | 0.560 | 51 | 1500–9500 |
| B-F | EAP-IG | 0.596 | 0.606 | 0.610 | 51 | 1500–9500 |
| Art. Pts. | Weight Grad | 0.251 | 0.251 | 0.251 | 45 | 1500–8500 |
| Art. Pts. | EAP | 0.251 | 0.250 | 0.250 | 51 | 1500–9500 |
| Art. Pts. | EAP-IG | 0.250 | 0.249 | 0.250 | 51 | 1500–9500 |
| Bridges | Weight Grad | 0.356 | 0.330 | 0.327 | 45 | 1500–8500 |
| Bridges | EAP | 0.358 | 0.370 | 0.369 | 51 | 1500–9500 |
| Bridges | EAP-IG | 0.358 | 0.329 | 0.329 | 51 | 1500–9500 |
