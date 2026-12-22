# Circuit-selection algorithms (zero corruption, seeds 0, 1, 2)

The comparison of `new_experiments/salsa-clrs_ablations.ipynb` (|score| after summing). Top-K and longest-path circuits are grown incrementally (`run_circuit_algorithms.py`, checked against MINAR's `Circuit` by `verify_algorithms.py`); greedy circuits are those of `run_circuits.py`. All are pruned and evaluated with zero-weight ablation on evaluation samples 128..255. `char` = characterization score, `agree` = 1 - Fid^-, `abl` = Fid^+, `edges` = circuit edges after pruning; means over seeds.

## Mean characterization score over tasks, K = 1000..10000 and seeds

| method | Longest Path | Top-K | Greedy |
|---|---|---|---|
| Weight Grad | 0.440 (n=210) | 0.417 (n=210) | 0.437 (n=210) |
| EAP | 0.470 (n=210) | 0.460 (n=210) | 0.464 (n=210) |
| EAP-IG | 0.477 (n=210) | 0.472 (n=210) | 0.475 (n=210) |

## K = 1000

| task | method | Longest Path | Top-K | Greedy |
|---|---|---|---|---|
| BFS | Weight Grad | char 0.43 / agree 0.58 / abl 0.39 / 1219 edges | char 0.28 / agree 0.58 / abl 0.20 / 332 edges | char 0.51 / agree 0.60 / abl 0.45 / 860 edges |
| BFS | EAP | char 0.51 / agree 0.62 / abl 0.45 / 1291 edges | char 0.49 / agree 0.60 / abl 0.45 / 619 edges | char 0.50 / agree 0.63 / abl 0.44 / 819 edges |
| BFS | EAP-IG | char 0.44 / agree 0.62 / abl 0.36 / 1289 edges | char 0.49 / agree 0.61 / abl 0.42 / 737 edges | char 0.42 / agree 0.62 / abl 0.35 / 963 edges |
| DFS | Weight Grad | char 0.43 / agree 0.32 / abl 0.66 / 1242 edges | char 0.41 / agree 0.31 / abl 0.60 / 364 edges | char 0.41 / agree 0.31 / abl 0.61 / 848 edges |
| DFS | EAP | char 0.42 / agree 0.32 / abl 0.64 / 1241 edges | char 0.43 / agree 0.32 / abl 0.68 / 733 edges | char 0.43 / agree 0.32 / abl 0.68 / 853 edges |
| DFS | EAP-IG | char 0.43 / agree 0.32 / abl 0.65 / 1251 edges | char 0.42 / agree 0.32 / abl 0.64 / 645 edges | char 0.43 / agree 0.32 / abl 0.66 / 867 edges |
| Dijkstra | Weight Grad | char 0.37 / agree 0.42 / abl 0.34 / 1230 edges | char 0.14 / agree 0.43 / abl 0.10 / 104 edges | char 0.36 / agree 0.44 / abl 0.32 / 758 edges |
| Dijkstra | EAP | char 0.49 / agree 0.56 / abl 0.45 / 1531 edges | char 0.39 / agree 0.47 / abl 0.34 / 649 edges | char 0.44 / agree 0.46 / abl 0.42 / 893 edges |
| Dijkstra | EAP-IG | char 0.51 / agree 0.51 / abl 0.51 / 1438 edges | char 0.48 / agree 0.48 / abl 0.48 / 642 edges | char 0.58 / agree 0.59 / abl 0.57 / 899 edges |
| Prim | Weight Grad | char 0.39 / agree 0.29 / abl 0.65 / 1298 edges | char 0.11 / agree 0.28 / abl 0.12 / 90 edges | char 0.36 / agree 0.28 / abl 0.54 / 801 edges |
| Prim | EAP | char 0.43 / agree 0.33 / abl 0.63 / 1512 edges | char 0.46 / agree 0.33 / abl 0.74 / 708 edges | char 0.45 / agree 0.34 / abl 0.69 / 921 edges |
| Prim | EAP-IG | char 0.46 / agree 0.34 / abl 0.73 / 1486 edges | char 0.48 / agree 0.34 / abl 0.80 / 689 edges | char 0.48 / agree 0.35 / abl 0.78 / 940 edges |
| B-F | Weight Grad | char 0.45 / agree 0.46 / abl 0.48 / 1227 edges | char 0.17 / agree 0.46 / abl 0.12 / 106 edges | char 0.35 / agree 0.46 / abl 0.28 / 620 edges |
| B-F | EAP | char 0.46 / agree 0.46 / abl 0.49 / 1475 edges | char 0.37 / agree 0.47 / abl 0.32 / 535 edges | char 0.40 / agree 0.46 / abl 0.38 / 768 edges |
| B-F | EAP-IG | char 0.51 / agree 0.48 / abl 0.60 / 1435 edges | char 0.38 / agree 0.46 / abl 0.32 / 565 edges | char 0.42 / agree 0.46 / abl 0.39 / 853 edges |
| Art. Pts. | Weight Grad | char 0.25 / agree 0.85 / abl 0.15 / 1238 edges | char 0.25 / agree 0.85 / abl 0.15 / 448 edges | char 0.25 / agree 0.85 / abl 0.15 / 795 edges |
| Art. Pts. | EAP | char 0.25 / agree 0.85 / abl 0.15 / 1249 edges | char 0.25 / agree 0.85 / abl 0.15 / 778 edges | char 0.25 / agree 0.85 / abl 0.15 / 859 edges |
| Art. Pts. | EAP-IG | char 0.25 / agree 0.85 / abl 0.15 / 1247 edges | char 0.25 / agree 0.85 / abl 0.15 / 734 edges | char 0.25 / agree 0.85 / abl 0.15 / 898 edges |
| Bridges | Weight Grad | char 0.35 / agree 0.84 / abl 0.25 / 1188 edges | char 0.32 / agree 0.82 / abl 0.21 / 266 edges | char 0.24 / agree 0.82 / abl 0.15 / 665 edges |
| Bridges | EAP | char 0.40 / agree 0.79 / abl 0.35 / 1229 edges | char 0.33 / agree 0.77 / abl 0.26 / 704 edges | char 0.36 / agree 0.76 / abl 0.33 / 797 edges |
| Bridges | EAP-IG | char 0.32 / agree 0.82 / abl 0.22 / 1225 edges | char 0.36 / agree 0.82 / abl 0.24 / 771 edges | char 0.34 / agree 0.82 / abl 0.23 / 868 edges |

## K = 10000

| task | method | Longest Path | Top-K | Greedy |
|---|---|---|---|---|
| BFS | Weight Grad | char 0.52 / agree 0.82 / abl 0.41 / 10612 edges | char 0.51 / agree 0.82 / abl 0.40 / 9420 edges | char 0.51 / agree 0.82 / abl 0.39 / 9767 edges |
| BFS | EAP | char 0.55 / agree 0.86 / abl 0.42 / 10686 edges | char 0.55 / agree 0.85 / abl 0.41 / 10165 edges | char 0.55 / agree 0.86 / abl 0.42 / 10230 edges |
| BFS | EAP-IG | char 0.56 / agree 0.90 / abl 0.42 / 10691 edges | char 0.56 / agree 0.90 / abl 0.42 / 10252 edges | char 0.56 / agree 0.89 / abl 0.42 / 10310 edges |
| DFS | Weight Grad | char 0.44 / agree 0.33 / abl 0.69 / 10505 edges | char 0.44 / agree 0.32 / abl 0.69 / 9265 edges | char 0.44 / agree 0.32 / abl 0.69 / 9539 edges |
| DFS | EAP | char 0.50 / agree 0.39 / abl 0.70 / 10583 edges | char 0.49 / agree 0.38 / abl 0.70 / 10134 edges | char 0.49 / agree 0.38 / abl 0.70 / 10221 edges |
| DFS | EAP-IG | char 0.50 / agree 0.39 / abl 0.70 / 10581 edges | char 0.50 / agree 0.40 / abl 0.70 / 9975 edges | char 0.49 / agree 0.39 / abl 0.70 / 10267 edges |
| Dijkstra | Weight Grad | char 0.61 / agree 0.67 / abl 0.56 / 11054 edges | char 0.66 / agree 0.66 / abl 0.65 / 9331 edges | char 0.64 / agree 0.67 / abl 0.63 / 9825 edges |
| Dijkstra | EAP | char 0.66 / agree 0.79 / abl 0.56 / 11375 edges | char 0.64 / agree 0.77 / abl 0.55 / 10494 edges | char 0.64 / agree 0.77 / abl 0.55 / 10541 edges |
| Dijkstra | EAP-IG | char 0.64 / agree 0.83 / abl 0.53 / 11370 edges | char 0.63 / agree 0.82 / abl 0.51 / 10522 edges | char 0.63 / agree 0.83 / abl 0.52 / 10564 edges |
| Prim | Weight Grad | char 0.54 / agree 0.42 / abl 0.75 / 11104 edges | char 0.55 / agree 0.44 / abl 0.75 / 9462 edges | char 0.55 / agree 0.43 / abl 0.75 / 9922 edges |
| Prim | EAP | char 0.62 / agree 0.56 / abl 0.68 / 11387 edges | char 0.60 / agree 0.53 / abl 0.68 / 10445 edges | char 0.60 / agree 0.54 / abl 0.68 / 10527 edges |
| Prim | EAP-IG | char 0.60 / agree 0.54 / abl 0.68 / 11372 edges | char 0.58 / agree 0.52 / abl 0.66 / 10459 edges | char 0.58 / agree 0.52 / abl 0.66 / 10544 edges |
| B-F | Weight Grad | char 0.60 / agree 0.63 / abl 0.60 / 11169 edges | char 0.60 / agree 0.63 / abl 0.59 / 9346 edges | char 0.61 / agree 0.64 / abl 0.61 / 9955 edges |
| B-F | EAP | char 0.62 / agree 0.72 / abl 0.54 / 11404 edges | char 0.62 / agree 0.72 / abl 0.55 / 10333 edges | char 0.62 / agree 0.73 / abl 0.55 / 10365 edges |
| B-F | EAP-IG | char 0.63 / agree 0.71 / abl 0.57 / 11394 edges | char 0.63 / agree 0.70 / abl 0.57 / 10477 edges | char 0.63 / agree 0.71 / abl 0.58 / 10523 edges |
| Art. Pts. | Weight Grad | char 0.25 / agree 0.85 / abl 0.15 / 10514 edges | char 0.25 / agree 0.81 / abl 0.15 / 8905 edges | char 0.25 / agree 0.80 / abl 0.15 / 9313 edges |
| Art. Pts. | EAP | char 0.25 / agree 0.79 / abl 0.15 / 10609 edges | char 0.24 / agree 0.76 / abl 0.15 / 10117 edges | char 0.24 / agree 0.75 / abl 0.15 / 10244 edges |
| Art. Pts. | EAP-IG | char 0.25 / agree 0.75 / abl 0.15 / 10598 edges | char 0.25 / agree 0.75 / abl 0.15 / 10145 edges | char 0.25 / agree 0.74 / abl 0.15 / 10287 edges |
| Bridges | Weight Grad | char 0.39 / agree 0.78 / abl 0.33 / 10496 edges | char 0.44 / agree 0.87 / abl 0.36 / 9046 edges | char 0.45 / agree 0.87 / abl 0.37 / 9263 edges |
| Bridges | EAP | char 0.34 / agree 0.88 / abl 0.23 / 10591 edges | char 0.38 / agree 0.88 / abl 0.27 / 10122 edges | char 0.37 / agree 0.88 / abl 0.26 / 10233 edges |
| Bridges | EAP-IG | char 0.39 / agree 0.88 / abl 0.29 / 10577 edges | char 0.40 / agree 0.88 / abl 0.30 / 10103 edges | char 0.40 / agree 0.88 / abl 0.30 / 10287 edges |

## Construction time (all 10 K, CPU)

| algorithm | mean s per (task, method) | max | total s per seed |
|---|---|---|---|
| Top-K | 0.6 | 0.9 | 12 |
| Longest Path | 17.9 | 26.8 | 375 |
