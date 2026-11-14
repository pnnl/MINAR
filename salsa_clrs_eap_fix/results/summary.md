# SALSA-CLRS circuit rerun: summary

Mean over seeds. `char` = characterization score (fixed formula), `agree` = 1 - Fid^- (circuit agreement with the full model), `abl` = Fid^+ (1 - agreement of the ablated model). Weight Grad / EAP / EAP-IG: |score| taken once, after summing over samples (default; the per-sample variants are compared in abs_mode_summary.md).

## zero corruption

### K = 1000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.14 / agree 0.60 / abl 0.09 | char 0.51 / agree 0.60 / abl 0.45 | char 0.50 / agree 0.63 / abl 0.44 | char 0.42 / agree 0.62 / abl 0.35 | char 0.12 / agree 0.58 / abl 0.07 | char 0.15 / agree 0.58 / abl 0.09 |
| dfs | char 0.41 / agree 0.32 / abl 0.59 | char 0.41 / agree 0.31 / abl 0.61 | char 0.43 / agree 0.32 / abl 0.68 | char 0.43 / agree 0.32 / abl 0.66 | char 0.40 / agree 0.31 / abl 0.57 | char 0.41 / agree 0.32 / abl 0.57 |
| dijkstra | char 0.34 / agree 0.53 / abl 0.25 | char 0.36 / agree 0.44 / abl 0.32 | char 0.44 / agree 0.46 / abl 0.42 | char 0.58 / agree 0.59 / abl 0.57 | char 0.30 / agree 0.41 / abl 0.23 | char 0.32 / agree 0.42 / abl 0.26 |
| mst_prim | char 0.37 / agree 0.28 / abl 0.56 | char 0.36 / agree 0.28 / abl 0.54 | char 0.45 / agree 0.34 / abl 0.69 | char 0.48 / agree 0.35 / abl 0.78 | char 0.36 / agree 0.29 / abl 0.49 | char 0.36 / agree 0.31 / abl 0.44 |
| bellman_ford | char 0.39 / agree 0.49 / abl 0.33 | char 0.35 / agree 0.46 / abl 0.28 | char 0.40 / agree 0.46 / abl 0.38 | char 0.42 / agree 0.46 / abl 0.39 | char 0.41 / agree 0.45 / abl 0.41 | char 0.41 / agree 0.45 / abl 0.41 |
| articulation_points | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.55 / agree 0.79 / abl 0.44 | char 0.24 / agree 0.82 / abl 0.15 | char 0.36 / agree 0.76 / abl 0.33 | char 0.34 / agree 0.82 / abl 0.23 | char 0.29 / agree 0.81 / abl 0.18 | char 0.30 / agree 0.82 / abl 0.19 |

### K = 5000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.22 / agree 0.55 / abl 0.15 | char 0.46 / agree 0.74 / abl 0.38 | char 0.56 / agree 0.84 / abl 0.44 | char 0.56 / agree 0.82 / abl 0.45 | char 0.54 / agree 0.59 / abl 0.51 | char 0.54 / agree 0.59 / abl 0.51 |
| dfs | char 0.47 / agree 0.36 / abl 0.69 | char 0.42 / agree 0.32 / abl 0.65 | char 0.44 / agree 0.32 / abl 0.69 | char 0.45 / agree 0.33 / abl 0.70 | char 0.42 / agree 0.31 / abl 0.65 | char 0.43 / agree 0.32 / abl 0.68 |
| dijkstra | char 0.48 / agree 0.56 / abl 0.42 | char 0.56 / agree 0.58 / abl 0.56 | char 0.56 / agree 0.68 / abl 0.48 | char 0.57 / agree 0.73 / abl 0.48 | char 0.34 / agree 0.41 / abl 0.31 | char 0.47 / agree 0.52 / abl 0.45 |
| mst_prim | char 0.39 / agree 0.27 / abl 0.74 | char 0.46 / agree 0.35 / abl 0.70 | char 0.49 / agree 0.39 / abl 0.67 | char 0.56 / agree 0.45 / abl 0.73 | char 0.40 / agree 0.30 / abl 0.59 | char 0.41 / agree 0.30 / abl 0.62 |
| bellman_ford | char 0.51 / agree 0.51 / abl 0.52 | char 0.52 / agree 0.55 / abl 0.51 | char 0.54 / agree 0.61 / abl 0.49 | char 0.63 / agree 0.65 / abl 0.63 | char 0.53 / agree 0.49 / abl 0.62 | char 0.53 / agree 0.52 / abl 0.55 |
| articulation_points | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.82 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.25 / agree 0.56 / abl 0.17 | char 0.26 / agree 0.81 / abl 0.17 | char 0.38 / agree 0.85 / abl 0.28 | char 0.29 / agree 0.81 / abl 0.18 | char 0.38 / agree 0.84 / abl 0.28 | char 0.24 / agree 0.82 / abl 0.15 |

### K = 10000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.48 / agree 0.60 / abl 0.42 | char 0.51 / agree 0.82 / abl 0.39 | char 0.55 / agree 0.86 / abl 0.42 | char 0.56 / agree 0.89 / abl 0.42 | char 0.54 / agree 0.66 / abl 0.47 | char 0.57 / agree 0.65 / abl 0.51 |
| dfs | char 0.47 / agree 0.36 / abl 0.69 | char 0.44 / agree 0.32 / abl 0.69 | char 0.49 / agree 0.38 / abl 0.70 | char 0.49 / agree 0.39 / abl 0.70 | char 0.43 / agree 0.32 / abl 0.66 | char 0.43 / agree 0.32 / abl 0.68 |
| dijkstra | char 0.56 / agree 0.63 / abl 0.51 | char 0.64 / agree 0.67 / abl 0.63 | char 0.64 / agree 0.77 / abl 0.55 | char 0.63 / agree 0.83 / abl 0.52 | char 0.51 / agree 0.56 / abl 0.49 | char 0.53 / agree 0.68 / abl 0.44 |
| mst_prim | char 0.44 / agree 0.34 / abl 0.73 | char 0.55 / agree 0.43 / abl 0.75 | char 0.60 / agree 0.54 / abl 0.68 | char 0.58 / agree 0.52 / abl 0.66 | char 0.43 / agree 0.33 / abl 0.66 | char 0.40 / agree 0.29 / abl 0.63 |
| bellman_ford | char 0.58 / agree 0.64 / abl 0.53 | char 0.61 / agree 0.64 / abl 0.61 | char 0.62 / agree 0.73 / abl 0.55 | char 0.63 / agree 0.71 / abl 0.58 | char 0.55 / agree 0.59 / abl 0.52 | char 0.56 / agree 0.60 / abl 0.53 |
| articulation_points | char 0.25 / agree 0.80 / abl 0.15 | char 0.25 / agree 0.80 / abl 0.15 | char 0.24 / agree 0.75 / abl 0.15 | char 0.25 / agree 0.74 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.26 / agree 0.50 / abl 0.18 | char 0.45 / agree 0.87 / abl 0.37 | char 0.37 / agree 0.88 / abl 0.26 | char 0.40 / agree 0.88 / abl 0.30 | char 0.38 / agree 0.87 / abl 0.27 | char 0.36 / agree 0.83 / abl 0.26 |

Mean characterization score over the 210 (task, K, seed) cells where all methods are present (of 210):

- Weight: 0.382
- Weight Grad: 0.437
- EAP: 0.464
- EAP-IG: 0.475
- EAP (library): 0.397
- EAP-IG (library): 0.406

## Timing

GPU: NVIDIA RTX A2000 8GB Laptop GPU; 128 scoring samples per task, batch 32; median of 3 repeats; EAP-IG with 20 steps. Score computation only (calculate_scores adds ~29.6s per task for loaders and edge-attribute assignment, the same for every method).

| method | mean s/task | total s (7 tasks) | max peak GPU MiB |
|---|---|---|---|
| Weight Grad | 1.36 | 9.5 | 3228 |
| EAP | 1.33 | 9.3 | 2001 |
| EAP-IG | 29.42 | 205.9 | 3286 |
| EAP (library) | 2.22 | 15.6 | 4788 |
| EAP-IG (library) | 34.72 | 243.0 | 8374 |
| Weight Grad (per graph) | 3.69 | 25.8 | 3247 |
| EAP (per graph) | 2.33 | 16.3 | 2002 |
| EAP-IG (per graph) | 31.28 | 219.0 | 3276 |
| Weight Grad (per node) | 1.53 | 10.7 | 3322 |
| EAP (per node) | 1.35 | 9.4 | 2045 |
| EAP-IG (per node) | 30.16 | 211.1 | 3272 |

