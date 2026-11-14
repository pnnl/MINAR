# SALSA-CLRS circuit rerun: summary

Mean over seeds. `char` = characterization score (fixed formula), `agree` = 1 - Fid^- (circuit agreement with the full model), `abl` = Fid^+ (1 - agreement of the ablated model). Weight Grad / EAP / EAP-IG: |score| taken once, after summing over samples (default; the per-sample variants are compared in abs_mode_summary.md).

## zero corruption

### K = 1000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.05 / agree 0.59 / abl 0.03 | char 0.51 / agree 0.60 / abl 0.45 | char 0.50 / agree 0.63 / abl 0.44 | char 0.42 / agree 0.62 / abl 0.35 | char 0.12 / agree 0.58 / abl 0.07 | char 0.15 / agree 0.58 / abl 0.09 |
| dfs | char 0.40 / agree 0.32 / abl 0.58 | char 0.41 / agree 0.31 / abl 0.61 | char 0.43 / agree 0.32 / abl 0.68 | char 0.43 / agree 0.32 / abl 0.66 | char 0.40 / agree 0.31 / abl 0.57 | char 0.41 / agree 0.32 / abl 0.57 |
| dijkstra | char 0.31 / agree 0.54 / abl 0.22 | char 0.38 / agree 0.44 / abl 0.36 | char 0.41 / agree 0.50 / abl 0.38 | char 0.46 / agree 0.52 / abl 0.44 | char 0.27 / agree 0.43 / abl 0.20 | char 0.28 / agree 0.43 / abl 0.22 |
| mst_prim | char 0.35 / agree 0.27 / abl 0.52 | char 0.35 / agree 0.28 / abl 0.47 | char 0.40 / agree 0.31 / abl 0.60 | char 0.40 / agree 0.29 / abl 0.65 | char 0.33 / agree 0.28 / abl 0.42 | char 0.32 / agree 0.29 / abl 0.37 |
| bellman_ford | char 0.38 / agree 0.49 / abl 0.31 | char 0.35 / agree 0.46 / abl 0.29 | char 0.43 / agree 0.46 / abl 0.42 | char 0.52 / agree 0.47 / abl 0.63 | char 0.37 / agree 0.46 / abl 0.34 | char 0.33 / agree 0.46 / abl 0.29 |
| articulation_points | char 0.28 / agree 0.85 / abl 0.17 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.55 / agree 0.80 / abl 0.46 | char 0.24 / agree 0.82 / abl 0.15 | char 0.36 / agree 0.76 / abl 0.33 | char 0.34 / agree 0.82 / abl 0.23 | char 0.29 / agree 0.81 / abl 0.18 | char 0.30 / agree 0.82 / abl 0.19 |

### K = 5000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.22 / agree 0.58 / abl 0.14 | char 0.46 / agree 0.74 / abl 0.38 | char 0.56 / agree 0.84 / abl 0.44 | char 0.56 / agree 0.82 / abl 0.45 | char 0.54 / agree 0.59 / abl 0.51 | char 0.54 / agree 0.59 / abl 0.51 |
| dfs | char 0.46 / agree 0.36 / abl 0.69 | char 0.42 / agree 0.32 / abl 0.65 | char 0.44 / agree 0.32 / abl 0.69 | char 0.45 / agree 0.33 / abl 0.70 | char 0.42 / agree 0.31 / abl 0.65 | char 0.43 / agree 0.32 / abl 0.68 |
| dijkstra | char 0.45 / agree 0.56 / abl 0.39 | char 0.58 / agree 0.53 / abl 0.66 | char 0.67 / agree 0.65 / abl 0.71 | char 0.65 / agree 0.66 / abl 0.67 | char 0.44 / agree 0.57 / abl 0.37 | char 0.45 / agree 0.56 / abl 0.40 |
| mst_prim | char 0.37 / agree 0.26 / abl 0.69 | char 0.42 / agree 0.30 / abl 0.77 | char 0.51 / agree 0.38 / abl 0.76 | char 0.51 / agree 0.40 / abl 0.72 | char 0.37 / agree 0.28 / abl 0.56 | char 0.40 / agree 0.31 / abl 0.57 |
| bellman_ford | char 0.51 / agree 0.52 / abl 0.51 | char 0.55 / agree 0.52 / abl 0.64 | char 0.57 / agree 0.55 / abl 0.60 | char 0.65 / agree 0.57 / abl 0.76 | char 0.51 / agree 0.52 / abl 0.50 | char 0.48 / agree 0.53 / abl 0.45 |
| articulation_points | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.82 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.28 / agree 0.60 / abl 0.20 | char 0.26 / agree 0.81 / abl 0.17 | char 0.38 / agree 0.85 / abl 0.28 | char 0.29 / agree 0.81 / abl 0.18 | char 0.38 / agree 0.84 / abl 0.28 | char 0.24 / agree 0.82 / abl 0.15 |

### K = 10000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.46 / agree 0.56 / abl 0.42 | char 0.51 / agree 0.82 / abl 0.39 | char 0.55 / agree 0.86 / abl 0.42 | char 0.56 / agree 0.89 / abl 0.42 | char 0.54 / agree 0.66 / abl 0.47 | char 0.57 / agree 0.65 / abl 0.51 |
| dfs | char 0.48 / agree 0.37 / abl 0.69 | char 0.44 / agree 0.32 / abl 0.69 | char 0.49 / agree 0.38 / abl 0.70 | char 0.49 / agree 0.39 / abl 0.70 | char 0.43 / agree 0.32 / abl 0.66 | char 0.43 / agree 0.32 / abl 0.68 |
| dijkstra | char 0.56 / agree 0.62 / abl 0.52 | char 0.65 / agree 0.61 / abl 0.71 | char 0.66 / agree 0.67 / abl 0.66 | char 0.67 / agree 0.66 / abl 0.69 | char 0.61 / agree 0.62 / abl 0.62 | char 0.62 / agree 0.64 / abl 0.62 |
| mst_prim | char 0.45 / agree 0.34 / abl 0.74 | char 0.53 / agree 0.40 / abl 0.81 | char 0.54 / agree 0.42 / abl 0.78 | char 0.54 / agree 0.42 / abl 0.75 | char 0.49 / agree 0.36 / abl 0.76 | char 0.45 / agree 0.33 / abl 0.72 |
| bellman_ford | char 0.56 / agree 0.59 / abl 0.53 | char 0.68 / agree 0.59 / abl 0.82 | char 0.55 / agree 0.59 / abl 0.52 | char 0.60 / agree 0.60 / abl 0.60 | char 0.52 / agree 0.55 / abl 0.50 | char 0.58 / agree 0.58 / abl 0.59 |
| articulation_points | char 0.25 / agree 0.81 / abl 0.15 | char 0.25 / agree 0.80 / abl 0.15 | char 0.24 / agree 0.75 / abl 0.15 | char 0.25 / agree 0.74 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.26 / agree 0.49 / abl 0.18 | char 0.45 / agree 0.87 / abl 0.37 | char 0.37 / agree 0.88 / abl 0.26 | char 0.40 / agree 0.88 / abl 0.30 | char 0.38 / agree 0.87 / abl 0.27 | char 0.36 / agree 0.83 / abl 0.26 |

Mean characterization score over the 210 (task, K, seed) cells where all methods are present (of 210):

- Weight: 0.371
- Weight Grad: 0.440
- EAP: 0.464
- EAP-IG: 0.472
- EAP (library): 0.402
- EAP-IG (library): 0.402

## random corruption

### K = 1000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.05 / agree 0.59 / abl 0.03 | char 0.52 / agree 0.60 / abl 0.46 | char 0.57 / agree 0.66 / abl 0.51 | char 0.60 / agree 0.70 / abl 0.53 | char 0.09 / agree 0.58 / abl 0.05 | char 0.08 / agree 0.58 / abl 0.04 |
| dfs | char 0.40 / agree 0.32 / abl 0.58 | char 0.41 / agree 0.31 / abl 0.63 | char 0.42 / agree 0.31 / abl 0.66 | char 0.42 / agree 0.31 / abl 0.66 | char 0.41 / agree 0.31 / abl 0.61 | char 0.22 / agree 0.31 / abl 0.27 |
| dijkstra | char 0.31 / agree 0.54 / abl 0.22 | char 0.41 / agree 0.46 / abl 0.40 | char 0.51 / agree 0.56 / abl 0.48 | char 0.47 / agree 0.59 / abl 0.39 | char 0.27 / agree 0.43 / abl 0.20 | char 0.27 / agree 0.43 / abl 0.20 |
| mst_prim | char 0.35 / agree 0.27 / abl 0.52 | char 0.37 / agree 0.28 / abl 0.53 | char 0.41 / agree 0.31 / abl 0.60 | char 0.40 / agree 0.31 / abl 0.56 | char 0.33 / agree 0.29 / abl 0.40 | char 0.29 / agree 0.29 / abl 0.34 |
| bellman_ford | char 0.38 / agree 0.49 / abl 0.31 | char 0.35 / agree 0.46 / abl 0.29 | char 0.49 / agree 0.51 / abl 0.51 | char 0.48 / agree 0.53 / abl 0.48 | char 0.29 / agree 0.46 / abl 0.22 | char 0.26 / agree 0.46 / abl 0.18 |
| articulation_points | char 0.28 / agree 0.85 / abl 0.17 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.26 / agree 0.85 / abl 0.16 | char 0.26 / agree 0.85 / abl 0.16 |
| bridges | char 0.55 / agree 0.80 / abl 0.46 | char 0.57 / agree 0.82 / abl 0.48 | char 0.25 / agree 0.78 / abl 0.16 | char 0.24 / agree 0.80 / abl 0.15 | char 0.45 / agree 0.80 / abl 0.32 | char 0.37 / agree 0.83 / abl 0.26 |

### K = 5000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.22 / agree 0.58 / abl 0.14 | char 0.45 / agree 0.73 / abl 0.37 | char 0.52 / agree 0.83 / abl 0.40 | char 0.57 / agree 0.84 / abl 0.45 | char 0.51 / agree 0.67 / abl 0.41 | char 0.43 / agree 0.63 / abl 0.33 |
| dfs | char 0.46 / agree 0.36 / abl 0.69 | char 0.42 / agree 0.32 / abl 0.65 | char 0.46 / agree 0.35 / abl 0.69 | char 0.48 / agree 0.37 / abl 0.72 | char 0.43 / agree 0.32 / abl 0.69 | char 0.43 / agree 0.32 / abl 0.69 |
| dijkstra | char 0.45 / agree 0.56 / abl 0.39 | char 0.60 / agree 0.54 / abl 0.70 | char 0.69 / agree 0.67 / abl 0.72 | char 0.68 / agree 0.68 / abl 0.70 | char 0.43 / agree 0.48 / abl 0.41 | char 0.50 / agree 0.59 / abl 0.43 |
| mst_prim | char 0.37 / agree 0.26 / abl 0.69 | char 0.40 / agree 0.28 / abl 0.75 | char 0.50 / agree 0.37 / abl 0.79 | char 0.51 / agree 0.39 / abl 0.78 | char 0.38 / agree 0.29 / abl 0.58 | char 0.38 / agree 0.29 / abl 0.61 |
| bellman_ford | char 0.51 / agree 0.52 / abl 0.51 | char 0.57 / agree 0.53 / abl 0.65 | char 0.70 / agree 0.60 / abl 0.84 | char 0.70 / agree 0.59 / abl 0.85 | char 0.44 / agree 0.49 / abl 0.43 | char 0.46 / agree 0.51 / abl 0.46 |
| articulation_points | char 0.25 / agree 0.85 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 | char 0.24 / agree 0.73 / abl 0.15 | char 0.25 / agree 0.79 / abl 0.15 | char 0.25 / agree 0.84 / abl 0.15 | char 0.25 / agree 0.85 / abl 0.15 |
| bridges | char 0.28 / agree 0.60 / abl 0.20 | char 0.20 / agree 0.85 / abl 0.12 | char 0.43 / agree 0.89 / abl 0.33 | char 0.35 / agree 0.66 / abl 0.31 | char 0.35 / agree 0.82 / abl 0.26 | char 0.41 / agree 0.80 / abl 0.36 |

### K = 10000

| task | Weight | Weight Grad | EAP | EAP-IG | EAP (library) | EAP-IG (library) |
|---|---|---|---|---|---|---|
| bfs | char 0.46 / agree 0.56 / abl 0.42 | char 0.53 / agree 0.82 / abl 0.42 | char 0.55 / agree 0.86 / abl 0.42 | char 0.55 / agree 0.88 / abl 0.42 | char 0.48 / agree 0.79 / abl 0.38 | char 0.49 / agree 0.78 / abl 0.41 |
| dfs | char 0.48 / agree 0.37 / abl 0.69 | char 0.44 / agree 0.32 / abl 0.68 | char 0.45 / agree 0.34 / abl 0.69 | char 0.50 / agree 0.38 / abl 0.70 | char 0.43 / agree 0.32 / abl 0.68 | char 0.44 / agree 0.32 / abl 0.68 |
| dijkstra | char 0.56 / agree 0.62 / abl 0.52 | char 0.64 / agree 0.61 / abl 0.68 | char 0.65 / agree 0.67 / abl 0.64 | char 0.67 / agree 0.66 / abl 0.69 | char 0.58 / agree 0.62 / abl 0.56 | char 0.62 / agree 0.63 / abl 0.65 |
| mst_prim | char 0.45 / agree 0.34 / abl 0.74 | char 0.50 / agree 0.36 / abl 0.81 | char 0.53 / agree 0.40 / abl 0.78 | char 0.54 / agree 0.41 / abl 0.81 | char 0.44 / agree 0.33 / abl 0.66 | char 0.43 / agree 0.33 / abl 0.61 |
| bellman_ford | char 0.56 / agree 0.59 / abl 0.53 | char 0.69 / agree 0.58 / abl 0.85 | char 0.65 / agree 0.60 / abl 0.73 | char 0.63 / agree 0.58 / abl 0.71 | char 0.60 / agree 0.56 / abl 0.66 | char 0.53 / agree 0.56 / abl 0.54 |
| articulation_points | char 0.25 / agree 0.81 / abl 0.15 | char 0.25 / agree 0.79 / abl 0.15 | char 0.22 / agree 0.67 / abl 0.15 | char 0.24 / agree 0.76 / abl 0.15 | char 0.24 / agree 0.72 / abl 0.15 | char 0.24 / agree 0.74 / abl 0.15 |
| bridges | char 0.26 / agree 0.49 / abl 0.18 | char 0.25 / agree 0.88 / abl 0.15 | char 0.44 / agree 0.88 / abl 0.33 | char 0.44 / agree 0.88 / abl 0.32 | char 0.32 / agree 0.85 / abl 0.21 | char 0.29 / agree 0.82 / abl 0.18 |

Mean characterization score over the 210 (task, K, seed) cells where all methods are present (of 210):

- Weight: 0.371
- Weight Grad: 0.430
- EAP: 0.484
- EAP-IG: 0.494
- EAP (library): 0.389
- EAP-IG (library): 0.386

## Timing

GPU: NVIDIA RTX A2000 8GB Laptop GPU; 128 scoring samples per task, batch 32; median of 3 repeats; EAP-IG with 20 steps. Score computation only (calculate_scores adds ~29.6s per task for loaders and edge-attribute assignment, the same for every method).

| method | mean s/task | total s (7 tasks) | max peak GPU MiB |
|---|---|---|---|
| Weight Grad | 1.42 | 10.0 | 3230 |
| EAP | 1.40 | 9.8 | 2002 |
| EAP-IG | 33.18 | 232.3 | 3276 |
| EAP (library) | 2.20 | 15.4 | 4788 |
| EAP-IG (library) | 37.24 | 260.7 | 8374 |
| Weight Grad (per sample) | 3.80 | 26.6 | 3247 |
| EAP (per sample) | 2.39 | 16.7 | 2002 |
| EAP-IG (per sample) | 34.20 | 239.4 | 3276 |
