# |score| after summing vs per sample

`after` (default): |sum over samples of the signed score|; `per sample`: sum over samples of |per-sample score|. Every method splits the batch score into per-graph terms that sum to it (same per-node normalization as the default). Means over seeds, tasks and Ks.

## zero corruption (seeds [0, 1, 2])

| method | char. score after | char. score per sample | cells per sample better | Jaccard K=1000 | K=5000 | K=10000 |
|---|---|---|---|---|---|---|
| weight_grad | 0.440 | 0.458 | 123/210 (worse 53) | 0.79 | 0.80 | 0.81 |
| EAP (corrected) | 0.464 | 0.472 | 100/210 (worse 84) | 0.75 | 0.81 | 0.83 |
| EAP-IG (corrected) | 0.472 | 0.482 | 111/210 (worse 79) | 0.77 | 0.82 | 0.83 |

## random corruption (seeds [0, 1, 2])

| method | char. score after | char. score per sample | cells per sample better | Jaccard K=1000 | K=5000 | K=10000 |
|---|---|---|---|---|---|---|
| weight_grad | 0.430 | 0.453 | 128/210 (worse 51) | 0.57 | 0.65 | 0.70 |
| EAP (corrected) | 0.484 | 0.485 | 96/210 (worse 103) | 0.64 | 0.72 | 0.77 |
| EAP-IG (corrected) | 0.494 | 0.488 | 96/210 (worse 103) | 0.66 | 0.74 | 0.78 |

## Spearman correlation of edge scores (after vs per sample)

| corruption | weight_grad | EAP (corrected) | EAP-IG (corrected) |
|---|---|---|---|
| zero | 0.969 (min 0.934) | 0.980 (min 0.956) | 0.979 (min 0.938) |
| random | 0.967 (min 0.936) | 0.977 (min 0.954) | 0.979 (min 0.940) |
