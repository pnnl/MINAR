# |score| per sample vs after summing

`per sample` (default): sum over samples of |per-sample score|; `after`: |sum over samples of the signed score|. Every method splits the batch score into per-graph terms that sum to it, so both use the same per-node normalization. Means over seeds, tasks and Ks.

## zero corruption (seeds [0, 1, 2])

| method | char. score after | char. score per sample | cells per sample better | Jaccard K=1000 | K=5000 | K=10000 |
|---|---|---|---|---|---|---|
| Weight Grad | 0.440 | 0.455 | 120/210 (worse 55) | 0.79 | 0.80 | 0.82 |
| EAP | 0.464 | 0.472 | 100/210 (worse 84) | 0.75 | 0.81 | 0.83 |
| EAP-IG | 0.472 | 0.482 | 111/210 (worse 79) | 0.77 | 0.82 | 0.83 |

## random corruption (seeds [0, 1, 2])

| method | char. score after | char. score per sample | cells per sample better | Jaccard K=1000 | K=5000 | K=10000 |
|---|---|---|---|---|---|---|
| Weight Grad | 0.430 | 0.451 | 126/210 (worse 53) | 0.57 | 0.65 | 0.71 |
| EAP | 0.484 | 0.485 | 96/210 (worse 103) | 0.64 | 0.72 | 0.77 |
| EAP-IG | 0.494 | 0.488 | 96/210 (worse 103) | 0.66 | 0.74 | 0.78 |

## Spearman correlation of edge scores (after vs per sample)

| corruption | Weight Grad | EAP | EAP-IG |
|---|---|---|---|
| zero | 0.978 (min 0.948) | 0.980 (min 0.956) | 0.979 (min 0.938) |
| random | 0.975 (min 0.957) | 0.977 (min 0.954) | 0.979 (min 0.940) |
