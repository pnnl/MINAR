# Pilot: |score| per node vs per graph (seed 0, zero corruption)

Mean over the notebook K grid (1000..10000). Characterization score: per graph -> per node.

| task | method | Spearman of edge scores | Jaccard K=1000 / 10000 | char. score per graph -> per node |
|---|---|---|---|---|
| bfs | EAP | 0.990 | 0.30 / 0.76 | 0.483 -> 0.444 |
| bfs | EAP-IG | 0.980 | 0.36 / 0.70 | 0.487 -> 0.475 |
| dfs | EAP | 0.946 | 0.52 / 0.85 | 0.478 -> 0.451 |
| dfs | EAP-IG | 0.960 | 0.41 / 0.82 | 0.502 -> 0.455 |
| dijkstra | EAP | 0.995 | 0.50 / 0.81 | 0.709 -> 0.683 |
| dijkstra | EAP-IG | 0.994 | 0.43 / 0.78 | 0.715 -> 0.708 |
| mst_prim | EAP | 0.966 | 0.36 / 0.78 | 0.497 -> 0.499 |
| mst_prim | EAP-IG | 0.969 | 0.33 / 0.77 | 0.491 -> 0.494 |
| bellman_ford | EAP | 0.983 | 0.32 / 0.75 | 0.551 -> 0.609 |
| bellman_ford | EAP-IG | 0.970 | 0.40 / 0.74 | 0.642 -> 0.603 |
| articulation_points | EAP | 0.991 | 0.65 / 0.87 | 0.146 -> 0.146 |
| articulation_points | EAP-IG | 0.994 | 0.65 / 0.86 | 0.146 -> 0.146 |
| bridges | EAP | 0.977 | 0.62 / 0.87 | 0.364 -> 0.367 |
| bridges | EAP-IG | 0.981 | 0.63 / 0.87 | 0.369 -> 0.368 |
| **mean** | EAP | 0.978 | 0.47 / 0.81 | 0.461 -> 0.457 |
| **mean** | EAP-IG | 0.978 | 0.46 / 0.79 | 0.479 -> 0.464 |
