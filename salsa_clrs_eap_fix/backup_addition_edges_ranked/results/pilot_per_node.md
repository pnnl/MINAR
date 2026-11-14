# Pilot: where the absolute value is taken (seed 0, zero corruption)

Characterization score, mean over the notebook K grid (1000..10000), for |.| taken
- **overall:** once, after summing over all graphs (the default);
- **per graph:** per test graph, then summed (`<method>-per_sample`);
- **per node:** per node (or edge, for the message modules), summed over steps first.

Spearman and Jaccard compare per node with per graph.

| task | method | Spearman of edge scores | Jaccard K=1000 / 10000 | char: overall | char: per graph | char: per node |
|---|---|---|---|---|---|---|
| bfs | weight_grad | 0.905 | 0.04 / 0.20 | 0.459 | 0.452 | 0.205 |
| bfs | EAP | 0.990 | 0.30 / 0.76 | 0.414 | 0.483 | 0.444 |
| bfs | EAP-IG | 0.980 | 0.36 / 0.70 | 0.487 | 0.487 | 0.475 |
| dfs | weight_grad | 0.950 | 0.13 / 0.52 | 0.446 | 0.443 | 0.445 |
| dfs | EAP | 0.946 | 0.52 / 0.85 | 0.470 | 0.478 | 0.451 |
| dfs | EAP-IG | 0.960 | 0.41 / 0.82 | 0.489 | 0.502 | 0.455 |
| dijkstra | weight_grad | 0.977 | 0.22 / 0.47 | 0.600 | 0.650 | 0.648 |
| dijkstra | EAP | 0.995 | 0.50 / 0.81 | 0.709 | 0.709 | 0.683 |
| dijkstra | EAP-IG | 0.994 | 0.43 / 0.78 | 0.696 | 0.715 | 0.708 |
| mst_prim | weight_grad | 0.959 | 0.27 / 0.56 | 0.435 | 0.418 | 0.452 |
| mst_prim | EAP | 0.966 | 0.36 / 0.78 | 0.505 | 0.497 | 0.499 |
| mst_prim | EAP-IG | 0.969 | 0.33 / 0.77 | 0.509 | 0.491 | 0.494 |
| bellman_ford | weight_grad | 0.893 | 0.03 / 0.20 | 0.591 | 0.618 | 0.413 |
| bellman_ford | EAP | 0.983 | 0.32 / 0.75 | 0.509 | 0.551 | 0.609 |
| bellman_ford | EAP-IG | 0.970 | 0.40 / 0.74 | 0.602 | 0.642 | 0.603 |
| articulation_points | weight_grad | 0.997 | 0.67 / 0.74 | 0.147 | 0.147 | 0.147 |
| articulation_points | EAP | 0.991 | 0.65 / 0.87 | 0.146 | 0.146 | 0.146 |
| articulation_points | EAP-IG | 0.994 | 0.65 / 0.86 | 0.146 | 0.146 | 0.146 |
| bridges | weight_grad | 0.966 | 0.58 / 0.73 | 0.400 | 0.411 | 0.374 |
| bridges | EAP | 0.977 | 0.62 / 0.87 | 0.372 | 0.364 | 0.367 |
| bridges | EAP-IG | 0.981 | 0.63 / 0.87 | 0.365 | 0.369 | 0.368 |
| **mean** | weight_grad | 0.950 | 0.28 / 0.49 | 0.440 | 0.448 | 0.383 |
| **mean** | EAP | 0.978 | 0.47 / 0.81 | 0.446 | 0.461 | 0.457 |
| **mean** | EAP-IG | 0.978 | 0.46 / 0.79 | 0.471 | 0.479 | 0.464 |
