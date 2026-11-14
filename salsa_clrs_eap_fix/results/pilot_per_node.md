# Pilot: where the absolute value is taken (zero corruption)

Characterization score at K = 10000, seeds 0, 1, 2, for |.| taken
- **after summing:** once, after summing over all graphs (the default);
- **per graph:** per test graph, then summed (`<method>-per_sample`);
- **per node:** per node (or edge, for the message modules), summed over steps first.

Spearman (of the edge scores) and Jaccard (of the circuits) compare per node with per graph. Task rows are means over seeds; the **mean** rows are each seed's mean over tasks, then mean ± SD over seeds (seeds with every task only).

| task | method | Spearman | Jaccard | char: after summing | char: per graph | char: per node |
|---|---|---|---|---|---|---|
| bfs | weight_grad | 0.898 | 0.193 | 0.509 | 0.530 | 0.222 |
| bfs | EAP | 0.978 | 0.756 | 0.550 | 0.563 | 0.557 |
| bfs | EAP-IG | 0.975 | 0.714 | 0.563 | 0.578 | 0.579 |
| dfs | weight_grad | 0.962 | 0.504 | 0.436 | 0.441 | 0.435 |
| dfs | EAP | 0.967 | 0.831 | 0.489 | 0.490 | 0.480 |
| dfs | EAP-IG | 0.975 | 0.833 | 0.494 | 0.484 | 0.481 |
| dijkstra | weight_grad | 0.970 | 0.410 | 0.643 | 0.663 | 0.597 |
| dijkstra | EAP | 0.991 | 0.819 | 0.645 | 0.670 | 0.664 |
| dijkstra | EAP-IG | 0.989 | 0.783 | 0.634 | 0.656 | 0.671 |
| mst_prim | weight_grad | 0.971 | 0.552 | 0.548 | 0.526 | 0.511 |
| mst_prim | EAP | 0.979 | 0.794 | 0.603 | 0.622 | 0.610 |
| mst_prim | EAP-IG | 0.986 | 0.770 | 0.584 | 0.623 | 0.615 |
| bellman_ford | weight_grad | 0.908 | 0.229 | 0.608 | 0.660 | 0.521 |
| bellman_ford | EAP | 0.985 | 0.748 | 0.623 | 0.617 | 0.604 |
| bellman_ford | EAP-IG | 0.983 | 0.735 | 0.632 | 0.632 | 0.627 |
| articulation_points | weight_grad | 0.996 | 0.761 | 0.249 | 0.247 | 0.246 |
| articulation_points | EAP | 0.992 | 0.863 | 0.244 | 0.207 | 0.213 |
| articulation_points | EAP-IG | 0.997 | 0.853 | 0.247 | 0.245 | 0.241 |
| bridges | weight_grad | 0.976 | 0.797 | 0.447 | 0.437 | 0.407 |
| bridges | EAP | 0.974 | 0.861 | 0.368 | 0.403 | 0.398 |
| bridges | EAP-IG | 0.988 | 0.883 | 0.404 | 0.410 | 0.409 |
| **mean** | weight_grad | 0.955 ± 0.010 | 0.492 ± 0.004 | 0.491 ± 0.060 | 0.501 ± 0.069 | 0.420 ± 0.052 |
| **mean** | EAP | 0.981 ± 0.003 | 0.810 ± 0.007 | 0.503 ± 0.047 | 0.510 ± 0.055 | 0.504 ± 0.053 |
| **mean** | EAP-IG | 0.985 ± 0.006 | 0.796 ± 0.003 | 0.508 ± 0.050 | 0.518 ± 0.056 | 0.517 ± 0.053 |

Per seed, mean over tasks (char: after summing / per graph / per node):

| method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| weight_grad | 0.474 / 0.481 / 0.409 | 0.442 / 0.444 / 0.374 | 0.558 / 0.577 / 0.477 |
| EAP | 0.475 / 0.477 / 0.477 | 0.477 / 0.480 / 0.469 | 0.557 / 0.574 / 0.565 |
| EAP-IG | 0.497 / 0.493 / 0.483 | 0.464 / 0.480 / 0.491 | 0.563 / 0.583 / 0.578 |

Seed-paired differences of the mean over tasks, mean ± SD over seeds:

| method | per node − per graph | per node − after summing | per graph − after summing |
|---|---|---|---|
| weight_grad | -0.081 ± 0.017 | -0.071 ± 0.008 | +0.009 ± 0.009 |
| EAP | -0.006 ± 0.006 | +0.001 ± 0.008 | +0.007 ± 0.008 |
| EAP-IG | -0.001 ± 0.011 | +0.009 ± 0.021 | +0.010 ± 0.013 |
