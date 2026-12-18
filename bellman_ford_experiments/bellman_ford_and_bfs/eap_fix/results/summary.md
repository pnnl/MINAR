# Parallel Bellman-Ford + BFS: circuits from the joint-loss scores

Final models of `model_progress/parallel/seed_{0..4}`, original test set (BFS and Bellman-Ford source both node 0). Zero corruption of x and edge weights, joint MSE + 25 BCE loss, greedy circuits, MINAR scores (EAP-IG: 20 steps). SP loss = multiplicative loss / SP-reachable nodes. Sufficient = SP loss <= model + 0.001 and BFS accuracy >= model - 0.005; * = found by the coarse search beyond K = 30 (steps of 10).

## K = 11 circuits

| method | edges | SP loss: circuit / model (mean) | BFS acc: circuit / model (mean) | ablated SP (median) / BFS acc (mean) | reads x_bfs (seeds) | output_bfs <- x_sp (seeds) | shared hidden nodes SP/BFS (per seed) | sufficient K (per seed) | sufficient: reads x_bfs / bfs <- x_sp (seeds) |
|---|---|---|---|---|---|---|---|---|---|
| Weight | 11, 11, 11, 11, 11 | 0.0518 / 0.0549 | 0.9831 / 1.0000 | 2.598e+04 / 0.8161 | 0/5 | 5/5 | 7, 7, 7, 7, 7 | 13, 13, 13, 13, 13 | 0/5 / 5/5 |
| Weight Grad | 10, 10, 10, 10, 10 | 9254.9995 / 0.0549 | 0.8161 / 1.0000 | 2.598e+04 / 0.8161 | 0/5 | 0/5 | 0, 0, 0, 0, 0 | 59*, 95*, 76*, 67*, 65* | 5/5 / 5/5 |
| EAP | 11, 11, 11, 11, 11 | 1637.8608 / 0.0549 | 0.8161 / 1.0000 | 2.598e+04 / 0.8161 | 0/5 | 0/5 | 0, 0, 0, 0, 0 | 16, 15, 15, 16, 14 | 0/5 / 5/5 |
| EAP-IG | 11, 11, 11, 11, 11 | 1637.8608 / 0.0549 | 0.8161 / 1.0000 | 2.598e+04 / 0.8161 | 0/5 | 0/5 | 0, 0, 0, 0, 0 | 16, 14, 15, 15, 14 | 0/5 / 5/5 |
