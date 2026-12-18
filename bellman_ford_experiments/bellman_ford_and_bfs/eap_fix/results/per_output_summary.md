# Parallel Bellman-Ford + BFS: per-output circuits

Final models of `model_progress/parallel/seed_{0..4}`, original test set (both sources node 0), zero corruption. Each method scores every edge twice, with the SP part (MSE) and the BFS part (BCE) of the joint loss; an SP circuit is grown from output_sp and a BFS circuit from output_bfs (greedy), each at its smallest sufficient K (SP: loss <= model + 0.001; BFS: accuracy >= model - 0.005; every K up to 30, then steps of 10 up to 100, * = found by the coarse search, > = not sufficient by K = 100). The comparison circuit is their union. Scores: MINAR (EAP-IG: 20 steps). "BFS circuit reads x_sp" is the shortcut: output_bfs computed from the distance input.

## Per-output and union circuits

| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | union sufficient (seeds) |
|---|---|---|---|---|---|---|---|---|
| Weight | 10 (10), 10 (10), 10 (10), 10 (10), 10 (10) | 8 (8), 8 (8), 8 (8), 8 (8), 8 (8) | 5/5 / 0/5 | 7, 7, 7, 7, 7 | 11, 11, 11, 11, 11 | 0.0518 / 0.0549 | 0.9831 / 1.0000 | 0/5 |
| Weight Grad | 15 (15), 13 (12), 16 (16), 16 (16), 13 (12) | 16 (16), 17 (17), 16 (16), 16 (16), 17 (17) | 5/5 / 5/5 | 8, 7, 8, 8, 7 | 18, 18, 18, 18, 18 | 0.0549 / 0.0549 | 1.0000 / 1.0000 | 5/5 |
| EAP | 13 (13), 10 (10), 13 (13), 13 (13), 10 (10) | 12 (12), 12 (12), 12 (12), 12 (12), 12 (12) | 5/5 / 0/5 | 8, 7, 8, 8, 7 | 15, 13, 15, 15, 13 | 0.0519 / 0.0549 | 1.0000 / 1.0000 | 5/5 |
| EAP-IG | 13 (13), 10 (10), 13 (13), 13 (13), 10 (10) | 12 (12), 12 (12), 12 (12), 12 (12), 12 (12) | 5/5 / 0/5 | 8, 7, 8, 8, 7 | 15, 13, 15, 15, 13 | 0.0519 / 0.0549 | 1.0000 / 1.0000 | 5/5 |
