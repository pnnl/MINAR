# Separate BFS / Bellman-Ford sources

Old = `model_progress/parallel` (both sources node 0 in training); new = `model_progress/parallel_separate_mean_eta2e-4_wd1.0_lr3e-4` (`train_separate.py`: BFS source != Bellman-Ford source, 41 original + 40 generated training graphs). Test sets: the original (`same source`) and `data/separate_test_data.pt` (`separate sources`: same graphs and Bellman-Ford labels, BFS source != 0). "Where masks differ" = test nodes whose BFS reachability differs from the SP mask, where the shortcut "reachable <=> finite distance" is wrong (616 of 12945 separate-source test nodes).

## 1. Behaviour (per seed)

| model | test set | SP loss | BFS accuracy | BFS accuracy where masks differ |
|---|---|---|---|---|
| old (same-source training) | same source | 0.0519, 0.0604, 0.0519, 0.0499, 0.0602 | 1.0000, 1.0000, 1.0000, 1.0000, 1.0000 | - |
| old (same-source training) | separate sources | 0.0520, 0.0603, 0.0519, 0.0499, 0.0604 | 0.9524, 0.9524, 0.9524, 0.9524, 0.9524 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| new (parallel_separate_mean_eta2e-4_wd1.0_lr3e-4) | same source | 0.0604, 0.1519, 0.1544, 0.4144, 0.2350 | 1.0000, 1.0000, 1.0000, 0.9981, 1.0000 | - |
| new (parallel_separate_mean_eta2e-4_wd1.0_lr3e-4) | separate sources | 0.0563, 0.0501, 0.0777, 0.2637, 0.0885 | 1.0000, 1.0000, 1.0000, 1.0000, 1.0000 | 1.000, 1.000, 1.000, 1.000, 1.000 |

## 2. Per-output circuits of the new models (separate-source test set)

SP circuit grown from output_sp with SP-loss (MSE) scores, BFS circuit from output_bfs with BFS-loss (BCE) scores, each at its smallest sufficient K (SP loss <= model + 0.001; BFS accuracy >= model - 0.005; every K up to 30, then steps of 10 up to 100; * coarse search, > not sufficient). Union = both. "BFS circuit reads x_sp" = the shortcut.

| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | union sufficient (seeds) |
|---|---|---|---|---|---|---|---|---|
| Weight | >100 (0), >100 (0), >100 (0), >100 (79), >100 (0) | 63* (61), 50* (31), >100 (67), 69* (43), >100 (28) | 0/5 / 5/5 | 0, 0, 0, 18, 0 | 61, 31, 67, 87, 28 | 103735.2227 / 0.1073 | 0.7598 / 1.0000 | 0/5 |
| Weight Grad | >100 (89), >100 (68), >100 (64), >100 (76), >100 (58) | >100 (52), >100 (85), >100 (44), >100 (0), >100 (33) | 4/5 / 0/5 | 0, 0, 0, 0, 0 | 141, 153, 108, 76, 91 | 103310.0537 / 0.1073 | 0.4402 / 1.0000 | 0/5 |
| EAP | >100 (0), >100 (67), >100 (68), >100 (64), >100 (77) | 95* (90), >100 (0), >100 (78), >100 (58), >100 (67) | 4/5 / 3/5 | 0, 0, 1, 3, 0 | 90, 67, 145, 121, 144 | 102974.9290 / 0.1073 | 0.8391 / 1.0000 | 0/5 |
| EAP-IG | >100 (0), >100 (67), >100 (68), >100 (64), >100 (77) | >100 (90), 66* (51), >100 (79), >100 (78), >100 (80) | 5/5 / 5/5 | 0, 0, 2, 3, 0 | 90, 118, 145, 142, 157 | 102941.7869 / 0.1073 | 0.8765 / 1.0000 | 0/5 |
| EAP (lib) | >100 (34), >100 (0), >100 (0), >100 (0), >100 (0) | >100 (55), >100 (0), >100 (0), >100 (54), >100 (0) | 0/5 / 1/5 | 0, 0, 0, 0, 0 | 89, 0, 0, 54, 0 | 5264.9218 / 0.1073 | 0.7988 / 1.0000 | 0/5 |
| EAP-IG (lib) | >100 (34), >100 (0), >100 (0), >100 (0), >100 (0) | >100 (99), >100 (91), >100 (77), >100 (0), >100 (45) | 0/5 / 4/5 | 0, 0, 0, 0, 0 | 133, 91, 77, 0, 45 | 5264.9218 / 0.1073 | 0.5551 / 1.0000 | 0/5 |

BFS accuracy on the test nodes where BFS reachability differs from the SP mask, per seed:

| method | model | BFS circuit | union circuit |
|---|---|---|---|
| Weight | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 0.318, 1.000, 0.318 | 1.000, 1.000, 0.318, 0.682, 0.318 |
| Weight Grad | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.682, 0.682, 0.318, 0.318, 0.682 | 0.682, 0.682, 0.318, 0.318, 0.682 |
| EAP | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.318, 0.318, 0.318, 0.318 | 1.000, 0.318, 0.318, 0.318, 0.318 |
| EAP-IG | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.823, 1.000, 0.318, 0.318, 0.823 | 0.823, 1.000, 0.318, 0.318, 0.823 |
| EAP (lib) | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.318, 0.318, 0.318, 0.318, 0.318 | 0.318, 0.318, 0.318, 0.318, 0.318 |
| EAP-IG (lib) | 1.000, 1.000, 1.000, 1.000, 1.000 | 0.755, 0.682, 0.318, 0.318, 0.682 | 0.755, 0.682, 0.318, 0.318, 0.682 |
