# Separate BFS / Bellman-Ford sources

Old = `model_progress/parallel` (both sources node 0 in training); new = `model_progress/parallel_separate_mean_eta1e-3_wd1.0_lr3e-4` (`train_separate.py`: BFS source != Bellman-Ford source, 41 original + 40 generated training graphs). Test sets: the original (`same source`) and `data/separate_test_data.pt` (`separate sources`: same graphs and Bellman-Ford labels, BFS source != 0). "Where masks differ" = test nodes whose BFS reachability differs from the SP mask, where the shortcut "reachable <=> finite distance" is wrong (616 of 12945 separate-source test nodes).

New models: `model_best.pt` (`select_checkpoints.py`: among the checkpoints every 100 epochs and the final model, the lowest training objective MSE + beta BCE + eta L1 with training BFS accuracy 1; chosen on training data only).

| seed | epoch | train BFS acc | L0 (final model) | note |
|---|---|---|---|---|
| 0 | 17000 | 1.0000 | 267 (562) |  |
| 1 | final | 1.0000 | 214 (214) |  |
| 2 | 19300 | 0.9441 | 2452 (2454) | never reached training BFS accuracy 1 |
| 3 | final | 1.0000 | 262 (262) |  |
| 4 | 18200 | 1.0000 | 766 (6035) |  |

## 1. Behaviour (per seed)

| model | test set | SP loss | BFS accuracy | BFS accuracy where masks differ |
|---|---|---|---|---|
| old (same-source training) | same source | 0.0519, 0.0604, 0.0519, 0.0499, 0.0602 | 1.0000, 1.0000, 1.0000, 1.0000, 1.0000 | - |
| old (same-source training) | separate sources | 0.0520, 0.0603, 0.0519, 0.0499, 0.0604 | 0.9524, 0.9524, 0.9524, 0.9524, 0.9524 | 0.000, 0.000, 0.000, 0.000, 0.000 |
| new (parallel_separate_mean_eta1e-3_wd1.0_lr3e-4_best) | same source | 0.0497, 0.0537, 0.2341, 0.0492, 0.0501 | 1.0000, 1.0000, 0.6171, 1.0000, 1.0000 | - |
| new (parallel_separate_mean_eta1e-3_wd1.0_lr3e-4_best) | separate sources | 0.0496, 0.0532, 0.0503, 0.0493, 0.0498 | 1.0000, 1.0000, 0.9568, 1.0000, 1.0000 | 1.000, 1.000, 0.994, 1.000, 1.000 |

## 2. Per-output circuits of the new models (separate-source test set)

SP circuit grown from output_sp with SP-loss (MSE) scores, BFS circuit from output_bfs with BFS-loss (BCE) scores, each at its smallest sufficient K (SP loss <= model + 0.001; BFS accuracy >= model - 0.005; every K up to 30, then steps of 10 up to 100; * coarse search, > not sufficient). Union = both. "BFS circuit reads x_sp" = the shortcut.

| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | union sufficient (seeds) |
|---|---|---|---|---|---|---|---|---|
| Weight | >100 (99), >100 (100), >100 (38), >100 (94), >100 (95) | 59* (59), >100 (88), >100 (0), >100 (90), >100 (94) | 3/5 / 4/5 | 0, 11, 0, 11, 0 | 158, 159, 38, 151, 189 | 26866.3005 / 0.0504 | 0.4805 / 0.9914 | 0/5 |
| Weight Grad | >100 (97), >100 (100), >100 (73), >100 (97), >100 (83) | >100 (43), >100 (43), >100 (73), >100 (41), >100 (0) | 4/5 / 0/5 | 0, 0, 5, 0, 0 | 140, 143, 142, 138, 83 | 15620.7317 / 0.0504 | 0.3233 / 0.9914 | 0/5 |
| EAP | >100 (99), >100 (100), >100 (90), >100 (99), >100 (84) | 64* (64), 43* (40), >100 (78), >100 (80), >100 (53) | 5/5 / 3/5 | 5, 3, 0, 15, 0 | 158, 137, 168, 141, 137 | 6878.9499 / 0.0504 | 0.8793 / 0.9914 | 0/5 |
| EAP-IG | >100 (99), >100 (100), >100 (90), >100 (99), >100 (84) | 68* (68), >100 (99), >100 (50), 39* (39), >100 (86) | 5/5 / 5/5 | 5, 12, 2, 5, 0 | 162, 173, 138, 133, 170 | 6908.3927 / 0.0504 | 0.9184 / 0.9914 | 0/5 |
| EAP (lib) | >100 (97), >100 (100), >100 (58), >100 (94), >100 (96) | 70* (64), >100 (83), >100 (65), >100 (63), >100 (0) | 2/5 / 4/5 | 0, 7, 0, 12, 0 | 161, 171, 123, 127, 96 | 21112.2440 / 0.0504 | 0.6166 / 0.9914 | 0/5 |
| EAP-IG (lib) | >100 (97), >100 (100), >100 (61), >100 (94), >100 (96) | 61* (52), >100 (84), >100 (59), 60* (57), >100 (0) | 1/5 / 4/5 | 0, 7, 0, 0, 0 | 149, 171, 120, 151, 96 | 21112.2440 / 0.0504 | 0.7598 / 0.9914 | 0/5 |

BFS accuracy on the test nodes where BFS reachability differs from the SP mask, per seed:

| method | model | BFS circuit | union circuit |
|---|---|---|---|
| Weight | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 0.682, 0.318, 0.682, 0.682 | 1.000, 0.682, 0.318, 0.682, 0.682 |
| Weight Grad | 1.000, 1.000, 0.994, 1.000, 1.000 | 0.682, 0.682, 0.614, 0.682, 0.318 | 0.682, 0.682, 0.614, 0.682, 0.318 |
| EAP | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.318, 0.318, 0.318 | 1.000, 1.000, 0.318, 0.318, 0.318 |
| EAP-IG | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.318, 1.000, 0.318 | 1.000, 1.000, 0.318, 1.000, 0.318 |
| EAP (lib) | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 0.682, 0.318, 0.472, 0.318 | 1.000, 0.682, 0.318, 0.596, 0.318 |
| EAP-IG (lib) | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 0.682, 0.318, 1.000, 0.318 | 1.000, 0.682, 0.318, 1.000, 0.318 |
