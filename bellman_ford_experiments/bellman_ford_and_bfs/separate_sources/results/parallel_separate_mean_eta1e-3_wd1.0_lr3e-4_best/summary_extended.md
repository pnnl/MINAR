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

SP circuit grown from output_sp with SP-loss (MSE) scores, BFS circuit from output_bfs with BFS-loss (BCE) scores, each at its smallest sufficient K (SP loss <= model + 0.001; BFS accuracy >= model - 0.005; every K up to 30, then K x 1.25 up to the full greedy order (every edge reachable from the output), bisecting the first sufficient block; * found by bisection, > not sufficient even with every edge). Union = both. "BFS circuit reads x_sp" = the shortcut.

| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | union sufficient (seeds) |
|---|---|---|---|---|---|---|---|---|
| Weight | 7378* (6919), 126* (126), 2193* (2193), 213* (213), 616* (615) | 59* (59), 101* (89), 2007* (2006), 103* (94), 124* (117) | 4/5 / 5/5 | 23, 11, 194, 24, 30 | 6932, 183, 2325, 241, 664 | 0.0508 / 0.0504 | 0.9920 / 0.9914 | 5/5 |
| Weight Grad | 797* (710), 147* (130), 18357* (18357), 244* (205), 798* (721) | 213* (85), 343* (189), 2225* (2193), 954* (868), 12034* (12034) | 5/5 / 5/5 | 23, 11, 196, 36, 119 | 742, 314, 18385, 1008, 12054 | 0.0504 / 0.0504 | 0.9905 / 0.9914 | 5/5 |
| EAP | 221* (206), 125* (125), 18357* (18357), 166* (166), 329* (326) | 64* (64), 43* (40), 2236* (2146), 234* (230), 6523* (5961) | 5/5 / 5/5 | 10, 3, 208, 23, 84 | 261, 162, 18390, 324, 5978 | 0.0512 / 0.0504 | 0.9502 / 0.9914 | 3/5 |
| EAP-IG | 263* (263), 125* (125), 2097* (2097), 166* (166), 329* (326) | 68* (68), 57* (56), 1961* (1957), 39* (39), 402* (384) | 5/5 / 5/5 | 26, 3, 192, 5, 34 | 275, 178, 2384, 200, 623 | 0.0503 / 0.0504 | 0.9909 / 0.9914 | 5/5 |
| EAP (lib) | 148* (148), 112* (112), 6507* (5484), 154* (154), 2586* (1912) | 70* (64), 186* (182), 6777* (5595), 862* (661), 146* (138) | 3/5 / 5/5 | 0, 14, 259, 26, 41 | 212, 257, 6903, 716, 1992 | 0.0506 / 0.0504 | 0.9511 / 0.9914 | 3/5 |
| EAP-IG (lib) | 148* (148), 112* (112), 8270* (6823), 154* (154), 2576* (1906) | 61* (52), 184* (150), 7511* (6147), 60* (57), 158* (144) | 2/5 / 5/5 | 0, 11, 279, 0, 42 | 200, 231, 7863, 211, 1998 | 0.0499 / 0.0504 | 0.9914 / 0.9914 | 4/5 |

BFS accuracy on the test nodes where BFS reachability differs from the SP mask, per seed:

| method | model | BFS circuit | union circuit |
|---|---|---|---|
| Weight | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.623, 1.000, 1.000 | 1.000, 1.000, 0.985, 1.000, 1.000 |
| Weight Grad | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.141, 1.000, 0.958 | 1.000, 1.000, 0.994, 1.000, 0.958 |
| EAP | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.869, 1.000, 0.958 | 1.000, 0.318, 0.994, 1.000, 0.958 |
| EAP-IG | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.912, 1.000, 1.000 | 1.000, 1.000, 0.994, 1.000, 1.000 |
| EAP (lib) | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.994, 1.000, 0.318 |
| EAP-IG (lib) | 1.000, 1.000, 0.994, 1.000, 1.000 | 1.000, 1.000, 0.981, 1.000, 1.000 | 1.000, 1.000, 0.994, 1.000, 1.000 |
