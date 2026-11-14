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

SP circuit grown from output_sp with SP-loss (MSE) scores, BFS circuit from output_bfs with BFS-loss (BCE) scores, each at its smallest sufficient K (SP loss <= model + 0.001; BFS accuracy >= model - 0.005; every K up to 30, then K x 1.25 up to the full greedy order (every edge reachable from the output), bisecting the first sufficient block; * found by bisection, > not sufficient even with every edge). Union = both. "BFS circuit reads x_sp" = the shortcut.

| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | union sufficient (seeds) |
|---|---|---|---|---|---|---|---|---|
| Weight | 1114* (1114), 5603* (5556), 1618* (1618), 6187* (6031), 2689* (2681) | 63* (61), 50* (31), 194* (155), 69* (43), 1630* (1627) | 1/5 / 5/5 | 28, 14, 41, 19, 181 | 1124, 5562, 1644, 6034, 2697 | 0.1078 / 0.1073 | 0.9525 / 1.0000 | 4/5 |
| Weight Grad | 1752* (1730), 2451* (2282), 3255* (3219), 18345* (18345), 18351* (18351) | 788* (533), 796* (511), 12407* (12407), 18345* (18345), 18351* (18351) | 5/5 / 5/5 | 71, 84, 230, 392, 392 | 1866, 2448, 12461, 18409, 18415 | 0.1095 / 0.1073 | 0.9995 / 1.0000 | 4/5 |
| EAP | 1333* (1332), 18351* (18351), 1757* (1749), 18345* (18345), 18351* (18351) | 95* (90), 196* (87), 12122* (11517), 1260* (1105), 184* (155) | 5/5 / 5/5 | 31, 33, 211, 155, 48 | 1343, 18360, 11567, 18365, 18366 | 0.1073 / 0.1073 | 1.0000 / 1.0000 | 5/5 |
| EAP-IG | 1258* (1257), 1591* (1572), 1200* (1176), 5719* (5719), 917* (892) | 102* (91), 46* (31), 123* (98), 798* (690), 361* (308) | 5/5 / 5/5 | 34, 13, 16, 122, 34 | 1269, 1583, 1253, 5738, 1145 | 0.1119 / 0.1073 | 0.8291 / 1.0000 | 1/5 |
| EAP (lib) | 3815* (2824), 1868* (1654), 918* (863), 1582* (1281), 3829* (3735) | 165* (146), 3840* (1416), 344* (324), 2269* (1967), 1091* (1091) | 2/5 / 5/5 | 36, 134, 8, 65, 124 | 2841, 2187, 1187, 3048, 3847 | 0.0987 / 0.1073 | 0.9841 / 1.0000 | 1/5 |
| EAP-IG (lib) | 5359* (4353), 2077* (1798), 921* (865), 1579* (1281), 1947* (1750) | 111* (110), 2634* (783), 113* (83), 1159* (993), 215* (136) | 1/5 / 5/5 | 33, 113, 3, 48, 28 | 4360, 2088, 948, 2180, 1884 | 0.1377 / 0.1073 | 0.9191 / 1.0000 | 1/5 |

BFS accuracy on the test nodes where BFS reachability differs from the SP mask, per seed:

| method | model | BFS circuit | union circuit |
|---|---|---|---|
| Weight | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000, 1.000, 0.982 | 1.000, 1.000, 1.000, 0.682, 1.000 |
| Weight Grad | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.981, 1.000, 1.000, 1.000 | 1.000, 0.951, 1.000, 1.000, 1.000 |
| EAP | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000, 0.922, 1.000 | 1.000, 1.000, 1.000, 1.000, 1.000 |
| EAP-IG | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.682, 0.336, 0.833, 0.682 |
| EAP (lib) | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 0.959, 1.000, 1.000 | 1.000, 1.000, 0.528, 0.000, 0.851 |
| EAP-IG (lib) | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 0.994, 1.000, 1.000, 1.000 | 1.000, 1.000, 0.039, 0.682, 0.682 |
