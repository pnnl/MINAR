# Comparisons at K = 10000, all tasks

Means over seeds 0–2 and the tasks of each group (weighted = Dijkstra, Prim, Bellman-Ford). Addition edges are connectors. `char` = characterization score, `agree` = 1 − Fid⁻, `Fid⁺` = Fid⁺. Figures: `figures/*K10000*`; tables: `results/tables/*.tex`.

## Overview with seed noise

Characterization score over all tasks: each seed's mean over the 7 tasks, then mean ± SD over seeds 0–2. The comparison columns give the alternative's mean and, in brackets, the seed-paired difference from the default (same corruption, zero ablation, |score| after summing) ± SD. Seed 2 scores highest for every method, so much of the absolute SD is a shared seed offset; the paired SD is the noise that applies to a comparison.

| method | zero corruption | random corruption | random − zero | patching (zero corr.) | patching (random corr.) | per graph (zero corr.) | per graph (random corr.) | per node (zero corr.) |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.433 ± 0.024 | 0.433 ± 0.024 | +0.000 ± 0.000 | 0.448 (Δ +0.016 ± 0.050) | 0.469 (Δ +0.037 ± 0.010) |  |  |  |
| Weight Grad | 0.491 ± 0.060 | 0.470 ± 0.015 | -0.021 ± 0.048 | 0.411 (Δ -0.080 ± 0.027) | 0.456 (Δ -0.014 ± 0.010) | 0.501 (Δ +0.009 ± 0.009) | 0.477 (Δ +0.007 ± 0.013) | 0.420 (Δ -0.071 ± 0.008) |
| EAP | 0.503 ± 0.047 | 0.519 ± 0.045 | +0.015 ± 0.023 | 0.508 (Δ +0.005 ± 0.045) | 0.538 (Δ +0.020 ± 0.040) | 0.510 (Δ +0.007 ± 0.008) | 0.515 (Δ -0.003 ± 0.018) | 0.504 (Δ +0.001 ± 0.008) |
| EAP-IG | 0.508 ± 0.050 | 0.512 ± 0.038 | +0.004 ± 0.023 | 0.535 (Δ +0.026 ± 0.055) | 0.539 (Δ +0.027 ± 0.038) | 0.518 (Δ +0.010 ± 0.013) | 0.516 (Δ +0.004 ± 0.027) | 0.517 (Δ +0.009 ± 0.021) |

## Zero vs random corruption

char, zero / random corruption; weighted Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight | 0.525 / 0.525 | 0.364 / 0.364 | 0.433 / 0.433 | - | - | - |
| Weight Grad | 0.600 / 0.609 | 0.410 / 0.365 | 0.491 / 0.470 | 0.903 | 0.766 | 0.825 |
| EAP | 0.624 / 0.655 | 0.413 / 0.417 | 0.503 / 0.519 | 0.740 | 0.753 | 0.747 |
| EAP-IG | 0.617 / 0.621 | 0.427 / 0.431 | 0.508 / 0.512 | 0.710 | 0.717 | 0.714 |

Per task, char zero / random corruption:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | **mean** |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.475 / 0.475 | 0.470 / 0.470 | 0.561 / 0.561 | 0.436 / 0.436 | 0.578 / 0.578 | 0.246 / 0.246 | 0.264 / 0.264 | 0.433 / 0.433 |
| Weight Grad | 0.509 / 0.527 | 0.436 / 0.436 | 0.643 / 0.652 | 0.548 / 0.543 | 0.608 / 0.634 | 0.249 / 0.248 | 0.447 / 0.250 | 0.491 / 0.470 |
| EAP | 0.550 / 0.548 | 0.489 / 0.453 | 0.645 / 0.687 | 0.603 / 0.585 | 0.623 / 0.691 | 0.244 / 0.224 | 0.368 / 0.440 | 0.503 / 0.519 |
| EAP-IG | 0.563 / 0.550 | 0.494 / 0.496 | 0.634 / 0.657 | 0.584 / 0.548 | 0.632 / 0.658 | 0.247 / 0.242 | 0.404 / 0.435 | 0.508 / 0.512 |

Per task, weighted Jaccard between the zero- and random-corruption circuits:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | **mean** |
|---|---|---|---|---|---|---|---|---|
| Weight Grad | 0.944 | 0.934 | 0.923 | 0.868 | 0.918 | 0.666 | 0.520 | 0.825 |
| EAP | 0.720 | 0.775 | 0.751 | 0.768 | 0.700 | 0.762 | 0.754 | 0.747 |
| EAP-IG | 0.724 | 0.733 | 0.728 | 0.733 | 0.671 | 0.727 | 0.684 | 0.714 |

## Zero ablation vs patching, zero corruption

zero ablation → patching. Normalized agreement = (agree − floor) / (1 − floor), floor = empty-circuit agreement under the same intervention.

| method | weighted char | unweighted char | all char | weighted agree | unweighted agree | all agree | all normalized agree | all Fid⁺ |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.525 → 0.586 | 0.364 → 0.345 | 0.433 → 0.448 | 0.535 → 0.519 | 0.566 → 0.552 | 0.553 → 0.538 | -0.612 → -0.190 | 0.459 → 0.535 |
| Weight Grad | 0.600 → 0.491 | 0.410 → 0.351 | 0.491 → 0.411 | 0.578 → 0.391 | 0.705 → 0.566 | 0.651 → 0.491 | 0.221 → -0.277 | 0.513 → 0.520 |
| EAP | 0.624 → 0.660 | 0.413 → 0.394 | 0.503 → 0.508 | 0.680 → 0.632 | 0.716 → 0.646 | 0.701 → 0.640 | 0.271 → 0.210 | 0.473 → 0.535 |
| EAP-IG | 0.617 → 0.677 | 0.427 → 0.428 | 0.508 → 0.535 | 0.685 → 0.662 | 0.726 → 0.688 | 0.709 → 0.677 | 0.238 → 0.013 | 0.475 → 0.537 |

Per task, char zero ablation → patching:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | 0.475 → 0.376 | 0.470 → 0.460 | 0.561 → 0.654 | 0.436 → 0.538 | 0.578 → 0.565 | 0.246 → 0.251 | 0.264 → 0.295 |
| Weight Grad | 0.509 → 0.446 | 0.436 → 0.430 | 0.643 → 0.588 | 0.548 → 0.496 | 0.608 → 0.390 | 0.249 → 0.251 | 0.447 → 0.276 |
| EAP | 0.550 → 0.509 | 0.489 → 0.526 | 0.645 → 0.750 | 0.603 → 0.631 | 0.623 → 0.599 | 0.244 → 0.250 | 0.368 → 0.291 |
| EAP-IG | 0.563 → 0.667 | 0.494 → 0.500 | 0.634 → 0.763 | 0.584 → 0.610 | 0.632 → 0.659 | 0.247 → 0.250 | 0.404 → 0.294 |

## Zero ablation vs patching, random corruption

zero ablation → patching. Normalized agreement = (agree − floor) / (1 − floor), floor = empty-circuit agreement under the same intervention.

| method | weighted char | unweighted char | all char | weighted agree | unweighted agree | all agree | all normalized agree | all Fid⁺ |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.525 → 0.556 | 0.364 → 0.405 | 0.433 → 0.469 | 0.535 → 0.541 | 0.566 → 0.644 | 0.553 → 0.600 | -0.612 → 0.165 | 0.459 → 0.479 |
| Weight Grad | 0.609 → 0.516 | 0.365 → 0.410 | 0.470 → 0.456 | 0.581 → 0.473 | 0.705 → 0.658 | 0.652 → 0.579 | 0.208 → 0.129 | 0.489 → 0.481 |
| EAP | 0.655 → 0.622 | 0.417 → 0.475 | 0.519 → 0.538 | 0.672 → 0.689 | 0.687 → 0.801 | 0.681 → 0.753 | 0.220 → 0.496 | 0.514 → 0.480 |
| EAP-IG | 0.621 → 0.627 | 0.431 → 0.473 | 0.512 → 0.539 | 0.647 → 0.700 | 0.727 → 0.786 | 0.693 → 0.749 | 0.285 → 0.464 | 0.497 → 0.479 |

Per task, char zero ablation → patching:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | 0.475 → 0.517 | 0.470 → 0.416 | 0.561 → 0.561 | 0.436 → 0.555 | 0.578 → 0.552 | 0.246 → 0.349 | 0.264 → 0.336 |
| Weight Grad | 0.527 → 0.543 | 0.436 → 0.410 | 0.652 → 0.536 | 0.543 → 0.492 | 0.634 → 0.520 | 0.248 → 0.352 | 0.250 → 0.336 |
| EAP | 0.548 → 0.581 | 0.453 → 0.624 | 0.687 → 0.640 | 0.585 → 0.598 | 0.691 → 0.629 | 0.224 → 0.354 | 0.440 → 0.341 |
| EAP-IG | 0.550 → 0.581 | 0.496 → 0.621 | 0.657 → 0.641 | 0.548 → 0.607 | 0.658 → 0.632 | 0.242 → 0.350 | 0.435 → 0.340 |

## |score| after summing vs per graph, zero corruption

char after summing → per graph; weighted Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight Grad | 0.600 → 0.616 | 0.410 → 0.414 | 0.491 → 0.501 | 0.837 | 0.906 | 0.877 |
| EAP | 0.624 → 0.636 | 0.413 → 0.416 | 0.503 → 0.510 | 0.885 | 0.906 | 0.897 |
| EAP-IG | 0.617 → 0.637 | 0.427 → 0.429 | 0.508 → 0.518 | 0.884 | 0.905 | 0.896 |

## |score| after summing vs per graph, random corruption

char after summing → per graph; weighted Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight Grad | 0.609 → 0.619 | 0.365 → 0.370 | 0.470 → 0.477 | 0.747 | 0.826 | 0.792 |
| EAP | 0.655 → 0.649 | 0.417 → 0.415 | 0.519 → 0.515 | 0.842 | 0.860 | 0.852 |
| EAP-IG | 0.621 → 0.650 | 0.431 → 0.416 | 0.512 → 0.516 | 0.848 | 0.861 | 0.855 |

Per-node |score| (seeds 0–2, zero corruption): `results/pilot_per_node.md`, `results/tables/pilot_abs_mode_K10000.tex`.

