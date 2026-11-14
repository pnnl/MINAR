# Comparisons at K = 10000, all tasks

Means over seeds 0–2 and the tasks of each group (weighted = Dijkstra, Prim, Bellman-Ford). Addition edges are connectors. `char` = characterization score, `agree` = 1 − Fid⁻, `Fid⁺` = Fid⁺. Figures: `figures/*K10000*` and `figures/zero_vs_random_by_method_no_library` (with the library methods: `figures/with_library/`).

## Overview with seed noise

Characterization score over all tasks: each seed's mean over the 7 tasks, then mean ± SD over seeds 0–2. The comparison columns give the alternative's mean and, in brackets, the seed-paired difference from the default (same corruption, zero ablation, |score| after summing) ± SD. Seed 2 scores highest for every method, so much of the absolute SD is a shared seed offset; the paired SD is the noise that applies to a comparison.

| method | zero corruption | random corruption | random − zero | patching (zero corr.) | patching (random corr.) | per graph (zero corr.) | per graph (random corr.) | per node (zero corr.) |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.433 ± 0.024 | 0.433 ± 0.024 | +0.000 ± 0.000 | 0.448 (Δ +0.016 ± 0.050) | 0.469 (Δ +0.037 ± 0.010) |  |  |  |
| Weight Grad | 0.491 ± 0.060 | 0.470 ± 0.015 | -0.021 ± 0.048 | 0.411 (Δ -0.080 ± 0.027) | 0.456 (Δ -0.014 ± 0.010) | 0.501 (Δ +0.009 ± 0.009) | 0.477 (Δ +0.007 ± 0.013) | 0.420 (Δ -0.071 ± 0.008) |
| EAP | 0.503 ± 0.047 | 0.519 ± 0.045 | +0.015 ± 0.023 | 0.508 (Δ +0.005 ± 0.045) | 0.538 (Δ +0.020 ± 0.040) | 0.510 (Δ +0.007 ± 0.008) | 0.515 (Δ -0.003 ± 0.018) | 0.504 (Δ +0.001 ± 0.008) |
| EAP-IG | 0.508 ± 0.050 | 0.512 ± 0.038 | +0.004 ± 0.023 | 0.535 (Δ +0.026 ± 0.055) | 0.539 (Δ +0.027 ± 0.038) | 0.518 (Δ +0.010 ± 0.013) | 0.516 (Δ +0.004 ± 0.027) | 0.517 (Δ +0.009 ± 0.021) |
| EAP (library) | 0.442 ± 0.033 | 0.417 ± 0.027 | -0.025 ± 0.007 | 0.412 (Δ -0.030 ± 0.046) | 0.453 (Δ +0.036 ± 0.021) |  |  |  |
| EAP-IG (library) | 0.442 ± 0.032 | 0.413 ± 0.029 | -0.029 ± 0.005 | 0.429 (Δ -0.012 ± 0.037) | 0.454 (Δ +0.041 ± 0.026) |  |  |  |

## Zero vs random corruption

char, zero / random corruption; Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight | 0.525 / 0.525 | 0.364 / 0.364 | 0.433 / 0.433 | - | - | - |
| Weight Grad | 0.600 / 0.609 | 0.410 / 0.365 | 0.491 / 0.470 | 0.852 | 0.650 | 0.736 |
| EAP | 0.624 / 0.655 | 0.413 / 0.417 | 0.503 / 0.519 | 0.569 | 0.596 | 0.584 |
| EAP-IG | 0.617 / 0.621 | 0.427 / 0.431 | 0.508 / 0.512 | 0.545 | 0.546 | 0.546 |
| EAP (library) | 0.500 / 0.482 | 0.399 / 0.368 | 0.442 / 0.417 | 0.326 | 0.334 | 0.331 |
| EAP-IG (library) | 0.494 / 0.479 | 0.402 / 0.363 | 0.442 / 0.413 | 0.347 | 0.306 | 0.324 |

Per task, char zero / random corruption:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | **mean** |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.475 / 0.475 | 0.470 / 0.470 | 0.561 / 0.561 | 0.436 / 0.436 | 0.578 / 0.578 | 0.246 / 0.246 | 0.264 / 0.264 | 0.433 / 0.433 |
| Weight Grad | 0.509 / 0.527 | 0.436 / 0.436 | 0.643 / 0.652 | 0.548 / 0.543 | 0.608 / 0.634 | 0.249 / 0.248 | 0.447 / 0.250 | 0.491 / 0.470 |
| EAP | 0.550 / 0.548 | 0.489 / 0.453 | 0.645 / 0.687 | 0.603 / 0.585 | 0.623 / 0.691 | 0.244 / 0.224 | 0.368 / 0.440 | 0.503 / 0.519 |
| EAP-IG | 0.563 / 0.550 | 0.494 / 0.496 | 0.634 / 0.657 | 0.584 / 0.548 | 0.632 / 0.658 | 0.247 / 0.242 | 0.404 / 0.435 | 0.508 / 0.512 |
| EAP (library) | 0.542 / 0.476 | 0.426 / 0.431 | 0.512 / 0.603 | 0.434 / 0.357 | 0.553 / 0.486 | 0.251 / 0.243 | 0.377 / 0.324 | 0.442 / 0.417 |
| EAP-IG (library) | 0.567 / 0.488 | 0.433 / 0.436 | 0.527 / 0.585 | 0.396 / 0.379 | 0.561 / 0.473 | 0.251 / 0.242 | 0.357 / 0.287 | 0.442 / 0.413 |

Per task, Jaccard between the zero- and random-corruption circuits:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | **mean** |
|---|---|---|---|---|---|---|---|---|
| Weight Grad | 0.894 | 0.877 | 0.887 | 0.799 | 0.870 | 0.507 | 0.320 | 0.736 |
| EAP | 0.535 | 0.634 | 0.579 | 0.614 | 0.514 | 0.612 | 0.602 | 0.584 |
| EAP-IG | 0.534 | 0.577 | 0.573 | 0.568 | 0.495 | 0.558 | 0.515 | 0.546 |
| EAP (library) | 0.250 | 0.378 | 0.327 | 0.379 | 0.273 | 0.374 | 0.335 | 0.331 |
| EAP-IG (library) | 0.282 | 0.342 | 0.363 | 0.370 | 0.306 | 0.358 | 0.242 | 0.324 |

## Fixed vs library EAP and EAP-IG

char, fixed / library (Δ = fixed − library), per task.

Zero corruption:

| task | EAP: fixed / library | Δ | EAP-IG: fixed / library | Δ |
|---|---|---|---|---|
| BFS | 0.550 / 0.542 | +0.008 | 0.563 / 0.567 | -0.004 |
| DFS | 0.489 / 0.426 | +0.063 | 0.494 / 0.433 | +0.060 |
| Dijkstra | 0.645 / 0.512 | +0.133 | 0.634 / 0.527 | +0.107 |
| Prim | 0.603 / 0.434 | +0.169 | 0.584 / 0.396 | +0.188 |
| B-F | 0.623 / 0.553 | +0.070 | 0.632 / 0.561 | +0.071 |
| Art. Pts. | 0.244 / 0.251 | -0.007 | 0.247 / 0.251 | -0.005 |
| Bridges | 0.368 / 0.377 | -0.009 | 0.404 / 0.357 | +0.047 |
| **mean** | 0.503 / 0.442 | +0.061 | 0.508 / 0.442 | +0.067 |

Random corruption:

| task | EAP: fixed / library | Δ | EAP-IG: fixed / library | Δ |
|---|---|---|---|---|
| BFS | 0.548 / 0.476 | +0.072 | 0.550 / 0.488 | +0.062 |
| DFS | 0.453 / 0.431 | +0.022 | 0.496 / 0.436 | +0.060 |
| Dijkstra | 0.687 / 0.603 | +0.084 | 0.657 / 0.585 | +0.072 |
| Prim | 0.585 / 0.357 | +0.228 | 0.548 / 0.379 | +0.169 |
| B-F | 0.691 / 0.486 | +0.205 | 0.658 / 0.473 | +0.185 |
| Art. Pts. | 0.224 / 0.243 | -0.018 | 0.242 / 0.242 | +0.000 |
| Bridges | 0.440 / 0.324 | +0.116 | 0.435 / 0.287 | +0.148 |
| **mean** | 0.519 / 0.417 | +0.101 | 0.512 / 0.413 | +0.100 |

## Zero ablation vs patching, zero corruption

zero ablation → patching. Normalized agreement = (agree − floor) / (1 − floor), floor = empty-circuit agreement under the same intervention.

| method | weighted char | unweighted char | all char | weighted agree | unweighted agree | all agree | all normalized agree | all Fid⁺ |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.525 → 0.586 | 0.364 → 0.345 | 0.433 → 0.448 | 0.535 → 0.519 | 0.566 → 0.552 | 0.553 → 0.538 | -0.612 → -0.190 | 0.459 → 0.535 |
| Weight Grad | 0.600 → 0.491 | 0.410 → 0.351 | 0.491 → 0.411 | 0.578 → 0.391 | 0.705 → 0.566 | 0.651 → 0.491 | 0.221 → -0.277 | 0.513 → 0.520 |
| EAP | 0.624 → 0.660 | 0.413 → 0.394 | 0.503 → 0.508 | 0.680 → 0.632 | 0.716 → 0.646 | 0.701 → 0.640 | 0.271 → 0.210 | 0.473 → 0.535 |
| EAP-IG | 0.617 → 0.677 | 0.427 → 0.428 | 0.508 → 0.535 | 0.685 → 0.662 | 0.726 → 0.688 | 0.709 → 0.677 | 0.238 → 0.013 | 0.475 → 0.537 |
| EAP (library) | 0.500 → 0.479 | 0.399 → 0.362 | 0.442 → 0.412 | 0.493 → 0.440 | 0.674 → 0.586 | 0.596 → 0.524 | 0.126 → 0.056 | 0.462 → 0.493 |
| EAP-IG (library) | 0.494 → 0.517 | 0.402 → 0.364 | 0.442 → 0.429 | 0.523 → 0.456 | 0.663 → 0.599 | 0.603 → 0.538 | 0.112 → -0.000 | 0.457 → 0.517 |

Per task, char zero ablation → patching:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | 0.475 → 0.376 | 0.470 → 0.460 | 0.561 → 0.654 | 0.436 → 0.538 | 0.578 → 0.565 | 0.246 → 0.251 | 0.264 → 0.295 |
| Weight Grad | 0.509 → 0.446 | 0.436 → 0.430 | 0.643 → 0.588 | 0.548 → 0.496 | 0.608 → 0.390 | 0.249 → 0.251 | 0.447 → 0.276 |
| EAP | 0.550 → 0.509 | 0.489 → 0.526 | 0.645 → 0.750 | 0.603 → 0.631 | 0.623 → 0.599 | 0.244 → 0.250 | 0.368 → 0.291 |
| EAP-IG | 0.563 → 0.667 | 0.494 → 0.500 | 0.634 → 0.763 | 0.584 → 0.610 | 0.632 → 0.659 | 0.247 → 0.250 | 0.404 → 0.294 |
| EAP (library) | 0.542 → 0.485 | 0.426 → 0.440 | 0.512 → 0.535 | 0.434 → 0.481 | 0.553 → 0.422 | 0.251 → 0.251 | 0.377 → 0.273 |
| EAP-IG (library) | 0.567 → 0.475 | 0.433 → 0.448 | 0.527 → 0.676 | 0.396 → 0.459 | 0.561 → 0.414 | 0.251 → 0.251 | 0.357 → 0.282 |

## Zero ablation vs patching, random corruption

zero ablation → patching. Normalized agreement = (agree − floor) / (1 − floor), floor = empty-circuit agreement under the same intervention.

| method | weighted char | unweighted char | all char | weighted agree | unweighted agree | all agree | all normalized agree | all Fid⁺ |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.525 → 0.556 | 0.364 → 0.405 | 0.433 → 0.469 | 0.535 → 0.541 | 0.566 → 0.644 | 0.553 → 0.600 | -0.612 → 0.165 | 0.459 → 0.479 |
| Weight Grad | 0.609 → 0.516 | 0.365 → 0.410 | 0.470 → 0.456 | 0.581 → 0.473 | 0.705 → 0.658 | 0.652 → 0.579 | 0.208 → 0.129 | 0.489 → 0.481 |
| EAP | 0.655 → 0.622 | 0.417 → 0.475 | 0.519 → 0.538 | 0.672 → 0.689 | 0.687 → 0.801 | 0.681 → 0.753 | 0.220 → 0.496 | 0.514 → 0.480 |
| EAP-IG | 0.621 → 0.627 | 0.431 → 0.473 | 0.512 → 0.539 | 0.647 → 0.700 | 0.727 → 0.786 | 0.693 → 0.749 | 0.285 → 0.464 | 0.497 → 0.479 |
| EAP (library) | 0.482 → 0.525 | 0.368 → 0.400 | 0.417 → 0.453 | 0.493 → 0.490 | 0.668 → 0.626 | 0.593 → 0.568 | 0.022 → 0.087 | 0.435 → 0.478 |
| EAP-IG (library) | 0.479 → 0.531 | 0.363 → 0.397 | 0.413 → 0.454 | 0.514 → 0.504 | 0.666 → 0.628 | 0.601 → 0.574 | 0.049 → 0.111 | 0.429 → 0.477 |

Per task, char zero ablation → patching:

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | 0.475 → 0.517 | 0.470 → 0.416 | 0.561 → 0.561 | 0.436 → 0.555 | 0.578 → 0.552 | 0.246 → 0.349 | 0.264 → 0.336 |
| Weight Grad | 0.527 → 0.543 | 0.436 → 0.410 | 0.652 → 0.536 | 0.543 → 0.492 | 0.634 → 0.520 | 0.248 → 0.352 | 0.250 → 0.336 |
| EAP | 0.548 → 0.581 | 0.453 → 0.624 | 0.687 → 0.640 | 0.585 → 0.598 | 0.691 → 0.629 | 0.224 → 0.354 | 0.440 → 0.341 |
| EAP-IG | 0.550 → 0.581 | 0.496 → 0.621 | 0.657 → 0.641 | 0.548 → 0.607 | 0.658 → 0.632 | 0.242 → 0.350 | 0.435 → 0.340 |
| EAP (library) | 0.476 → 0.519 | 0.431 → 0.402 | 0.603 → 0.534 | 0.357 → 0.498 | 0.486 → 0.542 | 0.243 → 0.347 | 0.324 → 0.331 |
| EAP-IG (library) | 0.488 → 0.506 | 0.436 → 0.391 | 0.585 → 0.554 | 0.379 → 0.501 | 0.473 → 0.538 | 0.242 → 0.353 | 0.287 → 0.336 |

## |score| after summing vs per graph, zero corruption

char after summing → per graph; Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight Grad | 0.600 → 0.616 | 0.410 → 0.414 | 0.491 → 0.501 | 0.777 | 0.843 | 0.815 |
| EAP | 0.624 → 0.636 | 0.413 → 0.416 | 0.503 → 0.510 | 0.810 | 0.843 | 0.829 |
| EAP-IG | 0.617 → 0.637 | 0.427 → 0.429 | 0.508 → 0.518 | 0.819 | 0.845 | 0.834 |

## |score| after summing vs per graph, random corruption

char after summing → per graph; Jaccard between the two circuits.

| method | weighted char | unweighted char | all char | weighted Jaccard | unweighted Jaccard | all Jaccard |
|---|---|---|---|---|---|---|
| Weight Grad | 0.609 → 0.619 | 0.365 → 0.370 | 0.470 → 0.477 | 0.671 | 0.733 | 0.706 |
| EAP | 0.655 → 0.649 | 0.417 → 0.415 | 0.519 → 0.515 | 0.765 | 0.769 | 0.767 |
| EAP-IG | 0.621 → 0.650 | 0.431 → 0.416 | 0.512 → 0.516 | 0.791 | 0.768 | 0.778 |

Per-node |score| (seeds 0–2, zero corruption): `results/pilot_per_node.md`, `figures/pilot_abs_mode_K10000`.

