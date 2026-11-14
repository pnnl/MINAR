# Addition edges as connectors: before / after

Before: addition edges ranked like weight edges with score 0 (MINAR), so the `edge_attr` pathway (edge_attr → convs.*.lin → addition) was never reached and every circuit zeroed `convs.0.lin` and `convs.1.lin`. After: addition edges are connectors, open whenever their destination is in the circuit (`incremental_circuits` docstring). Scores are unchanged; only the circuits and their evaluation are. Old results: `backup_addition_edges_ranked/`. `char` = characterization score, `agree` = 1 − Fid⁻, `abl` = Fid⁺; means over the weighted tasks (Dijkstra, Prim, Bellman-Ford) and seeds 0–2 at K = 10000 unless stated otherwise.

## Greedy circuits, zero ablation, zero corruption

| method | char | agree | abl | weight edges | edge_attr edges (after) |
|---|---|---|---|---|---|
| Weight | 0.524 → 0.525 | 0.517 → 0.535 | 0.597 → 0.590 | 9831 → 9990 | 322 of 512 |
| Weight Grad | 0.621 → 0.600 | 0.530 → 0.578 | 0.782 → 0.662 | 9101 → 9525 | 90 of 512 |
| EAP | 0.583 → 0.624 | 0.562 → 0.680 | 0.653 → 0.595 | 9440 → 9866 | 275 of 512 |
| EAP-IG | 0.602 → 0.617 | 0.560 → 0.685 | 0.681 → 0.583 | 9590 → 9946 | 261 of 512 |
| EAP (library) | 0.539 → 0.500 | 0.509 → 0.493 | 0.625 → 0.557 | 7469 → 7794 | 245 of 512 |
| EAP-IG (library) | 0.551 → 0.494 | 0.518 → 0.523 | 0.647 → 0.535 | 7366 → 7663 | 231 of 512 |

Per task (EAP-IG): char / agree / abl, before → after

| task | before | after |
|---|---|---|
| Dijkstra | 0.668 / 0.661 / 0.688 | 0.634 / 0.826 / 0.516 |
| Prim | 0.539 / 0.423 / 0.749 | 0.584 / 0.524 / 0.659 |
| B-F | 0.598 / 0.597 / 0.605 | 0.632 / 0.706 / 0.575 |

## Greedy circuits, zero ablation, random corruption

| method | char | agree | abl | weight edges | edge_attr edges (after) |
|---|---|---|---|---|---|
| Weight | 0.524 → 0.525 | 0.517 → 0.535 | 0.597 → 0.590 | 9831 → 9990 | 322 of 512 |
| Weight Grad | 0.609 → 0.609 | 0.519 → 0.581 | 0.777 → 0.672 | 9091 → 9553 | 91 of 512 |
| EAP | 0.611 → 0.655 | 0.557 → 0.672 | 0.718 → 0.670 | 9778 → 9967 | 248 of 512 |
| EAP-IG | 0.614 → 0.621 | 0.548 → 0.647 | 0.740 → 0.628 | 9803 → 9946 | 226 of 512 |
| EAP (library) | 0.537 → 0.482 | 0.504 → 0.493 | 0.626 → 0.537 | 7017 → 7399 | 201 of 512 |
| EAP-IG (library) | 0.527 → 0.479 | 0.506 → 0.514 | 0.599 → 0.524 | 6932 → 7346 | 176 of 512 |

Per task (EAP-IG): char / agree / abl, before → after

| task | before | after |
|---|---|---|
| Dijkstra | 0.670 / 0.661 / 0.692 | 0.657 / 0.782 / 0.568 |
| Prim | 0.540 / 0.406 / 0.813 | 0.548 / 0.462 / 0.677 |
| B-F | 0.632 / 0.578 / 0.713 | 0.658 / 0.698 / 0.638 |

## Zero vs random corruption

Characterization score under each corruption, and the Jaccard index between the zero- and random-scored circuits of the same method.

| method | before: zero / random | after: zero / random | Jaccard zero vs random, before → after |
|---|---|---|---|
| Weight | 0.524 / 0.524 | 0.525 / 0.525 | - (task-independent) |
| Weight Grad | 0.621 / 0.609 | 0.600 / 0.609 | 0.855 → 0.852 |
| EAP | 0.583 / 0.611 | 0.624 / 0.655 | 0.573 → 0.569 |
| EAP-IG | 0.602 / 0.614 | 0.617 / 0.621 | 0.553 → 0.545 |
| EAP (library) | 0.539 / 0.537 | 0.500 / 0.482 | 0.327 → 0.326 |
| EAP-IG (library) | 0.551 / 0.527 | 0.494 / 0.479 | 0.350 → 0.347 |

## Corrupted-activation patching vs zero ablation

Characterization score, zero ablation → patching.

| method | zero corr., before | zero corr., after | random corr., before | random corr., after |
|---|---|---|---|---|
| Weight | 0.524 → 0.559 | 0.525 → 0.586 | 0.524 → 0.545 | 0.525 → 0.556 |
| Weight Grad | 0.621 → 0.490 | 0.600 → 0.491 | 0.609 → 0.492 | 0.609 → 0.516 |
| EAP | 0.583 → 0.597 | 0.624 → 0.660 | 0.611 → 0.510 | 0.655 → 0.622 |
| EAP-IG | 0.602 → 0.621 | 0.617 → 0.677 | 0.614 → 0.502 | 0.621 → 0.627 |
| EAP (library) | 0.539 → 0.480 | 0.500 → 0.479 | 0.537 → 0.486 | 0.482 → 0.525 |
| EAP-IG (library) | 0.551 → 0.500 | 0.494 → 0.517 | 0.527 → 0.487 | 0.479 → 0.531 |

Circuit agreement (1 − Fid⁻), zero ablation → patching.

| method | zero corr., before | zero corr., after | random corr., before | random corr., after |
|---|---|---|---|---|
| Weight | 0.517 → 0.482 | 0.535 → 0.519 | 0.517 → 0.521 | 0.535 → 0.541 |
| Weight Grad | 0.530 → 0.379 | 0.578 → 0.391 | 0.519 → 0.436 | 0.581 → 0.473 |
| EAP | 0.562 → 0.548 | 0.680 → 0.632 | 0.557 → 0.473 | 0.672 → 0.689 |
| EAP-IG | 0.560 → 0.569 | 0.685 → 0.662 | 0.548 → 0.464 | 0.647 → 0.700 |
| EAP (library) | 0.509 → 0.432 | 0.493 → 0.440 | 0.504 → 0.439 | 0.493 → 0.490 |
| EAP-IG (library) | 0.518 → 0.456 | 0.523 → 0.456 | 0.506 → 0.448 | 0.514 → 0.504 |

## |score| after summing vs per sample

Characterization score, after summing → per sample, and the Jaccard index between the two circuits.

| corruption | method | before | after | Jaccard before → after |
|---|---|---|---|---|
| zero | Weight Grad | 0.621 → 0.607 | 0.600 → 0.616 | 0.780 → 0.777 |
| zero | EAP | 0.583 → 0.578 | 0.624 → 0.636 | 0.806 → 0.810 |
| zero | EAP-IG | 0.602 → 0.589 | 0.617 → 0.637 | 0.818 → 0.819 |
| random | Weight Grad | 0.609 → 0.609 | 0.609 → 0.619 | 0.670 → 0.671 |
| random | EAP | 0.611 → 0.602 | 0.655 → 0.649 | 0.767 → 0.765 |
| random | EAP-IG | 0.614 → 0.600 | 0.621 → 0.650 | 0.798 → 0.791 |

## Zero corruption, all tasks and K

Mean characterization score over tasks, K = 1000..10000 and seeds; weighted and unweighted tasks separately.

| method | weighted: before → after | unweighted: before → after |
|---|---|---|
| Weight | 0.435 → 0.449 | 0.324 → 0.332 |
| Weight Grad | 0.517 → 0.509 | 0.383 → 0.383 |
| EAP | 0.548 → 0.548 | 0.401 → 0.401 |
| EAP-IG | 0.573 → 0.580 | 0.396 → 0.396 |
| EAP (library) | 0.446 → 0.434 | 0.369 → 0.369 |
| EAP-IG (library) | 0.448 → 0.458 | 0.367 → 0.367 |

Unweighted tasks, gradient-based methods: largest |before − after| over 600 (task, method, K, seed) cells and the metrics char / Fid⁻ / Fid⁺ / edges = 0.0e+00 (their edge_attr edges score 0, so the circuits are unchanged). Weight is task-independent, so its circuits change for every task.

