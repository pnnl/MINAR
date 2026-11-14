# Zero-weight ablation vs corrupted-activation patching

Same greedy circuits (same scores and orders), evaluated two ways: edges outside the circuit (1 - Fid-) or inside it (Fid+) either have their weight zeroed or carry their message from the matching corrupted evaluation input (patching.py). Only the processor is intervened on.

## zero corruption (seeds [0, 1, 2])

Empty-circuit agreement with the full model (the floor of 1 - Fid-), mean over seeds:

| ablation | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| zero | 0.580 | 0.313 | 0.427 | 0.283 | 0.459 | 0.848 | 0.818 |
| patch | 0.439 | 0.326 | 0.282 | 0.271 | 0.285 | 0.848 | 0.798 |

Means over tasks, Ks and seeds. Normalized agreement = (agreement - floor) / (1 - floor).

| method | char. score zero / patch | cells patch better (worse) | agreement zero / patch | normalized agreement zero / patch | Fid+ zero / patch |
|---|---|---|---|---|---|
| Weight | 0.371 / 0.389 | 110 (80) | 0.529 / 0.494 | -0.357 / -0.091 | 0.402 / 0.486 |
| Weight Grad | 0.455 / 0.391 | 59 (134) | 0.589 / 0.477 | 0.101 / -0.155 | 0.523 / 0.507 |
| EAP | 0.472 / 0.440 | 83 (113) | 0.620 / 0.546 | 0.150 / 0.066 | 0.503 / 0.517 |
| EAP-IG | 0.482 / 0.472 | 98 (102) | 0.628 / 0.580 | 0.149 / -0.113 | 0.519 / 0.529 |
| EAP (library) | 0.402 / 0.382 | 84 (102) | 0.569 / 0.491 | 0.062 / 0.021 | 0.418 / 0.466 |
| EAP-IG (library) | 0.402 / 0.385 | 82 (104) | 0.568 / 0.501 | 0.052 / 0.026 | 0.413 / 0.464 |

Smallest K (pre-pruning) with seed-mean agreement >= 0.9, zero / patch (- = not reached by the largest K):

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| Weight Grad | 8000 / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP | 9000 / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG | 6000 / 9000 | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |

## random corruption (seeds [0, 1, 2])

Empty-circuit agreement with the full model (the floor of 1 - Fid-), mean over seeds:

| ablation | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| zero | 0.580 | 0.313 | 0.427 | 0.283 | 0.459 | 0.848 | 0.818 |
| patch | 0.578 | 0.248 | 0.470 | 0.350 | 0.433 | 0.777 | 0.785 |

Means over tasks, Ks and seeds. Normalized agreement = (agreement - floor) / (1 - floor).

| method | char. score zero / patch | cells patch better (worse) | agreement zero / patch | normalized agreement zero / patch | Fid+ zero / patch |
|---|---|---|---|---|---|
| Weight | 0.371 / 0.419 | 147 (63) | 0.529 / 0.544 | -0.357 / 0.049 | 0.402 / 0.449 |
| Weight Grad | 0.451 / 0.429 | 86 (124) | 0.596 / 0.541 | 0.125 / 0.050 | 0.527 / 0.463 |
| EAP | 0.485 / 0.472 | 113 (97) | 0.627 / 0.625 | 0.157 / 0.255 | 0.531 / 0.479 |
| EAP-IG | 0.488 / 0.472 | 108 (102) | 0.625 / 0.626 | 0.149 / 0.254 | 0.530 / 0.478 |
| EAP (library) | 0.389 / 0.404 | 124 (86) | 0.566 / 0.531 | 0.043 / 0.022 | 0.401 / 0.429 |
| EAP-IG (library) | 0.386 / 0.405 | 121 (88) | 0.572 / 0.533 | 0.041 / 0.031 | 0.396 / 0.426 |

Smallest K (pre-pruning) with seed-mean agreement >= 0.9, zero / patch (- = not reached by the largest K):

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| Weight Grad | 9000 / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP | - / 6000 | - / - | - / - | - / - | - / - | - / 9000 | - / 9000 |
| EAP-IG | - / 5000 | - / - | - / - | - / - | - / - | - / 10000 | - / 10000 |
| EAP (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |

