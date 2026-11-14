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
| Weight Grad | 0.440 / 0.379 | 65 (130) | 0.585 / 0.471 | 0.101 / -0.164 | 0.496 / 0.483 |
| EAP | 0.464 / 0.436 | 73 (115) | 0.621 / 0.543 | 0.165 / 0.090 | 0.493 / 0.513 |
| EAP-IG | 0.472 / 0.461 | 85 (110) | 0.625 / 0.568 | 0.116 / -0.156 | 0.503 / 0.522 |
| EAP (library) | 0.402 / 0.382 | 84 (102) | 0.569 / 0.491 | 0.062 / 0.021 | 0.418 / 0.466 |
| EAP-IG (library) | 0.402 / 0.385 | 82 (104) | 0.568 / 0.501 | 0.052 / 0.026 | 0.413 / 0.464 |

Smallest K (pre-pruning) with seed-mean agreement >= 0.9, zero / patch (- = not reached by the largest K):

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| Weight Grad | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG | 7000 / - | - / - | - / - | - / - | - / - | - / - | - / - |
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
| Weight Grad | 0.430 / 0.426 | 87 (123) | 0.589 / 0.538 | 0.119 / 0.044 | 0.489 / 0.459 |
| EAP | 0.484 / 0.463 | 110 (100) | 0.620 / 0.603 | 0.115 / 0.194 | 0.530 / 0.479 |
| EAP-IG | 0.494 / 0.462 | 96 (114) | 0.625 / 0.600 | 0.136 / 0.175 | 0.535 / 0.479 |
| EAP (library) | 0.389 / 0.404 | 124 (86) | 0.566 / 0.531 | 0.043 / 0.022 | 0.401 / 0.429 |
| EAP-IG (library) | 0.386 / 0.405 | 121 (88) | 0.572 / 0.533 | 0.041 / 0.031 | 0.396 / 0.426 |

Smallest K (pre-pruning) with seed-mean agreement >= 0.9, zero / patch (- = not reached by the largest K):

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges |
|---|---|---|---|---|---|---|---|
| Weight | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| Weight Grad | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP | - / 7000 | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG | - / 7000 | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |
| EAP-IG (library) | - / - | - / - | - / - | - / - | - / - | - / - | - / - |

