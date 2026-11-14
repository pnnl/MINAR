# Circuit overlap within each block, by model component (seed 0, zero corruption, zero ablation, K = 10000)

Edges in the union of a block's three circuits, by how many of the three contain them. Block-only = in all three and in no circuit of the other four tasks. J = mean pairwise Jaccard within the block / across blocks (weighted x DFS). `python plot_block_components.py`, figure `figures/block_overlap_by_component_seed0`.

## EAP-IG: Weighted block (Dijkstra, Prim, Bellman-Ford)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| edge_attr → convs.0.lin | 232 | 119 (0.51) | 0 (0.00) | 61 (0.26) | 52 (0.22) | 0.649 |   – |
| edge_attr → convs.1.lin | 84 | 69 (0.82) | 0 (0.00) | 8 (0.10) | 7 (0.08) | 0.878 |   – |
| input → c0.lins.0 | 5674 | 56 (0.01) | 806 (0.14) | 1760 (0.31) | 3052 (0.54) | 0.312 | 0.249 |
| c0.lins.0 → c0.lins.1 | 3488 | 51 (0.01) | 810 (0.23) | 1064 (0.31) | 1563 (0.45) | 0.412 | 0.345 |
| c0.lins.1 → c1.lins.0 | 3633 | 206 (0.06) | 1128 (0.31) | 1115 (0.31) | 1184 (0.33) | 0.528 | 0.391 |
| c1.lins.0 → c1.lins.1 | 3284 | 85 (0.03) | 848 (0.26) | 1012 (0.31) | 1339 (0.41) | 0.449 | 0.386 |

## EAP-IG: DFS block (DFS, Art. Pts., Bridges)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| input → c0.lins.0 | 7382 | 156 (0.02) | 948 (0.13) | 2369 (0.32) | 3909 (0.53) | 0.312 | 0.249 |
| c0.lins.0 → c0.lins.1 | 3570 | 94 (0.03) | 717 (0.20) | 1088 (0.30) | 1671 (0.47) | 0.389 | 0.345 |
| c0.lins.1 → c1.lins.0 | 2690 | 60 (0.02) | 886 (0.33) | 813 (0.30) | 931 (0.35) | 0.512 | 0.391 |
| c1.lins.0 → c1.lins.1 | 3063 | 129 (0.04) | 966 (0.32) | 1029 (0.34) | 939 (0.31) | 0.523 | 0.386 |

## EAP: Weighted block (Dijkstra, Prim, Bellman-Ford)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| edge_attr → convs.0.lin | 249 | 125 (0.50) | 0 (0.00) | 74 (0.30) | 50 (0.20) | 0.644 |   – |
| edge_attr → convs.1.lin | 86 | 68 (0.79) | 0 (0.00) | 10 (0.12) | 8 (0.09) | 0.856 |   – |
| input → c0.lins.0 | 5746 | 85 (0.01) | 737 (0.13) | 1922 (0.33) | 3002 (0.52) | 0.309 | 0.263 |
| c0.lins.0 → c0.lins.1 | 3178 | 58 (0.02) | 812 (0.26) | 918 (0.29) | 1390 (0.44) | 0.433 | 0.325 |
| c0.lins.1 → c1.lins.0 | 3314 | 249 (0.08) | 1170 (0.35) | 1069 (0.32) | 826 (0.25) | 0.584 | 0.381 |
| c1.lins.0 → c1.lins.1 | 3324 | 78 (0.02) | 858 (0.26) | 1101 (0.33) | 1287 (0.39) | 0.454 | 0.393 |

## EAP: DFS block (DFS, Art. Pts., Bridges)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| input → c0.lins.0 | 7193 | 147 (0.02) | 1027 (0.14) | 2453 (0.34) | 3566 (0.50) | 0.332 | 0.263 |
| c0.lins.0 → c0.lins.1 | 3497 | 76 (0.02) | 613 (0.18) | 1082 (0.31) | 1726 (0.49) | 0.360 | 0.325 |
| c0.lins.1 → c1.lins.0 | 2783 | 67 (0.02) | 874 (0.31) | 785 (0.28) | 1057 (0.38) | 0.495 | 0.381 |
| c1.lins.0 → c1.lins.1 | 3161 | 65 (0.02) | 999 (0.32) | 1116 (0.35) | 981 (0.31) | 0.506 | 0.393 |

## Weight Grad: Weighted block (Dijkstra, Prim, Bellman-Ford)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| edge_attr → convs.0.lin | 78 | 9 (0.12) | 0 (0.00) | 25 (0.32) | 44 (0.56) | 0.271 |   – |
| edge_attr → convs.1.lin | 76 | 26 (0.34) | 0 (0.00) | 27 (0.36) | 23 (0.30) | 0.513 |   – |
| input → c0.lins.0 | 8542 | 168 (0.02) | 520 (0.06) | 2780 (0.33) | 5074 (0.59) | 0.237 | 0.189 |
| c0.lins.0 → c0.lins.1 | 3268 | 74 (0.02) | 677 (0.21) | 977 (0.30) | 1540 (0.47) | 0.391 | 0.284 |
| c0.lins.1 → c1.lins.0 | 3291 | 230 (0.07) | 890 (0.27) | 974 (0.30) | 1197 (0.36) | 0.502 | 0.286 |
| c1.lins.0 → c1.lins.1 | 2220 | 40 (0.02) | 157 (0.07) | 665 (0.30) | 1358 (0.61) | 0.237 | 0.154 |

## Weight Grad: DFS block (DFS, Art. Pts., Bridges)

| component | union | in all 3, block-only | in all 3, also in other tasks | in 2 of 3 | in 1 of 3 | J within | J across |
|---|---|---|---|---|---|---|---|
| input → c0.lins.0 | 9299 | 243 (0.03) | 815 (0.09) | 2370 (0.25) | 5871 (0.63) | 0.252 | 0.189 |
| c0.lins.0 → c0.lins.1 | 3146 | 35 (0.01) | 380 (0.12) | 877 (0.28) | 1854 (0.59) | 0.280 | 0.284 |
| c0.lins.1 → c1.lins.0 | 2435 | 58 (0.02) | 526 (0.22) | 786 (0.32) | 1065 (0.44) | 0.407 | 0.286 |
| c1.lins.0 → c1.lins.1 | 2978 | 83 (0.03) | 188 (0.06) | 874 (0.29) | 1833 (0.62) | 0.239 | 0.154 |

