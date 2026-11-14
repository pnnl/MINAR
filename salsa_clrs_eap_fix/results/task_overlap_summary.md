# Block structure of the task-circuit overlap

Greedy circuits, zero corruption, K = 10000, addition edges as connectors; means over seeds 0, 1, 2. Weighted block = Dijkstra, Prim, Bellman-Ford; DFS block = DFS, articulation points, bridges. Jaccard = |A ∩ B| / |A ∪ B| of the circuits' weight edges. `python task_overlap.py`.

## Group means of the circuit edge Jaccard

| | within weighted | within DFS block | weighted x DFS block | BFS x others |
|---|---|---|---|---|
| EAP-IG | 0.385 | 0.387 | 0.292 | 0.274 |
| EAP-IG, before connectors | 0.373 | 0.387 | 0.303 | 0.277 |
| EAP-IG, without edge_attr edges | 0.379 | 0.387 | 0.297 | 0.276 |
| EAP | 0.396 | 0.387 | 0.293 | 0.275 |
| EAP, before connectors | 0.380 | 0.387 | 0.305 | 0.280 |
| EAP, without edge_attr edges | 0.389 | 0.387 | 0.298 | 0.278 |
| Weight Grad | 0.274 | 0.258 | 0.194 | 0.163 |
| Weight Grad, before connectors | 0.264 | 0.258 | 0.198 | 0.163 |
| Weight Grad, without edge_attr edges | 0.273 | 0.258 | 0.195 | 0.164 |

## EAP-IG: circuit edge Jaccard per task pair

| | BFS | DFS | Dijk | Prim | B-F | AP | Brid |
|---|---|---|---|---|---|---|---|
| BFS | – | 0.27 | 0.27 | 0.26 | 0.29 | 0.28 | 0.27 |
| DFS | 0.27 | – | 0.31 | 0.29 | 0.28 | 0.36 | 0.40 |
| Dijk | 0.27 | 0.31 | – | 0.42 | 0.38 | 0.30 | 0.30 |
| Prim | 0.26 | 0.29 | 0.42 | – | 0.36 | 0.29 | 0.31 |
| B-F | 0.29 | 0.28 | 0.38 | 0.36 | – | 0.27 | 0.29 |
| AP | 0.28 | 0.36 | 0.30 | 0.29 | 0.27 | – | 0.39 |
| Brid | 0.27 | 0.40 | 0.30 | 0.31 | 0.29 | 0.39 | – |

## EAP-IG: per processor module

Jaccard of the circuits' edges within one module. The weighted block is strongest in `c0.lins.1 → c1.lins.0` (its tails `convs.0.nn.lins.1.*` are where `edge_attr` enters layer 1 through `convs.1.lin`); the DFS block in `c1.lins.0 → c1.lins.1` (the hidden state the decoders read).

| | within weighted | within DFS block | weighted x DFS block | BFS x others |
|---|---|---|---|---|
| input → c0.lins.0 | 0.287 | 0.306 | 0.238 | 0.229 |
| c0.lins.0 → c0.lins.1 | 0.363 | 0.364 | 0.285 | 0.259 |
| c0.lins.1 → c1.lins.0 | 0.488 | 0.462 | 0.339 | 0.313 |
| c1.lins.0 → c1.lins.1 | 0.426 | 0.509 | 0.378 | 0.338 |

Circuit composition (edges per module):

| task | edge_attr → convs.0.lin | edge_attr → convs.1.lin | input → c0.lins.0 | c0.lins.0 → c0.lins.1 | c0.lins.1 → c1.lins.0 | c1.lins.0 → c1.lins.1 |
|---|---|---|---|---|---|---|
| BFS | 0 | 0 | 3547 | 2159 | 2101 | 2140 |
| DFS | 0 | 0 | 3878 | 2017 | 1798 | 2231 |
| Dijkstra | 187 | 81 | 3113 | 2016 | 2518 | 2042 |
| Prim | 193 | 82 | 3304 | 2073 | 2377 | 1904 |
| B-F | 161 | 78 | 2922 | 2237 | 2506 | 2041 |
| Art. Pts. | 0 | 0 | 3980 | 2084 | 1826 | 2058 |
| Bridges | 0 | 0 | 3784 | 2120 | 1699 | 2353 |

## EAP-IG: which nodes the circuits use

Nearly every circuit uses the same nodes; the blocks are in the edges between them.

| | within weighted | within DFS block | weighted x DFS block | BFS x others |
|---|---|---|---|---|
| input nodes (input.*) | 0.859 | 0.842 | 0.832 | 0.867 |
| layer-0 outputs (convs.0.nn.lins.1.*) | 0.755 | 0.699 | 0.661 | 0.698 |
| hidden outputs (convs.1.nn.lins.1.*) | 0.981 | 0.974 | 0.977 | 0.983 |

## Block-only edges

Edges in all three circuits of a block and in no circuit of the other four tasks. `x_in share` = fraction of the block-only edges leaving `input` that start in the encoder slice `input.0..127` (the input is [x_in | hidden | last hidden], and the last two are the same vector). ρ = Spearman, over the units `convs.*.lin` writes into, between |edge_attr weight| into the unit and the number of block-only edges leaving it.

| method | block | edges | by module | x_in share | ρ (convs.0.lin → input) | ρ (convs.1.lin → convs.0.nn.lins.1) |
|---|---|---|---|---|---|---|
| EAP-IG | weighted | 633 | c0.lins.1 → c1.lins.0 234, edge_attr → convs.0.lin 116, c0.lins.0 → c0.lins.1 89, edge_attr → convs.1.lin 69, input → c0.lins.0 69, c1.lins.0 → c1.lins.1 56 | 0.31 | +0.25 | +0.49 |
| EAP-IG | DFS block | 415 | input → c0.lins.0 142, c1.lins.0 → c1.lins.1 122, c0.lins.0 → c0.lins.1 91, c0.lins.1 → c1.lins.0 61 | 0.56 | +0.00 | -0.08 |
| EAP | weighted | 710 | c0.lins.1 → c1.lins.0 306, edge_attr → convs.0.lin 125, c0.lins.0 → c0.lins.1 82, input → c0.lins.0 78, edge_attr → convs.1.lin 71, c1.lins.0 → c1.lins.1 49 | 0.26 | +0.27 | +0.53 |
| EAP | DFS block | 383 | input → c0.lins.0 149, c1.lins.0 → c1.lins.1 97, c0.lins.0 → c0.lins.1 73, c0.lins.1 → c1.lins.0 63 | 0.53 | +0.01 | -0.08 |
| Weight Grad | weighted | 569 | c0.lins.1 → c1.lins.0 270, input → c0.lins.0 128, c0.lins.0 → c0.lins.1 91, c1.lins.0 → c1.lins.1 46, edge_attr → convs.1.lin 27, edge_attr → convs.0.lin 7 | 0.43 | +0.22 | +0.35 |
| Weight Grad | DFS block | 385 | input → c0.lins.0 234, c1.lins.0 → c1.lins.1 69, c0.lins.1 → c1.lins.0 49, c0.lins.0 → c0.lins.1 32 | 0.46 | +0.19 | -0.06 |

## Training hints

Hint names per task (salsaclrs specs):

- **BFS:** `pi_h`, `reach_h`
- **DFS:** `color`, `d`, `f`, `pi_h`, `s`, `s_last`, `s_prev`, `time`, `u`, `v`
- **Dijkstra:** `d`, `in_queue`, `mark`, `pi_h`, `u`
- **Prim:** `in_queue`, `key`, `mark`, `pi_h`, `u`
- **B-F:** `d`, `msk`, `pi_h`
- **Art. Pts.:** `child_cnt`, `color`, `d`, `f`, `is_cut_h`, `low`, `pi_h`, `s`, `s_last`, `s_prev`, `time`, `u`, `v`
- **Bridges:** `color`, `d`, `f`, `is_bridge_h`, `low`, `pi_h`, `s`, `s_last`, `s_prev`, `time`, `u`, `v`

Jaccard of the hint-name sets:

| | BFS | DFS | Dijk | Prim | B-F | AP | Brid |
|---|---|---|---|---|---|---|---|
| BFS | – | 0.09 | 0.17 | 0.17 | 0.25 | 0.07 | 0.08 |
| DFS | 0.09 | – | 0.25 | 0.15 | 0.18 | 0.77 | 0.83 |
| Dijk | 0.17 | 0.25 | – | 0.67 | 0.33 | 0.20 | 0.21 |
| Prim | 0.17 | 0.15 | 0.67 | – | 0.14 | 0.12 | 0.13 |
| B-F | 0.25 | 0.18 | 0.33 | 0.14 | – | 0.14 | 0.15 |
| AP | 0.07 | 0.77 | 0.20 | 0.12 | 0.14 | – | 0.79 |
| Brid | 0.08 | 0.83 | 0.21 | 0.13 | 0.15 | 0.79 | – |

Least-squares fit of the 21 pair overlaps on hint Jaccard and an indicator that both tasks are weighted (descriptive: 21 pairs, 3 parameters):

| method | Spearman (overlap, hint J) | Pearson | R² hint only | R² both weighted only | R² both | coefficients (const, hint, weighted) |
|---|---|---|---|---|---|---|
| EAP-IG | 0.68 | 0.84 | 0.71 | 0.36 | 0.93 | 0.261, 0.153, 0.066 |
| EAP | 0.56 | 0.80 | 0.64 | 0.42 | 0.91 | 0.264, 0.148, 0.076 |
| Weight Grad | 0.57 | 0.70 | 0.49 | 0.45 | 0.81 | 0.167, 0.104, 0.068 |

EAP-IG pairs, by overlap:

| pair | circuit Jaccard | hint Jaccard | fit |
|---|---|---|---|
| Dijkstra – Prim | 0.416 | 0.67 | 0.429 |
| DFS – Bridges | 0.403 | 0.83 | 0.389 |
| Art. Pts. – Bridges | 0.394 | 0.79 | 0.382 |
| Dijkstra – B-F | 0.384 | 0.33 | 0.378 |
| DFS – Art. Pts. | 0.363 | 0.77 | 0.379 |
| Prim – B-F | 0.357 | 0.14 | 0.349 |
| DFS – Dijkstra | 0.311 | 0.25 | 0.299 |
| Prim – Bridges | 0.308 | 0.13 | 0.282 |
| Dijkstra – Art. Pts. | 0.296 | 0.20 | 0.292 |
| Dijkstra – Bridges | 0.296 | 0.21 | 0.294 |
| DFS – Prim | 0.294 | 0.15 | 0.285 |
| BFS – B-F | 0.289 | 0.25 | 0.299 |
| Prim – Art. Pts. | 0.288 | 0.12 | 0.280 |
| B-F – Bridges | 0.287 | 0.15 | 0.285 |
| BFS – Art. Pts. | 0.285 | 0.07 | 0.272 |
| DFS – B-F | 0.277 | 0.18 | 0.289 |
| BFS – Bridges | 0.274 | 0.08 | 0.273 |
| B-F – Art. Pts. | 0.272 | 0.14 | 0.283 |
| BFS – Dijkstra | 0.266 | 0.17 | 0.287 |
| BFS – DFS | 0.265 | 0.09 | 0.275 |
| BFS – Prim | 0.263 | 0.17 | 0.287 |

## Decoders and encoders (model weights; seed means)

Spearman correlation between two tasks of the decoder column norm over the 128 hidden dims (all heads, or output heads only), and of |pos encoder weight| over the 128 x_in dims.

| | within weighted | within DFS block | weighted x DFS block | BFS x others |
|---|---|---|---|---|
| decoder, all heads (incl. hints) | 0.425 | 0.378 | 0.243 | 0.223 |
| decoder, output heads only | 0.426 | 0.070 | 0.092 | 0.186 |
| pos encoder | 0.098 | 0.068 | 0.002 | 0.022 |

