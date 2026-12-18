# Bellman-Ford circuits: scores, pruning and patching

This folder computes the circuit results for the main Bellman-Ford model, `MinAggGNN(1, 8, 2, 1, edge_dim=1)`, seeds 0–4, using the score methods weight, weight_grad, EAP and EAP-IG. The notebooks in `../bellman_ford/` show the same experiments interactively. The scripts here are the reference implementation and write every number and figure they report. The notebooks' saved outputs are out of date: they were computed with an earlier version of MINAR's EAP / EAP-IG scores and will be rerun in a later update.

## Setup
- **Model and graph.** The computation graph is MINAR's `ComputationGraph` of the model plus the inputs the notebooks add: `edge_attr` into the first layer of `convs.0.agg_mlp`, `input_self` (the node's own feature) into the first layer of `convs.0.up_mlp`, and the residual edges `edge_attr → convs.1.agg_mlp.lins.0` and layer 4 → `convs.1.up_mlp.lins.0`. It is built by `build_bf_graph` in `bf_graph.py`.
- **Data.** The 250 test graphs of `../data/test_data.pt`. The corrupted input sets `x` and the edge weights to 0, as in the notebooks.
- **Scores.** `weight` is the raw edge weight |w_ji| stored on the graph. The other three come from MINAR,
  `ComputationGraph.calculate_scores(test, corrupted, MSELoss, which=...)`:
  - `weight_grad`: ∂L/∂w_ji;
  - `EAP`: Σ_n (z'_ni − z_ni) · w_ji · ∂L/∂a_nj. Here z is the module input and a its (pre-activation) output; z' is the corrupted run and the gradient is taken on the clean run;
  - `EAP-IG`: the same, with ∂L/∂a averaged over the inputs x' + (k/m)(x − x'), for k = 1..m and m = 20.

  Each test graph is scored separately. The signed scores are summed over graphs, and the absolute value of the sum is divided by the total number of nodes.
- **Circuits.** MINAR's greedy algorithm (`greedy_order`, `Circuit`) grows the circuit from the output and adds the highest-scoring edge whose head is already in the circuit, K times; the circuit is then pruned. Greedy circuits are nested, so each script computes the greedy order once and builds the K-edge circuit as `Circuit(model, G, K=K, order=order)`. `verify_bf.py` checks that this equals `Circuit(model, G, K=K, key=...)`.
- **Evaluation.**
  - The *circuit loss* runs the model with every weight outside the circuit set to 0 (`Circuit.forward`).
  - The *ablated loss* sets the circuit's weights to 0 instead (`Circuit.ablate_circuit`). Biases are kept in both.
  - Loss is the multiplicative test loss divided by the number of reachable test nodes. The exception is the K sweep, which divides by the number of test graphs, as in cell 16 of `circuits_bellman_ford.ipynb`.
  - A circuit is *sufficient* when its loss is within 1e-3 of the model's.

## Scripts
- `bf_graph.py`: `build_bf_graph(model)`, the computation graph described above. Importing it also puts the repository root (for `MINAR`) and `bellman_ford_experiments/` (for `model`) on `sys.path`.
- `run_bf_checks.py`: the main experiments. Scores are cached in `scored/`.
  - **Part 1, the K = 10 circuits of the final models** (`circuits_bellman_ford.ipynb`, `bellman_ford_seeds.ipynb`). For each seed and method it reports:
    - the circuit's edges, circuit loss and ablated loss;
    - how many of the 8 edges of the hand-identified seed-0 path x → … → output the circuit contains;
    - the smallest sufficient K.

    Output: `results/correct_circuit.json`, and `figures/circuit_{EAP,EAP-IG}_seed0` (cell 7 styling).
  - **Part 2a, K sweep.** For K = 1..20, the circuit and ablated loss against the number of edges (cells 16–17). Output: `results/k_sweep.json`, `figures/k_sweep_seed{0..4}`.
  - **Part 2b, circuit size over training** (`circuit_sizes.ipynb`). The smallest sufficient circuit at the checkpoints of epochs 1000, 2000 and 3000, searching up to K = 100. Output: `results/circuit_sizes.json`, `figures/circuit_sizes`.

  The script also writes `results/summary.md`, which tabulates all three parts.
- `draw_pruning.py`: the pruning figures of `circuits_bellman_ford.ipynb` (cells 12–15), for seed 0.
  - At epochs 1000, 2000 and 3000 it draws the smallest sufficient circuit of part 2b, using that checkpoint's weights.
  - Nodes and edges that are also in the final K = 10 circuit are bold, and edges are coloured by weight on the final circuit's scale.
  - It also draws a label-free poster version.

  Output: `figures/pruning/[poster_]bellman_ford_circuit_epoch_{e}_seed_0_{method}`.
- `patch_vs_zero.py`: zero ablation vs corrupted-activation patching of the final K = 10 EAP-IG circuit. EAP gives the same circuit on every seed.
  - Zero ablation multiplies each module's weights by the circuit mask M (or by 1 − M to ablate the circuit).
  - Patching (`MINAR.patching`) instead lets every removed edge carry its message from the corrupted run of the unmodified model: the module output becomes x (W·keep)ᵀ + x' (W·(1 − keep))ᵀ + b, where x' is the module input recorded on the corrupted batch. This is the intervention that EAP and EAP-IG approximate to first order. With x' = 0 it reduces to zero ablation.
  - Before evaluating, the script asserts on every seed that:
    - patching with x' = 0 equals `Circuit.forward` and `Circuit.ablate_circuit`;
    - keeping every edge gives the clean model;
    - patching every edge gives the corrupted model.

  Output: `results/final_circuit_patch_vs_zero.{json,md}`.
- `verify_bf.py`: checks of the scores and circuits on the seed-0 model. It prints `PASS` / `FAIL` per check and `VERIFY PASSED` at the end. The checks are:
  1. EAP equals the directional derivative d/dt L at t = 0 when a_j += t · w_ji (z'_i − z_i), for random edges of every module on 3 test graphs;
  2. EAP-IG with one step equals EAP;
  3. every edge has a score for every method, and the cached scores equal a fresh `calculate_scores`;
  4. for every method at K = 10 and K = 50, `Circuit(order=)`, `Circuit(K=)` and a brute-force greedy all give the same circuit. The brute-force greedy rescans all edges at each step.

## Results
**K = 10 circuits of the final models** (`results/summary.md`). On every seed, weight, EAP and EAP-IG give the same 10-edge circuit.
- It contains all 8 edges of the seed-0 path.
- It is sufficient: the circuit loss is 0.054 against a model loss of 0.058.
- weight_grad's K = 10 circuit is not sufficient. It needs K = 12.

**Circuit size over training.** The table gives the edges of the smallest sufficient circuit, as the mean [min–max] over seeds.

| method | epoch 1000 | epoch 2000 | epoch 3000 |
|---|---|---|---|
| Weight | 53.2 [43–62] | 26.2 [21–28] | 13.6 [10–24] |
| Weight Grad | 72.8 [57–87] | 30.4 [27–36] | 13.8 [12–17] |
| EAP | 56.2 [46–63] | 25.8 [22–30] | 12.2 [10–17] |
| EAP-IG | 56.2 [46–63] | 25.8 [22–30] | 12.2 [10–17] |

Every method finds a sufficient circuit within K = 100 on every seed and epoch. Training saves `model_checkpoints[k]` at epoch 100·k, so epoch e is checkpoint e // 100.

**Zero ablation vs patching** (`results/final_circuit_patch_vs_zero.md`):

| Seed | Model loss | Circuit loss (zero ablation) | Circuit loss (patching) | Ablated loss (zero ablation) | Ablated loss (patching) |
|---|---|---|---|---|---|
| 0 | 0.0578 | 0.0545 | 0.0545 | 21870.6824 | 2687.3778 |
| 1 | 0.0577 | 0.0543 | 0.0543 | 698918.0426 | 1050.3856 |
| 2 | 0.0579 | 0.0540 | 0.0540 | 35846.6514 | 1236.3611 |
| 3 | 0.0569 | 0.0543 | 0.0543 | 71579.8535 | 1902.6075 |
| 4 | 0.0589 | 0.0542 | 0.0542 | 21196.0337 | 1087.9171 |

- The circuit loss is the same under both interventions.
- Under patching, the ablated loss equals the loss of the corrupted model (to within 4e-4), so the circuit carries everything the corruption changes.
- Zero ablation overstates the damage of removing the circuit by a factor of 8–665.

## Reproducing
The final models (`../model_progress/bellman_ford/seed_{0..4}/model_final.pt`) and the training checkpoints (`model_checkpoints.pt`, one every 100 epochs) come from `../bellman_ford/train_gnn_bellman_ford.ipynb`. The data come from `../data/generate_data.ipynb`. The circuit drawings need `pygraphviz`. A GPU is used for scoring if one is available. Run the scripts from this folder, in this order:
```
python run_bf_checks.py              # parts 1, 2a, 2b: scores -> scored/; results/{correct_circuit,k_sweep,circuit_sizes}.json,
                                     #   results/summary.md, figures/circuit_*_seed0, figures/k_sweep_seed*, figures/circuit_sizes
python draw_pruning.py               # figures/pruning/*_EAP-IG  (needs results/correct_circuit.json, results/circuit_sizes.json)
python draw_pruning.py --method EAP  # figures/pruning/*_EAP
python patch_vs_zero.py              # results/final_circuit_patch_vs_zero.{json,md}
python verify_bf.py                  # prints VERIFY PASSED
```
`run_bf_checks.py --parts 1 2a 2b --seeds 0 1 2 3 4` selects parts and seeds. Part 2b reuses rows already in `results/circuit_sizes.json`; `--fresh` recomputes them. Scores are cached per model in `scored/{final_seed{s},seed{s}_epoch{e}}.pt`; delete a file to recompute it.
