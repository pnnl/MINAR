# Bellman-Ford circuits with textbook EAP / EAP-IG

The Bellman-Ford notebooks in `../bellman_ford/` score circuits with MINAR's library EAP and EAP-IG (`MINAR/EAPScores.py`). This folder reruns their circuit results with the textbook scores, keeping the library scores alongside for comparison. The notebooks are not modified.

The model is the main Bellman-Ford model, `MinAggGNN(1, 8, 2, 1, edge_dim=1)`, seeds 0–4. Everything else is as in the notebooks:
- the computation graph, including the extra `edge_attr` / `input_self` inputs and the residual edges;
- zero corruption of `x` and the edge weights;
- MSE loss, the 250 test graphs, and greedy circuits.

## Scores (`TextbookScores.py`)
For the edge ψ_i → ψ_j with weight w_ji of a linear module, where z is the module input and a its pre-activation output:
- **EAP:** Σ_n (z'_ni − z_ni) · w_ji · ∂L/∂a_nj.
- **EAP-IG:** the same, with ∂L/∂a averaged over the inputs x′ + (k/m)(x − x′), k = 1..m, m = 20.
- **Absolute value:** each test graph is scored separately, the signed scores are summed, and the absolute value of the sum is divided by the number of nodes. This is MINAR's convention, and the default of the SALSA-CLRS rerun. So the textbook `weight_grad` is the same score as `weight_grad-lib`; `verify_bf.py` checks this. `calculate_scores(..., abs_mode='per_sample')` sums the absolute per-graph scores instead.
- **Library versions:** `weight_grad-lib`, `EAP-lib` and `EAP-IG-lib` are MINAR's functions with its convention, which takes the absolute value after summing. These are the notebooks' scores.
  - The library EAP pairs the change in the module *output* (after the following activation) with the gradient with respect to the module *input*, and has no weight factor.
  - The library EAP-IG uses α = 0..(m−1)/m, so it never evaluates the clean input.
- **Normalization:** every score is summed over the test graphs and divided by their total node count, as in MINAR since commit `72d21b1`. Before that commit, MINAR divided each graph's score by its own node count and averaged over graphs, so every graph weighed the same instead of every node. The test graphs have 3–199 nodes, so this changes the edge ranking. `circuit_sizes.ipynb`'s saved output was produced with the older normalization. It is reproduced exactly with `calculate_scores(..., norm='graphs')`, the `-graphnorm` keys, but not with the current one: for seed 3 at epoch 1000, weight_grad reaches the same 70-edge circuit at K = 75 instead of K = 70. The published K = 10 circuits are the same under both. Part 2b reports both.

## Experiments
1. **The correct circuit.** Using the final models, build the K = 10 circuit for each method and report:
   - its edges, circuit loss and ablated loss;
   - its overlap with the published circuit (`EAP-IG-lib`, K = 10);
   - how many of the 8 edges of the hand-identified seed-0 spine it contains (x → ... → output, from `circuits_bellman_ford.ipynb`);
   - the smallest sufficient K.
2. **The pruning experiments.**
   - **(a) K sweep:** K = 1..20, circuit and ablated loss against edges (`circuits_bellman_ford.ipynb`, cells 16–17).
   - **(b) Circuit size over training:** at epochs 1000, 2000 and 3000, the smallest K whose circuit loss is within 1e-3 of the model loss (`circuit_sizes.ipynb`). Raw `weight` scores are included alongside the gradient-based scores.

3. **Zero ablation vs activation patching** (`patch_vs_zero.py`). The final K = 10 circuit is evaluated in two ways:
   - **zero ablation**, MINAR's default: the weights of removed edges are set to 0 and biases are kept;
   - **patching**: removed edges carry their message from the zero-corrupted run (x = 0, w = 0), the corruption the scores are computed with. A module's output becomes x (W·keep)ᵀ + x′ (W·(1 − keep))ᵀ + b, where x′ is the module input recorded on the corrupted batch. This is the intervention EAP / EAP-IG approximate to first order. With x′ = 0 it is zero ablation.

   On every seed, textbook EAP, textbook EAP-IG and the published library EAP-IG give the same final circuit. Before evaluating, the script checks four identities on each model:
   - patching with x′ = 0 equals `Circuit.forward`;
   - patching with x′ = 0 equals `Circuit.ablate_circuit`;
   - keeping every edge gives the clean model;
   - patching every edge gives the corrupted model.

   Loss is the multiplicative test loss divided by the number of reachable nodes. Output: `results/final_circuit_patch_vs_zero.{json,md}`.

   | Seed | Model loss | Circuit loss (zero ablation) | Circuit loss (patching) | Ablated loss (zero ablation) | Ablated loss (patching) |
   |---|---|---|---|---|---|
   | 0 | 0.0578 | 0.0545 | 0.0545 | 21870.6824 | 2687.3778 |
   | 1 | 0.0577 | 0.0543 | 0.0543 | 698918.0426 | 1050.3856 |
   | 2 | 0.0579 | 0.0540 | 0.0540 | 35846.6514 | 1236.3611 |
   | 3 | 0.0569 | 0.0543 | 0.0543 | 71579.8535 | 1902.6075 |
   | 4 | 0.0589 | 0.0542 | 0.0542 | 21196.0337 | 1087.9171 |

   The circuit loss is the same under both interventions. The ablated loss under patching equals the corrupted model's loss (to within 4e-4), so the circuit carries everything the corruption changes. Zero ablation overstates the damage of removing the circuit by a factor of 8–665.

Greedy circuits are nested, so each method's greedy order is computed once, using the heap greedy in `greedy.py`. `OrderedCircuit` then takes the first K edges of that order.

## Running
The final models (`../model_progress/bellman_ford/seed_{0..4}/model_final.pt`) and the training checkpoints (`model_checkpoints.pt`) come from `../bellman_ford/train_gnn_bellman_ford.ipynb`. The data come from `../data/generate_data.ipynb`.
```
python verify_bf.py        # EAP identity, IG(1) == EAP, OrderedCircuit == MINAR Circuit, notebook parity
python run_bf_checks.py    # parts 1, 2a, 2b -> results/{correct_circuit,k_sweep,circuit_sizes}.json, results/summary.md, figures/
python draw_pruning.py     # pruning figures at epochs 1000/2000/3000 -> figures/pruning/
python patch_vs_zero.py    # zero ablation vs patching -> results/final_circuit_patch_vs_zero.{json,md}
```

Scores are cached in `scored/`. Delete it to recompute them; a GPU is used if one is available.
