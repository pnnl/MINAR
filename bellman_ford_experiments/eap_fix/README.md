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
- **Absolute value:** each test graph is scored separately, the signed scores are summed, and the absolute value of the sum is divided by the number of nodes. This is MINAR's convention, and the SALSA-CLRS rerun's default (`../../salsa_clrs_eap_fix/README.md`). So the textbook `weight_grad` is the same score as `weight_grad-lib`; `verify_bf.py` checks this. `calculate_scores(..., abs_mode='per_sample')` sums the absolute per-graph scores instead.
- **Library versions:** `weight_grad-lib`, `EAP-lib` and `EAP-IG-lib` are MINAR's functions with its convention, which takes the absolute value after summing. These are the notebooks' scores.
  - The library EAP pairs the change in the module *output* (after the following activation) with the gradient with respect to the module *input*, and has no weight factor.
  - The library EAP-IG uses α = 0..(m−1)/m, so it never evaluates the clean input.
- **Normalization:** every score is summed over the test graphs and divided by their total node count, as in MINAR since commit `72d21b1`. Before that commit, MINAR divided each graph's score by its own node count and averaged over graphs, so every graph weighed the same instead of every node. The test graphs have 3–199 nodes, so this changes the edge ranking. `circuit_sizes.ipynb`'s saved output was produced with the older normalization. It is reproduced exactly with `calculate_scores(..., norm='graphs')`, the `-graphnorm` keys, but not with the current one: for seed 3 at epoch 1000, weight_grad reaches the same 70-edge circuit at K = 75 instead of K = 70. The published K = 10 circuits are the same under both. Part 2b reports both.

## Experiments (`run_bf_checks.py`)
1. **The correct circuit.** Using the final models, build the K = 10 circuit for each method and report:
   - its edges, circuit loss and ablated loss;
   - its overlap with the published circuit (`EAP-IG-lib`, K = 10);
   - how many of the 8 edges of the hand-identified seed-0 spine it contains (x → ... → output, from `circuits_bellman_ford.ipynb`);
   - the smallest sufficient K.
2. **The pruning experiments.**
   - **(a) K sweep:** K = 1..20, circuit and ablated loss against edges (`circuits_bellman_ford.ipynb`, cells 16–17).
   - **(b) Circuit size over training:** at epochs 1000, 2000 and 3000, the smallest K whose circuit loss is within 1e-3 of the model loss (`circuit_sizes.ipynb`). Raw `weight` scores are included alongside the gradient-based scores.

Greedy circuits are nested, so each method's greedy order is computed once, using the heap greedy in `../../salsa_clrs_eap_fix/ComputationGraph.py`. `OrderedCircuit` then takes the first K edges of that order.

```
python verify_bf.py        # EAP identity, IG(1) == EAP, OrderedCircuit == MINAR Circuit, notebook parity
python run_bf_checks.py    # parts 1, 2a, 2b -> results/*.json, results/summary.md, figures/
```

Scores are cached in `scored/`.
