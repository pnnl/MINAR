# Parallel Bellman-Ford + BFS circuits with textbook EAP / EAP-IG

This folder checks the published circuit of the parallel model, `MinAggGNN(2, 8, 2, 2, edge_dim=1)`. That model is trained in `../train_gnn_parallel.ipynb` to output both the 2-step Bellman-Ford distance (`output_sp`) and 2-hop BFS reachability (`output_bfs`), with node 0 as the source of both. The check uses the textbook EAP / EAP-IG scores of `../../eap_fix/TextbookScores.py`, and it scores each output separately.

The published circuit (`../parallel_seeds.ipynb`, library EAP-IG, K = 11) is a single chain from x_sp to one layer-1 unit. That unit feeds both outputs, so BFS is read off the distance: a node counts as reachable if its predicted distance is below a threshold, and `x_bfs` is never used. The joint loss (MSE + 25·BCE) gives the SP edges scores about 1000× larger than the BFS edges, so a single ranking buries the BFS edges. Here every method therefore scores every edge twice, once with the SP part of the loss and once with the BFS part:
- an SP circuit is grown greedily from `output_sp`, and a BFS circuit from `output_bfs`;
- each is taken at its smallest sufficient K: SP loss ≤ model + 1e-3, BFS accuracy ≥ model − 0.005;
- the comparison circuit is the union of the two.

The setup is otherwise the notebooks': the computation graph, zero corruption of x and the edge weights, the 250 test graphs, and the final models of seeds 0–4.

## Files
- `parallel_graph.py`: the computation graph, data, joint loss, cached scoring and the shortcut indicators (does the circuit read `x_bfs`; does `output_bfs` have an `x_sp` ancestor). The greedy order and `OrderedCircuit` come from `../../eap_fix/run_bf_checks.py`.
- `verify_parallel.py`: checks that
  - textbook EAP equals the directional derivative of the joint loss;
  - EAP-IG with one step equals EAP;
  - every edge is scored;
  - `OrderedCircuit` equals MINAR's `Circuit`;
  - library EAP-IG at K = 11 reproduces the saved table of `parallel_seeds.ipynb`.
- `run_parallel_checks.py`: K = 11 circuits from the joint-loss scores, with the K sweep and the shortcut indicators. It also defines the plotting style and `draw_circuit`, which the other scripts use.
- `per_output.py`: the per-output and union circuits. This is the main analysis.
- `draw_original_circuits.py`: the union circuit of every seed for fixed EAP and fixed EAP-IG. They give identical circuits. Solid edges are in both per-output circuits, dashed only in the SP circuit, dotted only in the BFS circuit.
- `union_threshold.py`: the closed form of the seed-0 union circuit and the BFS threshold it implements, derived from the model weights and checked against the circuit's activations on the test set.
- `training_curves.py`: the training-curve figure of `../circuits_parallel.ipynb`, with the union circuit (fixed EAP-IG) evaluated at every checkpoint.

## Running
The data come from `../../data/generate_data.ipynb`. The final models and checkpoints in `../../model_progress/parallel/seed_{0..4}/` come from `../train_gnn_parallel.ipynb`. The circuit drawings need `pygraphviz`.
```
python verify_parallel.py          # prints VERIFY PASSED
python run_parallel_checks.py      # joint-loss K = 11 circuits and K sweep -> results/, figures/
python per_output.py               # per-output circuits -> results/per_output_{circuits,sweep}.json, results/per_output_summary.md,
                                   #   figures/per_output_sweep_seed*, figures/union_circuit_*_seed0
python draw_original_circuits.py   # figures/original_circuits/{EAP,EAP-IG}_seed*, overview
python training_curves.py          # figures/training_curves/parallel_circuit_grokking_seed_*, results/training_curves_seed_*.json
python union_threshold.py          # closed form and BFS threshold of the union circuit -> results/union_threshold_seed0.{json,md}
```
Scores are cached in `scored/`. Delete it to recompute them; a GPU is used if one is available.

## Results
**Joint-loss scores (`results/summary.md`).**
- With the library scores, the K = 11 circuits are exactly the published circuit.
- With the textbook EAP / EAP-IG scores, the K = 11 circuits keep only SP edges. They get BFS accuracy 0.8161, which is the model predicting every node reachable.
- The textbook joint-loss circuits become sufficient at K = 14–16, and they still compute BFS from `x_sp`.

**Per-output circuits (`results/per_output_summary.md`).**
- With the fixed scores, the union circuit has 13–15 edges and is sufficient on every seed. It matches the model's SP loss and reaches BFS accuracy 1.0000.
- The published 11-edge circuit reaches BFS accuracy 0.983 on every seed. On seed 0, all 219 of its errors are reachable 2-hop nodes whose distance is between about 10.9 and 18.
- The fixed-score circuits add one layer-1 unit, `f_Up^(1;0;14)` for seed 0, which reads the layer-0 one-step distance u1 and feeds both outputs.
- The BFS circuit still reads `x_sp` and never `x_bfs` on any seed, so the shortcut remains. With the added unit, the BFS threshold on the predicted distance depends on u1 (`results/union_threshold_seed0.md`):
  - seed 0: reachable ⇔ ŷ_SP < 10.78 + 0.058·u1;
  - that is 10.78–10.98 for the source and its neighbours, and 22.22 for every other node, whose 2-hop distance is at most 20.
- `../../tex_files/parallel_circuit_eap_union.tex` draws the seed-0 union circuit in the style of `parallel_circuit.tex`.
