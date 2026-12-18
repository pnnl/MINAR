# Parallel Bellman-Ford + BFS: per-output circuits

The parallel model, `MinAggGNN(2, 8, 2, 2, edge_dim=1)`, is trained in `../train_gnn_parallel.ipynb` to compute two outputs, with node 0 as the source of both:
- `output_sp`, the 2-step Bellman-Ford distance;
- `output_bfs`, 2-hop BFS reachability, as a logit.

Its input is x = [x_sp, x_bfs]. This folder finds its circuits with the score methods weight, weight_grad, EAP and EAP-IG, for the final models of seeds 0–4. These scripts write every number and figure they report. The notebooks `../circuits_parallel.ipynb` and `../parallel_seeds.ipynb` are out of date: they use the joint-loss circuit and an earlier version of MINAR's EAP / EAP-IG scores, and will be rerun in a later update.

## The joint-loss problem and the per-output union circuit
The model is trained, and naturally scored, with the joint loss MSE(SP) + 25 · BCE(BFS). Under this loss the SP edges get scores about 1000× larger than the BFS edges. A single greedy ranking therefore buries the BFS edges:
- With the joint-loss EAP and EAP-IG scores, the K = 11 circuit keeps only SP edges. Its BFS accuracy is 0.8161, the fraction of reachable test nodes, so it predicts every node reachable.
- Joint-loss circuits become sufficient only at K = 14–16 (`run_parallel_checks.py`).

The circuits here are therefore built per output:
1. Each method scores every edge twice, once with each output's part of the joint loss, each written as `loss(out_corr, out)`:
   - **SP:** MSE(out_corr[:, 0], out[:, 0]);
   - **BFS:** BCEWithLogits(out_corr[:, 1], sigmoid(out[:, 1])).

   `weight` has no loss, so the same |weight| ranking serves both outputs.
2. An SP circuit is grown greedily from `output_sp` alone using the SP scores, and a BFS circuit from `output_bfs` alone using the BFS scores. Each uses MINAR's `greedy_order(G, key, roots=[output])`.
3. Each circuit is taken at its smallest sufficient K:
   - **SP circuit:** SP loss ≤ model + 1e-3;
   - **BFS circuit:** BFS accuracy ≥ model − 0.005.

   Every K up to 30 is tried. Beyond that, K = 40, 50, …, 100 are tried, and then every K of the first sufficient block.
4. The circuit of the model is the **union** of the two, `Circuit(model, G, edges=union)`. It keeps both outputs as outputs.

Because EAP is linear in the loss, the joint-loss EAP of every edge equals EAP(SP) + 25 · EAP(BFS) before the absolute value is taken. `verify_parallel.py` checks this.

## Setup
- **Computation graph.** MINAR's `ComputationGraph` of the model, plus the inputs the notebooks add: `edge_attr`, `input_self.0` and `input_self.1`, and the two residual edges. It is built by `build_parallel_graph` in `parallel_graph.py`.
- **Data.** The 250 test graphs of `../../data/test_data.pt`, with x = cat[x, x_bfs] as in the notebooks. The corrupted input sets x and the edge weights to 0.
- **Scores.** MINAR `ComputationGraph.calculate_scores`. Each test graph is scored separately; the absolute value of the sum over graphs is divided by the total node count. EAP-IG uses 20 steps.
- **Evaluation.**
  - The circuit keeps every bias and zeroes every weight outside it (`Circuit.forward`).
  - SP loss is the multiplicative loss divided by the number of SP-reachable test nodes.
  - BFS accuracy is computed over all test nodes, where a node counts as predicted reachable when its logit is > 0.
- **Shortcut indicators** (`shortcut_indicators`): whether the circuit reads `x_bfs` at all, whether `output_bfs` has an `x_sp` ancestor in the circuit (BFS computed from the distance input), and how many hidden units the SP and BFS parts share.

## Scripts
- `parallel_graph.py`: the computation graph, the data (`ParallelSetup`), the joint loss, cached joint-loss scoring (`scored_graph`), the metrics and the shortcut indicators.
- `run_parallel_checks.py`: circuits from the joint-loss scores. Scores are cached in `scored/final_seed{s}.pt`.
  - For each seed and method: the K = 11 circuit (the circuit size used in `../parallel_seeds.ipynb`) with its SP loss, BFS accuracy, ablated metrics and shortcut indicators.
  - The sweep over K = 1..30, and the smallest sufficient K (SP and BFS criteria together).
  - It also defines the plotting style and `draw_circuit`, which the other scripts use.

  Output: `results/k11_circuits.json`, `results/k_sweep.json`, `results/summary.md`, `figures/k_sweep_seed{0..4}`, `figures/circuit_{weight,EAP,EAP-IG}_seed0`.
- `per_output.py`: the per-output and union circuits, the main analysis. Scores are cached in `scored/per_output_seed{s}.pt` under the keys `{method}|sp` and `{method}|bfs`. Scoring uses the GPU if one is available; evaluation runs on the CPU.

  Output: `results/per_output_circuits.json`, `results/per_output_sweep.json`, `results/per_output_summary.md`, `figures/per_output_sweep_seed{0..4}`, `figures/union_circuit_{weight,EAP,EAP-IG}_seed0`.
- `draw_original_circuits.py`: the EAP and EAP-IG union circuit of every seed. Edges are coloured by weight. The line style shows which per-output circuit an edge belongs to: solid for both, dashed for the SP circuit only, dotted for the BFS circuit only. Output: `figures/original_circuits/{EAP,EAP-IG}_seed{s}`, plus an `overview` panel.
- `union_threshold.py`: the closed form of the seed-0 EAP-IG union circuit, and the BFS threshold it implements. It reads the unit indices from the circuit and the parameters from the model. It then checks that the piecewise-linear closed form reproduces the circuit's activations and outputs on the test set, and that the threshold rule reproduces the circuit's BFS prediction on every test node. Output: `results/union_threshold_seed0.{json,md}`.
- `training_curves.py`: the training-curve figure of `../circuits_parallel.ipynb` (cells 7–8).
  - The final model's EAP-IG union circuit is evaluated at every saved checkpoint (one every 100 epochs), using that checkpoint's weights.
  - It is plotted against the saved test loss, BFS accuracy and L1 regularizer.

  Output: `figures/training_curves/parallel_circuit_grokking_seed_{s}`, `results/training_curves_seed_{s}.json`.
- `verify_parallel.py`: checks on the seed-0 model. It prints `PASS` / `FAIL` per check and `VERIFY PASSED` at the end. The checks are:
  1. EAP equals the directional derivative of the joint loss;
  2. EAP-IG with one step equals EAP;
  3. EAP(joint) = EAP(SP) + 25 · EAP(BFS);
  4. every edge is scored for every method, under the joint loss and per output;
  5. `Circuit(order=)`, `Circuit(K=)` and a brute-force greedy give the same circuit at K = 11 and K = 50. Also, the per-output greedy order from each output equals a brute-force greedy grown from that output alone, over the first 100 edges.

## Results
**Joint-loss circuits** (`results/summary.md`):
- weight: the K = 11 circuit reaches BFS accuracy 0.9831 and computes BFS from `x_sp`.
- EAP and EAP-IG: the K = 11 circuits contain no BFS edges (accuracy 0.8161, every node predicted reachable). They become sufficient at K = 14–16.
- weight_grad: becomes sufficient only at K = 59–95.

**Per-output circuits** (`results/per_output_summary.md`):

| method | SP circuit K | BFS circuit K | union edges | union SP loss / model | union BFS acc / model | union sufficient | BFS circuit reads x_sp / x_bfs |
|---|---|---|---|---|---|---|---|
| Weight | 10 | 8 | 11 | 0.0518 / 0.0549 | 0.9831 / 1.0000 | 0/5 | 5/5 / 0/5 |
| Weight Grad | 13–16 | 16–17 | 18 | 0.0549 / 0.0549 | 1.0000 / 1.0000 | 5/5 | 5/5 / 5/5 |
| EAP | 10–13 | 12 | 13–15 | 0.0519 / 0.0549 | 1.0000 / 1.0000 | 5/5 | 5/5 / 0/5 |
| EAP-IG | 10–13 | 12 | 13–15 | 0.0519 / 0.0549 | 1.0000 / 1.0000 | 5/5 | 5/5 / 0/5 |

Losses and accuracies are means over seeds.
- EAP and EAP-IG give identical per-output circuits on every seed. Their union circuits have 13–15 edges and are sufficient on every seed: they match the model's SP loss and reach BFS accuracy 1.0000.
- In these circuits `output_bfs` is computed from `x_sp`, and `x_bfs` is never read, on any seed. The model solves BFS through a shortcut: a node counts as reachable when its predicted distance is below a threshold.
- The union circuit is one chain per layer, plus one extra layer-1 unit S that reads the node's own layer-0 output u1 and feeds both outputs. Through S, the threshold depends on u1. For seed 0 (`results/union_threshold_seed0.md`):
  - reachable ⇔ ŷ_SP < 10.78 + 0.058·u1;
  - the threshold is 10.78–10.98 for the source and its neighbours, and 22.22 for every other node, whose 2-hop distance is at most 20.

## Reproducing
The data come from `../../data/generate_data.ipynb`. The final models and checkpoints in `../../model_progress/parallel/seed_{0..4}/` come from `../train_gnn_parallel.ipynb`. The circuit drawings need `pygraphviz`. Run the scripts from this folder, in this order:
```
python run_parallel_checks.py      # joint-loss scores -> scored/final_seed*.pt; results/{k11_circuits,k_sweep}.json,
                                   #   results/summary.md, figures/k_sweep_seed*, figures/circuit_*_seed0
python per_output.py               # per-output scores -> scored/per_output_seed*.pt; results/per_output_{circuits,sweep}.json,
                                   #   results/per_output_summary.md, figures/per_output_sweep_seed*, figures/union_circuit_*_seed0
python draw_original_circuits.py   # figures/original_circuits/        (needs results/per_output_circuits.json)
python union_threshold.py          # results/union_threshold_seed0.{json,md}
python training_curves.py          # figures/training_curves/, results/training_curves_seed_*.json
python verify_parallel.py          # prints VERIFY PASSED
```
Seed selection:
- `run_parallel_checks.py`, `per_output.py` and `training_curves.py` take `--seeds`.
- `draw_original_circuits.py` draws the seeds in `results/per_output_circuits.json`.
- `union_threshold.py` takes `--seed`.

`union_threshold.py` and `training_curves.py` also take `--method` (default EAP-IG). Both scoring scripts save partial results after every seed and resume an interrupted run. Scores are cached in `scored/`; delete a file to recompute it.
