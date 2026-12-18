# SALSA-CLRS circuit pipeline

Scripted version of the SALSA-CLRS circuit experiments of `../salsa-clrs_*.ipynb`, for seeds 0–2 of the
multi-task GINE model (`../checkpoints/model_in_progress_199_seed_{seed}.pt`) under `zero` and `random` corruption.
The model, computation graph, data and metrics are the notebooks' (`common.py`); scores, circuits and patching are
MINAR's, plugged into the SALSA-CLRS model by `../SALSACLRSComputationGraph.py`. The paper's SALSA-CLRS circuit
results and figures come from this pipeline. The notebooks' saved outputs, and the circuit figures in `../figures/`,
are out of date: they were computed with an earlier version of MINAR's EAP / EAP-IG scores and will be rerun later.

## Method
**Computation graph.** Neurons of the GINE processor (`model.processor`): the inputs, the two GINE message MLPs and
the `edge_attr` projections `convs.{0,1}.lin`, whose outputs are *added* to existing neurons (addition edges).
99 712 edges, 896 of them addition edges. The processor runs once per algorithm step, so every module is called
once per step.

**Scores** (`SALSACLRSComputationGraph.calculate_scores`, on `MINAR.EAPScores`), for the edge ψ_i → ψ_j with weight
w_ji, summed over processor steps t, nodes / edges n and the graphs of the scoring batch:
- `weight_grad`: ∂L/∂w_ji;
- `EAP`: Σ_t Σ_n (z'_i − z_i) · w_ji · ∂L/∂a_j, where z is the module input on the clean / corrupted run and a_j the
  output of ψ_j;
- `EAP-IG`: as EAP, with ∂L/∂a_j averaged over the inputs x' + (k/m)(x − x'), k = 1..m, m = 20 (the node and edge
  inputs in `data.inputs`, `edge_weight` and `edge_attr` are interpolated).

L is the CLRS output loss of the clean run against the corrupted run's outputs plus 0.1 × the MSE of the processor
hidden states (the training coefficient). Scores are computed on the 128 scoring samples (`data_0..127`) in batches
of 32 and divided by the total number of nodes. **|score|** is taken once, after summing over samples (default).
`<method>-per_sample` takes it per graph, then sums (Σ_b |s_b|; each batch is split exactly into per-graph terms), and
`pilot_per_node.py` per node / edge row (after summing over steps). Addition edges carry no weight and get score 0.

**Circuits.** Greedy circuits start from the outputs and repeatedly add the highest-scoring edge whose head is
already in the circuit; they are pruned as in MINAR's `Circuit`. Greedy circuits are nested in K, so one greedy
order per (seed, corruption, method, task) is cached in `orders/` and the circuit is grown in place over the K grid
(`MINAR.incremental.IncrementalCircuit`; `verify.py` checks it against `Circuit`). Addition edges are connectors:
an addition edge is open whenever its destination is in the circuit, does not count towards K, and the weight edges
behind it compete on their own scores. K and `n_edges` count weight edges only. The top-K and longest-path
algorithms (`run_circuit_algorithms.py`) use the same convention (`MINAR.incremental.TopKCircuit`,
`LongestPathCircuit`).

**Evaluation** (`run_circuits.TaskEvaluator`), on the evaluation samples `data_128..255` in batches of 32:
- circuit: weights of edges outside the circuit are zeroed (zero ablation), agreement with the full model = 1 − Fid⁻;
- ablated model: weights of the circuit edges are zeroed, Fid⁺ = 1 − agreement with the full model;
- characterization score = harmonic mean of (1 − Fid⁻) and Fid⁺ (`common.characterization_score`; the notebook's
  formula returned 0 for a circuit with Fid⁻ = 0, `char_score_notebook` keeps it).

`--ablation patch` replaces zero ablation by corrupted-activation patching (`MINAR.patching`): for every processor
module and step t, the removed edges carry their message from the matching corrupted evaluation batch,

```
circuit mode:  out = x_t (W*M)^T + x'_t (W*(1-M))^T + b
ablate mode:   out = x_t (W*(1-M))^T + x'_t (W*M)^T + b
```

the intervention that EAP and EAP-IG estimate to first order (x' = 0 gives zero ablation). Only the processor is
patched; the decoder also reads the clean encoder embedding, so with every edge patched the hidden state is the
corrupted run's but the outputs are not (`verify_patching.py`). The empty-circuit agreement (floor) of both
interventions is stored in a `baseline` row per task.

## Scripts
| script | what it does | writes |
|---|---|---|
| `common.py` | model / graph builders, data loading, score loading, vectorized `calc_metrics` | |
| `score_salsa_clrs.py` | weight_grad / EAP / EAP-IG scores of every task (`--abs_mode per_sample`: per-graph \|score\|) | `scored/G_scores_{corruption}_seed{seed}.pt` |
| `run_circuits.py` | greedy circuits over the K grid, metrics and method-pair Jaccard; `--ablation patch`; `--cross_corruption` (zero- vs random-scored circuits); `--task_jaccard` (task pairs) | `orders/`, `results/{,patch_}{corruption}_seed{seed}.jsonl`, `results/cross_seed{seed}.jsonl`, `results/task_jaccard_zero_seed{seed}.jsonl` |
| `run_circuit_algorithms.py` | top-K and longest-path circuits (weight_grad / EAP / EAP-IG, zero corruption) | `results/algorithms_zero_seed{seed}.jsonl` |
| `pilot_per_node.py` | \|score\| per node / edge row vs per graph vs after summing (zero corruption) | `scored/pilot_per_node_seed{seed}_zero.pt`, `results/pilot_per_node.{jsonl,md}` |
| `bfs_circuit_formation.py` | the BFS circuit (EAP-IG, zero corruption, K = 10000) applied to every training checkpoint, val accuracy (`salsa-clrs_bfs_performance.ipynb`) | `results/bfs_circuit_formation*`, `figures/bfs_circuit_val_accuracy_seed*` |
| `benchmark_scoring.py` | scoring time and peak GPU memory per method and \|score\| convention (seed 0, 3 repeats) | `results/timing_seed0.json` |
| `plot_results.py` | metric-vs-sparsity figures, method / task Jaccard heatmaps, timing figures, `summary.md` | `figures/`, `results/summary.md` |
| `plot_k10000.py` | K = 10000 comparisons: zero vs random corruption, zero ablation vs patching, \|score\| after summing vs per graph | `figures/*K10000*`, `figures/zero_vs_random_by_method`, `results/k10000_summary.md` |
| `plot_pilot_per_node.py` | \|score\| after summing / per graph / per node figure | `figures/pilot_abs_mode_K10000` |
| `plot_algorithms.py` | algorithm comparison, also at matched circuit size | `figures/*algorithms*`, `results/algorithms_zero_summary.md` |
| `make_latex_tables.py` | booktabs tables of four figures | `results/tables/*.tex` |
| `run_all.sh` | the whole pipeline, stage by stage | `logs/` |
| `run_k10000_unweighted.sh` | the K = 10000 comparisons (per-graph \|score\|, random corruption, patching, per-node \|score\|) for `TASKS` (default: all seven) | |
| `verify*.py` | checks, see below | |

`scored/`, `orders/` and `logs/` are caches (gitignored); `results/` and `figures/` are tracked. Every run resumes:
keys already in `scored/`, orders in `orders/` and rows in `results/*.jsonl` are skipped.

## Running
Python: the `minar` conda env (Python 3.12.3, torch 2.7.1+cu118, PyG 2.7.0), activated so that `salsaclrs` imports.

```
PY=<python> MAXPAR=2 ./run_all.sh all   # or one stage, in this order:
#   score       score_salsa_clrs.py, 3 seeds x 2 corruptions, |score| after summing and per graph
#   bench       benchmark_scoring.py (alone on the GPU)
#   circuits    run_circuits.py: zero corruption, K = 1000..10000; task Jaccard
#   k10000      run_k10000_unweighted.sh: K = 10000 comparisons, all tasks
#   algorithms  run_circuit_algorithms.py
#   bfs         bfs_circuit_formation.py
#   plot        plot_results.py, plot_k10000.py, plot_pilot_per_node.py, plot_algorithms.py,
#               bfs_circuit_formation.py --plot_only, make_latex_tables.py
python verify.py; python verify_abs_mode.py; python verify_algorithms.py   # GPU
python verify_connectors.py; python verify_patching.py                    # CPU (verify_patching --device cuda: GPU)
```
`MAXPAR=2`: 6 concurrent scoring jobs ran out of memory on an 8 GB GPU. On an RTX A2000, scoring takes 0.5–2 min
per (method, task) key (mostly data loading and writing the edge attributes; EAP-IG needs about 3.3 GB of GPU
memory), and evaluating the circuits of all methods at one (task, K) about 15 s.

## Results
- `results/summary.md`: characterization score, agreement and Fid⁺ per task, method and K (zero corruption), the
  mean over tasks, K and seeds, and the timing table.
- `results/k10000_summary.md`: at K = 10000, zero vs random corruption, zero ablation vs patching, |score| after
  summing vs per graph (and per node, from `results/pilot_per_node.md`), with seed-paired differences.
- `results/algorithms_zero_summary.md`: greedy vs top-K vs longest path, at the same K and at matched circuit size.
- `results/bfs_circuit_formation.md`: the BFS circuit over training.
- `results/tables/*.tex`: `pilot_abs_mode_K10000`, `timing_abs_modes`, `ablation_patch_vs_zero_K10000_zero`,
  `zero_vs_random_by_method`.
- `figures/`: seed means (min–max band over seeds); `figures/per_seed/`: single seeds.

BFS circuit over training (`bfs_circuit_formation.py`): the phase-change lines of each figure are that seed's own
transitions, read off the curve by hand (`PHASE_EPOCHS`): the onset is the first jump out of the low phase, the
second line the start of the phase after which the circuit stays high (seed 0: epochs 48 and 69, the notebook's;
seed 1: 101 and 117; seed 2: 134, no stable phase).

## Checks
- `verify.py` (seed 2): incremental greedy circuits == MINAR `SALSACLRSCircuit` (with and without connectors) and
  their masks; all-edge / empty circuits reproduce the model; `fast_metrics` == SALSA-CLRS `calc_metrics`; the stored
  metrics of `results/zero_seed2.jsonl` are reproduced; EAP row sums equal the node-level attribution.
- `verify_abs_mode.py`: per graph == after summing when one graph of the batch is corrupted; per graph ≥ after
  summing; EAP (both modes) on the 128 scoring samples == `scored/G_scores_zero_seed0.pt`; per-graph weight_grad
  terms sum to the batch gradient.
- `verify_patching.py`: patching identities (all-ones / empty masks, x' = 0 equals zero ablation, one call per step).
- `verify_connectors.py`: heap greedy == brute-force greedy with connectors; on the unweighted tasks (`edge_attr` = 0)
  the circuits with and without connectors have the same weight edges; invariants on the weighted tasks.
- `verify_algorithms.py` (seed 0): `TopKCircuit` / `LongestPathCircuit` == MINAR `Circuit` with `top_K` /
  `longest_path`; their metrics reproduce `results/algorithms_zero_seed0.jsonl`.
