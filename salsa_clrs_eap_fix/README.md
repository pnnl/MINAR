# SALSA-CLRS circuits with corrected EAP / EAP-IG

This folder reruns the SALSA-CLRS circuit experiments of `../new_experiments/salsa-clrs_circuits.ipynb`. It uses corrected edge attribution scores, faster greedy circuits, and seeds 0–2 under both `zero` and `random` corruption. The model, computation graph, data and metrics are the notebook's (`common.py`).

## What changed relative to `new_experiments/`
`SALSACLRSComputationGraph.py` (the module docstring lists every change):
- **EAP** is the standard edge attribution patching score for the edge ψ_i → ψ_j, summed over processor steps t and nodes or edges n:
  Σ_t Σ_n (z'_i − z_i) · w_ji · ∂L/∂a_j
  - z_i is the input of the module containing ψ_j, and a_j is ψ_j's pre-activation output.
  - The library version paired the change in the module *output* with the gradient with respect to the module *input*, had no weight factor, and kept only the last step's score.
- **EAP-IG** interpolates with α = k/m for k = 1..m. The library version used 0..(m−1)/m, so it included the corrupted endpoint and never reached the clean input.
- **Absolute value:** taken once, after summing over samples, as in the library (`abs_mode='after'`, the default). Taking it per sample is an option (`<method>-per_sample`; see below).
- The library methods are kept for comparison as `EAP-lib` and `EAP-IG-lib`. The library `weight_grad` is the same score as the default `weight_grad`, so it is loaded under that name. Per-task scores of the fixed vs library methods at K = 10000: [Fixed vs library, per task](#fixed-vs-library-per-task).
- **Addition edges are zeroed after all modules are mapped.** `calculate_scores` used to zero the addition (residual) edges module by module, so an addition edge into a module mapped later was overwritten again, and the result depended on the order of the score dict. Only per-sample `weight_grad` was affected, because its dict is in backward-hook order: it gave nonzero scores to about 60–70 addition edges per task. `repair_weight_grad_addition.py` zeroed these in the stored scores, checked them against a fresh scoring, and dropped the affected orders and result rows, which were then regenerated. The files from before the repair are in `backup_weight_grad_addition/`.

Greedy circuits are nested (the K-edge circuit is the first K edges of the greedy order). So `incremental_circuits.py` computes one heap-greedy order per method and grows the circuit and its weight masks in place over the K grid, instead of rebuilding a `Circuit` per K. `verify.py` checks this against the cached MINAR circuits and metrics.

**Addition edges are connectors (destination membership).** Addition (residual) edges carry no weight and are never masked. MINAR still ranked them like weight edges, with score 0, so they came last. The `edge_attr` pathway (`edge_attr → convs.*.lin`, then an addition into `input` or `convs.0.nn.lins.1`) was therefore never reached. Every circuit zeroed `convs.0.lin` and `convs.1.lin`, so the weighted-task circuits (Dijkstra, Prim, Bellman-Ford) ran without the edge weights, even though their `edge_attr → lin` edges are among the highest-scoring edges. Now an addition edge is open whenever its destination is in the circuit. It does not count towards K or the edge count, and the weight edges behind it compete on their own scores. For a single-input linear module such as `convs.*.lin`, the EAP score of the addition edge equals that of the weight edge feeding it, so no score is lost. A connector whose tail is never fed is pruned. This applies to all three circuit algorithms; `connectors=False` reproduces MINAR. Scores are unchanged. Unweighted-task circuits of the gradient-based methods are identical, because their `edge_attr` edges score 0. Results are in [Addition edges as connectors](#addition-edges-as-connectors-results) below.

## Running
```
PY=<python> MAXPAR=2 ./run_all.sh all       # score -> bench -> circuits -> jaccard -> plot
PY=<python> MAXPAR=2 ./run_all.sh abs_mode  # |score| after summing vs per sample (not part of all)
PY=<python> MAXPAR=2 ./run_all.sh patch     # zero ablation vs activation patching (not part of all)
python verify.py; python verify_abs_mode.py; python verify_patching.py   # GPU checks
PY=<python> MAXPAR=2 ./run_destination_membership.sh   # rerun after the connector change (see below)
PY=<python> MAXPAR=2 ./run_k10000_unweighted.sh        # same K = 10000 comparisons for the unweighted tasks
python verify_connectors.py; python verify_algorithms.py   # connector and top-K / longest-path checks
python bfs_circuit_formation.py                         # BFS circuit over training checkpoints
python task_overlap.py                                  # block structure of the task-circuit overlap
python plot_no_library.py                               # *_no_library versions of the method-comparison figures (no EAP-lib / EAP-IG-lib)
```
- `MAXPAR=2`: 6 concurrent scoring jobs ran out of memory on an 8 GB GPU.
- `scored/` holds the edge scores, `orders/` the greedy orders, and `results/*.jsonl` one row per (task, method, K). Reruns resume from these.
- `results/summary.md` and `figures/` come from `plot_results.py`, in the notebook's style. Figures without a seed suffix are means over seeds, with a min–max band.
- **Layout of `figures/`** (set by `save` in `plot_results.py`):
  - `figures/`: the main figures. These are the seed means without the library methods (`*_no_library`, from `plot_no_library.py`) and the figures that never included them (algorithms, |score| modes, per-node pilot, timing by |score| convention, task overlap, BFS formation).
  - `figures/with_library/`: the same comparisons with EAP (library) and EAP-IG (library).
  - `figures/per_seed/`: single-seed versions (`*_seed{s}`) of every figure that has a seed mean.
- `backup_addition_edges_ranked/` holds the orders, results and figures from before addition edges became connectors. The random-corruption, patching and per-sample results there cover every task and K; after the change those were rerun for all tasks at K = 10000 only. The figures of `figures/` that were not regenerated were removed; their pre-change versions are in the backup.
- `backup_abs_after_default/` holds the scores, orders and results from before an earlier, since reverted, switch to per-sample absolute values. `backup_abs_per_sample_default/` holds them from just before the switch back to after summing, when the unsuffixed names were the per-sample scores.

## Absolute value: after summing (default) vs per sample
> The numbers in this section and in [Zero ablation vs corrupted-activation patching](#zero-ablation-vs-corrupted-activation-patching) predate the connector change. They are means over all tasks and K, and their summaries are now in `backup_addition_edges_ranked/results/`. The re-evaluation for all tasks at K = 10000 is in [All tasks at K = 10000](#all-tasks-at-k--10000).

`weight_grad`, `EAP` and `EAP-IG` take the absolute value once, after summing over samples:
- `abs_mode='after'`: |Σ_b s_b| / N. This is the library's convention.
- The `<method>-per_sample` variants take the absolute value of each sample's score, then sum: Σ_b |s_b| / N.

Each batch score is split exactly into per-graph terms that sum to it, so both modes weight every node equally. By the triangle inequality, per-sample scores are always ≥ after-summing scores. `verify_abs_mode.py` checks this, along with:
- the exact split;
- per-sample = after when only one graph in the batch is corrupted;
- both modes against the stored scores.

The difference is small (`results/abs_mode_summary.md`, `figures/abs_mode_*`; means over seeds, tasks and K):

| corruption | method | char. score after → per sample | Spearman of edge scores | circuit Jaccard K=1000 / 10000 |
|---|---|---|---|---|
| zero | Weight Grad | 0.440 → 0.455 | 0.978 | 0.79 / 0.82 |
| zero | EAP | 0.464 → 0.472 | 0.980 | 0.75 / 0.83 |
| zero | EAP-IG | 0.472 → 0.482 | 0.979 | 0.77 / 0.83 |
| random | Weight Grad | 0.430 → 0.451 | 0.975 | 0.57 / 0.71 |
| random | EAP | 0.484 → 0.485 | 0.977 | 0.64 / 0.77 |
| random | EAP-IG | 0.494 → 0.488 | 0.979 | 0.66 / 0.78 |

**Why after summing is the default.** Per sample has a slightly higher mean characterization score in 5 of the 6 rows (by 0.001–0.021; EAP-IG under random corruption is 0.006 lower), but it is not better cell by cell. It is worse in 25–49% of the 210 (task, K, seed) cells per row, and for EAP and EAP-IG under random corruption it is worse slightly more often than better (103 vs 96 cells). After summing is the library's convention and is 1.75–2.7× faster for EAP and Weight Grad (see Timing).

**Absolute value per node.** `pilot_per_node.py` (`--seed 0/1/2`, zero corruption, K = 10000) also tried taking the absolute value per node (or edge, for the message modules), after summing over processor steps. Results are in `results/pilot_per_node.md` and `figures/pilot_abs_mode_K10000`.
- **Weight Grad.** Per node is clearly worse on every seed.
  - It falls on BFS on every seed: 0.22 against 0.53 per graph, and 0.03 on seed 1.
  - It also falls on Bellman-Ford on seeds 0 and 2.
  - Per-node Weight Grad terms cancel heavily within each graph, so their absolute values add up to 52–79× the per-graph score on BFS.
- **EAP and EAP-IG.** Per node is indistinguishable from the other two conventions: every paired difference is within 0.01, with SDs of 0.006–0.021.
- **An earlier seed-0 run** averaged over K = 1000..10000 and gave the same ordering. Its numbers are no longer in the results.

Mean over tasks; mean ± SD over seeds 0–2, and seed-paired differences:

| method | after summing | per graph | per node | per node − per graph | per node − after summing |
|---|---|---|---|---|---|
| Weight Grad | 0.491 ± 0.060 | 0.501 ± 0.069 | 0.420 ± 0.052 | −0.081 ± 0.017 | −0.071 ± 0.008 |
| EAP | 0.503 ± 0.047 | 0.510 ± 0.055 | 0.504 ± 0.053 | −0.006 ± 0.006 | +0.001 ± 0.008 |
| EAP-IG | 0.508 ± 0.050 | 0.518 ± 0.056 | 0.517 ± 0.053 | −0.001 ± 0.011 | +0.009 ± 0.021 |

## Timing
`benchmark_scoring.py` (`results/timing_seed0.json`, `figures/timing_no_library.*`, `figures/with_library/timing.*` with the library methods, and `figures/timing_abs_modes.*`: total seconds over all 7 tasks per method and |score| convention) runs each score function on the same 128 scoring samples, in batches of 32. Inputs are already on the GPU, and the clock is CUDA-synchronized. Times are medians of 3 repeats (error bars in the figures: min and max) on an RTX A2000 8 GB laptop GPU, in seconds, with 20 EAP-IG steps. Per node uses the score functions of `pilot_per_node.py`. All rows were timed in the same session (2026-11-12); an earlier session gave EAP-IG times 10–15% higher, so rows from different sessions should not be mixed (`--merge` replaces only the methods timed in a run).

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|
| Weight Grad | 0.5 | 1.7 | 0.8 | 0.8 | 0.4 | 2.5 | 2.9 | 3228 |
| EAP | 0.5 | 1.6 | 0.7 | 0.7 | 0.5 | 2.5 | 2.9 | 2001 |
| EAP-IG | 17.2 | 32.2 | 20.5 | 20.6 | 17.5 | 47.0 | 51.0 | 3286 |
| EAP (library) | 0.5 | 2.7 | 1.0 | 1.0 | 0.6 | 3.6 | 6.1 | 4788 |
| EAP-IG (library) | 18.2 | 37.1 | 21.0 | 21.0 | 17.8 | 58.4 | 69.5 | 8374 |
| Weight Grad (per graph) | 0.7 | 5.1 | 1.8 | 1.6 | 0.8 | 7.6 | 8.3 | 3247 |
| EAP (per graph) | 0.5 | 2.9 | 1.3 | 1.1 | 0.6 | 4.8 | 5.1 | 2002 |
| EAP-IG (per graph) | 17.3 | 35.7 | 21.8 | 23.1 | 17.6 | 48.9 | 54.5 | 3276 |
| Weight Grad (per node) | 0.5 | 2.0 | 0.8 | 0.9 | 0.5 | 2.9 | 3.2 | 3322 |
| EAP (per node) | 0.4 | 1.7 | 0.7 | 0.8 | 0.4 | 2.6 | 2.9 | 2045 |
| EAP-IG (per node) | 17.4 | 32.4 | 20.6 | 20.5 | 17.6 | 46.9 | 55.7 | 3272 |

- **Per node costs about the same as the default** (totals over the 7 tasks: Weight Grad 10.7 s vs 9.5 s, EAP 9.4 s vs 9.3 s, EAP-IG 211 s vs 206 s), with similar peak memory. It is cheaper than per graph for Weight Grad (25.8 s) and EAP (16.3 s).
- **Per graph is 1.75× (EAP) to 2.7× (Weight Grad) slower than the default**; for EAP-IG the overhead is 6%, since the 20 interpolation steps dominate.
- **The library methods are the slowest**: EAP 1.7× and EAP-IG 1.2× the fixed versions, with up to 2.5× the peak memory (EAP-IG library 8.4 GB on Bridges, more than the card's 8 GB, so part of it spills to shared memory).

- **The per-sample split costs about 1.5–3×** for Weight Grad and EAP. It needs one batched outer product per graph, per module and per processor step.
- **Weight Grad pays this more than EAP.** It backpropagates through both the clean and the corrupted forward pass, because the weights affect both outputs, so it computes these products for both passes. EAP runs the corrupted pass under `no_grad`.
- **EAP-IG is dominated by its interpolation steps,** so the absolute-value mode changes its time by about 5%.

## Zero ablation vs corrupted-activation patching
By default, edges outside the circuit (circuit mode) or inside it (ablate mode) are removed by zeroing their weights, MINAR's ablation. `--ablation patch` evaluates the same circuits by patching instead (`patching.py`). For every processor module and step t, the edges being removed carry their message from the matching corrupted evaluation input:

```
circuit mode:  out = x_t (W*M)^T + x'_t (W*(1-M))^T + b
ablate mode:   out = x_t (W*(1-M))^T + x'_t (W*M)^T + b
```

Here x'_t is the module input recorded on the corrupted batch in the unmodified model. This is the intervention that EAP and EAP-IG estimate to first order, and with x' = 0 it reduces to zero ablation.

**Caveat:** only the processor is patched. With every edge patched, the processor reproduces the corrupted hidden state exactly. The outputs still differ from the corrupted model's, because the decoder also reads the clean encoder embedding. `verify_patching.py` checks these identities.

Results are in `results/ablation_summary.md` and `figures/ablation_patch_vs_zero_{zero,random}`. Mean characterization score over tasks, K and seeds, zero ablation → patching:

| method | zero corruption | random corruption |
|---|---|---|
| Weight | 0.371 → 0.389 | 0.371 → 0.419 |
| Weight Grad | 0.440 → 0.379 | 0.430 → 0.426 |
| EAP | 0.464 → 0.436 | 0.484 → 0.463 |
| EAP-IG | 0.472 → 0.461 | 0.494 → 0.462 |
| EAP (library) | 0.402 → 0.382 | 0.389 → 0.404 |
| EAP-IG (library) | 0.402 → 0.385 | 0.386 → 0.405 |

Patching does not consistently beat zero ablation. The corrected EAP and EAP-IG score highest under both, but the order below them changes.
- **Weight gains the most.** Under zero ablation its circuits agree with the full model less than the empty circuit does: normalized agreement (agree − floor)/(1 − floor) is −0.36. Patching brings that to −0.09 (zero corruption) and +0.05 (random). It moves ahead of the library methods in both, and ahead of Weight Grad under zero corruption.
- **EAP and EAP-IG under random corruption:** patching raises normalized circuit agreement from 0.12–0.14 to 0.18–0.19 but lowers Fid⁺ from 0.53 to 0.48, so the characterization score drops by about 0.02–0.03.
- **Under zero corruption, patching lowers the score for every gradient-based method.** The all-zero-input activations are far from what the model sees, and the floor drops with them (BFS: from 0.58 to 0.44). Weight Grad drops the most, from 0.440 to 0.379, below every other method.

## Addition edges as connectors: results
`run_destination_membership.sh` reran the following with addition edges as connectors (MAXPAR=2, about one hour):
- zero corruption for every task and K;
- the random-corruption, patching and per-sample comparisons for the weighted tasks at K = 10000;
- the algorithm comparison.

Before / after tables are in `results/destination_membership_summary.md` (`compare_destination_membership.py`); the full zero-corruption tables and figures are in `results/summary.md` and `figures/`.

`verify_connectors.py` checks the change:
- the heap greedy against a brute-force greedy with destination membership;
- that unweighted-task circuits are unchanged for every gradient-based method and all K, for all three algorithms;
- invariants on the weighted tasks.

`verify.py` and `verify_algorithms.py` still reproduce MINAR with `connectors=False`.

Weighted tasks, zero corruption, K = 10000, means over tasks and seeds (before → after):

| method | 1 − Fid⁻ | Fid⁺ | char. score | `edge_attr` edges in circuit |
|---|---|---|---|---|
| Weight Grad | 0.530 → 0.578 | 0.782 → 0.662 | 0.621 → 0.600 | 90 of 512 |
| EAP | 0.562 → 0.680 | 0.653 → 0.595 | 0.583 → 0.624 | 275 |
| EAP-IG | 0.560 → 0.685 | 0.681 → 0.583 | 0.602 → 0.617 | 261 |
| EAP (library) | 0.509 → 0.493 | 0.625 → 0.557 | 0.539 → 0.500 | 245 |
| EAP-IG (library) | 0.518 → 0.523 | 0.647 → 0.535 | 0.551 → 0.494 | 231 |

- **Circuit agreement rises** for the corrected methods (EAP-IG: Dijkstra 0.66 → 0.83, Prim 0.42 → 0.52, Bellman-Ford 0.60 → 0.71).
- **Fid⁺ falls**, so the characterization score moves less.
- **Over all tasks and K the means barely change.** Zero corruption: Weight 0.382, Weight Grad 0.437, EAP 0.464, EAP-IG 0.475, EAP (library) 0.397, EAP-IG (library) 0.406. EAP-IG remains the best method.
- **Zero vs random corruption:** random still scores at least as well as zero, and the Jaccard index between zero- and random-scored circuits is unchanged (EAP-IG 0.55).
- **|score| after summing vs per sample:** per sample is now slightly better in 5 of 6 (corruption, method) cells, by at most 0.03. The two circuits overlap as before (Jaccard 0.67–0.82).
- **Patching vs zero ablation:**
  - Under random corruption patching no longer costs EAP / EAP-IG about 0.1 of characterization score: the change is −0.06 to +0.06, and circuit agreement is equal or higher.
  - Under zero corruption it helps on Dijkstra (+0.11 to +0.13) but lowers Bellman-Ford agreement (EAP 0.73 → 0.54).
  - At K = 10000, patching Fid⁺ is saturated at 1 − floor for almost every method, so under patching the score reduces to circuit agreement.
  - On the unweighted tasks (unchanged circuits), zero-corruption patching cuts BFS agreement sharply (EAP 0.79 → 0.52), while random-corruption patching is neutral or slightly better.
  - Zero ablation stays the default; random-corruption patching is a useful faithfulness check.

### All tasks at K = 10000
`run_k10000_unweighted.sh` reran the K = 10000 comparisons for the unweighted tasks, so they now cover all seven tasks. For the gradient-based methods the unweighted rows equal the pre-change ones exactly; Weight changes, because its circuit is task-independent. `plot_k10000.py` writes the figures and `results/k10000_summary.md`. Every figure has one panel per task plus the mean; bars are seed means, and error bars show the range over seeds.
- **Figures:**
  - `figures/zero_vs_random_by_method_no_library` and `figures/jaccard_zero_vs_random_K10000_no_library`: zero vs random corruption.
  - `figures/ablation_patch_vs_zero_K10000_{zero,random}_no_library`: patching vs zero ablation, with the empty-circuit floors.
  - `figures/abs_mode_K10000_{zero,random}`: |score| after summing vs per graph, with the Jaccard index between the two circuits.
  - `figures/pilot_abs_mode_K10000`: |score| per node vs per graph vs after summing, seeds 0–2, zero corruption (`results/pilot_per_node.md`).

Mean characterization score over all tasks, with seed noise (`results/k10000_summary.md`, "Overview with seed noise"):
- **Absolute columns.** Each seed's mean over the 7 tasks, then mean ± SD over seeds 0–2.
- **Comparison columns.** The alternative's mean, with the seed-paired difference from the default (same corruption, zero ablation, |score| after summing) ± SD in brackets.
- **Per node.** From `pilot_per_node.py` (`results/pilot_per_node.md`), zero corruption only.

| method | zero corruption | random corruption | random − zero | patching (zero corr.) | patching (random corr.) | per graph (zero corr.) | per graph (random corr.) | per node (zero corr.) |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.433 ± 0.024 | 0.433 ± 0.024 | +0.000 ± 0.000 | 0.448 (+0.016 ± 0.050) | 0.469 (+0.037 ± 0.010) | | | |
| Weight Grad | 0.491 ± 0.060 | 0.470 ± 0.015 | −0.021 ± 0.048 | 0.411 (−0.080 ± 0.027) | 0.456 (−0.014 ± 0.010) | 0.501 (+0.009 ± 0.009) | 0.477 (+0.007 ± 0.013) | 0.420 (−0.071 ± 0.008) |
| EAP | 0.503 ± 0.047 | 0.519 ± 0.045 | +0.015 ± 0.023 | 0.508 (+0.005 ± 0.045) | 0.538 (+0.020 ± 0.040) | 0.510 (+0.007 ± 0.008) | 0.515 (−0.003 ± 0.018) | 0.504 (+0.001 ± 0.008) |
| EAP-IG | 0.508 ± 0.050 | 0.512 ± 0.038 | +0.004 ± 0.023 | 0.535 (+0.026 ± 0.055) | 0.539 (+0.027 ± 0.038) | 0.518 (+0.010 ± 0.013) | 0.516 (+0.004 ± 0.027) | 0.517 (+0.009 ± 0.021) |
| EAP (library) | 0.442 ± 0.033 | 0.417 ± 0.027 | −0.025 ± 0.007 | 0.412 (−0.030 ± 0.046) | 0.453 (+0.036 ± 0.021) | | | |
| EAP-IG (library) | 0.442 ± 0.032 | 0.413 ± 0.029 | −0.029 ± 0.005 | 0.429 (−0.012 ± 0.037) | 0.454 (+0.041 ± 0.026) | | | |

- **Seed noise.**
  - Seed 2 scores highest for every method: 0.56 for EAP and EAP-IG, against 0.46–0.50 for seeds 0 and 1. Most of the absolute SD (0.02–0.06) is therefore an offset shared by every method on a seed, and the paired SDs are the noise that matters for comparisons.
  - Compared with that noise, only a few differences are consistent across seeds:
    - the library methods lose under random corruption (−0.025 ± 0.007 for EAP, −0.029 ± 0.005 for EAP-IG);
    - Weight Grad loses under zero-corruption patching (−0.080 ± 0.027) and with |score| per node (−0.071 ± 0.008);
    - the library methods and Weight gain under random-corruption patching.
  - The fixed methods' zero vs random gaps, per-graph gaps and patching gains are within one paired SD. Seed 2 is the exception: under patching, EAP-IG gains 0.04–0.07 on seeds 0–1 and loses on seed 2.

- **Zero vs random corruption.**
  - On the unweighted tasks the two corruptions score about the same for EAP and EAP-IG (0.41–0.43), while Weight Grad and the library methods lose 0.03–0.05 under random corruption.
  - The circuits overlap about as much on unweighted as on weighted tasks: Jaccard 0.55 for EAP-IG and 0.58 for EAP. Weight Grad is the exception: 0.89 on BFS, 0.32 on Bridges.
- **Patching vs zero ablation, zero corruption.**
  - On the unweighted tasks patching does not help. Every method's agreement drops, and only EAP-IG holds its characterization score (0.427 → 0.428).
  - Bridges drops for every gradient-based method (EAP-IG 0.40 → 0.29).
  - The overall gain for EAP-IG (+0.03) comes from Dijkstra (+0.13) and BFS (+0.10). EAP loses 0.04 on BFS.
- **Patching vs zero ablation, random corruption.** Patching helps the unweighted tasks for every method: char +0.03–0.06; for EAP and EAP-IG agreement rises by 0.06–0.11. Over all tasks their normalized agreement rises from 0.22–0.29 to 0.46–0.50.
- **Default stays zero ablation.** It is the intervention the circuits were selected under, and zero-corruption patching is inconsistent across tasks.
- **|score| per graph vs after summing.** Per graph is within 0.01 on average, with circuit Jaccard 0.71–0.83. On the unweighted tasks the two are indistinguishable: within 0.004 under zero corruption, and within 0.015 under random corruption, where EAP-IG is slightly worse.
- **|score| per node.**
  - Over seeds 0–2, per node matches after summing for EAP and EAP-IG, within 0.01.
  - It is clearly worse for Weight Grad: 0.420 against 0.491. That method falls on BFS on every seed.
  - After summing therefore stays the default.

#### Zero vs random corruption, per task
Characterization score, zero / random corruption, means over seeds 0–2 (`results/k10000_summary.md` also has the per-task Jaccard between the two circuits):

| method | BFS | DFS | Dijkstra | Prim | B-F | Art. Pts. | Bridges | mean |
|---|---|---|---|---|---|---|---|---|
| Weight | 0.475 / 0.475 | 0.470 / 0.470 | 0.561 / 0.561 | 0.436 / 0.436 | 0.578 / 0.578 | 0.246 / 0.246 | 0.264 / 0.264 | 0.433 / 0.433 |
| Weight Grad | 0.509 / 0.527 | 0.436 / 0.436 | 0.643 / 0.652 | 0.548 / 0.543 | 0.608 / 0.634 | 0.249 / 0.248 | 0.447 / 0.250 | 0.491 / 0.470 |
| EAP | 0.550 / 0.548 | 0.489 / 0.453 | 0.645 / 0.687 | 0.603 / 0.585 | 0.623 / 0.691 | 0.244 / 0.224 | 0.368 / 0.440 | 0.503 / 0.519 |
| EAP-IG | 0.563 / 0.550 | 0.494 / 0.496 | 0.634 / 0.657 | 0.584 / 0.548 | 0.632 / 0.658 | 0.247 / 0.242 | 0.404 / 0.435 | 0.508 / 0.512 |
| EAP (library) | 0.542 / 0.476 | 0.426 / 0.431 | 0.512 / 0.603 | 0.434 / 0.357 | 0.553 / 0.486 | 0.251 / 0.243 | 0.377 / 0.324 | 0.442 / 0.417 |
| EAP-IG (library) | 0.567 / 0.488 | 0.433 / 0.436 | 0.527 / 0.585 | 0.396 / 0.379 | 0.561 / 0.473 | 0.251 / 0.242 | 0.357 / 0.287 | 0.442 / 0.413 |

- **Random corruption helps on Dijkstra for every corruption-based method** (+0.01 to +0.09), and on Bellman-Ford for the fixed methods and Weight Grad (+0.03 to +0.07), mostly through Fid⁺.
- **Zero corruption is level or better on Prim and BFS** (except Weight Grad on BFS, +0.02 under random), by up to 0.08 for the library methods. On Prim the loss under random corruption is in agreement (EAP-IG 0.524 → 0.462).
- **DFS and Art. Pts. are about level**, except EAP, which is better under zero corruption (DFS −0.035, Art. Pts. −0.020). Every method scores about 0.25 on Art. Pts., so this task barely separates them at K = 10000.
- **Bridges varies most across seeds.** Weight Grad's −0.196 under random corruption is almost all seed 2 (0.863 → 0.276; seeds 0 and 1 are unchanged).

#### Fixed vs library, per task
Characterization score at K = 10000, means over seeds 0–2, fixed / library (Δ = fixed − library):

| task | EAP, zero corr. | EAP-IG, zero corr. | EAP, random corr. | EAP-IG, random corr. |
|---|---|---|---|---|
| BFS | 0.550 / 0.542 (+0.008) | 0.563 / 0.567 (−0.004) | 0.548 / 0.476 (+0.072) | 0.550 / 0.488 (+0.062) |
| DFS | 0.489 / 0.426 (+0.063) | 0.494 / 0.433 (+0.060) | 0.453 / 0.431 (+0.022) | 0.496 / 0.436 (+0.060) |
| Dijkstra | 0.645 / 0.512 (+0.133) | 0.634 / 0.527 (+0.107) | 0.687 / 0.603 (+0.084) | 0.657 / 0.585 (+0.072) |
| Prim | 0.603 / 0.434 (+0.169) | 0.584 / 0.396 (+0.188) | 0.585 / 0.357 (+0.228) | 0.548 / 0.379 (+0.169) |
| B-F | 0.623 / 0.553 (+0.070) | 0.632 / 0.561 (+0.071) | 0.691 / 0.486 (+0.205) | 0.658 / 0.473 (+0.185) |
| Art. Pts. | 0.244 / 0.251 (−0.007) | 0.247 / 0.251 (−0.005) | 0.224 / 0.243 (−0.018) | 0.242 / 0.242 (+0.000) |
| Bridges | 0.368 / 0.377 (−0.009) | 0.404 / 0.357 (+0.047) | 0.440 / 0.324 (+0.116) | 0.435 / 0.287 (+0.148) |
| **mean** | 0.503 / 0.442 (+0.061) | 0.508 / 0.442 (+0.067) | 0.519 / 0.417 (+0.101) | 0.512 / 0.413 (+0.100) |

- **The fix gains most on the weighted tasks**: Prim +0.17 to +0.23, Bellman-Ford up to +0.21, Dijkstra +0.07 to +0.13. On Prim the gain is in agreement (EAP, zero corruption: 0.539 vs 0.327); on Dijkstra it is in both agreement and Fid⁺.
- **The gain is larger under random corruption** (+0.10 vs +0.06 on average), because the library methods lose under random corruption while the fixed ones do not.
- **No gain on Art. Pts.**, and none under zero corruption on BFS or (for EAP) Bridges.

## Circuit-selection algorithms
`run_circuit_algorithms.py` reruns the top-K / greedy / longest-path comparison of `../new_experiments/salsa-clrs_ablations.ipynb`:
- zero corruption, seeds 0–2, Weight Grad / EAP / EAP-IG, K = 1000..10000;
- greedy rows are reused from `results/zero_seed*.jsonl`;
- `plot_algorithms.py` writes `figures/characterization_scores_algorithms_*`, `figures/fidelity_algorithms_*` and `results/algorithms_zero_summary.md`.

Top-K and longest-path circuits are nested in K, so `incremental_circuits.TopKCircuit` / `LongestPathCircuit` grow them in place:
- **Top-K** is the first K edges by |score|, re-pruned at each K.
- **Longest path:**
  - MINAR adds longest_path(layer0 → u) + longest_path(v → outputs) for each new edge (u, v), at two full DPs (~0.1 s each) per edge.
  - All layer0 → u paths come from one DP, and v → outputs paths are cached per v.
  - All 10 K take 18 s per (task, method) instead of an estimated 3.6 h.
  - As in `SALSACLRSCircuit`, `include_all_outputs` defaults to False (MINAR's `Circuit` defaults to True).
- `verify_algorithms.py` matches the cached MINAR circuits of `../new_experiments/circuits/` edge for edge and reproduces their metrics (max diff 3e-8).

**The algorithms differ little at matched circuit size.** At the same K they differ in size: at K = 1000, longest path has 1100–1300 edges, greedy 570–860, top-K as few as 77. MINAR's longest path also counted ~340–425 addition edges. `plot_algorithms.py` therefore also compares them at matched size: each (task, method, seed) curve is interpolated linearly in the pruned edge count onto 500-edge steps, without extrapolation, and the algorithms are averaged over the 1037 (task, method, seed, size) cells that all three reach (1500–9500 edges). Mean characterization score, longest path / top-K / greedy (`results/algorithms_zero_summary.md`, "Matched circuit size"):

| method | all tasks | weighted | unweighted |
|---|---|---|---|
| Weight Grad | 0.435 / 0.445 / 0.445 | 0.504 / 0.519 / 0.519 | 0.383 / 0.389 / 0.388 |
| EAP | 0.466 / 0.466 / 0.468 | 0.547 / 0.553 / 0.555 | 0.406 / 0.401 / 0.402 |
| EAP-IG | 0.475 / 0.478 / 0.478 | 0.571 / 0.586 / 0.587 | 0.403 / 0.397 / 0.396 |
| all | 0.460 / 0.464 / 0.464 | 0.542 / 0.554 / 0.555 | 0.398 / 0.396 / 0.396 |

- **Top-K and greedy are nearly interchangeable** at matched size. Their difference is within ±0.01 almost everywhere (`figures/characterization_diff_algorithms_matched_zero`).
- **Longest path varies more.** It is best in the most cells (483 of 1037), but by +0.027 on average, and where it is not best it trails by −0.026. It does worse on the weighted tasks (EAP-IG Dijkstra 0.575 vs 0.607) and better on Bridges (EAP-IG 0.358 vs 0.329).
- **Top-K degenerates for small K,** especially with Weight Grad on the weighted tasks (77–95 edges at K = 1000 after pruning). These points fall below the matched range.
- **Figures:** the matched-size versions of the notebook's characterization and fidelity figures are `figures/characterization_scores_algorithms_matched_zero` and `figures/fidelity_algorithms_matched_<method>_zero`. The difference to greedy is `figures/characterization_diff_algorithms_matched_zero`.

## Task overlap: the weighted block and the DFS block
`task_overlap.py` analyses the overlap between task circuits: greedy circuits, zero corruption, K = 10000, seeds 0–2, Weight Grad / EAP / EAP-IG. It writes `results/task_overlap_summary.md` and `figures/task_overlap_vs_hints`.

The task-Jaccard matrices (`figures/jaccard_tasks_*`) show two blocks of equal strength, with BFS apart. EAP-IG mean Jaccard of circuit edges:

| within weighted (Dijkstra, Prim, B-F) | within DFS block (DFS, Art. Pts., Bridges) | weighted × DFS block | BFS × others |
|---|---|---|---|
| 0.385 | 0.387 | 0.292 | 0.274 |

- **The blocks predate the connector change** (0.373 / 0.387 / 0.303 before it). They are not the `edge_attr` edges themselves: without them, within weighted is 0.379.
- **They are in the edges, not the nodes.** Every circuit uses about 85% of the input nodes and about 98% of the hidden output nodes.
- **Training hints explain most of it.** The model was trained with hint losses, and articulation points and bridges are DFS-based, so they share almost all of DFS's hints. Over the 21 task pairs, hint-set Jaccard explains R² = 0.71 of the pair overlap for EAP-IG. Adding "both tasks weighted" raises it to 0.93; for EAP the figures are 0.64 → 0.91, for Weight Grad 0.49 → 0.81. This is descriptive: 21 pairs, 3 parameters, and hint names are a crude proxy for hint content. The ordering matches within each block:
  - DFS–Bridges shares the most hints and overlaps most.
  - Dijkstra–Prim shares the priority-queue hints and overlaps most.
  - BFS's largest overlap is with Bellman-Ford, the task it shares the most hints with.
- **The DFS block sits on the decoder side.** It is strongest in the last layer, `convs.1.nn.lins.0 → lins.1`: 0.51 within the block vs 0.38 across. Within the block, the decoders' column norms over the hidden dimensions agree when hint heads are included (Spearman 0.38) but not with output heads alone (0.07). The `pos` encoders put their weight on unrelated `x_in` dimensions (Spearman about 0.07). Edges unique to the DFS block don't track where `edge_attr` writes (ρ ≈ −0.08).
- **Overlap by component, seed 0.** `plot_block_components.py` writes `figures/block_overlap_by_component_seed0` and `results/block_overlap_by_component_seed0.md` (zero corruption, zero ablation, K = 10000).
  - **What it shows:** for each block and component, the union of the block's three circuits split by how many of the three contain each edge. Edges in all three are further split into block-only and also in another task's circuit. Each bar is labelled with the mean pairwise Jaccard within the block and across blocks.
  - **Weighted block:** for EAP and EAP-IG, the `edge_attr` modules overlap most (Jaccard 0.64–0.88; 50–82% of their edges are in all three circuits). Among the processor modules, its overlap peaks at `c0.lins.1 → c1.lins.0` (0.53–0.58 vs 0.38–0.39 across blocks).
  - **DFS block:** overlap is as high at `c1.lins.0 → c1.lins.1` (0.51–0.52) as at `c0.lins.1 → c1.lins.0`.
  - **Few edges are block-only:** outside `edge_attr`, at most 8% of a component's edges are block-only. Most edges in all three circuits of a block also appear in other tasks' circuits.
- **Which edge_attr edges the weighted circuits share** (`plot_edge_attr_raster.py`, `figures/edge_attr_membership_seed0_EAP-IG`). The figure shows each edge_attr edge's membership in every task circuit, sorted by how many weighted circuits contain it, with |edge_attr weight| above.
  - On seed 0, all three weighted circuits share 119 of the 384 edges into `convs.0.lin` and 69 of the 128 into `convs.1.lin`.
  - The shared edges are the units `edge_attr` writes into most strongly. The edges no circuit uses have weights near zero.
- **The weighted block sits where the edge weights enter.** Prim and Bellman-Ford share few hints (0.14) but overlap 0.36. The block is strongest in `convs.0.nn.lins.1 → convs.1.nn.lins.0`, whose input units receive `edge_attr` through `convs.1.lin` (0.49 within the block vs 0.34 across). Edges unique to the weighted block leave the units `edge_attr` writes into most strongly (ρ = +0.49 for `convs.1.lin`, +0.25 for `convs.0.lin`; EAP is similar).

## BFS circuit over training
`bfs_circuit_formation.py` reruns `../new_experiments/salsa-clrs_bfs_performance.ipynb`:
- **Circuit:** EAP-IG, zero corruption, K = 10000, chosen at the final checkpoint.
- **Evaluation:** its mask is applied to every training checkpoint (epochs 0–199) and scored on the val split.
- **Outputs:** `results/bfs_circuit_formation*.{json,md}` and `figures/bfs_circuit_val_accuracy_seed*`.
- **Unaffected by the connector change:** BFS is unweighted, so its circuits are unchanged.
- **Full-model curve:** each seed's own val accuracy (the notebook plotted seed 0's for every seed).
- **Phase-change lines:** each figure marks that seed's own transitions (dashed), read off the curve by hand as the notebook did for seed 0 (`PHASE_EPOCHS` in `bfs_circuit_formation.py`): the onset is the first jump out of the low phase, and the second line the start of the phase after which the circuit stays high. Circuit val accuracy in each phase, mean (sd), min:

  | seed | lines | before onset | between | after |
  |---|---|---|---|---|
  | 0 | 48, 69 (the notebook's) | 0.64 (0.10), 0.49 | 0.82 (0.11), 0.53 | 0.93 (0.02), 0.81 |
  | 1 | 101, 117 | 0.75 (0.04), 0.67 | 0.80 (0.07), 0.69 | 0.91 (0.03), 0.76 |
  | 2 | 134 | 0.66 (0.09), 0.47 | – | 0.82 (0.08), 0.66 |

  - Seed 0 jumps from 0.50 to 0.84 at epoch 48 and swings between 0.53 and 0.91 until it settles. Seed 1 follows the same pattern about 50 epochs later, with a smaller jump (0.73 → 0.88), and its stable phase has one dip to 0.76 (epoch 129).
  - Seed 2 jumps at epoch 134 (0.51 → 0.91 in two epochs) but never settles: it falls back to 0.66–0.78 and is still below 0.80 at epoch 191, so it has no second line.
  - In all three the full model is at 0.99 or more from epoch 2–10, so the transitions are in the circuit, not in the model's accuracy.
