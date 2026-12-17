# Fixing out-of-distribution blow-ups of Needleman-Wunsch DPGNNs by editing attribution circuits

A DPGNN trained to fill the Needleman-Wunsch (NW) DP table on sequences of length ≤ 10 can **blow up** on longer test
sequences (length 10–30): its predicted table leaves the range of any true DP value by orders of magnitude. This happens
for two of five seeds, 4 and 1. Here we:
1. score edges of the model's neuron-level computation graph on the blown test pairs;
2. take each method's greedy circuit, searching circuits of up to 100 edges;
3. ablate single edges of that circuit, keeping an edge only when the in-distribution validation MSE does not get worse.

Two or three edges are enough to remove almost all blow-ups for Weight Grad, EAP and EAP-IG on seed 4, and every
blow-up for Weight Grad and EAP on seed 1. These fixes carry over to held-out test pairs that played no part in
choosing the edges.

## Layout
| File | Contents |
|---|---|
| `nw_blowup_edits.py` | the pipeline: characterize → score → evaluate → edit |
| `plot_nw_blowup_edits.py` | test and held-out MSE along each edit walk, the walk figures, and `results/nw_mse1x_k100_summary.md` |
| `plot_ood_blowup_example.py` | figures of the blow-up itself (ground truth vs. prediction) |
| `computation_graph.py` | the neuron-level computation graph of one recurrent DPGNN step, plus Weight Grad / EAP / EAP-IG scoring |
| `common.py` | shared helpers (paths, batching by step count, per-pair errors) |
| `model/DPGNN.py` | the DPGNN, copied verbatim from watermelon |
| `data/data.py` | watermelon's dataset code (the DP recurrences); not needed to load the data |

Code from other parts of the repository is imported through `sys.path` (set up in `computation_graph.py`):
- `../salsa_clrs_eap_fix`: `ComputationGraph.py` (the base computation graph) and `incremental_circuits.py` (heap-greedy
  edge orders and incremental circuit masks);
- `../MINAR`: hook utilities.

## Setup
1. Create the environment from `../environment.yml`.
2. Copy from the watermelon code. Neither the data nor the checkpoints are tracked, because `*.pt` is git-ignored.
   - Data: `data/{test,val}_alignments.pt` → `data/`.
   - Models: `checkpoints/dpgnn/nw/seed_{1,4}/best_model.pt` → `checkpoints/full_nw/seed_{1,4}/best_model.pt`.

   Note: because of a shallow-copy bug in watermelon's save code, `best_model.pt` holds the final-epoch weights.

The model is `DPGNN(5, 32, 32, 1, 3, 1)`. It applies one weight-shared layer recurrently for `len(seq1) + len(seq2) + 1`
steps. A circuit mask therefore removes an edge at every step, and attribution scores are summed over steps. Ablation
zeroes the weight; biases are kept.

## Running
```
python nw_blowup_edits.py              # seeds 4 and 1, all stages
python plot_nw_blowup_edits.py         # walk MSEs, walk figures, results/nw_mse1x_k100_summary.md
python plot_ood_blowup_example.py      # blow-up example figures
```

Run times are on CPU with the default `--threads 2`, about 30–40 min per seed:
- **Scoring:** about 7–10 min per seed.
- **Evaluate and edit:** the rest.

To run part of the pipeline, use `python nw_blowup_edits.py --seed 4 --stages evaluate edit`. Each stage resumes from
its outputs. Two kinds of output are written:
- **git-ignored caches:** `scored/nw_full_seed<s>_blown_zero.pt` and `orders/nw_full_seed<s>_blown_zero.pt`;
- **tracked results:** `metrics/nw_full_seed<s>_blowup.json`, `results/nw_full_seed<s>_circuits_k100.jsonl` and
  `results/nw_full_seed<s>_mse1x_k100.jsonl`.

## Definitions
- **Blown pair:** a test pair whose worst cell error max|Ĥ − H| exceeds the largest |H| over test pairs 0–99. For NW this
  bound is 60. A blown prediction leaves the range of any true DP value.
- **Scoring and held-out sets:**
  - Test pairs 0–99 are the *scoring* set. Their blown pairs are used to score edges and to accept edits.
  - Test pairs 100–199 are *held out* and are never used for any selection.
  - Validation pairs 0–199 are in distribution.
- **Scores:** Weight (plain |w|), Weight Grad, EAP and EAP-IG (20 interpolation steps). The last three are computed on
  the scoring blown pairs against zero-corrupted copies (node and edge features zeroed, graph kept). An edge's score is
  |sum over pairs| / (total node count). Edges are then put in heap-greedy order.
- **Identified circuit:** for each K in 2, 3, 4, 6, 8, 12, 16, 25, 50, 75, 100, ablate the top-K greedy circuit. The
  identified circuit is the first K that leaves no blown pair (scoring and held out). If there is none, it is K = 100.
- **Edit (MSE-only rule):** walk the identified circuit's edges in the method's own order, ablating each on top of the
  edges kept so far. Keep the edge when both hold:
  - val MSE is ≤ 1× the original model's;
  - the scoring blow-up shrinks: fewer blown pairs, or else a smaller sum of log worst errors.

  Stop once no scoring pair is blown.

## Results
From `results/nw_mse1x_k100_summary.md`:
- Circuit K (edges) is the identified circuit. Ablating it whole removes every blown pair, except where marked *no fix*.
- Blown left = scoring + held out.
- Test MSE is over pairs 0–99 and held-out MSE over pairs 100–199.

**Seed 4**

| Method | Circuit K (edges) | Edges kept | Blown left | Val MSE | Test MSE | Held-out MSE |
|---|---|---|---|---|---|---|
| Original | | 0 | 38 + 25 | 0.266 | 2.955e5 | 1.488e4 |
| Weight | 100 (96), no fix | 19 | 34 + 23 | 0.243 | 2.74e4 | 1076 |
| Weight Grad | 100 (13), no fix | 3 (upd0.12→upd1.23, h.33→upd0.12, h.13→upd0.12) | 1 + 0 | 0.247 | 11.32 | 9.24 |
| EAP | 50 (16) | 2 (upd0.12→upd1.16, h.47→upd0.12) | 1 + 0 | 0.254 | 12.85 | 8.80 |
| EAP-IG | 50 (15) | 2 (same as EAP) | 1 + 0 | 0.254 | 12.85 | 8.80 |

**Seed 1**

| Method | Circuit K (edges) | Edges kept | Blown left | Val MSE | Test MSE | Held-out MSE |
|---|---|---|---|---|---|---|
| Original | | 0 | 20 + 15 | 0.192 | 158.7 | 22.57 |
| Weight | 100 (99), no fix | 16 | 7 + 6 | 0.191 | 80.48 | 17.61 |
| Weight Grad | 50 (17) | 2 (upd0.2→upd1.50, upd0.2→upd1.13) | 0 + 0 | 0.064 | 2.01 | 1.77 |
| EAP | 75 (50) | 2 (upd0.31→upd1.14, upd0.14→upd1.30) | 0 + 0 | 0.102 | 3.46 | 3.33 |
| EAP-IG | 25 (7) | 2 (upd0.17→upd1.30, h.44→upd0.2) | 12 + 12 | 0.046 | 68.93 | 13.82 |

Edge names are short neuron names:
- `emb.i`: the input embedding;
- `h.i`: the previous step's hidden state;
- `upd0.i` and `upd1.i`: the update MLP's layers 0 and 1.

## Figures
- `figures/nw_seed<s>_mse1x_k100_walk_{test,heldout}[_small,_column].{png,pdf}`: val MSE (linear) and test or held-out MSE
  (log) against the number of edges ablated along each method's walk, with the original model dashed. Sizes are full
  (12 × 4.4 in), `_small` (6.5 × 2.5 in) and `_column` (3.3 in wide, panels stacked).
- `figures/nw_seed4_ood_blowup`: an in-distribution val pair next to a blown test pair. Rows are H, Ĥ and |Ĥ − H|.
- `figures/nw_seed4_predictions_val34_test7[_shared]`: Ĥ alone for the same two pairs, with separate or shared color
  scales.
- `figures/nw_seed4_prediction_test17[_symlog,_error_log]`: the largest blow-up, shown three ways (linear, symlog, and
  log-scale error).
- `figures/nw_seed4_prediction_val{34,151,83}`: in-distribution predictions.

## Notes
- **Floating-point noise.** Blown outputs reach 1e4–1e5, so float32 summation order (for example, the thread count)
  perturbs the raw attribution scores slightly. The top of every edge ranking, and every edit walk above, is
  unaffected.
- **Differences from the rebuttal branch.** The full exploration is on branch `ICLR-rebuttal` (commit 3a865f3). There,
  circuits were searched past K = 100, until val agreement with the full model (|Δ| < 0.5 per cell) was below 0.5 at
  two consecutive K. Capping the search at K = 100 changes three results and leaves the rest identical:
  - seed 4 Weight Grad's first fixing circuit was at K = 150; its walk here keeps the first 3 of the same 4 edges, with
    the same 1 + 0 blown left;
  - seed 4 and seed 1 Weight now search circuits of up to 100 edges and fix neither seed.
