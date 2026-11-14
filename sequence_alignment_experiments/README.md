# Circuit discovery for Smith-Waterman DPGNNs (pilot)

The DPGNN model, data and checkpoints are copied from `../../watermelon`:
- `model/DPGNN.py`: copied verbatim.
- `data/data.py`, `data/scoring_matrix.pt` and `data/{train,val,test}_alignments.pt`.
- `checkpoints/{full,partial}/seed_{0..4}/best_model.pt`. These come from watermelon's `checkpoints/dpgnn/sw` (full DP-table supervision) and `checkpoints_partial_supervision/dpgnn/sw` (optimal-score-only supervision).
  - Because of a shallow-copy bug in watermelon's save code, `best_model.pt` actually holds the final-epoch weights.

## Model and computation graph
`DPGNN(5, 32, 32, 1, 3, 1)` embeds the two tokens of each DP cell into 64 dimensions. It then applies one weight-shared `DPLayer` recurrently for `len(seq1) + len(seq2) + 1` steps, and decodes once with `Linear(64, 1)`. The layer is a max-aggregation message MLP followed by an update MLP.

`DPGNNComputationGraph.py` builds the neuron-level graph of **one recurrent step**: 292 nodes and 12,448 weight edges.

```
[h(64), emb(64), edge_attr(3)] -> message_mlp.lins.0 (32) -> message_mlp.lins.1 (32) --max-->
[h(64), emb(64), aggr(32)]     -> update_mlp.lins.0 (32)  -> update_mlp.lins.1 (64 = h_next) -> decoder (1)
```

Weights are shared across steps, so a circuit mask removes an edge at every step, and attribution scores are summed over steps. Ablation is MINAR's zero-ablation of weights; biases are kept.

Scoring methods, with the loss being the MSE between the clean and corrupted outputs over all DP cells:
- **`weight_grad`, `EAP`, `EAP-IG`:** MINAR's conventions. EAP-IG interpolates in embedding space, because token ids can't be interpolated.
- **`EAP-std`:** standard edge attribution patching, Δ(source activation) · W · ∂L/∂(target pre-activation). It's included because MINAR's EAP pairs the output difference with the input gradient.

Corruptions keep the sequence lengths, and therefore the graph and the number of steps, the same (see `generate_corrupted_data.py`):
- `gap`: every token becomes `-`.
- `random`: both sequences are resampled uniformly.

## Running
```
python generate_corrupted_data.py                        # 128 clean/corrupted training-distribution pairs
python compute_dpgnn_circuits.py --supervision full --seed 0 --corruption gap
./run_pilot.sh                                           # all pilot runs in parallel (PY=<python>)
python plot_dpgnn_circuits.py                            # figures/ + summary
```

Outputs:
- `scored_computation_graphs/` holds the raw score matrices.
- `circuits/` holds circuit edge lists.
- `metrics/*.json` holds the per-run metrics.
- `figures/` holds the plots.

## Metrics
Models are evaluated on validation data (lengths 2–10, in distribution) and on the first 100 test pairs (lengths 10–30, out of distribution).
- **Cell accuracy:** the fraction of DP cells with |pred − H| < 0.5. DP values are integers.
- **`mse`:** mean squared error against H.
- **`score_err`:** the error at the optimal SW cell.
- **Agreement:** the same 0.5 test, applied to the circuit's (or ablated model's) output against the full model's output. Fid⁻ = 1 − agreement(circuit), and Fid⁺ = 1 − agreement(ablated).
- **Characterization score:** the harmonic mean of (1 − Fid⁻) and Fid⁺.

## Multi-task DPGNN (LCS + Smith-Waterman + Needleman-Wunsch)
One GNN solves all three DP problems. Every pair in `data/*_alignments.pt` already carries `H_lcs`, `H_sw` and `H_nw` on the same graph.

`model/MultiTaskDPGNN.py` follows SALSA-CLRS's encode-process-decode layout:
- a per-task `Embedding(5, 32)` encoder;
- one **shared** recurrent processor (`SharedDPProcessor`), which is `DPProcessor` without its decoder and with the same `DPLayer` and step count;
- a per-task `Linear(64, 1)` decoder.

`model(data, task)` returns the DP table for `task` in `{'lcs', 'sw', 'nw'}`. Batched graphs must share a step count, which `MultiTaskComputationGraph.batches_by_steps` takes care of.

**Training** (`train_multitask_dpgnn.py`):
- Each step is one pair with all three tasks. The loss is the mean over tasks of the per-node MSE, plus the elastic-net penalty λ[α·Σ|W| + (1−α)·ΣW²] on every weight matrix.
- The best checkpoint is chosen by mean validation MSE.
- Checkpoints go to `checkpoints/multitask/{config}/seed_{s}/`, where the config is `lam{λ}_a{α}` or `lam0_wd{wd}`. The `_wb` and `_decay` suffixes, and the `_lr/`, `_lr_scratch/` and `_decay/` folders, are described under "Configs and choices" below.

The **sweep** runs on seed 0 with 11 configurations (`run_multitask_all.sh sweep`). `summarize_multitask_sweep.py` then picks the sparsest configuration that is within 0.5 points of the best λ=0 baseline's validation accuracy on every task and at least matches that baseline's mean test accuracy. This was the first selection rule. The configuration finally used was chosen differently, after a low-learning-rate phase (see "Configs and choices").

**Penalty on biases too.** By default the penalty covers only weights; biases are never masked in circuits, so a model can route computation through them. `train_multitask_dpgnn.py --reg_bias` applies the elastic-net penalty to every parameter, and these configs are named `lam{λ}_a{α}[_wd{wd}]_wb`. `run_multitask_all.sh wb` (not part of `all`) does three things:
- `sweep_multitask_bias.py` searches outward from the old chosen point (λ = 1e-4, α = 0.5, wd = 0) on seed 0. The grid is λ ∈ {1e-6 … 3e-3} × α ∈ {0, 0.25, 0.5, 0.75, 1} × AdamW weight decay ∈ {0, 1e-3, 1e-2, 1e-1}.
  - Configs are ranked by J = (passes the selection rule above, processor sparsity if it passes, else mean test accuracy).
  - A config's untried neighbours are trained only if it beats its parent, so a direction stops at the first worse step.
  - Training runs as an asynchronous pool of at most `MAXPAR` jobs, with no rounds. Idle slots train seeds 1–2 of the current best.
  - Results go to `metrics/multitask_sweep_wb_seed0.json` and `figures/multitask_sweep_wb.*`. `--dry_run` checks the search logic on simulated jobs.
- Seeds 1–2 of the chosen config are trained.
- The circuit pipeline (gap, random, zero, cross, plot) runs for that config only.

The search was stopped before its final step, so `metrics/multitask_sweep_wb_seed0.json` records a `best` but no `chosen` config. The config used, `lam0.0001_a1_wb`, was chosen after a 10-epoch low-learning-rate continuation (`select_decay_config.py`), and its circuits were run as `lam0.0001_a1_wb_decay` by `run_decay_circuits.sh`. See "Configs and choices".

**Circuits** are found in the shared processor only (`MultiTaskComputationGraph.py`): 12,384 edges, the same graph as above without the decoder. The roots are the inputs and the 64 processor outputs are the sinks, so circuits for different tasks can be compared directly. Encoders and decoders are never masked.

The scores are task-conditioned:
- `|weight|` (task-independent);
- `weight_grad`;
- textbook `EAP`, Σ_steps Δ(source) · W · ∂L/∂(target pre-activation);
- `EAP-IG`, which interpolates the task embedding and edge features with α = k/m, k = 1..m.

**Absolute value.** `weight_grad`, `EAP` and `EAP-IG` take the absolute value once, after summing over pairs: `abs_mode='after'`, the default, which is MINAR's convention and the SALSA-CLRS rerun's default (`../salsa_clrs_eap_fix/README.md`). The `<method>-per_sample` variants instead take the absolute value of each pair's score and then sum (`abs_mode='per_sample'`; each data object is a single pair, so this is exact), and are run alongside for comparison. Both are divided by the total node count. `figures/multitask_abs_mode_*` compares the two. Results from before this switch (when per-sample was the unsuffixed default) are in `backup_abs_per_sample_default/`.

On SALSA-CLRS the choice made only a small difference: edge-score Spearman correlation was 0.97–0.98, and mean characterization score changed by −0.006 to +0.023. See `../salsa_clrs_eap_fix/README.md`.

**Zero corruption.** `gap` and `random` change only the tokens, so the one-hot DP-direction features `edge_attr` are the same in the clean and corrupted runs. EAP and EAP-IG multiply by the clean − corrupted activation difference, so they score all 96 `edge_attr` → `message_mlp.lins.0` edges as exactly 0 and rank them near the end of the greedy order. Weight ranks them early. The `zero` corruption zeroes every input: the tokens go to index 0, as in `gap`, and `edge_attr` goes to 0, like SALSA-CLRS's zero corruption of inputs and edge weights. It tests whether that blind spot is why EAP circuits need far more edges than Weight circuits.
- `generate_corrupted_data.py --task all --zero_from_clean` builds the data.
- `run_multitask_all.sh zero` runs Weight, Weight Grad, EAP and EAP-IG. After the absolute-value switch, `run_zero_abs_switch.sh` reran the zero corruption with every method for the three plotted configs.
- Results are in `figures/multitask_corruption_*` and in the "edge_attr" table of `results/multitask_summary.md`.

The loss is the MSE between the clean and corrupted outputs of that task. The corrupted data is `data_{clean,corrupted}/multitask_*.pt` (`generate_corrupted_data.py --task all`; the `random` corruption recomputes all three tables).

`run_multitask_circuits.py` scores once (cached in `scored/`) and computes heap-greedy orders once (cached in `orders/`). It then grows every (task, method) circuit incrementally over the K grid, using `IncrementalCircuit` from `../salsa_clrs_eap_fix`.
- **Evaluation:** val (200 pairs, in distribution) and test (first 100 pairs, out of distribution), using the metrics above.
- **Early stopping:** a task stops being evaluated once every method's circuit reaches agreement ≥ `--stop_agreement` (0.999) on both splits, and a `stop` row records the K. Method-vs-method and task-vs-task Jaccard are still computed at every K.
- **Output:** rows go to `results/multitask_{config}_seed{s}_{corruption}.jsonl`. Reruns resume from them.

```
python verify_multitask.py [--checkpoint ...]            # CPU checks: batching, graph, masks, EAP identities, driver
PY=<python> ./run_multitask_all.sh all                   # sweep -> summary -> seeds 1-2 -> circuits -> cross -> plot
python select_decay_config.py                            # selection after the lr-3e-5 continuation (metrics/)
PY=<python> ./run_decay_circuits.sh                      # lam0.0001_a1_wb: decay seeds 0-2, circuits, cross, plot
PY=<python> ./run_zero_abs_switch.sh                     # zero corruption, every method, the 3 plotted configs
python plot_multitask_circuits.py --configs lam0.0001_a1_wb_decay lam0.0001_a0.5 lam0_wd0   # figures + summary
python fine_k_multitask.py --seed 0; python fine_k_multitask.py --summarize   # fine K grid, val, zero corruption
PY=<python> ./run_ruled_out_circuits.sh                  # 8 ruled-out decayed configs, seed 0: circuits + fine K
python compare_configs_multitask.py                      # methods vs sparsity (results/multitask_ruled_out_methods.md)
python diagnose_blowup_multitask.py                      # OOD blow-up and LCS test gap (results/multitask_blowup.md)
PY=<python> ./run_blowup_circuits.sh                     # circuits on the blown pairs, ablated (7 configs, seed 0)
python blowup_circuits_multitask.py --report             # results/multitask_blowup_circuits.md + figure
python blowup_circuits_multitask.py --config sw_full_seed2 --stages characterize score evaluate contrast single   # single-task SW (also nw_full_seed4, nw_full_seed1, lam0_wd0.003_sel)
python blowup_circuits_multitask.py --config nw_full_seed1 --stages single --ceilings 2 5   # walk under val MSE <= 2x / 5x (any config; 1x run on nw_full_seed4/1)
python blowup_circuits_multitask.py --config nw_full_seed4 --stages single --acc_floor   # walk under val accuracy >= the original's
python blowup_circuits_multitask.py --config nw_full_seed4 --stages single --strict      # walk under val score-cell accuracy >= the original and val MSE <= 1x (also nw_full_seed1, sw_full_seed2)
python plot_blowup_single_edits.py                                    # figures/single_task_blowup_edits_*, metrics/single_task_blowup_edits.json
python blowup_circuits_multitask.py --report_mse                      # -> results/multitask_blowup_single_mse.md
PY=<python> ./run_seeds_circuits.sh                      # more seeds of a config (default lam0.0001_a0_wb, seeds 1-2)
PY=<python> ./run_wd_sweep.sh                            # lambda = 0 weight-decay sweep, seed 0, 150 epochs (negative result)
python summarize_wd_sweep.py [--stage CFG SEED | --reasonable]   # sweep table (results/multitask_wd_sweep.md), staging
PY=<python> ./run_wd_seed0_circuits.sh                   # seed-0 circuits + fine K for the passing weight decays
```

## Configs and choices (multi-task)
This section records every configuration and decision behind the multi-task results, with the numbers that motivated each decision and who made it. Dates are local time (PST). "User" means the decision was the project owner's; "proposed" means it was the assistant's recommendation, accepted by the user. Nothing has been committed.

### Data and evaluation
- **Training:** the 1000 pairs of `data/train_alignments.pt` (47,444 DP cells). Every pair carries the LCS, Smith-Waterman (SW) and Needleman-Wunsch (NW) tables on the same graph.
- **Validation:** the 200 pairs of `data/val_alignments.pt`, sequence lengths 2–10, in distribution.
- **Test:** the first 100 pairs of `data/test_alignments.pt`, lengths 10–30, out of distribution.
- **Scoring data for circuits:** 128 random training pairs (`generate_corrupted_data.py`, seed 0) with three corruptions that keep the graph and step count:
  - `gap`: every token becomes `-` (index 0);
  - `random`: both sequences are resampled uniformly, and all three tables recomputed;
  - `zero`: tokens and the DP-direction features `edge_attr` both set to 0. This was added at the user's request (2026-11-09), because `gap` and `random` leave `edge_attr` unchanged. EAP and EAP-IG then score its 96 edges exactly 0.
- **Metrics:** cell accuracy (|pred − H| < 0.5), MSE, and circuit agreement with the full model. These are defined under "Metrics" above.

### Training
- **Optimizer and steps** (`train_multitask_dpgnn.py`): AdamW, lr 1e-3, 100 epochs, one pair per step (batch size 1, all three tasks), gradient-norm clipping at 1.0, on the CPU with 1 thread. Timing showed 43 ms per pair on the CPU against 80 ms on the GPU.
- **Loss:** the mean over tasks of per-node MSE, plus λ[α·Σ|w| + (1−α)·Σw²]. The penalty covers every `*weight` parameter (encoders, processor and decoders). With `--reg_bias` it covers every parameter, biases included. AdamW weight decay `--weight_decay` is separate.
- **Sparsity:** the fraction of processor weights with |w| < 1e-2 (`sp1e-2` in the logs). The processor-bias fraction is stored as `bias_sparsity_1e-2`.
- **Checkpoints:** `best_model.pt` is the epoch with the lowest mean val MSE, and `final_model.pt` the last epoch. Both, and `history.json`, are rewritten every epoch.
  - Runs from scratch also save `epochs/epoch_XXX.pt` plus the optimizer state (`--epoch_ckpts auto`, user, 2026-11-10 08:47). Only `lam0.0001_a1_wb/seed_2` was trained after this change.
  - `--log_test` adds per-epoch test metrics. `--init_from` continues from a checkpoint with a fresh optimizer.
- **Naming:**
  - `lam{λ}_a{α}` is the weights-only penalty, and `lam0_wd{wd}` the λ = 0 baselines.
  - `lam{λ}_a{α}[_wd{wd}]_wb` has the penalty on weights and biases.
  - `<config>_decay` is a config after the low-learning-rate phase described below.
  - The folders `_lr/`, `_lr_scratch/` and `_decay/` under `checkpoints/multitask/` hold the learning-rate experiments and the decay rescoring. Seed 0 only.

### How the configuration was chosen
1. **First sweep** (2026-11-09; rule proposed in the approved plan). Seed 0 and 11 configs: λ ∈ {1e-6, 1e-5, 1e-4, 1e-3} × α ∈ {0.5, 1}, plus `lam0.0001_a0`, `lam0_wd0` and `lam0_wd0.01`.
   - The rule: take the sparsest config within 0.5 points of the best λ = 0 baseline's val accuracy on every task, with mean test accuracy at least the baseline's.
   - It chose `lam0.0001_a0.5`: sparsity 0.811, mean test 0.729 against the baseline `lam0_wd0`'s 0.713 (`metrics/multitask_sweep_seed0.json`).
   - `lam0.0001_a1` was sparser (0.870) but failed on test (0.705).
2. **Penalty on weights and biases** (user, 2026-11-10 00:02: "train the multitask model with the penalty applied to both weights and biases", scanning L1, L2 and AdamW weight decay outward from the current config). `sweep_multitask_bias.py`:
   - It is an outward search on seed 0 over λ ∈ {1e-6 … 3e-3} × α ∈ {0, .25, .5, .75, 1} × wd ∈ {0, 1e-3, 1e-2, 1e-1}, starting at (1e-4, 0.5, 0), with the same rule.
   - J = (passes, sparsity if passing, else mean test accuracy). A direction stops at the first config no better than its parent.
   - 17 configs finished and 8 passed. The leader was `lam0.0001_a1_wb`: sparsity 0.869, mean test 0.806 (`metrics/multitask_sweep_wb_seed0.json`).
   - The search was stopped (user, 08:28) before its final step, together with 3 unfinished seed-0 runs and a speculative seed-2 run of `lam0.0001_a1_wb` at about epoch 15.
3. **Smoothed-rule check** (user request, 2026-11-10 07:47; `analysis/smooth_rule.py`, report in `analysis/smooth_rule.txt`).
   - When val accuracy is averaged over the last 10 epochs, only `lam0.0001_a0.25_wd0.001_wb` passes. `lam0.0001_a1_wb` misses on NW by 1.2 points.
   - Test accuracy was saved only at the best and final checkpoints, and they disagree widely (`lam0.0001_a1_wb`: 0.806 against 0.587).
   - Conclusion: at lr 1e-3 the epoch-to-epoch noise makes the single-epoch rule close to a coin flip.
4. **Learning-rate test** (user, 08:00: "Try decreasing the learning rate to see if that helps reduce the epoch-to-epoch noise").
   - **Continuations:** `lam0.0001_a1_wb`, `lam0.0001_a0.25_wd0.001_wb` and `lam0_wd0` were each continued from their 100-epoch `final_model.pt` at lr 1e-3, 3e-4, 1e-4 and 3e-5 (`checkpoints/multitask/_lr/`). These 12 runs were paused after 11 epochs, and killed on 2026-11-10 at 11:53 because none could beat the chosen config (user, 11:51). Their files are kept.
   - **Result for `lam0.0001_a1_wb`** (epochs 2–10, `analysis/lr_noise.py`, `figures/multitask_lr_noise.png`):

     | lr | val acc LCS / SW / NW, mean (sd) | test acc LCS / SW / NW, mean (sd) |
     |---|---|---|
     | 1e-3 | 99.7 (0.3) / 95.7 (2.0) / 93.2 (4.7) | 70.4 (10.6) / 64.1 (10.2) / 49.5 (13.7) |
     | 3e-5 | 99.99 (0.00) / 99.8 (0.03) / 99.9 (0.01) | 99.5 (0.2) / 91.6 (1.3) / 92.5 (1.3) |

     The other two configs behave the same way.
   - **From scratch** (`_lr_scratch/`, `logs/multitask/lr/scratch_*.log`): 10 epochs at a lower rate is much slower. The best mean val MSE within the first 10 epochs is 0.214 at 1e-3, against 0.511 (3e-4), 1.218 (1e-4) and 2.841 (3e-5).
   - **Decision (proposed):** keep lr 1e-3 for training and add a short final phase of 10 epochs at 3e-5. It is run as a continuation from `final_model.pt` (`--init_from`, fresh optimizer). The `--decay_epochs` / `--decay_lr` options do the same within one run, but were not used for any reported model.
5. **Decay rescoring** (user, 08:37: "Do the step decay rescore"; `analysis/decay_launch.py`). The 17 search configs and both baselines were each continued for 10 epochs at 3e-5 (`checkpoints/multitask/_decay/<cfg>/seed_0/`).
   - Every model improves a lot. The baseline reaches val 1.000 / 0.9998 / 1.000 and test 0.986 / 0.961 / 0.838.
   - Sparsity rises for every config (0.60–0.94).
   - Val accuracy stops separating the configs: the worst task of every config is at ≥ 0.992.
6. **Final selection** (`select_decay_config.py` → `metrics/multitask_decay_selection_seed0.json`, which reproduces both earlier rescoring files exactly). Baseline `lam0_wd0`: val MSE 1.97e-4 / 2.03e-3 / 1.75e-3, mean test accuracy 0.9285, test MSE 0.027 / 0.099 / 0.63.

   | rule (all require mean test acc ≥ baseline) | who | passing (best epoch) | winner, best epoch | winner, mean of last 5 epochs |
   |---|---|---|---|---|
   | val acc within 0.5 points | first rule | 12 / 17 | `lam0.0001_a0.75_wb` | `lam0.0001_a0.75_wb` |
   | val MSE ≤ baseline + 1e-3 | user, 09:15 | 5 / 17 | `lam0.0001_a0.75_wb` | `lam0.0001_a0.75_wb` |
   | val MSE ≤ 5× baseline | user, 09:21 | 12 / 17 | `lam0.0001_a0.75_wb` | `lam0.0001_a0.75_wb` |
   | 5× plus test MSE ≤ 10× baseline | proposed, 09:21 | 5 / 17 | `lam0.0001_a1_wd0.001_wb` | **`lam0.0001_a1_wb`** |
   | 5× plus test MSE ≤ baseline | – | 3 / 17 | **`lam0.0001_a1_wb`** | **`lam0.0001_a1_wb`** |

   - **Why a test-MSE cap.** The sparsest config, `lam0.0001_a0.75_wb` (0.888), gets 97% and 90% of LCS and SW test cells right, but its outputs blow up on some long sequences (test MSE 8.3e5 and 5.3e8). Accuracy and val MSE don't see this.
   - **The top configs are within 0.007 in sparsity:** `lam0.0001_a1_wd0.001_wb` 0.883, `lam0.0001_a1_wb` 0.881. The first passes the test-accuracy part by only 0.0001 (0.9286 against 0.9285).
   - **The choice:** the user chose `lam0.0001_a1_wb` (2026-11-10 09:23: "Do the decay phase and circuits for `lam0.0001_a1_wb`").
   - **How the cap was applied:** in the conversation it was applied by hand. The winners stated there match the 10× cap, but the cap values quoted alongside them (0.027 / 0.099 / 0.63) were the 1× values. Both are recorded above, and `lam0.0001_a1_wb` wins three of the four (cap, reading) combinations.

### The chosen model, `lam0.0001_a1_wb_decay`
`run_decay_circuits.sh` (2026-11-10 09:24–12:55) does the following:
- **Seed 0:** copies its decay continuation from `_decay/`.
- **Seed 1:** runs the same 10 epochs at 3e-5.
- **Seed 2:** retrains from scratch for 100 epochs, because its search run had been killed, then runs the same continuation.

The circuits use each continuation's best epoch by mean val MSE. Values are from each run's `history.json`, at its best epoch:

| seed | before the decay: best epoch, sparsity, val acc LCS / SW / NW | after: best epoch, sparsity | val acc | test acc | test MSE |
|---|---|---|---|---|---|
| 0 | 98, 0.869, .9995 / .9871 / .9833 | 8, 0.881 | .9999 / .9981 / .9993 | .996 / .936 / .935 | .008 / .066 / .099 |
| 1 | 89, 0.849, .9996 / .9734 / .9731 | 9, 0.895 | .9998 / .9991 / .9997 | .977 / .923 / .967 | .031 / .098 / .048 |
| 2 | 83, 0.874, .9991 / .9873 / .9779 | 8, 0.903 | 1.000 / 1.000 / .9998 | .922 / .943 / .935 | .074 / .166 / .158 |

- The selection rule was applied to seed 0 only. All three seeds pass the 5× val-MSE rule, the 10× test-MSE cap and the test-accuracy part.
- Seeds 1 and 2 would fail a 1× cap: seed 1 on LCS (0.031 against 0.027), and seed 2 on LCS and SW.
- **Comparison configs:** `lam0.0001_a0.5` (the first sweep's choice) and `lam0_wd0` (the baseline) are plotted alongside, but they were not given the decay phase. The comparison is therefore not like-for-like. Decaying them was offered but not requested.

### Circuits
- **Scores:**
  - `weight` (|w|);
  - `weight_grad`;
  - textbook `EAP`;
  - `EAP-IG`, with 20 steps.
- **Absolute value:**
  - Per sample was made the default on 2026-11-09 (user).
  - The default was switched back to taking it once after summing over pairs on 2026-11-10 (user: "In timing, overall abs was generally the fastest … can you change that overall abs back to the default?").
  - Per-sample scores are kept as `<method>-per_sample`. `switch_abs_default.py` renamed the stored scores, orders and results without rescoring; the previous files are in `backup_abs_per_sample_default/`.
- **Circuits:** heap-greedy circuits over the 12,384 processor edges.
  - K grid: 25 … 12384.
  - Evaluation: val 200 pairs and test 100 pairs.
  - A task stops once every method's circuit reaches agreement ≥ 0.999 on both splits.
  - After the switch, the zero-corruption runs gained the new default methods. Their stop points were decided again over all 7 methods (`run_zero_abs_switch.sh`).
- **Findings on the chosen model** (zero corruption unless stated; `results/multitask_summary.md`):
  - **Weight:** its circuits reach val agreement ≥ 0.9 with 1000–1500 edges on every seed and task.
  - **Under gap and random corruption,** the 96 `edge_attr` edges score exactly 0 for EAP and EAP-IG and are added last. Their circuits then stay at 0.54–0.61 val agreement on SW and 0.16–0.35 on NW until the full graph.
  - **On seed 2,** EAP and Weight Grad stay at 0.40 (LCS) and 0.48 (SW). The cause is a single gating edge, `edge_attr.0 → message unit 16` (weight −0.745), which switches that unit off on 30% of messages.
    - Both methods score it exactly 0: the gradient is zero where the input change is nonzero, and vice versa.
    - Adding it to the EAP circuit restores agreement from 0.40 / 0.14 to 1.00 / 1.00 (val / test). Removing it from the Weight circuit drops 1.00 / 1.00 to 0.40 / 0.14.
    - EAP-IG catches it.
  - **On LCS seeds 0 and 1,** the gradient methods reach full val agreement, but test agreement stays at 0.85 and 0.68–0.69 up to K = 10000, while Weight reaches 1.00. The cause is a single gating edge per seed, which only matters out of distribution (see "Ruled-out configs" below).
- **Fine K grid** (`fine_k_multitask.py`; `results/multitask_fineK_lam0.0001_a1_wb_decay_zero.md`, `figures/multitask_fineK_lam0.0001_a1_wb_decay_zero_val`).
  - The coarse grid could only separate methods by one grid step, so the chosen model's zero-corruption circuits were re-evaluated on val only, at K = 250 … 3000 in steps of 50. The methods are Weight, Weight Grad, EAP and EAP-IG, all with the absolute value taken after summing.
  - The rows shared with the main runs match them exactly.
  - Smallest circuit with val agreement ≥ 0.9 (edges; seeds 0 / 1 / 2):

    | task | Weight | EAP-IG | EAP | Weight Grad |
    |---|---|---|---|---|
    | LCS | 1150 / 800 / 800 | **750** / 893 / **599** | 1650 / **745** / – | 1900 / 1700 / – |
    | SW | 1150 / 1000 / 850 | 1200 / 1050 / 1250 | 1450 / 1200 / – | 2650 / 2650 / – |
    | NW | 1350 / 1000 / 1050 | 1400 / 1600 / **1000** | 1350 / 1300 / 1400 | 2931 / 2649 / 2700 |

  - **EAP-IG and Weight are roughly on par.** EAP-IG is smaller in 3 of the 9 (seed, task) cells and larger in 6. Its circuits are 1.07× Weight's size on average.
  - **Weight is smallest on SW for every seed.** EAP-IG is smallest on LCS for seeds 0 and 2.
  - **At val agreement ≥ 0.99, Weight leads more clearly:** EAP-IG is smaller in 2 cells and larger in 7.
  - **EAP and Weight Grad:** EAP is 1.21× Weight's size and Weight Grad 2.30×. Each never reaches 0.9 in 2 cells, the seed-2 LCS and SW cases.
  - **Agreement is not monotonic in K.** For example, EAP-IG on LCS seed 1 drops back below 0.9 after first reaching it.

### Ruled-out configs: circuits and the OOD blow-up
Requested by the user on 2026-11-10 (about 20:30): circuit analysis of the configs ruled out earlier. It asks two questions: do EAP-IG and the other gradient methods beat Weight on less sparse models, and do circuits show why some models blow up out of distribution?

The user chose a subset of 8 configs, seed 0 only, because only seed 0 has the lr-3e-5 decay phase. All results use zero corruption and the methods Weight, Weight Grad, EAP and EAP-IG, with the absolute value taken after summing.

**Configs.** The decayed checkpoints from step 5 above, copied to `checkpoints/multitask/<cfg>_decay/seed_0/`. Each column is listed LCS / SW / NW:

| config | sparsity | val MSE | test acc | test MSE | role |
|---|---|---|---|---|---|
| `lam0_wd0` | 0.12 | 2.0e-4 / 2.0e-3 / 1.7e-3 | .986 / .961 / .838 | .027 / .099 / .63 | dense baseline |
| `lam0.0001_a0_wb` | 0.60 | 2.4e-4 / 3.7e-3 / 2.3e-3 | .982 / .965 / .965 | .026 / .038 / .039 | clean |
| `lam3e-05_a0.25_wb` | 0.63 | 2.9e-4 / 1.7e-3 / 1.9e-3 | .990 / .951 / .961 | .012 / .25 / **1.5e4** | blow-up, NW |
| `lam3e-05_a0.5_wb` | 0.68 | 2.6e-4 / 3.0e-3 / 2.2e-3 | .975 / .940 / .970 | **235** / .065 / .046 | blow-up, LCS |
| `lam3e-05_a1_wb` | 0.77 | 2.0e-4 / 5.7e-3 / 4.0e-3 | .995 / .936 / .930 | .008 / .072 / .10 | clean |
| `lam0.0001_a0.5_wb` | 0.84 | 5.4e-4 / 3.9e-3 / 2.5e-3 | .915 / .939 / .979 | .20 / .10 / **1.6e4** | blow-up, NW |
| `lam0.0001_a0.75_wb` | 0.89 | 6.7e-4 / 1.1e-3 / 1.9e-3 | .974 / .903 / .985 | **8.3e5 / 5.3e8** / .028 | blow-up, LCS and SW |
| `lam0.0003_a1_wb` | 0.94 | 9.3e-4 / 1.3e-2 / 7.9e-3 | .986 / .864 / .911 | .016 / .16 / .15 | sparsest, clean |

The chosen model (`lam0.0001_a1_wb_decay`, seed 0, sparsity 0.88) is included from its existing runs. Every config gets at least 99.6% of val cells right on every task. Neither val accuracy nor val MSE predicts the blow-up: `lam0.0001_a0.75_wb` has the lowest SW val MSE of all nine models.

**Pipeline.**
- `run_ruled_out_circuits.sh` runs `run_multitask_circuits.py` (val and test, standard K grid) for each config.
- It then runs `fine_k_multitask.py --grid wide` (val only): K = 250…2000 in steps of 50, …5000 in steps of 100, and …12384 in steps of 250.
- At every shared K (70–154 rows per config), the fine-K rows equal the main rows exactly.
- `compare_configs_multitask.py` and `diagnose_blowup_multitask.py` produce the results. Their numbers are in `metrics/multitask_blowup_seed0.json`.

**Methods against sparsity** (`results/multitask_ruled_out_methods.md`, `figures/multitask_ruled_out_methods`):
- **Sparsity sets circuit size.** At val agreement ≥ 0.9, the dense baseline needs 4,795–12,250 edges, depending on task and method. The sparsest config needs 400–1,600.
- **The gradient methods do not generally beat Weight on less sparse models.** The geometric-mean size ratio of EAP-IG to Weight, at val agreement ≥ 0.9, is:
  - 0.91 for sparsity below 0.7 (4 configs; EAP-IG smaller in 8 of 12 cells);
  - 1.14 for sparsity 0.7–0.85 (2 configs; smaller in 1 of 6);
  - 0.96 for sparsity of 0.85 and above (3 configs; smaller in 4 of 9).

  At val agreement ≥ 0.99, the ratios are 1.09, 1.21 and 1.01.
- **The effect is per task, at every sparsity.** At val agreement ≥ 0.9:
  - **LCS:** EAP-IG is smaller in 7 of 9 configs, at 0.60–0.79× Weight's size; on the dense baseline it needs 4,795 edges against 7,000.
  - **SW:** it is larger in 7 of 9, at up to 1.69×; on the dense baseline it needs 12,250 against 7,250.
  - **NW:** it is smaller on the three least sparse configs (0.55–0.81×; 4,991 against 9,000 on the dense baseline) and on `a0.75`, and larger on the other five.
- **EAP** is 1.13–1.23× Weight's size. **Weight Grad** is 1.5–2.4× and never smaller, and it gets relatively worse as sparsity increases.

**The OOD blow-up** (`results/multitask_blowup.md`, `figures/multitask_blowup_{traces,circuits}`).

A test pair counts as blown when its worst cell error exceeds the largest |H| of the task on the test set. Blow-up cases are those where the worst error exceeds 10× that bound. There are five:
- `lam3e-05_a0.25_wb` NW (39 blown pairs);
- `lam3e-05_a0.5_wb` LCS (17);
- `lam0.0001_a0.5_wb` NW (13);
- `lam0.0001_a0.75_wb` LCS (30) and SW (33).

Every blown pair takes at least 33 recurrent steps; training and val take at most 21. The dense baseline has one NW pair just above the bound (error 61), which is not a runaway.
- **What it looks like.** The largest |h| grows geometrically, by up to about 1.7× per step, as a front that moves one cell per step along the DP edges.
  - On `a0.75` it grows from the first steps.
  - On the other models it starts around step 16–38. On `lam3e-05_a0.25_wb` it starts right at step 21, the longest step count seen in training.
  - The worst cell errors, 2e3–4e6, are in cells the DP wavefront reaches late.
- **A weight-only correlate.** At large |h|, biases and inputs are negligible, and max-aggregation acts as a ReLU. The four worst models are the only ones among the 19 decayed configs whose large-|h| step gain is clearly above 1: 1.74, 1.36, 1.13 and 1.09. All the others are at most 1.03.

  The gain is not the mechanism the fixes below act on: removing edges stops the blow-ups without bringing it below 1.
- **The circuits contain the blow-up.** In 4 of the 5 cases, every method's smallest circuit with val agreement ≥ 0.99 still runs away on the blown pairs.

  The exception is `lam3e-05_a0.5_wb` LCS. There the gradient methods' val-faithful circuits stay within or near the bound: worst error 11 for EAP-IG, 17 for Weight Grad and 34 for EAP. Weight's errs by 135. The gradient methods rank the edge that starts the runaway there, `msg0.5 → msg1.25`, at about 12,153 of 12,384.

  Partial circuits are often far more unstable out of distribution than the full model, with errors of 1e8–1e12 at intermediate K. So bisecting the greedy order points at different edges for each method, and it is not used as evidence.
- **Ablation.** Edges are ranked by w · ∂ log(squared error on the blown pairs)/∂w. Two searches were run:
  - **Unconstrained:** removing 1–10 edges removes each blow-up, but the edges are core edges. The lowest val agreement over the three tasks drops to 0.13–0.66, and fixing one `a0.75` task blows up the other.
  - **Constrained to keep val agreement ≥ 0.99 on all three tasks:** this works for the two NW cases.
    - `lam0.0001_a0.5_wb`: one edge, `upd0.21 → upd1.33` (weight −0.063). Val agreement stays ≥ 0.9996 and NW test MSE falls from 1.6e4 to 0.22.
    - `lam3e-05_a0.25_wb`: two edges. Val agreement stays ≥ 0.999 and NW test MSE falls from 1.5e4 to 0.38.

    Both sets are inside every method's val-0.99 circuit. Removing them also lowers test accuracy on the pairs that were not blown: NW 0.979 → 0.875 and 0.961 → 0.729. So these edges are redundant in distribution but take part in how the model extrapolates.

    For `lam3e-05_a0.5_wb` LCS, the constrained search only reduces the worst error (2.0e3 → 104). For `a0.75` it barely helps (LCS 1.0e5 → 6.8e4) or finds nothing (SW).
- **In short:** the circuits locate the blow-up in a few edges inside the in-distribution circuit, not in the edges it leaves out. On the two NW cases those edges can be removed without changing val. The worst model's blow-up is entangled with the computation shared by all three tasks.

**The chosen model's LCS test gap.** The gradient-method circuits plateau at test agreement 0.85 (seed 0) and 0.68–0.70 (seed 1), from K = 3000–6000 up to K = 10000; only the full graph reaches 1.00. Bisecting each order between K = 10000 and the full graph finds one edge per seed, the same for all three methods:
- seed 0: `edge_attr.0 → message unit 6` (weight −1.21; Weight ranks it 52, the gradient methods about 12,215);
- seed 1: `edge_attr.0 → message unit 7` (weight −1.36; Weight ranks it 6, the gradient methods about 12,150).

Removing it from the full model leaves val agreement at 1.000 (seed 1: 0.9987) but drops LCS test agreement to 0.850 and 0.689.

It is a gate. With it, the unit is off on every direction-0 message: 0 of 114,350 on val and 0 of 1,766,237 on test (seed 1: 17 on test). So its gradient there is 0, and every gradient-based score of the gate vanishes. This is the same blind spot as the seed-2 gate above, except that this one matters only out of distribution, so EAP-IG misses it too. Without it, the unit fires on 72% (val) and 88–90% (test) of those messages. On val the extra activity changes no output; on test it does.

**Limits:**
- seed 0 only;
- zero corruption only;
- one greedy order per method;
- "blown" is defined against a fixed bound;
- the ablation searches are greedy over the top 60 edges by attribution, so a fix that preserves val may exist where none was found.

### Diagnosing the blow-ups with circuits on the blown pairs
Requested by the user on 2026-11-11: does EAP-IG beat Weight at diagnosing the blow-ups? The circuits are found **on the blown pairs** and then **ablated from the full model**. A good diagnosis removes the blow-up and leaves the rest of the performance intact.

**Short answer: EAP-IG beats Weight only marginally, and Weight Grad is the method that diagnoses.**
- **Ablating whole circuits:** no method passes, except on a two-pair case. EAP-IG finds edges whose removal stops the blow-up with fewer edges than Weight. But those edges are part of the in-distribution computation, so removing them also destroys val.
- **Ablating single edges of those circuits, in each method's order** (requested next by the user):
  - Weight Grad diagnoses all four NW cases with 1–4 edges, usually at its 2nd–3rd edge.
  - EAP-IG diagnoses only the two-pair case.
  - EAP diagnoses two cases.
  - Weight diagnoses none.
  - No method diagnoses an LCS or SW case.

**Cases.** Seed 0, decayed checkpoints. The configs pass the 5× val-MSE rule and the test-accuracy part, but fail the 10× test-MSE cap (`metrics/multitask_decay_selection_seed0.json`): the 4 blow-up configs above plus `lam0.0001_a0.25_wb`, `lam0.0001_a0.75_wd0.001_wb` and `lam3e-05_a0.75_wb`. The last three were copied from `_decay/` to new `<cfg>_decay/` folders.
- A pair is blown when its worst cell error exceeds the largest |H| of the task on test pairs 0–99, as above.
- The scoring pairs are the blown pairs among test 0–99. Test pairs 100–199, unused until now, supply held-out blown pairs.
- The 8 cases (blown pairs, scoring + held out):
  - `lam3e-05_a0.25_wb` NW: 39 + 34;
  - `lam3e-05_a0.5_wb` LCS: 17 + 11;
  - `lam0.0001_a0.5_wb` NW: 13 + 10;
  - `lam0.0001_a0.75_wb` LCS: 30 + 28, and SW: 33 + 24;
  - `lam0.0001_a0.25_wb` NW: 41 + 31;
  - `lam0.0001_a0.75_wd0.001_wb` LCS: 17 + 19 (worst error 143, not a runaway);
  - `lam3e-05_a0.75_wb` NW: 1 + 1.

**Method** (`blowup_circuits_multitask.py`, `run_blowup_circuits.sh`; results in `results/multitask_blowup_circuits.md`, `results/multitask_blowup_circuits_<cfg>_decay_seed0.jsonl` and `figures/multitask_blowup_circuits_ablation`):
- **Scoring.** Weight Grad, EAP and EAP-IG (20 steps) score edges on the scoring pairs against copies with tokens and `edge_attr` zeroed. The loss and the absolute value after summing are the same as for the in-distribution circuits.
  - Zero-corrupted blown pairs do not run away: their largest output is 0.09–33, against 2e3–4e6 on the clean pairs. So the score is driven by the blow-up.
  - Weight is plain |w|, by the user's choice. It does not depend on data, so its order is the in-distribution one, which was checked to be identical.
- **Ablation.** Each method's pruned greedy circuit is removed from the full model (weights zeroed), at K = 2 … 3000.
  - A row records the blown pairs left (scoring and held out), the val agreement on all three tasks (the processor is shared), and the agreement on the test pairs that are not blown.
  - A method stops once the minimum val agreement falls below 0.5 at two consecutive Ks. "Never" below therefore means not within the evaluated range.
- **Pass mark.** A circuit *diagnoses* a case when no scoring or held-out pair is left blown and val agreement stays ≥ 0.99 on every task.
- **Fallback** (the user's order: blown pairs first, then contrastive). This ran because no case was diagnosed.
  - The score is s_blown / Σ s_blown − s_ID / Σ s_ID, with a signed order, so edges that matter more for the blow-up than in distribution come first.
  - The in-distribution scores are those of the 128 standard training pairs. They were reused for the 4 earlier configs and computed for the 3 new ones.
  - Weight has no contrastive form.

**Results with blown-pair scores.** No method diagnoses any case.
- **Almost nothing is fixed while val holds.** No circuit that keeps val agreement ≥ 0.99 fixes a single blown pair. The one exception is Weight Grad on `lam0.0001_a0.75_wb` SW: 15% of the scoring pairs and 17% of the held-out pairs, with 4 edges.
- **The first edges are already core edges.** Every method's smallest non-empty circuit already pushes the minimum val agreement below 0.99, to 0.08–0.97 with a median of 0.31. The one exception is Weight Grad's 2-edge circuit on `lam0.0001_a0.75_wb` SW.
  - These circuits have 2–15 edges for Weight, EAP and EAP-IG. Weight Grad's pruned circuits stay empty longer: 2–96 edges.
  - Weight's first edges do less damage (0.52–0.88) than EAP-IG's (0.11–0.97).
  - The blow-up disappears at about the same sizes.
- **Where the blow-up is removed** (first circuit that fixes every blown pair):

  | method | cases fixed | size | min val agreement |
  |---|---|---|---|
  | EAP-IG | 7 of 8 | 2–29 edges | 0.11–0.54 |
  | EAP | 7 of 8 | 2–24 edges | 0.11–0.45 |
  | Weight | 4 of 8 | 7–48 edges | 0.09–0.68 |

  So the gradient methods localize the blow-up more tightly than Weight, but not in edges that can be spared.
- **Partly task-specific.** On the NW cases, removing EAP-IG's circuit can leave the other tasks mostly intact on the unblown test pairs, while NW itself collapses:
  - `lam3e-05_a0.25_wb`: LCS / SW / NW agreement .997 / .903 / .041;
  - `lam0.0001_a0.25_wb`: .961 / .990 / .116.

  The blow-up runs through the edges that compute the blown task.

**Results with contrastive scores.** Only `lam3e-05_a0.75_wb` NW, the case with one blown pair in each half, is diagnosed:
- **EAP-IG:** 4 edges, `emb.13 → upd0.26` and `upd0.26 → upd1.{30, 33, 62}`. Val agreement ≥ 0.9941; agreement on the unblown test pairs .983 / .970 / .998.
- **EAP:** 5 edges, val 0.9908.
- **Weight Grad:** fixes both pairs with 3 edges, but val is 0.9885, just under the mark.
- **Weight:** its circuit removes the blow-up at 10 edges, but val is 0.68. The figure also shows its curve is not monotonic.

On the other 7 cases the contrastive circuits remove the blow-up only once val agreement is 0.16–0.63, or not at all. "Not at all" covers every method on `lam0.0001_a0.75_wb` LCS and SW, and EAP on `lam3e-05_a0.25_wb`.

**The earlier val-preserving edges.** Two cases were fixed earlier, without changing val, by the constrained search above. Their edges sit at these positions in each method's greedy order on the blown pairs:

| config | edge | Weight Grad | EAP / EAP-IG | Weight |
|---|---|---|---|---|
| `lam0.0001_a0.5_wb` NW | `upd0.21 → upd1.33` | 3rd | 39th / 40th | 1,317th |
| `lam3e-05_a0.25_wb` NW | `upd0.30 → upd1.10` (one of the two edges) | 2nd | 118th / 121st | 3,304th |

So Weight Grad points at the fixable edge first. But a greedy circuit is grown from the outputs as connected paths, so it also contains core edges, and ablating it as a whole loses val.

**Single-edge ablation within the identified circuits** (user, 2026-11-11: "Try the single-edge ablation, but only pick edges from the identified circuits", then "Wouldn't ablating in the method's order find the edge faster?"). This is `--stages single`, writing `results/multitask_blowup_single_<cfg>_decay_seed0.jsonl`; the table is in `results/multitask_blowup_circuits.md`.
- **The identified circuit** of a (case, ranking, method) is its first circuit that leaves no blown pair, or the largest one evaluated if none does.
- **The walk.** The circuit's edges are taken in the method's own order. Each is ablated on top of the edges kept so far, and kept when val agreement stays ≥ 0.99 on all tasks and the blow-up on the scoring pairs shrinks (fewer blown pairs, then a smaller sum of log worst errors). The walk stops as soon as no scoring pair is blown.
- **Held-out pairs** are not used to choose edges. They confirm the result: in every diagnosed case they are all fixed too.
- **Tried** counts the edges tried before the walk stops, which measures how good the ranking is.
- **Checks:** two of the diagnosed sets were re-evaluated independently and reproduce exactly.

Results, out of the 8 cases:
- **Weight Grad diagnoses 4: every NW case.** With blown-pair scores:

  | config | edges kept (rank in Weight Grad's order) | edges tried | min val agreement |
  |---|---|---|---|
  | `lam3e-05_a0.25_wb` | `upd0.30 → upd1.10` (2) | 2 | 1.0000 |
  | `lam0.0001_a0.5_wb` | `upd0.21 → upd1.33` (3) | 3 | 0.9996 |
  | `lam0.0001_a0.25_wb` | `upd0.30 → upd1.59` (3), `upd0.16 → upd1.11` (19) | 18 | 0.9988 |
  | `lam3e-05_a0.75_wb` | 4 edges | 39 | 1.0000 |

  - The first two are the edges the earlier constrained search found.
  - The contrastive scores diagnose the same four cases with 1–2 edges, each found within 2–3 tries.
- **EAP diagnoses 2, both with contrastive scores:**
  - `lam3e-05_a0.25_wb` NW: 2 edges, `h.10 → upd0.3` and `upd0.30 → upd1.10`, after 12 tries, at val 0.9957;
  - `lam3e-05_a0.75_wb` NW: 1 edge, `upd0.26 → upd1.30`.
- **EAP-IG diagnoses 1:** `lam3e-05_a0.75_wb` NW, with the same edge, `upd0.26 → upd1.30`. That edge is first in its contrastive order, and val stays at 0.9975.
  - Near miss: on `lam3e-05_a0.25_wb` NW, `h.10 → upd0.3` leaves 2 of 39 scoring pairs and 1 of 34 held-out pairs blown, at val 0.9916.
  - With blown-pair scores, every edge of EAP-IG's circuit, ablated alone, drops val below 0.99 in 6 of 8 cases. Its circuits there are 2–29 edges, and they do not contain the edges Weight Grad finds: EAP-IG ranks the two known edges 40th and 121st.
- **Weight diagnoses none.**
  - In 4 cases, ablating any single edge of its circuit drops val below 0.99.
  - Elsewhere it at most reduces the blow-up. The best case is `lam3e-05_a0.5_wb` LCS: 5 edges out of 48 tried leave 9 of 17 scoring pairs and 8 of 11 held-out pairs blown.
- **The LCS and SW cases are diagnosed by no method.** The best partial results:
  - `lam0.0001_a0.75_wd0.001_wb` LCS: Weight Grad's single edge `edge_attr.1 → msg0.25` leaves 8/17 + 14/19, and EAP-IG's contrastive edge leaves 10/17 + 9/19.
  - `lam0.0001_a0.75_wb` LCS: at least 19 of 30 scoring pairs stay blown.
  - `lam0.0001_a0.75_wb` SW: at least 26 of 33 scoring pairs stay blown.

  This fits the earlier finding that `a0.75`'s blow-up is entangled with the computation the three tasks share.
- **The edges are spare in distribution but not out of it.** In Weight Grad's diagnosed sets, val agreement stays ≥ 0.9988. But agreement on the blown task's unblown test pairs falls to 0.87–0.95. On `lam0.0001_a0.5_wb` and `lam0.0001_a0.25_wb`, SW also falls, to 0.83–0.85. EAP-IG's one-edge fix keeps .984 / .977 / 1.000. These edges carry part of how the model extrapolates, as the earlier ablation found.

**A dense model: `lam0_wd0.003_sel`** (user, 2026-11-11: "Try the blow-up diagnosis on this model").
- **The model.** λ = 0, AdamW weight decay 3e-3, the staged seed-0 checkpoint of the weight-decay sweep at epoch 133, with no lr-3e-5 phase. Its sparsity is 0.17.
- **Why this one.** It is the model where EAP-IG beats Weight most clearly in distribution: at val agreement ≥ 0.9, EAP-IG's circuits are 0.66× Weight's size and smallest on every task.
- **The blow-up is mild.** It has 11 + 2 blown NW pairs, with a worst error of 322 against the bound of 60, below the 10× runaway level.
- **Code changes.** The script gained `--config lam0_wd0.003_sel`, which uses the checkpoint as is. The reference test MSE comes from its `selection.json` and reproduces exactly.

Results:
- **Ablating whole circuits fails, worse than on the sparse models.** The first circuit that removes every blown pair has 26 edges (Weight Grad), 47 (EAP-IG) and 49 (EAP), and min val agreement there is 0.003–0.08. Weight's never removes them before evaluation stops. The contrastive circuits do no better: 9–37 edges, val 0.009–0.30.
- **Ablating single edges, no method diagnoses this case.**
  - Weight Grad comes closest, with the same two edges under both rankings: `upd0.21 → upd1.15` and `upd0.21 → upd1.33`. It finds them within its circuit's first 23 edges (blown-pair scores) or first 19 (contrastive). They leave 4 of 11 scoring pairs blown, fix both held-out pairs, and keep val agreement at 1.0000. Agreement on NW's unblown test pairs falls to 0.818.
  - Every edge of EAP's and EAP-IG's circuits (9–49 edges), ablated alone, drops val below 0.99.
  - Weight keeps one edge, which fixes nothing.
- **So the in-distribution advantage of EAP-IG on this dense model does not carry over to diagnosing its blow-up.** As on the sparse models, Weight Grad is the only method that points at spareable edges.
- **The same edge appears in two models.** `upd0.21 → upd1.33` is also the edge that fixes `lam0.0001_a0.5_wb`. And `upd0.30` is the source unit of the fix on both `lam3e-05_a0.25_wb` and `lam0.0001_a0.25_wb`.
  - Every seed-0 run starts from the same initialization (`torch.manual_seed(seed)` before the model is built). The extrapolation path may therefore come from the initialization and survive the different penalties.
  - This was not tested further. Other seeds would show whether it holds.

**Editing by a constrained fine-tune: a negative pilot** (user, 2026-11-11: "Try the constrained fine-tune"; `edit_blowup_multitask.py`).
- **The setup.** Only a located weight set is trained, everything else frozen.
  - The fit term pulls the blown scoring pairs toward their DP tables, as Huber per cell or log(1 + pair MSE).
  - The keep term holds the original outputs on 128 training pairs and the unblown test pairs 0–99, for all tasks.
- **The test case** was `lam0.0001_a0.5_wb` NW, the case that zeroing one edge fixes. The weight sets were that edge alone and the top 32 edges by Weight Grad.
- **The result.** At lr 1e-4 to 1e-3 and keep weights 1e2 to 1e4, no run fixed it within 40 steps. Agreement on the anchors fell to 0.26–0.92, and with the Huber loss the worst error grew to about 2e5.
  - Even on the single edge whose zeroing fixes everything, gradient descent moved the weight away from 0, from −0.063 to −0.072.
  - The fix is non-local: the model has to leave the runaway regime, and the gradient through the expanding recurrence does not point there.
  - The long out-of-distribution anchors are hypersensitive: a 0.009 change in one weight already cost 8% agreement.
- **Status.** The 54-run sweep was not launched, and no result files were written. A gradient-free search over a down-scaling of the located weights is the more promising edit, since zeroing one works.

**Single-task models: SW vs NW** (user, 2026-11-11: "the original (dense) single-task SW models also showed a blow-up on one seed. Can the gradient-based methods fix the blowup there?", then "Can you also try the NW model blow up? In case there is something specific to SW vs. NW").
- **The models.** These are the original single-task DPGNNs, trained without any penalty and with full DP-table supervision. The SW ones are in `checkpoints/full/`. The NW ones were copied from `watermelon/checkpoints/dpgnn/nw` to a new folder, `checkpoints/full_nw/`.
- **The blow-up seeds.**
  - SW: one seed of five blows up, seed 2. Its val accuracy is 0.977 and its test MSE 1.6e5.
  - NW: two seeds blow up, seeds 4 (test MSE 3.0e5) and 1 (159). The NW models are weaker in distribution, with val cell accuracy 0.78–0.93 (0.783 and 0.821 for these two).
- **Pipeline changes.** `blowup_circuits_multitask.py` runs them through a thin adapter, `SingleTaskDPGNN`, as configs `sw_full_seed2`, `nw_full_seed4` and `nw_full_seed1`.
  - The adapter's outputs equal the original model's, and its graph has the same 12,384 processor edges. The decoder sits outside the graph, as in the multitask model.
  - Val agreement is on the model's single task.
  - SW seed 2's test MSE reproduces the pilot's `metrics/full_seed2_gap.json`; the NW models have no recorded reference.
- **Removing whole circuits fails for every method on all three models.** The first circuit that clears every blown pair leaves val agreement at 0.09–0.59.
- **Single-edge walk** (edges kept while val agreement stays ≥ 0.99; blown left as scoring + held out):

| model | blown pairs | best walks | fixed? |
|---|---|---|---|
| SW seed 2 | 29 + 31, worst error 5.1e4 | contrastive EAP-IG, 3 edges: 16 + 16 left. Weight, 3 edges: 23 + 25. Weight Grad, 2 edges: 26 + 30. EAP / EAP-IG blown-pair: 28 + 30 | **no** |
| NW seed 1 | 20 + 15, worst 1.4e3 | **contrastive EAP, 2 edges** (`upd0.14 → upd1.30`, `upd0.2 → upd1.19`), val 0.9986. **Contrastive EAP-IG, 3 edges**, val 0.9926. **Weight, 9 edges**, val 0.9937. The other four walks leave 1–2 scoring pairs | **yes** (3 of 7 walks) |
| NW seed 4 | 38 + 25, worst 6.7e4 | **contrastive EAP, 10 edges**, val 0.9916. Contrastive Weight Grad, 32 edges: 1 + 0 left. Contrastive EAP-IG, 12 edges: 3 + 0. Weight Grad blown-pair, 2 edges: 10 + 8. Weight, 15 edges: 20 + 14 | **yes** (1 of 7) |

- **NW blow-ups are fixable; SW blow-ups are not.** This holds in both training setups: all four multitask NW cases and both single-task NW models are fixable, while no SW case is, multitask or single-task.
  - The best SW result still leaves about half the blown pairs.
  - Even NW seed 4, a runaway as strong as SW seed 2's, is fixed down to 0–3 pairs by three of the walks.
  - The difference is in the task, not the attribution method. An untested guess: SW's local-alignment max(0, ·) gives the runaway more paths to feed back through than NW's global recurrence does.
- **Which method fixes which model varies.**
  - Weight Grad, which fixed every multitask NW case, does not fix the single-task models. Its best single-task result is 1 + 0 pairs left on NW seed 4, with 32 edges.
  - Contrastive EAP is the only walk that fixes both NW models. Contrastive EAP-IG fixes NW seed 1.
  - Weight fixes NW seed 1 with 9 edges.
- **The fixes cost accuracy on normal long pairs.** On the test pairs that were not blown, agreement with the original model falls to 0.82–0.90 for the fixed NW models, close to the multitask fixes.
- **The edges are mostly write-back edges** `upd0.i → upd1.j`, as in the multitask models.

**A val MSE ceiling instead of the agreement floor** (user, 2026-11-11: "Try an MSE ceiling"; `--stages single --ceilings 2 5`, report `results/multitask_blowup_single_mse.md`).
- **The rule.** The walk keeps an edge when val MSE against the ground truth stays ≤ c × the original checkpoint's val MSE on every task (c = 2, 5), instead of agreement ≥ 0.99. A set fixes the case when no scoring or held-out pair is left blown and the same ceiling holds. Everything else is unchanged.
- **The two constraints do not nest.** On the multitask models, some fixes that passed the agreement floor have val MSE up to 20× the original's. On the single-task NW models, whose val MSE is high (0.19–0.27, cell accuracy 0.78–0.82), a 2× ceiling lets val agreement fall to 0.5.
- **Multitask: the same answer.** Under 5×, the same 4 NW cases are fixed as under the agreement floor, mostly by Weight Grad with the same edges (MSE ratio 2.2–3.6).
  - Contrastive EAP now fixes `lam3e-05_a0.25_wb` with the single Weight Grad edge `upd0.30 → upd1.10`.
  - Contrastive EAP and EAP-IG no longer fix `lam3e-05_a0.75_wb`: their agreement-floor fix had an MSE ratio of 6.8.
  - Under 2×, only `lam3e-05_a0.25_wb` is fixed: Weight Grad with 2 edges (`upd0.30 → upd1.11`, `upd0.30 → upd1.24`), ratio 2.00, unblown test agreement 0.984 (0.910 for the 1-edge fix).
  - No ceiling fixes LCS, SW or the dense `lam0_wd0.003_sel`.
- **Single-task SW seed 2: still not fixed.** The best is contrastive EAP-IG under 5×: 2 + 8 left, at val agreement 0.876.
- **Single-task NW: almost every walk "fixes" both models, but most fixes are damaging.** Under 2×, 6 of 7 walks fix seed 4 and 6 of 7 fix seed 1. Most do it by breaking the computation within the ceiling: on seed 4, five of the six drop val accuracy from 0.783 to 0.60–0.64 and agreement on unblown test pairs to 0.14–0.20 (the sixth, contrastive Weight Grad with 18 edges, keeps val accuracy 0.752 and unblown agreement 0.62). The MSE ceiling is lax for a model whose val MSE is already high.
- **One edit improves the model.** On NW seed 1, Weight Grad (blown-pair scores, 2×) ablates 2 edges, `upd0.2 → upd1.50` and `upd0.2 → upd1.13`. It clears every blown pair and lowers val MSE from 0.192 to 0.064 (val accuracy 0.821 → 0.943). On the unblown test pairs, accuracy rises from 0.449 to 0.540 and MSE falls from 7.8 to 1.6. Its agreement with the original model is only 0.91 because it changes the outputs for the better. The agreement floor rejects such an edit by construction.
- **Verdict.** For a model editor, MSE to the ground truth relative to the original is a weaker guard than agreement when the original is inaccurate, and a better one when the edit can improve the model. Agreement ≥ 0.99 stays the conservative criterion. The improving NW seed 1 edit is the case an accuracy-based criterion (val accuracy ≥ the original's) would find.

**An accuracy floor on the NW single-task models** (user, 2026-11-11: "Try the stricter rule, focused on the NW single-task"; `--stages single --acc_floor`, rows in `results/multitask_blowup_single_accge_<cfg>_seed0.jsonl`, also in `results/multitask_blowup_single_mse.md`).
- **The rule.** Keep an edge when val cell accuracy against the ground truth stays ≥ the original checkpoint's (0.783 for seed 4, 0.821 for seed 1) and the scoring blow-up shrinks. A set fixes the case when no scoring or held-out pair is left blown and the floor holds.
- **Results** (original: seed 4 val acc 0.783, unblown test acc 0.423, unblown test MSE 11.7; seed 1: 0.821, 0.449, 7.8):

| model | walk | edges | blown left | val acc | val agr. | unblown test acc | unblown test MSE |
|---|---|---|---|---|---|---|---|
| NW seed 1 | **contrastive EAP** | 2 (`upd0.2 → upd1.13`, `upd0.31 → upd1.14`) | **0 + 0** | 0.954 | 0.818 | 0.595 | 0.76 |
| NW seed 1 | **Weight Grad, blown-pair** | 2 (`upd0.2 → upd1.50`, `upd0.2 → upd1.13`) | **0 + 0** | 0.943 | 0.910 | 0.540 | 1.64 |
| NW seed 1 | **EAP, blown-pair** | 2 (`upd0.31 → upd1.14`, `upd0.14 → upd1.30`) | **0 + 0** | 0.880 | 0.942 | 0.484 | 2.72 |
| NW seed 1 | contrastive EAP-IG | 3 | 0 + 1 | 0.822 | 1.000 | 0.428 | 7.27 |
| NW seed 1 | EAP-IG, blown-pair | 2 | 11 + 9 | 0.962 | 0.883 | 0.550 | 1.95 |
| NW seed 4 | **contrastive EAP** | 8 | **0 + 0** | 0.789 | 0.881 | 0.363 | 9.66 |
| NW seed 4 | **contrastive EAP-IG** | 5 | **0 + 0** | 0.791 | 0.884 | 0.319 | 10.46 |
| NW seed 4 | Weight Grad / EAP, blown-pair | 3 / 2 | 1 + 0 | 0.83 / 0.82 | 0.74 | 0.45 / 0.44 | 7.3 |
| NW seed 4 | contrastive Weight Grad | 29 | 1 + 0 | 0.783 | 0.979 | 0.399 | 15.75 |

- **NW seed 1: three 2-edge edits fix the blow-up and make the model better.** They clear every blown pair, raise val accuracy by 6–13 points, and raise accuracy on the unblown long test pairs (0.449 → 0.48–0.60) while cutting their MSE 3–10×. All three remove write-back edges out of `upd0.2`, `upd0.31` or `upd0.14`. They change the outputs a lot (agreement 0.82–0.94), so the 0.99 agreement floor rejected them.
- **NW seed 4: fixed, but not improved.** Contrastive EAP and EAP-IG both clear every blown pair while keeping val accuracy (0.789 / 0.791 vs 0.783), with 8 and 5 edges, nearly all into or out of `upd0.12` and `upd0.8`. EAP-IG now succeeds where the agreement-floor walk failed, so the earlier EAP vs EAP-IG gap was path dependence. The cost is accuracy on the unblown long test pairs, which falls from 0.423 to 0.32–0.36 (their MSE falls from 11.7 to 9.7–10.5). The blown-pair Weight Grad and EAP walks raise val accuracy to 0.82–0.83 and cut unblown test MSE to 7.3, but leave 1 scoring pair blown.
- **Why the original can be improved.** These NW models are inaccurate in distribution (val acc 0.78–0.82), so the edges that drive the blow-up evidently also add a systematic error. Removing them helps everywhere on seed 1. Selection used only val and the scoring blown pairs, so the held-out blown pairs and the unblown test pairs are an independent check.
- **A strict 1× MSE ceiling** (user, 2026-11-11: "Would a strict MSE ceiling of 1x be able to do this?"; `--ceilings 1`, rows in `results/multitask_blowup_single_mse1x_<cfg>_seed0.jsonl`):
  - **NW seed 1: yes.** It finds the same three improving 2-edge edits, with identical edge sets. It also fixes the case with contrastive EAP-IG: 8 edges, val acc 0.882, unblown test MSE 3.47, but unblown test accuracy 0.439, just under the original's 0.449.
  - **NW seed 4: it fixes the case but loses accuracy.** Contrastive EAP (4 edges) and EAP-IG (5 edges) clear every blown pair with val MSE 0.24 / 0.23 (original 0.266). Val accuracy, however, falls to 0.742 / 0.765 (original 0.783), and unblown test accuracy to 0.26 / 0.29, below the accuracy floor's 0.36 / 0.32.
  - **MSE and accuracy disagree.** An edit can shrink the large errors (lower MSE) while pushing more cells past the 0.5 threshold (lower accuracy). The accuracy floor is the stricter guard of the two on seed 4, and both find the same edits on seed 1.
- **The strict rule: score-cell accuracy and a 1× MSE ceiling** (user, 2026-11-11: "Confirm the strict test"; `--stages single --strict`, rows in `results/multitask_blowup_single_strict_<cfg>_seed0.jsonl`).
  - **Why the score cell.** The DP targets are integers, so a cell within 0.5 of its target rounds to the exact value. The score cell is what users of the algorithm consume: the last cell for NW, the table maximum for SW. The rule keeps an edge when the fraction of val pairs whose alignment score rounds correctly stays ≥ the original's and val MSE stays ≤ the original's. Original val score-cell accuracy: 0.790 (seed 4), 0.805 (seed 1). Original unblown-test score-cell accuracy: 0.212 and 0.285.
  - **NW seed 1: confirmed.** The three 2-edge edits pass, with identical edge sets. Val score-cell accuracy rises to 0.845–0.905, and unblown-test score-cell accuracy to 0.297–0.327. A fourth edit also passes: contrastive EAP-IG with 4 edges (`upd0.17 → upd1.7`, `upd0.17 → upd1.47`, `upd0.17 → upd1.61`, `upd0.2 → upd1.13`). It reaches val score-cell accuracy 0.825, cell accuracy 0.885, unblown test accuracy 0.478 and MSE 3.52, so it too improves on every measure.
  - **NW seed 4: no edit passes.** The accuracy-floor fixes, re-evaluated, lower val score-cell accuracy from 0.790 to 0.70 for both. Unblown-test score-cell accuracy goes to 0.24 for contrastive EAP and 0.05 for contrastive EAP-IG. The 1× ceiling fixes lower it to 0.59–0.64 and 0.07–0.08. Those edits clear the blow-up by corrupting the final score. The closest strict result is blown-pair EAP / EAP-IG with 2 edges (`upd0.12 → upd1.8`, `h.13 → upd0.12`). It leaves 1/38 scoring pairs blown (0/25 held out) and improves everything else: val score-cell accuracy 0.815, cell accuracy 0.847, MSE 0.156, unblown-test score-cell accuracy 0.292, cell accuracy 0.467, MSE 7.37. Along the Weight Grad walk, the single edge `h.13 → upd0.12` halves val MSE (0.266 → 0.133) and leaves 6/38 scoring pairs blown.
  - **SW seed 2: not fixed, but the edits help on long pairs** (user, 2026-11-11, strict run for the figures). Original: val score-cell acc 0.950, val cell acc 0.977. On the unblown test pairs: score-cell accuracy 0.107, cell accuracy 0.675, MSE 5.52. Every walk keeps 2–10 edges and leaves 15–24 of 29 scoring pairs blown; the 15 is contrastive EAP-IG.
    - Blown-pair EAP and EAP-IG find the same 2 edges, `h.54 → upd0.28` and `upd0.8 → upd1.33`. They leave 20 + 26 blown, raise val score-cell accuracy to 0.975, and raise accuracy on the unblown long pairs a lot: score-cell 0.107 → 0.443, cell 0.675 → 0.826. Unblown MSE goes from 5.52 to 6.68.
    - Weight Grad (`h.54 → upd0.28`, `h.63 → upd0.28`) does about as well on accuracy (unblown score-cell 0.421, cell 0.847). But its unblown MSE rises to 66.6, a new partial runaway on some pairs.
    - Unit `upd0.28` is the SW lever, as `upd0.12` is for NW seed 4.
- **Figures** (`plot_blowup_single_edits.py`; blown-pair scores, strict rule; method colors checked for colorblind separation, OKLab ΔE ≥ 12.6):
  - `figures/single_task_blowup_edits_walk.{png,pdf}`: per model, after each kept edge (one line per method): the scoring pairs still blown, the val score-cell accuracy, and the test MSE on test pairs 0–99 (log scale; recomputed per prefix, originals reproduce the recorded 159 / 2.96e5 / 1.62e5).
    - Test MSE: NW seed 1 159 → 2.0 (Weight Grad) / 3.5 (EAP); NW seed 4 2.96e5 → 29 (EAP / EAP-IG, 2 edges) / 24 (Weight Grad, 3 edges); SW seed 2 1.62e5 → 2.0e4 (EAP / EAP-IG, 2 edges).
    - Plain Weight leaves it near or above the original (NW seed 4: 3.6e5).
  - `figures/single_task_blowup_edits_walk_mse_nw_full_seed4.{png,pdf}`: val MSE and test MSE (test pairs 0–99, log) along the NW seed 4 walks. It uses the SALSA-CLRS plot style of `plot_multitask_circuits.py` (serif, default color cycle with the notebook's markers, legend below).
  - `figures/single_task_blowup_edits_metrics.{png,pdf}`: original vs. edited model, per model and method. Metrics: blown pairs left; val score-cell accuracy, cell accuracy and MSE; the same three on the unblown test pairs.
  - `figures/single_task_blowup_edits_pairs.{png,pdf}`: the worst cell error of every blown pair (scoring and held out) before vs. after the best edit per model.
  - The numbers behind them are in `metrics/single_task_blowup_edits.json`.
- **Verdict.** For editing an imperfect model, the strict rule (score-cell accuracy and val MSE no worse than the original's) is the right criterion. The cell-accuracy floor accepted the seed-4 edits that damage the alignment score. Under the strict rule, NW seed 1 has four edits that fix the blow-up and improve the model, three of them with 2 edges. NW seed 4 has none; its best edit leaves 1 of 38 scoring pairs blown.

**In short:** EAP-IG does not meaningfully beat Weight at diagnosing the blow-ups.
- Ablating whole circuits, both fail.
- Ablating single edges, EAP-IG diagnoses 1 case (the two-pair one) and Weight none.
- Weight Grad does far better than both: it diagnoses every NW blow-up with 1–4 edges, usually within its first 2–3 candidates.
- No method localizes the LCS and SW blow-ups into edges that can be spared, in the multitask or the single-task SW model. NW blow-ups are fixable in both settings, but which method succeeds varies by model.
- Weight's |w| order cannot tell blow-up edges from any others.

**Limits:**
- seed 0 only;
- zero corruption only;
- one greedy order per method;
- weights zeroed rather than patched;
- the K grid is coarse at small sizes (2, 3, 4, 6, 8, 12, 16, 25, …), and evaluation stops early as described above;
- the bound is fixed;
- the two-pair case rests on 2 pairs;
- the single-edge walk only considers each method's identified circuit. That favours a method whose pruned circuits fill in slowly, as Weight Grad's do (3–155 edges). Weight's circuits are as large (3–48 edges) and still fail, and Weight Grad finds its edge within 2–3 tries in most diagnosed cases, so its ranking, not its circuit size, explains the result.

**Not done:**
- walking each method's full order beyond its identified circuit;
- other seeds;
- why the LCS and SW blow-ups resist edge-level fixes.

### L2 only: `lam0.0001_a0_wb` over three seeds
Requested by the user on 2026-11-10: train seeds 1–2 of `lam0.0001_a0_wb` and run their circuit analyses. This is the pure-L2 penalty (λ = 1e-4, α = 0, on weights and biases), the least sparse penalized config among the ruled-out ones above (0.60), and one without blow-up.

**Pipeline** (`run_seeds_circuits.sh`, 2026-11-10 about 23:40 to 2026-11-11 03:36; logs in `logs/multitask/seeds/`). Each seed is handled exactly like seed 0:
- 100 epochs at lr 1e-3 into `checkpoints/multitask/lam0.0001_a0_wb/seed_s`, with per-epoch checkpoints;
- 10 epochs at lr 3e-5 from `final_model.pt` into `checkpoints/multitask/lam0.0001_a0_wb_decay/seed_s`;
- `run_multitask_circuits.py` (zero corruption; Weight, Weight Grad, EAP and EAP-IG) and `fine_k_multitask.py --grid wide`;
- the fine-K summary over seeds 0–2, `results/multitask_fineK_lam0.0001_a0_wb_decay_zero.md`.

Seed 0 is the decayed checkpoint from the ruled-out analysis. Values come from `history.json` at each run's best epoch. Blown pairs were counted afterwards with `summarize_wd_sweep.test_metrics`:

| seed | before the decay: best epoch, sparsity, val acc LCS / SW / NW | after: best epoch, sparsity | val acc | test acc | test MSE | blown |
|---|---|---|---|---|---|---|
| 0 | 87, 0.507, .9998 / .9899 / .9792 | 8, 0.599 | .9999 / .9999 / .9998 | .982 / .965 / .965 | .026 / .038 / .039 | 0 |
| 1 | 71, 0.353, .9999 / .9696 / .9666 | 9, 0.555 | 1.000 / 1.000 / .9992 | .960 / .977 / .823 | .050 / .042 / .24 | 0 |
| 2 | 81, 0.468, .9994 / .9933 / .9633 | 9, 0.589 | 1.000 / 1.000 / .9989 | .985 / .926 / .928 | .069 / .107 / .25 | 1 / 0 / 0 |

- **Stable across seeds.** No seed runs away. The one blown pair, LCS on seed 2, has a worst error of 24 against a bound of 18 (58 steps), far below the 10× runaway level. Test MSE stays ≤ 0.25 on every task.
- **NW test accuracy varies by seed:** .965, .823 and .928. Sparsity after the decay is 0.56–0.60, against 0.88–0.90 for the chosen model.

**Circuits.** Circuit size at val agreement ≥ 0.9, in edges, for seeds 0 / 1 / 2. Bold marks the smallest circuit for that seed and task, and * means agreement later drops back below 0.9:

| task | Weight | EAP-IG | EAP | Weight Grad |
|---|---|---|---|---|
| LCS | 3100 / 2800 / 2200 | **1875*** / 2293 / **1878*** | 2482 / **2238** / 12000 | 3979* / 5250* / 5747* |
| SW | 2900* / **2800** / 2600 | **2785*** / 2862* / **2400** | 3283* / 3363* / 8499 | 4987 / 6500 / 11750 |
| NW | 4000 / **3299*** / **3300*** | **3100** / 4690* / 4391 | 4674 / 3884* / 4376 | 6750 / 5248* / 7500 |

- **EAP-IG is on par with Weight, as on the chosen model.** It is smaller in 6 of 9 cells, every LCS cell included. Its mean size ratio to Weight is 0.97, against 1.07 on the chosen model. At val agreement ≥ 0.99 it is smaller in 4 of 9, with a ratio of 1.17.
- **EAP and Weight Grad are larger:** 1.81× and 2.21× Weight's size on average. EAP is smaller than Weight in 2 cells (LCS seeds 0 and 1); Weight Grad is larger in every cell.
- **Seed 2 has a gradient blind spot.** EAP needs 12,000 edges on LCS, and Weight Grad 11,750 on SW and 11,500–12,000 on every task at 0.99. On the main grid their test agreement stays at 0.28–0.59 (EAP on LCS 0.41) until the full graph. This is the pattern of the chosen model's seed-2 gating edge, but the edge was not identified here.
- **Circuits are about 2.5–3.5× the chosen model's size** (Weight at 0.9: 2,200–4,000 edges against 800–1,350), in line with the lower sparsity.
- **Val-faithful circuits are not test-faithful.** Weight's smallest circuit with val agreement ≥ 0.99 reaches only 0.70–0.86 test agreement on LCS and SW on every seed (main grid; `results/multitask_lam0.0001_a0_wb_decay_seed{0,1,2}_zero.jsonl`). The gradient methods' val-0.99 circuits do better on test in 17 of those 18 cells. The exception is EAP-IG on LCS seed 2 (0.66). On seed 2, Weight Grad and EAP reach that level only with the full or nearly full graph.

**Not done:** gap and random corruption, the cross-seed comparison, and a check of the seed-2 EAP and Weight Grad plateau.

### Weight decay without L1: a negative result
Requested by the user on 2026-11-10 (evening): a small sweep with λ = 0 and different AdamW weight decays, skipping the lr-3e-5 decay phase if the models look reasonable at epoch 100 and training 50 more epochs if they are still improving. Stopped by the user on 2026-11-11 after the seed-0 circuits ("Stop here for weight decay"). **Conclusion: weight decay alone gives neither a sparse model nor a model that is reliable out of distribution, and no weight decay was carried forward.**

**Setup** (`run_wd_sweep.sh`, `summarize_wd_sweep.py`; `metrics/multitask_wd_sweep_seed0.json`, `results/multitask_wd_sweep.md`, `figures/multitask_wd_sweep`):
- wd ∈ {1e-4, 1e-3, 3e-3, 3e-2, 1e-1}, trained for 150 epochs at constant lr 1e-3 with per-epoch checkpoints. With `lam0_wd0` and `lam0_wd0.01` from the first sweep, the grid is {0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}.
- Training is deterministic, so epochs 1–100 of a 150-epoch run are exactly a 100-epoch run. `lam0_wd0` was still improving at 100 and was retrained for 150 epochs into `checkpoints/multitask/_wd150/lam0_wd0/seed_0`; its first epochs match the original exactly.
- **Still improving at 100:** the best mean val MSE of epochs 81–100 is at least 10% below the best of epochs 1–80. Such a run is read at its best epoch ≤ 150, otherwise at its best epoch ≤ 100.
- **Reasonable:** val accuracy within 0.5 points of `lam0_wd0` (best epoch ≤ 100) on every task.
- No lr-3e-5 decay phase was applied to any run here.

**Seed 0** (val and test acc LCS / SW / NW; blown = test pairs whose worst error exceeds the largest |H| of the task):

| wd | improving at 100 | epoch | sparsity | val acc | test acc | test MSE | blown | reasonable |
|---|---|---|---|---|---|---|---|---|
| 0 | yes | 128 | 0.163 | 1.000 / .987 / .997 | .796 / .709 / .728 | 0.34 / 1.09 / 359 | 0 / 0 / 15 | yes |
| 1e-4 | yes | 148 | 0.173 | 1.000 / .997 / .993 | .956 / .873 / .725 | 0.051 / 0.59 / 0.96 | 0 / 0 / 0 | yes |
| 1e-3 | no | 79 | 0.104 | 1.000 / .992 / .989 | .791 / .763 / .761 | 0.74 / 1.06 / 5.7 | 0 / 0 / 4 | yes |
| 3e-3 | yes | 133 | 0.168 | 1.000 / .999 / .983 | .942 / .869 / .602 | 0.077 / 0.45 / 13.6 | 0 / 0 / 11 | yes |
| 1e-2 | no | 80 | 0.093 | 1.000 / .982 / .961 | .764 / .687 / .494 | 0.62 / 1.27 / 2.0 | 0 | no |
| 3e-2 | no | 58 | 0.095 | 1.000 / .965 / .943 | .846 / .659 / .480 | 0.23 / 3.94 / 3.46 | 0 | no |
| 1e-1 | no | 56 | 0.132 | .994 / .936 / .905 | .594 / .562 / .448 | 1.16 / 7.33 / 4.27 | 0 | no |

For comparison, `lam0_wd0` after the 10-epoch lr-3e-5 continuation reaches test acc .986 / .961 / .838, and `lam0.0001_a0_wb_decay` .82–.99 on every task and seed (.93–.99 except NW seed 1), with one mildly blown pair over the three seeds (see "L2 only" above).

**Seeds 1–2** of the four passing weight decays were trained the same way (`run_wd_followup.sh`, stopped after its training step at the user's request to prioritise seed-0 circuits) and read with the same epoch rule (`summarize_wd_sweep.py --stage`, `checkpoints/multitask/<cfg>_sel/seed_s/selection.json`):

| wd | seed 1: test acc, NW test MSE, blown | seed 2: test acc, NW test MSE, blown |
|---|---|---|
| 0 | .992 / .920 / .751, 0.85, 0 | .826 / .719 / .750, 4.5e3, 0 / 0 / 34 |
| 1e-4 | .920 / .818 / .575, 537, 0 / 0 / 4 | .900 / .844 / .811, 7.2e4, 4 / 8 / 32 |
| 1e-3 | .924 / .757 / .679, 0.60, 0 | .769 / .900 / .659, 1.3, 0 |
| 3e-3 | .905 / .772 / .618, 146, 0 / 0 / 7 | .937 / .890 / .680, 8.3, 2 / 0 / 2 |

- **No weight decay is reliable out of distribution.** Every passing weight decay has blown NW pairs on at least one seed. 1e-4, the best on seed 0, has the worst run of the sweep on seed 2 (NW test MSE 7.2e4, blown pairs on every task). NW test accuracy is .58–.81 throughout.
- **Seeds and epochs disagree.** At constant lr 1e-3 the test behaviour moves a lot: wd 0 has LCS test accuracy .796–.992 across seeds, and reading its seed 0 at epoch 128 instead of 89 changes NW test MSE from 2.1 to 359.
- **Weight decay does not sparsify.** Sparsity stays at 0.09–0.17 at every weight decay; the L1 term is what makes the models sparse.
- **Large weight decay hurts in distribution.** From 1e-2 up, SW and NW val accuracy fall below the threshold.

**Seed-0 circuits** (`run_wd_seed0_circuits.sh`: zero corruption, Weight / Weight Grad / EAP / EAP-IG, then `fine_k_multitask.py --grid wide`; `results/multitask_{,fineK_}lam0_wd*_sel_*`). At every shared K (150–158 rows per config) the fine-K rows equal the main rows exactly. Circuit size at val agreement ≥ 0.9 (edges out of 12,384; * = later drops back below 0.9):

| wd | Weight LCS / SW / NW | EAP-IG LCS / SW / NW | EAP-IG / Weight (mean size ratio) | EAP / Weight | Weight Grad / Weight |
|---|---|---|---|---|---|
| 0 | 6500 / 6750 / 8500 | 3596* / 12250 / 4295 | 0.96 | 0.96 | 1.16 |
| 1e-4 | 6500 / 6500* / 7750* | 6500* / 12000 / 4892 | 1.16 | 1.36 | 1.27 |
| 1e-3 | 6750 / 6750 / 9750 | 4987* / 6235 / 6240 | 0.77 | 1.18 | 1.24 |
| 3e-3 | 6000 / 6250* / 8500 | 3465 / 4896* / 5244 | 0.66 | 0.89 | 1.16 |

- **No compact circuits.** Weight needs 6,000–9,750 edges at 0.9 and 7,000–10,000 at 0.99, like the decayed dense baseline (4,795–12,250) and 2–3× `lam0.0001_a0_wb` (about 2,200–4,000).
- **EAP-IG is smaller than Weight on NW at every weight decay** (0.50–0.64×) and on LCS at three of four, but on SW at wd 0 and 1e-4 it needs nearly the full graph (12,000–12,250). EAP and Weight Grad are close to Weight here (0.89–1.36×), against 1.1–2.4× on the sparse models, consistent with Weight's advantage coming from sparsity.
- **Agreement is often non-monotonic in K** ("drops"), more so than on the sparse models.

**Not done:** circuits on seeds 1–2, the lr-3e-5 continuation of these runs (the likely fix for their test behaviour, as it was for `lam0_wd0`), and the blow-up diagnosis of these models.
