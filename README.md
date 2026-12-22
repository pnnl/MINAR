# MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning

This contains the code for the ICLR 2027 paper MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning.

## Setup
The code was developed and tested with Python 3.12.3, PyTorch 2.7.1 (CUDA 11.8) and PyTorch Geometric 2.7.0. Create the environment with

```
conda env create -f environment.yml
conda activate minar
```

`environment.yml` pins the versions used for the paper's results; its header explains how to switch to a CPU-only or different CUDA build. The CLRS benchmark clone used to build the SALSA-CLRS data is not committed (see `new_experiments/CLRS_SOURCE.md`). SALSA-CLRS itself is vendored in `new_experiments/SALSA-CLRS/` and imported from there.

## Where the paper's results come from
**The figures, tables and numbers in the paper are produced by the scripts** in the folders below, each documented in its own `README.md`. Each script writes its results and figures next to it.

The circuit notebooks (`bellman_ford_experiments/*/circuits_*.ipynb`, `bellman_ford_seeds.ipynb`, `circuit_sizes.ipynb`, `poster_figs.ipynb`, `parallel_seeds.ipynb` and `new_experiments/salsa-clrs_*.ipynb`) show the same experiments interactively. They use the same MINAR scores and circuit definitions as the scripts, and their saved outputs match the scripts' results. They write the circuit figures in `bellman_ford_experiments/images/`, `bellman_ford_experiments/dot_files/` and `new_experiments/figures/`.

`bellman_ford_experiments/old/` holds the no-self-loops Bellman-Ford notebooks from an earlier version of this work, shown in Appendix B.4. They import a copy of MINAR as of that version (`bellman_ford_experiments/old/MINAR/`, commit `72d21b1`) and may not reproduce exactly with the current `MINAR/`.

| Folder | Contents | Results and figures |
|---|---|---|
| `MINAR/` | the library (below), with tests in `MINAR/tests/test_minar.py` | |
| `bellman_ford_experiments/post_rebuttal/` | Bellman-Ford circuits for seeds 0–4: K = 10 circuits, K sweep, circuit size over training, pruning figures, zero ablation vs activation patching | `results/`, `figures/` |
| `bellman_ford_experiments/bellman_ford_and_bfs/post_rebuttal/` | parallel Bellman-Ford + BFS model: joint-loss circuits, per-output circuits and their union, circuit training curves | `results/`, `figures/` |
| `new_experiments/pipeline/` | SALSA-CLRS circuits for seeds 0–2 under zero and random corruption: K sweeps, circuit algorithms, patching vs zero ablation, scoring time, BFS circuit formation | `results/` (including `results/tables/*.tex`), `figures/` |
| `sequence_alignment_experiments/` | Needleman-Wunsch DPGNN: out-of-distribution blow-ups fixed by editing attribution circuits, with the DPGNN training code, checkpoints (`checkpoints/dpgnn_nw.zip`) and data (`data/alignments.zip`) | `results/`, `figures/` |
| `bellman_ford_experiments/tex_files/` | TikZ circuit drawings. `parallel_circuit.tex` is the union of the per-output circuits from `bellman_ford_and_bfs/post_rebuttal`. | |
| `bellman_ford_experiments/old/` | no-self-loops Bellman-Ford notebooks with the earlier MINAR they use (appendix) | `../images/no_self_loop*` |

## MINAR library
`MINAR/` builds neuron-level computation graphs of GNNs, scores their edges, and extracts circuits.
- **`ComputationGraph(model)`** has one node per neuron of each linear module, plus the inputs and residual or addition edges that a model adds.
- **`G.calculate_scores(clean, corrupted, loss, which, key=..., abs_mode='after' | 'per_sample')`** stores a score on every edge. The score methods (`which`) are `'weight_grad'` (∂L/∂w), `'EAP'` and `'EAP-IG'`.
  - EAP and EAP-IG are summed over every call of a module: Σ (z′ − z)·w·∂L/∂a, with EAP-IG averaging the gradient over α = k/m, k = 1..m.
  - Scores are divided by the number of nodes. `abs_mode='per_sample'` takes |score| per graph before summing.
  - Models with several outputs or non-standard inputs plug in through `apply_fn`, `loss_fn`, `interpolate_fn` and `graph_index_fn`. See `new_experiments/SALSACLRSComputationGraph.py` and `sequence_alignment_experiments/computation_graph.py`.
- **`Circuit(model, G, K=..., key=...)`** builds the circuit. The algorithms are `'greedy'` (default), `'top_K'`, `'longest_path'` and `'threshold'`. You can also pass a precomputed greedy `order=` or an explicit `edges=` set.
  - The greedy order (`greedy_order`) is a heap-based greedy search grown from the outputs.
  - With `connectors=True` (default), addition edges into the circuit are included and do not count toward K. Models without addition edges are unaffected.
  - `C.forward(data)` runs the circuit; `C.ablate_circuit(data)` runs the model with the circuit removed.
- **`MINAR.incremental`** grows nested circuits along a greedy order without rebuilding them, using edge masks (`EdgeIndex`, `IncrementalCircuit`, `masked`).
- **`MINAR.patching`** replaces non-circuit edges with corrupted activations instead of zeros (`record_corrupted_inputs`, `patched`).

Run the tests with `python MINAR/tests/test_minar.py`.

## Instructions

### Bellman-Ford
Data generation is in `bellman_ford_experiments/data`. Each Bellman-Ford subfolder contains a training notebook, a circuit analysis notebook and a plotting notebook. Model training may take up to 30 min on the hardware reported in the paper. The circuit results in the paper come from the scripts in `bellman_ford_experiments/post_rebuttal` and `bellman_ford_experiments/bellman_ford_and_bfs/post_rebuttal` (see their `README.md`). The scripts use the models trained by the notebooks.

### SALSA-CLRS
The SALSA-CLRS experiments are in the folder `new_experiments`.
1. Data for BFS, DFS, Dijkstra's algorithm and Prim's MST are from SALSA-CLRS (Minder et al., 2023; https://arxiv.org/abs/2309.12253).
2. `generate_new_salsa_clrs_data.py` generates the data for Bellman-Ford, Articulation Points and Bridges using code from the SALSA-CLRS codebase (https://github.com/jkminder/SALSA-CLRS).
3. `generate_corrupted_data.py` generates the clean and corrupted data.
4. `train_salsa_clrs_distributed_l1_schedule.py` trains the model. It assumes 7 GPUs for multi-GPU parallel training.
5. `salsa_clrs_plots.ipynb` plots the model's training progress.
6. The circuit results in the paper come from `new_experiments/pipeline/` (see its `README.md`). The circuit notebooks `salsa-clrs_circuits.ipynb`, `salsa-clrs_bfs_performance.ipynb`, `salsa-clrs_ablations.ipynb` and `salsa-clrs_circuits_corruptions.ipynb` cover the same experiments interactively.

### Sequence alignment
The folder `sequence_alignment_experiments` contains code to reproduce the blow-up and model editing in Section 7. This is co-located with code from the Learning on Graphs 2026 extended abstract "Linear Tropical Neural Lagorithmic Reasoning" (He, et al.) to provide data generation, model code, and training scripts. We also provide the zipped model checkpoints to ensure the experiment in the paper can be reproduced exactly. For additional details, see `sequence_alignment_experiments/README.md`.

### DISCLAIMER
This material was prepared as an account of work sponsored by an agency of the
United States Government.  Neither the United States Government nor the United
States Department of Energy, nor Battelle, nor any of their employees, nor any
jurisdiction or organization that has cooperated in the development of these
materials, makes any warranty, express or implied, or assumes any legal
liability or responsibility for the accuracy, completeness, or usefulness or
any information, apparatus, product, software, or process disclosed, or
represents that its use would not infringe privately owned rights.

Reference herein to any specific commercial product, process, or service by
trade name, trademark, manufacturer, or otherwise does not necessarily
constitute or imply its endorsement, recommendation, or favoring by the United
States Government or any agency thereof, or Battelle Memorial Institute. The
views and opinions of authors expressed herein do not necessarily state or
reflect those of the United States Government or any agency thereof.

                 PACIFIC NORTHWEST NATIONAL LABORATORY
                              operated by
                                BATTELLE
                                for the
                   UNITED STATES DEPARTMENT OF ENERGY
                    under Contract DE-AC05-76RL01830