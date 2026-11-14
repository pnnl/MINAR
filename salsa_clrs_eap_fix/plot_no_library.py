'''
Versions of the method-comparison figures without the library methods (EAP-lib, EAP-IG-lib), saved under the
same names with the suffix `_no_library`. The figures are made by the functions of plot_results.py and
plot_k10000.py, with the library methods removed from their method lists.

  plot_results.py (zero corruption, every K): characterization_scores, fidelity / accuracy_circuit_ablate_vs_K
      (mean and per seed), jaccard_methods_K=10000, jaccard_tasks_K=10000 (mean and per seed), jaccard_tasks_all_K
  plot_k10000.py (K = 10000): zero_vs_random_by_method, jaccard_zero_vs_random_K10000,
      ablation_patch_vs_zero_K10000_{zero,random}
  timing_no_library is made by plot_results.py itself.

Figures without library methods to begin with (algorithms, abs_mode, pilot, task overlap) have no version here.

    python plot_no_library.py
'''
import os

import plot_k10000 as pk
import plot_results as pr
from common import p

SUFFIX = '_no_library'


def drop_library(methods):
    methods[:] = [m for m in methods if not m.endswith('-lib')]  # in place: the plot functions read the module lists


def main():
    os.makedirs(p('figures'), exist_ok=True)
    drop_library(pr.METHODS)
    drop_library(pk.METHODS)
    save = pr.save
    pr.save = pk.save = lambda fig, name: save(fig, name + SUFFIX)

    rows = [r for r in pr.load('zero_seed*.jsonl') if r.get('method') in pr.METHODS]
    t = pr.table(rows, 'zero')
    seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric'})
    pr.metric_figures(t, '_zero', f'; mean and range over {len(seeds)} seeds')
    for seed in seeds:
        pr.metric_figures(pr.table([r for r in rows if r['seed'] == seed], 'zero'), f'_zero_seed{seed}')
    pr.jaccard_figure(rows, 'zero')
    pr.task_jaccard_figures('zero')

    rows = [r for r in pr.load('[zr]*_seed*.jsonl') if r.get('method') in pk.METHODS
            and r.get('method2', pk.METHODS[0]) in pk.METHODS]
    pr.zero_vs_random_figure(rows, pk.K)
    pk.cross_figure(pk.cross_jaccard())
    for c in ('zero', 'random'):
        pk.patch_figure(c)


if __name__ == '__main__':
    main()
