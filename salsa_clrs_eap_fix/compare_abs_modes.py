'''
Absolute value after summing over samples (the default, `<method>`) vs per sample before summing
(`<method>-per_sample`) for weight_grad and the corrected EAP / EAP-IG (library methods left out).

  figures/abs_mode_<corruption>.{pdf,png}   rows: circuit agreement, Fid+, characterization score, Jaccard
                                            between the two circuits; columns: tasks; mean over seeds
  results/abs_mode_summary.md               mean characterization score, Jaccard and Spearman correlation
                                            of the edge scores, per method and corruption

    python compare_abs_modes.py
'''
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from common import algorithms, build_graph, build_model, load_all_scores, p
from plot_results import LABEL, STYLE, TITLES, legend_below, save

BASE = ['weight_grad', 'EAP', 'EAP-IG']


def ps(m):
    '''Name of the per-sample variant of method m (m itself takes |score| after summing).'''
    return f'{m}-per_sample'

PANELS = [(lambda r: 1 - r['fid_circuit'], r'1 - Fid$^-$'),
          (lambda r: r['fid_ablate'], r'Fid$^+$'),
          (lambda r: r['char_score'], 'Characterization' + chr(10) + 'Score')]


def load(corruption):
    rows = []
    for f in sorted(glob.glob(p('results', f'{corruption}_seed*.jsonl'))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def metric_table(rows):
    t = defaultdict(lambda: defaultdict(dict))  # (task, method) -> K -> seed -> row
    for r in rows:
        if r['type'] == 'metric':
            t[(r['task'], r['method'])][r['K']][r['seed']] = r
    return t


def paired_jaccard(rows):
    J = defaultdict(lambda: defaultdict(list))  # (task, method) -> K -> [jaccard per seed]
    for r in rows:
        if r['type'] != 'jaccard':
            continue
        pair = {r['method'], r['method2']}
        for m in BASE:
            if pair == {m, ps(m)}:
                J[(r['task'], m)][r['K']].append(r['jaccard'])
    return J


def figure(corruption, t, J, seeds):
    '''Notebook style (plot_results.py); x = circuit sparsity after pruning, mean over seeds.'''
    fig, axes = plt.subplots(4, len(algorithms), figsize=(2.5 * len(algorithms), 9), squeeze=False, sharex=True,
                             sharey=True, constrained_layout=True)

    def sparsity(task, m, K):
        return np.mean([t[(task, m)][K][s]['sparsity'] for s in seeds])

    for j, task in enumerate(algorithms):
        for i, (fn, ylabel) in enumerate(PANELS):
            ax = axes[i, j]
            for m in BASE:
                for mm in [m, ps(m)]:
                    byK = t.get((task, mm), {})
                    Ks = sorted(K for K in byK if all(s in byK[K] for s in seeds))
                    if not Ks:
                        continue
                    Y = np.array([[fn(byK[K][s]) for s in seeds] for K in Ks])
                    color, ls, marker = STYLE[mm]
                    ax.plot([sparsity(task, mm, K) for K in Ks], Y.mean(1), color=color, ls=ls, marker=marker,
                            label=LABEL[mm])
            if i == 0:
                ax.set_title(TITLES[task])
        ax = axes[3, j]
        for m in BASE:  # x: mean sparsity of the two circuits being compared
            byK = J.get((task, m), {})
            Ks = sorted(K for K in byK if all(s in t.get((task, mm), {}).get(K, {}) for mm in [m, ps(m)]
                                              for s in seeds))
            if Ks:
                x = [(sparsity(task, m, K) + sparsity(task, ps(m), K)) / 2 for K in Ks]
                color, _, marker = STYLE[m]
                ax.plot(x, [np.mean(byK[K]) for K in Ks], color=color, marker=marker)
        for i in range(4):
            axes[i, j].grid(axis='y', alpha=0.3)
            axes[i, j].set_ylim(0, 1.1)
    for i, ylabel in enumerate([lbl for _, lbl in PANELS] + ['Jaccard Index\n(per sample\nvs after sum)']):
        axes[i, 0].set_ylabel(ylabel)
    fig.text(0.5, -0.01, f'Circuit size (sparsity); mean over seeds {seeds}', ha='center', va='center')
    legend_below(fig, axes, -0.13, ncol=3)
    save(fig, f'abs_mode_{corruption}')


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score_correlations(seeds, corruptions):
    '''Spearman correlation over all edges between the after and per-sample scores.'''
    out = defaultdict(list)  # (corruption, method) -> [rho per (seed, task)]
    for seed in seeds:
        model = build_model(seed, torch.device('cpu'))
        for corruption in corruptions:
            G = build_graph(model)
            load_all_scores(G, seed, corruption)
            for m in BASE:
                for task in algorithms:
                    a = nx.get_edge_attributes(G, f'{m}_{task}')
                    b = nx.get_edge_attributes(G, f'{ps(m)}_{task}')
                    if a and b:
                        edges = list(a)
                        out[(corruption, m)].append(spearman(np.array([a[e] for e in edges]),
                                                             np.array([b[e] for e in edges])))
    return out


def main():
    os.makedirs(p('figures'), exist_ok=True)
    lines = ['# |score| after summing vs per sample', '',
             '`after` (default): |sum over samples of the signed score|; `per sample`: sum over samples of '
             '|per-sample score|. Every method splits the batch score into per-graph terms that sum to it, so both '
             'use the same per-node normalization. Means over seeds, tasks and Ks.', '']
    corruptions, all_seeds = [], set()
    for corruption in ['zero', 'random']:
        rows = load(corruption)
        t, J = metric_table(rows), paired_jaccard(rows)
        seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric' and r['method'].endswith('-per_sample')})
        if not seeds:
            continue
        corruptions.append(corruption)
        all_seeds |= set(seeds)
        figure(corruption, t, J, seeds)
        lines += [f'## {corruption} corruption (seeds {seeds})', '',
                  '| method | char. score after | char. score per sample | cells per sample better | '
                  'Jaccard K=1000 | K=5000 | K=10000 |', '|---|---|---|---|---|---|---|']
        for m in BASE:
            pairs = [(t[(task, m)][K][s]['char_score'], t[(task, ps(m))][K][s]['char_score'])
                     for task in algorithms for K in t.get((task, m), {}) for s in seeds
                     if s in t[(task, m)][K] and s in t.get((task, ps(m)), {}).get(K, {})]
            if not pairs:
                continue
            a, b = np.array(pairs).T
            jac = [np.mean([v for task in algorithms for v in J.get((task, m), {}).get(K, [])] or [np.nan])
                   for K in [1000, 5000, 10000]]
            lines.append(f'| {LABEL[m]} | {a.mean():.3f} | {b.mean():.3f} | {(b > a + 1e-9).sum()}/{len(a)} '
                         f'(worse {(b < a - 1e-9).sum()}) | ' + ' | '.join(f'{v:.2f}' for v in jac) + ' |')
        lines.append('')
    rho = score_correlations(sorted(all_seeds), corruptions)
    lines += ['## Spearman correlation of edge scores (after vs per sample)', '',
              '| corruption | ' + ' | '.join(LABEL[m] for m in BASE) + ' |', '|---|' + '---|' * len(BASE)]
    for corruption in corruptions:
        lines.append(f'| {corruption} | ' + ' | '.join(
            f"{np.mean(rho[(corruption, m)]):.3f} (min {np.min(rho[(corruption, m)]):.3f})"
            if rho[(corruption, m)] else '-' for m in BASE) + ' |')
    with open(p('results', 'abs_mode_summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
