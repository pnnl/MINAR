'''
Figures and summary for the circuit-selection algorithm comparison (run_circuit_algorithms.py; greedy rows
from results/{corruption}_seed{seed}.jsonl), in the style of new_experiments/salsa-clrs_ablations.ipynb
cells 8-9: x = circuit sparsity after pruning, Longest Path o / Top-K s / Greedy ^.

Figures without a seed suffix are means over seeds (band = min-max over seeds at each K, x = mean sparsity);
`_seed{s}` figures (figures/per_seed/) are single seeds.

    python plot_algorithms.py [--corruption zero]
'''
import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import algorithms, p
from plot_results import LABEL, TITLES, legend_below, load, save
from run_circuit_algorithms import METHODS

ALGORITHMS = {'longest_path': ('C0', 'o', 'Longest Path'), 'top_K': ('C1', 's', 'Top-K'),
              'greedy': ('C2', '^', 'Greedy')}

plt.rcParams.update({'font.size': 15, 'font.family': 'serif'})


def load_rows(corruption):
    rows = [r for r in load(f'algorithms_{corruption}_seed*.jsonl')]
    greedy = [dict(r, algorithm='greedy') for r in load(f'{corruption}_seed*.jsonl')
              if r['type'] == 'metric' and r['method'] in METHODS]
    return [r for r in rows if r['type'] == 'metric'] + greedy, [r for r in rows if r['type'] == 'build']


def table(rows, seed=None):
    '''{(task, method, algorithm): {K: [row per seed]}}'''
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if seed is None or r['seed'] == seed:
            t[(r['task'], r['method'], r['algorithm'])][r['K']].append(r)
    return t


def curve(cells, field, transform=lambda y: y):
    Ks = sorted(cells)
    x = np.array([np.mean([r['sparsity'] for r in cells[K]]) for K in Ks])
    Y = [np.array([transform(r[field]) for r in cells[K]]) for K in Ks]
    return x, np.array([y.mean() for y in Y]), np.array([y.min() for y in Y]), np.array([y.max() for y in Y])


def plot_lines(ax, t, task, method, field, transform=lambda y: y, ls='-'):
    for algorithm, (color, marker, label) in ALGORITHMS.items():
        cells = t.get((task, method, algorithm))
        if not cells:
            continue
        x, y, lo, hi = curve(cells, field, transform)
        ax.plot(x, y, color=color, marker=marker, ls=ls, label=label)
        if (lo != hi).any():
            ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)


def char_figure(t, suffix):
    '''Notebook cell 8: characterization score, rows = score methods, columns = tasks.'''
    fig, axes = plt.subplots(len(METHODS), len(algorithms), figsize=(3 * len(algorithms), 3 * len(METHODS)),
                             sharey=True, squeeze=False)
    for n, method in enumerate(METHODS):
        for i, task in enumerate(algorithms):
            ax = axes[n][i]
            plot_lines(ax, t, task, method, 'char_score')
            if n == 0:
                ax.set_title(TITLES[task])
            if n == len(METHODS) - 1:
                ax.set_xlabel('Sparsity')
            if i == 0:
                ax.set_ylabel(f'Char. ({LABEL[method]})')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    legend_below(fig, axes, -.05)
    save(fig, f'characterization_scores_algorithms{suffix}')


def fidelity_figure(t, method, suffix):
    '''Notebook cell 9: 1 - Fid^- (top, dashed) and Fid^+ (bottom) per task.'''
    fig, axes = plt.subplots(2, len(algorithms), figsize=(3 * len(algorithms), 6), sharey='row', squeeze=False)
    for i, task in enumerate(algorithms):
        plot_lines(axes[0][i], t, task, method, 'fid_circuit', lambda y: 1 - y, ls='--')
        plot_lines(axes[1][i], t, task, method, 'fid_ablate')
        axes[0][i].set_title(TITLES[task])
        axes[1][i].set_xlabel('Sparsity')
        for ax in axes[:, i]:
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel(r'1 - Fid$^-$')
    axes[1][0].set_ylabel(r'Fid$^+$')
    fig.suptitle(f'Fidelity by Task ({LABEL[method]})', y=1.02)
    fig.tight_layout()
    legend_below(fig, axes, -.1)
    save(fig, f'fidelity_algorithms_{method}{suffix}')


def summary(rows, builds, corruption):
    seeds = sorted({r['seed'] for r in rows if r['algorithm'] != 'greedy'})
    rows = [r for r in rows if r['seed'] in seeds]
    t = table(rows)
    names = {a: v[2] for a, v in ALGORITHMS.items()}
    lines = [f'# Circuit-selection algorithms ({corruption} corruption, seeds {", ".join(map(str, seeds))})', '',
             'The comparison of `new_experiments/salsa-clrs_ablations.ipynb` (|score| after summing). '
             'Top-K and longest-path circuits are grown incrementally (`run_circuit_algorithms.py`, checked against '
             'MINAR\'s `Circuit` by `verify_algorithms.py`); greedy circuits are those of `run_circuits.py`. All are pruned and '
             'evaluated with zero-weight ablation on evaluation samples 128..255. `char` = characterization score, '
             '`agree` = 1 - Fid^-, `abl` = Fid^+, `edges` = circuit edges after pruning; means over seeds.', '',
             '## Mean characterization score over tasks, K = 1000..10000 and seeds', '',
             '| method | ' + ' | '.join(names.values()) + ' |', '|---' * (len(names) + 1) + '|']
    for m in METHODS:
        cells = []
        for a in ALGORITHMS:
            v = [r['char_score'] for r in rows if r['method'] == m and r['algorithm'] == a]
            cells.append(f'{np.mean(v):.3f} (n={len(v)})' if v else '-')
        lines.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    for K in (1000, 10000):
        lines += ['', f'## K = {K}', '', '| task | method | ' + ' | '.join(names.values()) + ' |',
                  '|---|---' + '|---' * len(names) + '|']
        for task in algorithms:
            for m in METHODS:
                cells = []
                for a in ALGORITHMS:
                    rs = t.get((task, m, a), {}).get(K)
                    if not rs:
                        cells.append('-')
                        continue
                    mean = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
                    cells.append(f"char {mean('char_score'):.2f} / agree {1 - mean('fid_circuit'):.2f} / "
                                 f"abl {mean('fid_ablate'):.2f} / {mean('n_edges'):.0f} edges")
                lines.append(f'| {TITLES[task]} | {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    if builds:
        lines += ['', '## Construction time (all 10 K, CPU)', '',
                  '| algorithm | mean s per (task, method) | max | total s per seed |', '|---|---|---|---|']
        for a in ('top_K', 'longest_path'):
            b = [r['build_s'] for r in builds if r['algorithm'] == a]
            if b:
                lines.append(f'| {names[a]} | {np.mean(b):.1f} | {max(b):.1f} | {sum(b) / len(seeds):.0f} |')
    with open(p('results', f'algorithms_{corruption}_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines).encode('ascii', 'replace').decode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corruption', default='zero')
    args = parser.parse_args()
    rows, builds = load_rows(args.corruption)
    seeds = sorted({r['seed'] for r in rows if r['algorithm'] != 'greedy'})
    rows = [r for r in rows if r['seed'] in seeds]
    for suffix, t in [('', table(rows))] + [(f'_seed{s}', table(rows, s)) for s in seeds]:
        suffix = f'_{args.corruption}{suffix}'
        char_figure(t, suffix)
        for m in METHODS:
            fidelity_figure(t, m, suffix)
    summary(rows, builds, args.corruption)


if __name__ == '__main__':
    main()
