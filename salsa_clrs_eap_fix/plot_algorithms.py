'''
Figures and summary for the circuit-selection algorithm comparison (run_circuit_algorithms.py; greedy rows
from results/{corruption}_seed{seed}.jsonl), in the style of new_experiments/salsa-clrs_ablations.ipynb
cells 8-9: x = circuit sparsity after pruning, Longest Path o / Top-K s / Greedy ^.

Figures without a seed suffix are means over seeds (band = min-max over seeds at each K, x = mean sparsity).

At the same K the algorithms give circuits of different sizes (longest path the largest, top-K the smallest
after pruning), so the comparison is also made at matched size: each (task, method, seed, algorithm) curve is
interpolated linearly in the pruned edge count onto a grid of 500-edge steps, without extrapolation, and the
algorithms are compared on the grid points that all three reach (`*_matched_*` figures, summary section
"Matched circuit size").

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


GRID = np.arange(1000, 10001, 500)  # pruned edge counts for the matched-size comparison
FIELD_FNS = {'char_score': lambda r: r['char_score'], 'agree': lambda r: 1 - r['fid_circuit'],
             'fid_ablate': lambda r: r['fid_ablate']}
WEIGHTED = ['dijkstra', 'mst_prim', 'bellman_ford']


def total_edges(rows):
    r = rows[0]
    return int(round(r['n_edges'] / (1 - r['sparsity'])))


def matched(t, field):
    """{(task, method, algorithm): {seed: {grid edge count: interpolated value}}}, inside each curve's range."""
    out = defaultdict(dict)
    for (task, method, algorithm), cells in t.items():
        for seed in sorted({r['seed'] for rs in cells.values() for r in rs}):
            rs = sorted((r for K in cells for r in cells[K] if r['seed'] == seed), key=lambda r: (r['n_edges'], r['K']))
            x = np.array([r['n_edges'] for r in rs], dtype=float)
            y = np.array([FIELD_FNS[field](r) for r in rs])
            g = GRID[(GRID >= x[0]) & (GRID <= x[-1])]
            out[(task, method, algorithm)][seed] = dict(zip(g.tolist(), np.interp(g, x, y)))
    return out


def common_cells(M, task, method):
    """(seed, grid point) pairs reached by all three algorithms."""
    cells = None
    for a in ALGORITHMS:
        c = {(s, g) for s, d in M.get((task, method, a), {}).items() for g in d}
        cells = c if cells is None else cells & c
    return sorted(cells or [])


def matched_curve(M, task, method, algorithm, seeds, minus=None):
    """Seed mean / min / max on the grid points every seed reaches (difference to `minus` if given)."""
    d = M.get((task, method, algorithm), {})
    if minus is not None:
        d0 = M.get((task, method, minus), {})
        d = {s: {g: v - d0[s][g] for g, v in d[s].items() if g in d0.get(s, {})} for s in d}
    gs = sorted(set.intersection(*[set(d.get(s, {})) for s in seeds])) if seeds else []
    Y = np.array([[d[s][g] for s in seeds] for g in gs]).reshape(len(gs), len(seeds))
    return np.array(gs), Y.mean(1), Y.min(1), Y.max(1)


def matched_figures(t, rows, seeds, suffix):
    total = total_edges(rows)
    sparsity = lambda g: 1 - g / total  # noqa: E731
    M = {f: matched(t, f) for f in FIELD_FNS}
    note = f'Matched circuit size: interpolated at {GRID[1] - GRID[0]}-edge steps; mean and range over seeds {seeds}'

    def lines(ax, field, method, task, ls='-', minus=None):
        for algorithm, (color, marker, label) in ALGORITHMS.items():
            if algorithm == minus:
                continue
            g, y, lo, hi = matched_curve(M[field], task, method, algorithm, seeds, minus)
            if len(g):
                ax.plot(sparsity(g), y, color=color, marker=marker, ls=ls, label=label, markersize=5)
                if (lo != hi).any():
                    ax.fill_between(sparsity(g), lo, hi, color=color, alpha=0.12, lw=0)

    # characterization score, and its difference to greedy (notebook cell 8 at matched size)
    for name, minus, ylim in [('characterization_scores_algorithms_matched', None, (0, 1)),
                              ('characterization_diff_algorithms_matched', 'greedy', None)]:
        fig, axes = plt.subplots(len(METHODS), len(algorithms), figsize=(3 * len(algorithms), 3 * len(METHODS)),
                                 sharey=True, sharex=True, squeeze=False)
        for n, method in enumerate(METHODS):
            for i, task in enumerate(algorithms):
                ax = axes[n][i]
                if minus:
                    ax.axhline(0, color=ALGORITHMS[minus][0], lw=1.5, label=f'{ALGORITHMS[minus][2]} (reference)')
                lines(ax, 'char_score', method, task, minus=minus)
                if n == 0:
                    ax.set_title(TITLES[task])
                if n == len(METHODS) - 1:
                    ax.set_xlabel('Sparsity')
                if i == 0:
                    ax.set_ylabel(f'Char. − Greedy\n({LABEL[method]})' if minus else f'Char. ({LABEL[method]})')
                if ylim:
                    ax.set_ylim(*ylim)
                ax.grid(True, alpha=0.3)
        fig.tight_layout()
        legend_below(fig, axes, -.05)
        fig.text(0.5, -0.08, note, ha='center', fontsize=12)
        save(fig, f'{name}{suffix}')

    # fidelity (notebook cell 9 at matched size)
    for method in METHODS:
        fig, axes = plt.subplots(2, len(algorithms), figsize=(3 * len(algorithms), 6), sharey='row', sharex=True,
                                 squeeze=False)
        for i, task in enumerate(algorithms):
            lines(axes[0][i], 'agree', method, task, ls='--')
            lines(axes[1][i], 'fid_ablate', method, task)
            axes[0][i].set_title(TITLES[task])
            axes[1][i].set_xlabel('Sparsity')
            for ax in axes[:, i]:
                ax.set_ylim(0, 1)
                ax.grid(True, alpha=0.3)
        axes[0][0].set_ylabel(r'1 - Fid$^-$')
        axes[1][0].set_ylabel(r'Fid$^+$')
        fig.suptitle(f'Fidelity by Task ({LABEL[method]}), matched circuit size', y=1.02)
        fig.tight_layout()
        legend_below(fig, axes, -.1)
        fig.text(0.5, -0.16, note, ha='center', fontsize=12)
        save(fig, f'fidelity_algorithms_matched_{method}{suffix}')
    return M


def matched_summary(M):
    names = {a: v[2] for a, v in ALGORITHMS.items()}
    groups = [('all', algorithms), ('weighted', WEIGHTED), ('unweighted', [t for t in algorithms if t not in WEIGHTED])]

    def vals(field, tasks, method, a):
        return [M[field][(task, m, a)][s][g] for task in tasks for m in ([method] if method else METHODS)
                for s, g in common_cells(M['char_score'], task, m)]

    all_cells = [(task, m, s, g) for task in algorithms for m in METHODS for s, g in common_cells(M['char_score'], task, m)]
    n_cells = len(all_cells)
    gs = np.array([c[3] for c in all_cells])
    L = ['', '## Matched circuit size', '',
         f'Each (task, method, seed, algorithm) curve is interpolated linearly in the pruned edge count onto '
         f'{GRID[0]}, {GRID[1]}, ..., {GRID[-1]} edges, without extrapolation. A cell is a (task, method, seed, '
         f'edge count) that all three algorithms reach: {n_cells} cells, from {gs.min()} to {gs.max()} edges '
         f'(longest path starts at 1100–1300 edges, top-K below 1000). Every algorithm is averaged over the same '
         f'cells. Figures: `figures/characterization_scores_algorithms_matched_*`, '
         f'`figures/characterization_diff_algorithms_matched_*`, `figures/fidelity_algorithms_matched_*`.', '',
         '### Characterization score', '', '| method | tasks | ' + ' | '.join(names.values()) + ' |',
         '|---|---' + '|---' * len(names) + '|']
    for method in METHODS + [None]:
        for gname, tasks in groups:
            cells = [f'{np.mean(vals("char_score", tasks, method, a)):.3f}' for a in ALGORITHMS]
            label = LABEL[method] if method else '**all methods**'
            L.append(f'| {label} | {gname} | ' + ' | '.join(cells) + ' |')
    L += ['', '### Fidelity (all tasks)', '',
          '| method | ' + ' | '.join(f'{v}: 1 − Fid⁻ / Fid⁺' for v in names.values()) + ' |',
          '|---' + '|---' * len(names) + '|']
    for method in METHODS + [None]:
        cells = [f'{np.mean(vals("agree", algorithms, method, a)):.3f} / '
                 f'{np.mean(vals("fid_ablate", algorithms, method, a)):.3f}' for a in ALGORITHMS]
        L.append(f"| {LABEL[method] if method else '**all methods**'} | " + ' | '.join(cells) + ' |')

    best = defaultdict(int)
    margin = defaultdict(list)  # algorithm -> its char score minus the better of the other two, per cell
    for task, m, s, g in all_cells:
        v = {a: M['char_score'][(task, m, a)][s][g] for a in ALGORITHMS}
        best[max(v, key=v.get)] += 1
        for a in ALGORITHMS:
            margin[a].append(v[a] - max(x for b, x in v.items() if b != a))
    L += ['', '### Best algorithm per cell', '',
          'Margin = characterization score minus the better of the other two algorithms in the same cell.', '',
          '| algorithm | cells best | mean margin when best | mean margin otherwise |', '|---|---|---|---|']
    for a in ALGORITHMS:
        mg = np.array(margin[a])
        L.append(f'| {names[a]} | {best[a]} of {n_cells} | {mg[mg > 0].mean():+.3f} | {mg[mg <= 0].mean():+.3f} |')

    L += ['', '### Per task and method (characterization score)', '',
          '| task | method | ' + ' | '.join(names.values()) + ' | cells | edge range |',
          '|---|---' + '|---' * (len(names) + 2) + '|']
    for task in algorithms:
        for m in METHODS:
            cc = common_cells(M['char_score'], task, m)
            cells = [f'{np.mean(vals("char_score", [task], m, a)):.3f}' if cc else '-' for a in ALGORITHMS]
            rng = f'{min(g for _, g in cc)}–{max(g for _, g in cc)}' if cc else '-'
            L.append(f'| {TITLES[task]} | {LABEL[m]} | ' + ' | '.join(cells) + f' | {len(cc)} | {rng} |')
    return L


def summary(rows, builds, corruption, matched_lines=()):
    seeds = sorted({r['seed'] for r in rows if r['algorithm'] != 'greedy'})
    rows = [r for r in rows if r['seed'] in seeds]
    t = table(rows)
    names = {a: v[2] for a, v in ALGORITHMS.items()}
    lines = [f'# Circuit-selection algorithms ({corruption} corruption, seeds {", ".join(map(str, seeds))})', '',
             'Rerun of `new_experiments/salsa-clrs_ablations.ipynb` with the corrected scores (|score| after summing). '
             'Top-K and longest-path circuits are grown incrementally (`run_circuit_algorithms.py`, checked against '
             'MINAR by `verify_algorithms.py`); greedy circuits are those of `run_circuits.py`. All are pruned and '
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
    lines += list(matched_lines)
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
    M = matched_figures(table(rows), rows, seeds, f'_{args.corruption}')
    summary(rows, builds, args.corruption, matched_summary(M))


if __name__ == '__main__':
    main()
