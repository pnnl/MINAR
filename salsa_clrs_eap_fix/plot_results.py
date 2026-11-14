'''
Figures and summary for the rerun (results/*.jsonl -> figures/, results/summary.md), in the style of
new_experiments/salsa-clrs_circuits.ipynb: serif 15pt, default color cycle with the notebook's markers
(Weight o, Weight Grad s, EAP ^, EAP-IG d), short task names, x = circuit sparsity after pruning,
plasma heatmaps with a shared colorbar. Library EAP / EAP-IG are dashed in the color of the corrected score.

Figures without a seed suffix are means over seeds (shaded band = min-max over seeds at each K, x = mean
sparsity); `_seed{s}` figures are single seeds.
'''
import glob
import json
import re
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import algorithms, p

# method -> (color, linestyle, marker), as in the notebook (cells 11, 12, 14)
STYLE = {
    'weight':      ('C0', '-', 'o'),
    'weight_grad': ('C1', '-', 's'),
    'EAP':         ('C2', '-', '^'),
    'EAP-IG':      ('C3', '-', 'd'),
    'EAP-lib':     ('C2', '--', '^'),
    'EAP-IG-lib':  ('C3', '--', 'd'),
}
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG',
         'EAP-lib': 'EAP (library)', 'EAP-IG-lib': 'EAP-IG (library)'}
METHODS = list(STYLE)
# |score| per sample, then summed (compare_abs_modes.py, timing): dotted, same color. The unsuffixed
# weight_grad / EAP / EAP-IG take |score| once, after summing over samples (the default).
PER_SAMPLE = ['weight_grad-per_sample', 'EAP-per_sample', 'EAP-IG-per_sample']
for _m in PER_SAMPLE:
    _base = _m[:-len('-per_sample')]
    STYLE[_m] = (STYLE[_base][0], ':', STYLE[_base][2])
    LABEL[_m] = f'{LABEL[_base]} (per graph)'
# |score| per node (pilot_per_node.py; timing only): dash-dot, same color.
PER_NODE = ['weight_grad-per_node', 'EAP-per_node', 'EAP-IG-per_node']
for _m in PER_NODE:
    _base = _m[:-len('-per_node')]
    STYLE[_m] = (STYLE[_base][0], '-.', STYLE[_base][2])
    LABEL[_m] = f'{LABEL[_base]} (per node)'
TITLES = {'bfs': 'BFS', 'dfs': 'DFS', 'dijkstra': 'Dijkstra', 'mst_prim': 'Prim', 'bellman_ford': 'B-F',
          'articulation_points': 'Art. Pts.', 'bridges': 'Bridges'}
CMAP = 'plasma'

plt.rcParams.update({'font.size': 15, 'font.family': 'serif'})


def load(pattern):
    rows = []
    for f in sorted(glob.glob(p('results', pattern))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh]
    return rows


# Layout of figures/: the main figures are the seed means without the library methods (`*_no_library`, made by
# plot_no_library.py) and the figures that never had them. The versions with the library methods go to
# figures/with_library/, and single-seed figures (`*_seed{s}`) to figures/per_seed/.
WITH_LIBRARY = re.compile(r'^(characterization_scores_(zero|random)|fidelity_circuit_ablate_vs_K|accuracy_circuit_ablate_vs_K'
                          r'|jaccard_methods_|jaccard_tasks_|zero_vs_random_by_method|jaccard_zero_vs_random'
                          r'|ablation_patch_vs_zero|timing$)')
PER_SEED = re.compile(r'_seed\d+(_no_library)?$')


def figure_dir(name):
    if PER_SEED.search(name):
        return p('figures', 'per_seed')
    if WITH_LIBRARY.match(name) and not name.endswith('_no_library'):
        return p('figures', 'with_library')
    return p('figures')


def save(fig, name):
    d = figure_dir(name)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f'{name}.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(d, f'{name}.pdf'), bbox_inches='tight')
    plt.close(fig)


def legend_below(fig, axes, offset, ncol=None):
    '''One legend under the figure with every labelled line (first occurrence of each label).'''
    seen = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen), loc='lower center', ncol=ncol or len(seen),
               bbox_to_anchor=(0.5, offset))


def table(rows, corruption):
    '''{(task, method): {K: [row per seed]}} for metric rows of one corruption.'''
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['type'] == 'metric' and r['corruption'] == corruption:
            t[(r['task'], r['method'])][r['K']].append(r)
    return t


def curve(t, task, method, field):
    Ks = sorted(t[(task, method)])
    x = np.array([np.mean([r['sparsity'] for r in t[(task, method)][K]]) for K in Ks])
    Y = [[r[field] for r in t[(task, method)][K]] for K in Ks]
    return x, np.array([np.mean(y) for y in Y]), np.array([min(y) for y in Y]), np.array([max(y) for y in Y]), \
        {len(y) for y in Y}


def heatmap_row(fig, axes, matrices, titles, ticklabels, cbar_label, fraction=.1):
    '''Notebook cell 6/7 heatmaps: plasma, vmin 0, vmax 1, rotated tick labels, one shared colorbar.'''
    for ax, M, title in zip(np.ravel(axes), matrices, titles):
        ax.imshow(np.ma.masked_invalid(M), vmin=0, vmax=1.0, cmap=CMAP)
        ax.set_title(title)
        ax.set_xticks(range(len(ticklabels)))
        ax.set_yticks(range(len(ticklabels)))
        ax.set_xticklabels(ticklabels, rotation=45, ha='right')
        ax.set_yticklabels(ticklabels)
    fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(vmin=0, vmax=1.0)), ax=axes,
                 orientation='vertical', fraction=fraction, label=cbar_label)


# ---------------------------------------------------------------------------
# Accuracy / fidelity / characterization score vs circuit size (notebook cells 11, 12, 14)
# ---------------------------------------------------------------------------
METRIC_FIGURES = [
    ('accuracy_circuit_ablate_vs_K', [('acc_circuit', None, 'Circuit Acc.'), ('acc_ablate', None, 'Ablated Acc.')], True),
    ('fidelity_circuit_ablate_vs_K', [('fid_circuit', lambda y: 1 - y, r'1 - Fid$^-$'),
                                      ('fid_ablate', None, r'Fid$^+$')], False),
    ('characterization_scores', [('char_score', None, 'Characterization\nScore')], False),
]


def metric_figures(t, suffix, xlabel_note=''):
    tasks = [task for task in algorithms if any((task, m) in t for m in METHODS)]
    seed_counts = set()
    for name, panels, model_line in METRIC_FIGURES:
        two_rows = len(panels) == 2
        fig, axes = plt.subplots(len(panels), len(tasks), figsize=(2.5 * len(tasks), 4 if two_rows else 2.5),
                                 constrained_layout=True, sharex=True, sharey=True, squeeze=False)
        for i, task in enumerate(tasks):
            for row, (field, transform, ylabel) in enumerate(panels):
                ax = axes[row][i]
                transform = transform or (lambda y: y)
                for m in METHODS:
                    if (task, m) not in t:
                        continue
                    x, y, lo, hi, counts = curve(t, task, m, field)
                    seed_counts |= counts
                    y, lo, hi = transform(y), transform(lo), transform(hi)
                    color, ls, marker = STYLE[m]
                    ax.plot(x, y, color=color, ls=ls, marker=marker, label=LABEL[m])
                    if (lo != hi).any():
                        ax.fill_between(x, np.minimum(lo, hi), np.maximum(lo, hi), color=color, alpha=0.12, lw=0)
                if model_line:
                    acc = np.mean([r['acc_model'] for m in METHODS for rs in t.get((task, m), {}).values() for r in rs])
                    ax.axhline(y=acc, color='gray', linestyle='dashed', label='Model Accuracy')
                if i == 0:
                    ax.set_ylabel(ylabel)
                ax.grid(axis='y' if two_rows else 'both', alpha=0.3)
                ax.set_ylim(0, 1.1 if two_rows else 1)
            axes[0][i].set_title(TITLES[task])
        fig.text(0.5, -0.05, 'Circuit size (sparsity)' + xlabel_note, ha='center', va='center')
        legend_below(fig, axes, -.2 if two_rows else -0.3)
        save(fig, name + suffix)
    if len(seed_counts) > 1:
        print(f'WARNING{suffix}: unequal numbers of seeds across curves: {sorted(seed_counts)}')


# ---------------------------------------------------------------------------
# Jaccard figures
# ---------------------------------------------------------------------------
def jaccard_figure(rows, corruption, K=10000):
    '''Jaccard between the circuits of different methods, per task, at K (mean over seeds).'''
    J = defaultdict(list)
    for r in rows:
        if r['type'] == 'jaccard' and r['corruption'] == corruption and r['K'] == K:
            J[(r['task'], r['method'], r['method2'])].append(r['jaccard'])
    if not J:
        return
    matrices = []
    for task in algorithms:
        M = np.full((len(METHODS), len(METHODS)), np.nan)
        for i, a in enumerate(METHODS):
            for j, b in enumerate(METHODS):
                v = J.get((task, a, b)) or J.get((task, b, a))
                M[i, j] = 1.0 if i == j else (np.mean(v) if v else np.nan)
        matrices.append(M)
    fig, axes = plt.subplots(1, len(algorithms), figsize=(3.4 * len(algorithms), 3.4), sharey=True)
    heatmap_row(fig, axes, matrices, [TITLES[t] for t in algorithms], [LABEL[m] for m in METHODS], 'Jaccard Index',
                fraction=.03)
    save(fig, f'jaccard_methods_K={K}_{corruption}')


def task_jaccard_matrix(rows, method, K, field):
    M = np.eye(len(algorithms))
    for i, a in enumerate(algorithms):
        for j, b in enumerate(algorithms):
            if i != j:
                v = [r[field] for r in rows if r['method'] == method and r['K'] == K and {r['task'], r['task2']} == {a, b}]
                M[i, j] = np.mean(v) if v else np.nan
    return M


def task_jaccard_figures(corruption, K_plot=10000):
    '''
    Notebook cell 6: weighted Jaccard between task circuits at K_plot, one panel per method (mean over seeds
    and per seed). Notebook cell 7: Jaccard between task circuits for every method (rows) and K (columns).
    '''
    rows = load(f'task_jaccard_{corruption}_seed*.jsonl')
    if not rows:
        return
    methods = [m for m in METHODS if any(r['method'] == m for r in rows)]
    ticks = [TITLES[a] for a in algorithms]
    seeds = sorted({r['seed'] for r in rows})
    for suffix, rs in [('', rows)] + [(f'_seed{s}', [r for r in rows if r['seed'] == s]) for s in seeds]:
        fig, axes = plt.subplots(1, len(methods), figsize=(10 / 3 * len(methods), 3), sharey=True)
        heatmap_row(fig, axes, [task_jaccard_matrix(rs, m, K_plot, 'weighted_jaccard') for m in methods],
                    [LABEL[m] for m in methods], ticks, 'Weighted Jaccard Index')
        save(fig, f'jaccard_tasks_K={K_plot}_{corruption}{suffix}')
    Ks = sorted({r['K'] for r in rows})
    for suffix, rs in [('', rows)] + [(f'_seed{s}', [r for r in rows if r['seed'] == s]) for s in seeds]:
        fig, axes = plt.subplots(len(methods), len(Ks), figsize=(5 * len(Ks), 4 * len(methods)), sharey=True,
                                 sharex=True, squeeze=False)
        heatmap_row(fig, axes, [task_jaccard_matrix(rs, m, K, 'jaccard') for m in methods for K in Ks],
                    [f'{LABEL[m]}, K={K}' for m in methods for K in Ks], ticks, 'Jaccard Index', fraction=.05)
        save(fig, f'jaccard_tasks_all_K_{corruption}{suffix}')


def cross_figure():
    '''Jaccard between the zero- and random-corruption circuits of the same method (mean over seeds).'''
    rows = load('cross_seed*.jsonl')
    if not rows:
        return
    C = defaultdict(lambda: defaultdict(list))
    for r in rows:
        C[(r['task'], r['method'])][r['K']].append(r['jaccard'])
    fig, axes = plt.subplots(1, len(algorithms), figsize=(2.5 * len(algorithms), 2.5), sharey=True,
                             constrained_layout=True)
    for i, (ax, task) in enumerate(zip(axes, algorithms)):
        for m in METHODS:
            if (task, m) in C:
                Ks = sorted(C[(task, m)])
                color, ls, marker = STYLE[m]
                ax.plot(Ks, [np.mean(C[(task, m)][K]) for K in Ks], color=color, ls=ls, marker=marker, label=LABEL[m])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.set_title(TITLES[task])
        ax.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
        if i == 0:
            ax.set_ylabel('Jaccard Index\n(zero vs random)')
    fig.text(0.5, -0.05, 'K (edges)', ha='center', va='center')
    legend_below(fig, axes, -0.3)
    save(fig, 'jaccard_zero_vs_random')


# ---------------------------------------------------------------------------
# Corruption comparison and timing
# ---------------------------------------------------------------------------
def zero_vs_random_figure(rows, K=10000):
    tz, tr = table(rows, 'zero'), table(rows, 'random')
    if not tr:
        return
    fields = [('char_score', 'Characterization\nScore'), ('fid_circuit', r'1 - Fid$^-$'), ('fid_ablate', r'Fid$^+$')]
    fig, axes = plt.subplots(len(fields), len(algorithms), figsize=(2.5 * len(algorithms), 3.25 * len(fields)), sharex=True,
                             sharey=True, squeeze=False, constrained_layout=True)
    width = 0.38
    for row, (field, ylabel) in enumerate(fields):
        for col, task in enumerate(algorithms):
            ax = axes[row, col]
            for k, (t, name, alpha) in enumerate([(tz, 'Zero corruption', 1.0), (tr, 'Random corruption', 0.45)]):
                vals, errs = [], []
                for m in METHODS:
                    v = [r[field] for r in t.get((task, m), {}).get(K, [])]
                    v = [1 - x for x in v] if field == 'fid_circuit' else v
                    vals.append(np.mean(v) if v else np.nan)
                    errs.append([np.mean(v) - min(v), max(v) - np.mean(v)] if v else [0, 0])
                xs = np.arange(len(METHODS)) + (k - 0.5) * width
                ax.bar(xs, vals, width, color=[STYLE[m][0] for m in METHODS], alpha=alpha,
                       hatch=None if k == 0 else '//', edgecolor='white', linewidth=0.5,
                       yerr=np.array(errs).T, error_kw={'lw': 0.8})
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels([LABEL[m] for m in METHODS], rotation=45, ha='right')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
            if row == 0:
                ax.set_title(TITLES[task])
            if col == 0:
                ax.set_ylabel(ylabel)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor='gray'),
               plt.Rectangle((0, 0), 1, 1, facecolor='gray', alpha=0.45, hatch='//', edgecolor='white')]
    fig.legend(handles, ['Zero corruption', 'Random corruption'], loc='lower center', ncol=2,
               bbox_to_anchor=(0.5, -0.08))
    fig.text(0.5, -0.1, f'K = {K}; mean and range over seeds', ha='center', va='center', fontsize=12)
    save(fig, 'zero_vs_random_by_method')


def load_timing():
    files = sorted(glob.glob(p('results', 'timing_seed*.json')))
    return [json.load(open(f)) for f in files]


def timing_figure(timings, library=True, name='timing'):
    '''library=False drops the library methods (EAP-lib, EAP-IG-lib).'''
    if not timings:
        return
    T = timings[0]
    methods = [m for m in METHODS + PER_SAMPLE + PER_NODE if any(r['method'] == m for r in T['scoring'])
               and (library or not m.endswith('-lib'))]
    tasks = [t for t in algorithms if any(r['task'] == t for r in T['scoring'])]
    ncols = 2 if T.get('circuits') else 1
    fig, axes = plt.subplots(1, ncols, figsize=(9 * ncols, 4.5), squeeze=False, constrained_layout=True)
    ax = axes[0, 0]
    width = 0.8 / len(methods)
    for k, m in enumerate(methods):
        rs = [next(r for r in T['scoring'] if r['task'] == t and r['method'] == m) for t in tasks]
        vals = np.array([r['median_s'] for r in rs])
        err = np.array([[v - min(r['times_s']), max(r['times_s']) - v] for v, r in zip(vals, rs)]).T  # min / max of repeats
        color, ls, _ = STYLE[m]
        ax.bar(np.arange(len(tasks)) + (k - (len(methods) - 1) / 2) * width, vals, width, color=color,
               hatch={'-': None, '--': '//', ':': '..', '-.': 'xx'}[ls], edgecolor='white', linewidth=0.5,
               yerr=err, error_kw={'lw': 0.8, 'capsize': 1.5, 'ecolor': 'black'}, label=LABEL[m])
    ax.set_yscale('log')
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([TITLES[t] for t in tasks], rotation=45, ha='right')
    ax.set_ylabel('Seconds per task')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=10, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.32))
    if T.get('circuits'):
        ax = axes[0, 1]
        Ks = [r['K'] for r in T['circuits']]
        ax.plot(Ks, [r['original_greedy_s'] for r in T['circuits']], marker='o', color='C7', label='Original greedy')
        ax.plot(Ks, [r['heap_greedy_s'] for r in T['circuits']], marker='s', color='C0', label='Heap greedy')
        if T.get('incremental'):
            ax.axhline(T['incremental']['greedy_order_s'], color='C2', ls='--', label='Incremental (one order, all K)')
        ax.set_yscale('log')
        ax.set_xlabel('K')
        ax.set_ylabel('Seconds per circuit')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10)
    save(fig, name)


ABS_MODES = [('', 'after\nsum', 1.0), ('-per_sample', 'per\ngraph', 0.6), ('-per_node', 'per\nnode', 0.3)]


def timing_abs_figure(timings, name='timing_abs_modes'):
    '''Total scoring time over all tasks: score method (group, color) x |score| convention (bar, tint + tick
    label). Bar = sum of per-task medians; error bar = sum of per-task min / max over repeats.'''
    if not timings:
        return
    T = timings[0]
    base = ['weight_grad', 'EAP', 'EAP-IG']
    tasks = [t for t in algorithms if any(r['task'] == t for r in T['scoring'])]

    def total(m, key):
        rs = [next(r for r in T['scoring'] if r['task'] == t and r['method'] == m) for t in tasks]
        return sum(key(r) for r in rs)

    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    width, gap = 0.8, 1.0
    xs, labels = [], []
    for g, b in enumerate(base):
        color = STYLE[b][0]
        for k, (suffix, label, alpha) in enumerate(ABS_MODES):
            m = b + suffix
            x = g * (len(ABS_MODES) + gap) + k
            med = total(m, lambda r: r['median_s'])
            lo, hi = total(m, lambda r: min(r['times_s'])), total(m, lambda r: max(r['times_s']))
            ax.bar(x, med, width, color=color, alpha=alpha, edgecolor=color, linewidth=1.2,
                   yerr=[[med - lo], [hi - med]], error_kw={'lw': 0.8, 'capsize': 2, 'ecolor': 'black'})
            ax.annotate(f'{med:.0f} s' if med >= 100 else f'{med:.1f} s', (x, hi * 1.08), ha='center',
                        va='bottom', fontsize=10)
            xs.append(x)
            labels.append(label)
        ax.text(g * (len(ABS_MODES) + gap) + (len(ABS_MODES) - 1) / 2, -0.2, LABEL[b],
                transform=ax.get_xaxis_transform(), ha='center', va='top', color=color, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yscale('log')
    ax.set_ylim(top=ax.get_ylim()[1] * 2)
    ax.set_ylabel(f'Total seconds,\nall {len(tasks)} tasks')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    save(fig, name)


def timing_summary(timings):
    if not timings:
        return []
    T = timings[0]
    lines = ['## Timing', '', f"GPU: {T['gpu']}; 128 scoring samples per task, batch 32; median of {T['repeats']} "
             f"repeats; EAP-IG with {T['ig_steps']} steps. Score computation only (calculate_scores adds "
             f"~{T.get('assign_s', float('nan')):.1f}s per task for loaders and edge-attribute assignment, the same for every method).", '',
             '| method | mean s/task | total s (7 tasks) | max peak GPU MiB |', '|---|---|---|---|']
    for m in METHODS + PER_SAMPLE + PER_NODE:
        rs = [r for r in T['scoring'] if r['method'] == m]
        if rs:
            lines.append(f"| {LABEL[m]} | {np.mean([r['median_s'] for r in rs]):.2f} | "
                         f"{np.sum([r['median_s'] for r in rs]):.1f} | {max(r['peak_mem_mib'] for r in rs):.0f} |")
    if T.get('circuits'):
        lines += ['', '| K | original greedy s | heap greedy s | speed-up |', '|---|---|---|---|']
        for r in T['circuits']:
            lines.append(f"| {r['K']} | {r['original_greedy_s']:.1f} | {r['heap_greedy_s']:.2f} | "
                         f"{r['original_greedy_s'] / r['heap_greedy_s']:.0f}x |")
        if T.get('incremental'):
            lines.append(f"\nIncremental: one greedy order {T['incremental']['greedy_order_s']:.2f}s, then all "
                         f"{len(T['circuits'])} Ks in {T['incremental']['advance_all_Ks_s']:.3f}s.")
    return lines + ['']


def summary(rows, timings=()):
    lines = ['# SALSA-CLRS circuit rerun: summary', '',
             'Mean over seeds. `char` = characterization score (fixed formula), `agree` = 1 - Fid^- '
             '(circuit agreement with the full model), `abl` = Fid^+ (1 - agreement of the ablated model). '
             'Weight Grad / EAP / EAP-IG: |score| taken once, after summing over samples (default; the per-sample '
             'variants are compared in abs_mode_summary.md).', '']
    for corruption in ['zero', 'random']:
        t = table(rows, corruption)
        if not t:
            continue
        lines += [f'## {corruption} corruption', '']
        for K in [1000, 5000, 10000]:
            lines += [f'### K = {K}', '', '| task | ' + ' | '.join(LABEL[m] for m in METHODS) + ' |',
                      '|---|' + '---|' * len(METHODS)]
            for task in algorithms:
                cells = []
                for m in METHODS:
                    rs = t.get((task, m), {}).get(K, [])
                    if rs:
                        cells.append(f"char {np.mean([r['char_score'] for r in rs]):.2f} / "
                                     f"agree {1 - np.mean([r['fid_circuit'] for r in rs]):.2f} / "
                                     f"abl {np.mean([r['fid_ablate'] for r in rs]):.2f}")
                    else:
                        cells.append('-')
                lines.append(f'| {task} | ' + ' | '.join(cells) + ' |')
            lines.append('')
        # mean characterization score over tasks and Ks
        cells = defaultdict(dict)  # (task, K, seed) -> {method: char}
        for (task, m), byK in t.items():
            for K, rs in byK.items():
                for r in rs:
                    cells[(task, K, r['seed'])][m] = r['char_score']
        present = [m for m in METHODS if any(m in c for c in cells.values())]
        complete = [c for c in cells.values() if all(m in c for m in present)]
        lines += [f'Mean characterization score over the {len(complete)} (task, K, seed) cells where all methods '
                  f'are present (of {len(cells)}):', '']
        for m in present:
            lines.append(f'- {LABEL[m]}: {np.mean([c[m] for c in complete]):.3f}')
        lines.append('')
    lines += timing_summary(list(timings))
    with open(p('results', 'summary.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--corruptions', nargs='+', default=['zero', 'random'],
                        help='corruptions with a full (task, K) grid to plot; zero-vs-random figures need both')
    args = parser.parse_args()
    os.makedirs(p('figures'), exist_ok=True)
    rows = [r for r in load('[zr]*_seed*.jsonl') if r.get('method') in METHODS and r.get('method2', METHODS[0]) in METHODS
            and r.get('corruption') in args.corruptions]
    for corruption in args.corruptions:
        t = table(rows, corruption)
        if not t:
            continue
        seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric' and r['corruption'] == corruption})
        metric_figures(t, f'_{corruption}', f'; mean and range over {len(seeds)} seeds')
        for seed in seeds:
            metric_figures(table([r for r in rows if r['seed'] == seed], corruption), f'_{corruption}_seed{seed}')
        jaccard_figure(rows, corruption)
        task_jaccard_figures(corruption)
    if {'zero', 'random'} <= set(args.corruptions):
        zero_vs_random_figure(rows)
        cross_figure()
    timings = load_timing()
    timing_figure(timings)
    timing_figure(timings, library=False, name='timing_no_library')
    timing_abs_figure(timings)
    summary(rows, timings)


if __name__ == '__main__':
    main()
