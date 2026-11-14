'''
Figures and summary for the multi-task circuit analysis (results/multitask_*.jsonl), in the style of
new_experiments/salsa-clrs_circuits.ipynb and ../salsa_clrs_eap_fix/plot_results.py: serif 15pt, default
color cycle with the notebook's markers (Weight o, Weight Grad s, EAP ^, EAP-IG d), legend below,
plasma heatmaps with a shared colorbar.

x = circuit size after pruning in edges, on a log axis (circuits span 25..12384 of 12384 edges, so the
notebook's linear sparsity axis would squeeze the small circuits against 1.0). Figures without a seed
suffix are means over seeds (band = min-max over seeds at each K); `_seed{s}` figures are single seeds.
Tasks stop being evaluated once every method's circuit agrees with the full model (early stopping); each
seed's stopping circuit size is marked with a grey tick on the x-axis.

    python plot_multitask_circuits.py --configs <chosen> lam0_wd0
'''
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['lcs', 'sw', 'nw']
TITLES = {'lcs': 'LCS', 'sw': 'Smith-Waterman', 'nw': 'Needleman-Wunsch'}
# method -> (color, linestyle, marker), as in the SALSA-CLRS notebook
STYLE = {'weight': ('C0', '-', 'o'), 'weight_grad': ('C1', '-', 's'), 'EAP': ('C2', '-', '^'), 'EAP-IG': ('C3', '-', 'd')}
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG'}
METHODS = list(STYLE)
# '<m>-per_sample': |score| per sample, then summed (vs |score| after summing, the default, unsuffixed)
PS_BASE = ['weight_grad', 'EAP', 'EAP-IG']
for _m in PS_BASE:
    STYLE[f'{_m}-per_sample'] = (STYLE[_m][0], ':', STYLE[_m][2])
    LABEL[f'{_m}-per_sample'] = f'{LABEL[_m]} (per sample)'
ALL_METHODS = METHODS + [f'{m}-per_sample' for m in PS_BASE]
CMAP = 'plasma'
FULL_EDGES = 12384  # shared-processor edges (MultiTaskComputationGraph)
CORRUPTIONS = ['gap', 'random', 'zero']  # zero: tokens and edge_attr zeroed; skipped where there are no results
CORRUPTION_LS = {'gap': '-', 'random': '--', 'zero': ':'}
SHORT = {'lcs': 'LCS', 'sw': 'SW', 'nw': 'NW'}  # heatmap ticks
SPLIT_NAME = {'val': 'val, lengths 2-10', 'test': 'test, lengths 10-30 (OOD)'}

# metric functions of a row and split
AGREE = (lambda r, s: r[s]['circuit']['agreement'], r'1 - Fid$^-$')
FID_ABLATE = (lambda r, s: r[s]['fid_ablate'], r'Fid$^+$')
CHAR = (lambda r, s: r[s]['char_score'], 'Characterization\nScore')
METRIC_FIGURES = [  # (file name, panels, draw model accuracy)
    ('accuracy_circuit_ablate', [(lambda r, s: r[s]['circuit']['acc'], 'Circuit Acc.'),
                                 (lambda r, s: r[s]['ablate']['acc'], 'Ablated Acc.')], True),
    ('fidelity_circuit_ablate', [AGREE, FID_ABLATE], False),
    ('characterization_scores', [CHAR], False),
]

plt.rcParams.update({'font.size': 15, 'font.family': 'serif'})


def p(*parts):
    return os.path.join(HERE, *parts)


def save(fig, name):
    fig.savefig(p('figures', f'{name}.png'), dpi=300, bbox_inches='tight')
    fig.savefig(p('figures', f'{name}.pdf'), bbox_inches='tight')
    plt.close(fig)


def legend_below(fig, axes, offset, ncol=None):
    '''One legend under the figure with every labelled line (first occurrence of each label).'''
    seen = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen), loc='lower center', ncol=ncol or len(seen),
               bbox_to_anchor=(0.5, offset))


def load(config, corruption):
    rows = []
    for f in sorted(glob.glob(p('results', f'multitask_{config}_seed*_{corruption}.jsonl'))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def by_key(rows):
    t = defaultdict(lambda: defaultdict(dict))  # (task, method) -> K -> seed -> row
    for r in rows:
        if r['type'] == 'metric':
            t[(r['task'], r['method'])][r['K']][r['seed']] = r
    return t


def common_curve(t, task, method, fn, split, seeds, nonempty=False):
    '''x = mean pruned circuit size, Y[K, seed]. nonempty=True drops Ks whose pruned circuit is empty for
    every seed (e.g. |weight| circuits whose top edges never reach an input); they cannot sit on a log axis.'''
    Ks = sorted(K for K, bys in t[(task, method)].items() if all(s in bys for s in seeds))
    x = np.array([np.mean([t[(task, method)][K][s]['n_edges'] for s in seeds]) for K in Ks])
    Y = np.array([[fn(t[(task, method)][K][s], split) for s in seeds] for K in Ks]).reshape(len(Ks), len(seeds))
    if nonempty:
        x, Y = x[x > 0], Y[x > 0]
    return x, Y


def stops(rows):
    return {(r['task'], r['seed']): r['K'] for r in rows if r['type'] == 'stop'}


def stop_ticks(ax, t, st, task, seeds):
    '''Early-stopping circuit size per seed (EAP circuit as reference), grey tick on the x-axis.'''
    for s in seeds:
        r = t.get((task, 'EAP'), {}).get(st.get((task, s)), {}).get(s)
        if r is not None and r['n_edges'] > 0:
            ax.plot([r['n_edges']], [0], marker='|', color='gray', ms=12, mew=2, clip_on=False)


# ---------------------------------------------------------------------------
# Accuracy / fidelity / characterization score vs circuit size
# ---------------------------------------------------------------------------
def metric_figures(config, corruption, split):
    rows = load(config, corruption)
    if not rows:
        return
    all_seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric'})
    st = stops(rows)
    for seeds, suffix in [(all_seeds, '')] + [([s], f'_seed{s}') for s in all_seeds]:
        t = by_key([r for r in rows if r['type'] != 'metric' or r['seed'] in seeds])
        note = f'mean and range over {len(seeds)} seeds' if len(seeds) > 1 else f'seed {seeds[0]}'
        for name, panels, model_line in METRIC_FIGURES:
            two_rows = len(panels) == 2
            fig, axes = plt.subplots(len(panels), len(TASKS), figsize=(4 * len(TASKS), 4 if two_rows else 2.8),
                                     constrained_layout=True, sharex=True, sharey=True, squeeze=False)
            for j, task in enumerate(TASKS):
                for i, (fn, ylabel) in enumerate(panels):
                    ax = axes[i][j]
                    for m in METHODS:
                        if (task, m) not in t:
                            continue
                        x, Y = common_curve(t, task, m, fn, split, seeds, nonempty=True)
                        if not len(x):
                            continue
                        color, ls, marker = STYLE[m]
                        ax.plot(x, Y.mean(1), color=color, ls=ls, marker=marker, label=LABEL[m])
                        if len(seeds) > 1:
                            ax.fill_between(x, Y.min(1), Y.max(1), color=color, alpha=0.12, lw=0)
                    if model_line:
                        accs = [r[split]['model']['acc'] for bys in t[(task, 'EAP')].values() for r in bys.values()]
                        if accs:
                            ax.axhline(y=np.mean(accs), color='gray', linestyle='dashed', label='Model Accuracy')
                    stop_ticks(ax, t, st, task, seeds)
                    ax.set_xscale('log')
                    ax.grid(axis='y' if two_rows else 'both', alpha=0.3)
                    ax.set_ylim(0, 1.1 if two_rows else 1)
                    if j == 0:
                        ax.set_ylabel(ylabel)
                axes[0][j].set_title(TITLES[task])
            fig.text(0.5, -0.05, f'Circuit size (edges); {SPLIT_NAME[split]}; {note}', ha='center', va='center')
            legend_below(fig, axes, -.2 if two_rows else -0.3)
            save(fig, f'multitask_{name}_{config}_{corruption}_{split}{suffix}')


def compare_figure(configs, corruption, split='val', methods=('weight', 'EAP', 'EAP-IG')):
    '''Circuit agreement of two configs (solid: first, dashed: second), mean over seeds.'''
    data = {c: load(c, corruption) for c in configs}
    if not all(data.values()):
        return
    fig, axes = plt.subplots(1, len(TASKS), figsize=(4 * len(TASKS), 2.8), sharey=True, constrained_layout=True)
    for ax, task in zip(axes, TASKS):
        for c, ls in zip(configs, ['-', '--']):
            t = by_key(data[c])
            seeds = sorted({r['seed'] for r in data[c] if r['type'] == 'metric'})
            for m in methods:
                if (task, m) in t:
                    x, Y = common_curve(t, task, m, AGREE[0], split, seeds, nonempty=True)
                    color, _, marker = STYLE[m]
                    ax.plot(x, Y.mean(1), color=color, ls=ls, marker=marker, label=f'{LABEL[m]} ({c})')
        ax.set_xscale('log')
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', alpha=0.3)
        ax.set_title(TITLES[task])
    axes[0].set_ylabel(AGREE[1])
    fig.text(0.5, -0.05, f'Circuit size (edges); {SPLIT_NAME[split]}; mean over seeds', ha='center', va='center')
    legend_below(fig, axes, -0.42, ncol=len(methods))
    save(fig, f'multitask_compare_{configs[0]}_vs_{configs[1]}_{corruption}_{split}')


def abs_mode_figure(config, corruption, split='val'):
    '''After-summing (solid, default) vs per-sample (dotted) absolute value; bottom row: Jaccard of the two.'''
    rows = load(config, corruption)
    if not any(r['type'] == 'metric' and r['method'].endswith('-per_sample') for r in rows):
        return
    t = by_key(rows)
    seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric'})
    jac = defaultdict(lambda: defaultdict(list))  # (task, m) -> K -> [jaccard per seed]
    for r in rows:
        if r['type'] != 'jaccard':
            continue
        for m in PS_BASE:  # either order of the pair
            if {r['method'], r.get('method2')} == {m, f'{m}-per_sample'}:
                jac[(r['task'], m)][r['K']].append(r['jaccard'])
    panels = [AGREE, FID_ABLATE, CHAR]
    fig, axes = plt.subplots(4, len(TASKS), figsize=(4 * len(TASKS), 9), squeeze=False, sharex=True, sharey=True,
                             constrained_layout=True)
    for j, task in enumerate(TASKS):
        for i, (fn, _) in enumerate(panels):
            ax = axes[i, j]
            for m in PS_BASE:
                for mm in [m, f'{m}-per_sample']:
                    if (task, mm) not in t:
                        continue
                    x, Y = common_curve(t, task, mm, fn, split, seeds, nonempty=True)
                    if len(x):
                        color, ls, marker = STYLE[mm]
                        ax.plot(x, Y.mean(1), color=color, ls=ls, marker=marker, label=LABEL[mm])
            if i == 0:
                ax.set_title(TITLES[task])
        ax = axes[3, j]
        for m in PS_BASE:  # x: mean size of the two circuits being compared
            byK = jac.get((task, m), {})
            pairs = [(K, [t[(task, mm)][K][s]['n_edges'] for mm in [m, f'{m}-per_sample'] for s in seeds])
                     for K in sorted(byK)
                     if all(s in t.get((task, mm), {}).get(K, {}) for mm in [m, f'{m}-per_sample'] for s in seeds)]
            pairs = [(K, np.mean(n)) for K, n in pairs if np.mean(n) > 0]
            if pairs:
                color, _, marker = STYLE[m]
                ax.plot([x for _, x in pairs], [np.mean(byK[K]) for K, _ in pairs], color=color, marker=marker)
        for i in range(4):
            axes[i, j].set_xscale('log')
            axes[i, j].grid(axis='y', alpha=0.3)
            axes[i, j].set_ylim(0, 1.1)
    for i, ylabel in enumerate([lbl for _, lbl in panels] + ['Jaccard Index\n(per sample\nvs after sum)']):
        axes[i, 0].set_ylabel(ylabel)
    fig.text(0.5, -0.01, f'Circuit size (edges); {SPLIT_NAME[split]}; mean over seeds {seeds}', ha='center',
             va='center')
    legend_below(fig, axes, -0.13, ncol=3)
    save(fig, f'multitask_abs_mode_{config}_{corruption}_{split}')


def corruption_figure(config, split='val', methods=('weight_grad', 'EAP', 'EAP-IG')):
    '''
    Circuit agreement per scoring corruption (gap solid, random dashed, zero dotted), mean and range over
    seeds; rows: methods, columns: tasks; grey: the |weight| circuit (corruption-independent).
    '''
    data = {c: load(config, c) for c in CORRUPTIONS}
    data = {c: rows for c, rows in data.items() if any(r['type'] == 'metric' for r in rows)}
    if len(data) < 2:
        return
    fig, axes = plt.subplots(len(methods), len(TASKS), figsize=(4 * len(TASKS), 2.6 * len(methods)), sharex=True,
                             sharey=True, squeeze=False, constrained_layout=True)
    for c, rows in data.items():
        t = by_key(rows)
        seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric'})
        for j, task in enumerate(TASKS):
            for i, m in enumerate(methods):
                ax = axes[i, j]
                if c == next(iter(data)) and (task, 'weight') in t:
                    x, Y = common_curve(t, task, 'weight', AGREE[0], split, seeds, nonempty=True)
                    ax.plot(x, Y.mean(1), color='gray', lw=1.5, label=LABEL['weight'])
                if (task, m) not in t:
                    continue
                x, Y = common_curve(t, task, m, AGREE[0], split, seeds, nonempty=True)
                color, _, marker = STYLE[m]
                ax.plot(x, Y.mean(1), color=color, ls=CORRUPTION_LS[c], marker=marker, markersize=4,
                        label=f'{c} corruption')
                if len(seeds) > 1:
                    ax.fill_between(x, Y.min(1), Y.max(1), color=color, alpha=0.08, lw=0)
    for j, task in enumerate(TASKS):
        axes[0, j].set_title(TITLES[task])
        for i, m in enumerate(methods):
            axes[i, j].set_xscale('log')
            axes[i, j].set_ylim(0, 1.1)
            axes[i, j].grid(axis='y', alpha=0.3)
            if j == 0:
                axes[i, j].set_ylabel(f'{LABEL[m]}' + chr(10) + AGREE[1])
    # legend: line styles for corruptions (black) + the weight reference
    handles = [plt.Line2D([], [], color='black', ls=CORRUPTION_LS[c], label=f'{c} corruption') for c in data]
    handles.append(plt.Line2D([], [], color='gray', lw=1.5, label=f"{LABEL['weight']} (any corruption)"))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, -0.13))
    fig.text(0.5, -0.03, f'Circuit size (edges); {SPLIT_NAME[split]}; mean and range over seeds', ha='center',
             va='center')
    save(fig, f'multitask_corruption_{config}_{split}')


def edge_attr_rank_lines(configs, methods=('weight', 'weight_grad', 'EAP', 'EAP-IG')):
    '''Where the 96 edge_attr -> message_mlp.lins.0 edges land in each greedy order (cached orders/, scored/).'''
    import torch
    lines = ['## edge_attr edges in the greedy orders', '',
             'The 96 edges from the 3 DP-direction features `edge_attr`. gap / random corruption leave edge_attr '
             'unchanged, so EAP / EAP-IG (which multiply by the clean - corrupted activation difference) score them '
             'exactly 0; zero corruption zeroes edge_attr. Means over seeds and tasks; rank is 1-based in the '
             f'greedy order of {FULL_EDGES} edges.', '',
             '| config | corruption | method | median rank | in top 2000 | score exactly 0 |', '|---|---|---|---|---|---|']
    for config in configs:
        for c in CORRUPTIONS:
            paths = sorted(glob.glob(p('orders', f'multitask_{config}_seed*_{c}.pt')))
            if not paths:
                continue
            stats = defaultdict(lambda: defaultdict(list))
            for path in paths:
                scored_path = p('scored', os.path.basename(path))
                if not os.path.exists(scored_path):
                    continue
                orders = torch.load(path, weights_only=False)
                scored = torch.load(scored_path, weights_only=False)
                edges = list(scored)  # insertion order = list(G.edges), the index space of the orders
                assert len(edges) == FULL_EDGES
                ea = [i for i, (u, _) in enumerate(edges) if u.startswith('edge_attr.')]
                for m in methods:
                    for task in TASKS:
                        key = 'weight' if m == 'weight' else f'{m}_{task}'
                        if key not in orders:
                            continue
                        rank = {e: r for r, e in enumerate(orders[key].tolist(), start=1)}
                        ranks = np.array([rank.get(i, FULL_EDGES) for i in ea])
                        stats[m]['median'].append(np.median(ranks))
                        stats[m]['top'].append(np.mean(ranks <= 2000))
                        if m != 'weight':
                            stats[m]['zero'].append(np.mean([scored[edges[i]][key] == 0 for i in ea]))
            for m in methods:
                if stats[m]['median']:
                    z = f"{np.mean(stats[m]['zero']):.2f}" if stats[m]['zero'] else '-'
                    lines.append(f"| {config} | {c} | {LABEL[m]} | {np.mean(stats[m]['median']):.0f} | "
                                 f"{np.mean(stats[m]['top']):.2f} | {z} |")
    return lines + ['']


# ---------------------------------------------------------------------------
# Task x task Jaccard (notebook cells 6 and 7)
# ---------------------------------------------------------------------------
def heatmaps(fig, axes, matrices, titles, cbar_label, fraction=.1):
    ticks = [SHORT[t] for t in TASKS]
    for ax, M, title in zip(np.ravel(axes), matrices, titles):
        ax.imshow(np.ma.masked_invalid(M), vmin=0, vmax=1.0, cmap=CMAP)
        ax.set_title(title)
        ax.set_xticks(range(len(TASKS)))
        ax.set_yticks(range(len(TASKS)))
        ax.set_xticklabels(ticks, rotation=45, ha='right')
        ax.set_yticklabels(ticks)
    fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(vmin=0, vmax=1.0)), ax=axes,
                 orientation='vertical', fraction=fraction, label=cbar_label)


def task_matrix(rows, m, K, field):
    M = np.eye(len(TASKS))
    for a, ta in enumerate(TASKS):
        for b, tb in enumerate(TASKS):
            if a != b:
                v = [r[field] for r in rows if r['method'] == m and r['K'] == K and {r['task'], r['task2']} == {ta, tb}]
                M[a, b] = np.mean(v) if v else np.nan
    return M


def task_jaccard_figures(config, corruption, K_plot=1000, Ks=(100, 250, 1000, 4000)):
    '''
    Cell 6: weighted Jaccard between task circuits at K_plot, one panel per method (mean over seeds and per
    seed). Cell 7: Jaccard between task circuits for every method (rows) and K (columns).
    '''
    rows = [r for r in load(config, corruption) if r['type'] == 'task_jaccard']
    if not rows:
        return
    have = sorted({r['K'] for r in rows})  # nearest evaluated K to each requested one
    nearest = lambda K: min(have, key=lambda k: abs(np.log(k / K)))  # noqa: E731
    K_plot, Ks = nearest(K_plot), list(dict.fromkeys(nearest(K) for K in Ks))
    methods = [m for m in METHODS if m != 'weight' and any(r['method'] == m for r in rows)]
    seeds = sorted({r['seed'] for r in rows})
    for suffix, rs in [('', rows)] + [(f'_seed{s}', [r for r in rows if r['seed'] == s]) for s in seeds]:
        fig, axes = plt.subplots(1, len(methods), figsize=(10 / 3 * len(methods), 3), sharey=True)
        heatmaps(fig, axes, [task_matrix(rs, m, K_plot, 'weighted_jaccard') for m in methods],
                 [LABEL[m] for m in methods], f'Weighted Jaccard Index\n(K={K_plot})')
        save(fig, f'multitask_task_jaccard_K={K_plot}_{config}_{corruption}{suffix}')
    fig, axes = plt.subplots(len(methods), len(Ks), figsize=(4 * len(Ks), 3.6 * len(methods)), sharex=True,
                             sharey=True, squeeze=False)
    heatmaps(fig, axes, [task_matrix(rows, m, K, 'jaccard') for m in methods for K in Ks],
             [f'{LABEL[m]}, K={K}' for m in methods for K in Ks], 'Jaccard Index', fraction=.05)
    save(fig, f'multitask_task_jaccard_all_K_{config}_{corruption}')


def summary(configs):
    lines = ['# Multi-task DPGNN: summary', '']
    sweep_path = p('metrics', 'multitask_sweep_seed0.json')
    if os.path.exists(sweep_path):
        sw = json.load(open(sweep_path))
        lines += ['## Sweep (seed 0)', '', f"Chosen: **{sw['chosen']}** ({sw['rule']}); baseline: {sw['baseline']}", '',
                  '| config | ' + ' | '.join(f'{TITLES[t]} val / test acc' for t in TASKS) +
                  ' | mean test acc | weights abs<1e-2 |', '|---|' + '---|' * (len(TASKS) + 2)]
        for r in sw['rows']:
            lines.append(f"| {r['config']} | " + ' | '.join(f"{r['val'][t]['acc']:.4f} / {r['test'][t]['acc']:.4f}"
                                                            for t in TASKS) +
                         f" | {r['mean_test_acc']:.4f} | {r['sparsity_1e-2']:.3f} |")
        lines.append('')
    wb_path = p('metrics', 'multitask_sweep_wb_seed0.json')
    if os.path.exists(wb_path):
        sw = json.load(open(wb_path))
        b = sw['baseline_row']
        # the search was stopped before its final write; the choice was made after the decay phase
        sel_path = p('metrics', 'multitask_decay_selection_seed0.json')
        if sw.get('chosen'):
            chosen = sw['chosen']
        elif os.path.exists(sel_path):
            sel = json.load(open(sel_path))
            chosen = (f"{sel['chosen']}, after a 10-epoch lr 3e-5 continuation (config {sel['chosen_decay_config']}; "
                      f"`select_decay_config.py`, README \"Configs and choices\")")
        else:
            chosen = sw['best'] + ' (search still running)'
        lines += ['## Sweep with the penalty on weights and biases (seed 0)', '',
                  f"Outward search from lam0.0001_a0.5 (`sweep_multitask_bias.py`), configs in the order they finished; "
                  f"stopped before its final step. Chosen: **{chosen}**; baseline: {sw['baseline']}"
                  f"{'; capped' if sw['capped'] else ''}{'; failed: ' + ', '.join(sw['failed']) if sw['failed'] else ''}.", '',
                  '| config | parent | ' + ' | '.join(f'{TITLES[t]} val / test acc' for t in TASKS) +
                  ' | mean test acc | weights abs<1e-2 | biases abs<1e-2 | passes | better than parent |',
                  '|---|---|' + '---|' * (len(TASKS) + 5),
                  f"| {b['config']} (baseline) | - | " + ' | '.join(f"{b['val'][t]['acc']:.4f} / {b['test'][t]['acc']:.4f}"
                                                                  for t in TASKS) +
                  f" | {b['mean_test_acc']:.4f} | {b['sparsity_1e-2']:.3f} | {b['bias_sparsity_1e-2']:.3f} | - | - |"]
        for r in sw['rows']:
            lines.append(f"| {r['config']} | {r['parent'] or '-'} | " +
                         ' | '.join(f"{r['val'][t]['acc']:.4f} / {r['test'][t]['acc']:.4f}" for t in TASKS) +
                         f" | {r['mean_test_acc']:.4f} | {r['sparsity_1e-2']:.3f} | {r['bias_sparsity_1e-2']:.3f} | "
                         f"{'yes' if r['passes'] else 'no'} | {'yes' if r.get('better_than_parent') else 'no'} |")
        lines.append('')
    for config in configs:
        for corruption in CORRUPTIONS:
            rows = load(config, corruption)
            if not rows:
                continue
            t = by_key(rows)
            seeds = sorted({r['seed'] for r in rows if r['type'] == 'metric'})
            st = stops(rows)
            lines += [f'## {config}, {corruption} corruption (seeds {seeds})', '',
                      '| task | method | min circuit size with agreement >= 0.9 (val / test) | '
                      f'best char. score (val) @ size, excluding the full graph ({FULL_EDGES}) | '
                      'early-stop K per seed |', '|---|---|---|---|---|']
            for task in TASKS:
                for m in ALL_METHODS:
                    if (task, m) not in t:
                        continue
                    cells = []
                    for split in ['val', 'test']:
                        x, Y = common_curve(t, task, m, AGREE[0], split, seeds)
                        hit = [xi for xi, y in zip(x, Y.mean(1)) if y >= 0.9]
                        cells.append(f'{hit[0]:.0f}' if hit else '-')
                    # the full graph (ablated model = empty model) scores the same for every method and Fid+ is
                    # at its ceiling almost immediately, so report the best proper sub-circuit and its size
                    xc, C = common_curve(t, task, m, CHAR[0], 'val', seeds)
                    sub = [(c, xi) for xi, c in zip(xc, C.mean(1)) if xi < FULL_EDGES - 0.5] if len(C) else []
                    best = '{:.3f} @ {:.0f}'.format(*max(sub, key=lambda cx: (round(cx[0], 3), -cx[1]))) \
                        if sub else '-'  # ties (at the ceiling) -> smallest circuit
                    stop_txt = ', '.join(str(st.get((task, s), '-')) for s in seeds)
                    lines.append(f'| {TITLES[task]} | {LABEL[m]} | {cells[0]} / {cells[1]} | {best} | {stop_txt} |')
            lines.append('')
    lines += edge_attr_rank_lines(configs)
    with open(p('results', 'multitask_summary.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configs', nargs='+', required=True, help='e.g. <chosen> lam0_wd0')
    args = parser.parse_args()
    os.makedirs(p('figures'), exist_ok=True)
    for config in args.configs:
        for corruption in CORRUPTIONS:
            for split in ['val', 'test']:
                metric_figures(config, corruption, split)
                abs_mode_figure(config, corruption, split)
            task_jaccard_figures(config, corruption)
        for split in ['val', 'test']:
            corruption_figure(config, split)
    if len(args.configs) >= 2:
        for corruption in CORRUPTIONS:
            for split in ['val', 'test']:
                compare_figure(args.configs[:2], corruption, split)
    summary(args.configs)


if __name__ == '__main__':
    main()
