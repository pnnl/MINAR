'''
Figures and tables for the comparisons that were rerun at K = 10000 only after addition edges became
connectors (run_destination_membership.sh: weighted tasks; run_k10000_unweighted.sh: unweighted tasks).
Every figure has one panel per task plus a mean over tasks; bars are means over seeds, error bars the range
over seeds. Style as plot_results.py (method colors C0-C3; library methods share the corrected score's color).

  figures/zero_vs_random_by_method.{png,pdf}        zero vs random corruption (plot_results.py)
  figures/jaccard_zero_vs_random_K10000.{png,pdf}   Jaccard between the zero- and random-scored circuits
  figures/ablation_patch_vs_zero_K10000_<c>.*       zero-weight ablation vs corrupted-activation patching;
                                                    grey lines = empty-circuit agreement (floor)
  figures/abs_mode_K10000_<c>.*                     |score| after summing vs per graph, and the Jaccard
                                                    index between the two circuits
  results/k10000_summary.md                         the same comparisons as tables (weighted / unweighted /
                                                    all tasks)

The per-node |score| pilot (seeds 0–2, zero corruption) has its own figure: plot_pilot_per_node.py.

    python plot_k10000.py
'''
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import algorithms, build_graph, build_model, p
from incremental_circuits import EdgeIndex, IncrementalCircuit
from plot_results import LABEL, STYLE, TITLES, load, save, zero_vs_random_figure
from run_circuits import jaccard, score_key

K = 10000
SEEDS = [0, 1, 2]
WEIGHTED = ['dijkstra', 'mst_prim', 'bellman_ford']
UNWEIGHTED = [t for t in algorithms if t not in WEIGHTED]
METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'EAP-lib', 'EAP-IG-lib']
BASE = ['weight_grad', 'EAP', 'EAP-IG']
PANELS = algorithms + ['mean']
TITLE = dict(TITLES, mean='Mean')
FIELDS = [('char_score', 'Characterization\nScore'), ('agree', r'1 - Fid$^-$'), ('fid_ablate', r'Fid$^+$')]


def ps(m):
    return f'{m}-per_sample'


def value(r, field):
    return 1 - r['fid_circuit'] if field == 'agree' else r[field]


def metric_table(prefix, corruption):
    '''{(task, method): {seed: row}} at K'''
    t = defaultdict(dict)
    for r in load(f'{prefix}{corruption}_seed*.jsonl'):
        if r['type'] == 'metric' and r['K'] == K:
            t[(r['task'], r['method'])][r['seed']] = r
    return t


def floors(corruption):
    '''{ablation: {task: {seed: empty-circuit agreement}}} from the patching baseline rows.'''
    f = {'zero': defaultdict(dict), 'patch': defaultdict(dict)}
    for r in load(f'patch_{corruption}_seed*.jsonl'):
        if r['type'] == 'baseline':
            f['zero'][r['task']][r['seed']] = r['agree_empty_zero']
            f['patch'][r['task']][r['seed']] = r['agree_empty_patch']
    return f


def per_seed(get, task):
    '''{seed: value} for one task, or for the mean over tasks (only seeds present for every task).'''
    if task != 'mean':
        return get(task)
    by_task = [get(t) for t in algorithms]
    seeds = [s for s in SEEDS if all(s in d for d in by_task)]
    return {s: np.mean([d[s] for d in by_task]) for s in seeds} if all(by_task) else {}


def stat(d):
    if not d:
        return np.nan, (0, 0)
    v = np.array(list(d.values()))
    return v.mean(), (v.mean() - v.min(), v.max() - v.mean())


def paired_bars(ax, methods, getters, alphas=(1.0, 0.45), hatches=(None, '//')):
    '''One bar per getter and method (getters[k](method) -> {seed: value}), side by side.'''
    width = 0.8 / len(getters)
    for k, get in enumerate(getters):
        vals, errs = zip(*(stat(get(m)) for m in methods))
        xs = np.arange(len(methods)) + (k - (len(getters) - 1) / 2) * width
        colors = [STYLE[m][0] for m in methods]
        ax.bar(xs, vals, width, color=colors, alpha=alphas[k], hatch=hatches[k], edgecolor='white', linewidth=0.5,
               yerr=np.array(errs).T, error_kw={'lw': 0.8})
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LABEL[m] for m in methods], rotation=45, ha='right')


def grid_figure(n_rows, methods, row_labels, draw, legend, name, note, height=3.1):
    fig, axes = plt.subplots(n_rows, len(PANELS), figsize=(2.6 * len(PANELS), height * n_rows + 0.5), sharex=True,
                             sharey=True, squeeze=False, constrained_layout=True)
    for row in range(n_rows):
        for col, task in enumerate(PANELS):
            ax = axes[row, col]
            draw(ax, row, task)
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(TITLE[task], fontweight='bold' if task == 'mean' else None)
            if col == 0:
                ax.set_ylabel(row_labels[row])
    handles, labels = legend
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, -0.06 * 4 / (n_rows + 1)))
    fig.text(0.5, -0.09 * 4 / (n_rows + 1), note, ha='center', va='center', fontsize=12)
    save(fig, name)


def swatches(labels, alphas=(1.0, 0.45), hatches=(None, '//')):
    return ([plt.Rectangle((0, 0), 1, 1, facecolor='gray', alpha=a, hatch=h, edgecolor='white')
             for a, h in zip(alphas, hatches)], labels)


# ---------------------------------------------------------------------------
def patch_figure(corruption):
    tz, tp, fl = metric_table('', corruption), metric_table('patch_', corruption), floors(corruption)

    def draw(ax, row, task):
        field = FIELDS[row][0]
        getters = [lambda m, t=t: per_seed(lambda task_: {s: value(r, field) for s, r in t.get((task_, m), {}).items()},
                                           task) for t in (tz, tp)]
        paired_bars(ax, METHODS, getters, hatches=(None, None))
        if field == 'agree':
            for a, ls in [('zero', '-'), ('patch', '--')]:
                v, _ = stat(per_seed(lambda task_: fl[a].get(task_, {}), task))
                if not np.isnan(v):
                    ax.axhline(v, color='grey', ls=ls, lw=1.2)
    h, l = swatches(['Zero ablation', 'Patching'], hatches=(None, None))
    h += [plt.Line2D([], [], color='grey', ls='-'), plt.Line2D([], [], color='grey', ls='--')]
    l += ['Empty circuit (zero ablation)', 'Empty circuit (patching)']
    grid_figure(3, METHODS, [f[1] for f in FIELDS], draw, (h, l), f'ablation_patch_vs_zero_K10000_{corruption}',
                '')  # no caption line; the corruption is in the file name


def circuits_at_K(seed, corruption, keys):
    model = build_model(seed, torch.device('cpu'))
    G = build_graph(model)
    E = EdgeIndex(G)
    edges = list(G.edges)
    cache = torch.load(p('orders', f'{corruption}_seed{seed}.pt'), weights_only=False)
    return G, {k: IncrementalCircuit(G, [edges[i] for i in cache[k].tolist()], E).advance(K) for k in keys if k in cache}


def abs_jaccard(corruption):
    '''{(task, method): {seed: Jaccard(after, per graph)}} at K'''
    J = defaultdict(dict)
    for seed in SEEDS:
        keys = [score_key(m, t) for t in algorithms for b in BASE for m in (b, ps(b))]
        G, cs = circuits_at_K(seed, corruption, keys)
        for t in algorithms:
            for b in BASE:
                k1, k2 = score_key(b, t), score_key(ps(b), t)
                if k1 in cs and k2 in cs:
                    J[(t, b)][seed] = jaccard(cs[k1], cs[k2], G)[0]
    return J


def abs_figure(corruption, J):
    tz = metric_table('', corruption)

    def draw(ax, row, task):
        if row < 3:
            field = FIELDS[row][0]
            getters = [lambda m, mm=mm: per_seed(
                lambda task_: {s: value(r, field) for s, r in tz.get((task_, mm(m)), {}).items()}, task)
                for mm in (lambda m: m, ps)]
            paired_bars(ax, BASE, getters)
        else:
            paired_bars(ax, BASE, [lambda m: per_seed(lambda task_: J.get((task_, m), {}), task)], alphas=(0.8,),
                        hatches=('xx',))
    h, l = swatches(['|score| after summing (default)', '|score| per graph'])
    grid_figure(4, BASE, [f[1] for f in FIELDS] + ['Jaccard Index\n(after vs\nper graph)'], draw, (h, l),
                f'abs_mode_K10000_{corruption}', f'K = {K}; {corruption} corruption; mean and range over seeds {SEEDS}',
                height=2.8)


def cross_jaccard():
    '''{(task, method): {seed: Jaccard(zero-scored, random-scored circuit)}} at K'''
    C = defaultdict(dict)
    for r in load('cross_seed*.jsonl'):
        if r['K'] == K:
            C[(r['task'], r['method'])][r['seed']] = r['jaccard']
    return C


def cross_figure(C):
    methods = METHODS[1:]
    fig, ax = plt.subplots(figsize=(13, 4), constrained_layout=True)
    width = 0.8 / len(methods)
    x = np.arange(len(PANELS), dtype=float)
    x[-1] += 0.5
    for i, m in enumerate(methods):
        vals, errs = zip(*(stat(per_seed(lambda task_: C.get((task_, m), {}), task)) for task in PANELS))
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, vals, width, color=STYLE[m][0],
               hatch='//' if m.endswith('-lib') else None, edgecolor='white', linewidth=0.5,
               yerr=np.array(errs).T, error_kw={'lw': 0.8}, label=LABEL[m])
    ax.axvline((x[-2] + x[-1]) / 2, color='grey', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([TITLE[t] for t in PANELS])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Jaccard Index\n(zero vs random)')
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    fig.legend(loc='lower center', ncol=len(methods), bbox_to_anchor=(0.5, -0.13), fontsize=12)
    fig.text(0.5, -0.2, f'K = {K}; mean and range over seeds {SEEDS}', ha='center', va='center', fontsize=12)
    save(fig, 'jaccard_zero_vs_random_K10000')


# ---------------------------------------------------------------------------
def group_mean(get, tasks):
    v = [x for t in tasks for x in get(t).values()]
    return np.mean(v) if v else np.nan


GROUPS = [('weighted', WEIGHTED), ('unweighted', UNWEIGHTED), ('all', algorithms)]


def summary(J_abs, C):
    f3 = lambda x: '-' if np.isnan(x) else f'{x:.3f}'  # noqa: E731
    L = ['# Comparisons at K = 10000, all tasks', '',
         'Means over seeds 0–2 and the tasks of each group (weighted = Dijkstra, Prim, Bellman-Ford). '
         'Addition edges are connectors. `char` = characterization score, `agree` = 1 − Fid⁻, '
         '`Fid⁺` = Fid⁺. Figures: `figures/*K10000*` and `figures/zero_vs_random_by_method_no_library` (with the library methods: `figures/with_library/`).', '']
    rows = {c: metric_table('', c) for c in ('zero', 'random')}
    patch = {c: metric_table('patch_', c) for c in ('zero', 'random')}

    def get(t, m, field):
        return lambda task: {s: value(r, field) for s, r in t.get((task, m), {}).items()}

    # Overview with seed noise: each seed's mean over the 7 tasks, then mean ± SD (ddof=1) over seeds; comparisons
    # as seed-paired differences (other − default within each seed), mean ± SD.
    def seed_means(t, m):
        return per_seed(get(t, m, 'char_score'), 'mean')

    def pm(d):
        v = np.array(list(d.values()))
        return f'{v.mean():.3f} ± {v.std(ddof=1):.3f}'

    def paired(a, b):
        v = np.array([b[s] - a[s] for s in a if s in b])
        return f'{np.mean(list(b.values())):.3f} (Δ {v.mean():+.3f} ± {v.std(ddof=1):.3f})'

    L += ['## Overview with seed noise', '',
          'Characterization score over all tasks: each seed\'s mean over the 7 tasks, then mean ± SD over seeds '
          '0–2. The comparison columns give the alternative\'s mean and, in brackets, the seed-paired difference '
          'from the default (same corruption, zero ablation, |score| after summing) ± SD. Seed 2 scores highest for '
          'every method, so much of the absolute SD is a shared seed offset; the paired SD is the noise that '
          'applies to a comparison.', '',
          '| method | zero corruption | random corruption | random − zero | patching (zero corr.) | '
          'patching (random corr.) | per graph (zero corr.) | per graph (random corr.) | per node (zero corr.) |',
          '|---' * 9 + '|']
    node = defaultdict(lambda: defaultdict(dict))  # method -> seed -> task -> per-node char (pilot_per_node.py)
    if os.path.exists(p('results', 'pilot_per_node.jsonl')):
        for r in map(json.loads, open(p('results', 'pilot_per_node.jsonl'))):
            if r['K'] == K:
                node[r['method']][r.get('seed', 0)][r['task']] = r['char_node']
    node = {m: {s: np.mean(list(v.values())) for s, v in d.items() if set(v) == set(algorithms)}
            for m, d in node.items()}
    for m in METHODS:
        z, r = seed_means(rows['zero'], m), seed_means(rows['random'], m)
        d = np.array([r[s] - z[s] for s in z])
        cells = [pm(z), pm(r), f'{d.mean():+.3f} ± {d.std(ddof=1):.3f}',
                 paired(z, seed_means(patch['zero'], m)), paired(r, seed_means(patch['random'], m))]
        cells += [paired(z, seed_means(rows['zero'], ps(m))), paired(r, seed_means(rows['random'], ps(m)))] \
            if m in BASE else ['', '']
        cells.append(paired(z, node[m]) if node.get(m) else '')
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    L.append('')

    L += ['## Zero vs random corruption', '', 'char, zero / random corruption; Jaccard between the two circuits.', '',
          '| method | ' + ' | '.join(f'{g} char' for g, _ in GROUPS) + ' | ' +
          ' | '.join(f'{g} Jaccard' for g, _ in GROUPS) + ' |', '|---' * (2 * len(GROUPS) + 1) + '|']
    for m in METHODS:
        cells = [f"{f3(group_mean(get(rows['zero'], m, 'char_score'), ts))} / "
                 f"{f3(group_mean(get(rows['random'], m, 'char_score'), ts))}" for _, ts in GROUPS]
        cells += ['-' if m == 'weight' else f3(group_mean(lambda task: C.get((task, m), {}), ts)) for _, ts in GROUPS]
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    tasks_mean = algorithms + ['mean']
    title = lambda t: '**mean**' if t == 'mean' else TITLES[t]  # noqa: E731
    char = lambda c, m, t: group_mean(get(rows[c], m, 'char_score'), algorithms if t == 'mean' else [t])  # noqa: E731
    L += ['', 'Per task, char zero / random corruption:', '',
          '| method | ' + ' | '.join(title(t) for t in tasks_mean) + ' |', '|---' * (len(tasks_mean) + 1) + '|']
    for m in METHODS:
        L.append(f'| {LABEL[m]} | ' + ' | '.join(f"{f3(char('zero', m, t))} / {f3(char('random', m, t))}"
                                                  for t in tasks_mean) + ' |')
    L += ['', 'Per task, Jaccard between the zero- and random-corruption circuits:', '',
          '| method | ' + ' | '.join(title(t) for t in tasks_mean) + ' |', '|---' * (len(tasks_mean) + 1) + '|']
    for m in METHODS[1:]:
        L.append(f'| {LABEL[m]} | ' + ' | '.join(
            f3(group_mean(lambda task: C.get((task, m), {}), algorithms if t == 'mean' else [t])) for t in tasks_mean)
            + ' |')
    L.append('')

    L += ['## Fixed vs library EAP and EAP-IG', '',
          'char, fixed / library (Δ = fixed − library), per task.', '']
    for c in ('zero', 'random'):
        L += [f'{c.capitalize()} corruption:', '',
              '| task | EAP: fixed / library | Δ | EAP-IG: fixed / library | Δ |', '|---|---|---|---|---|']
        for t in tasks_mean:
            cells = []
            for m in ('EAP', 'EAP-IG'):
                a, b = char(c, m, t), char(c, f'{m}-lib', t)
                cells += [f'{f3(a)} / {f3(b)}', f'{a - b:+.3f}']
            L.append(f'| {title(t)} | ' + ' | '.join(cells) + ' |')
        L.append('')

    for c in ('zero', 'random'):
        fl = floors(c)
        L += [f'## Zero ablation vs patching, {c} corruption', '',
              'zero ablation → patching. Normalized agreement = (agree − floor) / (1 − floor), floor = '
              'empty-circuit agreement under the same intervention.', '',
              '| method | ' + ' | '.join(f'{g} char' for g, _ in GROUPS) + ' | ' +
              ' | '.join(f'{g} agree' for g, _ in GROUPS) + ' | all normalized agree | all Fid⁺ |',
              '|---' * (2 * len(GROUPS) + 3) + '|']
        for m in METHODS:
            cells = []
            for field in ('char_score', 'agree'):
                cells += [f"{f3(group_mean(get(rows[c], m, field), ts))} → {f3(group_mean(get(patch[c], m, field), ts))}"
                          for _, ts in GROUPS]
            norm = []
            for a, t in (('zero', rows[c]), ('patch', patch[c])):
                v = [(value(r, 'agree') - fl[a][task][s]) / (1 - fl[a][task][s])
                     for task in algorithms for s, r in t.get((task, m), {}).items() if s in fl[a].get(task, {})]
                norm.append(np.mean(v) if v else np.nan)
            cells.append(f'{f3(norm[0])} → {f3(norm[1])}')
            cells.append(f"{f3(group_mean(get(rows[c], m, 'fid_ablate'), algorithms))} → "
                         f"{f3(group_mean(get(patch[c], m, 'fid_ablate'), algorithms))}")
            L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
        L += ['', 'Per task, char zero ablation → patching:', '',
              '| method | ' + ' | '.join(TITLES[t] for t in algorithms) + ' |', '|---' * (len(algorithms) + 1) + '|']
        for m in METHODS:
            L.append(f'| {LABEL[m]} | ' + ' | '.join(
                f"{f3(group_mean(get(rows[c], m, 'char_score'), [t]))} → {f3(group_mean(get(patch[c], m, 'char_score'), [t]))}"
                for t in algorithms) + ' |')
        L.append('')

    for c in ('zero', 'random'):
        L += [f'## |score| after summing vs per graph, {c} corruption', '',
              'char after summing → per graph; Jaccard between the two circuits.', '',
              '| method | ' + ' | '.join(f'{g} char' for g, _ in GROUPS) + ' | ' +
              ' | '.join(f'{g} Jaccard' for g, _ in GROUPS) + ' |', '|---' * (2 * len(GROUPS) + 1) + '|']
        for b in BASE:
            cells = [f"{f3(group_mean(get(rows[c], b, 'char_score'), ts))} → "
                     f"{f3(group_mean(get(rows[c], ps(b), 'char_score'), ts))}" for _, ts in GROUPS]
            cells += [f3(group_mean(lambda task: J_abs[c].get((task, b), {}), ts)) for _, ts in GROUPS]
            L.append(f'| {LABEL[b]} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['Per-node |score| (seeds 0–2, zero corruption): `results/pilot_per_node.md`, '
          '`figures/pilot_abs_mode_K10000`.', '']
    with open(p('results', 'k10000_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L).encode('ascii', 'replace').decode())


def main():
    os.makedirs(p('figures'), exist_ok=True)
    rows = [r for r in load('[zr]*_seed*.jsonl') if r.get('method') in METHODS and r.get('method2', METHODS[0]) in METHODS]
    zero_vs_random_figure(rows, K)
    C = cross_jaccard()
    cross_figure(C)
    J_abs = {}
    for c in ('zero', 'random'):
        patch_figure(c)
        J_abs[c] = abs_jaccard(c)
        abs_figure(c, J_abs[c])
    summary(J_abs, C)


if __name__ == '__main__':
    main()
