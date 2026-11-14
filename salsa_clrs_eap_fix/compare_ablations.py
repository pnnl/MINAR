'''
Zero-weight ablation (results/{corruption}_seed*.jsonl) vs corrupted-activation patching
(results/patch_{corruption}_seed*.jsonl, run_circuits.py --ablation patch) for the same greedy circuits.

  figures/ablation_patch_vs_zero_<corruption>.{pdf,png}  rows: 1 - Fid-, Fid+, characterization score;
                                                         columns: tasks; mean over seeds; solid = zero
                                                         ablation, dashed = patching; grey = empty-circuit floors
  results/ablation_summary.md                            per method: mean char. score, floor-normalized
                                                         agreement, smallest K with agreement >= 0.9

The two interventions have different floors (agreement of the empty circuit), so raw agreement and
characterization scores are not directly comparable; the summary also reports
(agreement - floor) / (1 - floor).

    python compare_ablations.py
'''
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import algorithms, p
from plot_results import LABEL, STYLE, TITLES, legend_below, save

FIG_METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
TABLE_METHODS = FIG_METHODS + ['EAP-lib', 'EAP-IG-lib']
ABLATIONS = {'zero': '', 'patch': 'patch_'}  # results file prefix
LS = {'zero': '-', 'patch': '--'}
PANELS = [(lambda r: 1 - r['fid_circuit'], r'1 - Fid$^-$'),
          (lambda r: r['fid_ablate'], r'Fid$^+$'),
          (lambda r: r['char_score'], 'Characterization' + chr(10) + 'Score')]


def load(prefix, corruption):
    rows = []
    for f in sorted(glob.glob(p('results', f'{prefix}{corruption}_seed*.jsonl'))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def tables(corruption):
    '''t[ablation][(task, method)][K][seed] = metric row; floors[ablation][task][seed] = empty-circuit agreement.'''
    t = {a: defaultdict(lambda: defaultdict(dict)) for a in ABLATIONS}
    floors = {a: defaultdict(dict) for a in ABLATIONS}
    for a, prefix in ABLATIONS.items():
        for r in load(prefix, corruption):
            if r['type'] == 'metric':
                t[a][(r['task'], r['method'])][r['K']][r['seed']] = r
    for r in load('patch_', corruption):
        if r['type'] == 'baseline':
            floors['zero'][r['task']][r['seed']] = r['agree_empty_zero']
            floors['patch'][r['task']][r['seed']] = r['agree_empty_patch']
    return t, floors


def common_Ks(t, task, m, seeds):
    '''Ks evaluated for every seed under both ablations (same circuits, so same sparsity).'''
    sets = [{K for K, by_s in t[a].get((task, m), {}).items() if all(s in by_s for s in seeds)} for a in ABLATIONS]
    return sorted(set.intersection(*sets))


def figure(corruption, t, floors, seeds):
    fig, axes = plt.subplots(3, len(algorithms), figsize=(2.5 * len(algorithms), 7), squeeze=False, sharex=True,
                             sharey=True, constrained_layout=True)
    for j, task in enumerate(algorithms):
        for i, (fn, _) in enumerate(PANELS):
            ax = axes[i, j]
            for m in FIG_METHODS:
                Ks = common_Ks(t, task, m, seeds)
                if not Ks:
                    continue
                x = [np.mean([t['zero'][(task, m)][K][s]['sparsity'] for s in seeds]) for K in Ks]
                color, _, marker = STYLE[m]
                for a in ABLATIONS:
                    y = [np.mean([fn(t[a][(task, m)][K][s]) for s in seeds]) for K in Ks]
                    ax.plot(x, y, color=color, ls=LS[a], marker=marker, markersize=4,
                            label=f'{LABEL[m]} ({"zero ablation" if a == "zero" else "patching"})')
            if i == 0:
                ax.set_title(TITLES[task])
                for a in ABLATIONS:  # agreement of the empty circuit
                    vals = [floors[a][task][s] for s in seeds if s in floors[a][task]]
                    if vals:
                        ax.axhline(np.mean(vals), color='grey', ls=LS[a], lw=1,
                                   label=f'empty circuit ({"zero ablation" if a == "zero" else "patching"})')
            ax.grid(axis='y', alpha=0.3)
            ax.set_ylim(0, 1.1)
    for i, (_, ylabel) in enumerate(PANELS):
        axes[i, 0].set_ylabel(ylabel)
    fig.text(0.5, -0.01, f'Circuit size (sparsity); {corruption} corruption; mean over seeds {seeds}',
             ha='center', va='center')
    legend_below(fig, axes, -0.27, ncol=4)
    save(fig, f'ablation_patch_vs_zero_{corruption}')


def normalized(agree, floor):
    return (agree - floor) / (1 - floor) if floor < 1 else np.nan


def summary_lines(corruption, t, floors, seeds):
    lines = [f'## {corruption} corruption (seeds {seeds})', '',
             'Empty-circuit agreement with the full model (the floor of 1 - Fid-), mean over seeds:', '',
             '| ablation | ' + ' | '.join(TITLES[a] for a in algorithms) + ' |', '|---|' + '---|' * len(algorithms)]
    for a in ABLATIONS:
        lines.append(f'| {a} | ' + ' | '.join(
            f'{np.mean(list(floors[a][task].values())):.3f}' if floors[a][task] else '-' for task in algorithms) + ' |')
    lines += ['', 'Means over tasks, Ks and seeds. Normalized agreement = (agreement - floor) / (1 - floor).', '',
              '| method | char. score zero / patch | cells patch better (worse) | agreement zero / patch | '
              'normalized agreement zero / patch | Fid+ zero / patch |', '|---|---|---|---|---|---|']
    min_K = {}
    for m in TABLE_METHODS:
        vals = defaultdict(list)
        better = worse = 0
        for task in algorithms:
            for K in common_Ks(t, task, m, seeds):
                for s in seeds:
                    rz, rp = t['zero'][(task, m)][K][s], t['patch'][(task, m)][K][s]
                    better += rp['char_score'] > rz['char_score'] + 1e-9
                    worse += rp['char_score'] < rz['char_score'] - 1e-9
                    for a, r in [('zero', rz), ('patch', rp)]:
                        agree = 1 - r['fid_circuit']
                        vals[('char', a)].append(r['char_score'])
                        vals[('agree', a)].append(agree)
                        vals[('fid+', a)].append(r['fid_ablate'])
                        if s in floors[a][task]:
                            vals[('norm', a)].append(normalized(agree, floors[a][task][s]))
            for a in ABLATIONS:  # smallest K whose seed-mean agreement reaches 0.9
                hit = [K for K in common_Ks(t, task, m, seeds)
                       if np.mean([1 - t[a][(task, m)][K][s]['fid_circuit'] for s in seeds]) >= 0.9]
                min_K[(m, task, a)] = hit[0] if hit else None
        if not vals:
            continue
        f = lambda key: f"{np.nanmean(vals[(key, 'zero')]):.3f} / {np.nanmean(vals[(key, 'patch')]):.3f}"  # noqa: E731
        lines.append(f'| {LABEL[m]} | {f("char")} | {better} ({worse}) | {f("agree")} | {f("norm")} | {f("fid+")} |')
    lines += ['', 'Smallest K (pre-pruning) with seed-mean agreement >= 0.9, zero / patch (- = not reached by '
              'the largest K):', '', '| method | ' + ' | '.join(TITLES[a] for a in algorithms) + ' |',
              '|---|' + '---|' * len(algorithms)]
    fmt = lambda K: '-' if K is None else str(K)  # noqa: E731
    for m in TABLE_METHODS:
        if any((m, task, 'zero') in min_K for task in algorithms):
            lines.append(f'| {LABEL[m]} | ' + ' | '.join(
                f"{fmt(min_K.get((m, task, 'zero')))} / {fmt(min_K.get((m, task, 'patch')))}"
                for task in algorithms) + ' |')
    return lines + ['']


def main():
    os.makedirs(p('figures'), exist_ok=True)
    lines = ['# Zero-weight ablation vs corrupted-activation patching', '',
             'Same greedy circuits (same scores and orders), evaluated two ways: edges outside the circuit '
             '(1 - Fid-) or inside it (Fid+) either have their weight zeroed or carry their message from the '
             'matching corrupted evaluation input (patching.py). Only the processor is intervened on.', '']
    for corruption in ['zero', 'random']:
        t, floors = tables(corruption)
        seeds = sorted({s for by_K in t['patch'].values() for by_s in by_K.values() for s in by_s})
        if not seeds:
            continue
        figure(corruption, t, floors, seeds)
        lines += summary_lines(corruption, t, floors, seeds)
    with open(p('results', 'ablation_summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
