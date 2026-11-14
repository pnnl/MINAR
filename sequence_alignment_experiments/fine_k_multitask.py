'''
Method comparison on a fine K grid, validation split only (README, "Configs and choices").

The main circuit runs (run_multitask_circuits.py) use a coarse K grid (..., 750, 1000, 1500, 2000, 3000, ...), so on
the sparse model every difference between methods in the smallest circuit with val agreement >= 0.9 was one grid
step. This script regrows the same circuits (the cached greedy orders, so nothing is rescored) over K = 250..3000 in
steps of 50 and evaluates them on the 200 validation pairs.

Per (task, method), evaluation stops after val agreement >= --stop at --stop_runs consecutive grid points.

    python fine_k_multitask.py --seed 0 [--config lam0.0001_a1_wb_decay --corruption zero --threads 6]
    python fine_k_multitask.py --summarize --seeds 0 1 2      # table (results/*.md) + figure
    python fine_k_multitask.py --config <cfg>_decay --seed 0 --grid wide --threads 2   # ruled-out configs

Outputs: results/multitask_fineK_{config}_{corruption}_seed{s}.jsonl (resumable),
         results/multitask_fineK_{config}_{corruption}.md, figures/multitask_fineK_{config}_{corruption}_val.{png,pdf}.
At the Ks shared with the main runs, the val agreement and circuit size must equal results/multitask_{tag}.jsonl.
'''
import argparse
import json
import os
import time

import torch

from run_multitask_circuits import (TASKS, TaskEvaluator, batches_by_steps, load_model, load_orders, p, read_rows,
                                    score_key)
from MultiTaskComputationGraph import MultiTaskDPGNNComputationGraph
from incremental_circuits import EdgeIndex, IncrementalCircuit

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']  # |score| after summing over samples (the default)
TITLES = {'lcs': 'LCS', 'sw': 'Smith-Waterman', 'nw': 'Needleman-Wunsch'}


def out_path(config, corruption, seed):
    return p('results', f'multitask_fineK_{config}_{corruption}_seed{seed}.jsonl')


WIDE = list(range(250, 2001, 50)) + list(range(2100, 5001, 100)) + list(range(5250, 12251, 250)) + [12384]


def k_grid(args):
    '''`step`: k_min..k_max in steps of k_step (the chosen model's run); `wide`: 250..2000 by 50, ..5000 by 100,
    ..12384 by 250 (ruled-out configs, whose circuits can need more than 3000 edges).'''
    return WIDE if args.grid == 'wide' else list(range(args.k_min, args.k_max + 1, args.k_step))


def grid_text(args):
    if args.grid == 'wide':
        return 'K = 250..2000 in steps of 50, 2100..5000 in steps of 100, 5250..12384 in steps of 250'
    return f'K = {args.k_min}..{args.k_max} in steps of {args.k_step}'


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device('cpu')
    model = load_model(args.config, args.seed, device)
    G = MultiTaskDPGNNComputationGraph(model)
    E = EdgeIndex(G)
    tag = f'{args.config}_seed{args.seed}_{args.corruption}'
    orders_path = p('orders', f'multitask_{tag}.pt')
    keys = sorted({score_key(m, t) for t in TASKS for m in args.methods})
    cached = torch.load(orders_path, weights_only=False)
    missing = [k for k in keys if k not in cached]
    if missing:  # load_orders would rescore; the point is to reuse the main runs' circuits
        raise SystemExit(f'greedy orders missing from {orders_path}: {missing}')
    orders = load_orders(G, orders_path, keys)
    circuits = {(t, m): IncrementalCircuit(G, orders[score_key(m, t)], E) for t in TASKS for m in args.methods}
    val = torch.load(p('data', 'val_alignments.pt'), weights_only=False)[:args.n_val]
    splits = {'val': batches_by_steps(val, device)}
    evaluators = {t: TaskEvaluator(model, G, t, splits, device) for t in TASKS}

    path = out_path(args.config, args.corruption, args.seed)
    rows = [r for r in read_rows(path) if r['type'] == 'metric']
    done = {(r['task'], r['method'], r['K']): r for r in rows}
    run_len = {}  # (task, method) -> consecutive grid points with agreement >= stop
    Ks = k_grid(args)
    base = {'config': args.config, 'seed': args.seed, 'corruption': args.corruption}
    with open(path, 'a') as out:
        for K in Ks:
            t0, n_new = time.time(), 0
            for (task, m), c in circuits.items():
                if run_len.get((task, m), 0) >= args.stop_runs:
                    continue
                c.advance(K)
                r = done.get((task, m, K))
                if r is None:
                    ev = evaluators[task].evaluate(c)
                    r = {'type': 'metric', **base, 'task': task, 'method': m, 'K': K, 'n_edges': ev['n_edges'],
                         'val': ev['val']}
                    out.write(json.dumps(r) + '\n')
                    n_new += 1
                hit = r['val']['circuit']['agreement'] >= args.stop
                run_len[(task, m)] = run_len.get((task, m), 0) + 1 if hit else 0
            out.flush()
            if n_new:
                print(f'[{tag}] K={K}: {n_new} circuits in {time.time() - t0:.1f}s', flush=True)
    check_against_main(args.config, args.corruption, args.seed, args.methods)


def check_against_main(config, corruption, seed, methods):
    '''Same circuits as the main runs: val agreement and size must match at the shared Ks.'''
    fine = {(r['task'], r['method'], r['K']): r for r in read_rows(out_path(config, corruption, seed))
            if r['type'] == 'metric'}
    main = [r for r in read_rows(p('results', f'multitask_{config}_seed{seed}_{corruption}.jsonl'))
            if r['type'] == 'metric' and r['method'] in methods]
    n, worst = 0, 0.0
    for r in main:
        f = fine.get((r['task'], r['method'], r['K']))
        if f is None:
            continue
        n += 1
        assert f['n_edges'] == r['n_edges'], (r['task'], r['method'], r['K'], f['n_edges'], r['n_edges'])
        worst = max(worst, abs(f['val']['circuit']['agreement'] - r['val']['circuit']['agreement']))
    assert n > 0, 'no shared Ks with the main run'
    assert worst < 1e-9, f'val agreement differs from the main run by {worst}'
    print(f'seed {seed}: {n} shared (task, method, K) rows match the main run (max agreement diff {worst:.1e})')


def crossing(rs, level):
    '''First (K, n_edges) with val agreement >= level, and whether agreement later drops back below it.'''
    for i, r in enumerate(rs):
        if r['val']['circuit']['agreement'] >= level:
            drops = any(x['val']['circuit']['agreement'] < level for x in rs[i + 1:])
            return r['K'], r['n_edges'], drops
    return None


def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_multitask_circuits import LABEL, STYLE

    data = {}
    for s in args.seeds:
        for r in read_rows(out_path(args.config, args.corruption, s)):
            if r['type'] == 'metric' and r['method'] in args.methods:
                data.setdefault((s, r['task'], r['method']), []).append(r)
    for v in data.values():
        v.sort(key=lambda r: r['K'])

    def cell(c):
        if c is None:
            return '-'
        return f'{c[1]}' + (' (drops)' if c[2] else '')

    L = [f'# Fine-K comparison: {args.config}, {args.corruption} corruption, validation split', '',
         f'Circuits from the cached greedy orders, {grid_text(args)}; '
         f'{args.n_val} validation pairs. Cells: circuit size (edges after pruning) at the first K whose val '
         'agreement with the full model reaches the level; "-" = not reached by K = '
         f'{k_grid(args)[-1]}; "(drops)" = agreement later falls back below the level. Evaluation of a (task, method) '
         f'stops after agreement >= {args.stop} at {args.stop_runs} consecutive Ks.', '']
    for level in [0.9, 0.99]:
        L += [f'## Val agreement >= {level}', '',
              '| task | method | ' + ' | '.join(f'seed {s}' for s in args.seeds) + ' |',
              '|---|---|' + '---|' * len(args.seeds)]
        for task in TASKS:
            for m in args.methods:
                L.append(f'| {TITLES[task]} | {LABEL[m]} | ' + ' | '.join(
                    cell(crossing(data.get((s, task, m), []), level)) for s in args.seeds) + ' |')
        L.append('')
    # smallest method per (seed, task) and comparison with Weight, at the 0.9 level (by K, the grid position)
    L += ['## Smallest circuit per seed and task (val agreement >= 0.9)', '',
          '| task | ' + ' | '.join(f'seed {s}' for s in args.seeds) + ' |', '|---|' + '---|' * len(args.seeds)]
    for task in TASKS:
        cells = []
        for s in args.seeds:
            cs = {m: crossing(data.get((s, task, m), []), 0.9) for m in args.methods}
            ok = {m: c for m, c in cs.items() if c is not None}
            if not ok:
                cells.append('-')
                continue
            best = min(c[1] for c in ok.values())
            cells.append(', '.join(LABEL[m] for m, c in ok.items() if c[1] == best) + f' ({best})')
        L.append(f'| {TITLES[task]} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Against Weight (val agreement >= 0.9; smaller / same / larger circuit, never reached)', '',
          '| method | smaller | same | larger | never reached | mean size ratio vs Weight |', '|---|---|---|---|---|---|']
    for m in args.methods:
        if m == 'weight':
            continue
        win = tie = loss = never = 0
        ratios = []
        for s in args.seeds:
            for task in TASKS:
                cw = crossing(data.get((s, task, 'weight'), []), 0.9)
                cm = crossing(data.get((s, task, m), []), 0.9)
                if cm is None:
                    never += 1
                    continue
                if cw is None:
                    win += 1
                    continue
                ratios.append(cm[1] / cw[1])
                win, tie, loss = (win + (cm[1] < cw[1]), tie + (cm[1] == cw[1]), loss + (cm[1] > cw[1]))
        mean_ratio = sum(ratios) / len(ratios) if ratios else float('nan')
        L.append(f'| {LABEL[m]} | {win} | {tie} | {loss} | {never} | {mean_ratio:.2f} |')
    L.append('')
    md = p('results', f'multitask_fineK_{args.config}_{args.corruption}.md')
    open(md, 'w').write('\n'.join(L))
    print('\n'.join(L))

    plt.rcParams.update({'font.size': 13, 'font.family': 'serif'})
    fig, axes = plt.subplots(len(args.seeds), len(TASKS), figsize=(4.2 * len(TASKS), 3.2 * len(args.seeds)),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for i, s in enumerate(args.seeds):
        for j, task in enumerate(TASKS):
            ax = axes[i, j]
            for m in args.methods:
                rs = data.get((s, task, m), [])
                if rs:
                    color, ls, marker = STYLE[m]
                    ax.plot([r['n_edges'] for r in rs], [r['val']['circuit']['agreement'] for r in rs], color=color,
                            ls=ls, lw=1.5, label=LABEL[m])
            ax.axhline(0.9, color='0.6', lw=0.8, ls='--')
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(TITLES[task])
            if j == 0:
                ax.set_ylabel(f'seed {s}\nval agreement')
            if i == len(args.seeds) - 1:
                ax.set_xlabel('Circuit size (edges)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(args.methods), bbox_to_anchor=(0.5, -0.06), frameon=False)
    for ext in ['png', 'pdf']:
        fig.savefig(p('figures', f'multitask_fineK_{args.config}_{args.corruption}_val.{ext}'), dpi=200,
                    bbox_inches='tight')
    print(f'wrote {md} and figures/multitask_fineK_{args.config}_{args.corruption}_val.{{png,pdf}}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='lam0.0001_a1_wb_decay')
    ap.add_argument('--corruption', default='zero', choices=['gap', 'random', 'zero'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--k_min', type=int, default=250)
    ap.add_argument('--k_max', type=int, default=3000)
    ap.add_argument('--k_step', type=int, default=50)
    ap.add_argument('--grid', choices=['step', 'wide'], default='step', help='see k_grid()')
    ap.add_argument('--n_val', type=int, default=200)
    ap.add_argument('--stop', type=float, default=0.999)
    ap.add_argument('--stop_runs', type=int, default=3)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args()
    summarize(args) if args.summarize else run(args)


if __name__ == '__main__':
    main()
