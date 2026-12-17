'''
Figures and summary table of the MSE-only edits (nw_blowup_edits.py, stage edit), per NW seed.

  compute  MSE on test pairs 0-99 and on the held-out test pairs 100-199 (all 100) after each kept edge of each
           method's walk -> metrics/nw_mse1x_k100_walks.json
  plot     figures/nw_seed<s>_mse1x_k100_walk_{test,heldout}[_small,_column]: val MSE (linear) and test or held-out MSE
           (log) against the number of edges ablated, one line per method, the original model dashed
           (SALSA-CLRS plot style: serif, default color cycle, legend below). Full size 12 x 4.4 in; _small
           6.5 x 2.5 in; _column 3.3 in wide with the panels stacked.
           results/nw_mse1x_k100_summary.md: per seed and method, edges kept, blown pairs left, val / test / held-out MSE.

    python plot_nw_blowup_edits.py [--stages compute plot] [--seed 4 1]
'''
import argparse
import json

import torch

import nw_blowup_edits as N
from common import batches, outputs, p, read_rows, short
from computation_graph import split_metrics
from incremental_circuits import EdgeIndex, masked  # noqa: E402 (salsa_clrs_eap_fix, on sys.path via computation_graph)

TAG = f'mse1x_k{N.K_MAX}'
CACHE = p('metrics', f'nw_{TAG}_walks.json')
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG'}
STYLE = {'weight': ('C0', 'o'), 'weight_grad': ('C1', 's'), 'EAP': ('C2', '^'), 'EAP-IG': ('C3', 'd')}
RC = {'font.size': 15, 'font.family': 'serif'}


def walk(seed, m):
    '''Kept step rows and the set row of one method's walk.'''
    rows = [r for r in read_rows(N.paths(seed)['edits']) if r['method'] == m]
    sets = [r for r in rows if r['type'] == 'set']
    assert len(sets) == 1, (seed, m, len(sets))
    kept = [r for r in rows if r['type'] == 'step' and r['kept']]
    assert [r['edge'] for r in kept] == sets[0]['edges'], (seed, m)
    return kept, sets[0]


def compute(seeds, threads):
    torch.set_num_threads(threads)
    test, _ = N.load_data()
    bss = {'test_mse': batches(test, list(range(100))), 'heldout_mse': batches(test, list(range(100, 200)))}
    out = {}
    for seed in seeds:
        model, G = N.graph(seed)
        E = EdgeIndex(G)

        def mse(es):
            mm = E.empty_masks()
            for e in es:
                name, i, j = E.entries[tuple(e)]
                mm[name][i, j] = 1.0
            with torch.no_grad(), masked(G, mm, 'ablate', N.DEVICE):
                return {k: split_metrics(outputs(model, bs, N.TASK), [b for b, _ in bs], N.TASK)['mse']
                        for k, bs in bss.items()}
        m0 = mse([])
        out[str(seed)] = {}
        for m in N.METHODS:
            kept, s = walk(seed, m)
            ms = [m0] + [mse([r['edge'] for r in kept[:i + 1]]) for i in range(len(kept))]
            out[str(seed)][m] = {k: [x[k] for x in ms] for k in bss}
            print(f"seed {seed} {m}: {len(kept)} edges, test MSE {m0['test_mse']:.4g} -> {ms[-1]['test_mse']:.4g}, "
                  f"held-out MSE {m0['heldout_mse']:.4g} -> {ms[-1]['heldout_mse']:.4g}", flush=True)
        assert mse([]) == m0  # the weights are restored
    json.dump(out, open(CACHE, 'w'), indent=1)
    print('wrote', CACHE)


def plot_walk(seed, W, plt, heldout=False, size='full'):
    '''Val MSE (linear) and test or held-out MSE (log) along each method's walk.'''
    small, column = size == 'small', size == 'column'
    base = [r for r in read_rows(N.paths(seed)['circuits']) if r['method'] == 'none'][0]
    o = base['val']['mse']
    rc = {**RC, 'font.size': 8 if column else 10 if small else 15}
    with plt.rc_context(rc):
        if column:
            fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.6), sharex=True)
        else:
            fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5) if small else (12, 4.4), sharex=True)
        for m in N.METHODS:
            kept, _ = walk(seed, m)
            val = [o] + [r['val']['mse'] for r in kept]
            right = W[str(seed)][m]['heldout_mse' if heldout else 'test_mse']
            assert len(right) == len(val), (seed, m, len(right), len(val))
            color, marker = STYLE[m]
            # EAP-IG is drawn hollow: its walk can coincide with EAP's
            kw = dict(color=color, marker=marker, mfc='none' if m == 'EAP-IG' else color, label=LABEL[m],
                      mew=0.8 if column else 1 if small else 1.5,
                      **(dict(ms=3, lw=1) if column else dict(ms=4, lw=1.2) if small else {}))
            axes[0].plot(range(len(val)), val, **kw)
            axes[1].plot(range(len(right)), right, **kw)
        axes[0].axhline(o, color='gray', linestyle='dashed', label='Original model')
        axes[1].axhline(right[0], color='gray', linestyle='dashed')  # every walk starts at the original model
        axes[1].set_yscale('log')
        lo, hi = axes[1].get_ylim()
        if hi / lo < 100:  # under two decades: label 1-2-5 ticks, not only the powers of ten
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
            axes[1].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
            axes[1].yaxis.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel('Val MSE')
        axes[1].set_ylabel('Held-out test MSE' if heldout else 'Test MSE')
        for ax in axes:
            if not column or ax is axes[-1]:
                ax.set_xlabel('Edges ablated')
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        fig.tight_layout()
        handles, labels = axes[0].get_legend_handles_labels()
        if column:
            fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False,
                       fontsize=7, handlelength=1.6, columnspacing=1.0)
        else:
            fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.12 if small else -0.1),
                       frameon=False, fontsize=8.5 if small else 12, handlelength=1.6 if small else None,
                       columnspacing=1.0 if small else None)
        name = f"nw_seed{seed}_{TAG}_walk_{'heldout' if heldout else 'test'}{'' if size == 'full' else '_' + size}"
        for ext in ('png', 'pdf'):
            fig.savefig(p('figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'wrote figures/{name}.{{png,pdf}}')


def summary(seeds, W):
    lines = ['# NW blow-up fixes under the MSE-only rule', '',
             'Single-edge walks within each method\'s identified circuit (blown-pair scores; the first K <= '
             f'{N.K_MAX} whose greedy circuit leaves no blown pair, else K = {N.K_MAX}); an edge is kept when val '
             'MSE stays <= 1x the original model\'s and the blow-up on the scoring pairs shrinks. Blown left = blown '
             'pairs among the scoring test pairs 0-99 + the held-out test pairs 100-199. Test MSE on pairs 0-99; '
             'held-out MSE on pairs 100-199 (all 100, never used for selection). Generated by plot_nw_blowup_edits.py.',
             '']
    for seed in seeds:
        info = json.load(open(N.paths(seed)['info']))
        base = [r for r in read_rows(N.paths(seed)['circuits']) if r['method'] == 'none'][0]
        w0 = W[str(seed)][N.METHODS[0]]
        lines += [f'## Seed {seed}', '',
                  '| Method | Circuit K (edges) | Edges kept | Which (up to 4) | Blown left | Fixes | Val MSE | Test MSE '
                  '| Held-out MSE |',
                  '|---|---|---|---|---|---|---|---|---|',
                  f"| Original | | 0 | | {len(info['scoring'])} + {len(info['heldout'])} | | {base['val']['mse']:.3f} | "
                  f"{w0['test_mse'][0]:.4g} | {w0['heldout_mse'][0]:.4g} |"]
        for m in N.METHODS:
            _, s = walk(seed, m)
            w = W[str(seed)][m]
            edges = ', '.join(f'{short(a)}→{short(b)}' for a, b in s['edges']) if len(s['edges']) <= 4 else '…'
            lines.append(f"| {LABEL[m]} | {s['circuit_K']} ({s['circuit_edges']}) | {len(s['edges'])} | {edges} | {s['scoring']['n_blown']} + "
                         f"{s['heldout']['n_blown']} | {'yes' if s['fixes'] else 'no'} | {s['val']['mse']:.3f} | "
                         f"{w['test_mse'][-1]:.4g} | {w['heldout_mse'][-1]:.4g} |")
        lines.append('')
    open(p('results', f'nw_{TAG}_summary.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print(f'wrote results/nw_{TAG}_summary.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stages', nargs='+', default=['compute', 'plot'], choices=['compute', 'plot'])
    parser.add_argument('--seed', type=int, nargs='+', default=N.SEEDS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if 'compute' in args.stages:
        compute(args.seed, args.threads)
    if 'plot' in args.stages:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        W = json.load(open(CACHE))
        for seed in args.seed:
            for heldout in (False, True):
                for size in ('full', 'small', 'column'):
                    plot_walk(seed, W, plt, heldout, size)
        summary(args.seed, W)


if __name__ == '__main__':
    main()
