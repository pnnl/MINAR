'''
MSE between each circuit's output and the full model's output (mse_vs_model) against K, val and test, for two or
more configs (README, "Configs and choices" -> "Ruled-out configs"). Read from the main circuit runs
(results/multitask_{config}_seed{seed}_{corruption}.jsonl, standard K grid); nothing is recomputed.

A task stops being evaluated once every method's circuit reaches agreement >= 0.999 on val and test, so a curve ends
at that K. The full graph (K = 12384) equals the model, MSE 0, which a log axis cannot show; zeros are left out.

    python plot_circuit_mse_vs_K.py --configs lam0.0001_a0.5_wb_decay lam0.0001_a1_wb_decay --seed 0
    -> figures/multitask_circuit_mse_vs_K_seed0_zero.{png,pdf}
'''
import argparse

from run_multitask_circuits import TASKS, p, read_rows

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
TITLES = {'lcs': 'LCS', 'sw': 'Smith-Waterman', 'nw': 'Needleman-Wunsch'}
LINESTYLES = ['-', '--', ':', '-.']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', default=['lam0.0001_a0.5_wb_decay', 'lam0.0001_a1_wb_decay'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--corruption', default='zero')
    ap.add_argument('--labels', nargs='+', default=None, help='legend names for --configs')
    args = ap.parse_args()
    labels = args.labels or [c.replace('_decay', '') for c in args.configs]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plot_multitask_circuits import LABEL, STYLE

    data = {}
    for c in args.configs:
        rows = [r for r in read_rows(p('results', f'multitask_{c}_seed{args.seed}_{args.corruption}.jsonl'))
                if r['type'] == 'metric' and r['method'] in METHODS]
        if not rows:
            raise SystemExit(f'no rows for {c}')
        for r in rows:
            data.setdefault((c, r['task'], r['method']), []).append(r)
    for v in data.values():
        v.sort(key=lambda r: r['K'])

    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
    splits = [('val', 'val (in distribution)'), ('test', 'test (out of distribution)')]
    fig, axes = plt.subplots(len(splits), len(TASKS), figsize=(4.6 * len(TASKS), 3.6 * len(splits)), sharex=True,
                             squeeze=False, constrained_layout=True)
    for i, (split, split_title) in enumerate(splits):
        for j, t in enumerate(TASKS):
            ax = axes[i, j]
            for ci, c in enumerate(args.configs):
                for m in METHODS:
                    rs = [r for r in data.get((c, t, m), []) if r[split]['circuit']['mse_vs_model'] > 0]
                    if not rs:
                        continue
                    color, _, marker = STYLE[m]
                    ax.loglog([r['K'] for r in rs], [r[split]['circuit']['mse_vs_model'] for r in rs], color=color,
                              ls=LINESTYLES[ci], lw=1.5, marker=marker, ms=4,
                              mfc=color if ci == 0 else 'white', mew=1.0)
            ax.grid(alpha=0.3, which='major')
            if i == 0:
                ax.set_title(TITLES[t])
            if j == 0:
                ax.set_ylabel(f'{split_title}\nMSE(circuit, model)')
            if i == len(splits) - 1:
                ax.set_xlabel('K (edges in the greedy order)')
    handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][2], ms=6, lw=1.5, label=LABEL[m]) for m in METHODS]
    handles += [Line2D([], [], color='0.3', ls=LINESTYLES[ci], marker='o', ms=6, mfc='0.3' if ci == 0 else 'white',
                       lw=1.5, label=lab) for ci, lab in enumerate(labels)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, -0.07), frameon=False,
               fontsize=11)
    tag = '_vs_'.join(c.replace('_decay', '') for c in args.configs)
    name = f'multitask_circuit_mse_vs_K_{tag}_seed{args.seed}_{args.corruption}'
    for ext in ['png', 'pdf']:
        fig.savefig(p('figures', f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    print(f'wrote figures/{name}.{{png,pdf}}')
    # the numbers behind the plot, for checking
    for c in args.configs:
        for t in TASKS:
            for split, _ in splits:
                print(f'{c} {t} {split}: ' + '; '.join(
                    f"{m} " + ' '.join(f"{r['K']}:{r[split]['circuit']['mse_vs_model']:.2g}"
                                       for r in data.get((c, t, m), []) if r['K'] in (500, 1000, 2000, 3000, 6000, 10000))
                    for m in METHODS))


if __name__ == '__main__':
    main()
