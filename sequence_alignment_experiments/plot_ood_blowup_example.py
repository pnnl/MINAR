'''
An example of an OOD blow-up (user, 2026-11-15: "Can you make a figure that demonstrates an OOD blowup? Reference the
plotting notebooks in the watermelon source but use the style (serif font, magma) from this folder").

After ../../watermelon/notebooks/ltdp_plots.ipynb (ground truth H next to the model's H-hat, sequence characters as
tick labels), for the single-task NW DPGNN nw_full_seed4:
  columns  an in-distribution val pair (10 x 10, the longest training length) and a blown test pair (28 x 12; test
           pairs are 10-30 long, so out of distribution by length)
  rows     ground truth H, DPGNN H-hat (on H's color scale; cells beyond it saturate), |H-hat - H| (log scale, the
           blow-up bound max|H| over test 0-99 = 60 marked on the colorbar)
Tables are drawn transposed (rows = seq2, columns = seq1) so the long pair lies flat; the NW score cell is the
bottom-right one. Serif font, magma colormap. -> figures/ood_blowup_example_nw_full_seed4.{png,pdf}
'''
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable  # noqa: E402

import blowup_circuits_multitask as B  # noqa: E402
from diagnose_blowup_multitask import batches  # noqa: E402
from run_multitask_circuits import p  # noqa: E402

CFG, TASK = 'nw_full_seed4', 'nw'
VAL_PAIR, TEST_PAIR = 34, 7


@torch.no_grad()
def tables(model, d):
    '''(H, H-hat) as (len(seq2)+1) x (len(seq1)+1) arrays.'''
    b = batches([d], [0])[0][0]
    shape = (len(d.seq1) + 1, len(d.seq2) + 1)
    y = model(b, TASK).flatten().reshape(shape).numpy().T
    H = b[f'H_{TASK}'].reshape(shape).numpy().T
    return H, y


def label(ax, d):
    ax.set_xticks(range(len(d.seq1) + 1))
    ax.set_xticklabels(['-'] + list(d.seq1))
    ax.set_yticks(range(len(d.seq2) + 1))
    ax.set_yticklabels(['-'] + list(d.seq2))
    ax.tick_params(axis='both', which='both', labelsize=5.5, top=False, left=False, bottom=False, right=False,
                   labeltop=False, labelbottom=True, pad=1)


def plot_prediction(pair, symlog=False, error=False, split='test'):
    '''Only the blown model prediction H-hat of one test pair, on its own full linear color scale (user, 2026-11-15:
    "Plot an extreme example, just the blown model prediction"). Default pair 17 (30 x 11): the largest blow-up of
    nw_full_seed4 (worst cell error 6.7e4; score 17,100 vs H = -4). -> figures/ood_blowup_prediction_<cfg>_test<i>'''
    B.TASKS = [TASK]
    test, val = B.load_data()
    info = B.load_info(CFG)
    # split='val' (user, 2026-11-15: "Can you also make a linear scale of a val example?"): an in-distribution val
    # pair for comparison, e.g. 34 (10 x 10); not a blown pair
    assert split == 'val' or pair in info['tasks'][TASK]['scoring'], pair
    model, _ = B.graph(CFG)
    d = (val if split == 'val' else test)[pair]
    H, y = tables(model, d)
    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    cell = 0.13
    fig, ax = plt.subplots(figsize=(cell * H.shape[1] + 1.2, cell * H.shape[0] + 0.6))
    # `symlog` (user, 2026-11-15: "Does a log scale show the blowup more clearly?"): H-hat has negative cells, so a
    # symmetric log scale, linear within +-bound (the blow-up bound, 60) and logarithmic beyond
    bound = info['tasks'][TASK]['bound']
    # `error` (user, 2026-11-15: "What about a log-scale plot of the error?"): |H-hat - H| on a log scale (floored at
    # 1e-2), the blow-up bound marked on the colorbar
    if error:
        e = np.abs(y - H)
        norm = LogNorm(1e-2, 10 ** np.ceil(np.log10(e.max())))
        im = ax.matshow(np.clip(e, norm.vmin, norm.vmax), cmap='magma', norm=norm)
    else:
        norm = SymLogNorm(linthresh=bound, linscale=1.0, vmin=y.min(), vmax=y.max(), base=10) if symlog else None
        im = ax.matshow(y, cmap='magma', norm=norm)
    label(ax, d)
    # (user, 2026-11-15: "Match the height and put the horizontal sequence along the top"): seq1 labels on top, and a
    # colorbar axis of exactly the panel's height
    ax.tick_params(axis='x', labeltop=True, labelbottom=False)
    cax = make_axes_locatable(ax).append_axes('right', size=0.12, pad=0.08)
    cb = fig.colorbar(im, cax=cax)
    if error:
        cb.set_label(r'$|\hat H - H|$', fontsize=9)
    else:  # upright (user, 2026-11-15: "Can you unrotate the \hat{H} in the symlog?")
        cb.set_label(r'$\hat H$', fontsize=10, rotation=0, labelpad=8, va='center')
    cb.ax.tick_params(labelsize=7)
    if error:
        cb.ax.axhline(bound, color='#2ca5ff', lw=1.5)
        cb.ax.text(-0.3, bound, f'{bound:.0f}', transform=cb.ax.get_yaxis_transform(), ha='right', va='center',
                   fontsize=7, color='#2ca5ff')
    if symlog:
        ticks = [t for t in (-50, 0, 50, 1e2, 1e3, 1e4) if y.min() <= t <= y.max()]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{t:g}' if abs(t) < 100 else f'$10^{{{int(np.log10(t))}}}$' for t in ticks])
        cb.ax.minorticks_off()
    name = f"ood_blowup_prediction_{CFG}_{split}{pair}{'_error_log' if error else '_symlog' if symlog else ''}"
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    r, k = H.shape[0] - 1, H.shape[1] - 1
    print(f'wrote figures/{name}.{{png,pdf}}; H-hat range [{y.min():.3g}, {y.max():.3g}], H range [{H.min():.0f}, '
          f'{H.max():.0f}], score H {H[r, k]:.0f} vs H-hat {y[r, k]:.3g}; cells > bound '
          f'{int((np.abs(y - H) > bound).sum())}/{H.size}')


def plot_predictions_pair(shared=False):
    '''The val and test pairs of the first figure (VAL_PAIR, TEST_PAIR), only the model predictions H-hat, side by
    side, each on its own linear color scale with a colorbar of the panel's height, seq1 along the top (user,
    2026-11-15: "Give the val and test example from the first figure but just the predictions").
    -> figures/ood_blowup_predictions_<cfg>_val<i>_test<j>'''
    B.TASKS = [TASK]
    test, val = B.load_data()
    info = B.load_info(CFG)
    assert TEST_PAIR in info['tasks'][TASK]['scoring']
    model, _ = B.graph(CFG)
    pairs = [('In distribution (val)', val[VAL_PAIR]), ('Out of distribution (test)', test[TEST_PAIR])]
    T = [tables(model, d) for _, d in pairs]
    # `shared` (user, 2026-11-15: "Can you use the same scales for the \hat{H} as the first one as well?"): as in the
    # first figure, both panels on one linear scale spanning the ground truth H of both pairs; H-hat cells beyond it
    # saturate (colorbar extended both ways); one colorbar, on the right. -> *_shared
    lo, hi = min(H.min() for H, _ in T), max(H.max() for H, _ in T)
    norm = Normalize(lo, hi) if shared else None
    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    cell = 0.13
    widths = [y.shape[1] for _, y in T]
    rows = max(y.shape[0] for _, y in T)
    fig, axes = plt.subplots(1, 2, figsize=(cell * sum(widths) + 2.4, cell * rows + 0.9),
                             gridspec_kw={'width_ratios': widths, 'wspace': 0.2 if shared else 0.45})
    for c, (ax, (title, d), (H, y)) in enumerate(zip(axes, pairs, T)):
        im = ax.matshow(np.clip(y, lo, hi) if shared else y, cmap='magma', norm=norm)
        label(ax, d)
        ax.tick_params(axis='x', labeltop=True, labelbottom=False)
        ax.set_title(f'{title}, {len(d.seq1)} × {len(d.seq2)}', fontsize=9, pad=14)
        if not shared or c == len(axes) - 1:
            cax = make_axes_locatable(ax).append_axes('right', size=0.12, pad=0.08)
            cb = fig.colorbar(im, cax=cax, extend='both' if shared else 'neither')
            cb.ax.tick_params(labelsize=7)
        r, k = y.shape[0] - 1, y.shape[1] - 1
        print(f'{title}: H-hat range [{y.min():.3g}, {y.max():.3g}], H range [{H.min():.0f}, {H.max():.0f}], score H '
              f'{H[r, k]:.0f} vs H-hat {y[r, k]:.3g}')
    cb.set_label(r'$\hat H$', fontsize=10, rotation=0, labelpad=8, va='center')
    name = f"ood_blowup_predictions_{CFG}_val{VAL_PAIR}_test{TEST_PAIR}{'_shared' if shared else ''}"
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    print(f'wrote figures/{name}.{{png,pdf}}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='ood_blowup_example_nw_full_seed4')
    parser.add_argument('--shared', action='store_true',
                        help="with --predictions: one linear scale over both pairs' H, as in the first figure")
    parser.add_argument('--predictions', action='store_true',
                        help='only the predictions of the val and test pairs of the first figure, side by side')
    parser.add_argument('--prediction', type=int, default=None,
                        help='plot only the model prediction of this test pair (e.g. 17)')
    parser.add_argument('--symlog', action='store_true', help='with --prediction: symmetric log color scale')
    parser.add_argument('--error', action='store_true', help='with --prediction: |H-hat - H| on a log scale')
    parser.add_argument('--val', action='store_true', help='with --prediction: the pair index is a val pair')
    args = parser.parse_args()
    if args.predictions:
        return plot_predictions_pair(args.shared)
    if args.prediction is not None:
        return plot_prediction(args.prediction, args.symlog, args.error, 'val' if args.val else 'test')
    B.TASKS = [TASK]
    test, val = B.load_data()
    info = B.load_info(CFG)
    bound = info['tasks'][TASK]['bound']
    assert TEST_PAIR in info['tasks'][TASK]['scoring']
    model, _ = B.graph(CFG)
    pairs = [('In distribution (val)', val[VAL_PAIR]), ('Out of distribution (test)', test[TEST_PAIR])]
    T = [tables(model, d) for _, d in pairs]
    errs = [np.abs(y - H) for H, y in T]
    assert errs[1].max() > bound and errs[0].max() < bound, (errs[0].max(), errs[1].max())

    lo = min(H.min() for H, _ in T)
    hi = max(H.max() for H, _ in T)
    lin = Normalize(lo, hi)
    log = LogNorm(1e-2, 10 ** np.ceil(np.log10(max(e.max() for e in errs))))
    cmap = 'magma'

    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    widths = [H.shape[1] for H, _ in T]
    # size the figure from the cell counts so that both columns have the same cell size and no slack between them
    cell = 0.13  # inches per DP cell
    rows = max(H.shape[0] for H, _ in T)
    fig, axes = plt.subplots(3, 2, figsize=(cell * sum(widths) + 1.6, 3 * cell * rows + 1.9),
                             gridspec_kw={'width_ratios': widths, 'wspace': 0.12, 'hspace': 0.45})
    for c, ((title, d), (H, y), e) in enumerate(zip(pairs, T, errs)):
        axes[0, c].matshow(H, cmap=cmap, norm=lin)
        im_lin = axes[1, c].matshow(np.clip(y, lo, hi), cmap=cmap, norm=lin)
        im_log = axes[2, c].matshow(np.clip(e, log.vmin, log.vmax), cmap=cmap, norm=log)
        for ax in axes[:, c]:
            label(ax, d)
        n = f'{len(d.seq1)} × {len(d.seq2)}'
        axes[0, c].set_title(f'{title}, {n}', fontsize=9, pad=4)
        r, k = H.shape[0] - 1, H.shape[1] - 1  # the NW score cell
        axes[1, c].set_title(f'score: $H$ = {H[r, k]:.0f}, $\\hat H$ = {y[r, k]:.3g}', fontsize=7.5, pad=3)
        axes[2, c].set_title(f'worst |error| {e.max():.3g}; {int((e > bound).sum())} cells > {bound:.0f}',
                             fontsize=7.5, pad=3)
        # outline the score cell
        for ax in axes[:, c]:
            ax.add_patch(plt.Rectangle((k - 0.5, r - 0.5), 1, 1, fill=False, ec='#2ca5ff', lw=1.0))
    for r, name in enumerate([r'$H$', r'$\hat H$', r'$|\hat H - H|$']):
        axes[r, 0].set_ylabel(name, fontsize=10, labelpad=2)
    cb = fig.colorbar(im_lin, ax=axes[:2, :].ravel().tolist(), fraction=0.02, pad=0.015, extend='both')
    cb.set_label('cell value', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb2 = fig.colorbar(im_log, ax=axes[2, :].ravel().tolist(), fraction=0.02, pad=0.015)
    cb2.set_label('|error|', fontsize=8)
    cb2.ax.tick_params(labelsize=7)
    cb2.ax.axhline(bound, color='#2ca5ff', lw=1.2)
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'{args.out}.{ext}'), dpi=300, bbox_inches='tight')
    print(f'wrote figures/{args.out}.{{png,pdf}}; val worst {errs[0].max():.3g}, test worst {errs[1].max():.3g}, '
          f'bound {bound}')


if __name__ == '__main__':
    main()
