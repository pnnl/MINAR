'''
Examples of the OOD blow-up of the NW DPGNN (seed 4), after watermelon's notebooks/ltdp_plots.ipynb (ground truth H
next to the model's H-hat, sequence characters as tick labels). Serif font, magma colormap. Tables are drawn transposed
(rows = seq2, columns = seq1) so that long pairs lie flat; the NW score cell is the bottom-right one.

  figures/nw_seed4_ood_blowup               columns: an in-distribution val pair (VAL_PAIR, 10 x 10, the longest
                                            training length) and a blown test pair (TEST_PAIR, 28 x 12); rows: H, H-hat
                                            (on H's color scale; cells beyond it saturate) and |H-hat - H| (log scale,
                                            the blow-up bound marked on the colorbar)
  figures/nw_seed4_predictions_val34_test7  H-hat of the same two pairs, each on its own linear scale
                                            (_shared: one scale spanning both pairs' H, as in the first figure)
  figures/nw_seed4_prediction_<split><i>    H-hat of one pair: test 17 (the largest blow-up; linear, _symlog = linear
                                            within +-bound and logarithmic beyond, _error_log = |H-hat - H| on a log
                                            scale) and val 34, 151, 83 (linear; 151 and 83 are small enough to inline)

Needs metrics/nw_full_seed4_blowup.json (python nw_blowup_edits.py --seed 4 --stages characterize).

    python plot_ood_blowup_example.py                      # all of the above
    python plot_ood_blowup_example.py --prediction 17 --symlog
'''
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm, Normalize, SymLogNorm  # noqa: E402
from mpl_toolkits.axes_grid1 import make_axes_locatable  # noqa: E402

import nw_blowup_edits as N  # noqa: E402
from common import batches, p  # noqa: E402

SEED, TASK = 4, 'nw'
VAL_PAIR, TEST_PAIR = 34, 7
TAG = f'nw_seed{SEED}'
CMAP = 'magma'
CELL = 0.13  # inches per DP cell
STYLE = {'font.size': 9, 'font.family': 'serif'}


def setup():
    test, val = N.load_data()
    info = json.load(open(N.paths(SEED)['info']))
    model, _ = N.graph(SEED)
    return test, val, info, model


@torch.no_grad()
def tables(model, d):
    '''(H, H-hat) as (len(seq2)+1) x (len(seq1)+1) arrays.'''
    b = batches([d], [0])[0][0]
    shape = (len(d.seq1) + 1, len(d.seq2) + 1)
    y = model(b, TASK).flatten().reshape(shape).numpy().T
    H = b[f'H_{TASK}'].reshape(shape).numpy().T
    return H, y


def label(ax, d, top=False):
    ax.set_xticks(range(len(d.seq1) + 1))
    ax.set_xticklabels(['-'] + list(d.seq1))
    ax.set_yticks(range(len(d.seq2) + 1))
    ax.set_yticklabels(['-'] + list(d.seq2))
    ax.tick_params(axis='both', which='both', labelsize=5.5, top=False, left=False, bottom=False, right=False,
                   labeltop=top, labelbottom=not top, pad=1)


def side_colorbar(fig, ax, im, **kw):
    '''A colorbar axis of exactly the panel's height.'''
    cb = fig.colorbar(im, cax=make_axes_locatable(ax).append_axes('right', size=0.12, pad=0.08), **kw)
    cb.ax.tick_params(labelsize=7)
    return cb


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote figures/{name}.{{png,pdf}}')


def plot_example(test, val, info, model):
    '''Val and blown test pair: H, H-hat and |H-hat - H|.'''
    bound = info['bound']
    assert TEST_PAIR in info['scoring']
    pairs = [('In distribution (val)', val[VAL_PAIR]), ('Out of distribution (test)', test[TEST_PAIR])]
    T = [tables(model, d) for _, d in pairs]
    errs = [np.abs(y - H) for H, y in T]
    assert errs[1].max() > bound and errs[0].max() < bound, (errs[0].max(), errs[1].max())
    lo, hi = min(H.min() for H, _ in T), max(H.max() for H, _ in T)
    lin = Normalize(lo, hi)
    log = LogNorm(1e-2, 10 ** np.ceil(np.log10(max(e.max() for e in errs))))
    widths = [H.shape[1] for H, _ in T]
    rows = max(H.shape[0] for H, _ in T)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(CELL * sum(widths) + 1.6, 3 * CELL * rows + 1.9),
                                 gridspec_kw={'width_ratios': widths, 'wspace': 0.12, 'hspace': 0.45})
        for c, ((title, d), (H, y), e) in enumerate(zip(pairs, T, errs)):
            axes[0, c].matshow(H, cmap=CMAP, norm=lin)
            im_lin = axes[1, c].matshow(np.clip(y, lo, hi), cmap=CMAP, norm=lin)
            im_log = axes[2, c].matshow(np.clip(e, log.vmin, log.vmax), cmap=CMAP, norm=log)
            for ax in axes[:, c]:
                label(ax, d)
            axes[0, c].set_title(f'{title}, {len(d.seq1)} × {len(d.seq2)}', fontsize=9, pad=4)
            r, k = H.shape[0] - 1, H.shape[1] - 1  # the NW score cell
            axes[1, c].set_title(f'score: $H$ = {H[r, k]:.0f}, $\\hat H$ = {y[r, k]:.3g}', fontsize=7.5, pad=3)
            axes[2, c].set_title(f'worst |error| {e.max():.3g}; {int((e > bound).sum())} cells > {bound:.0f}',
                                 fontsize=7.5, pad=3)
            for ax in axes[:, c]:  # outline the score cell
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
        save(fig, f'{TAG}_ood_blowup')


def plot_prediction(test, val, info, model, pair, split='test', symlog=False, error=False):
    '''H-hat (or |H-hat - H|) of one pair, seq1 along the top.'''
    assert split == 'val' or pair in info['scoring'], pair
    d = (val if split == 'val' else test)[pair]
    H, y = tables(model, d)
    bound = info['bound']
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(CELL * H.shape[1] + 1.2, CELL * H.shape[0] + 0.6))
        if error:
            e = np.abs(y - H)
            norm = LogNorm(1e-2, 10 ** np.ceil(np.log10(e.max())))
            im = ax.matshow(np.clip(e, norm.vmin, norm.vmax), cmap=CMAP, norm=norm)
        else:
            # H-hat has negative cells, so a symmetric log scale: linear within +-bound, logarithmic beyond
            norm = SymLogNorm(linthresh=bound, linscale=1.0, vmin=y.min(), vmax=y.max(), base=10) if symlog else None
            im = ax.matshow(y, cmap=CMAP, norm=norm)
        label(ax, d, top=True)
        cb = side_colorbar(fig, ax, im)
        if error:
            cb.set_label(r'$|\hat H - H|$', fontsize=9)
            cb.ax.axhline(bound, color='#2ca5ff', lw=1.5)
            cb.ax.text(-0.3, bound, f'{bound:.0f}', transform=cb.ax.get_yaxis_transform(), ha='right', va='center',
                       fontsize=7, color='#2ca5ff')
        else:
            cb.set_label(r'$\hat H$', fontsize=10, rotation=0, labelpad=8, va='center')
        if symlog:
            ticks = [t for t in (-50, 0, 50, 1e2, 1e3, 1e4) if y.min() <= t <= y.max()]
            cb.set_ticks(ticks)
            cb.set_ticklabels([f'{t:g}' if abs(t) < 100 else f'$10^{{{int(np.log10(t))}}}$' for t in ticks])
            cb.ax.minorticks_off()
        save(fig, f"{TAG}_prediction_{split}{pair}{'_error_log' if error else '_symlog' if symlog else ''}")
    r, k = H.shape[0] - 1, H.shape[1] - 1
    print(f'  H-hat range [{y.min():.3g}, {y.max():.3g}], H range [{H.min():.0f}, {H.max():.0f}], score H '
          f'{H[r, k]:.0f} vs H-hat {y[r, k]:.3g}; cells > bound {int((np.abs(y - H) > bound).sum())}/{H.size}')


def plot_predictions_pair(test, val, info, model, shared=False):
    '''H-hat of the val and test pair of the first figure, side by side.'''
    assert TEST_PAIR in info['scoring']
    pairs = [('In distribution (val)', val[VAL_PAIR]), ('Out of distribution (test)', test[TEST_PAIR])]
    T = [tables(model, d) for _, d in pairs]
    lo, hi = min(H.min() for H, _ in T), max(H.max() for H, _ in T)
    norm = Normalize(lo, hi) if shared else None
    widths = [y.shape[1] for _, y in T]
    rows = max(y.shape[0] for _, y in T)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(CELL * sum(widths) + 2.4, CELL * rows + 0.9),
                                 gridspec_kw={'width_ratios': widths, 'wspace': 0.2 if shared else 0.45})
        for c, (ax, (title, d), (H, y)) in enumerate(zip(axes, pairs, T)):
            im = ax.matshow(np.clip(y, lo, hi) if shared else y, cmap=CMAP, norm=norm)
            label(ax, d, top=True)
            ax.set_title(f'{title}, {len(d.seq1)} × {len(d.seq2)}', fontsize=9, pad=14)
            if not shared or c == len(axes) - 1:
                cb = side_colorbar(fig, ax, im, extend='both' if shared else 'neither')
        cb.set_label(r'$\hat H$', fontsize=10, rotation=0, labelpad=8, va='center')
        save(fig, f"{TAG}_predictions_val{VAL_PAIR}_test{TEST_PAIR}{'_shared' if shared else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prediction', type=int, default=None, help='only H-hat of this pair (a test pair by default)')
    parser.add_argument('--val', action='store_true', help='with --prediction: the index is a val pair')
    parser.add_argument('--symlog', action='store_true', help='with --prediction: symmetric log color scale')
    parser.add_argument('--error', action='store_true', help='with --prediction: |H-hat - H| on a log scale')
    args = parser.parse_args()
    S = setup()
    if args.prediction is not None:
        return plot_prediction(*S, args.prediction, 'val' if args.val else 'test', args.symlog, args.error)
    plot_example(*S)
    plot_predictions_pair(*S)
    plot_predictions_pair(*S, shared=True)
    for kw in ({}, {'symlog': True}, {'error': True}):
        plot_prediction(*S, 17, 'test', **kw)
    for i in (34, 151, 83):
        plot_prediction(*S, i, 'val')


if __name__ == '__main__':
    main()
