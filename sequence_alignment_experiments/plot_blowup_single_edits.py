'''
Figures for the single-task blow-up edits found with blown-pair scores under the strict rule (user, 2026-11-11: "Can
you generate figures for the single-task blown-pair score model edits?"; README "Diagnosing the blow-ups with circuits
on the blown pairs" -> strict rule).

Models: the single-task DPGNNs sw_full_seed2, nw_full_seed1, nw_full_seed4. Walks: ranking `blown`, methods Weight,
Weight Grad, EAP, EAP-IG, from results/multitask_blowup_single_strict_<cfg>_seed0.jsonl (blowup_circuits_multitask.py
--stages single --strict). Strict rule: keep an edge when val score-cell accuracy >= the original's and val MSE <= the
original's; a set fixes the case when no scoring or held-out pair is left blown and the rule holds.

Stages:
  compute  originals (val / unblown-test score-cell accuracy, cell accuracy, MSE) and the worst cell error of every
           blown pair before and after each model's best edit -> metrics/single_task_blowup_edits.json
  plot     figures/single_task_blowup_edits_{walk,metrics,pairs}.{png,pdf}

    python plot_blowup_single_edits.py [--stages compute plot] [--threads 8]
'''
import argparse
import json
import math
import os

import torch

import blowup_circuits_multitask as B
from diagnose_blowup_multitask import batches, outputs, pair_errors
from MultiTaskComputationGraph import split_metrics
from incremental_circuits import EdgeIndex, masked
from run_multitask_circuits import p, read_rows

MODELS = ['nw_full_seed1', 'nw_full_seed4', 'sw_full_seed2']
LABEL = {'nw_full_seed1': 'NW seed 1', 'nw_full_seed4': 'NW seed 4', 'sw_full_seed2': 'SW seed 2'}
METHODS = B.METHODS
TASK_LABEL = {'nw': 'NW', 'sw': 'SW'}
M_LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG'}
# Okabe-Ito blue / orange + Tol wine / teal: checked in OKLab (x100) under simulated protan / deutan / tritan vision,
# min pairwise dE 12.6 (>= 8) and 18.8 for normal vision (>= 15). The multitask figure's palette failed (blue / purple
# dE 4-5 under protan / deutan), so it is not reused.
COLOR = {'weight': '#0072B2', 'weight_grad': '#E69F00', 'EAP': '#882255', 'EAP-IG': '#44AA99'}
MARKER = {'weight': 'o', 'weight_grad': 's', 'EAP': 'D', 'EAP-IG': '^'}
ORIG = '#888888'
INK, MUTED = '#222222', '#666666'
CACHE = p('metrics', 'single_task_blowup_edits.json')


def short_e(e):
    return f'{B.short(e[0])} → {B.short(e[1])}'


def metric_view(row, task):
    return {'val': {k: row['val'][task][k] for k in ('score_acc', 'acc', 'mse')},
            'unblown': {k: row['test_unblown'][task][k] for k in ('score_acc', 'acc', 'mse')},
            'blown': [row['scoring']['n_blown'], row['heldout']['n_blown']]}


def best_method(walks):
    '''Fewest blown pairs left (scoring + held out), then fewest edges, then highest val score-cell accuracy.'''
    def key(m):
        w = walks[m]
        if not w['edges']:
            return (float('inf'), 0, 0)
        return (sum(w['set']['blown']), len(w['edges']), -w['set']['val']['score_acc'])
    return min(walks, key=key)


def compute(threads):
    torch.set_num_threads(threads)
    test, val = B.load_data()
    out = {}
    for cfg in MODELS:
        task = B.SINGLE[cfg]['tasks'][0]
        B.TASKS = B.SINGLE[cfg]['tasks']  # as blowup_circuits_multitask.main() does for a single-task config
        info = B.load_info(cfg)
        ti = info['tasks'][task]
        model, G = B.graph(cfg)
        E = EdgeIndex(G)
        ev = B.Evaluator(model, G, test, val, info)
        orig = metric_view(ev(E.empty_masks(), task), task)
        assert orig['blown'] == [len(ti['scoring']), len(ti['heldout'])], (cfg, orig['blown'])
        rows = read_rows(B.single_path(cfg, strict=True))
        walks = {}
        for m in METHODS:
            sets = [r for r in rows if r['type'] == 'set' and r['ranking'] == 'blown' and r['method'] == m]
            assert len(sets) == 1, (cfg, m, len(sets))
            s = sets[0]
            steps = [r for r in rows if r['type'] == 'step' and r['ranking'] == 'blown' and r['method'] == m]
            kept = [r for r in steps if r['kept']]
            walks[m] = {'edges': s['edges'], 'ranks': s['ranks'], 'diagnoses': s['diagnoses'],
                        'n_tried': s['n_tried'], 'set': metric_view(s, task),
                        'path': [{'edge': r['edge'], 'scoring': r['scoring']['n_blown'],
                                  'heldout': r['heldout']['n_blown'], 'val_score_acc': r['val_score_acc'][task]}
                                 for r in kept]}
        best = best_method(walks)

        def masks(es):
            mm = E.empty_masks()
            for e in es:
                name, i, j = E.entries[tuple(e)]
                mm[name][i, j] = 1.0
            return mm

        pairs = {}
        for split in ('scoring', 'heldout'):
            bs = batches(test, ti[split])
            before = pair_errors(model, bs, task)
            with torch.no_grad(), masked(G, masks(walks[best]['edges']), 'ablate', B.DEVICE):
                after = pair_errors(model, bs, task)
            pairs[split] = {str(i): [before[i][0], after[i][0]] for i in ti[split]}
            n_after = sum(v[1] > ti['bound'] for v in pairs[split].values())
            assert n_after == walks[best]['set']['blown'][0 if split == 'scoring' else 1], (cfg, split, n_after)
        # test MSE (test pairs 0-99, the test set of every reported test MSE) after each kept edge of each walk
        # (user, 2026-11-11: "Can you add the test MSE (log scale) along strict walks?")
        bs_t = batches(test, list(range(100)))

        def test_mse(es):
            with torch.no_grad(), masked(G, masks(es), 'ablate', B.DEVICE):
                return split_metrics(outputs(model, bs_t, task), [b for b, _ in bs_t], task)['mse']
        t0 = test_mse([])
        ref = B.reference_test(cfg)
        if ref:  # SW seed 2: the pilot's recorded test MSE of this checkpoint
            assert abs(t0 / ref[task]['mse'] - 1) < 1e-3, (cfg, t0, ref[task]['mse'])
        for m in METHODS:
            path = walks[m]['path']
            walks[m]['test_mse'] = [t0] + [test_mse([s['edge'] for s in path[:i + 1]]) for i in range(len(path))]
        # the weights are restored: the full model reproduces the original blown counts
        assert sum(v[0] > ti['bound'] for v in pair_errors(model, batches(test, ti['scoring']), task).values()) \
            == len(ti['scoring'])
        assert abs(test_mse([]) / t0 - 1) < 1e-6
        out[cfg] = {'task': task, 'bound': ti['bound'], 'n': [len(ti['scoring']), len(ti['heldout'])],
                    'original': orig, 'walks': walks, 'best': best, 'pairs': pairs}
        print(f"{cfg}: original val score acc {orig['val']['score_acc']:.3f}, unblown score acc "
              f"{orig['unblown']['score_acc']:.3f}, unblown MSE {orig['unblown']['mse']:.2f}; best {best} "
              f"{len(walks[best]['edges'])} edges -> blown {walks[best]['set']['blown']}", flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(out, open(CACHE, 'w'), indent=1)
    print('wrote', CACHE)


def heldout_cache(cfg):
    return p('metrics', f'single_task_blowup_edits_heldout_{cfg}.json')


def compute_heldout(cfg, threads):
    '''MSE on the held-out test pairs 100-199 (all 100, never used to score or select edges) after each kept edge of
    each strict walk (user, 2026-11-12: "Can you generate the NW seed 4 figure using the held-out all-100 metrics?").
    Walk edges from the main cache; written to its own cache file.'''
    torch.set_num_threads(threads)
    test, _ = B.load_data()
    task = B.SINGLE[cfg]['tasks'][0]
    B.TASKS = B.SINGLE[cfg]['tasks']
    model, G = B.graph(cfg)
    E = EdgeIndex(G)
    walks = json.load(open(CACHE))[cfg]['walks']
    bs = batches(test, list(range(100, 200)))

    def mse(es):
        mm = E.empty_masks()
        for e in es:
            name, i, j = E.entries[tuple(e)]
            mm[name][i, j] = 1.0
        with torch.no_grad(), masked(G, mm, 'ablate', B.DEVICE):
            return split_metrics(outputs(model, bs, task), [b for b, _ in bs], task)['mse']
    h0 = mse([])
    out = {'task': task, 'pairs': [100, 200], 'walks': {}}
    for m in METHODS:
        path = walks[m]['path']
        out['walks'][m] = [h0] + [mse([s['edge'] for s in path[:i + 1]]) for i in range(len(path))]
        print(f"{cfg} {m}: held-out MSE {h0:.4g} -> {out['walks'][m][-1]:.4g}", flush=True)
    assert abs(mse([]) / h0 - 1) < 1e-6  # weights restored
    json.dump(out, open(heldout_cache(cfg), 'w'), indent=1)
    print('wrote', heldout_cache(cfg))


def mse1x_cache(cfg):
    return p('metrics', f'single_task_blowup_edits_mse1x_{cfg}.json')


def compute_mse1x(cfg, threads):
    '''The MSE-only rule (user, 2026-11-12: "Can you switch the rule to the MSE-only rule for seed 4?"): an edge is
    kept when val MSE stays <= 1x the original's (rows of `--ceilings 1`, results/multitask_blowup_single_mse1x_*).
    Test MSE on pairs 0-99 and held-out MSE on pairs 100-199 after each kept edge of each walk (blown-pair scores).'''
    torch.set_num_threads(threads)
    test, _ = B.load_data()
    task = B.SINGLE[cfg]['tasks'][0]
    B.TASKS = B.SINGLE[cfg]['tasks']
    model, G = B.graph(cfg)
    E = EdgeIndex(G)
    rows = read_rows(B.single_path(cfg, 1.0))
    bss = {'test_mse': batches(test, list(range(100))), 'heldout_mse': batches(test, list(range(100, 200)))}

    def mse(es):
        mm = E.empty_masks()
        for e in es:
            name, i, j = E.entries[tuple(e)]
            mm[name][i, j] = 1.0
        with torch.no_grad(), masked(G, mm, 'ablate', B.DEVICE):
            return {k: split_metrics(outputs(model, bs, task), [b for b, _ in bs], task)['mse'] for k, bs in bss.items()}
    m0 = mse([])
    D = json.load(open(CACHE))[cfg]
    assert abs(m0['test_mse'] / D['walks'][METHODS[0]]['test_mse'][0] - 1) < 1e-6
    out = {'task': task, 'walks': {}}
    for m in METHODS:
        sets = [r for r in rows if r['type'] == 'set' and r['ranking'] == 'blown' and r['method'] == m]
        assert len(sets) == 1, (cfg, m, len(sets))
        kept = [r for r in rows if r['type'] == 'step' and r['ranking'] == 'blown' and r['method'] == m and r['kept']]
        assert [r['edge'] for r in kept] == sets[0]['edges'], (cfg, m)
        ms = [m0] + [mse([r['edge'] for r in kept[:i + 1]]) for i in range(len(kept))]
        out['walks'][m] = {'edges': sets[0]['edges'], 'blown': [sets[0]['scoring']['n_blown'], sets[0]['heldout']['n_blown']],
                           'test_mse': [x['test_mse'] for x in ms], 'heldout_mse': [x['heldout_mse'] for x in ms]}
        print(f"{cfg} {m} (1x): {len(kept)} edges, blown {out['walks'][m]['blown']}, test MSE "
              f"{m0['test_mse']:.4g} -> {ms[-1]['test_mse']:.4g}, held-out MSE {m0['heldout_mse']:.4g} -> "
              f"{ms[-1]['heldout_mse']:.4g}", flush=True)
    assert abs(mse([])['test_mse'] / m0['test_mse'] - 1) < 1e-6  # weights restored
    json.dump(out, open(mse1x_cache(cfg), 'w'), indent=1)
    print('wrote', mse1x_cache(cfg))


def sci_label(v, _):
    '''Log-axis tick label m x 10^e (m in 1, 2, 5).'''
    if v <= 0:
        return ''
    e = int(math.floor(math.log10(v) + 1e-9))
    mant = round(v / 10 ** e)
    return f'$10^{{{e}}}$' if mant == 1 else f'${mant}\\times10^{{{e}}}$'


def style(ax):
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bbbbbb')


def save(fig, name):
    os.makedirs(p('figures'), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    print(f'wrote figures/{name}.{{png,pdf}}')


def plot_walk(D, plt):
    fig, axes = plt.subplots(4, len(MODELS), figsize=(4 * len(MODELS), 10.6), squeeze=False,
                             gridspec_kw={'height_ratios': [0.95, 3, 3, 3]})
    for c, cfg in enumerate(MODELS):
        d = D[cfg]
        n_s, n_h = d['n']
        txt, top, bot, tst = axes[0, c], axes[1, c], axes[2, c], axes[3, c]
        bot.sharex(top)
        tst.sharex(top)
        for m in METHODS:  # test MSE (test 0-99) after each kept edge, log scale
            ys = d['walks'][m]['test_mse']
            tst.plot(range(len(ys)), ys, color=COLOR[m], marker=MARKER[m], ms=5, lw=1.8,
                     ls=(0, (4, 2)) if m == 'EAP-IG' else '-', mec='white', mew=0.6, zorder=3)
        t0 = d['walks'][METHODS[0]]['test_mse'][0]
        tst.axhline(t0, color=ORIG, lw=1, ls='--', zorder=1)
        tst.annotate(f'original {t0:.3g}', (0.99, t0), xycoords=tst.get_yaxis_transform(), xytext=(0, -5),
                     textcoords='offset points', ha='right', va='top', fontsize=6.6, color=MUTED)
        tst.set_yscale('log')
        allv = [v for m in METHODS for v in d['walks'][m]['test_mse']]
        if max(allv) / min(allv) < 100:  # under two decades: label the 2x and 5x ticks too
            tst.yaxis.set_major_locator(plt.matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            tst.yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(sci_label))
            tst.yaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
        tst.set_xlabel('edges kept (ablated), in walk order', fontsize=8, color=INK)
        style(tst)
        lines = []
        for m in METHODS:
            w = d['walks'][m]
            xs = list(range(len(w['path']) + 1))
            dash = (0, (4, 2)) if m == 'EAP-IG' else '-'  # EAP-IG overlaps EAP exactly on NW seed 4
            top.plot(xs, [n_s] + [s['scoring'] for s in w['path']], color=COLOR[m], marker=MARKER[m], ms=5, lw=1.8,
                     ls=dash, drawstyle='steps-post', mec='white', mew=0.6, zorder=3)
            bot.plot(xs, [d['original']['val']['score_acc']] + [s['val_score_acc'] for s in w['path']],
                     color=COLOR[m], marker=MARKER[m], ms=5, lw=1.8, ls=dash, mec='white', mew=0.6, zorder=3)
            s, h = w['set']['blown']
            k = len(w['edges'])
            lines.append((m, f"{M_LABEL[m]}: {k} edge{'' if k == 1 else 's'}, {s} + {h} left"
                          + ('  ✓ fixed' if w['diagnoses'] else '')))
        txt.axis('off')
        txt.set_title(f"{LABEL[cfg]}  ({n_s} scoring + {n_h} held-out blown pairs)", fontsize=9, color=INK)
        for i, (m, line) in enumerate(lines):  # final state of each walk, one line per method
            x0, y0 = 0.03, 0.88 - 0.25 * i
            txt.plot([x0], [y0], marker=MARKER[m], color=COLOR[m], ms=5, mec='white', transform=txt.transAxes)
            txt.text(x0 + 0.03, y0, line, transform=txt.transAxes, va='center', fontsize=6.8, color=INK,
                     fontweight='bold' if 'fixed' in line else 'normal')
        top.axhline(0, color=MUTED, lw=0.8, ls=':')
        top.set_ylim(-1.5, n_s * 1.08)
        o = d['original']['val']['score_acc']
        hi = max([o] + [st['val_score_acc'] for ww in d['walks'].values() for st in ww['path']])
        pad = hi - o + 1e-3
        bot.set_ylim(o - 0.15 * pad, hi + 0.06 * pad)
        bot.axhline(o, color=ORIG, lw=1, ls='--', zorder=1)
        bot.annotate(f"original {o:.3f}", (0.99, o), xycoords=bot.get_yaxis_transform(), xytext=(0, -5),
                     textcoords='offset points', ha='right', va='top', fontsize=6.6, color=MUTED)
        for ax in (top, bot):
            style(ax)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[1, 0].set_ylabel('scoring pairs still blown', fontsize=8, color=INK)
    axes[2, 0].set_ylabel('val score-cell accuracy', fontsize=8, color=INK)
    axes[3, 0].set_ylabel('test MSE (test pairs 0–99, log)', fontsize=8, color=INK)
    handles = [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], lw=1.8, ls=(0, (4, 2)) if m == 'EAP-IG' else '-',
                          mec='white') for m in METHODS]
    handles.append(plt.Line2D([], [], color=ORIG, lw=1, ls='--'))
    fig.legend(handles, [M_LABEL[m] for m in METHODS] + ['original model'], loc='lower center', ncol=5, fontsize=8,
               frameon=False)
    fig.suptitle('Single-edge walks, blown-pair scores, strict rule\n'
                 '(an edge is kept if val score-cell acc. ≥ original and val MSE ≤ original)', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, 'single_task_blowup_edits_walk')


METRICS = [('blown', 'blown pairs left\n(fraction, ↓)', False), ('val.score_acc', 'val score-cell acc. (↑)', False),
           ('val.acc', 'val cell acc. (↑)', False), ('val.mse', 'val MSE (↓)', False),
           ('unblown.score_acc', 'unblown test\nscore-cell acc. (↑)', False),
           ('unblown.acc', 'unblown test\ncell acc. (↑)', False), ('unblown.mse', 'unblown test MSE (↓, log)', True)]


def value(view, key, n):
    if key == 'blown':
        return sum(view['blown']) / sum(n)
    a, b = key.split('.')
    return view[a][b]


def plot_metrics(D, plt):
    rows = []  # (y, cfg, method)
    y = 0
    for cfg in MODELS:
        for m in METHODS:
            rows.append((y, cfg, m))
            y -= 1
        y -= 0.8
    fig, axes = plt.subplots(1, len(METRICS), figsize=(16, 5.6), sharey=True)
    for ax, (key, title, log) in zip(axes, METRICS):
        for yy, cfg, m in rows:
            d = D[cfg]
            w = d['walks'][m]
            o = value(d['original'], key, d['n'])
            if w['edges']:
                e = value(w['set'], key, d['n'])
                ax.plot([o, e], [yy, yy], color=COLOR[m], lw=1.6, alpha=0.55, zorder=1)
                ax.scatter([e], [yy], color=COLOR[m], marker=MARKER[m], s=34, zorder=3, edgecolor='white', lw=0.6)
            ax.scatter([o], [yy], color=ORIG, s=22, zorder=2, edgecolor='white', lw=0.6)
        if log:
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(plt.matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
            ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=8, color=INK)
        style(ax)
        ax.grid(axis='y', alpha=0)
    labels = []
    for yy, cfg, m in rows:
        w = D[cfg]['walks'][m]
        k = len(w['edges'])
        tag = f"{k} edge{'' if k == 1 else 's'}" if k else 'no edge kept'
        labels.append(f"{LABEL[cfg]} · {M_LABEL[m]} ({tag})" + ('  ✓ fixed' if w['diagnoses'] else ''))
    axes[0].set_yticks([r[0] for r in rows])
    axes[0].set_yticklabels(labels, fontsize=7.5, color=INK)
    for t, (_, cfg, m) in zip(axes[0].get_yticklabels(), rows):
        if D[cfg]['walks'][m]['diagnoses']:
            t.set_fontweight('bold')
    for a, b in zip(rows, rows[1:]):  # separators between models
        if a[1] != b[1]:
            for ax in axes:
                ax.axhline((a[0] + b[0]) / 2, color='#dddddd', lw=0.8)
    handles = [plt.Line2D([], [], color=ORIG, marker='o', ls='', mec='white')]
    handles += [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], ls='', mec='white') for m in METHODS]
    fig.legend(handles, ['original model'] + [f'edited: {M_LABEL[m]}' for m in METHODS], loc='lower center', ncol=5,
               fontsize=8, frameon=False)
    fig.suptitle('Original vs. edited model, blown-pair scores, strict rule (unblown test = test pairs 0–199 not blown)',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save(fig, 'single_task_blowup_edits_metrics')


def plot_pairs(D, plt):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4.2 * len(MODELS), 4.6), squeeze=False)
    axes = axes[0]
    for ax, cfg in zip(axes, MODELS):
        d = D[cfg]
        m = d['best']
        w = d['walks'][m]
        bound = d['bound']
        pts = [(v[0], v[1]) for v in d['pairs']['scoring'].values()]
        hpts = [(v[0], v[1]) for v in d['pairs']['heldout'].values()]
        allv = [x for pr in pts + hpts for x in pr]
        lo, hi = max(min(allv) / 2, 1e-1), max(allv) * 2
        ax.plot([lo, hi], [lo, hi], color='#cccccc', lw=0.8, zorder=0)
        ax.axhline(bound, color=MUTED, lw=0.8, ls='--', zorder=0)
        ax.axvline(bound, color=MUTED, lw=0.8, ls='--', zorder=0)
        ax.text(hi / 1.3, bound * 1.15, f'blow-up threshold ({bound:g})', ha='right', va='bottom', fontsize=6.6,
                color=MUTED)
        ax.scatter(*zip(*pts), color=COLOR[m], marker=MARKER[m], s=26, edgecolor='white', lw=0.5, zorder=3,
                   label='scoring pairs (test 0–99)')
        ax.scatter(*zip(*hpts), facecolor='none', edgecolor=COLOR[m], marker=MARKER[m], s=26, lw=1.0, zorder=2,
                   label='held-out pairs (test 100–199)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        es = [short_e(e) for e in w['edges']]
        es_txt = ', '.join(es[:3]) + (f', … (+{len(es) - 3})' if len(es) > 3 else '')
        s, h = w['set']['blown']
        ax.set_title(f"{LABEL[cfg]}: {M_LABEL[m]}, {len(es)} edge{'s' if len(es) != 1 else ''}"
                     + ('  ✓' if w['diagnoses'] else '') + f"\n{es_txt}\nblown left: {s}/{d['n'][0]} scoring + "
                     f"{h}/{d['n'][1]} held out", fontsize=8, color=INK)
        ax.set_xlabel('worst cell error, original model', fontsize=8, color=INK)
        style(ax)
    axes[0].set_ylabel('worst cell error, edited model', fontsize=8, color=INK)
    axes[0].legend(fontsize=7, frameon=False, loc='upper left')
    fig.suptitle('Blown pairs before and after the best edit per model (blown-pair scores, strict rule)', fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, 'single_task_blowup_edits_pairs')


# SALSA-CLRS plot style (plot_multitask_circuits.py, after new_experiments/salsa-clrs_circuits.ipynb): serif 15 pt,
# default color cycle with the notebook's markers, legend below, light grid. Copied here rather than imported, since
# importing plot_multitask_circuits changes the global rcParams; applied only inside plot_walk_mse.
SALSA_STYLE = {'weight': ('C0', 'o'), 'weight_grad': ('C1', 's'), 'EAP': ('C2', '^'), 'EAP-IG': ('C3', 'd')}
SALSA_RC = {'font.size': 15, 'font.family': 'serif'}


def plot_walk_mse(cfg, D, plt, heldout=None, mse1x=None, small=False, column=False):
    '''Val MSE and test MSE (test pairs 0-99, log) along each strict walk (blown-pair scores) of one model, in the
    SALSA-CLRS plot style (user, 2026-11-11: "Plot the NW seed 4 walk by MSE vs. edges", then "Add this [test MSE] to
    the NW seed 4 figure as well, in the style of the SALSA-CLRS plots"). Val MSE from the step rows (start point: the
    original model's val MSE, base row); test MSE from the cache. With `heldout` (the compute_heldout cache), the
    right panel shows the held-out test pairs 100-199 instead, in a separate figure file. With `mse1x` (the
    compute_mse1x cache), the walks of the MSE-only rule (val MSE <= 1x) instead of the strict rule; `heldout` is then
    a flag.'''
    task = B.SINGLE[cfg]['tasks'][0]
    rows = read_rows(B.single_path(cfg, 1.0) if mse1x else B.single_path(cfg, strict=True))
    base = [r for r in read_rows(B.paths(cfg)['rows']) if r['method'] == 'none'][0]
    o = base['val'][task]['mse']
    # `small` (user, 2026-11-12: "Can you generate the figure in a smaller size?"): about half the width, fonts
    # and marks scaled down, saved as *_small
    # `column` (user, 2026-11-12: "Make it a paper column width"): 3.3 in wide, the two panels stacked, saved as
    # *_column
    rc = {**SALSA_RC, 'font.size': 8} if column else {**SALSA_RC, 'font.size': 10} if small else SALSA_RC
    with plt.rc_context(rc):
        if column:
            fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.6), sharex=True)
        else:
            fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5) if small else (12, 4.4), sharex=True)
        for m in METHODS:
            kept = [r for r in rows if r['type'] == 'step' and r['ranking'] == 'blown' and r['method'] == m
                    and r['kept']]
            val = [o] + [r['val_mse'][task] for r in kept]
            if mse1x:
                test = mse1x['walks'][m]['heldout_mse' if heldout else 'test_mse']
            else:
                test = heldout['walks'][m] if heldout else D[cfg]['walks'][m]['test_mse']
            assert len(test) == len(val), (cfg, m, len(test), len(val))
            color, marker = SALSA_STYLE[m]
            label = M_LABEL[m]
            # EAP-IG is drawn hollow: its walk coincides with EAP's on NW seed 4
            kw = dict(color=color, marker=marker, mfc='none' if m == 'EAP-IG' else color, mew=0.8 if column else 1 if small else 1.5,
                      label=label, **(dict(ms=3, lw=1) if column else dict(ms=4, lw=1.2) if small else {}))
            axes[0].plot(range(len(val)), val, **kw)
            axes[1].plot(range(len(test)), test, **kw)
        axes[0].axhline(o, color='gray', linestyle='dashed', label='Original model')
        t0 = test[0]  # the original model: the same start point for every walk
        axes[1].axhline(t0, color='gray', linestyle='dashed')
        axes[1].set_yscale('log')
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
        name = f"single_task_blowup_edits_walk_{'mse1x_' if mse1x else ''}{'heldout_' if heldout else ''}mse_{cfg}{'_column' if column else '_small' if small else ''}"
        for ext in ('png', 'pdf'):
            fig.savefig(p('figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'wrote figures/{name}.{{png,pdf}}')


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = json.load(open(CACHE))
    plot_walk_mse('nw_full_seed4', D, plt)
    if os.path.exists(heldout_cache('nw_full_seed4')):
        plot_walk_mse('nw_full_seed4', D, plt, json.load(open(heldout_cache('nw_full_seed4'))))
    if os.path.exists(mse1x_cache('nw_full_seed4')):
        R = json.load(open(mse1x_cache('nw_full_seed4')))
        plot_walk_mse('nw_full_seed4', D, plt, mse1x=R)
        plot_walk_mse('nw_full_seed4', D, plt, heldout=True, mse1x=R)
        plot_walk_mse('nw_full_seed4', D, plt, mse1x=R, small=True)
        plot_walk_mse('nw_full_seed4', D, plt, heldout=True, mse1x=R, small=True)
        plot_walk_mse('nw_full_seed4', D, plt, mse1x=R, column=True)
        plot_walk_mse('nw_full_seed4', D, plt, heldout=True, mse1x=R, column=True)
    plot_walk(D, plt)
    plot_metrics(D, plt)
    plot_pairs(D, plt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stages', nargs='+', default=['compute', 'plot'])
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if 'compute' in args.stages:
        compute(args.threads)
    if 'heldout' in args.stages:
        compute_heldout('nw_full_seed4', args.threads)
    if 'mse1x' in args.stages:
        compute_mse1x('nw_full_seed4', args.threads)
    if 'plot' in args.stages:
        plot()


if __name__ == '__main__':
    main()
