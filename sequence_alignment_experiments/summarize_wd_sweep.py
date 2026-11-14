'''
Weight-decay sweep without the elastic-net penalty (lambda = 0), seed 0 (run_wd_sweep.sh; README, "Weight-decay sweep").

Configs lam0_wd{wd} for wd in {0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}. lam0_wd0 and lam0_wd0.01 are the first sweep's
100-epoch runs; the others were trained for 150 epochs at constant lr 1e-3 (seeded, so epochs 1-100 are exactly a
100-epoch run). lam0_wd0 was still improving at epoch 100, so it was retrained from scratch for 150 epochs into
checkpoints/multitask/_wd150/lam0_wd0/seed_0 (the original kept no optimizer state); its first 100 epochs are compared
with the original. No lr-3e-5 decay phase. Per the user's instruction:
  still improving at epoch 100  : the best mean val MSE of epochs 81-100 is >= 10% below the best of epochs 1-80
                                  -> read the run at its best epoch <= 150 ("another 50 epochs")
  otherwise                     -> read it at its best epoch <= 100
  reasonable                    : at that reading, val accuracy within 0.5 points of lam0_wd0 (100 epochs) on every task
"Best epoch" is the lowest mean val MSE, as best_model.pt. At the reading, the model (epochs/epoch_XXX.pt, or
best_model.pt for the two older runs) is evaluated on the 100 test pairs: accuracy, MSE, blown pairs (max |pred - H| >
the largest |H| of the task on the test set, as in diagnose_blowup_multitask.py) and the weight-only large-|h| gains.
The decayed lam0_wd0 / lam0_wd0.01 (checkpoints/multitask/_decay/) are listed for reference.

    python summarize_wd_sweep.py  -> metrics/multitask_wd_sweep_seed0.json, results/multitask_wd_sweep.md,
                                     figures/multitask_wd_sweep.{png,pdf}
'''
import json
import os

import numpy as np
import torch

from diagnose_blowup_multitask import gains
from model.MultiTaskDPGNN import MultiTaskDPGNN
from run_multitask_circuits import TASKS, p

WDS = ['0', '0.0001', '0.001', '0.003', '0.01', '0.03', '0.1']
IMPROVE = 0.10  # still improving: best of epochs 81-100 at least 10% below the best of epochs 1-80
TITLES = {'lcs': 'LCS', 'sw': 'SW', 'nw': 'NW'}


def mean_val_mse(h):
    return [float(np.mean([v[t]['mse'] for t in TASKS])) for v in h['val']]


@torch.no_grad()
def test_metrics(model, test):
    out = {}
    for t in TASKS:
        bound = float(max(d[f'H_{t}'].abs().max() for d in test))
        se = n = correct = blown = 0
        for d in test:
            e = model(d, t).flatten() - d[f'H_{t}']
            se += float((e ** 2).sum())
            n += e.numel()
            correct += int((e.abs() < 0.5).sum())
            blown += int(float(e.abs().max()) > bound)
        out[t] = {'acc': correct / n, 'mse': se / n, 'blown': blown}
    return out


def load(path):
    m = MultiTaskDPGNN()
    m.load_state_dict(torch.load(path, map_location='cpu'))
    m.eval()
    return m


def run_dir(c, seed):
    '''History folder of a sweep run: the 150-epoch rerun of lam0_wd0 lives in _wd150/.'''
    ext = p('checkpoints', 'multitask', '_wd150', c, f'seed_{seed}')
    if os.path.exists(os.path.join(ext, 'history.json')):
        return ext
    return p('checkpoints', 'multitask', c, f'seed_{seed}')


def stage(c, seed):
    '''Apply the epoch-100 rule to one seed and copy the selected checkpoint to checkpoints/multitask/<c>_sel/seed_<s>/
    (best_model.pt + selection.json with the reading), for run_multitask_circuits.py / fine_k_multitask.py.'''
    import shutil
    torch.set_num_threads(2)
    d = run_dir(c, seed)
    h = json.load(open(os.path.join(d, 'history.json')))
    mse = mean_val_mse(h)
    if len(mse) < 150:
        raise SystemExit(f'{c} seed {seed}: {len(mse)} epochs, expected 150')
    b80, b100 = min(mse[:80]), min(mse[80:100])
    improving = b100 <= (1 - IMPROVE) * b80
    horizon = 150 if improving else 100
    e = int(np.argmin(mse[:horizon]))
    ck = os.path.join(d, 'epochs', f'epoch_{e:03d}.pt')
    out = p('checkpoints', 'multitask', f'{c}_sel', f'seed_{seed}')
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(ck, os.path.join(out, 'best_model.pt'))
    test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:100]
    model = load(ck)
    sel = {'config': c, 'seed': seed, 'source': os.path.relpath(ck, p()), 'improving_at_100': improving,
           'best_80': b80, 'best_81_100': b100, 'horizon': horizon, 'epoch': e + 1,
           'val': {t: {'acc': h['val'][e][t]['cell_acc'], 'mse': h['val'][e][t]['mse']} for t in TASKS},
           'sparsity_1e-2': h['sparsity_1e-2'][e], 'test': test_metrics(model, test),
           'gains': {k: x['gain'] for k, x in gains(model).items()}}
    json.dump(sel, open(os.path.join(out, 'selection.json'), 'w'), indent=1)
    print(f"{c} seed {seed}: improving {improving}, epoch {e + 1} (<= {horizon}) -> {out}; val acc "
          f"{[round(sel['val'][t]['acc'], 4) for t in TASKS]}; test MSE {[float('%.3g' % sel['test'][t]['mse']) for t in TASKS]}")


def main():
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == '--stage':
        return stage(sys.argv[2], int(sys.argv[3]))
    if len(sys.argv) == 2 and sys.argv[1] == '--reasonable':  # configs that pass, for run_wd_followup.sh
        res = json.load(open(p('metrics', 'multitask_wd_sweep_seed0.json')))
        print(' '.join(c for c, x in res['configs'].items() if x['reasonable']))
        return
    torch.set_num_threads(2)
    test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:100]
    base = json.load(open(p('checkpoints', 'multitask', 'lam0_wd0', 'seed_0', 'history.json')))
    base_val = base['val'][base['best_epoch']]
    res = {'rule': {'improving': f'best mean val MSE of epochs 81-100 >= {IMPROVE:.0%} below the best of epochs 1-80',
                    'reasonable': 'val acc >= lam0_wd0 (epoch <= 100) - 0.005 on every task'}, 'configs': {}}
    curves = {}
    for wd in WDS:
        c = f'lam0_wd{wd}'
        d = p('checkpoints', 'multitask', c, 'seed_0')
        f = os.path.join(d, 'history.json')
        if not os.path.exists(f):
            print(f'{c}: not trained')
            continue
        h = json.load(open(f))
        mse = mean_val_mse(h)
        curves[c] = (mse, h['sparsity_1e-2'])
        n = len(mse)
        if n < 100:
            print(f'{c}: only {n} epochs so far')
            continue
        b80, b100 = min(mse[:80]), min(mse[80:100])
        improving = b100 <= (1 - IMPROVE) * b80
        rerun = None
        ext = p('checkpoints', 'multitask', '_wd150', c, 'seed_0')
        if improving and n < 150 and os.path.exists(os.path.join(ext, 'history.json')):
            # a first-sweep run (100 epochs, no optimizer state) retrained from scratch for 150 epochs; seeded, so
            # its first 100 epochs should equal the original run
            h2 = json.load(open(os.path.join(ext, 'history.json')))
            mse2 = mean_val_mse(h2)
            k = min(100, len(mse2))
            rerun = {'path': os.path.relpath(ext, p()), 'epochs': len(mse2),
                     'max_rel_diff_first_100': float(max(abs(a - b) / b for a, b in zip(mse2[:k], mse[:k])))}
            print(f"{c}: 150-epoch rerun, first {k} epochs differ from the original by at most "
                  f"{rerun['max_rel_diff_first_100']:.1e} (relative val MSE)")
            if len(mse2) >= 150:
                d, h, mse, n = ext, h2, mse2, len(mse2)
                curves[c] = (mse, h['sparsity_1e-2'])
        horizon = 150 if improving and n >= 150 else 100
        if improving and n < 150:
            print(f'{c}: still improving but only {n} epochs; reading at <= 100 for now')
        e = int(np.argmin(mse[:horizon]))
        ck = os.path.join(d, 'epochs', f'epoch_{e:03d}.pt')
        if not os.path.exists(ck):  # the first sweep's runs kept only best_model.pt (= best epoch <= 100)
            assert horizon == 100 and e == h['best_epoch'], (c, e, h['best_epoch'])
            ck = os.path.join(d, 'best_model.pt')
        model = load(ck)
        v = h['val'][e]
        reasonable = all(v[t]['cell_acc'] >= base_val[t]['cell_acc'] - 0.005 for t in TASKS)
        tm = test_metrics(model, test)
        g = gains(model)
        res['configs'][c] = {
            'weight_decay': float(wd), 'epochs_trained': n, 'best_80': b80, 'best_81_100': b100,
            'improving_at_100': improving, 'horizon': horizon, 'epoch': e + 1, 'checkpoint': os.path.relpath(ck, p()),
            'rerun_150': rerun,
            'val': {t: {'acc': v[t]['cell_acc'], 'mse': v[t]['mse']} for t in TASKS}, 'reasonable': reasonable,
            'sparsity_1e-2': h['sparsity_1e-2'][e], 'bias_sparsity_1e-2': h['bias_sparsity_1e-2'][e] if 'bias_sparsity_1e-2' in h else None,
            'test': tm, 'gains': {k: x['gain'] for k, x in g.items()}}
        print(f"{c}: improving at 100 {improving} ({b80:.3g} -> {b100:.3g}); read at epoch {e + 1} (<= {horizon}); "
              f"val acc {[round(v[t]['cell_acc'], 4) for t in TASKS]}; test MSE {[float('%.3g' % tm[t]['mse']) for t in TASKS]}; "
              f"blown {[tm[t]['blown'] for t in TASKS]}; sparsity {h['sparsity_1e-2'][e]:.3f}", flush=True)
    ref = {}
    for c in ['lam0_wd0', 'lam0_wd0.01']:
        dd = p('checkpoints', 'multitask', '_decay', c, 'seed_0')
        h = json.load(open(os.path.join(dd, 'history.json')))
        e = h['best_epoch']
        ref[c + ' + decay'] = {'val': {t: {'acc': h['val'][e][t]['cell_acc'], 'mse': h['val'][e][t]['mse']} for t in TASKS},
                               'test': test_metrics(load(os.path.join(dd, 'best_model.pt')), test),
                               'sparsity_1e-2': h['sparsity_1e-2'][e]}
    res['reference_decayed'] = ref
    json.dump(res, open(p('metrics', 'multitask_wd_sweep_seed0.json'), 'w'), indent=1)

    L = ['# Weight-decay sweep, lambda = 0, seed 0', '',
         'Generated by `summarize_wd_sweep.py` (numbers in `metrics/multitask_wd_sweep_seed0.json`). AdamW, lr 1e-3 '
         'constant, no lr-3e-5 decay phase. A run counts as still improving at epoch 100 when the best mean val MSE of '
         f'epochs 81-100 is at least {IMPROVE:.0%} below the best of epochs 1-80; it is then read at its best epoch '
         '<= 150, otherwise at its best epoch <= 100 (lowest mean val MSE). "Reasonable": val accuracy within 0.5 '
         'points of lam0_wd0 on every task. Blown: test pairs whose worst cell error exceeds the largest |H| of the '
         'task. Gain: largest large-|h| step gain (diagnose_blowup_multitask.py; > ~1.05 went with a blow-up).', '',
         '| weight decay | improving at 100 (best 1-80 -> 81-100) | read at epoch | sparsity | val acc LCS / SW / NW | '
         'val MSE | test acc | test MSE | blown | gain | reasonable |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for c, x in res['configs'].items():
        L.append(f"| {x['weight_decay']:g} | {'yes' if x['improving_at_100'] else 'no'} ({x['best_80']:.3g} -> "
                 f"{x['best_81_100']:.3g}) | {x['epoch']} | {x['sparsity_1e-2']:.3f} | " +
                 ' / '.join(f"{x['val'][t]['acc']:.4f}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['val'][t]['mse']:.2g}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['test'][t]['acc']:.3f}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['test'][t]['mse']:.3g}" for t in TASKS) + ' | ' +
                 ' / '.join(str(x['test'][t]['blown']) for t in TASKS) +
                 f" | {max(x['gains'].values()):.3f} | {'yes' if x['reasonable'] else 'no'} |")
    L += ['', 'Reference: the same baselines after the 10-epoch lr-3e-5 continuation:', '',
          '| config | sparsity | val acc | val MSE | test acc | test MSE | blown |', '|---|---|---|---|---|---|---|']
    for c, x in ref.items():
        L.append(f"| {c} | {x['sparsity_1e-2']:.3f} | " + ' / '.join(f"{x['val'][t]['acc']:.4f}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['val'][t]['mse']:.2g}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['test'][t]['acc']:.3f}" for t in TASKS) + ' | ' +
                 ' / '.join(f"{x['test'][t]['mse']:.3g}" for t in TASKS) + ' | ' +
                 ' / '.join(str(x['test'][t]['blown']) for t in TASKS) + ' |')
    sel_rows = []
    for c in res['configs']:
        sd = p('checkpoints', 'multitask', f'{c}_sel')
        for s in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
            f = os.path.join(sd, s, 'selection.json')
            if os.path.exists(f):
                sel_rows.append(json.load(open(f)))
    if sel_rows:
        L += ['', 'Configs that passed, all seeds (the checkpoint used for circuits, `checkpoints/multitask/<config>_sel/`):', '',
              '| config | seed | improving at 100 | epoch | sparsity | val acc | test acc | test MSE | blown | gain |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for x in sel_rows:
            L.append(f"| {x['config']} | {x['seed']} | {'yes' if x['improving_at_100'] else 'no'} | {x['epoch']} | "
                     f"{x['sparsity_1e-2']:.3f} | " + ' / '.join(f"{x['val'][t]['acc']:.4f}" for t in TASKS) + ' | ' +
                     ' / '.join(f"{x['test'][t]['acc']:.3f}" for t in TASKS) + ' | ' +
                     ' / '.join(f"{x['test'][t]['mse']:.3g}" for t in TASKS) + ' | ' +
                     ' / '.join(str(x['test'][t]['blown']) for t in TASKS) + f" | {max(x['gains'].values()):.3f} |")
    L.append('')
    md = p('results', 'multitask_wd_sweep.md')
    open(md, 'w').write('\n'.join(L))
    print('\n'.join(L))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    cmap = plt.get_cmap('viridis')
    for i, (c, (mse, sp)) in enumerate(curves.items()):
        color = cmap(i / max(len(curves) - 1, 1))
        lab = f"wd {c[len('lam0_wd'):]}"
        axes[0].semilogy(range(1, len(mse) + 1), mse, color=color, lw=1.2, label=lab)
        axes[1].plot(range(1, len(sp) + 1), sp, color=color, lw=1.5, label=lab)
    for ax in axes:
        ax.axvline(100, color='0.5', lw=0.8, ls='--')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('mean val MSE')
    axes[1].set_ylabel('processor sparsity (|w| < 1e-2)')
    axes[1].legend(fontsize=9, frameon=False)
    for ext in ['png', 'pdf']:
        fig.savefig(p('figures', f'multitask_wd_sweep.{ext}'), dpi=200, bbox_inches='tight')
    print(f'wrote {md} and figures/multitask_wd_sweep.{{png,pdf}}')


if __name__ == '__main__':
    main()
