'''
Selection of the multi-task config after the low-learning-rate ("decay") phase (README, "Configs and choices").

Every finished seed-0 config of the bias-penalty search (and the lambda=0 baselines) was continued for 10 epochs at
lr 3e-5 from its 100-epoch final_model.pt (analysis/decay_launch.py -> checkpoints/multitask/_decay/<cfg>/seed_0/).
This script applies every selection rule considered on 2026-11-10 to those runs, in two readings:
  best      the continuation's best epoch by mean val MSE (= its best_model.pt)
  smoothed  the last 5 continuation epochs: mean of val / test accuracy, val MSE and sparsity; median of test MSE
Rules (every task must pass; "+test" also requires mean test accuracy >= the baseline's):
  acc            val accuracy >= baseline - 0.5 points                         (the original sweep rule)
  mse_1e-3       val MSE <= baseline + 1e-3                                    (user, 09:15)
  mse_5x         val MSE <= 5 x baseline                                       (user, 09:21)
  mse_5x_cap     mse_5x and test MSE <= 10 x baseline test MSE                 (cap proposed by the assistant, 09:21)
  mse_5x_cap1x   mse_5x and test MSE <= baseline test MSE
The cap was applied by hand in the conversation, not by a script. Its stated winners (best reading:
lam0.0001_a1_wd0.001_wb; smoothed: lam0.0001_a1_wb) are those of the 10x cap, but the cap values quoted alongside them
(0.027 / 0.099 / 0.63) are the baseline's own test MSE, i.e. the 1x cap. Both are recorded; lam0.0001_a1_wb wins
three of the four (cap, reading) combinations.
The baseline is the better lambda=0 config (lam0_wd0 / lam0_wd0.01): by mean val accuracy for `acc`, by mean val MSE
for the MSE rules. Among passing configs the sparsest wins (fraction of processor weights with |w| < 1e-2).

The decision: the user chose lam0.0001_a1_wb (2026-11-10 09:23, "Do the decay phase and circuits for
lam0.0001_a1_wb"), which wins mse_5x_cap+test in the smoothed reading. The checks below reproduce
metrics/multitask_sweep_wb_decay_seed0.json (acc) and metrics/multitask_sweep_wb_decay_mse_seed0.json (mse_1e-3),
which were written by the scratchpad versions of this script, and report the chosen config on seeds 0-2
(checkpoints/multitask/lam0.0001_a1_wb_decay/), where the cap was only ever checked on seed 0.

    python select_decay_config.py      -> metrics/multitask_decay_selection_seed0.json
'''
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = ['lcs', 'sw', 'nw']
BASELINES = ['lam0_wd0', 'lam0_wd0.01']
CHOSEN = 'lam0.0001_a1_wb'
RULES = {
    'acc': 'val acc >= baseline - 0.005 on every task',
    'mse_1e-3': 'val MSE <= baseline + 1e-3 on every task',
    'mse_5x': 'val MSE <= 5 x baseline on every task',
    'mse_5x_cap': 'val MSE <= 5 x baseline and test MSE <= 10 x baseline on every task',
    'mse_5x_cap1x': 'val MSE <= 5 x baseline and test MSE <= baseline on every task',
}


def p(*parts):
    return os.path.join(HERE, *parts)


def reading(h, how):
    '''As in the scratchpad decay_rescore.py / mse_rescore.py.'''
    if how == 'best':
        e = h['best_epoch']
        r = {'val': {t: h['val'][e][t]['cell_acc'] for t in T}, 'test': {t: h['test'][e][t]['cell_acc'] for t in T},
             'val_mse': {t: h['val'][e][t]['mse'] for t in T}, 'test_mse': {t: h['test'][e][t]['mse'] for t in T},
             'sparsity': h['sparsity_1e-2'][e], 'bias_sparsity': h['bias_sparsity_1e-2'][e], 'epoch': e}
    else:
        sl = slice(-5, None)
        r = {'val': {t: float(np.mean([v[t]['cell_acc'] for v in h['val'][sl]])) for t in T},
             'test': {t: float(np.mean([v[t]['cell_acc'] for v in h['test'][sl]])) for t in T},
             'val_mse': {t: float(np.mean([v[t]['mse'] for v in h['val'][sl]])) for t in T},
             'test_mse': {t: float(np.median([v[t]['mse'] for v in h['test'][sl]])) for t in T},
             'sparsity': float(np.mean(h['sparsity_1e-2'][sl])),
             'bias_sparsity': float(np.mean(h['bias_sparsity_1e-2'][sl])), 'epoch': 'last 5'}
    r['mean_val'] = float(np.mean(list(r['val'].values())))
    r['mean_test'] = float(np.mean(list(r['test'].values())))
    return r


def val_ok(rule, r, B):
    if rule == 'acc':
        return all(r['val'][t] >= B['val'][t] - 0.005 for t in T)
    if rule == 'mse_1e-3':
        return max(r['val_mse'][t] - B['val_mse'][t] for t in T) <= 1e-3
    ok = all(r['val_mse'][t] <= 5 * B['val_mse'][t] for t in T)
    if rule.startswith('mse_5x_cap'):
        cap = 1 if rule == 'mse_5x_cap1x' else 10
        ok = ok and all(r['test_mse'][t] <= cap * B['test_mse'][t] for t in T)
    return ok


def fail_score(rule, r, B):
    '''Ranks failing configs, as in the original J (only matters when nothing passes).'''
    if rule == 'acc':
        return r['mean_test']
    if rule == 'mse_1e-3':
        return -max(r['val_mse'][t] - B['val_mse'][t] for t in T)
    return -max(r['val_mse'][t] / B['val_mse'][t] for t in T)


def select(H, rule, with_test, how):
    R = {c: reading(h, how) for c, h in H.items()}
    bases = [c for c in BASELINES if c in R]
    if rule == 'acc':
        b = max(bases, key=lambda c: R[c]['mean_val'])
    else:
        b = min(bases, key=lambda c: np.mean(list(R[c]['val_mse'].values())))
    B = R[b]
    rows = {}
    for c, r in R.items():
        if c in bases:
            continue
        passes = val_ok(rule, r, B) and (not with_test or r['mean_test'] >= B['mean_test'])
        rows[c] = {**r, 'passes': passes,
                   'J': [1, r['sparsity']] if passes else [0, fail_score(rule, r, B)]}
    order = sorted(rows, key=lambda c: rows[c]['J'], reverse=True)
    return {'baseline': b, 'baseline_row': B, 'rows': rows, 'order': order, 'best': order[0],
            'n_pass': sum(r['passes'] for r in rows.values())}


def check_reproduces(out):
    '''The saved scratchpad results must come out identically.'''
    pairs = [('metrics/multitask_sweep_wb_decay_seed0.json', {'best': 'acc+test/best', 'smoothed': 'acc+test/smoothed'})]
    pairs.append(('metrics/multitask_sweep_wb_decay_mse_seed0.json',
                  {'mse+test/best': 'mse_1e-3+test/best', 'mse+test/smoothed': 'mse_1e-3+test/smoothed',
                   'mse/best': 'mse_1e-3/best', 'mse/smoothed': 'mse_1e-3/smoothed'}))
    for path, mapping in pairs:
        saved = json.load(open(p(path)))['readings']
        for old, new in mapping.items():
            a, b = saved[old], out['readings'][new]
            assert a['baseline'] == b['baseline'] and a['best'] == b['best'], (path, old)
            assert {c: r['passes'] for c, r in a['rows'].items()} == {c: r['passes'] for c, r in b['rows'].items()}, \
                (path, old)
            assert a['order'] == b['order'], (path, old)
        print(f'reproduces {os.path.basename(path)}: {", ".join(mapping)}')


def chosen_seeds(out):
    '''The chosen config after its decay, seeds 0-2, against the best-reading baseline thresholds.'''
    B = out['readings']['mse_5x_cap+test/best']['baseline_row']
    res = {}
    for s in range(3):
        f = p('checkpoints', 'multitask', f'{CHOSEN}_decay', f'seed_{s}', 'history.json')
        if not os.path.exists(f):
            continue
        r = reading(json.load(open(f)), 'best')
        res[s] = {**r, 'val_mse_ratio': {t: r['val_mse'][t] / B['val_mse'][t] for t in T},
                  'test_mse_cap': {t: 10 * B['test_mse'][t] for t in T},
                  'passes_mse_5x_cap': val_ok('mse_5x_cap', r, B),
                  'passes_mse_5x_cap1x': val_ok('mse_5x_cap1x', r, B),
                  'passes_mean_test': r['mean_test'] >= B['mean_test']}
    return res


def main():
    cfgs = BASELINES + [r['config'] for r in json.load(open(p('metrics', 'multitask_sweep_wb_seed0.json')))['rows']]
    H = {}
    for c in cfgs:
        f = p('checkpoints', 'multitask', '_decay', c, 'seed_0', 'history.json')
        if os.path.exists(f):
            h = json.load(open(f))
            if len(h['val']) >= 10:
                H[c] = h
    print(f'{len(H)} continuations ({len(H) - len([c for c in BASELINES if c in H])} search configs + baselines)')
    out = {'rules': RULES, 'test_rule': '+test: mean test acc >= baseline mean test acc',
           'readings': {}, 'chosen': CHOSEN, 'chosen_decay_config': f'{CHOSEN}_decay',
           'chosen_by': 'user, 2026-11-10 09:23 ("Do the decay phase and circuits for lam0.0001_a1_wb"), following '
                        "the assistant's recommendation of mse_5x + a test-MSE cap + test acc; it wins that rule in the "
                        'smoothed reading with the 10x cap and in both readings with the 1x cap'}
    for rule in RULES:
        for with_test in [True, False]:
            for how in ['best', 'smoothed']:
                key = f"{rule}{'+test' if with_test else ''}/{how}"
                out['readings'][key] = select(H, rule, with_test, how)
    check_reproduces(out)
    out['chosen_seeds'] = chosen_seeds(out)
    print(f"\n{'rule / reading':28s} pass  winner                      {CHOSEN} passes")
    for key, r in out['readings'].items():
        print(f"{key:28s} {r['n_pass']:>2}/{len(r['rows'])}  {r['best']:27s} {r['rows'][CHOSEN]['passes']}")
    print(f'\n{CHOSEN}_decay per seed (best epoch), against the best-reading baseline:')
    for s, r in out['chosen_seeds'].items():
        print(f"  seed {s}: sparsity {r['sparsity']:.3f}; val MSE / baseline " +
              ' / '.join(f"{r['val_mse_ratio'][t]:.1f}x" for t in T) + '; test MSE ' +
              ' / '.join(f"{r['test_mse'][t]:.3g} (cap {r['test_mse_cap'][t]:.3g})" for t in T) +
              f"; mean test acc {r['mean_test']:.4f}; passes 5x+10x cap {r['passes_mse_5x_cap']}, "
              f"5x+1x cap {r['passes_mse_5x_cap1x']}, test acc {r['passes_mean_test']}")
    json.dump(out, open(p('metrics', 'multitask_decay_selection_seed0.json'), 'w'), indent=1)
    print('\nwrote metrics/multitask_decay_selection_seed0.json')


if __name__ == '__main__':
    main()
