# One-off analysis, 2026-11-10 ~07:50 (README, 'Configs and choices', step 3). Read-only; prints the report
# saved as smooth_rule.txt: the bias-penalty search re-ranked with val accuracy averaged over the last
# 10 / 20 epochs. Conclusion: at lr 1e-3 the single-epoch selection is close to a coin flip.
'''Re-rank the bias-penalty search under a smoothed selection rule (read-only; prints a report).'''
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # sequence_alignment_experiments/
sys.path.insert(0, HERE); os.chdir(HERE)
import summarize_multitask_sweep as SM
from model.MultiTaskDPGNN import MultiTaskDPGNN
from sweep_multitask_bias import CENTRE, name, neighbours, LAMS, ALPHAS, WDS
T = ['lcs', 'sw', 'nw']
s = json.load(open('metrics/multitask_sweep_wb_seed0.json'))
best_rows = {r['config']: r for r in s['rows']}
best_rows['lam0_wd0'] = s['baseline_row']
splits = SM.load_splits()

def final_test(cfg):
    m = MultiTaskDPGNN(); m.load_state_dict(torch.load(f'checkpoints/multitask/{cfg}/seed_0/final_model.pt', map_location='cpu')); m.eval()
    ev = SM.evaluate(m, splits)
    return float(np.mean([ev['test'][t]['acc'] for t in T])), {t: ev['val'][t]['acc'] for t in T}

info = {}
for cfg in best_rows:
    h = json.load(open(f'checkpoints/multitask/{cfg}/seed_0/history.json'))
    W = 10
    info[cfg] = {'val_sm': {t: float(np.mean([v[t]['cell_acc'] for v in h['val'][-W:]])) for t in T},
                 'val20': {t: float(np.mean([v[t]['cell_acc'] for v in h['val'][-20:]])) for t in T},
                 'sp_sm': float(np.mean(h['sparsity_1e-2'][-W:])), 'test_best': best_rows[cfg]['mean_test_acc'],
                 'val_best_hist': {t: h['val'][h['best_epoch']][t]['cell_acc'] for t in T}}
    info[cfg]['test_final'], info[cfg]['val_final'] = final_test(cfg)
    print('evaluated', cfg, flush=True)
# consistency: history val at best epoch == summarize val
d = max(abs(info[c]['val_best_hist'][t] - best_rows[c]['val'][t]['acc']) for c in info for t in T)
print(f'\nmax |history val acc at best epoch - summarize val acc| = {d:.2e}')
b = info.pop('lam0_wd0')
print('baseline smoothed val (last 10):', {t: round(b['val_sm'][t], 4) for t in T}, '| last 20:', {t: round(b['val20'][t], 4) for t in T},
      '| test best/final:', round(b['test_best'], 4), round(b['test_final'], 4))

def J(c, vkey='val_sm', test='best'):
    i = info[c]
    vok = all(i[vkey][t] >= b[vkey][t] - 0.005 for t in T)
    tb, tf = i['test_best'], i['test_final']
    bt = b['test_best'] if test == 'best' else b['test_final']
    tval = {'best': tb, 'final': tf, 'both': min(tb, tf)}[test]
    if test == 'both': bt = min(b['test_best'], b['test_final'])
    p = vok and tval >= bt
    return (1, i['sp_sm']) if p else (0, tval), p, vok

for vkey in ['val_sm', 'val20']:
    for test in ['best', 'final', 'both']:
        res = {c: J(c, vkey, test) for c in info}
        order = sorted(res, key=lambda c: res[c][0], reverse=True)
        print(f"\n== val = mean of last {10 if vkey=='val_sm' else 20} epochs, test = {test} checkpoint(s) "
              f"(baseline smoothed the same way) -> best: {order[0]}")
        for c in order:
            i = info[c]
            old = best_rows[c]['passes']
            print(f"  {c:28s} passes {'Y' if res[c][1] else 'n'} (orig {'Y' if old else 'n'})  val ok {'Y' if res[c][2] else 'n'}  "
                  + ' '.join(f"{t} {100*(i[vkey][t]-(b[vkey][t]-0.005)):+.2f}" for t in T)
                  + f"  test best {i['test_best']:.4f} final {i['test_final']:.4f}  sparsity(last10) {i['sp_sm']:.3f}")
        # search decisions: which trained configs would now beat their parent, and which neighbours are untrained
        par = {r['config']: r['parent'] for r in s['rows']}
        flips = [(c, p) for c, p in par.items() if p and ((res[c][0] > res[p][0]) != bool(next(r for r in s['rows'] if r['config']==c).get('better_than_parent')))]
        print('  search decisions that would flip (config vs parent):', [(c, 'now better' if res[c][0] > res[p][0] else 'now worse') for c, p in flips] or 'none')
