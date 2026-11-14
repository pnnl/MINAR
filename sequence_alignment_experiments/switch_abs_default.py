'''
One-off switch of the multi-task default absolute-value convention from per sample to after summing,
as in ../salsa_clrs_eap_fix/switch_abs_default.py.

Before: `weight_grad`, `EAP`, `EAP-IG` took |score| per sample, then summed, and `<method>-after` took
|sum over samples|. After: the unsuffixed names take |sum over samples| (MINAR's convention and the
SALSA-CLRS default), and the per-sample variants are `<method>-per_sample`. Nothing is rescored:
  1. score keys in scored/multitask_*.pt and greedy-order keys in orders/multitask_*.pt are renamed;
  2. `method` / `method2` are renamed in results/multitask_*.jsonl (circuit and cross-corruption rows);
  3. the early-stopping rows ('stop') of the zero-corruption results are dropped. Those runs had only the
     per-sample methods, so their stopping point was decided without the new defaults; rerunning
     run_multitask_circuits.py with all methods decides it again over all of them (gap and random runs
     already had every method).
A check afterwards recomputes greedy orders from the renamed scores and compares them with the renamed
orders cache. Backups: backup_abs_per_sample_default/{scored,orders,results}. Refuses to run twice.

    python switch_abs_default.py
'''
import glob
import json
import os
import shutil

import torch

from run_multitask_circuits import MultiTaskDPGNNComputationGraph, greedy_order, load_model, p

BASE = ['weight_grad', 'EAP', 'EAP-IG']
RENAME = {**{m: f'{m}-per_sample' for m in BASE}, **{f'{m}-after': m for m in BASE}}
TASKS = ('lcs', 'sw', 'nw')
BACKUP = p('backup_abs_per_sample_default')


def split_key(key):
    method, _, task = key.rpartition('_')
    return (method, task) if task in TASKS and method else None


def rename_key(key):
    parts = split_key(key)
    if parts is None:
        return key
    method, task = parts
    return f'{RENAME.get(method, method)}_{task}'


def files(sub, pattern):
    return sorted(glob.glob(p(sub, pattern)))


def already_switched():
    for path in files('scored', 'multitask_*.pt'):
        attrs = next(iter(torch.load(path, weights_only=False).values()))
        if any(split_key(k) and split_key(k)[0].endswith('-per_sample') for k in attrs):
            return True
    return False


def backup():
    if os.path.exists(BACKUP):
        raise SystemExit(f'{BACKUP} exists; refusing to overwrite a backup')
    for sub, pattern in [('scored', 'multitask_*.pt'), ('orders', 'multitask_*.pt'), ('results', 'multitask_*')]:
        os.makedirs(os.path.join(BACKUP, sub))
        for f in files(sub, pattern):
            shutil.copy2(f, os.path.join(BACKUP, sub))
    print(f'backed up the multitask scores, orders and results to {BACKUP}')


def switch_scores():
    for path in files('scored', 'multitask_*.pt'):
        scores = torch.load(path, weights_only=False)
        scores = {e: {rename_key(k): v for k, v in attrs.items()} for e, attrs in scores.items()}
        torch.save(scores, path)
        keys = sorted({split_key(k)[0] for k in next(iter(scores.values())) if split_key(k)})
        print(f'{os.path.basename(path)}: {keys}')


def switch_orders():
    for path in files('orders', 'multitask_*.pt'):
        cache = torch.load(path, weights_only=False)
        torch.save({rename_key(k): v for k, v in cache.items()}, path)
        print(f'{os.path.basename(path)}: renamed {len(cache)} orders')


def switch_results():
    for path in files('results', 'multitask_*.jsonl'):
        rows = [json.loads(l) for l in open(path)]
        zero = path.endswith('_zero.jsonl')
        out = []
        for r in rows:
            if zero and r['type'] == 'stop':
                continue
            for k in ['method', 'method2']:
                if r.get(k) in RENAME:
                    r[k] = RENAME[r[k]]
            out.append(r)
        with open(path, 'w') as f:
            for r in out:
                f.write(json.dumps(r) + '\n')
        print(f'{os.path.basename(path)}: {len(rows)} rows' + (f', dropped {len(rows) - len(out)} stop rows' if zero else ''))


def check():
    '''Greedy orders recomputed from the renamed scores == renamed orders cache.'''
    for config, seed, corruption in [('lam0_wd0', 0, 'gap'), ('lam0.0001_a1_wb_decay', 2, 'random'),
                                     ('lam0.0001_a0.5', 1, 'zero')]:
        G = MultiTaskDPGNNComputationGraph(load_model(config, seed, torch.device('cpu')))
        tag = f'{config}_seed{seed}_{corruption}'
        for (u, v), attrs in torch.load(p('scored', f'multitask_{tag}.pt'), weights_only=False).items():
            G.edges[(u, v)].update(attrs)
        cache = torch.load(p('orders', f'multitask_{tag}.pt'), weights_only=False)
        edge_id = {e: i for i, e in enumerate(G.edges)}  # as in run_multitask_circuits.load_orders
        keys = [k for k in ['weight_grad_lcs', 'EAP_sw', 'EAP-IG_nw', 'weight_grad-per_sample_lcs',
                            'EAP-per_sample_sw', 'EAP-IG-per_sample_nw'] if k in cache]
        for key in keys:
            order = torch.tensor([edge_id[e] for e in greedy_order(G, key)], dtype=torch.int32)
            same = torch.equal(order, cache[key])
            print(f'check {tag} {key}: order matches cache {same}')
            assert same, (tag, key)


def main():
    if already_switched():
        raise SystemExit('scored/ already has <method>-per_sample keys; the switch has been applied')
    backup()
    switch_scores()
    switch_orders()
    switch_results()
    check()


if __name__ == '__main__':
    main()
