'''
One-off switch of the default absolute-value convention from per sample to after summing (overall).

Before: `weight_grad`, `EAP`, `EAP-IG` took |score| per sample, then summed, and `<method>-after` took
|sum over samples|. After: the unsuffixed names take |sum over samples| (the library's convention, and
1.5-3x faster to score), and the per-sample variants are `<method>-per_sample`. Nothing is rescored:
  1. score keys in scored/G_scores_*.pt and greedy-order keys in orders/*.pt are renamed;
  2. `method` / `method2` are renamed in every results/*.jsonl row, and Jaccard rows stored for both
     orders of the same pair (by different earlier runs) are collapsed into one, after checking they agree;
  3. method names are renamed in results/timing_seed*.json.
The library weight_grad (new_experiments/ cache) is the same score as the new default weight_grad and is
now loaded under that name (common.LIBRARY_RENAME). A check afterwards recomputes greedy orders from the
renamed scores and compares them with the renamed orders cache.

Backups: backup_abs_per_sample_default/{scored,orders,results}. Refuses to run twice.

    python switch_abs_default.py
'''
import glob
import json
import os
import shutil

import torch

from common import build_graph, build_model, load_all_scores, p, split_score_key
from incremental_circuits import greedy_order

BASE = ['weight_grad', 'EAP', 'EAP-IG']
RENAME = {**{m: f'{m}-per_sample' for m in BASE}, **{f'{m}-after': m for m in BASE}}
BACKUP = p('backup_abs_per_sample_default')


def rename_key(key):
    parts = split_score_key(key)
    if parts is None:
        return key
    method, task = parts
    return f'{RENAME.get(method, method)}_{task}'


def already_switched():
    for path in glob.glob(p('scored', 'G_scores_*_seed*.pt')):
        attrs = next(iter(torch.load(path, weights_only=False).values()))
        if any(split_score_key(k) and split_score_key(k)[0].endswith('-per_sample') for k in attrs):
            return True
    return False


def backup():
    for sub in ['scored', 'orders', 'results']:
        dst = os.path.join(BACKUP, sub)
        if os.path.exists(dst):
            raise SystemExit(f'{dst} exists; refusing to overwrite a backup')
        shutil.copytree(p(sub), dst)
    print(f'backed up scored/, orders/, results/ to {BACKUP}')


def switch_scores():
    for path in sorted(glob.glob(p('scored', 'G_scores_*_seed*.pt'))):
        scores = torch.load(path, weights_only=False)
        scores = {e: {rename_key(k): v for k, v in attrs.items()} for e, attrs in scores.items()}
        torch.save(scores, path)
        keys = sorted({split_score_key(k)[0] for k in next(iter(scores.values())) if split_score_key(k)})
        print(f'{os.path.basename(path)}: {keys}')


def switch_orders():
    for path in sorted(glob.glob(p('orders', '*_seed*.pt'))):
        cache = torch.load(path, weights_only=False)
        torch.save({rename_key(k): v for k, v in cache.items()}, path)
        print(f'{os.path.basename(path)}: renamed {len(cache)} orders')


def switch_results():
    for path in sorted(glob.glob(p('results', '*_seed*.jsonl'))):
        rows = [json.loads(l) for l in open(path)]
        out, seen, merged = [], {}, 0
        for r in rows:
            for k in ['method', 'method2']:
                if r.get(k) in RENAME:
                    r[k] = RENAME[r[k]]
            if r.get('type') == 'jaccard':
                key = (r['seed'], r['corruption'], r['task'], r['K'], frozenset([r['method'], r['method2']]))
                if key in seen:
                    first = seen[key]
                    assert abs(first['jaccard'] - r['jaccard']) < 1e-9 and \
                        abs(first['weighted_jaccard'] - r['weighted_jaccard']) < 1e-9, (path, key)
                    merged += 1
                    continue
                seen[key] = r
            out.append(r)
        with open(path, 'w') as f:
            for r in out:
                f.write(json.dumps(r) + '\n')
        print(f'{os.path.basename(path)}: {len(rows)} rows, {merged} duplicate Jaccard pairs collapsed')


def switch_timing():
    for path in sorted(glob.glob(p('results', 'timing_seed*.json'))):
        T = json.load(open(path))
        for r in T['scoring']:
            r['method'] = RENAME.get(r['method'], r['method'])
        json.dump(T, open(path, 'w'), indent=1)
        print(f'{os.path.basename(path)}: {sorted({r["method"] for r in T["scoring"]})}')


def check():
    '''Greedy orders recomputed from the renamed scores == renamed orders cache.'''
    for seed, corruption in [(0, 'zero'), (1, 'random')]:
        G = build_graph(build_model(seed, torch.device('cpu')))
        load_all_scores(G, seed, corruption)
        cache = torch.load(p('orders', f'{corruption}_seed{seed}.pt'), weights_only=False)
        edge_id = {e: i for i, e in enumerate(G.edges)}  # as in run_circuits.load_orders
        for key in ['weight_grad_bfs', 'EAP_dijkstra', 'EAP-IG_bridges', 'weight_grad-per_sample_bfs',
                    'EAP-per_sample_dijkstra', 'EAP-IG-per_sample_bridges']:
            order = torch.tensor([edge_id[e] for e in greedy_order(G, key)], dtype=torch.int32)
            same = torch.equal(order, cache[key])
            print(f'check seed {seed} {corruption} {key}: order matches cache {same}')
            assert same, key


def main():
    if already_switched():
        raise SystemExit('scored/ already has <method>-per_sample keys; the switch has been applied')
    backup()
    switch_scores()
    switch_orders()
    switch_results()
    switch_timing()
    check()


if __name__ == '__main__':
    main()
