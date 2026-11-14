'''
One-off repair for the per-sample weight_grad scores (keys `weight_grad_<task>`).

`calculate_scores` used to zero the addition (residual) edges module by module. An addition edge into a
module mapped later was overwritten again, so the result depended on the order of the score dict. That
order is the forward order for every method except per-sample weight_grad, whose dict is filled by
backward hooks. So only `weight_grad_<task>` gave nonzero scores to addition edges (~60-70 per task).
calculate_scores now zeroes them after mapping every module (SALSACLRSComputationGraph.py).

This script, instead of rescoring:
  1. sets `weight_grad_<task>` to 0 on every addition edge in scored/G_scores_*.pt, and checks the result
     against a fresh scoring with the fixed code (seed 0, zero corruption, bfs);
  2. drops the cached `weight_grad_<task>` greedy orders from orders/*.pt;
  3. drops every result row that used a per-sample weight_grad circuit: metric rows and Jaccard rows
     with method / method2 == 'weight_grad' in results/{zero,random,patch_*}_seed*.jsonl, and the
     weight_grad rows of results/cross_seed*.jsonl and results/task_jaccard_*.jsonl.
Rerun run_circuits.py (circuits, --cross_corruption, --task_jaccard, --ablation patch) afterwards.
Backups: backup_weight_grad_addition/.

    python repair_weight_grad_addition.py [--skip_check]

This was run before switch_abs_default.py, when the unsuffixed `weight_grad` was the per-sample score. It uses
that old naming, so it refuses to run once the switch has been applied (it would delete the new default
weight_grad, the library score, instead).
'''
import argparse
import glob
import json
import os

import numpy as np
import torch

from common import algorithms, build_graph, build_model, criteria, p, scoring_data

BAD = 'weight_grad'


def addition_edges(seed):
    G = build_graph(build_model(seed, torch.device('cpu')))
    return G, [e for e in G.edges if G.edges[e].get('addition', False)]


def repair_scores():
    for path in sorted(glob.glob(p('scored', 'G_scores_*_seed*.pt'))):
        seed = int(path.rsplit('seed', 1)[1].split('.')[0])
        _, add = addition_edges(seed)
        scores = torch.load(path, weights_only=False)
        n = 0
        for e in add:
            for t in algorithms:
                k = f'{BAD}_{t}'
                if scores[e].get(k, 0.0) != 0.0:
                    scores[e][k] = 0.0
                    n += 1
        torch.save(scores, path)
        print(f'{os.path.basename(path)}: zeroed {n} addition-edge scores')


def check():
    '''Repaired stored scores == fresh per-sample weight_grad with the fixed calculate_scores.'''
    task = 'bfs'
    model = build_model(0, torch.device('cuda'))
    G = build_graph(model)
    clean, corr = scoring_data(task, 'zero')
    G.calculate_scores(task, clean, corr, criteria()[task], which=BAD)
    stored = torch.load(p('scored', 'G_scores_zero_seed0.pt'), weights_only=False)
    edges = list(G.edges)
    fresh = np.array([G.edges[e][f'{BAD}_{task}'] for e in edges])
    rep = np.array([stored[e][f'{BAD}_{task}'] for e in edges])
    err = np.max(np.abs(fresh - rep)) / np.max(np.abs(fresh))
    same_zero = np.array_equal(fresh == 0, rep == 0)
    print(f'check (seed 0, zero, {task}): max relative difference {err:.2e}, same zero pattern {same_zero}')
    assert err < 1e-5 and same_zero, 'repaired scores differ from a fresh scoring'


def repair_orders():
    for path in sorted(glob.glob(p('orders', '*_seed*.pt'))):
        cache = torch.load(path, weights_only=False)
        drop = [k for k in cache if k.startswith(f'{BAD}_') and k[len(BAD) + 1:] in algorithms]
        for k in drop:
            del cache[k]
        torch.save(cache, path)
        print(f'{os.path.basename(path)}: dropped {len(drop)} orders')


def repair_results():
    for path in sorted(glob.glob(p('results', '*_seed*.jsonl'))):
        rows = [json.loads(l) for l in open(path)]
        keep = [r for r in rows if BAD not in (r.get('method'), r.get('method2'))]
        with open(path, 'w') as f:
            for r in keep:
                f.write(json.dumps(r) + '\n')
        print(f'{os.path.basename(path)}: dropped {len(rows) - len(keep)} of {len(rows)} rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip_check', action='store_true')
    args = ap.parse_args()
    from switch_abs_default import already_switched
    if already_switched():
        raise SystemExit('switch_abs_default.py has been applied: `weight_grad` is no longer the per-sample score. '
                         'This repair was already applied before the switch and must not be rerun.')
    repair_scores()
    if not args.skip_check:
        check()
    repair_orders()
    repair_results()


if __name__ == '__main__':
    main()
