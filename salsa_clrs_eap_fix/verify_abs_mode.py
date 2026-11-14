'''
Checks for abs_mode='per_sample' against the default abs_mode='after' (GPU, ~1 min):
  1. batch with one corrupted graph and the rest clean (corrupted == clean, so their per-graph terms are 0):
     per_sample == after for EAP / EAP-IG, wherever the corrupted graph sits in the batch
     (catches rows assigned to the wrong graph, for both node- and edge-level modules)
  2. per_sample >= after (triangle inequality) on a fully corrupted batch, and strictly larger somewhere
  3. after-mode and per-sample EAP on the 128 scoring samples == cached scored/G_scores_zero_seed0.pt
     (keys EAP_bfs and EAP-per_sample_bfs)
  4. weight_grad per_sample: per-graph terms of the batch gradient sum to it; per_sample >= after

    python verify_abs_mode.py
'''
import sys

import networkx as nx
import numpy as np
import torch

from common import build_graph, build_model, criteria, p, scoring_data

ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def scores(G, task, clean, corr, loss, which, abs_mode, batch_size, **kw):
    G.calculate_scores(task, clean, corr, loss, which=which, batch_size=batch_size, abs_mode=abs_mode, **kw)
    attrs = nx.get_edge_attributes(G, f'{which}_{task}')
    return np.array([attrs[e] for e in G.edges])


def main():
    device = torch.device('cuda')
    model = build_model(0, device)
    G = build_graph(model)
    losses = criteria()
    for task in ['bfs', 'dijkstra']:
        clean, corr = scoring_data(task, 'zero')
        for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 3})]:
            for pos in [0, 2, 3]:
                mixed = [corr[i] if i == pos else clean[i] for i in range(4)]
                a = scores(G, task, clean[:4], mixed, losses[task], which, 'after', 4, **kw)
                s = scores(G, task, clean[:4], mixed, losses[task], which, 'per_sample', 4, **kw)
                check(f'{task} {which}: one corrupted graph at {pos}: per_sample == after',
                      # clean graphs' deltas are float noise (separate forward pass), not exactly 0
                      np.abs(s - a).max() <= 1e-5 * a.max(),
                      f'(max rel diff {np.abs(s - a).max() / a.max():.1e})')
            a = scores(G, task, clean[:8], corr[:8], losses[task], which, 'after', 8, **kw)
            s = scores(G, task, clean[:8], corr[:8], losses[task], which, 'per_sample', 8, **kw)
            tol = 1e-5 * a.max()
            check(f'{task} {which}: per_sample >= after, strictly somewhere', (s >= a - tol).all() and (s > a + tol).any(),
                  f'(min s-a {np.min(s - a):.1e}; {(s > a + tol).mean():.1%} of edges larger)')

    clean, corr = scoring_data('bfs', 'zero')
    a = scores(G, 'bfs', clean, corr, losses['bfs'], 'EAP', 'after', 32)
    cached = torch.load(p('scored', 'G_scores_zero_seed0.pt'), weights_only=False)
    ref = np.array([cached[e]['EAP_bfs'] for e in G.edges])
    check('after-mode EAP unchanged vs cached scores', np.allclose(a, ref, rtol=1e-4, atol=1e-6 * ref.max()),
          f'(max rel diff {np.abs(a - ref).max() / ref.max():.1e})')
    s = scores(G, 'bfs', clean, corr, losses['bfs'], 'EAP', 'per_sample', 32)
    ref = np.array([cached[e]['EAP-per_sample_bfs'] for e in G.edges])
    check('per-sample EAP unchanged vs cached scores', np.allclose(s, ref, rtol=1e-4, atol=1e-6 * ref.max()),
          f'(max rel diff {np.abs(s - ref).max() / ref.max():.1e})')
    for task in ['bfs', 'dijkstra']:  # per-graph terms sum to the batch gradient (asserted inside the score function)
        clean, corr = scoring_data(task, 'zero')
        a = scores(G, task, clean[:8], corr[:8], losses[task], 'weight_grad', 'after', 8)
        s = scores(G, task, clean[:8], corr[:8], losses[task], 'weight_grad', 'per_sample', 8)
        tol = 1e-5 * a.max()
        check(f'{task} weight_grad: per-graph split, per_sample >= after, strictly somewhere',
              np.isfinite(s).all() and (s >= a - tol).all() and (s > a + tol).any(),
              f'({(s > a + tol).mean():.1%} of edges larger)')
    print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
