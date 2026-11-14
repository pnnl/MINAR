'''
CPU checks for the multi-task pipeline (run before any long job):
  1. step-count batching == per-sample forward
  2. processor graph: 12,384 edges, weights == module weights
  3. EdgeIndex masks == Circuit._apply_masks; all-edge circuit / empty ablation reproduce the model
  4. IncrementalCircuit == heap-greedy Circuit(prune=True)
  5. EAP row sums == node-level attribution; EAP-IG(steps=1) == EAP; scores finite
  6. driver end-to-end on a tiny config with early stopping + resume

    python verify_multitask.py [--checkpoint path/to/best_model.pt]
'''
import argparse
import json
import os
import shutil
import subprocess
import sys

import torch

from MultiTaskComputationGraph import (MODULE_ORDER, MultiTaskDPGNNComputationGraph, _apply_multitask_loss,
                                       _record_inputs, _weighted_modules, batches_by_steps, compute_eap_ig_scores,
                                       compute_eap_scores)
from ComputationGraph import Circuit
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order, masked
from model.MultiTaskDPGNN import TASKS, MultiTaskDPGNN

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default=None)
args = parser.parse_args()
torch.manual_seed(0)
model = MultiTaskDPGNN()
if args.checkpoint:
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
model.eval()
val = torch.load(os.path.join(HERE, 'data/val_alignments.pt'), weights_only=False)[:60]
clean = torch.load(os.path.join(HERE, 'data_clean/multitask_clean.pt'), weights_only=False)[:6]
gap = torch.load(os.path.join(HERE, 'data_corrupted/multitask_gap.pt'), weights_only=False)[:6]

# 1. batching
batches = batches_by_steps(val, 'cpu')
with torch.no_grad():
    for task in TASKS:
        per_sample = {(d.seq1, d.seq2): model(d, task).flatten() for d in val}
        diff = 0.0
        for b in batches:
            y = model(b, task).flatten()
            for g in range(b.num_graphs):
                ref = per_sample[(b.seq1[g], b.seq2[g])]
                diff = max(diff, float((y[int(b.ptr[g]):int(b.ptr[g + 1])] - ref).abs().max()))
        check(f'step-count batching == per-sample ({task})', diff < 1e-5, f'(max diff {diff:.1e}, {len(batches)} batches)')

# 2. graph
G = MultiTaskDPGNNComputationGraph(model)
check('graph has 12384 edges', G.number_of_edges() == 12384, f'({G.number_of_edges()})')
wmatch = all(torch.allclose(torch.tensor([G[u][f'{n}.{j}']['weight'] for u in G.predecessors(f'{n}.{j}')]),
                            mod.weight.detach()[j]) for n, mod in G.modules.items() for j in range(mod.weight.shape[0]))
check('graph edge weights == module weights', wmatch)

# 5. scores (needed for circuits below)
task = 'sw'
G.calculate_scores(task, clean, gap, which='EAP')
S = compute_eap_scores(model, clean[0], gap[0], task)
modules = _weighted_modules(model)
inputs, corr_inputs, grad_in = {}, {}, {}
with torch.no_grad():
    hs = _record_inputs(modules, corr_inputs)
    out_corr = model(gap[0], task)
    for h in hs:
        h.remove()


def gi_hook(name):
    def hook(module, grad_input, grad_output):
        grad_in.setdefault(name, []).insert(0, grad_input[0].detach().clone())
    return hook


hs = _record_inputs(modules, inputs) + [m.register_full_backward_hook(gi_hook(n)) for n, m in modules.items()]
_apply_multitask_loss(out_corr, model(clean[0], task)).backward()
for h in hs:
    h.remove()
model.zero_grad(set_to_none=True)
for name in MODULE_ORDER:
    node = sum(((c - i) * g).sum(0) for i, c, g in zip(inputs[name], corr_inputs[name], grad_in[name]))
    check(f'EAP row sums == node attribution ({name})', torch.allclose(S[name].sum(1), node, rtol=1e-3, atol=1e-6),
          f'(max diff {float((S[name].sum(1) - node).abs().max()):.1e})')
S_ig = compute_eap_ig_scores(model, clean[0], gap[0], task, steps=1)
check('EAP-IG(steps=1) == EAP', all(torch.allclose(S_ig[n], S[n], rtol=1e-4, atol=1e-7) for n in S))
check('EAP scores finite and nonzero', all(torch.isfinite(S[n]).all() and S[n].abs().sum() > 0 for n in S))

# 3./4. masks and circuits
E = EdgeIndex(G)
key = f'EAP_{task}'
order = greedy_order(G, key)
for K in [50, 300, 2000]:
    ic = IncrementalCircuit(G, order, E).advance(K)
    c = Circuit(model.processor, G, K, key=key, circuit_algorithm='greedy', prune=True)
    check(f'IncrementalCircuit == Circuit(greedy, prune) K={K}', set(c.edges) == ic.active, f'({ic.n_edges} edges)')
b = batches[0]
W0 = {n: m.weight.data.clone() for n, m in G.modules.items()}
with torch.no_grad():
    y_full = model(b, task)
for mode in ['circuit', 'ablate']:
    c._apply_masks(default_one=(mode == 'ablate'), invert=(mode == 'ablate'))
    with torch.no_grad():
        model(b, task)  # pre-hooks mask the weights in place
    W_minar = {n: m.weight.data.clone() for n, m in G.modules.items()}
    c._clear_masks()
    with masked(G, ic.masks, mode, 'cpu'):
        W_mine = {n: m.weight.data.clone() for n, m in G.modules.items()}
    check(f'EdgeIndex masks == _apply_masks ({mode})', all(torch.equal(W_minar[n], W_mine[n]) for n in W0))
full = IncrementalCircuit(G, order, E)
full.advance(len(order))
with torch.no_grad():
    with masked(G, full.masks, 'circuit', 'cpu'):
        y_all = model(b, task)
    with masked(G, IncrementalCircuit(G, [], E).masks, 'ablate', 'cpu'):
        y_none = model(b, task)
check('all-edge circuit == model', torch.allclose(y_all, y_full))
check('ablating empty circuit == model', torch.allclose(y_none, y_full))
check('weights restored', all(torch.equal(W0[n], m.weight.data) for n, m in G.modules.items()))

# 6. driver: tiny config, early stopping and resume
if args.checkpoint:
    cfg = '_verify'
    ck_dir = os.path.join(HERE, 'checkpoints', 'multitask', cfg, 'seed_0')
    os.makedirs(ck_dir, exist_ok=True)
    shutil.copy(args.checkpoint, os.path.join(ck_dir, 'best_model.pt'))
    cmd = [sys.executable, os.path.join(HERE, 'run_multitask_circuits.py'), '--config', cfg, '--seed', '0',
           '--corruption', 'gap', '--Ks', '25', '100', '500', '12384', '--n_val', '20', '--n_test', '5',
           '--ig_steps', '2', '--stop_agreement', '0.0']  # threshold 0: every task must stop at the first K
    try:
        r1 = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        res = os.path.join(HERE, 'results', f'multitask_{cfg}_seed0_gap.jsonl')
        rows = [json.loads(line) for line in open(res)]
        stops = {r['task']: r['K'] for r in rows if r['type'] == 'stop'}
        metric_Ks = {(r['task'], r['K']) for r in rows if r['type'] == 'metric'}
        no_eval_after_stop = (all(K <= stops[t] for t, K in metric_Ks if t in stops)
                              and set(stops.values()) == {25} and len(stops) == 3
                              and any(r['type'] == 'task_jaccard' and r['K'] == 12384 for r in rows))
        check('driver ran; early stopping wrote stop rows and skipped later Ks',
              r1.returncode == 0 and len(stops) > 0 and no_eval_after_stop,
              f'(stops={stops}; rc={r1.returncode}{"; " + r1.stderr[-300:] if r1.returncode else ""})')
        n_before = len(rows)
        r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        rows2 = [json.loads(line) for line in open(res)]
        check('resume adds no duplicate rows', r2.returncode == 0 and len(rows2) == n_before,
              f'({n_before} -> {len(rows2)})')
    finally:
        shutil.rmtree(os.path.join(HERE, 'checkpoints', 'multitask', cfg), ignore_errors=True)
        for d in [os.path.join(HERE, 'checkpoints', 'multitask', cfg, 'seed_0'),
                  os.path.join(HERE, 'checkpoints', 'multitask', cfg)]:
            try:  # OneDrive can leave empty directories behind after rmtree
                os.rmdir(d)
            except OSError:
                pass
        for d, pat in [('results', f'multitask_{cfg}_seed0_gap.jsonl'), ('scored', f'multitask_{cfg}_seed0_gap.pt'),
                       ('orders', f'multitask_{cfg}_seed0_gap.pt')]:
            if os.path.exists(os.path.join(HERE, d, pat)):
                os.remove(os.path.join(HERE, d, pat))

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
