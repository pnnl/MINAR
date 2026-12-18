'''
Checks for the circuit pipeline (seed 2, zero corruption; GPU):
  1. incremental greedy circuits (run_circuits.py) == MINAR greedy `SALSACLRSCircuit` (heap greedy + pruning), with
     addition edges as connectors (default) and without
  2. EdgeIndex masks == Circuit._apply_masks; all-edge / empty circuits reproduce the model; weights restored
  3. fast_metrics == calc_metrics (SALSA-CLRS), on circuit, ablated and full-model outputs, every task
  4. the circuit metrics of results/zero_seed{seed}.jsonl are reproduced (K = 1000 / 5000 / 10000, every method / task)
  5. EAP: sum_j S[i,j] == node-level attribution sum_t sum_n (z'_i - z_i) dL/dz_i (the first-order change of L
     from patching the module input)
'''
import json
import sys
import time

import torch

from common import (accuracy_types, algorithms, build_graph, build_model, criteria, fast_metrics, load_all_scores,
                    output_types, p, scoring_data)
import SALSACLRSComputationGraph as SC  # on sys.path via common
from MINAR.incremental import EdgeIndex, IncrementalCircuit, greedy_order, masked
from run_circuits import METHODS, TaskEvaluator, circuit_metrics, score_key
from salsaclrs.data import SALSACLRSDataLoader
from baselines.core.metrics import calc_metrics

SEED = 2
device = torch.device('cuda')
model = build_model(SEED, device)
G = build_graph(model)
load_all_scores(G, SEED, 'zero')
E = EdgeIndex(G)
W0 = {n: m.weight.data.clone() for n, m in G.modules.items()}
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


# 1. incremental circuits == MINAR Circuit
for key in ['EAP-IG_bfs', 'EAP_dijkstra']:
    for connectors in [True, False]:
        ic = IncrementalCircuit(G, greedy_order(G, key, connectors=connectors), E, connectors=connectors)
        for K in [250, 1000, 5000]:
            t = time.time()
            c = SC.SALSACLRSCircuit(model, G, K, key=key, circuit_algorithm='greedy', prune=True, connectors=connectors)
            ic.advance(K)
            same = set(c.edges) == ic.edges and all(torch.equal(m.cpu(), ic.masks[n]) for n, m in c.edge_masks().items())
            check(f'incremental == Circuit {key} K={K} connectors={connectors}', same,
                  f'({ic.n_edges} weight edges, {len(ic.connectors)} connectors; Circuit {time.time() - t:.1f}s)')

# 2. masks
ev = TaskEvaluator(model, G, 'bfs', device)
batch = ev.batches[0]
with torch.no_grad():
    out_full = model(batch)[0]['pi']
for mode in ['circuit', 'ablate']:
    c._apply_masks(default_one=(mode == 'ablate'), invert=(mode == 'ablate'))
    with torch.no_grad():
        out_minar = model(batch)[0]['pi']  # pre-hooks mask the weights in place
    W_minar = {n: m.weight.data.clone() for n, m in G.modules.items()}
    c._clear_masks()
    with masked(G, ic.masks, mode, device):
        W_mine = {n: m.weight.data.clone() for n, m in G.modules.items()}
        with torch.no_grad():
            out_mine = model(batch)[0]['pi']
    # weights must match exactly; outputs up to GPU float nondeterminism
    check(f'masks == _apply_masks ({mode})', all(torch.equal(W_minar[n], W_mine[n]) for n in W0)
          and torch.allclose(out_minar, out_mine, rtol=1e-6, atol=1e-5),
          f'(max output diff {float((out_minar - out_mine).abs().max()):.1e})')
with torch.no_grad():
    out_circuit = c.forward(batch)[0]['pi']
    with masked(G, ic.masks, 'circuit', device):
        out_mine = model(batch)[0]['pi']
check('SALSACLRSCircuit.forward == masked model', torch.allclose(out_circuit, out_mine, rtol=1e-6, atol=1e-5))
full = IncrementalCircuit(G, greedy_order(G, 'weight'), E)
full.advance(len(full.order))
empty = IncrementalCircuit(G, [], E)
with torch.no_grad():
    with masked(G, full.masks, 'circuit', device):
        out_all = model(batch)[0]['pi']
    with masked(G, empty.masks, 'ablate', device):
        out_none = model(batch)[0]['pi']
check('all-edge circuit == model', torch.allclose(out_all, out_full), f'(n_edges={full.n_edges})')
check('ablating empty circuit == model', torch.allclose(out_none, out_full))
check('weights restored', all(torch.equal(W0[n], m.weight.data) for n, m in G.modules.items()))

# 3. fast_metrics vs calc_metrics and 4. reproduction of the stored metrics
stored = {}
with open(p('results', f'zero_seed{SEED}.jsonl')) as f:
    for r in map(json.loads, f):
        if r['type'] == 'metric':
            stored[(r['task'], r['method'], r['K'])] = r
max_metric_diff, max_repro_diff, worst = 0.0, 0.0, None
for task in algorithms:
    ev = TaskEvaluator(model, G, task, device)
    circuits = {m: IncrementalCircuit(G, greedy_order(G, score_key(m, task)), E) for m in METHODS}
    for K in [1000, 5000, 10000]:
        for m, c in circuits.items():
            c.advance(K)
            r = circuit_metrics(ev, c)
            ref = stored[(task, m, K)]
            if r['n_edges'] != ref['n_edges']:
                max_repro_diff, worst = float('inf'), (task, K, m, 'n_edges', r['n_edges'], ref['n_edges'])
            for k in ['acc_model', 'acc_circuit', 'acc_ablate', 'fid_circuit', 'fid_ablate', 'char_score']:
                d = abs(r[k] - ref[k])
                if d > max_repro_diff:
                    max_repro_diff, worst = d, (task, K, m, k, r[k], ref[k])
        # fast vs calc_metrics on the circuit / ablated / full outputs of the last circuit
        for mode in ['circuit', 'ablate', None]:
            for data, data_compare in zip(ev.batches, ev.compares):
                with torch.no_grad():
                    if mode is None:
                        out = model(data)[0]
                    else:
                        with masked(G, c.masks, mode, device):
                            out = model(data)[0]
                for target in [data, data_compare]:
                    a = fast_metrics(data.outputs[0], out, target, output_types[task])
                    b = calc_metrics(data.outputs[0], out, target, output_types[task])[accuracy_types[task]].mean().item()
                    max_metric_diff = max(max_metric_diff, abs(a - b))
check('fast_metrics == calc_metrics', max_metric_diff < 1e-6, f'(max diff {max_metric_diff:.2e})')
check(f'stored metrics reproduced (results/zero_seed{SEED}.jsonl, K=1000/5000/10000, all methods and tasks)',
      max_repro_diff < 1e-5, f'(max diff {max_repro_diff:.2e}; worst {worst})')

# 5. EAP consistency: sum_j S[i,j] == sum_t sum_n dz_i * dL/dz_i
task = 'bfs'
clean, corrupted = scoring_data(task, 'zero')
loss = criteria()[task]


def first_batch(data_list):
    return SC.prepare_salsa_clrs_batch(next(iter(SALSACLRSDataLoader(data_list, batch_size=32, shuffle=False))),
                                       task, device)


S = SC.compute_eap_scores(model, first_batch(clean), first_batch(corrupted), loss)
modules = SC.weighted_modules(model.processor)


def record(store):
    return [m.register_forward_hook(lambda mod, inp, out, n=n: store.setdefault(n, []).append(inp[0].detach().clone()))
            for n, m in modules.items()]


inputs, corr_inputs, grad_inputs = {}, {}, {}
with torch.no_grad():
    hs = record(corr_inputs)
    out_corr = model(first_batch(corrupted))
    for h in hs:
        h.remove()


def grad_input_hook(name):
    def hook(module, grad_input, grad_output):
        grad_inputs.setdefault(name, []).insert(0, grad_input[0].detach().clone())
    return hook


data = first_batch(clean)
data.edge_attr.requires_grad_()
hs = record(inputs) + [m.register_full_backward_hook(grad_input_hook(n)) for n, m in modules.items()]
L = SC._apply_salsa_clrs_loss(out_corr, model(data), data, loss)
L.backward()
for h in hs:
    h.remove()
model.zero_grad(set_to_none=True)
for name in modules:
    node_level = sum(((ci - i) * g).sum(0) for i, ci, g in zip(inputs[name], corr_inputs[name], grad_inputs[name])).cpu()
    row_sum = S[name].sum(1)
    check(f'EAP row sums == node attribution ({name})', torch.allclose(row_sum, node_level, rtol=1e-3, atol=1e-6),
          f'(max |diff| {float((row_sum - node_level).abs().max()):.2e}, max |node| {float(node_level.abs().max()):.2e})')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
