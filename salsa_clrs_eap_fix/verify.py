'''
Checks for the rerun (seed 2, zero corruption; seed 2's cached circuits/metrics are untouched):
  1. incremental greedy circuits == cached MINAR greedy+prune circuits
  2. heap-greedy Circuit == original MINAR Circuit
  3. EdgeIndex masks == Circuit._apply_masks; all-edge / empty circuits reproduce the model
  4. fast_metrics == calc_metrics
  5. reproduction of the notebook's metrics for the library methods
  6. new EAP: sum_j S[i,j] == node-level attribution sum_t dz_i * dL/dz_i
Checks 1, 2 and 5 compare with MINAR, so they use MINAR's circuits (connectors=False); see
verify_connectors.py for the default (addition edges as connectors).
'''
import os
import time

import torch

from common import (NEW_EXPERIMENTS, algorithms, build_graph, build_model, criteria, load_all_scores,
                    output_types, scoring_data)
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order, masked
from run_circuits import TaskEvaluator, circuit_metrics, score_key
import SALSACLRSComputationGraph as new_module
from score_salsa_clrs import load_library_module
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


# 1. cached MINAR circuits
t = time.time()
path = os.path.join(NEW_EXPERIMENTS, 'circuits',
                    f'salsa_clrs_circuits_greedy_new_prune=True_model_in_progress_199_seed_{SEED}.pt')
cached = torch.load(path, map_location='cpu', weights_only=False)
print(f'loaded cached circuits in {time.time() - t:.0f}s')
for task in ['bfs', 'bridges']:
    for cached_method, method in [('EAP-IG', 'EAP-IG-lib'), ('weight', 'weight')]:
        ic = IncrementalCircuit(G, greedy_order(G, score_key(method, task), connectors=False), E, connectors=False)
        for K in [1000, 5000, 10000]:
            c = cached[(task, K, cached_method)]
            ic.advance(K)
            check(f'cached circuit {task} {cached_method} K={K}', set(c.edges) == ic.active,
                  f'({c.number_of_edges()} vs {ic.n_edges} edges)')
del cached

# 2. heap greedy vs original O(K E) greedy
lib = load_library_module()
for K in [250, 1000]:
    t = time.time()
    c_old = lib.SALSACLRSCircuit(model, G, K, key='EAP-lib_bfs', circuit_algorithm='greedy', prune=True)
    t_old = time.time() - t
    t = time.time()
    c_new = new_module.SALSACLRSCircuit(model, G, K, key='EAP-lib_bfs', circuit_algorithm='greedy', prune=True)
    t_new = time.time() - t
    ic = IncrementalCircuit(G, greedy_order(G, 'EAP-lib_bfs', connectors=False), E, connectors=False).advance(K)
    check(f'heap Circuit == MINAR Circuit K={K}', set(c_old.edges) == set(c_new.edges) == ic.active,
          f'({t_old:.1f}s vs {t_new:.2f}s)')

# 3. masks
ev = TaskEvaluator(model, G, 'bfs', device)
batch = ev.batches[0]
with torch.no_grad():
    out_full = model(batch)[0]['pi']
for mode in ['circuit', 'ablate']:
    c_new._apply_masks(default_one=(mode == 'ablate'), invert=(mode == 'ablate'))
    with torch.no_grad():
        out_minar = model(batch)[0]['pi']  # pre-hooks mask the weights in place
    W_minar = {n: m.weight.data.clone() for n, m in G.modules.items()}
    c_new._clear_masks()
    with masked(G, ic.masks, mode, device):
        W_mine = {n: m.weight.data.clone() for n, m in G.modules.items()}
        with torch.no_grad():
            out_mine = model(batch)[0]['pi']
    # weights must match exactly; outputs up to GPU float nondeterminism
    check(f'masks == _apply_masks ({mode})', all(torch.equal(W_minar[n], W_mine[n]) for n in W0)
          and torch.allclose(out_minar, out_mine, rtol=1e-6, atol=1e-5),
          f'(max output diff {float((out_minar - out_mine).abs().max()):.1e})')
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

# 4. fast_metrics vs calc_metrics and 5. reproduction of notebook metrics
mdir = os.path.join(NEW_EXPERIMENTS, 'metrics')
suffix = f'greedy_new_prune=True_model_in_progress_199_seed_{SEED}.pt'
old = {k: torch.load(os.path.join(mdir, f'val_{k}_{suffix}'), weights_only=False)
       for k in ['acc_circuit', 'acc_ablate', 'fid_circuit', 'fid_ablate']}
old_model_acc = torch.load(os.path.join(mdir, f'val_acc_model_model_in_progress_199_seed_{SEED}.pt'), weights_only=False)
max_metric_diff, max_repro_diff, worst = 0.0, 0.0, None
for task in algorithms:
    ev = TaskEvaluator(model, G, task, device)
    max_repro_diff = max(max_repro_diff, abs(ev.acc_model - old_model_acc[task]))
    circuits = {m: IncrementalCircuit(G, greedy_order(G, score_key(m, task), connectors=False), E, connectors=False)
                for m in ['weight', 'weight_grad', 'EAP-lib', 'EAP-IG-lib']}
    for K in [1000, 5000, 10000]:
        for m, c in circuits.items():
            c.advance(K)
            r = circuit_metrics(ev, c)
            nb_method = {'EAP-lib': 'EAP', 'EAP-IG-lib': 'EAP-IG'}.get(m, m)
            for k in old:
                d = abs(r[k] - old[k][(task, K, nb_method)])
                if d > max_repro_diff:
                    max_repro_diff, worst = d, (task, K, m, k, r[k], old[k][(task, K, nb_method)])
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
                    from common import fast_metrics, accuracy_types
                    a = fast_metrics(data.outputs[0], out, target, output_types[task])
                    b = calc_metrics(data.outputs[0], out, target, output_types[task])[accuracy_types[task]].mean().item()
                    max_metric_diff = max(max_metric_diff, abs(a - b))
check('fast_metrics == calc_metrics', max_metric_diff < 1e-6, f'(max diff {max_metric_diff:.2e})')
check('notebook metrics reproduced (library methods, K=1000/5000/10000, all tasks)', max_repro_diff < 1e-5,
      f'(max diff {max_repro_diff:.2e}; worst {worst})')

# 6. new EAP consistency: sum_j S[i,j] == sum_t sum_n dz_i * dL/dz_i
task = 'bfs'
clean, corrupted = scoring_data(task, 'zero')
loss = criteria()[task]


def first_batch(data_list):
    data = next(iter(SALSACLRSDataLoader(data_list, batch_size=32, shuffle=False)))
    data.to(device)
    data.task = task
    data.edge_attr = torch.zeros((data.num_edges, 1), device=device)
    return data


S = new_module.compute_eap_scores(model, first_batch(clean), first_batch(corrupted), loss)
modules = new_module._weighted_modules(model)
inputs, corr_inputs, grad_inputs = {}, {}, {}
with torch.no_grad():
    hs = new_module._record_inputs(modules, corr_inputs)
    out_corr = model(first_batch(corrupted))
    for h in hs:
        h.remove()


def grad_input_hook(name):
    def hook(module, grad_input, grad_output):
        grad_inputs.setdefault(name, []).insert(0, grad_input[0].detach().clone())
    return hook


data = first_batch(clean)
data.edge_attr.requires_grad_()
hs = new_module._record_inputs(modules, inputs) + [m.register_full_backward_hook(grad_input_hook(n)) for n, m in modules.items()]
L = new_module._apply_salsa_clrs_loss(out_corr, model(data), data, loss)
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
