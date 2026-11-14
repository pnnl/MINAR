'''
Timing comparison of the scoring methods (and of greedy circuit construction).

Scoring: for each task, the score function of each method is run on the same 128 clean /
corrupted scoring samples (batches of 32, prepared exactly as in
SALSACLRSComputationGraph.calculate_scores). Batches are collated and moved to the GPU before
the timer starts, so only the score computation is timed (CUDA-synchronized wall clock, median
over repeats, plus peak GPU memory). Run this alone on the GPU.

    library : EAP-lib, EAP-IG-lib                (new_experiments/SALSACLRSComputationGraph.py)
    new     : weight_grad, EAP, EAP-IG           (salsa_clrs_eap_fix/SALSACLRSComputationGraph.py;
              |score| after summing over samples, the default)
              weight_grad-per_sample, EAP-per_sample, EAP-IG-per_sample   (|score| per sample before
              summing; split of each batch into per-graph terms)
              weight_grad-per_node, EAP-per_node, EAP-IG-per_node   (|score| per node / edge row, after
              summing over processor steps; the score functions of pilot_per_node.py)

The per-edge attribute assignment in calculate_scores is identical for all methods and is
timed separately (`assign_s`, once per run).

Circuits (--circuits): original O(K E) greedy Circuit vs heap-greedy Circuit vs the
incremental walk used by run_circuits.py, at the notebook's Ks.

    python benchmark_scoring.py --seed 0 [--repeats 3] [--circuits] [--methods ... --merge] [--out FILE]
Output: results/timing_seed{seed}.json (or --out). With --merge, the scoring rows of the methods timed in
this run replace theirs in the existing file and every other row is kept.
'''
import argparse
import json
import os
import statistics
import time

import torch

import SALSACLRSComputationGraph as new_module
from common import algorithms, build_graph, build_model, criteria, load_all_scores, p, scoring_data
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order
from pilot_per_node import (compute_eap_ig_scores_per_node, compute_eap_scores_per_node,
                            compute_weight_grad_scores_per_node)
from run_circuits import NOTEBOOK_KS
from salsaclrs.data import SALSACLRSDataLoader
from score_salsa_clrs import load_library_module


def prepared_batches(data_list, task, device, batch_size=32):
    '''Same preparation as SALSACLRSComputationGraph.calculate_scores (data.task, edge_attr).'''
    batches = []
    for data in SALSACLRSDataLoader(data_list, batch_size=batch_size, shuffle=False, num_workers=1):
        data.task = task
        if hasattr(data, 'weights'):
            data.edge_attr = data.weights.unsqueeze(1)
        else:
            data.edge_attr = torch.zeros((data.num_edges, 1), device=device)
        data.to(device)
        batches.append(data)
    return batches


def time_method(fn, model, clean, corrupted, task, loss, device, kwargs):
    pairs = list(zip(prepared_batches(clean, task, device), prepared_batches(corrupted, task, device)))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for data, data_corr in pairs:
        fn(model, data, data_corr, loss, **kwargs)
    torch.cuda.synchronize()
    return time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tasks', nargs='+', default=algorithms)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--circuits', action='store_true')
    parser.add_argument('--methods', nargs='+', default=None, help='subset of methods to time (default: all)')
    parser.add_argument('--merge', action='store_true', help='keep the rows of other methods in the output file')
    parser.add_argument('--out', default=None, help='output path (default results/timing_seed{seed}.json)')
    args = parser.parse_args()
    os.makedirs(p('results'), exist_ok=True)  # fail before the (long) benchmark, not after
    out_path = args.out or p('results', f'timing_seed{args.seed}.json')
    device = torch.device('cuda')
    model = build_model(args.seed, device)
    lib = load_library_module()
    losses = criteria()
    ps = {'per_sample': True}
    methods = {
        'weight_grad': (new_module.compute_weight_grad_scores, {}),
        'EAP-lib': (lib.compute_eap_scores, {}),
        'EAP-IG-lib': (lib.compute_eap_ig_scores, {'steps': args.steps}),
        'EAP': (new_module.compute_eap_scores, {}),
        'EAP-IG': (new_module.compute_eap_ig_scores, {'steps': args.steps}),
        'weight_grad-per_sample': (new_module.compute_weight_grad_scores, ps),
        'EAP-per_sample': (new_module.compute_eap_scores, ps),
        'EAP-IG-per_sample': (new_module.compute_eap_ig_scores, {'steps': args.steps, **ps}),
        'weight_grad-per_node': (compute_weight_grad_scores_per_node, ps),
        'EAP-per_node': (compute_eap_scores_per_node, ps),
        'EAP-IG-per_node': (compute_eap_ig_scores_per_node, {'steps': args.steps, **ps}),
    }
    if args.methods:
        methods = {m: methods[m] for m in args.methods}
    out = {'seed': args.seed, 'repeats': args.repeats, 'ig_steps': args.steps,
           'gpu': torch.cuda.get_device_name(0), 'scoring': [], 'circuits': []}

    # warm-up (CUDA context, kernels, allocator)
    clean, corrupted = scoring_data('bfs', 'zero')
    for name, (fn, kw) in methods.items():
        time_method(fn, model, clean[:32], corrupted[:32], 'bfs', losses['bfs'], device, kw)

    for task in args.tasks:
        clean, corrupted = scoring_data(task, 'zero')
        for name, (fn, kw) in methods.items():
            times, mem = [], 0.0
            for _ in range(args.repeats):
                t, m = time_method(fn, model, clean, corrupted, task, losses[task], device, kw)
                times.append(t)
                mem = max(mem, m)
            row = {'task': task, 'method': name, 'median_s': statistics.median(times), 'times_s': times,
                   'peak_mem_mib': mem}
            out['scoring'].append(row)
            print(f"{task:20s} {name:12s} {row['median_s']:7.2f}s  (peak {mem:6.0f} MiB)", flush=True)

    # graph attribute assignment overhead of calculate_scores (identical for every method)
    G = build_graph(model)
    clean, corrupted = scoring_data('bfs', 'zero')
    t = time.perf_counter()
    G.calculate_scores('bfs', clean, corrupted, losses['bfs'], which='EAP')  # default abs_mode='after'
    total = time.perf_counter() - t
    t_fn, _ = time_method(new_module.compute_eap_scores, model, clean, corrupted, 'bfs', losses['bfs'], device, {})
    out['assign_s'] = total - t_fn
    print(f'calculate_scores overhead (loaders + edge assignment), bfs: {out["assign_s"]:.1f}s', flush=True)

    if args.circuits:
        load_all_scores(G, args.seed, 'zero')
        key = 'EAP-IG-lib_bfs'
        E = EdgeIndex(G)
        for K in NOTEBOOK_KS:
            t = time.perf_counter()
            lib.SALSACLRSCircuit(model, G, K, key=key, circuit_algorithm='greedy', prune=True)
            t_old = time.perf_counter() - t
            t = time.perf_counter()
            new_module.SALSACLRSCircuit(model, G, K, key=key, circuit_algorithm='greedy', prune=True)
            t_new = time.perf_counter() - t
            out['circuits'].append({'K': K, 'original_greedy_s': t_old, 'heap_greedy_s': t_new})
            print(f'circuit K={K}: original {t_old:.1f}s, heap {t_new:.2f}s', flush=True)
        t = time.perf_counter()
        ic = IncrementalCircuit(G, greedy_order(G, key), E)
        t_order = time.perf_counter() - t
        t = time.perf_counter()
        for K in NOTEBOOK_KS:
            ic.advance(K)
        out['incremental'] = {'greedy_order_s': t_order, 'advance_all_Ks_s': time.perf_counter() - t}
        print(f"incremental: order {t_order:.2f}s, all Ks {out['incremental']['advance_all_Ks_s']:.3f}s", flush=True)

    if args.merge and os.path.exists(out_path):
        with open(out_path) as f:
            old = json.load(f)
        assert (old['repeats'], old['ig_steps']) == (args.repeats, args.steps), 'merge needs the same repeats / steps'
        timed = {(r['task'], r['method']) for r in out['scoring']}
        out = dict(old, scoring=[r for r in old['scoring'] if (r['task'], r['method']) not in timed] + out['scoring'])
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
