'''
Circuit formation over training (rerun of new_experiments/salsa-clrs_bfs_performance.ipynb).

For each seed, take the BFS circuit of the rerun in the settled configuration (best overall across
tasks and seeds): corrected EAP-IG, zero corruption, |score| after summing over samples, K = 10000,
zero-weight ablation (its stored metrics are in results/zero_seed{seed}.jsonl). --method,
--corruption and --K select another circuit from the rerun.

The circuit is rebuilt from the cached greedy order (orders/), checked against its stored metrics
on the final checkpoint, and its weight mask is then applied to every training checkpoint
(epochs 0..199). As in the notebook, accuracy is measured on the SALSA-CLRS val split
(1000 graphs: er / ba / tree / barbell, n=16) of new_experiments/data_new.

    python bfs_circuit_formation.py                 # seeds 0 1 2
    python bfs_circuit_formation.py --plot_only     # replot from results/

Writes results/bfs_circuit_formation_seed{seed}.json, results/bfs_circuit_formation.md and
figures/bfs_circuit_val_accuracy_seed{seed}.{pdf,png}.
'''
import argparse
import json
import os
import time

import torch

from common import NEW_EXPERIMENTS, build_graph, build_model, fast_metrics, output_types, p
from incremental_circuits import EdgeIndex, IncrementalCircuit, masked
from run_circuits import TaskEvaluator, score_key

CORRUPTIONS = ['zero', 'random']
METHOD_LABELS = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG'}
CHECKPOINT_DIR = ('checkpoints/new_all_tasks_distributed_GINE_l1_schedule_lr=0.001_eta=0.0001_weight_decay=0.1_'
                  'lambda_hint=1.0_lambda_hidden=0.1_schedule=False_batch_size=32_seed={seed}_hidden_dim=128')
VAL_GENERATORS = {  # notebook cell 3
    'er': None,  # filled in load_val_data (needs er_probabilities)
    'ba': {'n': 16, 'm': [1, 2, 3]},
    'tree': {'n': 16, 'r': [2, 3, 4]},
    'barbell': {'n': 16, 'm': [1, 2, 3]},
}


def checkpoint_dir(seed):
    return os.path.join(NEW_EXPERIMENTS, CHECKPOINT_DIR.format(seed=seed))


def select_circuit(seed, task, method, corruption, K):
    '''The stored metrics row of the (task, method, corruption, K) circuit for this seed.'''
    with open(p('results', f'{corruption}_seed{seed}.jsonl')) as f:
        rows = [r for r in map(json.loads, f) if r['type'] == 'metric' and r['task'] == task
                and r['method'] == method and r['K'] == K]
    assert len(rows) == 1, f'expected one row for {task} {method} {corruption} K={K} seed {seed}, got {len(rows)}'
    return rows[0]


def load_val_data(task, device):
    '''Notebook cell 3: the val split as one batch of 1000 graphs, with edge_attr set.'''
    from salsaclrs.data import SALSACLRSDataset, SALSACLRSDataLoader, er_probabilities
    generators = dict(VAL_GENERATORS, er={'p_range': er_probabilities(16), 'n': 16})
    datasets = [SALSACLRSDataset(ignore_all_hints=True, root=os.path.join(NEW_EXPERIMENTS, 'data_new'),
                                 split='val', algorithm=task, num_samples=250, graph_generator=generator,
                                 graph_generator_kwargs=kwargs, max_cores=-1, seed=42)
                for generator, kwargs in generators.items()]
    data = torch.utils.data.ConcatDataset(datasets)
    batches = []
    for batch in SALSACLRSDataLoader(data, batch_size=1000, shuffle=False):
        batch.to(device)
        if hasattr(batch, 'weights'):
            batch.edge_attr = batch.weights.unsqueeze(1)
        else:
            batch.edge_attr = torch.zeros((batch.num_edges, 1), device=device)
        batch.task = task
        batches.append(batch)
    return batches


@torch.no_grad()
def accuracy(model, batches, task):
    acc = sum(fast_metrics(b.outputs[0], model(b)[0], b, output_types[task]) for b in batches)
    return acc / len(batches)


def run_seed(seed, args, device):
    task = args.task
    method, corruption, K = args.method, args.corruption, args.K
    sel = select_circuit(seed, task, method, corruption, K)
    print(f'[seed {seed}] {task} circuit: {method} ({corruption} corruption), K={K}, '
          f'{sel["n_edges"]} edges, Fid-={sel["fid_circuit"]:.4f}, acc={sel["acc_circuit"]:.4f}', flush=True)

    model = build_model(seed, device)  # final checkpoint (epoch 199)
    G = build_graph(model)
    edges = list(G.edges)
    orders = torch.load(p('orders', f'{corruption}_seed{seed}.pt'), weights_only=False)
    order = [edges[i] for i in orders[score_key(method, task)].tolist()]
    circuit = IncrementalCircuit(G, order, EdgeIndex(G)).advance(K)
    assert circuit.n_edges == sel['n_edges'], (circuit.n_edges, sel['n_edges'])

    # the rebuilt circuit reproduces its stored metrics on the evaluation samples
    evaluator = TaskEvaluator(model, G, task, device)
    acc_c, agree_c = evaluator.evaluate(circuit.masks, 'circuit')
    check = {'acc_circuit': (acc_c, sel['acc_circuit']), 'fid_circuit': (1 - agree_c, sel['fid_circuit']),
             'acc_model': (evaluator.acc_model, sel['acc_model'])}
    for name, (got, stored) in check.items():
        assert abs(got - stored) < 1e-5, f'{name}: rebuilt {got} vs stored {stored}'
    print(f'[seed {seed}] rebuilt circuit matches stored metrics', flush=True)
    del evaluator

    val = load_val_data(task, device)
    ckpt_dir = checkpoint_dir(seed)
    logged = torch.load(os.path.join(ckpt_dir, 'val_accs.pt'), weights_only=False)[task]
    circuit_acc, model_acc = [], []
    t0 = time.time()
    for epoch in range(args.epochs):
        state = torch.load(os.path.join(ckpt_dir, f'model_in_progress_{epoch}.pt'), map_location=device)
        model.load_state_dict(state)  # in place, so G.modules still point at the model's weights
        model.eval()
        model_acc.append(accuracy(model, val, task))
        with masked(G, circuit.masks, 'circuit', device):
            circuit_acc.append(accuracy(model, val, task))
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f'[seed {seed}] epoch {epoch:3d}: model {model_acc[-1]:.4f} (logged {float(logged[epoch]):.4f}) '
                  f'circuit {circuit_acc[-1]:.4f}  ({time.time() - t0:.0f}s)', flush=True)

    out = {'seed': seed, 'task': task, 'split': 'val', 'method': method, 'corruption': corruption, 'K': K,
           'n_edges': sel['n_edges'], 'selection_row': sel,
           'circuit_accuracy': circuit_acc, 'model_accuracy': model_acc,
           'logged_val_accuracy': [float(x) for x in logged[:args.epochs]]}
    with open(p('results', f'bfs_circuit_formation_seed{seed}.json'), 'w') as f:
        json.dump(out, f)
    return out


# Phase-change epochs of each seed's circuit, read off the EAP-IG curves (results/bfs_circuit_formation_seed*.json)
# by hand, as the notebook did for seed 0: (onset = first jump out of the low phase, stable = start of the phase
# after which the circuit stays high). Seed 0 is the notebook's (cell 5, commented out). Seed 2 has no stable phase.
PHASE_EPOCHS = {0: (48, 69), 1: (101, 117), 2: (134,)}


def plot(res):
    '''Notebook cell 5 style, with the notebook's phase-change lines.'''
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.size': 15, 'font.family': 'serif'})
    epochs = range(len(res['circuit_accuracy']))
    fig = plt.figure(figsize=(5, 3))
    plt.ylim(-.05, 1.05)
    for e in PHASE_EPOCHS.get(res['seed'], ()) if res['method'] == 'EAP-IG' else ():
        plt.axvline(x=e, color='gray', linestyle='--')
    plt.grid(alpha=0.2)
    plt.plot(epochs, res['model_accuracy'], label='Full Model')
    plt.plot(epochs, res['circuit_accuracy'], label='BFS Circuit')
    plt.xlabel('Epoch')
    plt.ylabel('Val Accuracy (%)')
    plt.legend()
    os.makedirs(p('figures'), exist_ok=True)
    stem = p('figures', f'bfs_circuit_{res["split"]}_accuracy_seed{res["seed"]}')
    plt.savefig(stem + '.png', bbox_inches='tight', dpi=300)
    plt.savefig(stem + '.pdf', bbox_inches='tight')
    plt.close(fig)


def summary(results):
    lines = ['# BFS circuit formation over training', '',
             'Rerun of `new_experiments/salsa-clrs_bfs_performance.ipynb` with the BFS circuit of each seed in '
             'the listed configuration (settled: EAP-IG, zero corruption, |score| after summing, K = 10000; '
             'Fid^- is on evaluation samples 128..255). Its mask, found on the final checkpoint, is applied to '
             'every training checkpoint; accuracy is on the val split (1000 graphs). `model` is the full model '
             'recomputed with the same pipeline.', '',
             '| seed | method | corruption | K | edges | Fid^- | epoch 0 circuit / model | epoch 50 | epoch 100 | epoch 150 | epoch 199 | max |logged - recomputed| model acc |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        c, m = r['circuit_accuracy'], r['model_accuracy']
        cells = [f'{c[e]:.3f} / {m[e]:.3f}' for e in (0, 50, 100, 150, len(c) - 1)]
        diff = max(abs(a - b) for a, b in zip(m, r['logged_val_accuracy']))
        lines.append(f"| {r['seed']} | {METHOD_LABELS[r['method']]} | {r['corruption']} | {r['K']} | {r['n_edges']} | "
                     f"{r['selection_row']['fid_circuit']:.4f} | " + ' | '.join(cells) + f' | {diff:.4f} |')
    with open(p('results', 'bfs_circuit_formation.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--task', default='bfs')
    parser.add_argument('--method', default='EAP-IG')
    parser.add_argument('--corruption', choices=CORRUPTIONS, default='zero')
    parser.add_argument('--K', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plot_only', action='store_true')
    args = parser.parse_args()
    device = torch.device(args.device)
    results = []
    for seed in args.seeds:
        path = p('results', f'bfs_circuit_formation_seed{seed}.json')
        if args.plot_only:
            with open(path) as f:
                res = json.load(f)
        else:
            res = run_seed(seed, args, device)
        plot(res)
        results.append(res)
    summary(results)


if __name__ == '__main__':
    main()
