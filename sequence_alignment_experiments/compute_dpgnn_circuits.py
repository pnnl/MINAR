'''
Pilot circuit discovery for Smith-Waterman DPGNNs.

For one (supervision, seed, corruption): score the computation graph with each
attribution method, extract greedy circuits for a range of K, and evaluate the
full model / circuit / circuit-ablated model on in-distribution (val, lengths 2-10)
and out-of-distribution (test, lengths 10-30) data.

Example:
    python compute_dpgnn_circuits.py --supervision full --seed 0 --corruption gap
'''
import argparse
import itertools
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from DPGNNComputationGraph import DPGNNCircuit, DPGNNComputationGraph, load_dpgnn  # noqa: E402

METHODS = ['weight_grad', 'EAP', 'EAP-std', 'EAP-IG']
DEFAULT_KS = [100, 500, 1000, 2000, 4000, 6000, 8000, 10000, 11000, 12000, 12448]


def p(path):
    return os.path.join(HERE, path)


@torch.no_grad()
def predict(fn, dataset):
    return [fn(d).flatten() for d in dataset]


def task_metrics(preds, dataset, task='sw'):
    '''Metrics against ground-truth DP table H_{task}; score cell = argmax (SW) or last cell (LCS/NW).'''
    se, n, correct, score_err = 0.0, 0, 0, []
    for y, d in zip(preds, dataset):
        H = d[f'H_{task}']
        se += float(((y - H) ** 2).sum())
        n += H.numel()
        correct += int(((y - H).abs() < 0.5).sum())
        i = int(H.argmax()) if task == 'sw' else H.numel() - 1
        score_err.append(float((y[i] - H[i]).abs()))
    return {'mse': se / n, 'cell_acc': correct / n, 'score_err': sum(score_err) / len(score_err)}


def fidelity_metrics(preds, ref):
    '''Agreement with the full model's outputs.'''
    se, n, agree = 0.0, 0, 0
    for y, r in zip(preds, ref):
        se += float(((y - r) ** 2).sum())
        n += r.numel()
        agree += int(((y - r).abs() < 0.5).sum())
    return {'fid_mse': se / n, 'agreement': agree / n}


def characterization(agree_circuit, agree_ablate, w_c=0.5, w_a=0.5):
    a, b = agree_circuit, 1 - agree_ablate  # (1 - Fid-), Fid+
    if a == 0 or b == 0:
        return 0.0
    return 1.0 / (w_c / a + w_a / b)


def jaccard(c1, c2, G):
    e1, e2 = set(c1.edges), set(c2.edges)
    inter, union = e1 & e2, e1 | e2
    w = lambda es: sum(abs(G.edges[e]['weight']) for e in es)  # noqa: E731
    return (len(inter) / len(union) if union else 1.0,
            w(inter) / w(union) if union else 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--supervision', choices=['full', 'partial'], default='full')
    parser.add_argument('--task', choices=['sw', 'lcs'], default='sw')
    parser.add_argument('--checkpoint', default=None, help='explicit checkpoint path (overrides --supervision)')
    parser.add_argument('--tag', default=None, help='run name used in output files (default: supervision)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--corruption', choices=['gap', 'random'], default='gap')
    parser.add_argument('--Ks', type=int, nargs='+', default=DEFAULT_KS)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--ig_steps', type=int, default=20)
    parser.add_argument('--n_score', type=int, default=128)
    parser.add_argument('--n_val', type=int, default=200)
    parser.add_argument('--n_test', type=int, default=100)
    parser.add_argument('--circuit_algorithm', default='greedy')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    name = args.tag or args.supervision
    tag = f'{name}_seed{args.seed}_{args.corruption}' if args.task == 'sw' else f'{args.task}_{name}_seed{args.seed}_{args.corruption}'
    for d in ['scored_computation_graphs', 'circuits', 'metrics']:
        os.makedirs(p(d), exist_ok=True)

    model = load_dpgnn(args.checkpoint or p(f'checkpoints/{args.supervision}/seed_{args.seed}/best_model.pt'))
    clean = torch.load(p(f'data_clean/{args.task}_clean.pt'), weights_only=False)[:args.n_score]
    corr = torch.load(p(f'data_corrupted/{args.task}_{args.corruption}.pt'), weights_only=False)[:args.n_score]
    evalsets = {
        'val': torch.load(p('data/val_alignments.pt'), weights_only=False)[:args.n_val],
        'test': torch.load(p('data/test_alignments.pt'), weights_only=False)[:args.n_test],
    }

    # ---- scores
    G = DPGNNComputationGraph(model)
    score_path = p(f'scored_computation_graphs/{tag}.pt')
    cached = torch.load(score_path) if os.path.exists(score_path) else {}
    for which in args.methods:
        if which == 'weight':  # magnitude baseline: edge weights already on the graph
            continue
        if which in cached:
            G.raw_scores = getattr(G, 'raw_scores', {})
            G.raw_scores[which] = cached[which]
            for name, S in cached[which].items():
                for j in range(S.shape[1]):
                    v = f'{name}.{j}'
                    for i, u in enumerate(G.predecessors(v)):
                        G[u][v][which] = float(S[i, j].abs())
            continue
        t = time.time()
        kw = {'steps': args.ig_steps} if which == 'EAP-IG' else {}
        G.calculate_scores(clean, corr, which=which, **kw)
        cached[which] = G.raw_scores[which]
        torch.save(cached, score_path)
        print(f'[{tag}] scored {which} in {time.time() - t:.1f}s', flush=True)

    # ---- full model reference
    ref = {k: predict(model, ds) for k, ds in evalsets.items()}
    results = {'args': vars(args), 'model': {k: task_metrics(ref[k], ds, args.task) for k, ds in evalsets.items()},
               'circuits': {}, 'jaccard': {}}
    print(f'[{tag}] model:', json.dumps(results['model']), flush=True)

    # ---- circuits
    circuits = {}
    for which in args.methods:
        for K in args.Ks:
            t = time.time()
            C = DPGNNCircuit(model, G, K=K, key=which, circuit_algorithm=args.circuit_algorithm)
            circuits[(which, K)] = C
            entry = {'n_edges': C.number_of_edges(), 'n_nodes': C.number_of_nodes()}
            for k, ds in evalsets.items():
                yc = predict(C.forward, ds)
                ya = predict(C.ablate_circuit, ds)
                fc, fa = fidelity_metrics(yc, ref[k]), fidelity_metrics(ya, ref[k])
                entry[k] = {
                    'circuit': {**task_metrics(yc, ds, args.task), **fc},
                    'ablate': {**task_metrics(ya, ds, args.task), **fa},
                    'char_score': characterization(fc['agreement'], fa['agreement']),
                }
            results['circuits'][f'{which}|{K}'] = entry
            print(f'[{tag}] {which} K={K} ({time.time() - t:.1f}s) '
                  f"val acc c/a={entry['val']['circuit']['cell_acc']:.3f}/{entry['val']['ablate']['cell_acc']:.3f} "
                  f"agree c/a={entry['val']['circuit']['agreement']:.3f}/{entry['val']['ablate']['agreement']:.3f} "
                  f"char={entry['val']['char_score']:.3f}", flush=True)
    torch.save({f'{w}|{K}': list(C.edges) for (w, K), C in circuits.items()}, p(f'circuits/{tag}.pt'))

    for K in args.Ks:
        for w1, w2 in itertools.combinations(args.methods, 2):
            j, wj = jaccard(circuits[(w1, K)], circuits[(w2, K)], G)
            results['jaccard'][f'{w1}|{w2}|{K}'] = {'jaccard': j, 'weighted_jaccard': wj}

    with open(p(f'metrics/{tag}.json'), 'w') as f:
        json.dump(results, f, indent=1)
    print(f'[{tag}] done -> metrics/{tag}.json', flush=True)


if __name__ == '__main__':
    main()
