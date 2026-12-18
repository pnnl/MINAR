'''
Score the SALSA-CLRS computation graph with weight_grad, EAP and EAP-IG (new_experiments/SALSACLRSComputationGraph.py,
on the MINAR score functions), on the 128 scoring samples of every task.

By default the absolute value is taken once, after summing over samples (abs_mode 'after'; keys `<method>_<task>`).
`--abs_mode per_sample` computes the same methods with |score| taken per sample before summing (keys
`<method>-per_sample_<task>`).

    python score_salsa_clrs.py --seed 0 --corruption zero [--abs_mode per_sample] [--tasks ...] [--methods ...]
Output: scored/G_scores_{corruption}_seed{seed}.pt = {(u, v): {f'{method}_{task}': score}} (or --out). Keys already in
the output file are skipped, so an interrupted run resumes.
'''
import argparse
import os
import time

import torch

from common import algorithms, build_graph, build_model, criteria, score_file, scoring_data

METHODS = ['weight_grad', 'EAP', 'EAP-IG']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--corruption', choices=['zero', 'random'], default='zero')
    parser.add_argument('--tasks', nargs='+', default=algorithms)
    parser.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--abs_mode', choices=['after', 'per_sample'], default='after',
                        help="per_sample: |score| taken per sample before summing (keys '<method>-per_sample_<task>')")
    parser.add_argument('--out', default=None, help='output file (default scored/G_scores_{corruption}_seed{seed}.pt)')
    args = parser.parse_args()
    device = torch.device(args.device)
    out_path = args.out or score_file(args.seed, args.corruption)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    saved = torch.load(out_path, weights_only=False) if os.path.exists(out_path) else {}
    done = {k for attrs in list(saved.values())[:1] for k in attrs}

    model = build_model(args.seed, device)
    G = build_graph(model)
    loss = criteria()
    suffix = '' if args.abs_mode == 'after' else '-per_sample'

    for task in args.tasks:
        clean, corrupted = scoring_data(task, args.corruption)
        for which in args.methods:
            key = f'{which}{suffix}_{task}'
            if key in done:
                print(f'[seed {args.seed} {args.corruption}] {key} already scored', flush=True)
                continue
            t = time.time()
            kwargs = {'steps': args.steps} if which == 'EAP-IG' else {}
            G.calculate_scores(task, clean, corrupted, loss[task], which=which, abs_mode=args.abs_mode, **kwargs)
            for u, v, d in G.edges(data=True):
                saved.setdefault((u, v), {})[key] = d[f'{which}_{task}']
            torch.save(saved, out_path + '.tmp')
            os.replace(out_path + '.tmp', out_path)  # atomic: a crash mid-save keeps the previous file
            done.add(key)
            print(f'[seed {args.seed} {args.corruption}] {key} scored in {time.time() - t:.1f}s', flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
