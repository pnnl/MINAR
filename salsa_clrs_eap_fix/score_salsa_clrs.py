'''
Score the SALSA-CLRS computation graph with the corrected EAP / EAP-IG
(new SALSACLRSComputationGraph.py in this folder).

weight_grad, EAP and EAP-IG take |score| once, after summing over samples (abs_mode 'after', the
default and the library's convention; keys `<method>_<task>`). `--abs_mode per_sample` computes the same
methods with |score| taken per sample before summing (keys `<method>-per_sample_<task>`), for the
comparison in compare_abs_modes.py.

Where no cached library scores exist (random corruption, seeds 1-2), the default run also computes
the original library EAP / EAP-IG (keys `EAP-lib_*`, `EAP-IG-lib_*`; their own |.| convention) by
loading new_experiments/SALSACLRSComputationGraph.py under a different module name. Where they do
exist, the default run skips weight_grad: the library's weight_grad is the same score and is loaded
under the same name (common.load_all_scores).

    python score_salsa_clrs.py --seed 0 --corruption zero [--abs_mode per_sample]
Output: scored/G_scores_{corruption}_seed{seed}.pt = {(u, v): {f'{method}_{task}': score}}
'''
import argparse
import importlib.util
import os
import time

import torch

from common import (NEW_EXPERIMENTS, algorithms, build_graph, build_model, criteria, library_score_file,
                    p, scoring_data)


def load_library_module():
    spec = importlib.util.spec_from_file_location(
        'SALSACLRSComputationGraph_library', os.path.join(NEW_EXPERIMENTS, 'SALSACLRSComputationGraph.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--corruption', choices=['zero', 'random'], default='zero')
    parser.add_argument('--tasks', nargs='+', default=algorithms)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--abs_mode', choices=['after', 'per_sample'], default='after',
                        help="per_sample: weight_grad / EAP / EAP-IG with |score| taken per sample before "
                             "summing (keys '<method>-per_sample_<task>')")
    args = parser.parse_args()
    device = torch.device(args.device)
    os.makedirs(p('scored'), exist_ok=True)
    out_path = p('scored', f'G_scores_{args.corruption}_seed{args.seed}.pt')
    saved = torch.load(out_path, weights_only=False) if os.path.exists(out_path) else {}
    done = {k for attrs in list(saved.values())[:1] for k in attrs}

    model = build_model(args.seed, device)
    G = build_graph(model)
    loss = criteria()

    suffix = '' if args.abs_mode == 'after' else '-per_sample'
    have_library = os.path.exists(library_score_file(args.seed, args.corruption))
    methods = [(which, which + suffix, None) for which in ['weight_grad', 'EAP', 'EAP-IG']
               if not (args.abs_mode == 'after' and which == 'weight_grad' and have_library)]
    if args.abs_mode == 'after' and not have_library:
        lib = load_library_module()
        G_lib = lib.SALSACLRSComputationGraph(model, special_modules=['convs.0.lin', 'convs.1.lin'])
        G_lib.add_module('convs.0.lin', model.processor.convs[0].lin, module_inputs='edge_attr', module_outputs=0, layer=0)
        G_lib.add_module('convs.1.lin', model.processor.convs[1].lin, module_inputs='edge_attr', module_outputs=2, layer=0)
        G_lib.correct_layers()
        methods += [('EAP', 'EAP-lib', G_lib), ('EAP-IG', 'EAP-IG-lib', G_lib)]

    for task in args.tasks:
        clean, corrupted = scoring_data(task, args.corruption)
        for which, name, graph in methods:
            key = f'{name}_{task}'
            if key in done:
                print(f'[seed {args.seed} {args.corruption}] {key} already scored', flush=True)
                continue
            graph = G if graph is None else graph
            t = time.time()
            kwargs = {'steps': args.steps} if which == 'EAP-IG' else {}
            if graph is G:
                kwargs['abs_mode'] = args.abs_mode
            graph.calculate_scores(task, clean, corrupted, loss[task], which=which, **kwargs)
            for u, v, d in graph.edges(data=True):
                saved.setdefault((u, v), {})[key] = d[f'{which}_{task}']
            torch.save(saved, out_path + '.tmp')
            os.replace(out_path + '.tmp', out_path)  # atomic: a crash mid-save keeps the previous file
            done.add(key)
            print(f'[seed {args.seed} {args.corruption}] {key} scored in {time.time() - t:.1f}s', flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
