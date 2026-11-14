'''
Does training with separate BFS / Bellman-Ford sources remove the parallel model's shortcut?

  1. Behaviour: old models (model_progress/parallel, same-source training) and new models (model_progress/<run>,
     train_separate.py) on the original same-source test set and the separate-source test set: SP loss, BFS
     accuracy, and BFS accuracy on the nodes where BFS reachability differs from the SP mask (where
     "reachable <=> finite distance" is wrong).
  2. Per-output circuits of the new models (../eap_fix/per_output.py), scored on the separate-source test set:
     SP circuit from output_sp, BFS circuit from output_bfs, each at its smallest sufficient K, and their union.
     The shortcut is gone if the BFS circuit reads x_bfs and not x_sp.

    python analyze_separate.py [--run parallel_separate] [--seeds 0 1 2 3 4]
'''
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eap_fix'))
from parallel_graph import BF, ParallelSetup  # noqa: E402
import per_output  # noqa: E402
from per_output import (COARSE, EPS_ACC, EPS_SP, GROWTH, MAX_K, METHODS, SWEEP_K, SetCircuit,  # noqa: E402
                        analyze_per_output, load_models, per_output_graph, plot_sweeps, summary_lines)
from run_parallel_checks import draw_circuit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='parallel_separate', help='model_progress subfolder of the new models')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--score-device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--model-file', default='model_final.pt', help='new models: model_final.pt or model_best.pt')
    ap.add_argument('--extended', action='store_true', help='search K up to the full greedy order (per_output.EXTENDED); '
                    'writes *_extended files next to the K <= MAX_K ones')
    args = ap.parse_args()
    per_output.EXTENDED = args.extended
    # model_best.pt = select_checkpoints.py (training-data best checkpoint); results go to <run>_best/
    tag = args.run if args.model_file == 'model_final.pt' else f"{args.run}_{args.model_file[:-3].replace('model_', '')}"
    sfx = '_extended' if args.extended else ''
    torch.set_num_threads(4)
    out = os.path.join(HERE, 'results', tag)
    figs = os.path.join(HERE, 'figures', tag)
    os.makedirs(out, exist_ok=True)
    cpu, dev = torch.device('cpu'), torch.device(args.score_device)
    sep = os.path.join(BF, 'data', 'separate_test_data.pt')
    tests = {'same source': ParallelSetup(cpu), 'separate sources': ParallelSetup(cpu, sep)}
    runs = {'old (same-source training)': 'parallel', f'new ({tag})': args.run}

    # 1. behaviour
    beh = []
    for rname, run in runs.items():
        models = load_models(run, args.seeds, cpu, args.model_file if run == args.run else 'model_final.pt')
        for tname, S in tests.items():
            for s, m in models.items():
                with torch.no_grad():
                    o = m(S.batch.x, S.batch.edge_index, edge_attr=S.batch.edge_attr)
                sp, acc = S.metrics(o)
                beh.append({'run': rname, 'test': tname, 'seed': s, 'sp_loss': sp, 'bfs_acc': acc,
                            'bfs_acc_disagree': S.disagree_acc(o)})
                print(f"{rname:40s} {tname:16s} seed {s}: SP {sp:.4f}, BFS acc {acc:.4f}, where masks differ "
                      f"{beh[-1]['bfs_acc_disagree']}", flush=True)
    json.dump(beh, open(os.path.join(out, 'behaviour.json'), 'w'), indent=1)

    # 2. per-output circuits of the new models on the separate-source test set
    S = tests['separate sources']
    new_eval, new_score = (load_models(args.run, args.seeds, cpu, args.model_file),
                          load_models(args.run, args.seeds, dev, args.model_file))
    rows, sweep = analyze_per_output(S, ParallelSetup(dev, sep), new_eval, new_score, os.path.join(HERE, 'scored', tag),
                                     partial=os.path.join(out, f'per_output{sfx}_partial.json'))
    json.dump(rows, open(os.path.join(out, f'per_output_circuits{sfx}.json'), 'w'), indent=1)
    json.dump(sweep, open(os.path.join(out, f'per_output_sweep{sfx}.json'), 'w'), indent=1)
    plot_sweeps(sweep, args.seeds, os.path.join(figs, f'per_output_sweep{sfx}'), 'Separate sources')
    if 0 in new_eval:
        G = per_output_graph(S, new_eval[0], os.path.join(HERE, 'scored', tag, 'per_output_seed0.pt'), METHODS)
        for m in ['weight', 'EAP', 'EAP-IG', 'EAP-IG-lib']:
            r = next(x for x in rows if x['seed'] == 0 and x['method'] == m)
            if len(r['union_circuit_edges']) > 200:  # unreadable as a drawing
                continue
            draw_circuit(SetCircuit(new_eval[0], G, r['union_circuit_edges']), os.path.join(figs, f'union_circuit_{m}_seed0{sfx}'))

    L = ['# Separate BFS / Bellman-Ford sources', '',
         f'Old = `model_progress/parallel` (both sources node 0 in training); new = `model_progress/{args.run}` '
         '(`train_separate.py`: BFS source != Bellman-Ford source, 41 original + 40 generated training graphs). '
         'Test sets: the original (`same source`) and `data/separate_test_data.pt` (`separate sources`: same graphs and '
         'Bellman-Ford labels, BFS source != 0). "Where masks differ" = test nodes whose BFS reachability differs from '
         'the SP mask, where the shortcut "reachable <=> finite distance" is wrong '
         f'({int((S.batch.reachable_sp != S.batch.reachable_bfs).sum())} of {S.batch.num_nodes} separate-source test nodes).', '']
    if args.model_file != 'model_final.pt':
        L += [f'New models: `{args.model_file}` (`select_checkpoints.py`: among the checkpoints every 100 epochs and the '
              'final model, the lowest training objective MSE + beta BCE + eta L1 with training BFS accuracy 1; '
              'chosen on training data only).', '', '| seed | epoch | train BFS acc | L0 (final model) | note |',
              '|---|---|---|---|---|']
        for s in args.seeds:
            b = json.load(open(os.path.join(BF, 'model_progress', args.run, f'seed_{s}', 'best.json')))
            L.append(f"| {s} | {b['epoch']} | {b['train']['train_acc']:.4f} | {b['train']['L0']} ({b['final_train']['L0']}) | "
                     f"{'' if b['learned_bfs'] else 'never reached training BFS accuracy 1'} |")
        L += ['']
    L += ['## 1. Behaviour (per seed)', '', '| model | test set | SP loss | BFS accuracy | BFS accuracy where masks differ |',
          '|---|---|---|---|---|']
    for rname in runs:
        for tname in tests:
            r = [x for x in beh if x['run'] == rname and x['test'] == tname]
            dis = [x['bfs_acc_disagree'] for x in r]
            L.append(f"| {rname} | {tname} | {', '.join(f'{x['sp_loss']:.4f}' for x in r)} | "
                     f"{', '.join(f'{x['bfs_acc']:.4f}' for x in r)} | "
                     + (', '.join(f'{d:.3f}' for d in dis) if dis[0] is not None else '-') + ' |')
    L += ['', '## 2. Per-output circuits of the new models (separate-source test set)', '',
          'SP circuit grown from output_sp with SP-loss (MSE) scores, BFS circuit from output_bfs with BFS-loss (BCE) '
          f'scores, each at its smallest sufficient K (SP loss <= model + {EPS_SP}; BFS accuracy >= model - {EPS_ACC}; '
          + (f'every K up to {SWEEP_K}, then K x {GROWTH} up to the full greedy order (every edge reachable from the output), '
             'bisecting the first sufficient block; * found by bisection, > not sufficient even with every edge). '
             if args.extended else
             f'every K up to {SWEEP_K}, then steps of {COARSE} up to {MAX_K}; * coarse search, > not sufficient). ') +
          'Union = both. "BFS circuit reads x_sp" = the shortcut.', ''] + summary_lines(rows) + ['']
    open(os.path.join(out, f'summary{sfx}.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
