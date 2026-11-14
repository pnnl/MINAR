'''
Parallel Bellman-Ford + BFS circuits with textbook EAP / EAP-IG vs MINAR's library scores (seeds 0-4, GPU).

For each final model and score method:
  K = 11 circuit (the published size, parallel_seeds.ipynb): edges, SP loss / BFS accuracy of the circuit and of the
      circuit-ablated model, Jaccard vs the published circuit (EAP-IG-lib, K=11), shortcut indicators
  K sweep K = 1..SWEEP_K, and the smallest K whose circuit is sufficient: SP loss <= model + 1e-3 and
      BFS accuracy >= model - 0.005. Every K up to SWEEP_K is tried; beyond it K = 40, 50, ..., MAX_K, and on the
      first sufficient one the K's of that block are tried in order (marked `coarse_search`)
Shortcut indicators (parallel_graph.shortcut_indicators): does the circuit read x_bfs, does output_bfs have an
x_sp ancestor, how many hidden nodes the SP and BFS parts of the circuit share.

    python run_parallel_checks.py [--seeds 0 1 2 3 4]

`analyze` / `write_summary` / `draw_circuit` are reused by ../separate_sources/analyze_separate.py.
'''
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import (BF, OUT_BFS, OUT_SP, OrderedCircuit, ParallelSetup, greedy_order, jaccard,  # noqa: E402
                            scored_graph, shortcut_indicators)

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'EAP-lib', 'EAP-IG-lib']
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG',
         'EAP-lib': 'EAP (lib)', 'EAP-IG-lib': 'EAP-IG (lib)'}
STYLE = {'weight': ('C0', '-', 'o'), 'weight_grad': ('C1', '-', 's'), 'EAP': ('C2', '-', '^'), 'EAP-IG': ('C3', '-', 'D'),
         'EAP-lib': ('C2', '--', '^'), 'EAP-IG-lib': ('C3', '--', 'D')}
REFERENCE = 'EAP-IG-lib'
K_PUB, SWEEP_K, MAX_K, COARSE = 11, 30, 100, 10
EPS_SP, EPS_ACC = 1e-3, 0.005


def p(*parts):
    return os.path.join(HERE, *parts)


def is_sufficient(sp, acc, model_sp, model_acc):
    return sp <= model_sp + EPS_SP and acc >= model_acc - EPS_ACC


def analyze(S, models, cache_dir, methods=METHODS, reference=REFERENCE, partial=None):
    '''models: {seed: model}. Returns (k11 rows, sweep rows). With `partial` (a JSON path) the rows are saved after
    every seed and seeds already there are skipped, so an interrupted run resumes.'''
    k11, sweep = [], []
    if partial and os.path.exists(partial):
        k11, sweep = json.load(open(partial)).values()
    done = {x['seed'] for x in k11}
    for seed, model in models.items():
        if seed in done:
            print(f'seed {seed}: reusing {partial}', flush=True)
            continue
        G = scored_graph(S, model, os.path.join(cache_dir, f'final_seed{seed}.pt'), methods)
        model_sp, model_acc = S.model_metrics(model)
        orders = {m: greedy_order(G, m) for m in methods}
        ref = set(OrderedCircuit(model, G, K_PUB, reference, orders[reference]).edges)
        for m in methods:
            def evaluate(K, m=m):
                C = OrderedCircuit(model, G, K, m, orders[m])
                with torch.no_grad():
                    out, out_abl = C.forward(S.batch), C.ablate_circuit(S.batch)
                (sp, acc), (asp, aacc) = S.metrics(out), S.metrics(out_abl)
                row = {'seed': seed, 'method': m, 'K': K, 'edges': C.number_of_edges(), 'circuit_sp': sp,
                       'circuit_acc': acc, 'circuit_acc_disagree': S.disagree_acc(out), 'ablated_sp': asp,
                       'ablated_acc': aacc, **shortcut_indicators(C)}
                return C, row, is_sufficient(sp, acc, model_sp, model_acc)

            suff = None
            for K in range(1, SWEEP_K + 1):  # every K up to SWEEP_K (also the sweep plots)
                C, row, ok = evaluate(K)
                sweep.append(row)
                if suff is None and ok:
                    suff = row
                if K == K_PUB:
                    k11.append({**row, 'model_sp': model_sp, 'model_acc': model_acc,
                                'jaccard_published': jaccard(set(C.edges), ref),
                                'circuit_edges': sorted(map(list, C.edges))})
            # beyond SWEEP_K: coarse steps of COARSE, then the first sufficient K of the block before the hit
            # (assumes no sufficient K hides inside a block whose right end is insufficient)
            lo = SWEEP_K
            while suff is None and lo < MAX_K:
                hi = min(lo + COARSE, MAX_K)
                _, row, ok = evaluate(hi)
                if ok:
                    suff = row
                    for K in range(lo + 1, hi):
                        _, row, ok = evaluate(K)
                        if ok:
                            suff = row
                            break
                    suff = {**suff, 'coarse_search': True}
                lo = hi
            r = k11[-1]
            r['sufficient'] = None if suff is None else {k: suff[k] for k in
                                                         ['K', 'edges', 'circuit_sp', 'circuit_acc',
                                                          'circuit_acc_disagree', 'uses_x_bfs',
                                                          'bfs_reads_x_bfs', 'bfs_reads_x_sp', 'hidden_shared',
                                                          'coarse_search'] if k in suff}
            s = r['sufficient']
            print(f"seed {seed} {m:11s} K={K_PUB}: {r['edges']:2d} edges, SP {r['circuit_sp']:.4f} (model {model_sp:.4f}), "
                  f"BFS acc {r['circuit_acc']:.4f} (model {model_acc:.4f}), ablated {r['ablated_sp']:.4g}/{r['ablated_acc']:.4f}, "
                  f"J {r['jaccard_published']:.2f}, x_bfs used {r['uses_x_bfs']}, bfs<-x_sp {r['bfs_reads_x_sp']}, "
                  f"shared {r['hidden_shared']}; sufficient "
                  + (f"K {s['K']} ({s['edges']} edges, x_bfs used {s['uses_x_bfs']}, bfs<-x_sp {s['bfs_reads_x_sp']})"
                     if s else f'not found up to K={MAX_K}'), flush=True)
        if partial:
            json.dump({'k11': k11, 'sweep': sweep}, open(partial, 'w'))
    return k11, sweep


def yn(v):
    return 'yes' if v else 'no'


def summary_lines(k11, methods=METHODS):
    L = ['| method | edges | SP loss: circuit / model (mean) | BFS acc: circuit / model (mean) | ablated SP (median) / BFS acc (mean) '
         '| Jaccard vs published | reads x_bfs (seeds) | output_bfs <- x_sp (seeds) | shared hidden nodes SP/BFS (per seed) '
         '| sufficient K (per seed) | sufficient: reads x_bfs / bfs <- x_sp (seeds) |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for m in methods:
        r = [x for x in k11 if x['method'] == m]
        n = len(r)
        suff = [x['sufficient'] for x in r]
        L.append(
            f"| {LABEL[m]} | {', '.join(str(x['edges']) for x in r)} | "
            f"{np.mean([x['circuit_sp'] for x in r]):.4f} / {np.mean([x['model_sp'] for x in r]):.4f} | "
            f"{np.mean([x['circuit_acc'] for x in r]):.4f} / {np.mean([x['model_acc'] for x in r]):.4f} | "
            f"{np.median([x['ablated_sp'] for x in r]):.4g} / {np.mean([x['ablated_acc'] for x in r]):.4f} | "
            f"{', '.join(f'{x['jaccard_published']:.2f}' for x in r)} | "
            f"{sum(x['uses_x_bfs'] for x in r)}/{n} | {sum(x['bfs_reads_x_sp'] for x in r)}/{n} | "
            f"{', '.join(str(x['hidden_shared']) for x in r)} | "
            f"{', '.join((str(s['K']) + ('*' if s.get('coarse_search') else '')) if s else '>' + str(MAX_K) for s in suff)} | "
            f"{sum(bool(s and s['uses_x_bfs']) for s in suff)}/{n} / {sum(bool(s and s['bfs_reads_x_sp']) for s in suff)}/{n} |")
    if any(x.get('circuit_acc_disagree') is not None for x in k11):
        L += ['', 'BFS accuracy on the test nodes where BFS reachability differs from the SP mask (the shortcut is wrong '
              f'there), per seed: K = {K_PUB} circuit; smallest sufficient circuit', '',
              f'| method | K = {K_PUB} circuit | sufficient circuit |', '|---|---|---|']
        for m in methods:
            r = [x for x in k11 if x['method'] == m]
            L.append(f"| {LABEL[m]} | {', '.join(f'{x['circuit_acc_disagree']:.3f}' for x in r)} | "
                     + ', '.join(f"{x['sufficient']['circuit_acc_disagree']:.3f}" if x['sufficient'] else '-' for x in r)
                     + ' |')
    return L


def plot_sweep(sweep, seeds, out_prefix, title, methods=METHODS):
    plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'lines.linewidth': 2})
    for seed in seeds:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
        for m in methods:
            r = sorted([x for x in sweep if x['seed'] == seed and x['method'] == m], key=lambda x: x['K'])
            c, ls, mk = STYLE[m]
            ax[0].plot([x['edges'] for x in r], [x['circuit_sp'] for x in r], color=c, ls=ls, marker=mk, ms=4, label=LABEL[m])
            ax[1].plot([x['edges'] for x in r], [x['circuit_acc'] for x in r], color=c, ls=ls, marker=mk, ms=4)
        ax[0].set_yscale('log')
        ax[0].set_ylabel('Circuit SP loss')
        ax[1].set_ylabel('Circuit BFS accuracy')
        for a in ax:
            a.set_xlabel('Edges')
        fig.legend(bbox_to_anchor=(.5, -.2), loc='lower center', ncol=6, frameon=False)
        fig.suptitle(f'{title}, seed {seed}: K = 1..{SWEEP_K} (dashed: MINAR library scores)')
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(f'{out_prefix}_seed{seed}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)


def draw_circuit(C, out, styles=None, label=None):
    '''circuits_parallel.ipynb cell 5 styling. styles: optional {(u, v): graphviz edge style} on the original node
    names (e.g. dashed / dotted to mark which per-output circuit an edge came from); label: optional graph title.'''
    from matplotlib import colors
    names = {OUT_SP: 'output_sp', OUT_BFS: 'output_bfs', 'input.0': 'x_sp', 'input.1': 'x_bfs',
             'input_self.0': 'x_sp (self)', 'input_self.1': 'x_bfs (self)', 'edge_attr': 'edge_weight'}
    styles = {(names.get(u, u), names.get(v, v)): s for (u, v), s in (styles or {}).items()}
    C = nx.relabel_nodes(nx.DiGraph(C), names)
    layer = nx.get_node_attributes(C, 'layer')
    A = nx.nx_agraph.to_agraph(C)
    A.node_attr['shape'] = 'Mrecord'
    A.node_attr['style'] = 'filled'
    layer_colors = ['white', '#c6dbef', '#c6dbef', '#fdd0a2', '#fdd0a2', '#c6dbef', '#c6dbef', '#fdd0a2', 'white']
    for v in A.nodes():
        A.get_node(v).attr['fillcolor'] = layer_colors[layer[str(v)]]
    w = nx.get_edge_attributes(C, 'weight')
    vmax = abs(max(w.values(), key=abs)) if w else 1.0
    for u, v in A.edges():
        e = A.get_edge(u, v)
        e.attr['color'] = colors.to_hex(plt.cm.coolwarm(w[(str(u), str(v))] / (2 * vmax) + 0.5))
        e.attr['penwidth'] = 3.0
        if (str(u), str(v)) in styles:
            e.attr['style'] = styles[(str(u), str(v))]
    if label:
        A.graph_attr['label'] = label
        A.graph_attr['labelloc'] = 't'
        A.graph_attr['fontsize'] = 20
    inputs = A.add_subgraph(name='inputs')
    inputs.add_nodes_from([n for n in A.nodes() if layer[str(n)] == 0])
    inputs.graph_attr['rank'] = 'source'
    A.graph_attr['nodesep'] = '.5'
    A.graph_attr['dpi'] = 200
    os.makedirs(os.path.dirname(out), exist_ok=True)
    A.draw(out + '.png', prog='dot')
    A.draw(out + '.pdf', prog='dot')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    os.makedirs(p('results'), exist_ok=True)
    S = ParallelSetup(device)
    models = {s: S.model(torch.load(os.path.join(BF, 'model_progress', 'parallel', f'seed_{s}', 'model_final.pt'),
                                    map_location=device), device) for s in args.seeds}
    k11, sweep = analyze(S, models, p('scored'), partial=p('results', 'partial.json'))
    json.dump(k11, open(p('results', 'k11_circuits.json'), 'w'), indent=1)
    json.dump(sweep, open(p('results', 'k_sweep.json'), 'w'), indent=1)
    plot_sweep(sweep, args.seeds, p('figures', 'k_sweep'), 'Parallel BF + BFS')
    if 0 in models:
        G = scored_graph(S, models[0], p('scored', 'final_seed0.pt'), METHODS)
        for m in ['weight', 'EAP', 'EAP-IG', REFERENCE]:
            draw_circuit(OrderedCircuit(models[0], G, K_PUB, m, greedy_order(G, m)), p('figures', f'circuit_{m}_seed0'))
    L = ['# Parallel Bellman-Ford + BFS: textbook vs library EAP / EAP-IG', '',
         'Final models of `model_progress/parallel/seed_{0..4}`, original test set (BFS and Bellman-Ford source both node 0). '
         'Zero corruption of x and edge weights, joint MSE + 25 BCE loss, greedy circuits. '
         'Textbook scores: `../../eap_fix/TextbookScores.py`; `-lib`: MINAR library scores (the notebooks). '
         f'SP loss = multiplicative loss / SP-reachable nodes. Published circuit = `{REFERENCE}` at K = {K_PUB}. '
         f'Sufficient = SP loss <= model + {EPS_SP} and BFS accuracy >= model - {EPS_ACC}; '
         f'* = found by the coarse search beyond K = {SWEEP_K} (steps of {COARSE}).', '',
         f'## K = {K_PUB} circuits', ''] + summary_lines(k11) + ['']
    open(p('results', 'summary.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
