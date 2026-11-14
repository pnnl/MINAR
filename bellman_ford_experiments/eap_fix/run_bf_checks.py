'''
Bellman-Ford circuits with textbook EAP / EAP-IG vs MINAR's library scores (seeds 0-4, GPU).

  part 1  correct circuit: K=10 circuits of the final models (circuits_bellman_ford.ipynb /
          bellman_ford_seeds.ipynb): edges, circuit / ablated test loss, overlap with the published
          circuit (EAP-IG-lib, K=10), the hand-identified seed-0 spine, smallest sufficient K
  part 2a K sweep K=1..20 (circuits_bellman_ford.ipynb cells 16-17)
  part 2b circuit sizes over training at epochs 1000/2000/3000 (circuit_sizes.ipynb)

Scores are cached in scored/, results go to results/*.json + results/summary.md, figures to figures/.
Greedy circuits are nested, so each (graph, method) greedy order is computed once with the heap greedy of
salsa_clrs_eap_fix/ComputationGraph.py and `OrderedCircuit` takes its first K edges (verify_bf.py checks
this equals MINAR's Circuit).

    python run_bf_checks.py [--parts 1 2a 2b] [--seeds 0 1 2 3 4]
'''
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch_geometric as pyg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BF = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, BF)
sys.path.append(os.path.abspath(os.path.join(HERE, '..', '..', 'salsa_clrs_eap_fix')))
from TextbookScores import build_bf_graph  # noqa: E402
from MINAR.ComputationGraph import Circuit  # noqa: E402
from ComputationGraph import greedy_edge_order  # noqa: E402  (salsa_clrs_eap_fix heap greedy)
from model.CustomLosses import MultiplicativeLoss  # noqa: E402
from model.MinAggGNN import MinAggGNN  # noqa: E402

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'weight_grad-lib', 'EAP-lib', 'EAP-IG-lib']
# '-graphnorm': each graph's score / its node count, averaged over graphs (MINAR before commit 72d21b1), which is
# what circuit_sizes.ipynb's saved output used; everything else: sum over graphs / total nodes (current MINAR)
GRAPHNORM = '-graphnorm'
NOTEBOOK_SIZE_METHODS = {'weight_grad-lib-graphnorm': 'weight_grad', 'EAP-IG-lib-graphnorm': 'EAP-IG'}
SIZE_METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'weight_grad-lib', 'EAP-lib', 'EAP-IG-lib'] + list(NOTEBOOK_SIZE_METHODS)
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG',
         'weight_grad-lib': 'Weight Grad (lib)', 'EAP-lib': 'EAP (lib)', 'EAP-IG-lib': 'EAP-IG (lib)',
         'weight_grad-lib-graphnorm': 'Weight Grad (lib, notebook norm.)', 'EAP-IG-lib-graphnorm': 'EAP-IG (lib, notebook norm.)'}
STYLE = {'weight': ('C0', '-', 'o'), 'weight_grad': ('C1', '-', 's'), 'EAP': ('C2', '-', '^'), 'EAP-IG': ('C3', '-', 'D'),
         'weight_grad-lib': ('C1', ':', 's'), 'EAP-lib': ('C2', '--', '^'), 'EAP-IG-lib': ('C3', '--', 'D'),
         'weight_grad-lib-graphnorm': ('C7', ':', 's'), 'EAP-IG-lib-graphnorm': ('C7', '--', 'D')}
REFERENCE = 'EAP-IG-lib'  # the published circuit (K=10)
SPINE_SEED0 = ['input.0', 'convs.0.agg_mlp.lins.0.58', 'convs.0.agg_mlp.lins.1.17', 'convs.0.up_mlp.lins.0.14',
               'convs.0.up_mlp.lins.1.2', 'convs.1.agg_mlp.lins.0.5', 'convs.1.agg_mlp.lins.1.55',
               'convs.1.up_mlp.lins.0.5', 'convs.1.up_mlp.lins.1.0']
CHECK_EPOCHS = [1000, 2000, 3000]


def p(*parts):
    return os.path.join(HERE, *parts)


class OrderedCircuit(Circuit):
    '''MINAR Circuit (greedy, pruned) whose greedy edges are the first K of a precomputed greedy order.'''
    def __init__(self, model, G, K, key, order):
        self._order = order
        super().__init__(model, G, K=K, key=key)

    def _build_circuit_greedy(self, K, sorted_edges):
        self.layers[-1] = list(set(self.G.layers[-1]))
        edges = self._order[:K]
        for u, _ in edges:
            layer = self.G.nodes[u]['layer']
            if u not in self.layers[layer]:
                self.layers[layer].append(u)
        return set(edges)


def greedy_order(G, key):
    return greedy_edge_order(G, sorted(nx.get_edge_attributes(G, key).items(), key=lambda it: abs(it[1]), reverse=True))


class Setup:
    def __init__(self, device):
        self.device = device
        self.test = torch.load(os.path.join(BF, 'data', 'test_data.pt'), map_location=device, weights_only=False)
        self.corr = torch.load(os.path.join(BF, 'data', 'test_data.pt'), map_location=device, weights_only=False)
        for d in self.corr:  # the notebooks' corruption
            d.x = torch.zeros_like(d.x, device=device)
            d.edge_attr = torch.zeros_like(d.edge_attr, device=device)
        self.loader = pyg.loader.DataLoader(self.test, batch_size=len(self.test))
        self.batch = next(iter(self.loader)).to(device)
        self.n_reach = int(self.batch.reachable.sum())
        self.criterion = MultiplicativeLoss()
        self.mse = torch.nn.MSELoss()

    def model(self, state_dict):
        m = MinAggGNN(1, 8, 2, 1, edge_dim=1)
        m.load_state_dict(state_dict)
        return m.to(self.device).eval()

    def losses(self, out, norm):
        b = self.batch
        o = out[b.reachable].flatten()
        return (float(self.criterion(o, b.y[b.reachable]).detach()) / norm,
                float(self.mse(o, b.y[b.reachable]).detach()) / norm)

    def model_loss(self, model):
        with torch.no_grad():
            out = model(self.batch.x, self.batch.edge_index, edge_attr=self.batch.edge_attr)
        return self.losses(out, self.n_reach)[0]

    def circuit_losses(self, C, norm):
        with torch.no_grad():
            c = self.losses(C.forward(self.batch), norm)
            a = self.losses(C.ablate_circuit(self.batch), norm)
        return c, a


def scored_graph(S, model, tag, methods):
    '''Computation graph of `model` with every method's scores (cached in scored/{tag}.pt).'''
    G = build_bf_graph(model)
    path = p('scored', f'{tag}.pt')
    cache = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    for m in methods:
        if m == 'weight':
            continue
        if m not in cache:
            t = time.time()
            kwargs = {'steps': 20} if m.startswith('EAP-IG') else {}
            if m.endswith(GRAPHNORM):
                kwargs['norm'] = 'graphs'
            G.calculate_scores(S.test, S.corr, S.mse, which=m.removesuffix(GRAPHNORM), key=m, **kwargs)
            cache[m] = {e: G.edges[e][m] for e in G.edges}
            os.makedirs(p('scored'), exist_ok=True)
            torch.save(cache, path)
            print(f'  [{tag}] scored {m} in {time.time() - t:.1f}s', flush=True)
        for e, v in cache[m].items():
            G.edges[e][m] = v
    return G


def find_sufficient_K(S, model, G, key, order, max_K=100, eps=1e-3):
    '''circuit_sizes.ipynb: smallest K whose circuit loss is within eps of the model loss.'''
    model_loss = S.model_loss(model)
    K, best_K, best_edges, circuit_loss = 1, max_K, max_K, np.inf
    while K <= max_K and circuit_loss > model_loss + eps:
        C = OrderedCircuit(model, G, K, key, order)
        loss = S.circuit_losses(C, S.n_reach)[0][0]
        if loss < circuit_loss:
            circuit_loss, best_K, best_edges = loss, K, C.number_of_edges()
        if circuit_loss < model_loss + eps:
            break
        K += 1
    return best_K, best_edges, circuit_loss, model_loss


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def part1(S, seeds):
    rows = []
    for seed in seeds:
        sd = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_final.pt'),
                        map_location=S.device)
        model = S.model(sd)
        G = scored_graph(S, model, f'final_seed{seed}', METHODS)
        orders = {m: greedy_order(G, m) for m in METHODS}
        circuits = {m: OrderedCircuit(model, G, 10, m, orders[m]) for m in METHODS}
        ref = set(circuits[REFERENCE].edges)
        mloss = S.model_loss(model)
        for m in METHODS:
            C = circuits[m]
            (cl, cmse), (al, amse) = S.circuit_losses(C, S.n_reach)
            K, edges, kl, _ = find_sufficient_K(S, model, G, m, orders[m])
            spine = None
            if seed == 0:
                spine = sum(C.has_edge(u, v) for u, v in zip(SPINE_SEED0[:-1], SPINE_SEED0[1:]))
            rows.append({'seed': seed, 'method': m, 'K': 10, 'edges': C.number_of_edges(), 'model_loss': mloss,
                         'circuit_loss': cl, 'circuit_mse': cmse, 'ablated_loss': al, 'ablated_mse': amse,
                         'jaccard_published': jaccard(set(C.edges), ref), 'same_as_published': set(C.edges) == ref,
                         'edges': C.number_of_edges(), 'circuit_edges': sorted(map(list, C.edges)),
                         'spine_edges_in_circuit': spine, 'sufficient_K': K, 'sufficient_edges': edges,
                         'sufficient_loss': kl})
            print(f"seed {seed} {m:16s} K=10: {C.number_of_edges():2d} edges, circuit {cl:.4f} (model {mloss:.4f}), "
                  f"ablated {al:.4g}, Jaccard vs published {rows[-1]['jaccard_published']:.2f}"
                  + (f', spine {spine}/8' if spine is not None else '') + f'; sufficient K {K} ({edges} edges)', flush=True)
        if seed == 0:
            for m in ['EAP', 'EAP-IG', REFERENCE]:
                draw_circuit(OrderedCircuit(model, G, 10, m, orders[m]), p('figures', f'circuit_{m}_seed0'))
    json.dump(rows, open(p('results', 'correct_circuit.json'), 'w'), indent=1)
    return rows


def draw_circuit(C, out):
    '''circuits_bellman_ford.ipynb cell 7 styling.'''
    from matplotlib import colors
    C = nx.DiGraph(C)
    layer = nx.get_node_attributes(C, 'layer')
    nx.relabel_nodes(C, {'edge_attr': 'edge_weight', 'input.0': 'x', 'convs.1.up_mlp.lins.1.0': 'output'}, copy=False)
    layer = {({'edge_attr': 'edge_weight', 'input.0': 'x', 'convs.1.up_mlp.lins.1.0': 'output'}.get(k, k)): v
             for k, v in layer.items()}
    A = nx.nx_agraph.to_agraph(C)
    A.node_attr['shape'] = 'box'
    A.node_attr['style'] = 'rounded, filled'
    layer_colors = ['white', '#c6dbef', '#c6dbef', '#fdd0a2', '#fdd0a2', '#c6dbef', '#c6dbef', '#fdd0a2', 'white']
    for v in A.nodes():
        A.get_node(v).attr['fillcolor'] = layer_colors[layer[str(v)]]
    w = nx.get_edge_attributes(C, 'weight')
    vmax = abs(max(w.values(), key=abs))
    for u, v in A.edges():
        e = A.get_edge(u, v)
        e.attr['color'] = colors.to_hex(plt.cm.coolwarm(w[(str(u), str(v))] / (2 * vmax) + 0.5))
        e.attr['penwidth'] = 3.0
    A.graph_attr['nodesep'] = '.5'
    A.graph_attr['dpi'] = 200
    os.makedirs(os.path.dirname(out), exist_ok=True)
    A.draw(out + '.png', prog='dot')
    A.draw(out + '.pdf', prog='dot')


def part2a(S, seeds):
    rows = []
    for seed in seeds:
        sd = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_final.pt'),
                        map_location=S.device)
        model = S.model(sd)
        G = scored_graph(S, model, f'final_seed{seed}', METHODS)
        for m in METHODS:
            order = greedy_order(G, m)
            for K in range(1, 21):
                C = OrderedCircuit(model, G, K, m, order)
                (cl, cmse), (al, amse) = S.circuit_losses(C, len(S.test))  # cell 16 normalizes by len(test_data)
                rows.append({'seed': seed, 'method': m, 'K': K, 'edges': C.number_of_edges(), 'nodes': C.number_of_nodes(),
                             'circuit_loss': cl, 'circuit_mse': cmse, 'ablated_loss': al, 'ablated_mse': amse})
        print(f'seed {seed}: K sweep done', flush=True)
    json.dump(rows, open(p('results', 'k_sweep.json'), 'w'), indent=1)
    plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'lines.linewidth': 2})
    for seed in seeds:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
        for m in METHODS:
            r = sorted([x for x in rows if x['seed'] == seed and x['method'] == m], key=lambda x: x['K'])
            c, ls, mk = STYLE[m]
            ax[0].plot([x['edges'] for x in r], [x['circuit_loss'] for x in r], color=c, ls=ls, marker=mk, ms=5, label=LABEL[m])
            ax[1].plot([x['edges'] for x in r], [x['ablated_loss'] for x in r], color=c, ls=ls, marker=mk, ms=5)
        for a, t in zip(ax, ['Circuit Test Loss', 'Ablated Test Loss']):
            a.set_yscale('log')
            a.set_xlabel('Edges')
            a.set_ylabel(t)
        fig.legend(bbox_to_anchor=(.5, -.2), loc='lower center', ncol=4, frameon=False)
        fig.suptitle(f'Bellman-Ford seed {seed}: K = 1..20 (dashed: MINAR library scores)')
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(p('figures', f'k_sweep_seed{seed}.{ext}'), dpi=200, bbox_inches='tight')
        plt.close(fig)
    return rows


def part2b(S, seeds, fresh=False):
    '''Rows already in results/circuit_sizes.json are reused unless `fresh`; only missing (seed, epoch, method) run.'''
    path = p('results', 'circuit_sizes.json')
    rows = [] if fresh or not os.path.exists(path) else json.load(open(path))
    for x in rows:  # rows from before the max-K flag existed
        x.setdefault('hit_max_K', x['K'] == 100 and x['circuit_loss'] > x['model_loss'] + 1e-3)
    done = {(x['seed'], x['epoch'], x['method']) for x in rows}
    for seed in seeds:
        todo = {e: [m for m in SIZE_METHODS if (seed, e, m) not in done] for e in CHECK_EPOCHS}
        if not any(todo.values()):
            continue
        ckpts = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_checkpoints.pt'),
                           map_location=S.device)
        for epoch in CHECK_EPOCHS:
            if not todo[epoch]:
                continue
            model = S.model(ckpts[epoch // 100 - 1])
            G = scored_graph(S, model, f'seed{seed}_epoch{epoch}', todo[epoch])
            for m in todo[epoch]:
                max_K = 100
                K, edges, loss, mloss = find_sufficient_K(S, model, G, m, greedy_order(G, m), max_K=max_K)
                hit_max = K == max_K and loss > mloss + 1e-3
                rows.append({'seed': seed, 'epoch': epoch, 'method': m, 'K': K, 'edges': edges, 'circuit_loss': loss,
                             'model_loss': mloss, 'hit_max_K': hit_max})
                if hit_max:
                    print(f'  WARNING: seed {seed} {m} epoch {epoch}: no sufficient circuit up to K={max_K}', flush=True)
                print(f'Seed: {seed}, Score Method: {m}, Epoch: {epoch}, Best K: {K}, Best Edges: {edges}, '
                      f'Circuit Loss: {loss:.4f} (model {mloss:.4f})', flush=True)
            json.dump(rows, open(path, 'w'), indent=1)  # save after each checkpoint so an interrupted run can resume
    plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'lines.linewidth': 2})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in SIZE_METHODS:
        c, ls, mk = STYLE[m]
        Y = np.array([[next(x['edges'] for x in rows if x['seed'] == s and x['epoch'] == e and x['method'] == m)
                       for e in CHECK_EPOCHS] for s in seeds])
        ax.plot(CHECK_EPOCHS, Y.mean(0), color=c, ls=ls, marker=mk, label=LABEL[m])
        ax.fill_between(CHECK_EPOCHS, Y.min(0), Y.max(0), color=c, alpha=0.1)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Edges in the smallest sufficient circuit')
    ax.set_xticks(CHECK_EPOCHS)
    ax.legend(frameon=False, fontsize=10)
    ax.set_title(f'Circuit size over training (mean, min-max over seeds {seeds})', fontsize=11)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(p('figures', f'circuit_sizes.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    return rows


def notebook_circuit_sizes():
    '''circuit_sizes.ipynb saved output: {(seed, method, epoch): (K, edges, loss)}.'''
    nb = json.load(open(os.path.join(BF, 'bellman_ford', 'circuit_sizes.ipynb'), encoding='utf8'))
    out = {}
    for c in nb['cells']:
        for o in c.get('outputs', []):
            for line in ''.join(o.get('text', [])).splitlines():
                if line.startswith('Seed:'):
                    f = dict(x.split(': ') for x in line.split(', '))
                    out[(int(f['Seed']), f['Score Method'], int(f['Epoch']))] = (
                        int(f['Best K']), int(f['Best Edges']), float(f['Circuit Loss']))
    return out


def summary():
    L = ['# Bellman-Ford: textbook vs library EAP / EAP-IG', '',
         'Textbook scores: `TextbookScores.py` (|.| taken after summing over the test graphs); `-lib`: MINAR library scores, as in the notebooks. '
         'Zero corruption of x and edge weights, MSE loss, 250 test graphs, greedy circuits.', '']
    if os.path.exists(p('results', 'correct_circuit.json')):
        R = json.load(open(p('results', 'correct_circuit.json')))
        L += ['## 1. K = 10 circuits of the final models', '',
              f'Published circuit = `{REFERENCE}` at K = 10. Loss = multiplicative test loss / reachable nodes. '
              'Spine = the 8 edges of the hand-identified seed-0 path x -> ... -> output.', '',
              '| method | edges | circuit loss (mean over seeds) | model loss | ablated loss (median) | Jaccard vs published (per seed) | identical (seeds) | seed-0 spine | smallest sufficient K (per seed) |',
              '|---|---|---|---|---|---|---|---|---|']
        for m in METHODS:
            r = [x for x in R if x['method'] == m]
            jac = ', '.join(f"{x['jaccard_published']:.2f}" for x in r)
            L.append(f"| {LABEL[m]} | {', '.join(str(x['edges']) for x in r)} | {np.mean([x['circuit_loss'] for x in r]):.4f} | "
                     f"{np.mean([x['model_loss'] for x in r]):.4f} | {np.median([x['ablated_loss'] for x in r]):.4g} | "
                     f"{jac} | "
                     f"{sum(x['same_as_published'] for x in r)}/{len(r)} | "
                     f"{next((x['spine_edges_in_circuit'] for x in r if x['seed'] == 0), '-')}/8 | "
                     f"{', '.join(str(x['sufficient_K']) for x in r)} |")
        L.append('')
    if os.path.exists(p('results', 'circuit_sizes.json')):
        R = json.load(open(p('results', 'circuit_sizes.json')))
        seeds = sorted({x['seed'] for x in R})
        L += ['## 2b. Smallest sufficient circuit over training (edges; mean [min-max] over seeds)', '',
              '| method | ' + ' | '.join(f'epoch {e}' for e in CHECK_EPOCHS) + ' |', '|---|' + '---|' * len(CHECK_EPOCHS)]
        for m in SIZE_METHODS:
            cells = []
            for e in CHECK_EPOCHS:
                v = [x['edges'] for x in R if x['method'] == m and x['epoch'] == e]
                cells.append(f'{np.mean(v):.1f} [{min(v)}-{max(v)}]')
            L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
        nb = notebook_circuit_sizes()
        same, diff = 0, []
        for x in R:
            ref = nb.get((x['seed'], NOTEBOOK_SIZE_METHODS.get(x['method']), x['epoch']))
            if ref is None:
                continue
            if (x['K'], x['edges']) == ref[:2] and abs(x['circuit_loss'] - ref[2]) < 1e-3:
                same += 1
            else:
                diff.append(f"seed {x['seed']} {x['method']} epoch {x['epoch']}: K {x['K']} / {x['edges']} edges / "
                            f"{x['circuit_loss']:.4f} (notebook {ref[0]} / {ref[1]} / {ref[2]:.4f})")
        L += ['', f'Notebook reproduction (`-graphnorm` rows = MINAR library scores with the per-graph normalization '
              f'circuit_sizes.ipynb was run with): {same}/{same + len(diff)} rows identical in K, edges and loss.']
        L += [f'- {d}' for d in diff]
        L.append('')
    if os.path.exists(p('results', 'k_sweep.json')):
        R = json.load(open(p('results', 'k_sweep.json')))
        L += ['## 2a. K sweep', '', 'Figures: `figures/k_sweep_seed{s}`. Circuit loss at K = 10 (loss / test graphs, as in '
              'cell 16), mean over seeds:', '',
              '| method | ' + ' | '.join(f'K={k}' for k in [5, 10, 15, 20]) + ' |', '|---|---|---|---|---|']
        for m in METHODS:
            L.append(f'| {LABEL[m]} | ' + ' | '.join(
                f"{np.mean([x['circuit_loss'] for x in R if x['method'] == m and x['K'] == k]):.4g}" for k in [5, 10, 15, 20]) + ' |')
        L.append('')
    open(p('results', 'summary.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=['1', '2a', '2b'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--fresh', action='store_true', help='part 2b: recompute rows already in circuit_sizes.json')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(p('results'), exist_ok=True)
    os.makedirs(p('figures'), exist_ok=True)
    S = Setup(torch.device(args.device))
    if '1' in args.parts:
        part1(S, args.seeds)
    if '2a' in args.parts:
        part2a(S, args.seeds)
    if '2b' in args.parts:
        part2b(S, args.seeds, fresh=args.fresh)
    summary()


if __name__ == '__main__':
    main()
