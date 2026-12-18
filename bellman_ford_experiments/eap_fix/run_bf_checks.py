'''
Bellman-Ford circuits (seeds 0-4, GPU if available) for the score methods weight, weight_grad, EAP and EAP-IG.

  part 1  correct circuit: K = 10 circuits of the final models (circuits_bellman_ford.ipynb /
          bellman_ford_seeds.ipynb): edges, circuit / ablated test loss, the hand-identified seed-0 spine,
          smallest sufficient K
  part 2a K sweep K = 1..20 (circuits_bellman_ford.ipynb cells 16-17)
  part 2b circuit sizes over training at epochs 1000/2000/3000 (circuit_sizes.ipynb)

Scores are MINAR's (`ComputationGraph.calculate_scores`, zero corruption of x and the edge weights, MSE loss,
each test graph scored separately, |sum over graphs| / total nodes, EAP-IG with 20 steps), cached in scored/.
Results go to results/*.json + results/summary.md, figures to figures/. Greedy circuits are nested, so each
(graph, method) greedy order is computed once (MINAR `greedy_order`) and `Circuit(..., order=order, K=K)` takes
its first K edges (verify_bf.py checks this equals the greedy `Circuit(..., K=K)`).

    python run_bf_checks.py [--parts 1 2a 2b] [--seeds 0 1 2 3 4] [--fresh]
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
sys.path.insert(0, HERE)
from bf_graph import BF, build_bf_graph  # noqa: E402  (also puts the repository root on sys.path)
from MINAR import Circuit, greedy_order  # noqa: E402
from model.CustomLosses import MultiplicativeLoss  # noqa: E402
from model.MinAggGNN import MinAggGNN  # noqa: E402

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
LABEL = {'weight': 'Weight', 'weight_grad': 'Weight Grad', 'EAP': 'EAP', 'EAP-IG': 'EAP-IG'}
STYLE = {'weight': ('C0', '-', 'o'), 'weight_grad': ('C1', '-', 's'), 'EAP': ('C2', '-', '^'), 'EAP-IG': ('C3', '-', 'D')}
IG_STEPS = 20
SPINE_SEED0 = ['input.0', 'convs.0.agg_mlp.lins.0.58', 'convs.0.agg_mlp.lins.1.17', 'convs.0.up_mlp.lins.0.14',
               'convs.0.up_mlp.lins.1.2', 'convs.1.agg_mlp.lins.0.5', 'convs.1.agg_mlp.lins.1.55',
               'convs.1.up_mlp.lins.0.5', 'convs.1.up_mlp.lins.1.0']
CHECK_EPOCHS = [1000, 2000, 3000]


def p(*parts):
    return os.path.join(HERE, *parts)


def ordered_circuit(model, G, K, order):
    '''MINAR greedy circuit (pruned) with K edges: the first K edges of the precomputed greedy `order`.'''
    return Circuit(model, G, K=K, order=order)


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
            kwargs = {'steps': IG_STEPS} if m == 'EAP-IG' else {}
            G.calculate_scores(S.test, S.corr, S.mse, which=m, key=m, **kwargs)
            cache[m] = {e: G.edges[e][m] for e in G.edges}
            os.makedirs(p('scored'), exist_ok=True)
            torch.save(cache, path)
            print(f'  [{tag}] scored {m} in {time.time() - t:.1f}s', flush=True)
        for e, v in cache[m].items():
            G.edges[e][m] = v
    return G


def find_sufficient_K(S, model, G, order, max_K=100, eps=1e-3):
    '''circuit_sizes.ipynb: smallest K whose circuit loss is within eps of the model loss.'''
    model_loss = S.model_loss(model)
    K, best_K, best_edges, circuit_loss = 1, max_K, max_K, np.inf
    while K <= max_K and circuit_loss > model_loss + eps:
        C = ordered_circuit(model, G, K, order)
        loss = S.circuit_losses(C, S.n_reach)[0][0]
        if loss < circuit_loss:
            circuit_loss, best_K, best_edges = loss, K, C.number_of_edges()
        if circuit_loss < model_loss + eps:
            break
        K += 1
    return best_K, best_edges, circuit_loss, model_loss


def part1(S, seeds):
    rows = []
    for seed in seeds:
        sd = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_final.pt'),
                        map_location=S.device)
        model = S.model(sd)
        G = scored_graph(S, model, f'final_seed{seed}', METHODS)
        orders = {m: greedy_order(G, m) for m in METHODS}
        mloss = S.model_loss(model)
        for m in METHODS:
            C = ordered_circuit(model, G, 10, orders[m])
            (cl, cmse), (al, amse) = S.circuit_losses(C, S.n_reach)
            K, edges, kl, _ = find_sufficient_K(S, model, G, orders[m])
            spine = None
            if seed == 0:
                spine = sum(C.has_edge(u, v) for u, v in zip(SPINE_SEED0[:-1], SPINE_SEED0[1:]))
            rows.append({'seed': seed, 'method': m, 'K': 10, 'edges': C.number_of_edges(), 'model_loss': mloss,
                         'circuit_loss': cl, 'circuit_mse': cmse, 'ablated_loss': al, 'ablated_mse': amse,
                         'circuit_edges': sorted(map(list, C.edges)),
                         'spine_edges_in_circuit': spine, 'sufficient_K': K, 'sufficient_edges': edges,
                         'sufficient_loss': kl})
            print(f"seed {seed} {m:12s} K=10: {C.number_of_edges():2d} edges, circuit {cl:.4f} (model {mloss:.4f}), "
                  f"ablated {al:.4g}" + (f', spine {spine}/8' if spine is not None else '')
                  + f'; sufficient K {K} ({edges} edges)', flush=True)
        if seed == 0:
            for m in ['EAP', 'EAP-IG']:
                draw_circuit(ordered_circuit(model, G, 10, orders[m]), p('figures', f'circuit_{m}_seed0'))
    json.dump(rows, open(p('results', 'correct_circuit.json'), 'w'), indent=1)
    return rows


def sorted_graph(C):
    '''Copy of the circuit with nodes and edges in sorted order. The graphviz layout depends on the insertion order,
    which for a circuit follows set iteration order and so changes between Python processes (string hashing is
    randomized); sorting makes the drawings reproducible.'''
    D = nx.DiGraph()
    D.add_nodes_from(sorted(C.nodes(data=True), key=lambda n: n[0]))
    D.add_edges_from(sorted(C.edges(data=True), key=lambda e: e[:2]))
    return D


def draw_circuit(C, out):
    '''circuits_bellman_ford.ipynb cell 7 styling.'''
    from matplotlib import colors
    C = sorted_graph(C)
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
                C = ordered_circuit(model, G, K, order)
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
        fig.suptitle(f'Bellman-Ford seed {seed}: K = 1..20')
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(p('figures', f'k_sweep_seed{seed}.{ext}'), dpi=200, bbox_inches='tight')
        plt.close(fig)
    return rows


def part2b(S, seeds, fresh=False):
    '''Rows already in results/circuit_sizes.json are reused unless `fresh`; only missing (seed, epoch, method) run.'''
    path = p('results', 'circuit_sizes.json')
    rows = [] if fresh or not os.path.exists(path) else json.load(open(path))
    done = {(x['seed'], x['epoch'], x['method']) for x in rows}
    for seed in seeds:
        todo = {e: [m for m in METHODS if (seed, e, m) not in done] for e in CHECK_EPOCHS}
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
                K, edges, loss, mloss = find_sufficient_K(S, model, G, greedy_order(G, m), max_K=max_K)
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
    for m in METHODS:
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


def summary():
    L = ['# Bellman-Ford circuits', '',
         'Scores: MINAR weight, weight_grad, EAP and EAP-IG (20 steps), zero corruption of x and the edge weights, '
         'MSE loss, the 250 test graphs, |sum over graphs| / total nodes. Greedy circuits.', '']
    if os.path.exists(p('results', 'correct_circuit.json')):
        R = json.load(open(p('results', 'correct_circuit.json')))
        L += ['## 1. K = 10 circuits of the final models', '',
              'Loss = multiplicative test loss / reachable nodes. '
              'Spine = the 8 edges of the hand-identified seed-0 path x -> ... -> output.', '',
              '| method | edges | circuit loss (mean over seeds) | model loss | ablated loss (median) | seed-0 spine | smallest sufficient K (per seed) |',
              '|---|---|---|---|---|---|---|']
        for m in METHODS:
            r = [x for x in R if x['method'] == m]
            L.append(f"| {LABEL[m]} | {', '.join(str(x['edges']) for x in r)} | {np.mean([x['circuit_loss'] for x in r]):.4f} | "
                     f"{np.mean([x['model_loss'] for x in r]):.4f} | {np.median([x['ablated_loss'] for x in r]):.4g} | "
                     f"{next((x['spine_edges_in_circuit'] for x in r if x['seed'] == 0), '-')}/8 | "
                     f"{', '.join(str(x['sufficient_K']) for x in r)} |")
        seeds = sorted({x['seed'] for x in R})
        circ = {(x['seed'], x['method']): {tuple(e) for e in x['circuit_edges']} for x in R}
        same = [m for m in METHODS if all(circ[(s, m)] == circ[(s, 'EAP-IG')] for s in seeds)]
        L += ['', f"Methods whose K = 10 circuit equals the EAP-IG circuit on every seed: {', '.join(LABEL[m] for m in same)}.", '']
    if os.path.exists(p('results', 'circuit_sizes.json')):
        R = json.load(open(p('results', 'circuit_sizes.json')))
        L += ['## 2b. Smallest sufficient circuit over training (edges; mean [min-max] over seeds)', '',
              '| method | ' + ' | '.join(f'epoch {e}' for e in CHECK_EPOCHS) + ' |', '|---|' + '---|' * len(CHECK_EPOCHS)]
        for m in METHODS:
            cells = []
            for e in CHECK_EPOCHS:
                v = [x['edges'] for x in R if x['method'] == m and x['epoch'] == e]
                cells.append(f'{np.mean(v):.1f} [{min(v)}-{max(v)}]')
            L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
        hit = [x for x in R if x.get('hit_max_K')]
        L += ['', f'Rows without a sufficient circuit up to K = 100: {len(hit)}.']
        L += [f"- seed {x['seed']} {x['method']} epoch {x['epoch']}" for x in hit]
        L.append('')
    if os.path.exists(p('results', 'k_sweep.json')):
        R = json.load(open(p('results', 'k_sweep.json')))
        L += ['## 2a. K sweep', '', 'Figures: `figures/k_sweep_seed{s}`. Circuit loss (loss / test graphs, as in '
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
