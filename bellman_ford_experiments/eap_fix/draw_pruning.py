'''
circuits_bellman_ford.ipynb cells 12-15 (the pruning figures) with the textbook (fixed) scores.

Main Bellman-Ford model, seed 0, checkpoints of epochs 1000, 2000 and 3000 (checkpoint index epoch // 100 - 1, as in
the notebook and part 2b). At each, the minimal circuit is the smallest sufficient greedy circuit for the fixed
score (part 2b of run_bf_checks.py: smallest K whose circuit loss is within 1e-3 of the model loss; read from
results/circuit_sizes.json). The notebook instead used library EAP-IG with its own find_best_K (the last K that
improves the loss by more than 1e-3, up to 100).

Styling as in the notebook: edge colour = weight on the scale of the final circuit's largest |weight|; nodes and
edges that are also in the final (K = 10) circuit are bold, the 8-edge spine is kept straight. A label-free
poster version is drawn as well (cell 15).

    python draw_pruning.py [--method EAP-IG]
Writes figures/pruning/bellman_ford_circuit_epoch_{e}_seed_0_{method}.{png,pdf} (+ poster_ versions).
'''
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import torch  # noqa: E402
from matplotlib import colors  # noqa: E402

from run_bf_checks import BF, CHECK_EPOCHS, OrderedCircuit, Setup, greedy_order, p, scored_graph  # noqa: E402
from TextbookScores import build_bf_graph  # noqa: E402

SEED = 0
NAMES = {'edge_attr': 'edge_weight', 'input.0': 'x', 'convs.1.up_mlp.lins.1.0': 'output'}
SPINE = ['x', 'convs.0.agg_mlp.lins.0.58', 'convs.0.agg_mlp.lins.1.17', 'convs.0.up_mlp.lins.0.14',
         'convs.0.up_mlp.lins.1.2', 'convs.1.agg_mlp.lins.0.5', 'convs.1.agg_mlp.lins.1.55',
         'convs.1.up_mlp.lins.0.5', 'output']
LAYER_COLORS = ['white', '#c6dbef', '#c6dbef', '#fdd0a2', '#fdd0a2', '#c6dbef', '#c6dbef', '#fdd0a2', 'white']


def rename(n):
    return NAMES.get(n, n)


def draw(C, final_nodes, final_edges, vmax, out, poster=False):
    C = nx.relabel_nodes(nx.DiGraph(C), NAMES)
    layer = nx.get_node_attributes(C, 'layer')
    w = nx.get_edge_attributes(C, 'weight')
    A = nx.nx_agraph.to_agraph(C)
    A.node_attr['shape'] = 'box'
    A.node_attr['style'] = 'rounded, filled'
    for v in A.nodes():
        n = A.get_node(v)
        n.attr['fillcolor'] = LAYER_COLORS[layer[str(v)]]
        if poster or str(v) in final_nodes:
            n.attr['style'] = 'rounded, filled, bold'
            n.attr['penwidth'] = 4.0
        if poster:
            n.attr['label'] = ''
    for u, v in A.edges():
        e = A.get_edge(u, v)
        e.attr['color'] = colors.to_hex(plt.cm.coolwarm(float(w[(str(u), str(v))]) / (2 * vmax) + 0.5))
        e.attr['penwidth'] = 3.0 if poster else (4.0 if (str(u), str(v)) in final_edges else 1.0)
    for a, b in zip(SPINE, SPINE[1:]):
        if A.has_edge(a, b):
            A.get_edge(a, b).attr['weight'] = 100
    A.graph_attr['nodesep'] = '.5'
    A.graph_attr['splines'] = 'true'
    A.graph_attr['dpi'] = 300
    os.makedirs(os.path.dirname(out), exist_ok=True)
    A.draw(out + '.pdf', prog='dot')
    A.draw(out + '.png', prog='dot')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='EAP-IG')
    args = ap.parse_args()
    m = args.method
    torch.set_num_threads(4)
    S = Setup(torch.device('cpu'))
    d = os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{SEED}')

    # final circuit (K = 10) and its weight scale
    final = S.model(torch.load(os.path.join(d, 'model_final.pt'), map_location='cpu'))
    row = next(x for x in json.load(open(p('results', 'correct_circuit.json'))) if x['seed'] == SEED and x['method'] == m)
    Gf = build_bf_graph(final)
    fe = [tuple(e) for e in row['circuit_edges']]
    vmax = max(abs(float(Gf.edges[e]['weight'])) for e in fe)
    final_edges = {(rename(u), rename(v)) for u, v in fe}
    final_nodes = {n for e in final_edges for n in e}

    sizes = json.load(open(p('results', 'circuit_sizes.json')))
    ckpts = torch.load(os.path.join(d, 'model_checkpoints.pt'), map_location='cpu')
    out_dir = p('figures', 'pruning')
    for epoch in CHECK_EPOCHS:
        r = next(x for x in sizes if x['seed'] == SEED and x['epoch'] == epoch and x['method'] == m)
        model = S.model(ckpts[epoch // 100 - 1])
        G = scored_graph(S, model, f'seed{SEED}_epoch{epoch}', [m])
        C = OrderedCircuit(model, G, r['K'], m, greedy_order(G, m))
        (loss, _), _ = S.circuit_losses(C, S.n_reach)
        assert C.number_of_edges() == r['edges'] and abs(loss - r['circuit_loss']) < 1e-6, (epoch, C.number_of_edges(), loss, r)
        for e in C.edges:  # the checkpoint's weights (OrderedCircuit keeps G's edge attributes)
            C.edges[e]['weight'] = float(G.edges[e]['weight'])
        draw(C, final_nodes, final_edges, vmax, os.path.join(out_dir, f'bellman_ford_circuit_epoch_{epoch}_seed_{SEED}_{m}'))
        draw(C, final_nodes, final_edges, vmax, os.path.join(out_dir, f'poster_bellman_ford_circuit_epoch_{epoch}_seed_{SEED}_{m}'),
             poster=True)
        shared = len({(rename(u), rename(v)) for u, v in C.edges} & final_edges)
        print(f'epoch {epoch}: fixed {m} K = {r["K"]}, {C.number_of_edges()} edges, {C.number_of_nodes()} nodes, circuit loss '
              f'{loss:.4f} (model {r["model_loss"]:.4f}); {shared}/{len(final_edges)} final-circuit edges', flush=True)


if __name__ == '__main__':
    main()
