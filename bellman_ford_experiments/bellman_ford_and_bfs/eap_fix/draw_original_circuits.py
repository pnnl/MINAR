'''
Draw the per-output circuits of the original parallel models (model_progress/parallel, both sources node 0) found
with the fixed (textbook) EAP and EAP-IG scores: for every seed, the union of the SP circuit (grown from output_sp
with MSE scores) and the BFS circuit (grown from output_bfs with BCE scores), each at the smallest sufficient K
from results/per_output_circuits.json (per_output.py). Edge colour = weight (circuits_parallel.ipynb styling);
edge style = which per-output circuit the edge belongs to: solid both, dashed SP circuit only, dotted BFS circuit only.

    python draw_original_circuits.py
Writes figures/original_circuits/{method}_seed{s}.{png,pdf} and figures/original_circuits/overview.png.
'''
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import ParallelSetup  # noqa: E402
from per_output import OUTPUTS, METHODS, SetCircuit, greedy_from, key_of, load_models, per_output_graph  # noqa: E402
from run_parallel_checks import LABEL, draw_circuit  # noqa: E402

DRAW = ['EAP', 'EAP-IG']
STYLE = {'both': 'solid', 'sp': 'dashed', 'bfs': 'dotted'}


def main():
    torch.set_num_threads(4)
    S = ParallelSetup(torch.device('cpu'))
    rows = json.load(open(os.path.join(HERE, 'results', 'per_output_circuits.json')))
    seeds = sorted({x['seed'] for x in rows})
    models = load_models('parallel', seeds, 'cpu')
    out_dir = os.path.join(HERE, 'figures', 'original_circuits')
    os.makedirs(out_dir, exist_ok=True)
    unions = {}
    for s in seeds:
        G = per_output_graph(S, models[s], os.path.join(HERE, 'scored', f'per_output_seed{s}.pt'), METHODS)
        for m in DRAW:
            r = next(x for x in rows if x['seed'] == s and x['method'] == m)
            parts = {o: set(SetCircuit(models[s], G, greedy_from(G, key_of(m, o), root)[:r[f'{o}_circuit']['K']]).edges)
                     for o, root in OUTPUTS.items()}
            union = parts['sp'] | parts['bfs']
            C = SetCircuit(models[s], G, union)
            assert set(C.edges) == set(map(tuple, r['union_circuit_edges'])), (s, m)
            styles = {e: STYLE['both' if e in parts['sp'] and e in parts['bfs'] else 'sp' if e in parts['sp'] else 'bfs']
                      for e in C.edges}
            draw_circuit(C, os.path.join(out_dir, f'{m}_seed{s}'), styles=styles)
            unions[(s, m)] = union
            n = {k: sum(v == STYLE[k] for v in styles.values()) for k in STYLE}
            print(f"seed {s} {m}: {len(union)} edges (both {n['both']}, SP only {n['sp']}, BFS only {n['bfs']}); "
                  f"BFS circuit reads x_sp {r['bfs_circuit']['reads_x_sp']}, x_bfs {r['bfs_circuit']['reads_x_bfs']}",
                  flush=True)
        if unions[(s, 'EAP')] == unions[(s, 'EAP-IG')]:
            print(f'seed {s}: EAP and EAP-IG circuits are identical', flush=True)

    # one row per method whose circuits differ from the previous method's (fixed EAP and EAP-IG coincide here)
    show = [m for i, m in enumerate(DRAW) if i == 0 or any(unions[(s, m)] != unions[(s, DRAW[i - 1])] for s in seeds)]
    cols = 3
    panels = [(m, s) for m in show for s in seeds]
    nrow = -(-len(panels) // cols)
    fig, axes = plt.subplots(nrow, cols, figsize=(7 * cols, 8 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, (m, s) in zip(axes.flat, panels):
        ax.imshow(plt.imread(os.path.join(out_dir, f'{m}_seed{s}.png')))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'overview.png'), dpi=150, bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'overview.pdf'), bbox_inches='tight')

if __name__ == '__main__':
    main()
