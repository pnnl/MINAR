'''
circuits_parallel.ipynb cells 7-8 (the "grokking" training-curve figure) with the fixed-score circuit.

The circuit is the union of the per-output circuits of the final model found with the textbook (fixed) EAP-IG
scores (per_output.py: SP circuit grown from output_sp with MSE scores, BFS circuit from output_bfs with BCE scores,
each at its smallest sufficient K; fixed EAP gives the same circuits). As in the notebook, this fixed edge set is
evaluated at every saved checkpoint (every 100 epochs) with that checkpoint's weights, on the original test set.

Plotted quantities, as in the notebook except where noted:
    Test Loss (Mult.)       saved test_losses (multiplicative loss / SP-reachable test nodes)
    Train Loss (MSE)        saved mse_losses; the notebook labelled this curve "Test Loss (MSE)", but train_gnn_parallel
                            saves the training MSE under that name
    L1 Regularizer          eta * saved l1_regs, eta = 1e-3 (the training value; the notebook plotted it with 3e-4)
    Test BFS Accuracy       saved test_accs
    Circuit Loss (Mult.), Circuit Loss (MSE), Circuit Accuracy   the circuit on the test set, normalised as in the notebook
    Circuit L1 Regularizer  eta * sum |w| over the circuit's edges (the notebook summed the signed weights)

    python training_curves.py [--seeds 0 1 2 3 4] [--method EAP-IG]
Writes figures/training_curves/parallel_circuit_grokking_seed_{s}.{pdf,png} and results/training_curves_seed_{s}.json.
'''
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import BF, ParallelSetup, build_parallel_graph  # noqa: E402
from per_output import SetCircuit, load_models  # noqa: E402
from run_parallel_checks import LABEL  # noqa: E402

ETA = 1e-3


def curves(S, model, edges, checkpoints):
    b = S.batch
    reach = b.reachable_sp if hasattr(b, 'reachable_sp') else b.reachable
    n_reach = int(reach.sum())
    mse = torch.nn.MSELoss()
    C = SetCircuit(model, build_parallel_graph(model), edges)
    out = {'circuit_loss': [], 'circuit_mse': [], 'circuit_acc': [], 'circuit_l1': []}
    m = ParallelSetup.model(checkpoints[0], 'cpu')
    for ck in checkpoints:
        m.load_state_dict(ck)
        C.model_state_dict = ck
        with torch.no_grad():
            o = C.forward(b)
        loss, acc = S.metrics(o)
        Gk = build_parallel_graph(m)
        out['circuit_loss'].append(loss)
        out['circuit_mse'].append(float(mse(o[:, 0][reach].flatten(), b.y[reach])) / n_reach)
        out['circuit_acc'].append(acc)
        out['circuit_l1'].append(float(sum(abs(float(Gk.edges[e]['weight'])) for e in C.edges)))
    return out


def plot(seed, method, n_edges, hist, c, path):
    plt.rcParams.update({'font.size': 15, 'font.family': 'serif', 'lines.linewidth': 2})
    epochs, num_ticks = len(hist['test_losses']), 5
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot(hist['test_losses'][0:epochs:100], label='Test Loss (Mult.)', color='tab:orange', ls='dashed')
    ax.plot((ETA * hist['l1_regs'])[0:epochs:100], label='L1 Regularizer', color='tab:green', ls='dotted')
    ax3 = ax.twinx()
    ax3.plot(hist['test_accs'][0:epochs:100], label='Test BFS Accuracy', color='tab:purple', ls='dashdot')
    ax2 = ax.twiny()
    ax2.plot(c['circuit_loss'], color='tab:cyan', label='Circuit Loss (Mult.)', ls='dashed')
    ax2.plot([ETA * x for x in c['circuit_l1']], color='tab:brown', label='Circuit L1 Regularizer', ls='dotted')
    ax4 = ax3.twiny()
    ax4.plot(c['circuit_acc'], color='tab:pink', label='Circuit Accuracy', ls='dashdot')
    for a in (ax2, ax3, ax4):
        a.set_xticks([])
    n = len(c['circuit_loss'])
    for a in (ax, ax2, ax4):
        a.set_xlim(-n * 0.05, n * 1.05)
    ax.set_xticks(range(0, n + 1, n // num_ticks))
    ax.set_xticklabels(range(0, epochs + 1, epochs // num_ticks))
    ax.set_xlabel('Epochs')
    ax.set_yscale('log')
    ax.set_ylabel('Loss')
    ax3.set_ylabel('Accuracy')
    fig.legend(bbox_to_anchor=(1.4, .97), loc='upper right')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path + '.pdf', bbox_inches='tight')
    plt.savefig(path + '.png', bbox_inches='tight', dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--method', default='EAP-IG')
    args = ap.parse_args()
    torch.set_num_threads(4)
    S = ParallelSetup(torch.device('cpu'))
    rows = json.load(open(os.path.join(HERE, 'results', 'per_output_circuits.json')))
    models = load_models('parallel', args.seeds, 'cpu')
    for s in args.seeds:
        r = next(x for x in rows if x['seed'] == s and x['method'] == args.method)
        edges = [tuple(e) for e in r['union_circuit_edges']]
        d = os.path.join(BF, 'model_progress', 'parallel', f'seed_{s}')
        hist = {k: torch.load(os.path.join(d, f'{k}.pt')).detach().cpu() for k in ['test_losses', 'mse_losses', 'l1_regs', 'test_accs']}
        ckpts = torch.load(os.path.join(d, 'model_checkpoints.pt'), map_location='cpu')
        c = curves(S, models[s], edges, ckpts)
        json.dump({'seed': s, 'method': args.method, 'edges': edges, **c},
                  open(os.path.join(HERE, 'results', f'training_curves_seed_{s}.json'), 'w'))
        plot(s, args.method, len(edges), hist, c, os.path.join(HERE, 'figures', 'training_curves', f'parallel_circuit_grokking_seed_{s}'))
        print(f"seed {s}: {len(edges)} edges; final checkpoint circuit loss {c['circuit_loss'][-1]:.4f}, acc "
              f"{c['circuit_acc'][-1]:.4f}; circuit acc stays >= 0.98 from epoch "
              f"{next(100 * i for i in range(len(c['circuit_acc'])) if min(c['circuit_acc'][i:]) >= 0.98)}", flush=True)


if __name__ == '__main__':
    main()
