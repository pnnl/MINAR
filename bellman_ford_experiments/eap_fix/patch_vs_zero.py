'''
Zero-weight ablation vs corrupted-activation patching for the Bellman-Ford greedy circuits (final models, seeds 0-4).

Zero ablation (MINAR Circuit.forward / ablate_circuit) multiplies each module's weight by the circuit mask M
(circuit mode) or 1 - M (ablate mode); biases are kept. Patching (as in salsa_clrs_eap_fix/patching.py) instead
lets the removed edges carry their message from a corrupted run of the unmodified model:

    module output = x (W*keep)^T + x' (W*(1-keep))^T + b,   keep = M (circuit) or 1 - M (ablate),

where x is the module input in the current (patched) run and x' the module input recorded on the corrupted batch.
This is the intervention EAP / EAP-IG estimate to first order. With x' = 0 it is zero ablation.

Corrupted runs:
  zero    x = 0 and edge weights = 0 (the corruption the scores were computed with, as in the notebooks)
  random  the same graphs with a new uniformly random source (x = 0 there, 100 elsewhere) and edge weights
          resampled from U[0, 10] (self-loops keep weight 0)

Circuits: the greedy circuits of run_bf_checks.py (OrderedCircuit, first K edges of each method's greedy order),
K = 1..30, methods weight, weight_grad, EAP, EAP-IG (fixed) and EAP-IG-lib (the published circuit at K = 10).
Loss = multiplicative test loss / reachable nodes (run_bf_checks.py part 1).

    python patch_vs_zero.py [--seeds 0 1 2 3 4] [--max-K 30]
Writes results/patch_vs_zero.json, results/patch_vs_zero.md and figures/patch_vs_zero_seed{s}.{png,pdf}.
'''
import argparse
import json
from contextlib import contextmanager

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_geometric as pyg  # noqa: E402

from run_bf_checks import BF, LABEL, STYLE, OrderedCircuit, Setup, greedy_order, p, scored_graph  # noqa: E402

import os  # noqa: E402

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'EAP-IG-lib']
INTERVENTIONS = ['zero_ablation', 'patch_zero', 'patch_random']
ILABEL = {'zero_ablation': 'zero ablation', 'patch_zero': 'patching (zero corr.)', 'patch_random': 'patching (random corr.)'}
ILS = {'zero_ablation': '-', 'patch_zero': '--', 'patch_random': ':'}
EPS = 1e-3


def circuit_masks(C):
    '''{module: (M_circuit, M_ablate)}: exactly the masks MINAR's Circuit._apply_masks multiplies the weights by in
    forward (default 0, has_edge) and ablate_circuit (default 1, 1 - has_edge).'''
    out = {}
    for name, module in C.G.modules.items():
        prefix = f'{name}.'
        nodes = sorted([v for v in C.G.nodes() if v.startswith(prefix)], key=lambda x: int(x.split('.')[-1]))
        inputs = {}
        for v in C.G.nodes():
            if v.startswith(prefix):
                for u in C.G.predecessors(v):
                    if not C.G[u][v].get('addition', False):
                        inputs[u] = None
        mc, ma = torch.zeros_like(module.weight), torch.ones_like(module.weight)
        for j, u in enumerate(inputs):
            for i, v in enumerate(nodes):
                h = float(C.has_edge(u, v))
                mc[i, j], ma[i, j] = h, 1.0 - h
        out[name] = (mc, ma)
    return out


@torch.no_grad()
def record_inputs(model, G, batch):
    '''{module: input} of the unmodified model on `batch` (each module is called once per forward).'''
    store = {n: [] for n in G.modules}
    hs = [m.register_forward_hook(lambda mod, inp, out, n=n: store[n].append(inp[0].detach().clone()))
          for n, m in G.modules.items()]
    try:
        model(batch.x, batch.edge_index, edge_attr=batch.edge_attr)
    finally:
        for h in hs:
            h.remove()
    for n, xs in store.items():
        assert len(xs) == 1, (n, len(xs))
    return {n: xs[0] for n, xs in store.items()}


@contextmanager
def patched(G, keep, corr_inputs):
    '''Replace every module's output by x (W*keep)^T + x' (W*(1-keep))^T + b.'''
    hs = []
    try:
        for name, module in G.modules.items():
            W = module.weight.detach()
            k = keep[name].to(W)
            Wk, Wp, xc = W * k, W * (1 - k), corr_inputs[name]

            def hook(mod, inp, out, Wk=Wk, Wp=Wp, xc=xc):
                new = F.linear(inp[0], Wk) + F.linear(xc, Wp)
                return new + mod.bias if mod.bias is not None else new
            hs.append(module.register_forward_hook(hook))
        yield
    finally:
        for h in hs:
            h.remove()


class PatchSetup(Setup):
    def __init__(self, device):
        super().__init__(device)
        self.corr_batch = {'zero': next(iter(pyg.loader.DataLoader(self.corr, batch_size=len(self.corr)))).to(device)}
        rnd = torch.load(os.path.join(BF, 'data', 'test_data.pt'), map_location=device, weights_only=False)
        g = torch.Generator().manual_seed(0)
        for d in rnd:
            src = int(torch.randint(d.num_nodes, (1,), generator=g))
            d.x = torch.full_like(d.x, 100.)
            d.x[src] = 0.
            w = torch.rand(d.edge_attr.shape, generator=g) * 10
            w[d.edge_index[0] == d.edge_index[1]] = 0.
            d.edge_attr = w.to(device)
        self.corr_batch['random'] = next(iter(pyg.loader.DataLoader(rnd, batch_size=len(rnd)))).to(device)

    def run(self, model):
        b = self.batch
        with torch.no_grad():
            return model(b.x, b.edge_index, edge_attr=b.edge_attr)

    def loss(self, out):
        return self.losses(out, self.n_reach)[0]

    def evaluate(self, model, G, masks, corr):
        '''{intervention: (circuit loss, ablated loss)} for circuit masks {module: (M_circuit, M_ablate)}.'''
        res = {}
        for name, mode in [('zero_ablation', None), ('patch_zero', 'zero'), ('patch_random', 'random')]:
            pair = []
            for idx in (0, 1):
                keep = {n: m[idx] for n, m in masks.items()}
                xc = corr[mode] if mode else {n: torch.zeros_like(x) for n, x in corr['zero'].items()}
                with patched(G, keep, xc):
                    pair.append(self.loss(self.run(model)))
            res[name] = tuple(pair)
        return res


def verify(S, model, G, corr, order):
    '''Patching identities on one model.'''
    def maxdiff(a, b):
        return float((a - b).abs().max())
    C = OrderedCircuit(model, G, 10, 'EAP-IG', order)
    masks = circuit_masks(C)
    zeros = {n: torch.zeros_like(x) for n, x in corr['zero'].items()}
    with torch.no_grad():
        ref_c, ref_a = C.forward(S.batch), C.ablate_circuit(S.batch)
        clean = S.run(model)
        corr_out = {k: model(b.x, b.edge_index, edge_attr=b.edge_attr) for k, b in S.corr_batch.items()}
    for idx, ref, what in [(0, ref_c, 'Circuit.forward'), (1, ref_a, 'Circuit.ablate_circuit')]:
        with patched(G, {n: m[idx] for n, m in masks.items()}, zeros):
            d = maxdiff(S.run(model), ref)
        print(f'  patching with x\' = 0 == {what}: max diff {d:.2e}')
        assert d < 1e-4, what
    ones = {n: torch.ones_like(m[0]) for n, m in masks.items()}
    nothing = {n: torch.zeros_like(m[0]) for n, m in masks.items()}
    with patched(G, ones, corr['random']):
        d = maxdiff(S.run(model), clean)
    print(f'  keep every edge == clean model: max diff {d:.2e}')
    assert d < 1e-4
    for k in corr:
        with patched(G, nothing, corr[k]):
            d = maxdiff(S.run(model), corr_out[k])
        print(f'  patch every edge ({k} corr.) == corrupted model: max diff {d:.2e}')
        assert d < 1e-3 * max(1., float(corr_out[k].abs().max()))
    print('  VERIFY PASSED', flush=True)


def first_sufficient(rows, key, target):
    for r in sorted(rows, key=lambda x: x['K']):
        if r[key] <= target + EPS:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--max-K', type=int, default=30)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    torch.set_num_threads(4)
    S = PatchSetup(torch.device(args.device))
    rows, floors = [], []
    for seed in args.seeds:
        sd = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_final.pt'),
                        map_location=S.device)
        model = S.model(sd)
        G = scored_graph(S, model, f'final_seed{seed}', METHODS)
        corr = {k: record_inputs(model, G, b) for k, b in S.corr_batch.items()}
        orders = {m: greedy_order(G, m) for m in METHODS}
        print(f'seed {seed}', flush=True)
        verify(S, model, G, corr, orders['EAP-IG'])
        model_loss = S.loss(S.run(model))
        with torch.no_grad():
            corr_loss = {k: S.loss(model(b.x, b.edge_index, edge_attr=b.edge_attr)) for k, b in S.corr_batch.items()}
        empty = {n: (torch.zeros_like(mod.weight), torch.ones_like(mod.weight)) for n, mod in G.modules.items()}
        fl = S.evaluate(model, G, empty, corr)  # empty circuit: circuit loss = floor, ablated loss = model loss
        floors.append({'seed': seed, 'model_loss': model_loss, 'corrupted_model_loss': corr_loss,
                       **{f'{i}_empty': fl[i][0] for i in INTERVENTIONS}})
        print(f'  model {model_loss:.4f}; empty circuit: ' + ', '.join(f'{i} {fl[i][0]:.4g}' for i in INTERVENTIONS)
              + '; corrupted model: ' + ', '.join(f'{k} {v:.4g}' for k, v in corr_loss.items()), flush=True)
        for m in METHODS:
            for K in range(1, args.max_K + 1):
                C = OrderedCircuit(model, G, K, m, orders[m])
                r = S.evaluate(model, G, circuit_masks(C), corr)
                rows.append({'seed': seed, 'method': m, 'K': K, 'edges': C.number_of_edges(), 'model_loss': model_loss,
                             **{f'{i}_circuit': r[i][0] for i in INTERVENTIONS},
                             **{f'{i}_ablated': r[i][1] for i in INTERVENTIONS}})
            r10 = next(x for x in rows if x['seed'] == seed and x['method'] == m and x['K'] == 10)
            print(f'  {m:11s} K=10 ({r10["edges"]} edges): circuit ' +
                  ' / '.join(f'{r10[i + "_circuit"]:.4f}' for i in INTERVENTIONS) + '; ablated ' +
                  ' / '.join(f'{r10[i + "_ablated"]:.4g}' for i in INTERVENTIONS), flush=True)
    json.dump({'floors': floors, 'rows': rows}, open(p('results', 'patch_vs_zero.json'), 'w'), indent=1)
    plot(rows, floors, args.seeds)
    summary(rows, floors, args.seeds)


def plot(rows, floors, seeds):
    plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'lines.linewidth': 2})
    for seed in seeds:
        fl = next(f for f in floors if f['seed'] == seed)
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
        for m in METHODS:
            r = sorted([x for x in rows if x['seed'] == seed and x['method'] == m], key=lambda x: x['K'])
            c, _, mk = STYLE[m]
            for i in INTERVENTIONS:
                ax[0].plot([x['edges'] for x in r], [x[f'{i}_circuit'] for x in r], color=c, ls=ILS[i], marker=mk, ms=3)
                ax[1].plot([x['edges'] for x in r], [x[f'{i}_ablated'] for x in r], color=c, ls=ILS[i], marker=mk, ms=3)
        ax[0].axhline(fl['model_loss'], color='k', lw=1)
        ax[1].axhline(fl['model_loss'], color='k', lw=1)
        for a, t in zip(ax, ['Circuit Test Loss', 'Ablated Test Loss']):
            a.set_yscale('log')
            a.set_xlabel('Edges')
            a.set_ylabel(t)
        handles = [plt.Line2D([], [], color=STYLE[m][0], marker=STYLE[m][2], label=LABEL[m]) for m in METHODS]
        handles += [plt.Line2D([], [], color='grey', ls=ILS[i], label=ILABEL[i]) for i in INTERVENTIONS]
        handles += [plt.Line2D([], [], color='k', lw=1, label='full model')]
        fig.legend(handles=handles, bbox_to_anchor=(.5, -.28), loc='lower center', ncol=5, frameon=False)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(p('figures', f'patch_vs_zero_seed{seed}.{ext}'), dpi=200, bbox_inches='tight')
        plt.close(fig)


def summary(rows, floors, seeds):
    L = ['# Zero ablation vs corrupted-activation patching (Bellman-Ford, final models)', '',
         'Generated by `patch_vs_zero.py`. Loss = multiplicative test loss / reachable nodes. Greedy circuits K = 1..30.',
         'Patching: removed edges carry their message from the corrupted run (zero: x = w = 0; random: new source, '
         'w ~ U[0, 10]).', '', '## Reference losses', '',
         '| seed | model | empty circuit: zero abl. | empty: patch (zero) | empty: patch (random) | corrupted model (zero) | corrupted model (random) |',
         '|---|---|---|---|---|---|---|']
    for f in floors:
        L.append(f"| {f['seed']} | {f['model_loss']:.4f} | {f['zero_ablation_empty']:.4g} | {f['patch_zero_empty']:.4g} | "
                 f"{f['patch_random_empty']:.4g} | {f['corrupted_model_loss']['zero']:.4g} | {f['corrupted_model_loss']['random']:.4g} |")
    L += ['', '## K = 10 (mean over seeds; ablated: median)', '',
          '| method | edges | circuit: zero abl. | circuit: patch (zero) | circuit: patch (random) | ablated: zero abl. | ablated: patch (zero) | ablated: patch (random) |',
          '|---|---|---|---|---|---|---|---|']
    for m in METHODS:
        r = [x for x in rows if x['method'] == m and x['K'] == 10]
        L.append(f"| {LABEL[m]} | {np.mean([x['edges'] for x in r]):.1f} | " +
                 ' | '.join(f"{np.mean([x[i + '_circuit'] for x in r]):.4f}" for i in INTERVENTIONS) + ' | ' +
                 ' | '.join(f"{np.median([x[i + '_ablated'] for x in r]):.4g}" for i in INTERVENTIONS) + ' |')
    L += ['', f'## Smallest sufficient circuit (circuit loss within {EPS} of the model), edges per seed', '',
          '| method | ' + ' | '.join(ILABEL[i] for i in INTERVENTIONS) + ' |', '|---|---|---|---|']
    for m in METHODS:
        cells = []
        for i in INTERVENTIONS:
            e = []
            for s in seeds:
                rs = [x for x in rows if x['method'] == m and x['seed'] == s]
                hit = first_sufficient(rs, f'{i}_circuit', rs[0]['model_loss'])
                e.append(str(hit['edges']) if hit else '>' + str(max(x['edges'] for x in rs)))
            cells.append(', '.join(e))
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    open(p('results', 'patch_vs_zero.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
