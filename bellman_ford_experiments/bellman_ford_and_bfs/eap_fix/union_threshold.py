'''
Closed form of the parallel model's union circuit, and the BFS threshold it implements (default: seed 0).

The union circuit (per_output.py, fixed EAP-IG) is one chain per layer, plus one extra layer-1 unit S that reads the
node's own layer-0 output:
    layer 0:  x_sp(u), w_uv -> A0 -> B0 --min_u--> U0 -> u1          (u1: the layer-0 output channel)
    layer 1:  u1(u), w_uv  -> A1 -> B1 --min_u--> H  (+ residual u1(v))
              u1(v)        -> S
    outputs:  y_SP = a H + c S + b_y,   z_BFS = p H + q S + b_z   (BFS logit; reachable <=> z_BFS > 0)
The circuit keeps all biases and zeroes every weight outside it (MINAR's Circuit.forward), so with every ReLU on
the path active (checked on the test set):
    u1(v)  = min_u (G0x x_sp(u) + G0w w_uv) + C0
    H(v)   = min_u (G1u u1(u) + G1w w_uv) + r_H u1(v) + C1
    S(v)   = s u1(v) + b_S
Eliminating H with the SP output gives the BFS logit in terms of the SP prediction and u1:
    z_BFS = rho y_SP + k u1 + z0,  rho = p / a,  k = (q - rho c) s,  z0 = b_z - rho b_y + (q - rho c) b_S
so (rho < 0) a node is predicted reachable iff  y_SP < T0 + T1 u1,  T0 = z0 / -rho,  T1 = k / -rho.
x_sp is 0 at the source and 100 elsewhere, and every node has a weight-0 self-loop, so u1 takes three values:
C0 at the source, G0w w_0v + C0 at the source's neighbours, and 100 G0x + C0 elsewhere.

The script reads the unit indices from the union circuit, the parameters from the model, and checks that
  - the piecewise (ReLU) closed form reproduces the circuit's u1, H, S, y_SP and z_BFS,
  - z_BFS = rho y_SP + k u1 + z0 holds for the circuit's own outputs, and the threshold rule gives the circuit's
    BFS predictions on every test node.

    python union_threshold.py [--seed 0] [--method EAP-IG]
Writes results/union_threshold_seed{s}.{json,md}.
'''
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import OUT_BFS, OUT_SP, ParallelSetup  # noqa: E402
from per_output import SetCircuit, load_models  # noqa: E402
from parallel_graph import build_parallel_graph  # noqa: E402


def p(*parts):
    return os.path.join(HERE, *parts)


def unit(name):
    return int(name.split('.')[-1])


def chain_units(edges):
    '''Unit indices of the chain, read from the circuit edges (asserts the structure in the module docstring).'''
    succ = {}
    for u, v in edges:
        succ.setdefault(u, set()).add(v)

    def one(prefix, src):
        s = [v for v in succ.get(src, ()) if v.startswith(prefix)]
        assert len(s) == 1, (src, prefix, s)
        return s[0]
    A0 = one('convs.0.agg_mlp.lins.0.', 'input.0')
    B0 = one('convs.0.agg_mlp.lins.1.', A0)
    U0 = one('convs.0.up_mlp.lins.0.', B0)
    O0 = one('convs.0.up_mlp.lins.1.', U0)
    A1 = one('convs.1.agg_mlp.lins.0.', O0)
    B1 = one('convs.1.agg_mlp.lins.1.', A1)
    H = one('convs.1.up_mlp.lins.0.', B1)
    S = [v for v in succ[O0] if v.startswith('convs.1.up_mlp.lins.0.') and v != H]
    assert len(S) == 1, S
    assert ('edge_attr', A0) in edges and ('edge_attr', A1) in edges
    assert {(H, OUT_SP), (H, OUT_BFS), (S[0], OUT_SP), (S[0], OUT_BFS)} <= set(edges)
    return {k: unit(v) for k, v in dict(A0=A0, B0=B0, U0=U0, O0=O0, A1=A1, B1=B1, H=H, S=S[0]).items()}, \
        (O0, H) in edges


def parameters(model, n, residual):
    '''The circuit's weights and biases. Layer-0 agg input = [x_sp, x_bfs, w]; layer-1 agg input = [8 channels, w];
    up_mlp input = [64 aggregated, own features].'''
    c0, c1 = model.convs[0], model.convs[1]
    W = lambda lin, i, j: float(lin.weight[i, j])  # noqa: E731
    B = lambda lin, i: float(lin.bias[i])  # noqa: E731
    a0, b0, u0, o0 = c0.agg_mlp.lins[0], c0.agg_mlp.lins[1], c0.up_mlp.lins[0], c0.up_mlp.lins[1]
    a1, b1, h1, out = c1.agg_mlp.lins[0], c1.agg_mlp.lins[1], c1.up_mlp.lins[0], c1.up_mlp.lins[1]
    hid = c1.agg_mlp.lins[1].weight.shape[0]
    return {
        'A0_x': W(a0, n['A0'], 0), 'A0_w': W(a0, n['A0'], 2), 'A0_b': B(a0, n['A0']),
        'B0_g': W(b0, n['B0'], n['A0']), 'B0_b': B(b0, n['B0']),
        'U0_g': W(u0, n['U0'], n['B0']), 'U0_b': B(u0, n['U0']),
        'O0_g': W(o0, n['O0'], n['U0']), 'O0_b': B(o0, n['O0']),
        'A1_u': W(a1, n['A1'], n['O0']), 'A1_w': W(a1, n['A1'], a1.weight.shape[1] - 1), 'A1_b': B(a1, n['A1']),
        'B1_g': W(b1, n['B1'], n['A1']), 'B1_b': B(b1, n['B1']),
        'H_g': W(h1, n['H'], n['B1']), 'H_r': W(h1, n['H'], hid + n['O0']) if residual else 0.0, 'H_b': B(h1, n['H']),
        'S_s': W(h1, n['S'], hid + n['O0']), 'S_b': B(h1, n['S']),
        'y_H': W(out, 0, n['H']), 'y_S': W(out, 0, n['S']), 'y_b': B(out, 0),
        'z_H': W(out, 1, n['H']), 'z_S': W(out, 1, n['S']), 'z_b': B(out, 1),
    }


def closed_form(P, x_sp, w, src, dst, N):
    '''Piecewise closed form with every ReLU kept; returns u1, H, S, y, z per node.'''
    relu = torch.relu

    def minagg(msg):
        return torch.full((N,), float('inf'), dtype=msg.dtype).scatter_reduce(0, dst, msg, 'amin')
    m0 = minagg(relu(P['B0_g'] * relu(P['A0_x'] * x_sp[src] + P['A0_w'] * w + P['A0_b']) + P['B0_b']))
    u1 = relu(P['O0_g'] * relu(P['U0_g'] * m0 + P['U0_b']) + P['O0_b'])
    m1 = minagg(relu(P['B1_g'] * relu(P['A1_u'] * u1[src] + P['A1_w'] * w + P['A1_b']) + P['B1_b']))
    H = relu(P['H_g'] * m1 + P['H_r'] * u1 + P['H_b'])
    S = relu(P['S_s'] * u1 + P['S_b'])
    return u1, H, S, P['y_H'] * H + P['y_S'] * S + P['y_b'], P['z_H'] * H + P['z_S'] * S + P['z_b']


def derived(P):
    D = {}
    G0 = P['B0_g'] * P['U0_g'] * P['O0_g']
    D['G0x'], D['G0w'] = G0 * P['A0_x'], G0 * P['A0_w']
    D['C0'] = P['O0_g'] * (P['U0_g'] * (P['B0_g'] * P['A0_b'] + P['B0_b']) + P['U0_b']) + P['O0_b']
    G1 = P['B1_g'] * P['H_g']
    D['G1u'], D['G1w'] = G1 * P['A1_u'], G1 * P['A1_w']
    D['C1'] = P['H_g'] * (P['B1_g'] * P['A1_b'] + P['B1_b']) + P['H_b']
    D['rho'] = P['z_H'] / P['y_H']
    D['k'] = (P['z_S'] - D['rho'] * P['y_S']) * P['S_s']
    D['z0'] = P['z_b'] - D['rho'] * P['y_b'] + (P['z_S'] - D['rho'] * P['y_S']) * P['S_b']
    D['T0'], D['T1'] = D['z0'] / -D['rho'], D['k'] / -D['rho']
    D['y_per_d1'] = P['y_H'] * D['G1u'] * D['G0w']     # y_SP per unit of the neighbour's 1-step distance
    D['y_per_w'] = P['y_H'] * D['G1w']                 # y_SP per unit of the last edge weight
    return D


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', default='EAP-IG')
    args = ap.parse_args()
    S = ParallelSetup(torch.device('cpu'))
    model = load_models('parallel', [args.seed], 'cpu')[args.seed]
    row = next(x for x in json.load(open(p('results', 'per_output_circuits.json')))
               if x['seed'] == args.seed and x['method'] == args.method)
    edges = {tuple(e) for e in row['union_circuit_edges']}
    n, residual = chain_units(edges)
    P = parameters(model, n, residual)
    D = derived(P)
    assert D['rho'] < 0 and all(P[k] > 0 for k in ['B0_g', 'U0_g', 'O0_g', 'B1_g', 'H_g'])

    # circuit activations: u1 = ReLU(layer-0 output channel O0), H and S = ReLU(layer-1 up_mlp.lins.0)
    C = SetCircuit(model, build_parallel_graph(model), edges)
    acts = {}
    hs = [model.convs[0].register_forward_hook(lambda m, i, o: acts.__setitem__('u1', torch.relu(o[:, n['O0']]))),
          model.convs[1].up_mlp.lins[0].register_forward_hook(lambda m, i, o: acts.__setitem__('h', torch.relu(o)))]
    out = C.forward(S.batch)
    for h in hs:
        h.remove()
    b = S.batch
    src, dst = b.edge_index
    u1, H, Sv, y, z = closed_form(P, b.x[:, 0].double(), b.edge_attr[:, 0].double(), src, dst, b.num_nodes)
    circ = {'u1': acts['u1'], 'H': acts['h'][:, n['H']], 'S': acts['h'][:, n['S']], 'y_SP': out[:, 0], 'z_BFS': out[:, 1]}
    err = {k: float((v.double() - c.double()).abs().max())
           for k, v, c in [('u1', u1, circ['u1']), ('H', H, circ['H']), ('S', Sv, circ['S']),
                           ('y_SP', y, circ['y_SP']), ('z_BFS', z, circ['z_BFS'])]}
    z_lin = D['rho'] * circ['y_SP'].double() + D['k'] * circ['u1'].double() + D['z0']
    err['z_BFS = rho y_SP + k u1 + z0'] = float((z_lin - circ['z_BFS'].double()).abs().max())
    rule = circ['y_SP'].double() < D['T0'] + D['T1'] * circ['u1'].double()
    mismatch = int((rule != (circ['z_BFS'] > 0)).sum())
    for k, e in err.items():
        assert e < 1e-3, (k, e)
    assert mismatch == 0, mismatch

    # u1 by node type
    is_src = b.x[:, 0] == 0
    nbr = torch.zeros(b.num_nodes, dtype=torch.bool)
    nbr[dst[is_src[src] & (src != dst)]] = True
    nbr &= ~is_src
    groups = {'source': is_src, 'neighbour of the source': nbr, 'other nodes': ~is_src & ~nbr}
    u1_ranges = {g: (float(circ['u1'][m].min()), float(circ['u1'][m].max()), int(m.sum())) for g, m in groups.items()}
    pred = circ['z_BFS'] > 0
    acc = float((pred == b.reachable_bfs).float().mean())

    res = {'seed': args.seed, 'method': args.method, 'units': n, 'parameters': P, 'derived': D, 'max_abs_error': err,
           'threshold_rule_mismatches': mismatch, 'u1_by_node_type': u1_ranges, 'circuit_bfs_accuracy': acc}
    json.dump(res, open(p('results', f'union_threshold_seed{args.seed}.json'), 'w'), indent=1)
    f = lambda v: f'{v:.4f}'  # noqa: E731
    L = [f'# Union circuit closed form, seed {args.seed} ({args.method})', '',
         'Generated by `union_threshold.py`; see its docstring for the derivation.', '',
         '## Parameters', '', '| quantity | value |', '|---|---|'] + [f'| {k} | {f(v)} |' for k, v in P.items()] + [
         '', '## Closed form', '',
         f"- u1(v) = min_u ({f(D['G0x'])} x_sp(u) + {f(D['G0w'])} w_uv) + {f(D['C0'])}",
         f"- H(v) = min_u ({f(D['G1u'])} u1(u) + {f(D['G1w'])} w_uv) + {f(P['H_r'])} u1(v) + {f(D['C1'])}",
         f"- S(v) = {f(P['S_s'])} u1(v) + {f(P['S_b'])}",
         f"- y_SP = {f(P['y_H'])} H + {f(P['y_S'])} S + {f(P['y_b'])}: {f(D['y_per_d1'])} per unit of the neighbour's "
         f"1-step distance, {f(D['y_per_w'])} per unit of the last edge weight",
         f"- z_BFS = {f(P['z_H'])} H + {f(P['z_S'])} S + {f(P['z_b'])} = {f(D['rho'])} y_SP + {f(D['k'])} u1 + {f(D['z0'])}",
         f"- **reachable  <=>  y_SP < {f(D['T0'])} + {f(D['T1'])} u1**", '',
         '| node type | nodes | u1 range | threshold on y_SP |', '|---|---|---|---|']
    L += [f"| {g} | {cnt} | {f(lo)} - {f(hi)} | {f(D['T0'] + D['T1'] * lo)} - {f(D['T0'] + D['T1'] * hi)} |"
          for g, (lo, hi, cnt) in u1_ranges.items()]
    L += ['', '## Checks (test set)', '', '| quantity | max abs error vs circuit |', '|---|---|']
    L += [f'| {k} | {e:.1e} |' for k, e in err.items()]
    L += ['', f'Threshold rule vs circuit BFS prediction: {mismatch} mismatches. Circuit BFS accuracy {acc:.4f}.']
    L = [x.replace('+ -', '- ') for x in L]
    open(p('results', f'union_threshold_seed{args.seed}.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
