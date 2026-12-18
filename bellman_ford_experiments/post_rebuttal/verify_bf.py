'''
Checks of the scores and the circuit shortcut on the Bellman-Ford model (seed 0, GPU if available).

  1. EAP == d/dt L at t=0 when a_j += t * w_ji * (z'_i - z_i)  (random edges, 3 test graphs)
  2. EAP-IG with steps=1 == EAP
  3. every graph edge gets a score for every method, and the cached scores (scored/) equal a fresh
     `calculate_scores` (EAP)
  4. greedy circuits: `Circuit(order=greedy_order(G, key), K=K)` == `Circuit(K=K, key=key)` == the circuit of a
     brute-force greedy (rescan all edges for the best one whose head is in the circuit), K = 10 and 50
'''
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_bf_checks import BF, METHODS, Setup, ordered_circuit, scored_graph  # noqa: E402
from bf_graph import build_bf_graph  # noqa: E402
from MINAR import Circuit, compute_eap_ig_scores, compute_eap_scores, greedy_order, sorted_edges_by_score  # noqa: E402
from MINAR.utils import _apply_model  # noqa: E402

ok = True


def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)


def brute_force_greedy(G, key, K):
    '''The greedy circuit algorithm by rescanning: K times, add the highest-scoring edge not yet taken whose head
    is in the circuit (initially the outputs G.layers[-1]).'''
    ranked = [e for e, _ in sorted_edges_by_score(G, key)]
    nodes, taken = set(G.layers[-1]), []
    while len(taken) < K:
        e = next((e for e in ranked if e[1] in nodes and e not in taken), None)
        if e is None:
            break
        taken.append(e)
        nodes.add(e[0])
    return taken


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
S = Setup(device)
model = S.model(torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', 'seed_0', 'model_final.pt'),
                           map_location=device))
mods = build_bf_graph(model).modules

# 1. EAP identity
g = torch.Generator().manual_seed(0)
worst = 0.0
for d, dc in list(zip(S.test, S.corr))[:3]:
    eap = compute_eap_scores(model, d, dc, S.mse, modules=mods)
    with torch.no_grad():
        zin, zc = {}, {}
        hs = [m.register_forward_hook(lambda mod, i, o, n=n: zc.__setitem__(n, i[0].detach())) for n, m in mods.items()]
        out_corr = _apply_model(model, dc)
        for h in hs:
            h.remove()
        hs = [m.register_forward_hook(lambda mod, i, o, n=n: zin.__setitem__(n, i[0].detach())) for n, m in mods.items()]
        _apply_model(model, d)
        for h in hs:
            h.remove()
    for n, m in mods.items():
        for _ in range(5):
            i = int(torch.randint(m.weight.shape[1], (1,), generator=g))
            j = int(torch.randint(m.weight.shape[0], (1,), generator=g))
            t = torch.zeros((), device=device, requires_grad=True)
            delta = m.weight[j, i].detach() * (zc[n][:, i] - zin[n][:, i])

            def hook(mod, inp, out, j=j, delta=delta, t=t):
                out = out.clone()
                out[:, j] = out[:, j] + t * delta
                return out
            h = m.register_forward_hook(hook)
            L = S.mse(out_corr, _apply_model(model, d))
            h.remove()
            (dt,) = torch.autograd.grad(L, t)
            ref, val = float(dt), float(eap[n][i, j])
            worst = max(worst, abs(val - ref) / max(abs(ref), 1e-8) if abs(ref) > 1e-10 else abs(val))
check(f'EAP == d/dt L (worst relative error {worst:.2e})', worst < 1e-4)

# 2. IG(steps=1) == EAP
d, dc = S.test[5], S.corr[5]
a = compute_eap_scores(model, d, dc, S.mse, modules=mods)
b = compute_eap_ig_scores(model, d, dc, S.mse, modules=mods, steps=1)
check('EAP-IG(steps=1) == EAP', all(torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5) for n in a))

# 3. scores
G = scored_graph(S, model, 'final_seed0', METHODS)
for key in METHODS:
    check(f'every edge scored for {key}', all(key in G.edges[e] for e in G.edges))
Gf = build_bf_graph(model)
Gf.calculate_scores(S.test, S.corr, S.mse, which='EAP', key='EAP')
worst = max(abs(G.edges[e]['EAP'] - Gf.edges[e]['EAP']) / max(abs(Gf.edges[e]['EAP']), 1e-12) for e in G.edges
            if abs(Gf.edges[e]['EAP']) > 1e-9)
check(f'cached EAP scores == fresh calculate_scores (worst relative difference {worst:.2e})', worst < 1e-4)

# 4. greedy circuits
for key in METHODS:
    order = greedy_order(G, key)
    for K in [10, 50]:
        c1, c2 = Circuit(model, G, K=K, key=key), ordered_circuit(model, G, K, order)
        c3 = Circuit(model, G, edges=brute_force_greedy(G, key, K))
        check(f'Circuit(order=) == Circuit(K=) == brute-force greedy ({key}, K={K}, {c1.number_of_edges()} edges)',
              set(c1.edges) == set(c2.edges) == set(c3.edges) and set(c1.nodes) == set(c2.nodes) == set(c3.nodes))

print('VERIFY', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)
