'''
Checks for the textbook scores on the parallel Bellman-Ford + BFS model (GPU if available).

  1. textbook EAP == d/dt L at t=0 when a_j += t * w_ji * (z'_i - z_i), with the two-output joint loss
  2. textbook EAP-IG with steps=1 == textbook EAP
  3. every graph edge gets a score for every method
  4. OrderedCircuit (heap-greedy order, first K edges) == MINAR Circuit at K = 11 and 50
  5. library parity: the published K=11 EAP-IG circuits reproduce parallel_seeds.ipynb's saved table
'''
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import (BF, OrderedCircuit, ParallelSetup, build_parallel_graph, greedy_order,  # noqa: E402
                            scored_graph)
from TextbookScores import compute_eap_ig_scores, compute_eap_scores  # noqa: E402
from MINAR.ComputationGraph import Circuit  # noqa: E402
from MINAR.utils import _apply_model  # noqa: E402

ok = True


def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
S = ParallelSetup(device)
ckpt = lambda s: torch.load(os.path.join(BF, 'model_progress', 'parallel', f'seed_{s}', 'model_final.pt'),  # noqa: E731
                            map_location=device)
cache = lambda s: os.path.join(HERE, 'scored', f'final_seed{s}.pt')  # noqa: E731
model = S.model(ckpt(0), device)
mods = build_parallel_graph(model).modules

# 1. EAP identity
g = torch.Generator().manual_seed(0)
worst = 0.0
for d, dc in list(zip(S.test, S.corr))[:3]:
    eap = compute_eap_scores(model, d, dc, S.joint, mods)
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
            L = S.joint(out_corr, _apply_model(model, d))
            h.remove()
            (dt,) = torch.autograd.grad(L, t)
            ref, val = float(dt), float(eap[n][i, j])
            worst = max(worst, abs(val - ref) / max(abs(ref), 1e-8) if abs(ref) > 1e-10 else abs(val))
check(f'textbook EAP == d/dt L, joint loss (worst relative error {worst:.2e})', worst < 1e-4)

# 2. IG(steps=1) == EAP
d, dc = S.test[5], S.corr[5]
a, b = compute_eap_scores(model, d, dc, S.joint, mods), compute_eap_ig_scores(model, d, dc, S.joint, mods, steps=1)
check('EAP-IG(steps=1) == EAP', all(torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5) for n in a))

# 3 + 4
G = scored_graph(S, model, cache(0), ['EAP-IG-lib', 'EAP', 'EAP-IG'])
for key in ['EAP-IG-lib', 'EAP', 'EAP-IG']:
    check(f'every edge scored for {key}', all(key in G.edges[e] for e in G.edges))
for key in ['EAP-IG-lib', 'EAP-IG']:
    order = greedy_order(G, key)
    for K in [11, 50]:
        c1, c2 = Circuit(model, G, K=K, key=key), OrderedCircuit(model, G, K, key, order)
        check(f'OrderedCircuit == MINAR Circuit ({key}, K={K}, {c1.number_of_edges()} edges)',
              set(c1.edges) == set(c2.edges) and set(c1.nodes) == set(c2.nodes))

# 5. parallel_seeds.ipynb saved output: (model loss, circuit loss, ablated loss, model acc, circuit acc, ablated acc)
published = {0: (0.0519, 0.0499, 58038.1680, 1.0, 0.9831, 0.8161), 1: (0.0604, 0.0533, 36308.5703, 1.0, 0.9832, 0.8161),
             2: (0.0519, 0.0507, 8855.6826, 1.0, 0.9831, 0.8161), 3: (0.0499, 0.0508, 18173.6738, 1.0, 0.9831, 0.8161),
             4: (0.0602, 0.0542, 25983.5723, 1.0, 0.9832, 0.8161)}
for s, (ml_r, cl_r, al_r, ma_r, ca_r, aa_r) in published.items():
    m = S.model(ckpt(s), device)
    Gs = scored_graph(S, m, cache(s), ['EAP-IG-lib'])
    C = OrderedCircuit(m, Gs, 11, 'EAP-IG-lib', greedy_order(Gs, 'EAP-IG-lib'))
    ml, ma = S.model_metrics(m)
    (cl, ca), (al, aa) = S.circuit_metrics(C)
    check(f'seed {s} published circuit: {C.number_of_edges()} edges; model {ml:.4f}/{ma:.4f}, circuit {cl:.4f}/{ca:.4f}, '
          f'ablated {al:.6g}/{aa:.4f} (notebook {ml_r}/{ma_r}, {cl_r}/{ca_r}, {al_r}/{aa_r})',
          abs(ml - ml_r) < 1e-3 and abs(cl - cl_r) < 1e-3 and abs(al - al_r) / al_r < 1e-2
          and abs(ma - ma_r) < 1e-3 and abs(ca - ca_r) < 1e-3 and abs(aa - aa_r) < 1e-3)

print('VERIFY', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)
