'''
Checks of the scores and circuits on the parallel Bellman-Ford + BFS model (seed 0, GPU if available).

  1. EAP == d/dt L at t=0 when a_j += t * w_ji * (z'_i - z_i), with the two-output joint loss
  2. EAP-IG with steps=1 == EAP
  3. the per-output losses decompose the joint loss: signed EAP(joint) == EAP(SP part) + 25 EAP(BFS part)
  4. every graph edge gets a score for every method (joint loss and per output)
  5. greedy circuits: `Circuit(order=greedy_order(G, key), K=K)` == `Circuit(K=K, key=key)` == the circuit of a
     brute-force greedy (rescan all edges for the best one whose head is in the circuit), K = 11 and 50; and the
     per-output order `greedy_order(G, key, roots=[output])` == the brute-force greedy grown from that output alone
'''
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import BF, ParallelSetup, build_parallel_graph, scored_graph  # noqa: E402
from per_output import LOSSES, METHODS, OUTPUTS, edge_circuit, greedy_from, key_of, per_output_graph  # noqa: E402
from MINAR import Circuit, compute_eap_ig_scores, compute_eap_scores, greedy_order, sorted_edges_by_score  # noqa: E402
from MINAR.utils import _apply_model  # noqa: E402

ok = True


def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)


def brute_force_greedy(G, key, K=None, roots=None):
    '''The greedy circuit algorithm by rescanning: add the highest-scoring edge not yet taken whose head is in the
    circuit (initially `roots`, default the outputs G.layers[-1]), K times (default: until none is left).'''
    ranked = [e for e, _ in sorted_edges_by_score(G, key)]
    nodes, taken, seen = set(G.layers[-1] if roots is None else roots), [], set()
    while K is None or len(taken) < K:
        e = next((e for e in ranked if e[1] in nodes and e not in seen), None)
        if e is None:
            break
        taken.append(e)
        seen.add(e)
        nodes.add(e[0])
    return taken


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
S = ParallelSetup(device)
model = ParallelSetup.model(torch.load(os.path.join(BF, 'model_progress', 'parallel', 'seed_0', 'model_final.pt'),
                                       map_location=device), device)
mods = build_parallel_graph(model).modules

# 1. EAP identity
g = torch.Generator().manual_seed(0)
worst = 0.0
for d, dc in list(zip(S.test, S.corr))[:3]:
    eap = compute_eap_scores(model, d, dc, S.joint, modules=mods)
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
check(f'EAP == d/dt L, joint loss (worst relative error {worst:.2e})', worst < 1e-4)

# 2. IG(steps=1) == EAP
d, dc = S.test[5], S.corr[5]
a = compute_eap_scores(model, d, dc, S.joint, modules=mods)
b = compute_eap_ig_scores(model, d, dc, S.joint, modules=mods, steps=1)
check('EAP-IG(steps=1) == EAP', all(torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5) for n in a))

# 3. joint = SP part + 25 BFS part (EAP is linear in the loss)
parts = {o: compute_eap_scores(model, d, dc, loss, modules=mods) for o, loss in LOSSES.items()}
check('EAP(joint) == EAP(SP) + 25 EAP(BFS)',
      all(torch.allclose(a[n], parts['sp'][n] + 25 * parts['bfs'][n], atol=1e-6, rtol=1e-4) for n in a))

# 4. scores
G = scored_graph(S, model, os.path.join(HERE, 'scored', 'final_seed0.pt'), METHODS)
for key in METHODS:
    check(f'every edge scored for {key} (joint loss)', all(key in G.edges[e] for e in G.edges))
Gp = per_output_graph(S, model, os.path.join(HERE, 'scored', 'per_output_seed0.pt'), METHODS)
for k in dict.fromkeys(key_of(m, o) for m in METHODS for o in OUTPUTS):  # 'weight' is shared by both outputs
    check(f'every edge scored for {k}', all(k in Gp.edges[e] for e in Gp.edges))

# 5. greedy circuits
for key in METHODS:
    order = greedy_order(G, key)
    for K in [11, 50]:
        c1, c2 = Circuit(model, G, K=K, key=key), Circuit(model, G, K=K, order=order)
        c3 = edge_circuit(model, G, brute_force_greedy(G, key, K))
        check(f'Circuit(order=) == Circuit(K=) == brute-force greedy ({key}, K={K}, {c1.number_of_edges()} edges)',
              set(c1.edges) == set(c2.edges) == set(c3.edges) and set(c1.nodes) == set(c2.nodes) == set(c3.nodes))
for m in METHODS:
    for o, root in OUTPUTS.items():
        order = greedy_from(Gp, key_of(m, o), root)
        ref = brute_force_greedy(Gp, key_of(m, o), K=100, roots=[root])
        check(f'per-output greedy order from {o} output == brute force ({key_of(m, o)}, first {len(ref)} edges)',
              order[:len(ref)] == ref)

print('VERIFY', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)
