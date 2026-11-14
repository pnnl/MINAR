'''
Checks for the Bellman-Ford textbook scores and circuit shortcut (GPU if available).

  1. textbook EAP == d/dt L at t=0 when a_j += t * w_ji * (z'_i - z_i)  (random edges, 3 test graphs)
  2. textbook EAP-IG with steps=1 == textbook EAP
  3. OrderedCircuit (heap-greedy order, first K edges) == MINAR Circuit at K = 10 and 50
  4. library parity with the saved notebook outputs: published K=10 EAP-IG circuit losses per seed
     (bellman_ford_seeds.ipynb) and circuit_sizes.ipynb rows
  5. every graph edge gets a score for every method
'''
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_bf_checks import (BF, OrderedCircuit, Setup, find_sufficient_K, greedy_order, scored_graph)  # noqa: E402
from TextbookScores import build_bf_graph, compute_eap_ig_scores, compute_eap_scores  # noqa: E402
from MINAR.ComputationGraph import Circuit  # noqa: E402
from MINAR.utils import _apply_model  # noqa: E402

ok = True


def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
S = Setup(device)
ckpt = lambda s: torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{s}', 'model_final.pt'),  # noqa: E731
                            map_location=device)
model = S.model(ckpt(0))
G = build_bf_graph(model)
mods = G.modules

# 1. EAP identity
g = torch.Generator().manual_seed(0)
worst = 0.0
for d, dc in list(zip(S.test, S.corr))[:3]:
    eap = compute_eap_scores(model, d, dc, S.mse, mods)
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
check(f'textbook EAP == d/dt L (worst relative error {worst:.2e})', worst < 1e-4)

# 2. IG(steps=1) == EAP
d, dc = S.test[5], S.corr[5]
a, b = compute_eap_scores(model, d, dc, S.mse, mods), compute_eap_ig_scores(model, d, dc, S.mse, mods, steps=1)
check('EAP-IG(steps=1) == EAP', all(torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5) for n in a))

# 3 + 4 + 5 on the cached / computed scores
G = scored_graph(S, model, 'final_seed0', ['EAP-IG-lib', 'EAP', 'EAP-IG'])
for key in ['EAP-IG-lib', 'EAP-IG']:
    order = greedy_order(G, key)
    for K in [10, 50]:
        c1, c2 = Circuit(model, G, K=K, key=key), OrderedCircuit(model, G, K, key, order)
        check(f'OrderedCircuit == MINAR Circuit ({key}, K={K}, {c1.number_of_edges()} edges)',
              set(c1.edges) == set(c2.edges) and set(c1.nodes) == set(c2.nodes))
for key in ['EAP-IG-lib', 'EAP', 'EAP-IG']:
    check(f'every edge scored for {key}', all(key in G.edges[e] for e in G.edges))
# with |.| taken after summing over graphs (the default), textbook weight_grad is MINAR's weight_grad
Gw = scored_graph(S, model, 'final_seed0', ['weight_grad', 'weight_grad-lib'])
check('weight_grad == weight_grad-lib (abs after summing)',
      all(abs(Gw.edges[e]['weight_grad'] - Gw.edges[e]['weight_grad-lib']) <= 1e-6 * max(abs(Gw.edges[e]['weight_grad-lib']), 1e-12)
          for e in Gw.edges))

published = {0: (0.0545, 21870.6836), 1: (0.0543, 698918.0), 2: (0.0540, 35846.6523), 3: (0.0543, 71579.8516),
             4: (0.0542, 21196.0332)}
for s, (cl_ref, al_ref) in published.items():
    m = S.model(ckpt(s))
    Gs = scored_graph(S, m, f'final_seed{s}', ['EAP-IG-lib'])
    C = OrderedCircuit(m, Gs, 10, 'EAP-IG-lib', greedy_order(Gs, 'EAP-IG-lib'))
    (cl, _), (al, _) = S.circuit_losses(C, S.n_reach)
    check(f'seed {s} published circuit: {C.number_of_edges()} edges, loss {cl:.4f} (notebook {cl_ref}), '
          f'ablated {al:.6g} (notebook {al_ref})', C.number_of_edges() == 10 and abs(cl - cl_ref) < 1e-3
          and abs(al - al_ref) / al_ref < 1e-2)

# circuit_sizes.ipynb's saved output was produced with MINAR's normalization before commit 72d21b1 (each graph's
# score / its node count, averaged over graphs): the '-graphnorm' keys. With the current normalization (sum / total
# nodes) seed 3 weight_grad epoch 1000 gives K 75 instead of 70 (same 70-edge circuit), and seed 4 epoch 1000 K 91.
sizes = [(4, 'EAP-IG-lib-graphnorm', 3000, 10, 10, 0.0547), (4, 'weight_grad-lib-graphnorm', 3000, 12, 12, 0.0591),
         (3, 'EAP-IG-lib-graphnorm', 2000, 23, 23, 0.0544), (3, 'weight_grad-lib-graphnorm', 1000, 70, 70, 0.0831),
         (4, 'weight_grad-lib-graphnorm', 1000, 84, 84, 0.0587), (4, 'EAP-IG-lib-graphnorm', 2000, 79, 48, 0.0548)]
for s, key, epoch, K_ref, E_ref, L_ref in sizes:
    ck = torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{s}', 'model_checkpoints.pt'),
                    map_location=device)
    m = S.model(ck[epoch // 100 - 1])
    Gs = scored_graph(S, m, f'seed{s}_epoch{epoch}', [key])
    K, E, L, _ = find_sufficient_K(S, m, Gs, key, greedy_order(Gs, key))
    check(f'circuit_sizes seed {s} {key} epoch {epoch}: K {K} (notebook {K_ref}), edges {E} ({E_ref}), '
          f'loss {L:.4f} ({L_ref})', K == K_ref and E == E_ref and abs(L - L_ref) < 1e-3)

print('VERIFY', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)
