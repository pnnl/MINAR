'''
Per-output circuits for the parallel Bellman-Ford + BFS model.

The joint loss (MSE on distances + 25 BCE) gives SP edges scores ~1000x larger than BFS edges, so one ranking
for both outputs buries the BFS edges. Here every score method is computed twice, once per output, with that
output's component of the joint loss (each a `loss(out_corr, out)` exactly as in JointLoss):
    sp:  MSE(out_corr[:, 0], out[:, 0])
    bfs: BCEWithLogits(out_corr[:, 1], sigmoid(out[:, 1]))
(`weight` has no loss: the same |weight| ranking is used for both.) For each output a greedy circuit is grown from
that output alone (the heap greedy of salsa_clrs_eap_fix, rooted at one output), and its smallest sufficient K is
found:
    SP circuit:  SP loss <= model + EPS_SP
    BFS circuit: BFS accuracy >= model - EPS_ACC
Every K up to SWEEP_K is tried; beyond it K = 40, 50, ..., MAX_K, then the K's of the first sufficient block in
order (`coarse_search`). The comparison circuit is the union of the two sufficient circuits, evaluated on both
outputs, with the shortcut indicators of parallel_graph and, for the BFS circuit on its own: does it read x_sp
(the shortcut) or x_bfs.

    python per_output.py [--seeds 0 1 2 3 4]        # Part A: original parallel models, original test set
`analyze_per_output` / `summary_lines` / `plot_sweeps` are reused by ../separate_sources/analyze_separate.py.
'''
import argparse
import heapq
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parallel_graph import (BF, INPUTS, OUT_BFS, OUT_SP, X_BFS, X_SP, OrderedCircuit, ParallelSetup,  # noqa: E402
                            build_parallel_graph, greedy_order, jaccard, scored_graph, shortcut_indicators)
from run_parallel_checks import LABEL, STYLE, draw_circuit  # noqa: E402
from MINAR.ComputationGraph import Circuit  # noqa: E402

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'EAP-lib', 'EAP-IG-lib']
OUTPUTS = {'sp': OUT_SP, 'bfs': OUT_BFS}
SWEEP_K, MAX_K, COARSE = 30, 100, 10
# Extended search (set EXTENDED = True; used for the dense separate-source models): beyond SWEEP_K, K grows
# geometrically by GROWTH up to the full greedy order (every edge reachable from the output), and the first block
# (lo, hi] whose end is sufficient is bisected, assuming sufficiency is monotone in K inside that block.
EXTENDED, GROWTH = False, 1.25
EPS_SP, EPS_ACC = 1e-3, 0.005
_mse, _bce = torch.nn.MSELoss(), torch.nn.BCEWithLogitsLoss()
LOSSES = {'sp': lambda a, b: _mse(a[:, 0], b[:, 0]),
          'bfs': lambda a, b: _bce(a[:, 1], b[:, 1].sigmoid())}


def p(*parts):
    return os.path.join(HERE, *parts)


def key_of(m, o):
    return 'weight' if m == 'weight' else f'{m}|{o}'


def per_output_graph(S, model, cache_path, methods):
    '''Parallel computation graph with every method's per-output scores (keys `{method}|{sp,bfs}`), cached.'''
    G = build_parallel_graph(model)
    cache = torch.load(cache_path, weights_only=False) if os.path.exists(cache_path) else {}
    for m in methods:
        if m == 'weight':
            continue
        for o, loss in LOSSES.items():
            k = key_of(m, o)
            if k not in cache:
                t = time.time()
                kwargs = {'steps': 20} if m.startswith('EAP-IG') else {}
                G.calculate_scores(S.test, S.corr, loss, which=m, key=k, **kwargs)
                cache[k] = {e: G.edges[e][k] for e in G.edges}
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                torch.save(cache, cache_path)
                print(f'  [{os.path.basename(cache_path)}] scored {k} in {time.time() - t:.1f}s', flush=True)
            for e, v in cache[k].items():
                G.edges[e][k] = v
    return G


def greedy_from(G, key, root):
    '''salsa_clrs_eap_fix greedy_edge_order grown from the single output `root`.'''
    sorted_edges = sorted(nx.get_edge_attributes(G, key).items(), key=lambda it: abs(it[1]), reverse=True)
    rank = {e: r for r, (e, _) in enumerate(sorted_edges)}
    nodes = {root}
    heap = [(rank[(u, root)], (u, root)) for u in G.predecessors(root)]
    heapq.heapify(heap)
    order = []
    while heap:
        _, (u, v) = heapq.heappop(heap)
        order.append((u, v))
        if u not in nodes:
            nodes.add(u)
            for w in G.predecessors(u):
                heapq.heappush(heap, (rank[(w, u)], (w, u)))
    return order


class SetCircuit(Circuit):
    '''MINAR Circuit (pruned, both outputs kept as outputs) on an explicit edge set.'''
    def __init__(self, model, G, edges):
        self._edges = set(map(tuple, edges))
        super().__init__(model, G, K=max(len(self._edges), 1), key='weight')

    def _build_circuit_greedy(self, K, sorted_edges):
        self.layers[-1] = list(set(self.G.layers[-1]))
        for u, _ in self._edges:
            layer = self.G.nodes[u]['layer']
            if u not in self.layers[layer]:
                self.layers[layer].append(u)
        return self._edges


def reads(C, out):
    anc = nx.ancestors(C, out) if out in C else set()
    return {'reads_x_sp': bool(anc & X_SP), 'reads_x_bfs': bool(anc & X_BFS)}


def search(S, model, G, order, o, model_sp, model_acc, tag):
    '''Sweep K = 1..SWEEP_K and find the smallest sufficient K for output o. Returns (sweep rows, sufficient row).'''
    def evaluate(K):
        C = SetCircuit(model, G, order[:K])
        with torch.no_grad():
            out = C.forward(S.batch)
        sp, acc = S.metrics(out)
        ok = sp <= model_sp + EPS_SP if o == 'sp' else acc >= model_acc - EPS_ACC
        return C, {**tag, 'output': o, 'K': K, 'edges': C.number_of_edges(), 'circuit_sp': sp, 'circuit_acc': acc,
                   'circuit_acc_disagree': S.disagree_acc(out), **reads(C, OUTPUTS[o])}, ok

    rows, suff = [], None
    for K in range(1, SWEEP_K + 1):
        C, row, ok = evaluate(K)
        rows.append(row)
        if suff is None and ok:
            suff = (row, set(C.edges))
    if EXTENDED:
        lo, n = SWEEP_K, len(order)
        while suff is None and lo < n:
            hi = min(max(lo + 1, int(lo * GROWTH)), n)
            C, row, ok = evaluate(hi)
            rows.append(row)
            if ok:
                a, b, best = lo, hi, (row, set(C.edges))
                while b - a > 1:
                    mid = (a + b) // 2
                    C2, row2, ok2 = evaluate(mid)
                    rows.append(row2)
                    if ok2:
                        b, best = mid, (row2, set(C2.edges))
                    else:
                        a = mid
                suff = ({**best[0], 'coarse_search': True}, best[1])
            lo = hi
        if suff is None:
            C, row, _ = evaluate(n)
            suff = ({**row, 'not_sufficient': True}, set(C.edges))
        return rows, suff
    lo = SWEEP_K
    while suff is None and lo < MAX_K:
        hi = min(lo + COARSE, MAX_K)
        C, row, ok = evaluate(hi)
        if ok:
            suff = (row, set(C.edges))
            for K in range(lo + 1, hi):
                C2, row2, ok2 = evaluate(K)
                if ok2:
                    suff = (row2, set(C2.edges))
                    break
            suff = ({**suff[0], 'coarse_search': True}, suff[1])
        lo = hi
    if suff is None:  # not sufficient up to MAX_K: keep the MAX_K circuit, flagged
        C, row, _ = evaluate(MAX_K)
        suff = ({**row, 'not_sufficient': True}, set(C.edges))
    return rows, suff


def analyze_per_output(S_eval, S_score, models_eval, models_score, cache_dir, methods=METHODS, reference=None,
                       partial=None):
    '''models_*: {seed: model} on the evaluation / scoring devices. reference(seed) -> edge set to compare the union
    with (or None). Rows are saved to `partial` after every seed; seeds already there are skipped.'''
    rows, sweep = [], []
    if partial and os.path.exists(partial):
        rows, sweep = json.load(open(partial)).values()
    done = {x['seed'] for x in rows}
    for seed in models_eval:
        if seed in done:
            print(f'seed {seed}: reusing {partial}', flush=True)
            continue
        cache = os.path.join(cache_dir, f'per_output_seed{seed}.pt')
        per_output_graph(S_score, models_score[seed], cache, methods)        # score on the scoring device
        model = models_eval[seed]
        G = per_output_graph(S_eval, model, cache, methods)                   # cached scores, evaluation graph
        model_sp, model_acc = S_eval.model_metrics(model)
        with torch.no_grad():
            model_dis = S_eval.disagree_acc(model(S_eval.batch.x, S_eval.batch.edge_index, edge_attr=S_eval.batch.edge_attr))
        ref = reference(seed) if reference else None
        for m in methods:
            parts = {}
            for o, root in OUTPUTS.items():
                r, (srow, sedges) = search(S_eval, model, G, greedy_from(G, key_of(m, o), root), o, model_sp,
                                           model_acc, {'seed': seed, 'method': m})
                sweep += r
                parts[o] = (srow, sedges)
            union = parts['sp'][1] | parts['bfs'][1]
            C = SetCircuit(model, G, union)
            with torch.no_grad():
                out, out_abl = C.forward(S_eval.batch), C.ablate_circuit(S_eval.batch)
            (sp, acc), (asp, aacc) = S_eval.metrics(out), S_eval.metrics(out_abl)
            hid = {o: {u for e in parts[o][1] for u in e} - INPUTS - set(OUTPUTS.values()) for o in OUTPUTS}
            row = {'seed': seed, 'method': m, 'model_sp': model_sp, 'model_acc': model_acc, 'model_acc_disagree': model_dis,
                   'sp_circuit': parts['sp'][0], 'bfs_circuit': parts['bfs'][0],
                   'hidden_sp': len(hid['sp']), 'hidden_bfs': len(hid['bfs']), 'hidden_shared': len(hid['sp'] & hid['bfs']),
                   'union_edges': C.number_of_edges(), 'union_sp': sp, 'union_acc': acc,
                   'union_acc_disagree': S_eval.disagree_acc(out), 'ablated_sp': asp, 'ablated_acc': aacc,
                   'union_sufficient': sp <= model_sp + EPS_SP and acc >= model_acc - EPS_ACC,
                   'union_indicators': shortcut_indicators(C),
                   'jaccard_reference': None if ref is None else jaccard(set(C.edges), ref),
                   'union_circuit_edges': sorted(map(list, C.edges))}
            rows.append(row)
            s, b = parts['sp'][0], parts['bfs'][0]
            print(f"seed {seed} {m:11s}: SP circuit K {s['K']} ({s['edges']} edges, SP {s['circuit_sp']:.4f} vs model {model_sp:.4f}"
                  f"{', NOT sufficient' if s.get('not_sufficient') else ''}); BFS circuit K {b['K']} ({b['edges']} edges, "
                  f"acc {b['circuit_acc']:.4f} vs {model_acc:.4f}{', NOT sufficient' if b.get('not_sufficient') else ''}, "
                  f"reads x_sp {b['reads_x_sp']}, x_bfs {b['reads_x_bfs']}); shared hidden {row['hidden_shared']}; union "
                  f"{row['union_edges']} edges, SP {sp:.4f}, acc {acc:.4f}, sufficient {row['union_sufficient']}"
                  + (f", J vs reference {row['jaccard_reference']:.2f}" if ref is not None else ''), flush=True)
        if partial:
            json.dump({'rows': rows, 'sweep': sweep}, open(partial, 'w'))
    return rows, sweep


def _k(c):
    return ('>' if c.get('not_sufficient') else '') + str(c['K']) + ('*' if c.get('coarse_search') else '') + f" ({c['edges']})"


def summary_lines(rows, methods=METHODS, reference_name=None):
    L = ['| method | SP circuit: K (edges) | BFS circuit: K (edges) | BFS circuit reads x_sp / x_bfs (seeds) | '
         'shared hidden nodes SP/BFS | union edges | union SP loss / model (mean) | union BFS acc / model (mean) | '
         'union sufficient (seeds) |' + (f' Jaccard union vs {reference_name} |' if reference_name else ''),
         '|---|---|---|---|---|---|---|---|---|' + ('---|' if reference_name else '')]
    for m in methods:
        r = [x for x in rows if x['method'] == m]
        n = len(r)
        L.append(f"| {LABEL[m]} | {', '.join(_k(x['sp_circuit']) for x in r)} | {', '.join(_k(x['bfs_circuit']) for x in r)} | "
                 f"{sum(x['bfs_circuit']['reads_x_sp'] for x in r)}/{n} / {sum(x['bfs_circuit']['reads_x_bfs'] for x in r)}/{n} | "
                 f"{', '.join(str(x['hidden_shared']) for x in r)} | {', '.join(str(x['union_edges']) for x in r)} | "
                 f"{np.mean([x['union_sp'] for x in r]):.4f} / {np.mean([x['model_sp'] for x in r]):.4f} | "
                 f"{np.mean([x['union_acc'] for x in r]):.4f} / {np.mean([x['model_acc'] for x in r]):.4f} | "
                 f"{sum(x['union_sufficient'] for x in r)}/{n} |"
                 + (f" {', '.join(f'{x['jaccard_reference']:.2f}' for x in r)} |" if reference_name else ''))
    if any(x['union_acc_disagree'] is not None for x in rows):
        L += ['', 'BFS accuracy on the test nodes where BFS reachability differs from the SP mask, per seed:', '',
              '| method | model | BFS circuit | union circuit |', '|---|---|---|---|']
        for m in methods:
            r = [x for x in rows if x['method'] == m]
            L.append(f"| {LABEL[m]} | {', '.join(f'{x['model_acc_disagree']:.3f}' for x in r) if 'model_acc_disagree' in r[0] else '-'} | "
                     f"{', '.join(f'{x['bfs_circuit']['circuit_acc_disagree']:.3f}' for x in r)} | "
                     f"{', '.join(f'{x['union_acc_disagree']:.3f}' for x in r)} |")
    return L


def plot_sweeps(sweep, seeds, out_prefix, title, methods=METHODS):
    plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'lines.linewidth': 2})
    for seed in seeds:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
        for m in methods:
            c, ls, mk = STYLE[m]
            for a, o, y in [(ax[0], 'sp', 'circuit_sp'), (ax[1], 'bfs', 'circuit_acc')]:
                r = sorted({x['K']: x for x in sweep if x['seed'] == seed and x['method'] == m and x['output'] == o
                            and (EXTENDED or x['K'] <= SWEEP_K)}.values(), key=lambda x: x['K'])
                a.plot([x['edges'] for x in r], [x[y] for x in r], color=c, ls=ls, marker=mk, ms=4,
                       label=LABEL[m] if o == 'sp' else None)
        ax[0].set_yscale('log')
        ax[0].set_ylabel('SP circuit: SP loss')
        ax[1].set_ylabel('BFS circuit: BFS accuracy')
        for a in ax:
            a.set_xlabel('Edges')
            if EXTENDED:
                a.set_xscale('symlog', linthresh=10)
        fig.legend(bbox_to_anchor=(.5, -.2), loc='lower center', ncol=6, frameon=False)
        ks = 'extended search' if EXTENDED else f'K = 1..{SWEEP_K}'
        fig.suptitle(f'{title}, seed {seed}: per-output circuits, {ks} (dashed: MINAR library scores)')
        fig.tight_layout()
        os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
        for ext in ['png', 'pdf']:
            fig.savefig(f'{out_prefix}_seed{seed}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)


def load_models(run, seeds, device, file='model_final.pt'):
    return {s: ParallelSetup.model(torch.load(os.path.join(BF, 'model_progress', run, f'seed_{s}', file),
                                              map_location=device), device) for s in seeds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--score-device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    torch.set_num_threads(4)
    cpu, dev = torch.device('cpu'), torch.device(args.score_device)
    S_eval, S_score = ParallelSetup(cpu), ParallelSetup(dev)
    models_eval, models_score = load_models('parallel', args.seeds, cpu), load_models('parallel', args.seeds, dev)

    def published(seed):  # the published circuit: joint-loss library EAP-IG, K = 11 (scores cached by verify_parallel)
        G = scored_graph(S_eval, models_eval[seed], p('scored', f'final_seed{seed}.pt'), ['EAP-IG-lib'])
        return set(OrderedCircuit(models_eval[seed], G, 11, 'EAP-IG-lib', greedy_order(G, 'EAP-IG-lib')).edges)

    os.makedirs(p('results'), exist_ok=True)
    rows, sweep = analyze_per_output(S_eval, S_score, models_eval, models_score, p('scored'), reference=published,
                                     partial=p('results', 'per_output_partial.json'))
    json.dump(rows, open(p('results', 'per_output_circuits.json'), 'w'), indent=1)
    json.dump(sweep, open(p('results', 'per_output_sweep.json'), 'w'), indent=1)
    plot_sweeps(sweep, args.seeds, p('figures', 'per_output_sweep'), 'Parallel BF + BFS')
    # the published circuit itself, for comparison
    pub = []
    for s in args.seeds:
        C = SetCircuit(models_eval[s], build_parallel_graph(models_eval[s]), published(s))
        (sp, acc), _ = S_eval.circuit_metrics(C)
        pub.append((s, C.number_of_edges(), sp, acc, shortcut_indicators(C)))
    if 0 in models_eval:
        G = per_output_graph(S_eval, models_eval[0], p('scored', 'per_output_seed0.pt'), METHODS)
        for m in ['weight', 'EAP', 'EAP-IG', 'EAP-IG-lib']:
            r = next(x for x in rows if x['seed'] == 0 and x['method'] == m)
            draw_circuit(SetCircuit(models_eval[0], G, r['union_circuit_edges']), p('figures', f'union_circuit_{m}_seed0'))
    L = ['# Parallel Bellman-Ford + BFS: per-output circuits', '',
         'Final models of `model_progress/parallel/seed_{0..4}`, original test set (both sources node 0), zero corruption. '
         'Each method scores every edge twice, with the SP part (MSE) and the BFS part (BCE) of the joint loss; an SP '
         'circuit is grown from output_sp and a BFS circuit from output_bfs (greedy), each at its smallest sufficient K '
         f'(SP: loss <= model + {EPS_SP}; BFS: accuracy >= model - {EPS_ACC}; every K up to {SWEEP_K}, then steps of '
         f'{COARSE} up to {MAX_K}, * = found by the coarse search, > = not sufficient by K = {MAX_K}). The comparison '
         'circuit is their union. Textbook scores: `../../eap_fix/TextbookScores.py`; `(lib)`: MINAR library scores. '
         '"BFS circuit reads x_sp" is the shortcut: output_bfs computed from the distance input.', '',
         '## Per-output and union circuits', ''] + summary_lines(rows, reference_name='published') + [
         '', '## Published circuit (joint-loss library EAP-IG, K = 11)', '',
         '| seed | edges | SP loss | BFS acc | output_bfs <- x_sp | reads x_bfs |', '|---|---|---|---|---|---|']
    L += [f"| {s} | {e} | {sp:.4f} | {acc:.4f} | {yn(i['bfs_reads_x_sp'])} | {yn(i['uses_x_bfs'])} |" for s, e, sp, acc, i in pub]
    open(p('results', 'per_output_summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def yn(v):
    return 'yes' if v else 'no'


if __name__ == '__main__':
    main()
