'''
Fixing the out-of-distribution blow-ups of the Needleman-Wunsch DPGNN by ablating single edges of attribution
circuits.

Models: the single-task NW DPGNNs (full DP-table supervision, from the watermelon code), checkpoints/full_nw/seed_<s>/
best_model.pt. Seeds 4 and 1 are the two of five with a test blow-up. Training and validation pairs have sequences of
length <= 10; test pairs have length 10-30, so the test set is out of distribution by length.

A test pair is *blown* when its worst cell error max|pred - H| exceeds the largest |H| over test pairs 0-99 (60 for NW):
the prediction leaves the range of any true DP value. Test pairs 0-99 are the scoring set (used to score and select
edges); test pairs 100-199 are held out (never used for any selection).

Stages (per --seed; every stage resumes from its outputs):
  characterize  blown pairs among test 0-99 (scoring) and 100-199 (held out) -> metrics/nw_full_seed<s>_blowup.json
  score         weight_grad / EAP / EAP-IG (20 steps) on the scoring blown pairs against zero-corrupted copies (node and
                edge features zeroed, the graph kept), |sum over pairs| per edge -> scored/nw_full_seed<s>_blown_zero.pt;
                heap-greedy edge orders of these and of plain |w| (Weight) -> orders/nw_full_seed<s>_blown_zero.pt
  evaluate      for each method and every K in KS (2 ... K_MAX = 100), ablate (zero) the top-K greedy circuit and count
                the blown pairs left -> results/nw_full_seed<s>_circuits_k100.jsonl. The *identified circuit* of a
                method is the first K that leaves no blown pair (scoring and held out), else K = K_MAX.
  edit          single-edge walk within the identified circuit, in the method's own order: ablate each edge on top of
                the edges kept so far; keep it when val MSE (vs ground truth) stays <= 1x the original model's val MSE
                and the blow-up on the scoring pairs shrinks (fewer blown pairs, else a smaller sum of log worst
                errors); stop once no scoring pair is blown. Every step is logged; the final set gets the full
                evaluation (blown pairs left, val and unblown-test metrics) -> results/nw_full_seed<s>_mse1x_k100.jsonl

    python nw_blowup_edits.py --seed 4 [--stages characterize score evaluate edit] [--threads 2]

'''
import argparse
import json
import math
import os
import time

import torch

from common import DEVICE, batches, max_abs_H, num_steps, outputs, p, pair_errors, read_rows, short, strip
from computation_graph import DPGNNComputationGraph, split_metrics  # also puts ../salsa_clrs_eap_fix on sys.path
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order, masked  # noqa: E402 (salsa_clrs_eap_fix)

TASK = 'nw'
SEEDS = [4, 1]
METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
SCORED = ['weight_grad', 'EAP', 'EAP-IG']
K_MAX = 100  # largest circuit searched
KS = [2, 3, 4, 6, 8, 12, 16, 25, 50, 75, K_MAX]
CEILING = 1.0  # val MSE <= CEILING x the original model's val MSE


def paths(seed):
    tag = f'nw_full_seed{seed}'
    k = f'_k{K_MAX}'
    return {'checkpoint': p('checkpoints', 'full_nw', f'seed_{seed}', 'best_model.pt'),
            'info': p('metrics', f'{tag}_blowup.json'),
            'scored': p('scored', f'{tag}_blown_zero.pt'),
            'orders': p('orders', f'{tag}_blown_zero.pt'),
            'circuits': p('results', f'{tag}_circuits{k}.jsonl'),
            'edits': p('results', f'{tag}_mse{CEILING:g}x{k}.jsonl')}


class NWDPGNN(torch.nn.Module):
    '''The single-task NW DPGNN (model/DPGNN.py) with its embedding split from the processor, so that EAP-IG can
    interpolate the embedding. Its processor is the DPLayer (layers.0.*) of the computation graph; the decoder sits
    inside the processor but is not a graph module, so it stays unmasked.'''
    def __init__(self, path):
        super().__init__()
        from model.DPGNN import DPGNN
        self.m = DPGNN(5, 32, 32, 1, 3, 1)
        self.m.load_state_dict(torch.load(path, map_location=DEVICE))
        self.m.eval()
        self.processor = self.m.processor

    def embed(self, data, task=TASK):
        x = data.x.long()
        return torch.cat([self.m.embedding(x[:, 0]), self.m.embedding(x[:, 1])], dim=-1)

    def forward_from_embedding(self, x_emb, data, task=TASK, edge_attr=None):
        edge_attr = data.edge_attr if edge_attr is None else edge_attr
        return self.processor(x_emb, data.edge_index, edge_attr=edge_attr, recurrent_steps=num_steps(data))

    def forward(self, data, task=TASK):
        return self.forward_from_embedding(self.embed(data, task), data, task)


def graph(seed):
    model = NWDPGNN(paths(seed)['checkpoint'])
    return model, DPGNNComputationGraph(model)


def load_data():
    test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:200]
    val = torch.load(p('data', 'val_alignments.pt'), weights_only=False)[:200]
    assert len(test) == 200 and len(val) == 200
    return test, val


def zeroed(d):
    '''The zero corruption: node and edge features zeroed, the graph (and step count) kept.'''
    z = strip(d)
    z.x = torch.zeros_like(d.x)
    z.edge_attr = torch.zeros_like(d.edge_attr)
    return z


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(path + '.tmp', path)


# ------------------------------------------------------------------------------------------------------- stages
def stage_characterize(seed, test):
    model, _ = graph(seed)
    bound = max_abs_H(test[:100], TASK)
    errs = pair_errors(model, batches(test), TASK)
    mse = sum(errs[i][1] for i in range(100)) / sum(errs[i][2] for i in range(100))
    blown = [i for i in range(200) if errs[i][0] > bound]
    info = {'seed': seed, 'task': TASK, 'bound': bound, 'test_mse_0_99': mse,
            'scoring': [i for i in blown if i < 100], 'heldout': [i for i in blown if i >= 100],
            'worst_scoring': max(errs[i][0] for i in range(100)),
            'worst_heldout': max(errs[i][0] for i in range(100, 200))}
    print(f"[characterize] seed {seed}: test MSE {mse:.3g}; blown {len(info['scoring'])} + {len(info['heldout'])} held "
          f"out; worst {info['worst_scoring']:.3g} / {info['worst_heldout']:.3g} (bound {bound:.0f})", flush=True)
    save_json(paths(seed)['info'], info)
    return info


def load_scores(G, path):
    saved = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    for (u, v), attrs in saved.items():
        G.edges[(u, v)].update(attrs)
    return saved


def save_scores(G, path, saved, key):
    for u, v, d in G.edges(data=True):
        saved.setdefault((u, v), {})[key] = d[key]
    bad = [e for e, a in saved.items() if not math.isfinite(a[key])]
    assert not bad, f'non-finite {key} scores on {len(bad)} edges'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(saved, path + '.tmp')
    os.replace(path + '.tmp', path)


def score_key(method):
    return 'weight' if method == 'weight' else f'{method}_blown_{TASK}'


def orders(G, path, keys):
    '''Heap-greedy edge orders (by |score|) for `keys`, cached as edge indices.'''
    edges = list(G.edges)
    cached = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    missing = [k for k in keys if k not in cached]
    if missing:
        edge_id = {e: i for i, e in enumerate(edges)}
        for k in missing:
            cached[k] = torch.tensor([edge_id[e] for e in greedy_order(G, k, use_abs=True)], dtype=torch.int32)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(cached, path + '.tmp')
        os.replace(path + '.tmp', path)
    return {k: [edges[i] for i in cached[k].tolist()] for k in keys}


def stage_score(seed, test, info, ig_steps=20):
    model, G = graph(seed)
    P = paths(seed)
    saved = load_scores(G, P['scored'])
    present = set(next(iter(saved.values())).keys()) if saved else set()
    clean = [strip(test[i]) for i in info['scoring']]
    corrupted = [zeroed(test[i]) for i in info['scoring']]
    for m in SCORED:
        key = score_key(m)
        if key in present:
            continue
        t0 = time.time()
        G.calculate_scores(TASK, clean, corrupted, which=m, key=key, **({'steps': ig_steps} if m == 'EAP-IG' else {}))
        save_scores(G, P['scored'], saved, key)
        print(f'[score] seed {seed} {key} on {len(clean)} blown pairs in {time.time() - t0:.0f}s', flush=True)
    orders(G, P['orders'], [score_key(m) for m in METHODS])


class Evaluator:
    '''Metrics of the model with an edge set ablated: blown pairs left (scoring, held out), val metrics, and metrics on
    the test pairs 0-199 that are not blown in the original model.'''
    def __init__(self, model, G, test, val, info):
        self.model, self.G, self.info = model, G, info
        self.bs_val = batches(val)
        self.blown = {s: batches(test, info[s]) for s in ('scoring', 'heldout')}
        out = set(info['scoring']) | set(info['heldout'])
        self.bs_unblown = batches(test, [i for i in range(200) if i not in out])
        self.ref_val = outputs(model, self.bs_val, TASK)
        self.ref_test = outputs(model, self.bs_unblown, TASK)
        self.base_val_mse = split_metrics(self.ref_val, [b for b, _ in self.bs_val], TASK)['mse']

    def blown_left(self, with_log_err=False):
        out = {}
        for s, bs in self.blown.items():
            if not bs:
                out[s] = {'n': 0, 'n_blown': 0, 'worst': None, **({'log_err': 0.0} if with_log_err else {})}
                continue
            e = pair_errors(self.model, bs, TASK)
            out[s] = {'n': len(e), 'n_blown': sum(v[0] > self.info['bound'] for v in e.values()),
                      'worst': max(v[0] for v in e.values())}
            if with_log_err:
                out[s]['log_err'] = sum(math.log(max(v[0], 1e-12)) for v in e.values())
        return out

    @torch.no_grad()
    def __call__(self, masks):
        '''Full evaluation of an ablated edge set (the circuits and the final edit sets).'''
        with masked(self.G, masks, 'ablate', DEVICE):
            row = self.blown_left()
            row['val'] = split_metrics(outputs(self.model, self.bs_val, TASK), [b for b, _ in self.bs_val], TASK,
                                       self.ref_val)
            row['test_unblown'] = split_metrics(outputs(self.model, self.bs_unblown, TASK),
                                                [b for b, _ in self.bs_unblown], TASK, self.ref_test)
        row['val_mse_ratio'] = row['val']['mse'] / self.base_val_mse
        return row

    @torch.no_grad()
    def step(self, masks):
        '''Fast evaluation of one walk step: blown pairs left (with the sum of log worst errors) and val metrics.'''
        with masked(self.G, masks, 'ablate', DEVICE):
            row = self.blown_left(with_log_err=True)
            row['val'] = split_metrics(outputs(self.model, self.bs_val, TASK), [b for b, _ in self.bs_val], TASK,
                                       self.ref_val)
        row['val_mse_ratio'] = row['val']['mse'] / self.base_val_mse
        return row


def fixes(row):
    '''No blown pair left (scoring and held out).'''
    return row['scoring']['n_blown'] == 0 and row['heldout']['n_blown'] == 0


def stage_evaluate(seed, test, val, info):
    '''Ablate each method's greedy circuit at every K of the grid; resumable rows.'''
    P = paths(seed)
    model, G = graph(seed)
    O = orders(G, P['orders'], [score_key(m) for m in METHODS])
    E = EdgeIndex(G)
    ev = Evaluator(model, G, test, val, info)
    done = {(r['method'], r['K']): r for r in read_rows(P['circuits'])}
    os.makedirs(os.path.dirname(P['circuits']), exist_ok=True)
    with open(P['circuits'], 'a') as out:
        if ('none', 0) not in done:  # nothing ablated: must reproduce the original model
            r = {'seed': seed, 'method': 'none', 'K': 0, 'n_edges': 0, **ev(E.empty_masks())}
            assert r['val']['agreement'] == 1.0 and r['scoring']['n_blown'] == len(info['scoring'])
            assert r['heldout']['n_blown'] == len(info['heldout'])
            out.write(json.dumps(r) + '\n')
            out.flush()
        for m in METHODS:
            c = IncrementalCircuit(G, O[score_key(m)], E)
            for K in KS:
                c.advance(K)
                if (m, K) not in done:
                    t0 = time.time()
                    r = {'seed': seed, 'method': m, 'K': K, 'n_edges': c.n_edges, **ev(c.masks)}
                    out.write(json.dumps(r) + '\n')
                    out.flush()
                    print(f"[evaluate] seed {seed} {m} K={K} ({c.n_edges} edges, {time.time() - t0:.0f}s): blown "
                          f"{r['scoring']['n_blown']}/{r['scoring']['n']} + {r['heldout']['n_blown']}/"
                          f"{r['heldout']['n']}, val agreement {r['val']['agreement']:.4f}", flush=True)
    with torch.no_grad():  # the weights are restored after every evaluation
        assert all(torch.equal(a, b) for a, b in zip(outputs(model, ev.bs_val, TASK), ev.ref_val))


def identified_circuit(rows):
    '''The first K that leaves no blown pair (scoring and held out), else the largest K (K_MAX).'''
    rs = sorted(rows, key=lambda r: r['K'])
    return next((r for r in rs if fixes(r)), rs[-1])


def stage_edit(seed, test, val, info):
    '''The single-edge walk of every method within its identified circuit, under the val MSE ceiling.'''
    P = paths(seed)
    rows = [r for r in read_rows(P['circuits']) if r['method'] != 'none']
    sets_done = {r['method'] for r in read_rows(P['edits']) if r['type'] == 'set'}
    model, G = graph(seed)
    E = EdgeIndex(G)
    O = orders(G, P['orders'], [score_key(m) for m in METHODS])
    ev = Evaluator(model, G, test, val, info)

    def edge_masks(es):
        m = E.empty_masks()
        for e in es:
            name, i, j = E.entries[e]
            m[name][i, j] = 1.0
        return m
    full0 = ev.step(E.empty_masks())
    obj0 = (full0['scoring']['n_blown'], full0['scoring']['log_err'])
    with open(P['edits'], 'a') as out:
        for m in METHODS:
            if m in sets_done:
                continue
            t0 = time.time()
            target = identified_circuit([r for r in rows if r['method'] == m])
            order = O[score_key(m)]
            circ = IncrementalCircuit(G, order, E).advance(target['K'])
            assert circ.n_edges == target['n_edges'], (seed, m, circ.n_edges, target['n_edges'])
            pos = {e: r for r, e in enumerate(order)}
            cands = sorted(circ.active, key=lambda e: pos[e])
            chosen, cur, n_tried, n_val_ok = [], obj0, 0, 0
            for e in cands:
                n_tried += 1
                r = ev.step(edge_masks(chosen + [e]))
                obj = (r['scoring']['n_blown'], r['scoring']['log_err'])
                ok = r['val_mse_ratio'] <= CEILING
                n_val_ok += ok
                kept = ok and obj < cur
                out.write(json.dumps({'type': 'step', 'seed': seed, 'method': m, 'step': n_tried, 'edge': list(e),
                                      'rank': pos[e] + 1, 'weight': G.edges[e]['weight'], 'kept': kept, **r}) + '\n')
                out.flush()
                if kept:
                    chosen, cur = chosen + [e], obj
                    if cur[0] == 0:
                        break
            s = {'type': 'set', 'seed': seed, 'method': m, 'ceiling': CEILING, 'circuit_K': target['K'],
                 'circuit_edges': len(cands), 'circuit_fixes_all': fixes(target), 'n_tried': n_tried,
                 'n_val_ok': n_val_ok, 'edges': [list(e) for e in chosen], 'ranks': [pos[e] + 1 for e in chosen],
                 'weights': [G.edges[e]['weight'] for e in chosen], **ev(edge_masks(chosen))}
            s['fixes'] = bool(chosen) and fixes(s) and s['val_mse_ratio'] <= CEILING
            out.write(json.dumps(s) + '\n')
            out.flush()
            print(f"[edit] seed {seed} {m}: circuit {len(cands)} edges, tried {n_tried} ({n_val_ok} within val MSE <= "
                  f"{CEILING:g}x); set {[(short(a), short(b)) for a, b in chosen]} -> blown "
                  f"{s['scoring']['n_blown']}/{s['scoring']['n']} + {s['heldout']['n_blown']}/{s['heldout']['n']}, "
                  f"val MSE ratio {s['val_mse_ratio']:.2f}" + (' FIXES' if s['fixes'] else '')
                  + f' ({time.time() - t0:.0f}s)', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, nargs='+', default=SEEDS, choices=range(5))
    parser.add_argument('--stages', nargs='+', default=['characterize', 'score', 'evaluate', 'edit'],
                        choices=['characterize', 'score', 'evaluate', 'edit'])
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    test, val = load_data()
    for seed in args.seed:
        P = paths(seed)
        info = stage_characterize(seed, test) if 'characterize' in args.stages else json.load(open(P['info']))
        if not info['scoring']:
            print(f'seed {seed}: no blown pairs among test 0-99', flush=True)
            continue
        if 'score' in args.stages:
            stage_score(seed, test, info)
        if 'evaluate' in args.stages:
            stage_evaluate(seed, test, val, info)
        if 'edit' in args.stages:
            stage_edit(seed, test, val, info)


if __name__ == '__main__':
    main()
