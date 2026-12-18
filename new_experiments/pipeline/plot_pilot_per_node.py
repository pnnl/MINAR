'''
Figure for the absolute-value pilot (results/pilot_per_node.jsonl, zero corruption), in the style of
figures/abs_mode_K10000_* (plot_k10000.py): one panel per task plus the mean, one bar group per method, and one bar
per |score| convention: after summing (the default), per graph and per node, told apart by tint. Rows:
characterization score, 1 - Fid^-, Fid^+. Bars are means over seeds;
error bars show the range over seeds (for the mean panel, of each seed's mean over tasks).

After summing and per graph are the stored rows of results/zero_seed{seed}.jsonl; per node is the pilot's.
Writes figures/pilot_abs_mode_K{K}.{png,pdf}.

    python plot_pilot_per_node.py [--K 10000]
'''
import argparse
import json
from collections import defaultdict

import plot_k10000 as pk
from common import p

CONVENTIONS = [('|score| after summing (default)', 1.0, None), ('|score| per graph', 0.6, None),
               ('|score| per node', 0.3, None)]


def load(K):
    '''{(task, method): {seed: row}} for the pilot rows at K (rows written before the seed column are seed 0).'''
    t = defaultdict(dict)
    for r in map(json.loads, open(p('results', 'pilot_per_node.jsonl'))):
        if r['K'] == K:
            t[(r['task'], r['method'])][r.get('seed', 0)] = r
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=10000)
    args = ap.parse_args()
    assert args.K == pk.K, 'the after-summing and per-graph rows are read at plot_k10000.K'
    node = load(args.K)
    tz = pk.metric_table('', 'zero')
    seeds = sorted({s for d in node.values() for s in d})
    node_field = {'char_score': 'char_node', 'agree': 'fidm_node', 'fid_ablate': 'fidp_node'}

    def stored(field, key):
        return lambda m: lambda task: {s: pk.value(r, field) for s, r in tz.get((task, key(m)), {}).items()
                                       if s in seeds}

    def pilot(field):
        def get(m):
            def by_task(task):
                rows = node.get((task, m), {})
                v = {s: r[node_field[field]] for s, r in rows.items()}
                return {s: 1 - x for s, x in v.items()} if field == 'agree' else v  # fidm_node is Fid^-
            return by_task
        return get

    def draw(ax, row, task):
        field = pk.FIELDS[row][0]
        sources = [stored(field, lambda m: m), stored(field, pk.ps), pilot(field)]
        pk.paired_bars(ax, pk.BASE, [lambda m, g=g: pk.per_seed(g(m), task) for g in sources],
                       alphas=[a for _, a, _ in CONVENTIONS], hatches=[h for _, _, h in CONVENTIONS])

    h, l = pk.swatches([c for c, _, _ in CONVENTIONS], alphas=[a for _, a, _ in CONVENTIONS],
                       hatches=[h for _, _, h in CONVENTIONS])
    pk.grid_figure(3, pk.BASE, [f[1] for f in pk.FIELDS], draw, (h, l),
                   f'pilot_abs_mode_K{args.K}',
                   '', height=2.8)  # no caption line


if __name__ == '__main__':
    main()
