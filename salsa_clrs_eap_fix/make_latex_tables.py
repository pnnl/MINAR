'''
LaTeX tables (booktabs) for four figures, from the same data and helpers the figures use:

  pilot_abs_mode_K10000                          plot_pilot_per_node.py
  timing_abs_modes                               plot_results.timing_abs_figure
  ablation_patch_vs_zero_K10000_zero_no_library  plot_k10000.patch_figure('zero'), without library methods
  zero_vs_random_by_method_no_library            plot_results.zero_vs_random_figure, without library methods

Task columns are means over seeds; the Mean column is each seed's mean over the 7 tasks, then mean ± SD over
seeds. Within each metric block the highest value of each column is bold (empty-circuit rows excluded).
Timing: total seconds over the 7 tasks, sum of per-task medians over repeats, with the sums of per-task min / max.

Writes results/tables/<figure>.tex (needs \\usepackage{booktabs}).

    python make_latex_tables.py
'''
import json
import os

import numpy as np

import plot_k10000 as pk
import plot_results as pr
from common import algorithms, p

COLS = algorithms + ['mean']
HEAD = [pr.TITLES[t] for t in algorithms] + ['Mean']
METRICS = [('char_score', 'Characterization score'), ('agree', r'$1 - \mathrm{Fid}^-$'),
           ('fid_ablate', r'$\mathrm{Fid}^+$')]
BASE = ['weight_grad', 'EAP', 'EAP-IG']
FIXED = ['weight', 'weight_grad', 'EAP', 'EAP-IG']


def cells(get, bold_cols=()):
    '''get(task) -> {seed: value}; one formatted cell per column.'''
    out = []
    for i, t in enumerate(COLS):
        v = np.array(list(pk.per_seed(get, t).values()))
        if not len(v):
            out.append('--')
            continue
        s = f'{v.mean():.3f}'
        if i in bold_cols:
            s = rf'\textbf{{{s}}}'
        if t == 'mean' and len(v) > 1:
            s += rf' $\pm$ {v.std(ddof=1):.3f}'
        out.append(s)
    return out


def best_cols(getters):
    '''For each column, the indices of the getters tied (at 3 decimals) for the highest mean; none if all tie.'''
    means = np.round([[np.mean(list(pk.per_seed(g, t).values()) or [np.nan]) for t in COLS] for g in getters], 3)
    best = []
    for j in range(len(COLS)):
        top = set(np.flatnonzero(means[:, j] == np.nanmax(means[:, j])))
        best.append(set() if len(top) == len(getters) else top)
    return best


def metric_table(blocks, caption, label, row_heads):
    '''blocks: [(metric title, [(method label, condition label, getter, rank)])]; rank=False: not bolded.'''
    n = len(COLS) + 2
    L = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{ll' + 'c' * len(COLS) + '}', r'\toprule',
         ' & '.join(row_heads + HEAD) + r' \\', r'\midrule']
    for b, (title, rows) in enumerate(blocks):
        if b:
            L.append(r'\midrule')
        L.append(rf'\multicolumn{{{n}}}{{l}}{{\emph{{{title}}}}} \\')
        ranked = [k for k, r in enumerate(rows) if r[3]]
        best = best_cols([rows[k][2] for k in ranked])
        prev = None
        for k, (method, cond, get, rank) in enumerate(rows):
            bold = [j for j, ws in enumerate(best) if rank and ranked.index(k) in ws]
            L.append(' & '.join([method if method != prev else '', cond] + cells(get, bold)) + r' \\')
            prev = method
    L += [r'\bottomrule', r'\end{tabular}', rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\end{table}']
    return '\n'.join(L) + '\n'


def stored(t, method, field):
    return lambda task: {s: pk.value(r, field) for s, r in t.get((task, method), {}).items()}


# ---------------------------------------------------------------------------
def pilot_table():
    tz = pk.metric_table('', 'zero')
    node = {}
    for r in map(json.loads, open(p('results', 'pilot_per_node.jsonl'))):
        if r['K'] == pk.K:
            node.setdefault((r['task'], r['method']), {})[r.get('seed', 0)] = r
    seeds = {s for d in node.values() for s in d}
    keys = {'char_score': 'char_node', 'agree': 'fidm_node', 'fid_ablate': 'fidp_node'}

    def per_node(m, field):
        def get(task):
            v = {s: r[keys[field]] for s, r in node.get((task, m), {}).items()}
            return {s: 1 - x for s, x in v.items()} if field == 'agree' else v
        return get

    def restrict(get):
        return lambda task: {s: v for s, v in get(task).items() if s in seeds}

    blocks = [(title, [row for m in BASE for row in [
        (pr.LABEL[m], 'after summing', restrict(stored(tz, m, field)), True),
        (pr.LABEL[m], 'per graph', restrict(stored(tz, pk.ps(m), field)), True),
        (pr.LABEL[m], 'per node', per_node(m, field), True)]]) for field, title in METRICS]
    return metric_table(blocks, r'Where the absolute value of the edge score is taken (zero corruption, '
                        r'zero ablation, $K = 10{,}000$). Mean over seeds 0--2; Mean column: mean $\pm$ SD over '
                        r'seeds.', 'tab:abs_mode', ['Method', '$|\\text{score}|$'])


def patch_table():
    tz, tp, fl = pk.metric_table('', 'zero'), pk.metric_table('patch_', 'zero'), pk.floors('zero')
    blocks = []
    for field, title in METRICS:
        rows = [row for m in FIXED for row in [(pr.LABEL[m], 'zero ablation', stored(tz, m, field), True),
                                                (pr.LABEL[m], 'patching', stored(tp, m, field), True)]]
        if field == 'agree':
            rows += [('Empty circuit', 'zero ablation', lambda task: fl['zero'].get(task, {}), False),
                     ('Empty circuit', 'patching', lambda task: fl['patch'].get(task, {}), False)]
        blocks.append((title, rows))
    return metric_table(blocks, r'Zero ablation vs.\ patching (zero corruption, $K = 10{,}000$). Mean over '
                        r'seeds 0--2; Mean column: mean $\pm$ SD over seeds.', 'tab:patch_vs_zero',
                        ['Method', 'Ablation'])


def corruption_table():
    t = {c: pk.metric_table('', c) for c in ('zero', 'random')}
    blocks = [(title, [row for m in FIXED for row in [
        (pr.LABEL[m], 'zero', stored(t['zero'], m, field), True),
        (pr.LABEL[m], 'random', stored(t['random'], m, field), True)]]) for field, title in METRICS]
    return metric_table(blocks, r'Zero vs.\ random corruption (zero ablation, $K = 10{,}000$). Mean over seeds '
                        r'0--2; Mean column: mean $\pm$ SD over seeds.', 'tab:zero_vs_random',
                        ['Method', 'Corruption'])


def timing_table():
    T = pr.load_timing()[0]
    tasks = [t for t in algorithms if any(r['task'] == t for r in T['scoring'])]

    def total(m, key):
        return sum(key(next(r for r in T['scoring'] if r['task'] == t and r['method'] == m)) for t in tasks)

    def fmt(x):
        return f'{x:.0f}' if x >= 100 else f'{x:.1f}'

    modes = [('', 'after summing'), ('-per_sample', 'per graph'), ('-per_node', 'per node')]
    L = [r'\begin{table}[t]', r'\centering', r'\small', r'\begin{tabular}{l' + 'c' * len(modes) + '}', r'\toprule',
         r'Method & ' + ' & '.join(name for _, name in modes) + r' \\', r'\midrule']
    for b in BASE:
        row = []
        for suffix, _ in modes:
            m = b + suffix
            med = total(m, lambda r: r['median_s'])
            lo, hi = total(m, lambda r: min(r['times_s'])), total(m, lambda r: max(r['times_s']))
            row.append(f'{fmt(med)} ({fmt(lo)}--{fmt(hi)})')
        L.append(f'{pr.LABEL[b]} & ' + ' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}',
          rf'\caption{{Scoring time in seconds, total over all {len(tasks)} tasks, by where the absolute value is '
          r'taken: sum of per-task medians over 3 repeats (range: sums of per-task minima and maxima).}',
          r'\label{tab:timing_abs_modes}', r'\end{table}']
    return '\n'.join(L) + '\n'


def main():
    pr.METHODS[:] = [m for m in pr.METHODS if not m.endswith('-lib')]
    out = p('results', 'tables')
    os.makedirs(out, exist_ok=True)
    for name, make in [('pilot_abs_mode_K10000', pilot_table), ('timing_abs_modes', timing_table),
                       ('ablation_patch_vs_zero_K10000_zero_no_library', patch_table),
                       ('zero_vs_random_by_method_no_library', corruption_table)]:
        tex = make()
        with open(os.path.join(out, f'{name}.tex'), 'w', encoding='utf-8') as f:
            f.write(tex)
        print(f'% ===== results/tables/{name}.tex\n{tex}')


if __name__ == '__main__':
    main()
