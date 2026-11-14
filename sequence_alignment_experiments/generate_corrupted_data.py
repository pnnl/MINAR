'''
Build clean/corrupted pairs for circuit scoring.

Corrupted samples keep the same sequence lengths (hence identical graph structure
and number of recurrent steps) as their clean counterpart:
  - gap:    all tokens replaced with the gap symbol '-' (index 0) -- analogue of zero corruption
  - random: seq1/seq2 resampled uniformly from ACTG at the same lengths
  - zero:   every input zeroed -- tokens (index 0, as gap) and the edge features edge_attr, like
            SALSA-CLRS's zero corruption (inputs and edge weights). gap / random keep edge_attr, so
            EAP / EAP-IG give the edge_attr edges a score of exactly 0. Written by --zero_from_clean
            from the saved clean file, so it lines up with the existing clean / gap / random samples.

Outputs (lists of PyG Data):
  data_clean/{task}_clean.pt
  data_corrupted/{task}_{gap,random}.pt
  data_corrupted/{task}_zero.pt              (--zero_from_clean)
'''
import argparse
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from data.data import (alphabet, build_alignment_graph, least_common_subsequence, needleman_wunsch,  # noqa: E402
                       smith_waterman)

KEEP = ['x', 'edge_index', 'edge_attr', 'seq1', 'seq2']
TASKS = {'sw': ['sw'], 'lcs': ['lcs'], 'all': ['lcs', 'sw', 'nw']}
PREFIX = {'sw': 'sw', 'lcs': 'lcs', 'all': 'multitask'}


def strip(d, task):
    out = d.__class__()
    for k in KEEP + [f'H_{t}' for t in TASKS[task]]:
        out[k] = d[k]
    return out


def zero_from_clean(task):
    '''data_corrupted/{prefix}_zero.pt from the saved clean samples: tokens and edge_attr zeroed.'''
    clean = torch.load(os.path.join(HERE, f'data_clean/{PREFIX[task]}_clean.pt'), weights_only=False)
    zero = []
    for d in clean:
        z = d.clone()
        z.x = torch.zeros_like(d.x)
        z.edge_attr = torch.zeros_like(d.edge_attr)
        assert torch.equal(z.edge_index, d.edge_index) and z.seq1 == d.seq1 and z.seq2 == d.seq2
        zero.append(z)
    torch.save(zero, os.path.join(HERE, f'data_corrupted/{PREFIX[task]}_zero.pt'))
    print(f'saved {len(zero)} zero samples')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--source', default='data/train_alignments.pt')
    parser.add_argument('--task', choices=['sw', 'lcs', 'all'], default='sw', help="'all' = multi-task (lcs, sw, nw)")
    parser.add_argument('--zero_from_clean', action='store_true',
                        help='only write the zero corruption from the saved clean file (gap / random untouched)')
    args = parser.parse_args()
    if args.zero_from_clean:
        zero_from_clean(args.task)
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    scoring = torch.load(os.path.join(HERE, 'data/scoring_matrix.pt'), weights_only=False)
    data = torch.load(os.path.join(HERE, args.source), weights_only=False)
    idx = random.sample(range(len(data)), args.n)
    clean = [strip(data[i], args.task) for i in idx]

    gap, rand = [], []
    for d in clean:
        g = d.clone()
        g.x = torch.zeros_like(d.x)
        gap.append(g)

        s1 = ''.join(random.choice(alphabet) for _ in d.seq1)
        s2 = ''.join(random.choice(alphabet) for _ in d.seq2)
        r = build_alignment_graph(s1, s2)
        r = r.__class__(**{k: r[k] for k in KEEP})
        for t in TASKS[args.task]:
            H = {'sw': lambda: smith_waterman(s1, s2, scoring)[-1],
                 'nw': lambda: needleman_wunsch(s1, s2, scoring)[-1],
                 'lcs': lambda: least_common_subsequence(s1, s2)[-1]}[t]()
            r[f'H_{t}'] = torch.tensor(H, dtype=torch.float).flatten()
        assert torch.equal(r.edge_index, d.edge_index) and torch.equal(r.edge_attr, d.edge_attr)
        rand.append(r)

    os.makedirs(os.path.join(HERE, 'data_clean'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'data_corrupted'), exist_ok=True)
    torch.save(clean, os.path.join(HERE, f'data_clean/{PREFIX[args.task]}_clean.pt'))
    torch.save(gap, os.path.join(HERE, f'data_corrupted/{PREFIX[args.task]}_gap.pt'))
    torch.save(rand, os.path.join(HERE, f'data_corrupted/{PREFIX[args.task]}_random.pt'))
    print(f'saved {len(clean)} clean / gap / random samples')


if __name__ == '__main__':
    main()
