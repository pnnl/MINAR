'''Shared helpers: paths, result rows, batching by recurrent step count, per-pair errors.'''
import json
import os
from collections import defaultdict

import torch
from torch_geometric.data import Batch

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device('cpu')
# data fields kept when batching (the datasets carry alignment strings and other tables that PyG cannot batch)
KEEP = ['x', 'edge_index', 'edge_attr', 'seq1', 'seq2', 'H_lcs', 'H_sw', 'H_nw']


def p(*parts):
    '''Path relative to this folder.'''
    return os.path.join(HERE, *parts)


def read_rows(path):
    '''Rows of a JSON-lines file ([] if it does not exist).'''
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def num_steps(data) -> int:
    '''Recurrent processor steps for an alignment pair: len(seq1) + len(seq2) + 1.'''
    seq1 = data.seq1[0] if isinstance(data.seq1, (list, tuple)) else data.seq1
    seq2 = data.seq2[0] if isinstance(data.seq2, (list, tuple)) else data.seq2
    return len(seq1) + len(seq2) + 1


def strip(d):
    return d.__class__(**{k: d[k] for k in KEEP})


def batches(dataset, idxs=None):
    '''Pairs batched by recurrent step count (exact: graphs in a PyG batch do not interact), keeping the dataset
    index of every graph: [(Batch, [idx, ...]), ...].'''
    groups = defaultdict(list)
    for i in (range(len(dataset)) if idxs is None else idxs):
        groups[num_steps(dataset[i])].append(i)
    return [(Batch.from_data_list([strip(dataset[i]) for i in groups[T]]).to(DEVICE), groups[T])
            for T in sorted(groups)]


def max_abs_H(dataset, task):
    return float(max(d[f'H_{task}'].abs().max() for d in dataset))


@torch.no_grad()
def pair_errors(model, bs, task):
    '''{idx: (max |pred - H|, sum of squared errors, cells)}'''
    res = {}
    for b, idxs in bs:
        e = model(b, task).flatten() - b[f'H_{task}']
        for g, i in enumerate(idxs):
            lo, hi = int(b.ptr[g]), int(b.ptr[g + 1])
            res[i] = (float(e[lo:hi].abs().max()), float((e[lo:hi] ** 2).sum()), hi - lo)
    return res


@torch.no_grad()
def outputs(model, bs, task):
    return [model(b, task).flatten() for b, _ in bs]


def short(node):
    '''Compact node name: layers.0.update_mlp.lins.0.12 -> upd0.12.'''
    return node.replace('layers.0.', '').replace('message_mlp.lins.', 'msg').replace('update_mlp.lins.', 'upd')
