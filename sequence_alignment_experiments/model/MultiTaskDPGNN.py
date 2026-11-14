'''
Multi-task DPGNN: one shared recurrent DPLayer processor with per-task encoders (token
embeddings) and per-task decoders, in the style of SALSA-CLRS EncodeProcessDecode.

    tok -> Emb_task -> x_emb (64)
    h_0 = 0;  h_t = DPLayer(cat[h_{t-1}, x_emb])  for t = 1..T   (shared across tasks)
    y   = Dec_task(h_T)

T = len(seq1) + len(seq2) + 1 as in DPGNN. When graphs are batched, all graphs in the batch
must have the same T (the step count is taken from the first graph).
'''
from typing import Final

import torch
import torch.nn as nn

from model.DPGNN import DPProcessor

TASKS = ('lcs', 'sw', 'nw')


class SharedDPProcessor(DPProcessor):
    '''`DPProcessor` without its output decoder: returns the final hidden state.'''
    def __init__(self, in_channels, hidden_channels, edge_dim, num_layers, bias=True):
        super().__init__(in_channels, hidden_channels, 1, edge_dim, num_layers, bias=bias)
        del self.decoder
        self.out_channels = in_channels

    def forward(self, x, edge_index, edge_attr, recurrent_steps=1):
        x_emb = x
        x_t = torch.zeros_like(x_emb)
        for _ in range(recurrent_steps):
            x_t = torch.cat([x_t, x_emb], dim=-1)
            for layer in self.layers:
                x_t = layer(x_t, edge_index, edge_attr=edge_attr)
        return x_t


def num_steps(data) -> int:
    seq1 = data.seq1[0] if isinstance(data.seq1, (list, tuple)) else data.seq1
    seq2 = data.seq2[0] if isinstance(data.seq2, (list, tuple)) else data.seq2
    return len(seq1) + len(seq2) + 1


class MultiTaskDPGNN(nn.Module):
    supports_edge_weight: Final[bool] = False
    supports_edge_attr: Final[bool] = True

    def __init__(self, tasks=TASKS, vocab_size=5, embedding_dim=32, hidden_channels=32, edge_dim=3,
                 num_layers=1, bias=True):
        super().__init__()
        self.tasks = list(tasks)
        self.encoders = nn.ModuleDict({t: nn.Embedding(vocab_size, embedding_dim) for t in self.tasks})
        self.processor = SharedDPProcessor(2 * embedding_dim, hidden_channels, edge_dim, num_layers, bias=bias)
        self.decoders = nn.ModuleDict({t: nn.Linear(2 * embedding_dim, 1, bias=bias) for t in self.tasks})

    def embed(self, data, task):
        x = data.x.long()
        return torch.cat([self.encoders[task](x[:, 0]), self.encoders[task](x[:, 1])], dim=-1)

    def forward_from_embedding(self, x_emb, data, task, edge_attr=None):
        edge_attr = data.edge_attr if edge_attr is None else edge_attr
        h = self.processor(x_emb, data.edge_index, edge_attr=edge_attr, recurrent_steps=num_steps(data))
        return self.decoders[task](h)

    def forward(self, data, task):
        return self.forward_from_embedding(self.embed(data, task), data, task)
