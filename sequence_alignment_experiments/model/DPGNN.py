from typing import Final
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, MLP
from torch_geometric.utils import add_self_loops, degree

class DPLayer(MessagePassing):
    '''
    Message-passing layer for DPGNN.
    Args:
        in_channels (int): input feature dimension
        hidden_channels (int): hidden feature dimension
        out_channels (int): output feature dimension
        edge_dim (int): edge feature dimension
        bias (bool): whether to use bias in MLPs (default: True)
    '''
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim, bias=True):
        super(DPLayer, self).__init__(aggr='max')
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.message_mlp = MLP([in_channels + edge_dim, hidden_channels, hidden_channels], bias=bias, norm=None)
        
        # Update network
        self.update_mlp = MLP([in_channels + hidden_channels, hidden_channels, out_channels], bias=bias, norm=None)
        
        # Initialization
        self.reset_parameters()
    
    def reset_parameters(self):
        self.message_mlp.reset_parameters()
        self.update_mlp.reset_parameters()
    
    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        return self.message_mlp(torch.cat([x_j, edge_attr], dim=-1))

    def update(self, aggr_out, x):
        update_input = torch.cat([x, aggr_out], dim=-1)
        return self.update_mlp(update_input)
    
class DPProcessor(MessagePassing):
    '''
    Processor network for DPGNN. Handles recurrent message-passing and output. 
    Args:
        in_channels (int): input feature dimension
        hidden_channels (int): hidden feature dimension
        out_channels (int): output feature dimension
        edge_dim (int): edge feature dimension
        num_layers (int): number of message-passing layers
        bias (bool): whether to use bias in MLPs (default: True)
    '''
    supports_edge_weight: Final[bool] = False
    supports_edge_attr: Final[bool] = True
    supports_norm_batch: Final[bool] = False

    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim, num_layers, bias=True):
        super(DPProcessor, self).__init__(aggr='max')
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.layers = nn.ModuleList()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        elif num_layers == 1:
            self.layers.append(DPLayer(2 * in_channels, hidden_channels, in_channels, edge_dim=edge_dim, bias=bias))
        elif num_layers > 1:
            self.layers.append(DPLayer(2 * in_channels, hidden_channels, hidden_channels, edge_dim=edge_dim, bias=bias))
            for _ in range(num_layers-2):
                self.layers.append(DPLayer(hidden_channels, hidden_channels, hidden_channels, edge_dim=edge_dim, bias=bias))
            self.layers.append(DPLayer(hidden_channels, hidden_channels, in_channels, edge_dim=edge_dim, bias=bias))

        self.decoder = nn.Linear(in_channels, out_channels, bias=bias)
    
    def forward(self, x, edge_index, edge_attr, recurrent_steps=1):
        x_emb = x
        x_t = torch.zeros_like(x_emb)
        for _ in range(recurrent_steps):
            x_t = torch.cat([x_t, x_emb], dim=-1)
            for layer in self.layers:
                x_t = layer(x_t, edge_index, edge_attr=edge_attr)
        x_t = self.decoder(x_t)
        return x_t

class DPGNN(torch.nn.Module):
    '''
    DPGNN model for graph-based DP sequence alignment.
    Args:
        vocab_size (int): size of the vocabulary for embedding (including special characters)
        embedding_dim (int): dimension of the embedding layer
        hidden_channels (int): hidden feature dimension for message-passing layers
        out_channels (int): output feature dimension
        edge_dim (int): edge feature dimension
        num_layers (int): number of message-passing layers
        bias (bool): whether to use bias in MLPs (default: True)
    '''
    supports_edge_weight: Final[bool] = False
    supports_edge_attr: Final[bool] = True
    supports_norm_batch: Final[bool] = False

    def __init__(self, vocab_size, embedding_dim, hidden_channels, out_channels, edge_dim, num_layers, bias=True):
        super(DPGNN, self).__init__()
        self.out_channels = out_channels
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.processor = DPProcessor(2 * embedding_dim, hidden_channels, out_channels, edge_dim=edge_dim, num_layers=num_layers, bias=bias)
    
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        if isinstance(data.seq1, list) and isinstance(data.seq2, list):
            seq1 = data.seq1[0]
            seq2 = data.seq2[0]
        else:
            seq1 = data.seq1
            seq2 = data.seq2
        # Number of steps based on wavefront parallelization
        num_steps = len(seq1) + len(seq2) + 1

        seq1, seq2 = x[:, 0].long(), x[:, 1].long()
        seq1 = self.embedding(seq1)
        seq2 = self.embedding(seq2)

        x = torch.cat([seq1, seq2], dim=-1)
        x = self.processor(x, edge_index, edge_attr=data.edge_attr, recurrent_steps=num_steps)
        return x
