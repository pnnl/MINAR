'''
Computation graph of the Bellman-Ford model MinAggGNN(1, 8, 2, 1, edge_dim=1), as built in the notebooks of
../bellman_ford/: MINAR's `ComputationGraph` of the model plus
  - the extra inputs `edge_attr` (into the first layer of convs.0.agg_mlp) and `input_self` (the node's own
    feature, into the first layer of convs.0.up_mlp),
  - the residual edges edge_attr -> convs.1.agg_mlp.lins.0 and layer 4 (convs.0's output) -> convs.1.up_mlp.lins.0.
Scores are computed with MINAR (`ComputationGraph.calculate_scores`).

Importing this module puts the repository root (for `MINAR`) and bellman_ford_experiments/ (for `model`) on
sys.path.
'''
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BF = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(BF, '..'))
for path in (BF, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from MINAR import ComputationGraph  # noqa: E402


def build_bf_graph(model):
    '''The notebooks' computation graph of MinAggGNN(1, 8, 2, 1, edge_dim=1).'''
    G = ComputationGraph(model)
    G.add_inputs({'edge_attr': [1, model.convs[0].agg_mlp.lins[0].weight[:, -1]],
                  'input_self': [3, model.convs[0].up_mlp.lins[0].weight[:, -1]]})
    G.add_residual_connections({'edge_attr': [5, model.convs[1].agg_mlp.lins[0].weight[:, -1].reshape(1, -1).cpu().detach()]})
    G.add_residual_connections({4: [7, model.convs[1].up_mlp.lins[0].weight[:, -8:].T.cpu().detach()]})
    return G
