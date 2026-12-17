'''
Shared pieces for the parallel Bellman-Ford + BFS model MinAggGNN(2, 8, 2, 2, edge_dim=1): the notebooks'
computation graph (with textbook EAP / EAP-IG from ../../eap_fix/TextbookScores.py), the test / corrupted
data, the joint loss, cached scoring, evaluation and the shortcut indicators.

Data fields: x = [x_sp, x_bfs], with node 0 the source of both algorithms. The test data has a single `reachable`
mask (nodes within 2 hops of node 0); `with_masks` copies it to `reachable_sp` (the SP loss mask) and
`reachable_bfs` (the BFS target), the names the metrics use.
'''
import os
import sys
import time

import networkx as nx
import torch
import torch_geometric as pyg

HERE = os.path.dirname(os.path.abspath(__file__))
BF = os.path.abspath(os.path.join(HERE, '..', '..'))          # bellman_ford_experiments/
ROOT = os.path.abspath(os.path.join(BF, '..'))
sys.path.insert(0, os.path.join(BF, 'eap_fix'))
sys.path.insert(0, BF)
sys.path.insert(0, ROOT)
from run_bf_checks import OrderedCircuit, greedy_order  # noqa: E402,F401  (heap greedy + first-K circuits)
from TextbookScores import BFComputationGraph  # noqa: E402
from model.CustomLosses import JointLoss, MultiplicativeLoss  # noqa: E402
from model.MinAggGNN import MinAggGNN  # noqa: E402

OUT_SP, OUT_BFS = 'convs.1.up_mlp.lins.1.0', 'convs.1.up_mlp.lins.1.1'
X_SP, X_BFS = {'input.0', 'input_self.0'}, {'input.1', 'input_self.1'}
INPUTS = X_SP | X_BFS | {'edge_attr'}


def build_parallel_graph(model):
    '''circuits_parallel.ipynb / parallel_seeds.ipynb `load_circuit` graph, as a BFComputationGraph.'''
    G = BFComputationGraph(model)
    G.add_inputs({'edge_attr': [1, model.convs[0].agg_mlp.lins[0].weight[:, -1]],
                  'input_self.0': [3, model.convs[0].up_mlp.lins[0].weight[:, -2]],
                  'input_self.1': [3, model.convs[0].up_mlp.lins[0].weight[:, -1]]})
    G.add_residual_connections({'edge_attr': [5, model.convs[1].agg_mlp.lins[0].weight[:, -1].reshape(1, -1).cpu().detach()]})
    G.add_residual_connections({4: [7, model.convs[1].up_mlp.lins[0].weight[:, -8:].T.cpu().detach()]})
    return G


def with_masks(d):
    if not hasattr(d, 'reachable_sp'):
        d.reachable_sp = d.reachable
    if not hasattr(d, 'reachable_bfs'):
        d.reachable_bfs = d.reachable
    return d


class ParallelSetup:
    def __init__(self, device, test_path=None, concat_bfs=True):
        '''concat_bfs: the original data stores x_bfs separately (x = cat[x, x_bfs] as in the notebooks).'''
        self.device = device
        test_path = test_path or os.path.join(BF, 'data', 'test_data.pt')

        def load():
            ds = torch.load(test_path, map_location=device, weights_only=False)
            for d in ds:
                if concat_bfs:
                    d.x = torch.cat([d.x, d.x_bfs], 1)
                with_masks(d)
            return ds
        self.test = load()
        self.corr = load()
        for d in self.corr:  # the notebooks' corruption
            d.x = torch.zeros_like(d.x)
            d.edge_attr = torch.zeros_like(d.edge_attr)
        self.batch = next(iter(pyg.loader.DataLoader(self.test, batch_size=len(self.test)))).to(device)
        self.n_sp = int(self.batch.reachable_sp.sum())
        self.mult = MultiplicativeLoss()
        self.joint = JointLoss([torch.nn.MSELoss(), torch.nn.BCEWithLogitsLoss()], [False, True],
                               weight=torch.tensor([1., 25.], device=device))

    @staticmethod
    def model(state_dict, device):
        m = MinAggGNN(2, 8, 2, 2, edge_dim=1)
        m.load_state_dict(state_dict)
        return m.to(device).eval()

    def metrics(self, out):
        '''(SP multiplicative loss / SP-reachable nodes, BFS accuracy), as in parallel_seeds.ipynb.'''
        b = self.batch
        sp = float(self.mult(out[:, 0][b.reachable_sp].flatten(), b.y[b.reachable_sp]).detach()) / self.n_sp
        acc = float(((out[:, 1].flatten() > 0) == b.reachable_bfs).float().mean())
        return sp, acc

    def disagree_acc(self, out):
        '''BFS accuracy on the nodes where BFS reachability differs from the SP mask, i.e. where the
        "reachable <=> finite distance" shortcut is wrong (None if the sources coincide).'''
        b = self.batch
        dis = b.reachable_sp != b.reachable_bfs
        if not dis.any():
            return None
        return float(((out[:, 1].flatten() > 0) == b.reachable_bfs)[dis].float().mean())

    def model_metrics(self, model):
        with torch.no_grad():
            return self.metrics(model(self.batch.x, self.batch.edge_index, edge_attr=self.batch.edge_attr))

    def circuit_metrics(self, C):
        with torch.no_grad():
            return self.metrics(C.forward(self.batch)), self.metrics(C.ablate_circuit(self.batch))


def scored_graph(S, model, cache_path, methods):
    '''Parallel computation graph of `model` with every method's scores (cached at cache_path).'''
    G = build_parallel_graph(model)
    cache = torch.load(cache_path, weights_only=False) if os.path.exists(cache_path) else {}
    for m in methods:
        if m == 'weight':
            continue
        if m not in cache:
            t = time.time()
            kwargs = {'steps': 20} if m.startswith('EAP-IG') else {}
            G.calculate_scores(S.test, S.corr, S.joint, which=m, key=m, **kwargs)
            cache[m] = {e: G.edges[e][m] for e in G.edges}
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(cache, cache_path)
            print(f'  [{os.path.basename(cache_path)}] scored {m} in {time.time() - t:.1f}s', flush=True)
        for e, v in cache[m].items():
            G.edges[e][m] = v
    return G


def shortcut_indicators(C):
    '''Does the circuit read x_bfs, does output_bfs depend on x_sp, and how much do the SP / BFS parts share?'''
    nodes = set(C.nodes)
    anc_sp = nx.ancestors(C, OUT_SP) if OUT_SP in nodes else set()
    anc_bfs = nx.ancestors(C, OUT_BFS) if OUT_BFS in nodes else set()
    hidden_sp, hidden_bfs = anc_sp - INPUTS, anc_bfs - INPUTS
    return {'uses_x_bfs': any(u in X_BFS for u, _ in C.edges),
            'bfs_reads_x_bfs': bool(anc_bfs & X_BFS),
            'bfs_reads_x_sp': bool(anc_bfs & X_SP),
            'sp_reads_x_bfs': bool(anc_sp & X_BFS),
            'hidden_sp': len(hidden_sp), 'hidden_bfs': len(hidden_bfs),
            'hidden_shared': len(hidden_sp & hidden_bfs)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0
