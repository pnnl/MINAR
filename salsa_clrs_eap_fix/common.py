'''
Shared setup for the SALSA-CLRS circuit rerun: model / computation graph builders
(copied from new_experiments/salsa-clrs_circuits.ipynb cells 1-3), data loading,
cached library scores, and vectorized versions of SALSA-CLRS `calc_metrics`.
'''
import os
import sys

import torch
import torch_scatter

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXPERIMENTS = os.path.abspath(os.path.join(HERE, '..', 'new_experiments'))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..'))
sys.path.append(NEW_EXPERIMENTS)
sys.path.append(os.path.join(NEW_EXPERIMENTS, 'SALSA-CLRS'))

from loguru import logger  # noqa: E402
from baselines.core.models.encoder import Encoder  # noqa: E402
from baselines.core.models.decoder import Decoder  # noqa: E402
from baselines.core.loss import CLRSLoss  # noqa: E402
from salsaclrs import specs  # noqa: E402
from salsaclrs.data import SALSACLRSDataLoader  # noqa: E402
from model.GINE import GINE  # noqa: E402
from EncodeProcessDecode import EncodeProcessDecode  # noqa: E402
from SALSACLRSComputationGraph import SALSACLRSComputationGraph  # noqa: E402  (new version in this folder)

algorithms = ['bfs', 'dfs', 'dijkstra', 'mst_prim', 'bellman_ford', 'articulation_points', 'bridges']
output_types = {
    'bfs' : 'pointer',
    'dfs' : 'pointer',
    'dijkstra' : 'pointer',
    'mst_prim' : 'pointer',
    'bellman_ford' : 'pointer',
    'articulation_points' : 'mask',
    'bridges' : 'edge_mask',
}
accuracy_types = {
    'bfs' : 'node_accuracy',
    'dfs' : 'node_accuracy',
    'dijkstra' : 'node_accuracy',
    'mst_prim' : 'node_accuracy',
    'bellman_ford' : 'node_accuracy',
    'articulation_points' : 'node_accuracy',
    'bridges' : 'edge_accuracy',
}
CORRUPTION_DIRS = {'zero': 'data_corrupted', 'random': 'data_random'}
NUM_SAMPLES = 128            # scoring samples data_0..127
NUM_SAMPLES_EVALUATION = 128 # evaluation samples data_128..255
N_EDGES = 99712

logger.disable('baselines.core.models.encoder')
logger.disable('baselines.core.models.decoder')


def p(*parts):
    return os.path.join(HERE, *parts)


def build_model(seed, device):
    '''Notebook cell 1.'''
    hidden_dim = 128
    encoders = torch.nn.ModuleDict({
        task : Encoder(specs=specs.SPECS[task]) for task in algorithms
    })
    decoders = torch.nn.ModuleDict({
        task : Decoder(specs=specs.SPECS[task],
                       hidden_dim = hidden_dim * 2,
                       no_hint=False) for task in algorithms
    })
    for encoder in encoders.values():
        encoder.to(device)
    for decoder in decoders.values():
        decoder.to(device)
    processor = GINE(3*128, 128, 2, 128, edge_dim=1, aggr='max')
    processor.to(device)
    model = EncodeProcessDecode(encoders, decoders, processor, device=device)
    model_state = torch.load(os.path.join(NEW_EXPERIMENTS, f'checkpoints/model_in_progress_199_seed_{seed}.pt'),
                             map_location=device)
    model.load_state_dict(model_state)
    model.eval()
    model.to(device)
    return model


def build_graph(model):
    '''Notebook cell 3 (graph construction only).'''
    processor = model.processor
    G = SALSACLRSComputationGraph(model, special_modules=['convs.0.lin', 'convs.1.lin'])
    G.add_module('convs.0.lin', processor.convs[0].lin,
                 module_inputs='edge_attr',
                 module_outputs=0,
                 layer=0)
    G.add_module('convs.1.lin', processor.convs[1].lin,
                 module_inputs='edge_attr',
                 module_outputs=2,
                 layer=0)
    G.correct_layers()
    assert G.number_of_edges() == N_EDGES
    return G


def load_samples(task, directory, start, n):
    return [torch.load(os.path.join(NEW_EXPERIMENTS, directory, task, f'data_{i}.pt'), weights_only=False)
            for i in range(start, start + n)]


def scoring_data(task, corruption):
    '''Notebook cell 2: clean / corrupted scoring samples 0..127.'''
    return (load_samples(task, 'data_clean', 0, NUM_SAMPLES),
            load_samples(task, CORRUPTION_DIRS[corruption], 0, NUM_SAMPLES))


def criteria():
    return {algorithm : CLRSLoss(specs=specs.SPECS[algorithm], hidden_loss_type='l2') for algorithm in algorithms}


def eval_batches(task, device, batch_size=32, directory='data_clean'):
    '''
    Notebook cells 9-10: evaluation samples 128..255, batched, with edge_attr set. `directory` selects
    the clean or a corrupted copy (same graphs and lengths, so batches line up with the clean ones).
    '''
    data_list = load_samples(task, directory, NUM_SAMPLES, NUM_SAMPLES_EVALUATION)
    batches = []
    for data in SALSACLRSDataLoader(data_list, batch_size=batch_size, shuffle=False):
        data.to(device)
        if hasattr(data, 'weights'):
            data.edge_attr = data.weights.unsqueeze(1)
        else:
            data.edge_attr = torch.zeros((data.num_edges, 1), device=device)
        data.task = task
        batches.append(data)
    return batches


def library_score_file(seed, corruption):
    name = {'zero': 'G_scores_new', 'random': 'G_random_scores_new'}[corruption]
    return os.path.join(NEW_EXPERIMENTS, 'scored_computation_graphs', f'{name}_model_in_progress_199_seed_{seed}.pt')


# library weight_grad = |gradient summed over samples| = weight_grad with the default abs_mode 'after',
# so it keeps its name; unsuffixed names take |score| after summing, `<method>-per_sample` per sample
LIBRARY_RENAME = {'EAP': 'EAP-lib', 'EAP-IG': 'EAP-IG-lib', 'weight_grad': 'weight_grad'}


def split_score_key(key):
    '''`EAP-IG_bellman_ford` -> (`EAP-IG`, `bellman_ford`); None for non-score keys.'''
    for task in algorithms:
        if key.endswith('_' + task):
            return key[:-len(task) - 1], task
    return None


def rename_library_key(key):
    '''`EAP_bfs` -> `EAP-lib_bfs` etc. for scores computed with the original (library) code.'''
    method, task = split_score_key(key)
    return f'{LIBRARY_RENAME[method]}_{task}'


def apply_scores(G, scores: dict, rename=None):
    '''Set edge score attributes from a `{(u, v): {key: value}}` dict, optionally renaming keys.'''
    for edge, attrs in scores.items():
        for key, value in attrs.items():
            if split_score_key(key) is None:
                continue
            G.edges[edge][rename(key) if rename else key] = value


def load_all_scores(G, seed, corruption):
    '''
    Library scores (cached in new_experiments/, keys renamed to `*-lib`; weight_grad keeps its name) and
    the new scores computed by score_salsa_clrs.py (which also holds library scores where no cache exists).
    `weight_grad`, `EAP`, `EAP-IG`: |sum over samples| (default); `<method>-per_sample`: sum of |score|.
    '''
    lib = library_score_file(seed, corruption)
    if os.path.exists(lib):
        apply_scores(G, torch.load(lib, weights_only=False), rename=rename_library_key)
    new = p('scored', f'G_scores_{corruption}_seed{seed}.pt')
    if os.path.exists(new):
        apply_scores(G, torch.load(new, weights_only=False))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _first_argmax(values, index, dim_size):
    '''Per group, the position of the first element equal to the group max (torch.argmax tie-breaking).'''
    values = values.float()
    group_max = torch_scatter.scatter_max(values, index, dim=0, dim_size=dim_size)[0]
    positions = torch.arange(values.numel(), device=values.device)
    positions = torch.where(values == group_max[index], positions, values.numel())
    return torch_scatter.scatter_min(positions, index, dim=0, dim_size=dim_size)[0]


def fast_metrics(key, preds, batch, type_):
    '''
    Vectorized equivalent of `baselines.core.metrics.calc_metrics(...)[accuracy_type].mean()`
    for the pointer / mask / edge_mask output types: per-graph accuracy averaged over graphs.
    '''
    truth = batch[key]
    preds = preds[key]
    num_graphs = batch.num_graphs
    if type_ == 'pointer':
        src = batch.edge_index[0]
        correct = (_first_argmax(preds, src, batch.num_nodes) == _first_argmax(truth, src, batch.num_nodes)).float()
        per_graph = torch_scatter.scatter_mean(correct, batch.batch, dim=0, dim_size=num_graphs)
    elif type_ == 'mask':
        correct = ((preds.sigmoid() > 0.5).float() == truth.float()).float()
        per_graph = torch_scatter.scatter_mean(correct, batch.batch, dim=0, dim_size=num_graphs)
    elif type_ == 'edge_mask':
        correct = ((preds.sigmoid() > 0.5).float() == truth.float()).float()
        per_graph = torch_scatter.scatter_mean(correct, batch.batch[batch.edge_index[0]], dim=0, dim_size=num_graphs)
    else:
        raise NotImplementedError(type_)
    return per_graph.mean().item()


def compare_data(data, out_model, task):
    '''Notebook cell 10: targets for fidelity are the full model's outputs.'''
    data_compare = data.clone()
    for output in data_compare.outputs:
        if task == 'articulation_points' or task == 'bridges':
            data_compare[output] = out_model[output].detach() > 0
        else:
            data_compare[output] = out_model[output].detach()
    return data_compare


def characterization_score(circuit_fid, ablate_fid, w_circuit=0.5, w_ablate=0.5):
    '''
    Harmonic mean of (1 - Fid^-) and Fid^+. Fixed version of notebook cell 13, which
    returned 0 when circuit_fid == 0, i.e. for a circuit that agrees perfectly with the model.
    '''
    assert w_circuit + w_ablate == 1.0, "Weights must sum to 1."
    if circuit_fid == 1 or ablate_fid == 0:
        return 0.0
    return 1 / (w_circuit / (1-circuit_fid) + w_ablate / ablate_fid)


def characterization_score_notebook(circuit_fid, ablate_fid, w_circuit=0.5, w_ablate=0.5):
    '''Notebook cell 13, verbatim (kept for comparison with the original metrics).'''
    if circuit_fid == 0 or ablate_fid == 0:
        return 0.0
    return 1 / (w_circuit / (1-circuit_fid) + w_ablate / ablate_fid)
