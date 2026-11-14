import csv
import random
import networkx as nx
import torch
import torch_geometric as pyg
from itertools import product
import ast

alphabet = ["A", "C", "T", "G"]

def random_sequence(length, alphabet=alphabet):
    return "".join(random.choice(alphabet) for _ in range(length))

def random_substitution_matrix(alphabet=alphabet, min_score=-3, max_score=3, gap=-1):
    scoring = {char: {} for char in alphabet}

    for i, a in enumerate(alphabet):
        for j, b in enumerate(alphabet):
            if j < i:
                scoring[a][b] = scoring[b][a]
            elif j == i:
                scoring[a][b] = random.randint(1, max_score)
            else:
                scoring[a][b] = random.randint(min_score, 1)

    scoring["-"] = {char: gap for char in alphabet}
    for char in alphabet:
        scoring[char]["-"] = gap
    scoring["-"]["-"] = 0

    return scoring

def smith_waterman(seq1, seq2, scoring):
    n, m = len(seq1), len(seq2)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    T = [[0] * (m + 1) for _ in range(n + 1)]  # 0=stop, 1=diag, 2=up, 3=left

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = H[i - 1][j - 1] + scoring[seq1[i - 1]][seq2[j - 1]]
            up = H[i - 1][j] + scoring[seq1[i - 1]]["-"]
            left = H[i][j - 1] + scoring["-"][seq2[j - 1]]

            cell = max(0, diag, up, left)
            H[i][j] = cell

            if cell == 0:
                T[i][j] = 0
            elif cell == diag:
                T[i][j] = 1
            elif cell == up:
                T[i][j] = 2
            else:
                T[i][j] = 3

    aln1, aln2 = [], []

    while i > 0 and j > 0 and H[i][j] > 0:
        direction = T[i][j]
        if direction == 1:
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif direction == 2:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        elif direction == 3:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1
        else:
            break

    return "".join(reversed(aln1)), "".join(reversed(aln2)), H

def needleman_wunsch(seq1, seq2, scoring):
    n, m = len(seq1), len(seq2)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    T = [[0] * (m + 1) for _ in range(n + 1)]  # 0=stop, 1=diag, 2=up, 3=left

    for i in range(1, n + 1):
        H[i][0] = H[i - 1][0] + scoring[seq1[i - 1]]["-"]
        T[i][0] = 2
    for j in range(1, m + 1):
        H[0][j] = H[0][j - 1] + scoring["-"][seq2[j - 1]]
        T[0][j] = 3

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = H[i - 1][j - 1] + scoring[seq1[i - 1]][seq2[j - 1]]
            up = H[i - 1][j] + scoring[seq1[i - 1]]["-"]
            left = H[i][j - 1] + scoring["-"][seq2[j - 1]]

            cell = max(diag, up, left)
            H[i][j] = cell

            if cell == diag:
                T[i][j] = 1
            elif cell == up:
                T[i][j] = 2
            else:
                T[i][j] = 3

    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        direction = T[i][j]
        if direction == 1:
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif direction == 2:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        elif direction == 3:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1

    aln1.reverse()
    aln2.reverse()
    return "".join(aln1), "".join(aln2), H

def least_common_subsequence(seq1, seq2):
    n, m = len(seq1), len(seq2)
    H = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                H[i][j] = H[i - 1][j - 1] + 1
            else:
                H[i][j] = max(H[i - 1][j], H[i][j - 1])

    lcs_length = H[n][m]
    lcs = []
    i, j = n, m
    while i > 0 and j > 0:
        if seq1[i - 1] == seq2[j - 1]:
            lcs.append(seq1[i - 1])
            i -= 1
            j -= 1
        elif H[i - 1][j] >= H[i][j - 1]:
            i -= 1
        else:
            j -= 1

    lcs.reverse()
    return "".join(lcs), H

def build_alignment_graph(seq1, seq2):
    """
    Build an alignment graph from two sequences and their alignment.
    
    Args:
        seq1: First sequence (string)
        seq2: Second sequence (string)
    Returns:
        pyg.data.Data object representing the alignment graph
    """
    symbol_to_idx = {ch: i for i, ch in enumerate(["-"] + alphabet)}
    sequence1 = "-" + seq1
    sequence2 = "-" + seq2

    # Create a NetworkX directed graph
    seq1_graph = nx.DiGraph()
    for i, ch in enumerate(sequence1):
        seq1_graph.add_node(i, symbol=ch, x=symbol_to_idx[ch])
    for i in range(len(sequence1) - 1):
        seq1_graph.add_edge(i, i + 1, edge_type=1)

    seq2_graph = nx.DiGraph()
    for j, ch in enumerate(sequence2):
        seq2_graph.add_node(j, symbol=ch, x=symbol_to_idx[ch])
    for j in range(len(sequence2) - 1):
        seq2_graph.add_edge(j, j + 1, edge_type=2)
    
    prod_graph = nx.cartesian_product(seq1_graph, seq2_graph)
    nx.set_node_attributes(prod_graph, 0, "y")
    for (u1, u2), (v1, v2) in product(prod_graph.nodes, prod_graph.nodes):
        if (u1, v1) in seq1_graph.edges and (u2, v2) in seq2_graph.edges:
            prod_graph.add_edge((u1, u2), (v1, v2), edge_type=0)

    data = pyg.utils.from_networkx(prod_graph)
    data.x = data.x.long()
    data.y = data.y.float()
    data.edge_attr = torch.nn.functional.one_hot(data.edge_type, num_classes=3).float()
    data["seq1"] = seq1
    data["seq2"] = seq2
    return data

class AlignmentDataset(pyg.data.InMemoryDataset):
    def __init__(self, root="./alignments.pt", device=torch.device('cpu')):
        super().__init__(root=root)
        data_list = torch.load(root, weights_only=False, map_location=device)
        for data in data_list:
            data.to(device)
        self.data, self.slices = self.collate(data_list)