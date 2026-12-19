"""Graph views and label-free graph features for the graph study.

Two ways to give a model the transaction graph:

1. Edge views for GNNs (edge_view): which way messages travel.
   An Elliptic edge A -> B means an output of A is spent by B (money flows A to B).
   In PyTorch Geometric a message travels source -> target, so with the raw
   directed edges a node hears from the transactions its money came from.

2. Extra columns for feature-only models (graph_feature_block), computed from
   the graph alone, never from labels, so they are available at test time too:
   - "structure": in/out degree, PageRank, weakly connected component size,
     number of distinct 2-hop neighbours.
   - "hop2": mean of the local features of in-neighbours and out-neighbours,
     one and two hops away (4 x 93 columns), the "chain" view of the money flow.

Labels of neighbours are deliberately not used: at validation and test time
no neighbour label is known, so such a feature would differ between training
and scoring.
"""

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components

from src.data import N_LOCAL_FEATURES, prepare_edges, shuffle_edges

EDGE_VIEWS = {
    "none": "no edges (the model sees each transaction alone)",
    "real": "real edges, both directions merged into one undirected edge",
    "shuffled": "edge destinations shuffled within each time step, then undirected (control)",
    "directed": "real edges, money direction only: a node hears from where its money came from",
    "reversed": "real edges, reversed: a node hears from where its money went",
    "bidir": "real edges, both directions kept apart: separate weights for incoming and outgoing",
}

EXTRA_BLOCKS = ("structure", "hop2")


def edge_view(graph, view, seed):
    """Return a copy of graph with the edges for one view.

    For "bidir" the raw directed edges are kept; the BiDir model applies one
    convolution to them and another to the flipped edges.
    """
    if view in ("none", "real", "shuffled"):
        return prepare_edges(graph, view, seed)
    result = graph.clone()
    if view == "reversed":
        result.edge_index = graph.edge_index.flip(0)
    elif view not in ("directed", "bidir"):
        raise ValueError(f"view must be one of {tuple(EDGE_VIEWS)}")
    result.validate(raise_on_error=True)
    return result


def _adjacency(edge_index, num_nodes):
    """Sparse 0/1 matrix A with A[i, j] = 1 for an edge i -> j (duplicates merged)."""
    source, target = edge_index.cpu().numpy()
    matrix = sp.csr_matrix(
        (np.ones(len(source), dtype=np.float32), (source, target)),
        shape=(num_nodes, num_nodes),
    )
    matrix.data[:] = 1.0
    return matrix


def _row_mean(matrix):
    """Row-normalise so that matrix @ x is the mean over a node's neighbours (0 if none)."""
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return sp.diags(scale) @ matrix


def _pagerank(matrix, damping=0.85, iterations=100, tolerance=1e-10):
    """PageRank on the directed graph (power iteration; dangling mass spread evenly)."""
    n = matrix.shape[0]
    out_degree = np.asarray(matrix.sum(axis=1)).ravel()
    transition = (sp.diags(np.divide(1.0, out_degree, out=np.zeros_like(out_degree), where=out_degree > 0)) @ matrix).T.tocsr()
    rank = np.full(n, 1.0 / n)
    dangling = out_degree == 0
    for _ in range(iterations):
        new = damping * (transition @ rank + rank[dangling].sum() / n) + (1 - damping) / n
        if np.abs(new - rank).sum() < tolerance:
            return new
        rank = new
    return rank


def structure_block(edge_index, num_nodes):
    """Label-free structural columns (log-scaled counts, PageRank x n)."""
    out_adj = _adjacency(edge_index, num_nodes)
    undirected = ((out_adj + out_adj.T) > 0).astype(np.float32)
    in_degree = np.asarray(out_adj.sum(axis=0)).ravel()
    out_degree = np.asarray(out_adj.sum(axis=1)).ravel()
    _, component = connected_components(undirected, directed=False)
    component_size = np.bincount(component)[component]
    two_hop = ((undirected @ undirected + undirected) > 0).astype(np.float32)
    two_hop.setdiag(0)
    two_hop.eliminate_zeros()
    n_two_hop = np.asarray(two_hop.sum(axis=1)).ravel()
    pagerank = _pagerank(out_adj) * num_nodes  # 1.0 = average node, independent of graph size
    columns = np.column_stack([
        np.log1p(in_degree),
        np.log1p(out_degree),
        np.log1p(component_size),
        np.log1p(n_two_hop),
        np.log(pagerank),
    ])
    names = ["log_in_degree", "log_out_degree", "log_component_size", "log_two_hop_size", "log_pagerank"]
    return columns.astype(np.float32), names


def hop2_block(x_local, edge_index, num_nodes):
    """Mean local features over in- and out-neighbours, 1 and 2 hops (the money chain)."""
    out_adj = _adjacency(edge_index, num_nodes)
    from_parents = _row_mean(out_adj.T.tocsr())  # row i averages the nodes that pay into i
    from_children = _row_mean(out_adj)            # row i averages the nodes that i pays into
    in1 = from_parents @ x_local
    in2 = from_parents @ in1
    out1 = from_children @ x_local
    out2 = from_children @ out1
    names = [f"{prefix}_{i}" for prefix in ("in1", "in2", "out1", "out2") for i in range(x_local.shape[1])]
    return np.hstack([in1, in2, out1, out2]).astype(np.float32), names


def graph_feature_block(graph, blocks, graph_source, seed):
    """Extra columns for every node of one temporal graph.

    graph_source is "real" (true directed edges) or "shuffled" (destinations
    shuffled within each step: same degrees, random partners; the control).
    """
    if graph_source == "real":
        edges = graph.edge_index
    elif graph_source == "shuffled":
        edges = shuffle_edges(graph.cpu(), seed).edge_index
    else:
        raise ValueError("graph_source must be 'real' or 'shuffled'")
    num_nodes = graph.num_nodes
    x_local = graph.x[:, :N_LOCAL_FEATURES].cpu().numpy().astype(np.float32)
    parts, names = [], []
    for block in blocks:
        if block == "structure":
            columns, block_names = structure_block(edges, num_nodes)
        elif block == "hop2":
            columns, block_names = hop2_block(x_local, edges, num_nodes)
        else:
            raise ValueError(f"Unknown block {block!r}; choose from {EXTRA_BLOCKS}")
        parts.append(columns)
        names += [f"{graph_source}:{name}" for name in block_names]
    if not parts:
        return np.empty((num_nodes, 0), dtype=np.float32), []
    block = np.hstack(parts)
    if not np.isfinite(block).all():
        raise FloatingPointError("Graph features contain NaN or infinity")
    return block, names


def as_tensor(array, device):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)
