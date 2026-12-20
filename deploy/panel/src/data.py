"""Load Elliptic transactions and create separate temporal graphs."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.utils import to_undirected


PERIODS = {
    "train": (1, 29),
    "validation": (30, 34),
    "test": (35, 49),
}

LABELS = {"2": 0, "1": 1, "unknown": -1}
N_LOCAL_FEATURES = 93

EDGE_MODES = {
    "real": "original edges, made undirected",
    "shuffled": "destinations shuffled within each time step, then made undirected",
    "none": "no edges",
}


def load_graphs(root="data/elliptic", feature_set="local", splits=None):
    """Return requested temporal graphs (all splits by default).

    feature_set is "local" (93 features) or "all" (165 features).
    Labels are 0=licit, 1=illicit and -1=unknown.
    Each graph has a labeled_mask for supervised loss and metrics.
    """
    if feature_set not in {"local", "all"}:
        raise ValueError("feature_set must be 'local' or 'all'")
    if splits is None:
        split_names = tuple(PERIODS)
    else:
        split_names = tuple(splits)
        if not split_names or len(set(split_names)) != len(split_names):
            raise ValueError("splits must contain unique split names")
        unknown_splits = set(split_names) - set(PERIODS)
        if unknown_splits:
            raise ValueError(f"Unknown split names: {sorted(unknown_splits)}")

    root = Path(root)

    # Download and extract the CSV files if needed.
    EllipticBitcoinDataset(root=str(root))
    raw = root / "raw"

    features = pd.read_csv(
        raw / "elliptic_txs_features.csv",
        header=None,
    )
    classes = pd.read_csv(
        raw / "elliptic_txs_classes.csv",
        dtype={"class": str},
    )
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")

    tx_ids = pd.Index(features.iloc[:, 0].to_numpy(copy=True))
    if not tx_ids.is_unique:
        raise ValueError("Transaction IDs must be unique")

    time_steps = features.iloc[:, 1].to_numpy(copy=True)
    if not np.isin(time_steps, np.arange(1, 50)).all():
        raise ValueError("Expected time steps from 1 to 49")

    if classes["txId"].duplicated().any():
        raise ValueError("Duplicate transaction IDs in labels")

    split_node_indices = {
        name: np.flatnonzero(
            (time_steps >= PERIODS[name][0])
            & (time_steps <= PERIODS[name][1])
        )
        for name in split_names
    }
    labeled_node_indices = np.concatenate(tuple(split_node_indices.values()))
    requested_tx_ids = tx_ids.take(labeled_node_indices)
    requested_classes = classes.set_index("txId")["class"].reindex(
        requested_tx_ids
    )
    labels = requested_classes.map(LABELS)
    if labels.isna().any():
        raise ValueError("Missing or unrecognized transaction labels")
    labels = labels.to_numpy(dtype=np.int64, copy=True)
    labels_by_node = pd.Series(labels, index=labeled_node_indices)

    all_features = features.iloc[:, 2:].to_numpy(
        dtype=np.float32,
        copy=True,
    )
    if all_features.shape[1] != 165:
        raise ValueError("Expected 165 feature columns")
    if not np.isfinite(all_features).all():
        raise ValueError("Features contain NaN or infinity")

    width = N_LOCAL_FEATURES if feature_set == "local" else 165
    x = all_features[:, :width].copy()

    # Convert transaction IDs into row indices.
    source = tx_ids.get_indexer(edges["txId1"])
    target = tx_ids.get_indexer(edges["txId2"])

    if (source < 0).any() or (target < 0).any():
        raise ValueError("An edge references an unknown transaction")
    if (time_steps[source] != time_steps[target]).any():
        raise ValueError("An edge connects different time steps")

    graphs = {}

    for name in split_names:
        first, last = PERIODS[name]
        selected = (time_steps >= first) & (time_steps <= last)
        node_indices = split_node_indices[name]

        # Each separate graph needs indices starting from zero.
        local_index = np.full(len(tx_ids), -1, dtype=np.int64)
        local_index[node_indices] = np.arange(len(node_indices))

        selected_edges = selected[source] & selected[target]
        edge_index = np.stack([
            local_index[source[selected_edges]],
            local_index[target[selected_edges]],
        ])

        graph = Data(
            x=torch.from_numpy(x[node_indices].copy()),
            edge_index=torch.from_numpy(edge_index),
            y=torch.from_numpy(labels_by_node.loc[node_indices].to_numpy().copy()),
            tx_id=torch.from_numpy(
                tx_ids.to_numpy(dtype=np.int64)[node_indices].copy()
            ),
            time_step=torch.from_numpy(
                time_steps[node_indices].astype(np.int64, copy=True)
            ),
        )
        graph.labeled_mask = graph.y >= 0
        graph.validate(raise_on_error=True)
        graphs[name] = graph

    return graphs


def shuffle_edges(graph, seed):
    """Shuffle destinations within each time step.

    Preserve edge count and directed in/out degrees.
    Parallel edges and self-loops may be introduced.
    Return a copy without changing the input graph.
    """
    if graph.edge_index.device.type != "cpu":
        raise ValueError("Shuffle the graph on CPU before moving it to GPU")

    generator = torch.Generator().manual_seed(seed)
    shuffled = graph.clone()
    source, target = graph.edge_index

    if not torch.equal(
        graph.time_step[source],
        graph.time_step[target],
    ):
        raise ValueError("Edges must stay within a single time step")

    for time_step in graph.time_step.unique(sorted=True):
        positions = torch.where(
            graph.time_step[source] == time_step
        )[0]

        permutation = torch.randperm(
            positions.numel(),
            generator=generator,
        )
        shuffled.edge_index[1, positions] = target[
            positions[permutation]
        ]

    shuffled.validate(raise_on_error=True)
    return shuffled


def prepare_edges(graph, mode, seed):
    """Return a validated graph with the requested undirected edge mode."""
    if mode not in EDGE_MODES:
        raise ValueError(f"mode must be one of {tuple(EDGE_MODES)}")
    if mode == "none":
        result = graph.clone()
        result.edge_index = torch.empty((2, 0), dtype=torch.long, device=graph.edge_index.device)
    else:
        result = shuffle_edges(graph, seed) if mode == "shuffled" else graph.clone()
        result.edge_index = to_undirected(
            result.edge_index, num_nodes=result.num_nodes
        )
    result.validate(raise_on_error=True)
    return result
