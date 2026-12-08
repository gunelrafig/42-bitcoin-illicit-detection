"""Verify feature subsets, temporal splits and edge shuffling."""

import torch

from src.data import (
    N_LOCAL_FEATURES, PERIODS, load_graphs, prepare_edges, shuffle_edges,
)
from src.reproducibility import DEFAULT_SEEDS, set_seed


EXPECTED = {
    "train": (120804, 140223, 23510, 2871, 94423),
    "validation": (15461, 16620, 2922, 591, 11948),
    "test": (67504, 77512, 15587, 1083, 50834),
}


def main():
    local = load_graphs(feature_set="local")
    full = load_graphs(feature_set="all")
    transaction_ids = []

    for name, (first, last) in PERIODS.items():
        graph = local[name]
        all_features = full[name]

        assert graph.x.shape == (graph.num_nodes, N_LOCAL_FEATURES)
        assert all_features.x.shape == (graph.num_nodes, 165)
        assert torch.equal(graph.x, all_features.x[:, :N_LOCAL_FEATURES])

        for field in (
            "tx_id", "time_step", "edge_index", "y", "labeled_mask"
        ):
            assert torch.equal(graph[field], all_features[field])

        assert graph.time_step.min().item() == first
        assert graph.time_step.max().item() == last
        assert torch.equal(graph.labeled_mask, graph.y >= 0)
        assert torch.isfinite(graph.x).all()
        assert torch.isfinite(all_features.x).all()

        counts = (
            graph.num_nodes,
            graph.num_edges,
            int((graph.y == 0).sum()),
            int((graph.y == 1).sum()),
            int((graph.y == -1).sum()),
        )
        assert counts == EXPECTED[name], (name, counts)

        original_edges = graph.edge_index.clone()

        for seed in DEFAULT_SEEDS:
            shuffled = shuffle_edges(graph, seed)
            repeated = shuffle_edges(graph, seed)

            assert torch.equal(shuffled.edge_index, repeated.edge_index)
            assert torch.equal(graph.edge_index, original_edges)
            assert shuffled.num_edges == graph.num_edges

            source, target = shuffled.edge_index
            assert torch.equal(
                graph.time_step[source],
                graph.time_step[target],
            )

            for direction in (0, 1):
                original_degree = torch.bincount(
                    graph.edge_index[direction],
                    minlength=graph.num_nodes,
                )
                shuffled_degree = torch.bincount(
                    shuffled.edge_index[direction],
                    minlength=graph.num_nodes,
                )
                assert torch.equal(original_degree, shuffled_degree)

        from torch_geometric.utils import is_undirected

        for mode in ("real", "shuffled", "none"):
            prepared = prepare_edges(graph, mode, DEFAULT_SEEDS[0])
            assert torch.equal(graph.edge_index, original_edges)

            for field in ("x", "tx_id", "time_step", "y", "labeled_mask"):
                assert torch.equal(prepared[field], graph[field])

            if mode == "none":
                assert prepared.edge_index.shape == (2, 0)
            else:
                assert is_undirected(
                    prepared.edge_index, num_nodes=prepared.num_nodes
                )
                source, target = prepared.edge_index
                assert torch.equal(
                    prepared.time_step[source],
                    prepared.time_step[target],
                )

        transaction_ids.append(graph.tx_id)
        print(f"{name}: data and shuffle checks passed.")

    ids = torch.cat(transaction_ids)
    assert ids.numel() == 203769
    assert ids.unique().numel() == ids.numel()

    set_seed(42)
    first_sample = torch.rand(5)
    set_seed(42)
    assert torch.equal(first_sample, torch.rand(5))

    print("All data pipeline checks passed.")


if __name__ == "__main__":
    main()
