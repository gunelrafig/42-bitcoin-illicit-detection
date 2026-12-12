"""Check model interfaces and CLI exports using synthetic data only."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import is_undirected

from scripts import train as cli
from src.data import N_LOCAL_FEATURES, PERIODS, load_graphs, prepare_edges
from src.models import GAT, GCN, MLP, SAGE
from src.training import predict_labelled


def make_graph(first, last):
    """Create three nodes (one per label type) for each synthetic step."""
    steps = torch.arange(first, last + 1).repeat_interleave(3)
    count = steps.numel()
    generator = torch.Generator().manual_seed(first)
    source = torch.arange(0, count, 3)
    graph = Data(
        x=torch.randn(count, N_LOCAL_FEATURES, generator=generator),
        edge_index=torch.stack((source, source + 1)),
        y=torch.tensor([0, 1, -1]).repeat(last - first + 1),
        time_step=steps,
        tx_id=torch.arange(count) + first * 1000,
    )
    graph.labeled_mask = graph.y >= 0
    return graph


class InterfaceChecks(unittest.TestCase):
    def test_embeddings_and_labelled_predictions(self):
        graph = make_graph(30, 31)
        for model_class in (MLP, GCN, SAGE, GAT):
            with self.subTest(model=model_class.__name__):
                model = model_class(in_channels=N_LOCAL_FEATURES)
                captured = []
                handle = model.input_layer.register_forward_hook(
                    lambda module, inputs, output: captured.append(output.detach().clone())
                )
                model.eval()
                with torch.no_grad():
                    embedding = model(graph.x, graph.edge_index, return_emb=True)
                handle.remove()
                self.assertEqual(tuple(embedding.shape), (6, 64))
                self.assertTrue(torch.equal(embedding, captured[0].relu()))
                model.train()
                targets, scores, steps = predict_labelled(model, graph)
                self.assertFalse(model.training)
                np.testing.assert_array_equal(targets, [0, 1, 0, 1])
                np.testing.assert_array_equal(steps, [30, 30, 31, 31])
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_edge_modes_preserve_inputs(self):
        graph = make_graph(1, 2)
        original = graph.edge_index.clone()
        for mode in ("real", "shuffled", "none"):
            prepared = prepare_edges(graph, mode, 42)
            self.assertTrue(torch.equal(graph.edge_index, original))
            self.assertTrue(torch.equal(prepared.y, graph.y))
            self.assertTrue(torch.equal(prepared.x, graph.x))
            self.assertTrue(torch.equal(
                prepared.edge_index, prepare_edges(graph, mode, 42).edge_index
            ))
            if mode == "none":
                self.assertEqual(tuple(prepared.edge_index.shape), (2, 0))
            else:
                self.assertTrue(is_undirected(prepared.edge_index))
                source, target = prepared.edge_index
                self.assertTrue(torch.equal(
                    prepared.time_step[source], prepared.time_step[target]
                ))
        with self.assertRaises(ValueError):
            prepare_edges(graph, "invalid", 42)

    def test_loader_feature_boundary_and_selected_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            ids = [100, 200, 300, 400, 500, 600]
            features = np.tile(np.arange(165, dtype=float), (6, 1))
            pd.DataFrame(np.column_stack((ids, [1, 29, 30, 34, 35, 49], features))).to_csv(
                raw / "elliptic_txs_features.csv", header=False, index=False
            )
            pd.DataFrame({"txId": ids, "class": ["2", "1", "unknown", "1", "2", "1"]}).to_csv(
                raw / "elliptic_txs_classes.csv", index=False
            )
            pd.DataFrame({"txId1": [100], "txId2": [100]}).to_csv(
                raw / "elliptic_txs_edgelist.csv", index=False
            )
            with patch("src.data.EllipticBitcoinDataset"):
                local = load_graphs(directory, splits=("train", "validation"))
                full = load_graphs(directory, feature_set="all", splits=("train",))
                self.assertEqual(tuple(local), ("train", "validation"))
                self.assertEqual(local["train"].num_node_features, 93)
                self.assertEqual(full["train"].num_node_features, 165)
                self.assertEqual(local["train"].x[0, -1].item(), 92)
                self.assertEqual(full["train"].x[0, 93].item(), 93)
                self.assertEqual(local["validation"].y.tolist(), [-1, 1])
                for invalid in ((), ("train", "train"), ("invalid",)):
                    with self.assertRaises(ValueError):
                        load_graphs(directory, splits=invalid)

    def test_cli_exports_and_final_test_gate(self):
        for model in ("mlp", "gcn", "sage"):
            for final_test in (False, True):
                with self.subTest(model=model, final_test=final_test):
                    self.check_cli_run(model, final_test)

    def check_cli_run(self, model, final_test):
        calls = []

        def synthetic_loader(root, feature_set, splits):
            calls.append(tuple(splits))
            return {name: make_graph(*PERIODS[name]) for name in splits}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            argv = ["train", "--model", model, "--device", "cpu", "--epochs", "2",
                    "--hidden", "8", "--output", str(output)]
            if final_test:
                argv.append("--final-test")
            with patch.object(sys, "argv", argv), \
                    patch.object(cli, "load_graphs", side_effect=synthetic_loader), \
                    patch.object(cli, "select_threshold", wraps=cli.select_threshold) as select, \
                    contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            select.assert_called_once()
            self.assertEqual(select.call_args.args[0].shape, (10,))
            expected = ("train", "validation", "test") if final_test else ("train", "validation")
            self.assertEqual(calls, [expected])
            result = json.loads((output / "metrics.json").read_text())
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["data_root"], "data/elliptic")
            self.assertEqual(config["final_test"], final_test)
            self.assertTrue(config["class_weighting"])
            self.assertEqual(result["validation"]["n_labelled"], 10)
            self.assertEqual("test" in result, final_test)
            if final_test:
                self.assertEqual(result["test"]["n_labelled"], 30)
                self.assertEqual(result["test"]["threshold"], result["validation"]["threshold"])
            with (output / "per_timestep.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(row["split"] == "validation" for row in rows), 5)
            self.assertEqual(sum(row["split"] == "test" for row in rows), 15 if final_test else 0)
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "latest.pt").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
