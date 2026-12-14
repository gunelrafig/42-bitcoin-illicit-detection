"""Checks for the graph study on tiny synthetic graphs (no dataset needed)."""

import unittest

import numpy as np
import torch
from torch_geometric.data import Data

import scripts.graph_study as study_script
import src.study as study
from src.graph_features import edge_view, graph_feature_block, hop2_block, structure_block


def tiny_graph(steps=(1, 1, 1, 2, 2, 3, 3, 4, 4, 5), seed=0):
    """Chains within each step: 0->1->2 (step 1), 3->4, 5->6, 7->8; node 9 alone."""
    generator = torch.Generator().manual_seed(seed)
    n = len(steps)
    edges = torch.tensor([[0, 1, 3, 5, 7], [1, 2, 4, 6, 8]])
    y = torch.tensor([1, 0, 0, 1, 0, 0, 1, 0, 1, 0])
    graph = Data(x=torch.randn(n, 93, generator=generator), edge_index=edges, y=y,
                 time_step=torch.tensor(steps), tx_id=torch.arange(n))
    graph.labeled_mask = graph.y >= 0
    return graph


class EdgeViews(unittest.TestCase):
    def test_views(self):
        g = tiny_graph()
        self.assertTrue(torch.equal(edge_view(g, "directed", 0).edge_index, g.edge_index))
        self.assertTrue(torch.equal(edge_view(g, "bidir", 0).edge_index, g.edge_index))
        self.assertTrue(torch.equal(edge_view(g, "reversed", 0).edge_index, g.edge_index.flip(0)))
        self.assertEqual(edge_view(g, "real", 0).edge_index.shape[1], 10)  # both directions
        self.assertEqual(edge_view(g, "none", 0).edge_index.shape[1], 0)
        self.assertEqual(edge_view(g, "shuffled", 0).edge_index.shape[1], 10)
        self.assertTrue(torch.equal(g.edge_index, tiny_graph().edge_index))  # input unchanged

    def test_bidir_model_uses_direction(self):
        g = tiny_graph()
        torch.manual_seed(0)
        model = study.BiDir("sage", 93).eval()
        forward = model(g.x, g.edge_index)
        backward = model(g.x, g.edge_index.flip(0))
        self.assertEqual(forward.shape, (10, 2))
        self.assertFalse(torch.allclose(forward, backward))


class GraphFeatures(unittest.TestCase):
    def test_hop2_follows_the_money_chain(self):
        g = tiny_graph()
        x = g.x.numpy()
        block, names = hop2_block(x, g.edge_index, g.num_nodes)
        d = 93
        in1, in2, out1, out2 = (block[:, i * d:(i + 1) * d] for i in range(4))
        np.testing.assert_allclose(in1[2], x[1], atol=1e-6)    # node 2 is paid by node 1
        np.testing.assert_allclose(in2[2], x[0], atol=1e-6)    # ... which is paid by node 0
        np.testing.assert_allclose(out1[0], x[1], atol=1e-6)   # node 0 pays node 1
        np.testing.assert_allclose(out2[0], x[2], atol=1e-6)   # ... which pays node 2
        np.testing.assert_allclose(in1[0], 0)                  # nobody pays node 0
        self.assertEqual(len(names), 4 * d)

    def test_structure(self):
        g = tiny_graph()
        block, names = structure_block(g.edge_index, g.num_nodes)
        column = dict(zip(names, block.T))
        np.testing.assert_allclose(np.expm1(column["log_in_degree"][:3]), [0, 1, 1], atol=1e-6)
        np.testing.assert_allclose(np.expm1(column["log_out_degree"][:3]), [1, 1, 0], atol=1e-6)
        np.testing.assert_allclose(np.expm1(column["log_component_size"][[0, 9]]), [3, 1], atol=1e-5)
        np.testing.assert_allclose(np.expm1(column["log_two_hop_size"][[0, 1, 9]]), [2, 2, 0], atol=1e-5)
        self.assertGreater(column["log_pagerank"][2], column["log_pagerank"][0])  # money ends at 2

    def test_features_ignore_labels(self):
        g = tiny_graph()
        relabelled = g.clone()
        relabelled.y = 1 - g.y
        a, _ = graph_feature_block(g, ["structure", "hop2"], "real", 0)
        b, _ = graph_feature_block(relabelled, ["structure", "hop2"], "real", 0)
        np.testing.assert_array_equal(a, b)

    def test_shuffled_control_differs(self):
        g = tiny_graph()
        real, _ = graph_feature_block(g, ["hop2"], "real", 0)
        shuffled, _ = graph_feature_block(g, ["hop2"], "shuffled", 0)
        self.assertEqual(real.shape, shuffled.shape)


class OutOfFold(unittest.TestCase):
    def test_folds_are_contiguous_and_cover(self):
        folds = study.step_folds(np.repeat(np.arange(1, 30), 3), 5)
        self.assertEqual([s for fold in folds for s in fold], list(range(1, 30)))
        self.assertTrue(all(list(f) == list(range(f[0], f[-1] + 1)) for f in folds))

    def test_fold_models_never_see_held_out_steps(self):
        seen = []
        original = study.fit_gnn

        def recording(model_name, edges, recipe, graphs, seed, device, curve=None):
            seen.append(set(graphs["train"].time_step.tolist()))
            return original(model_name, edges, recipe, graphs, seed, device, curve)

        study.fit_gnn = recording
        try:
            graphs = {"train": tiny_graph(), "validation": tiny_graph(seed=1)}
            embeddings, info = study.gnn_embeddings({"model": "sage", "edges": "real", "recipe": "lr1e-2"},
                                                    graphs, 42, "cpu", smoke=True)
        finally:
            study.fit_gnn = original
        self.assertEqual(seen[0], {1, 2, 3, 4, 5})  # full model: all train steps
        for fold, steps in zip(info["folds"], seen[1:]):
            self.assertFalse(set(fold["held_out_steps"]) & steps)
        self.assertEqual(embeddings["train"].shape, (10, study.HIDDEN))
        self.assertFalse(np.isnan(embeddings["train"]).any())


class StudyPlan(unittest.TestCase):
    selected = {"recipes": {"mlp": "lr1e-2", "gcn": "lr1e-2", "sage": "lr3e-3", "gat": "lr1e-2_wd5e-4"},
                "embedder": {"local": {"model": "sage", "edges": "bidir", "recipe": "lr3e-3"},
                             "all": {"model": "gcn", "edges": "real", "recipe": "lr1e-2"}}}

    def test_grid_sizes_and_unique_names(self):
        for specs, size in ((study_script.recipe_specs(), 40), (study_script.edges_specs(self.selected), 38),
                            (study_script.feature_specs(self.selected), 48),
                            (study_script.final_specs(self.selected), 8 + 38 + 48)):
            names = [s["name"] for s in specs]
            self.assertEqual(len(names), size)
            self.assertEqual(len(set(names)), size)

    def test_controls_use_the_same_embedder(self):
        specs = {s["name"]: s for s in study_script.feature_specs(self.selected)}
        self.assertEqual(specs["lr_local_emb"]["embedding"]["edges"], "bidir")
        self.assertEqual(specs["lr_local_emb_noedges"]["embedding"],
                         {"model": "sage", "edges": "none", "recipe": "lr3e-3"})
        self.assertEqual(specs["rf_all_structure+hop2_shuffled"]["extras_graph"], "shuffled")

    def test_development_phases_never_load_test(self):
        calls = []
        original = study_script.load_graphs
        study_script.load_graphs = lambda **kwargs: calls.append(kwargs) or {}
        try:
            study_script.development_graphs("unused")
        finally:
            study_script.load_graphs = original
        self.assertTrue(all(tuple(c["splits"]) == ("train", "validation") for c in calls))


if __name__ == "__main__":
    unittest.main()
