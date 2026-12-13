"""Regression checks for reproducible plans without real-data training."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from scripts.run_suite import make_plan, complete


class SuiteTests(unittest.TestCase):
    def args(self, **changes):
        args = dict(suite="neural", models=["mlp", "gcn"], features=["local", "all"],
                    edges=["real", "shuffled", "none"], seeds=[42, 43, 44], epochs=200,
                    patience=20, root="data/elliptic", runs="runs", final_test=False, device="cpu")
        args.update(changes)
        return Namespace(**args)

    def test_owned_matrix(self):
        plan = make_plan(self.args())
        self.assertEqual(len(plan), 24)
        self.assertEqual(len({row["name"] for row in plan}), 24)
        self.assertTrue(all("--final-test" not in row["command"] for row in plan))
        self.assertEqual(sum(row["expected"]["model"] == "mlp" for row in plan), 6)
        final = make_plan(self.args(final_test=True))
        self.assertTrue(all("--final-test" in row["command"] for row in final))

    def test_skip_only_matching_completed_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            entry = make_plan(self.args(runs=directory))[0]
            out = Path(entry["output"])
            out.mkdir()
            self.assertFalse(complete(entry))
            (out / "config.json").write_text(json.dumps(entry["expected"]))
            (out / "metrics.json").write_text(json.dumps({"validation": {"illicit_f1": 0.5}, "threshold": 0.5}))
            (out / "per_timestep.csv").write_text("split,step\nvalidation,30\n")
            self.assertFalse(complete(entry))
            (out / "best.pt").write_bytes(b"artifact-presence-only")
            self.assertTrue(complete(entry))
            wrong = dict(entry["expected"], features="all")
            (out / "config.json").write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):
                complete(entry)

    def test_rolling_development_avoids_test(self):
        plan = make_plan(self.args(suite="rolling", models=["gcn"], seeds=[42]))
        self.assertTrue(all(row["expected"]["steps"] == "30-34" for row in plan))

    def test_hybrid_plan_covers_sources_and_forest_artifacts(self):
        plan = make_plan(self.args(suite="hybrid", models=["gcn", "sage", "gat"]))
        self.assertEqual(len(plan), 18)
        self.assertTrue(all(row["expected"]["model"] == "hybrid" for row in plan))
        self.assertTrue(all("--gnn-run" in row["command"] for row in plan))
        self.assertTrue(all(row["expected"]["edge_mode"] == "real" for row in plan))


if __name__ == "__main__":
    unittest.main()
