"""Exercise real checkpoint inference on synthetic graphs, never real test data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from app.service import DemoService
from scripts.check_interfaces import make_graph
from src.models import MLP


class DemoTests(unittest.TestCase):
    def test_empty_state(self):
        with tempfile.TemporaryDirectory() as directory:
            service = DemoService(Path(directory) / "runs", data_root=Path(directory) / "missing_data",
                                  db_path=Path(directory) / "demo.sqlite")
            self.assertEqual(service.list_runs(), [])
            self.assertEqual(service.history(), [])
            with self.assertRaises(FileNotFoundError):
                service.list_samples()

    def test_real_scores_cache_and_label_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs" / "mlp_synthetic"
            run.mkdir(parents=True)
            config = dict(model="mlp", features="local", seed=42, edge_mode="real", hidden=8, dropout=0.0)
            model = MLP(93, 8, 0.0)
            torch.save({"model": model.state_dict(), "config": config}, run / "best.pt")
            (run / "config.json").write_text(json.dumps(config))
            (run / "metrics.json").write_text(json.dumps({"threshold": 0.5}))
            service = DemoService(root / "runs", db_path=root / "demo.sqlite")
            graph = make_graph(30, 31)
            tx_id = str(int(graph.tx_id[0]))
            with patch.object(service, "_graph", return_value=graph), \
                    patch.object(service, "_network", return_value="<div>Synthetic test graph</div>"):
                self.assertEqual(len(service.list_runs()), 1)
                a = service.inspect(tx_id, [str(run)], "Mobile payment", 50)
                b = service.inspect(tx_id, [str(run)], "Cash terminal", 500)
                self.assertEqual(a["results"][0]["score"], b["results"][0]["score"])
                self.assertFalse(a["results"][0]["cached"])
                self.assertTrue(b["results"][0]["cached"])
                self.assertEqual(service.reveal(tx_id), "Licit (0)")
                self.assertNotIn("label", a)
                self.assertEqual(len(service.history()), 2)
                self.assertEqual(a["results"][0]["run"], str(run.resolve()))
                self.assertEqual(service.list_samples("unknown"), [str(int(graph.tx_id[2])), str(int(graph.tx_id[5]))])
                receipt = service.analyze(tx_id, [str(run)])
                self.assertEqual(receipt['results'][0]['score'], a['results'][0]['score'])
                self.assertEqual(service.queue_stats()['receipts'], 3)
                self.assertEqual(service.queue_stats()['reviewed'], 0)
                updated = service.mark_reviewed(receipt['receipt_id'])
                self.assertEqual(updated[0][-1], 'reviewed')
                self.assertEqual(service.queue_stats()['reviewed'], 1)
                service.mark_reviewed(receipt['receipt_id'])
                self.assertEqual(service.queue_stats()['reviewed'], 1)
                fresh = DemoService(root / 'runs', db_path=root / 'demo.sqlite')
                self.assertEqual(fresh.review_queue()[0][-1], 'reviewed')
                with self.assertRaises(ValueError):
                    service.mark_reviewed('not-a-receipt')
                with self.assertRaises(ValueError):
                    service.analyze(str(2**80), [str(run)])

                with self.assertRaises(ValueError):
                    service.inspect(tx_id, [str(root / "outside")], "Mobile payment", 50)


if __name__ == "__main__":
    unittest.main()
