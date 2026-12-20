"""Check ranking policy independently of labels, receipts and model training."""
import threading
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from app.service import DemoService

class RankingChecks(unittest.TestCase):
    def service(self):
        service = DemoService.__new__(DemoService)
        service._lock = threading.RLock()
        graph = SimpleNamespace(tx_id=torch.tensor([30, 10, 20]))
        service._graph = lambda features: graph
        def scores(name):
            config = {"model": name, "features": "local"}
            values = np.array([0.8, 0.8, 0.1] if name == "rf" else [0.2, 0.1, 0.95])
            return values, config, {"threshold": 0.56 if name == "rf" else 0.86}, None, False
        service._scores = scores
        return service

    def test_named_model_sort_and_ties(self):
        service = self.service()
        # No labels, database or receipt methods exist on this fixture.
        rf = service.ranked_transactions("rf", "sage", "rf", 3)
        self.assertEqual([r["tx_id"] for r in rf], ["10", "30", "20"])
        sage = service.ranked_transactions("rf", "sage", "sage", 3)
        self.assertEqual([r["tx_id"] for r in sage], ["20", "30", "10"])
        self.assertTrue(all(r["flagged"] for r in rf))

    def test_limit_and_invalid_policy(self):
        service = self.service()
        self.assertEqual(len(service.ranked_transactions("rf", "sage", "rf", 2)), 2)
        with self.assertRaises(ValueError):
            service.ranked_transactions("rf", "sage", "average", 2)
        with self.assertRaises(ValueError):
            service.ranked_transactions("rf", "sage", "rf", 101)

if __name__ == "__main__":
    unittest.main()
