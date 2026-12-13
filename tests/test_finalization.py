"""Frozen test scoring must preserve weights, thresholds and one-shot evidence."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch_geometric.data import Data

from scripts.finalize import evidence, score_frozen
from src.models import MLP, GAT


def source_run(tmp_path):
    source = tmp_path / "validation"
    source.mkdir()
    config = dict(model="mlp", features="local", hidden=8, dropout=0.3,
                  seed=42, edge_mode="real", data_root="unused", final_test=False)
    model = MLP(93, hidden_channels=8)
    torch.save(dict(model=model.state_dict(), config=config), source / "best.pt")
    (source / "config.json").write_text(json.dumps(config))
    (source / "metrics.json").write_text(json.dumps(dict(config=config, threshold=0.37, validation={"illicit_f1": 0.5})))
    (source / "per_timestep.csv").write_text("split,step,n_labelled,n_illicit,illicit_f1,precision_at_20\nvalidation,30,2,1,0.5,0.5\n")
    return source


def test_final_scores_without_refitting_and_reuses_once(tmp_path):
    source = source_run(tmp_path)
    entry = evidence(source)
    graph = Data(x=torch.randn(3, 93), edge_index=torch.tensor([[0, 1], [1, 2]]),
                 y=torch.tensor([0, 1, -1]), time_step=torch.tensor([35, 35, 35]))
    graph.labeled_mask = graph.y >= 0
    out = tmp_path / "final"
    with patch("scripts.finalize.load_graphs", return_value={"test": graph}) as loader:
        score_frozen(entry, out)
        loader.assert_called_once_with(root="unused", feature_set="local", splits=("test",))
        loader.reset_mock()
        score_frozen(entry, out)
        loader.assert_not_called()
    result = json.loads((out / "metrics.json").read_text())
    assert result["threshold"] == 0.37
    assert result["test"]["n_labelled"] == 2
    old = torch.load(source / "best.pt", weights_only=True)["model"]
    new = torch.load(out / "best.pt", weights_only=True)["model"]
    assert all(torch.equal(old[k], new[k]) for k in old)
    assert evidence(source) == entry


def test_changed_source_and_interrupted_attempt_refused(tmp_path):
    source = source_run(tmp_path)
    entry = evidence(source)
    output = tmp_path / "partial"
    output.mkdir()
    with patch("scripts.finalize.load_graphs") as loader:
        with pytest.raises(FileExistsError):
            score_frozen(entry, output)
        (source / "per_timestep.csv").write_text("changed")
        with pytest.raises(ValueError, match="Source changed"):
            score_frozen(entry, tmp_path / "other")
        loader.assert_not_called()


def test_gat_forward_backward_and_empty_edges():
    for edges in (torch.tensor([[0, 1], [1, 2]]), torch.empty((2, 0), dtype=torch.long)):
        model = GAT(93, hidden_channels=8)
        logits = model(torch.randn(3, 93), edges)
        assert logits.shape == (3, 2)
        logits.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("kind", ["lr", "rf", "hybrid"])
def test_sklearn_and_hybrid_frozen_scoring(tmp_path, kind):
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from src.hybrid import hybrid_arrays
    from src.metrics import summarize
    from scripts.train_baselines import illicit_probabilities
    from scripts.train_hybrid import load_gnn

    source = source_run(tmp_path)
    config = json.loads((source / "config.json").read_text())
    config["model"] = kind
    config["edge_mode"] = "none"
    graph = Data(x=torch.randn(5, 93), edge_index=torch.empty((2, 0), dtype=torch.long),
                 y=torch.tensor([0, 1, -1, 0, 1]), time_step=torch.full((5,), 35))
    graph.labeled_mask = graph.y >= 0
    x = graph.x[graph.labeled_mask].numpy()
    y = graph.y[graph.labeled_mask].numpy()
    if kind == "hybrid":
        gnn_dir = tmp_path / "gnn"
        gnn_dir.mkdir()
        gnn_config = dict(config, model="gcn")
        from src.models import GCN
        gnn = GCN(93, hidden_channels=8, dropout=0.3)
        torch.save(dict(model=gnn.state_dict(), config=gnn_config), gnn_dir / "best.pt")
        config.update(gnn_run=str(gnn_dir), gnn_model="gcn")
        frozen_gnn, _ = load_gnn(gnn_dir)
        x, y, _ = hybrid_arrays(frozen_gnn, graph)
    estimator = LogisticRegression() if kind == "lr" else RandomForestClassifier(n_estimators=3, random_state=42)
    estimator.fit(x, y)
    before = illicit_probabilities(estimator, x)
    joblib.dump(dict(model=estimator, config=config), source / "model.joblib")
    (source / "config.json").write_text(json.dumps(config))
    (source / "metrics.json").write_text(json.dumps(dict(config=config, threshold=0.37, validation={"illicit_f1": 0.5})))
    entry = evidence(source)
    output = tmp_path / "final"
    with patch("scripts.finalize.load_graphs", return_value={"test": graph}) as loader, \
         patch.object(type(estimator), "fit", side_effect=AssertionError("Final scoring must not fit")):
        score_frozen(entry, output)
        loader.assert_called_once()
        loader.reset_mock()
        score_frozen(entry, output)
        loader.assert_not_called()
    result = json.loads((output / "metrics.json").read_text())
    assert result["test"] == summarize(y, before, 0.37)
    restored = joblib.load(output / "model.joblib")["model"]
    assert np.array_equal(before, illicit_probabilities(restored, x))
    assert evidence(source) == entry
