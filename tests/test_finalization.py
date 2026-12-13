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
