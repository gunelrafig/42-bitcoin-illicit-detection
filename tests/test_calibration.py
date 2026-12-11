import json
import numpy as np
import pytest
from src import ablation as A, calibration as C, plots_calibration as P


def test_ece_perfect_and_overconfident():
    rb = C.reliability_bins([1] * 8 + [0] * 2, [0.8] * 10); assert C.ece_from_bins(rb) == pytest.approx(0)
    rb = C.reliability_bins([1] * 5 + [0] * 5, [0.95] * 10); assert C.ece_from_bins(rb) == pytest.approx(0.45)


def test_p_equal_one_in_last_bin():
    rb = C.reliability_bins([1], [1.0]); assert rb["count"][-1] == 1 and sum(rb["count"]) == 1


def test_temperature_softens_overconfident_and_keeps_ranking():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.05, 0.95, 5000); y = (rng.random(5000) < p_true).astype(int)
    z = np.log(p_true / (1 - p_true)); p = 1 / (1 + np.exp(-3 * z))   # over-confident by x3
    T = C.fit_temperature(y, p); assert 2.5 < T < 3.5
    q = C.apply_temperature(p, T)
    assert C.ece_from_bins(C.reliability_bins(y, q)) < C.ece_from_bins(C.reliability_bins(y, p))
    assert (np.argsort(p) == np.argsort(q)).all()


def _fake_runs(tmp):
    rng = np.random.default_rng(1)
    for name in ["gat_local_real_s42", "gat_all_real_s42", "gat_all_none_s42", "rf_local_s42", "rf_all_s42"]:
        d = tmp / name; d.mkdir(parents=True)
        y = (rng.random(500) < .1).astype(int); p = np.clip(.5 * y + rng.random(500) * .5, 0, 1)
        blk = {"illicit_f1": 0.5, "pr_auc": 0.6, "precision_at_100": 0.7, "brier": .1, "ece": .05,
               "threshold": .4, "reliability": C.reliability_bins(y, p)}
        (d / "metrics.json").write_text(json.dumps({"validation": blk, "test": blk}))
    (tmp / "junk").mkdir()


def test_collect_and_tables(tmp_path):
    _fake_runs(tmp_path); df = A.collect(tmp_path, "validation")
    assert len(df) == 5 and set(df.edges) == {"real", "none", "n/a"}
    t = A.ablation_table(df); assert set(t.model) == {"gat", "rf"} and "delta_all_minus_local" in t
    assert "none" in A.graph_effect_table(df).columns


def test_plots_run(tmp_path):
    _fake_runs(tmp_path)
    assert P.reliability_diagram(tmp_path, "test", out=str(tmp_path / "r.pdf"))
    assert P.ablation_bars(A.ablation_table(A.collect(tmp_path)), out=str(tmp_path / "a.pdf"))


def test_nested_metric_keys_are_found(tmp_path):
    d = tmp_path / "gat_all_real_s42"; d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"validation": {
        "f1": 0.7, "pr_auc": 0.8, "precision_at_k": {"100": 0.9}, "brier": 0.1, "ece": 0.05}}))
    df = A.collect(tmp_path, "validation")
    assert df.loc[0, "illicit_f1"] == 0.7 and df.loc[0, "precision_at_100"] == 0.9
