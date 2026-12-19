"""Collect runs/ and build the feature-ablation / calibration tables (Jale).

Each run folder holds config.json and metrics.json; model, features, edge mode and seed are read from
config.json, so folder names do not matter. Graph-free models (LR, RF, MLP) get edges = "n/a" although
their config says edge_mode "none". Rolling-retrain and hybrid runs are skipped.
metrics.json: {"validation": {...}, "test": {...}} with illicit_f1, pr_auc, precision_at_100, brier, ece, threshold.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = ("illicit_f1", "pr_auc", "precision_at_100", "brier", "ece")
COLUMNS = (*METRICS, "threshold")
GRAPH_FREE = ("lr", "rf", "mlp")


def iter_runs(runs_dir="runs"):
    """Yield one dict per static run: model, features, edges, seed and the parsed metrics.json.

    Everything comes from config.json, so folder names do not matter. Rolling-retrain and hybrid
    runs are skipped; graph-free models get edges = "n/a" (their config says edge_mode "none")."""
    for d in sorted(Path(runs_dir).iterdir()):
        config_path, metrics_path = d / "config.json", d / "metrics.json"
        if not (d.is_dir() and config_path.is_file() and metrics_path.is_file()):
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model = config.get("model")
        if model in (None, "hybrid") or config.get("protocol", "static") != "static":
            continue
        if config.get("features") is None or config.get("seed") is None:
            continue
        edges = "n/a" if model in GRAPH_FREE else config.get("edge_mode", "real")
        yield {"model": model, "features": config["features"], "edges": edges,
               "seed": int(config["seed"]), "name": config.get("name"),
               "metrics": json.loads(metrics_path.read_text(encoding="utf-8"))}


def collect(runs_dir="runs", split="validation") -> pd.DataFrame:
    rows = []
    for run in iter_runs(runs_dir):
        blk = run["metrics"].get(split)
        if not blk:
            continue
        rows.append({"model": run["model"], "features": run["features"], "edges": run["edges"],
                     "seed": run["seed"], **{k: blk.get(k) for k in COLUMNS}})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(["model", "features", "edges"])
    out = g[metrics].agg(["mean", "std"])  # std is the sample std over seeds (ddof=1)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g.size()
    return out.reset_index()


def ablation_table(df: pd.DataFrame, metric="illicit_f1", edges="real") -> pd.DataFrame:
    """Rows = model; columns local(93) / all(165); delta = all - local = what the 72 neighbour
    aggregates add. Uses `edges` runs plus graph-free baselines (edges == 'n/a')."""
    d = df[df.edges.isin([edges, "n/a"])].groupby(["model", "features"])[metric].mean().unstack("features")
    if {"local", "all"} <= set(d.columns):
        d["delta_all_minus_local"] = d["all"] - d["local"]
    return d.reset_index()


def graph_effect_table(df: pd.DataFrame, metric="illicit_f1", features="all") -> pd.DataFrame:
    """Graph ablation for GNNs: real vs shuffled vs none (same features)."""
    d = df[(df.features == features) & (df.edges != "n/a")].groupby(["model", "edges"])[metric].mean().unstack("edges")
    return d.reset_index()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--split", default="validation")
    ap.add_argument("--out", default="report/tables")
    a = ap.parse_args()
    df = collect(a.runs, a.split)
    if df.empty:
        raise SystemExit(f"no runs with a '{a.split}' block in {a.runs}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = summarize(df); s.to_csv(out / f"summary_{a.split}.csv", index=False)
    for m in ("illicit_f1", "pr_auc", "precision_at_100"):
        t = ablation_table(df, m); t.to_csv(out / f"feature_ablation_{m}_{a.split}.csv", index=False)
        (out / f"feature_ablation_{m}_{a.split}.tex").write_text(t.to_latex(index=False, float_format="%.3f"))
    graph_effect_table(df).to_csv(out / f"graph_effect_{a.split}.csv", index=False)
    print(s.to_string())
