"""Collect runs/ and build the feature-ablation / calibration tables (Jale).

Layout (CLAUDE.md sec. 7): runs/<model>_<features>_<edges>_s<seed>/{config.json,metrics.json,per_timestep.csv}
Baselines (LR/RF) have no --edges, so their folder may lack the edges part -> edges = "n/a".
metrics.json: {"validation": {...}, "test": {...}} with illicit_f1, pr_auc, precision_at_100, brier, ece, threshold.
If your train.py uses other key names, edit METRICS / _split_block only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

# metrics.json key names are not visible to me; every metric is looked up under these aliases
# (after flattening nested dicts with "_"). Add an alias here if your train.py differs.
ALIASES = {
    "illicit_f1": ("illicit_f1", "f1", "f1_illicit"),
    "pr_auc": ("pr_auc", "average_precision", "auprc"),
    "precision_at_100": ("precision_at_100", "p_at_100", "precision_at_k_100", "precision_at_k_100.0",
                         "precision_at_k_at_100", "p@100", "precision@100"),
    "brier": ("brier", "brier_score"),
    "ece": ("ece", "expected_calibration_error"),
    "threshold": ("threshold", "chosen_threshold"),
}


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "_"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


def _canonical(blk: dict) -> dict:
    flat = _flatten(blk)
    out = dict(flat)
    for name, aliases in ALIASES.items():
        for a in aliases:
            if a in flat:
                out[name] = flat[a]
                break
    return out

RUN_RE = re.compile(r"^(?P<model>[a-z]+)_(?P<features>local|all)(?:_(?P<edges>real|shuffled|none))?_s(?P<seed>\d+)$")
METRICS = ("illicit_f1", "pr_auc", "precision_at_100", "brier", "ece")


def collect(runs_dir="runs", split="validation") -> pd.DataFrame:
    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        m = RUN_RE.match(d.name)
        f = d / "metrics.json"
        if not (m and d.is_dir() and f.exists()):
            continue
        blk = json.loads(f.read_text()).get(split)
        if not blk:
            continue
        rows.append({"model": m["model"], "features": m["features"], "edges": m["edges"] or "n/a",
                     "seed": int(m["seed"]), **_canonical(blk)})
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
