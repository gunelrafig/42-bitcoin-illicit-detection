"""Precision, recall and F1 of the frozen final models, pooled per test period.

The stored final runs report test metrics pooled over steps 35-49 and per-step F1. This script re-runs the
headline final configurations (same specs, seeds and code as `scripts.graph_study --phase final`) and pools the
same predictions separately over steps 35-42 and 43-49. Nothing is selected with these numbers. Each row also
carries the stored overall test F1, so a reader can check that the re-run reproduces the original run
(sklearn models exactly; GPU-trained models up to small numerical differences).

Writes study/runs/period_breakdown/<config>_s<seed>/ and study/tables/period_breakdown.csv.

    python -m scripts.period_breakdown
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from scripts.graph_study import FEATURE_SETS, final_specs, select
from src.data import load_graphs
from src.reproducibility import DEFAULT_SEEDS
from src.study import run_spec

HEADLINE = ("lr_local_base", "lr_all_base", "mlp_local_none", "mlp_all_none", "gcn_local_reversed", "gcn_all_bidir",
            "sage_local_reversed", "sage_all_real", "gat_local_reversed", "gat_all_reversed", "rf_local_base",
            "rf_all_base", "rf_local_hop2", "rf_local_emb", "rf_all_emb")
PERIODS = (("test", "35-49"), ("before_43", "35-42"), ("from_43", "43-49"))
METRICS = ("illicit_precision", "illicit_recall", "illicit_f1", "pr_auc", "precision_at_100")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--out", default="study")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = Path(args.out)
    specs = {s["name"]: s for s in final_specs(select(out, DEFAULT_SEEDS))}
    missing = set(HEADLINE) - set(specs)
    if missing:
        raise SystemExit(f"Unknown configurations: {sorted(missing)}")
    graphs = {f: load_graphs(root=args.root, feature_set=f) for f in FEATURE_SETS}
    rows, cache = [], {}
    for name in HEADLINE:
        for seed in DEFAULT_SEEDS:
            folder = out / "runs" / "period_breakdown" / f"{name}_s{seed}"
            if not (folder / "metrics.json").is_file():
                run_spec(specs[name], graphs[specs[name]["features"]], seed, args.device, folder, cache=cache)
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            stored = json.loads((out / "runs" / "final" / f"{name}_s{seed}" / "metrics.json").read_text(encoding="utf-8"))
            for key, label in PERIODS:
                values = metrics["test"] if key == "test" else metrics["test_by_period"][key]
                rows.append({"config": name, "seed": seed, "period": label, "n_illicit": values["n_illicit"],
                             "n_labelled": values["n_labelled"], **{m: values[m] for m in METRICS},
                             "stored_test_f1": stored["test"]["illicit_f1"] if key == "test" else None})
            print(name, seed, round(metrics["test"]["illicit_f1"], 4), "stored", round(stored["test"]["illicit_f1"], 4),
                  flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "tables" / "period_breakdown.csv", index=False)
    mean = table.groupby(["config", "period"], sort=False)[list(METRICS)].mean().round(3)
    print(mean.to_string())


if __name__ == "__main__":
    main()
