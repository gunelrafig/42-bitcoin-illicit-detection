"""Reliability diagram (Jale). Call from src/plots.py (`make plots`)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ablation import iter_runs


def reliability_diagram(runs_dir="runs", split="test", features="all", edges="real",
                        models=None, out="report/figures/reliability.pdf", configs=None,
                        legend_loc="best"):
    """Seed-pooled reliability curve per model from metrics.json[split]['reliability']
    (written by summarize() in src/metrics.py).

    configs: optional {config name in config.json: legend label}. When given, exactly those
    configurations are drawn, one curve each in the given order, and features/edges/models are
    ignored. Needed for folders that hold several variants of one model (e.g. study/runs/final),
    which the default per-model pooling would merge into one curve."""
    pooled = {}
    for run in iter_runs(runs_dir):
        if configs is not None:
            if run.get("name") not in configs:
                continue
            key = run["name"]
        else:
            if run["features"] != features or run["edges"] not in (edges, "n/a"):
                continue
            if models and run["model"] not in models:
                continue
            key = run["model"]
        rb = run["metrics"].get(split, {}).get("reliability")
        if rb:
            pooled.setdefault(key, []).append(rb)
    order = [c for c in configs if c in pooled] if configs is not None else sorted(pooled)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(3.4, 4.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for key in order:
        rbs, name = pooled[key], (configs[key] if configs is not None else key)
        w = np.array([r["count"] for r in rbs], float)
        c = np.array([[0 if v is None else v for v in r["confidence"]] for r in rbs])
        a = np.array([[0 if v is None else v for v in r["accuracy"]] for r in rbs])
        tot = w.sum(0); ok = tot > 0
        cm = (c * w).sum(0)[ok] / tot[ok]; am = (a * w).sum(0)[ok] / tot[ok]
        ax.plot(cm, am, marker="o", ms=3, label=name)
        n = len(tot); axh.stairs(tot, np.linspace(0, 1, n + 1))
    ax.set_ylabel("observed illicit rate"); ax.set_ylim(0, 1); ax.legend(fontsize=7, loc=legend_loc)
    axh.set_yscale("log"); axh.set_xlabel("predicted P(illicit)"); axh.set_ylabel("nodes")
    fig.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig); return out
