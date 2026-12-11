"""Reliability diagram + feature-ablation bars (Jale). Call from src/plots.py (`make plots`)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ablation import RUN_RE


def reliability_diagram(runs_dir="runs", split="test", features="all", edges="real",
                        models=None, out="report/figures/reliability.pdf"):
    """Seed-pooled reliability curve per model from metrics.json[split]['reliability']
    (requires the summarize() patch in snippets/metrics_reliability_patch.md)."""
    pooled = {}
    for d in sorted(Path(runs_dir).iterdir()):
        m = RUN_RE.match(d.name); f = d / "metrics.json"
        if not (m and f.exists()) or m["features"] != features or (m["edges"] or "n/a") not in (edges, "n/a"):
            continue
        if models and m["model"] not in models:
            continue
        rb = json.loads(f.read_text()).get(split, {}).get("reliability")
        if rb:
            pooled.setdefault(m["model"], []).append(rb)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(3.4, 4.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for name, rbs in sorted(pooled.items()):
        w = np.array([r["count"] for r in rbs], float)
        c = np.array([[0 if v is None else v for v in r["confidence"]] for r in rbs])
        a = np.array([[0 if v is None else v for v in r["accuracy"]] for r in rbs])
        tot = w.sum(0); ok = tot > 0
        cm = (c * w).sum(0)[ok] / tot[ok]; am = (a * w).sum(0)[ok] / tot[ok]
        ax.plot(cm, am, marker="o", ms=3, label=name)
        n = len(tot); axh.step(np.arange(n) / n, tot, where="post")
    ax.set_ylabel("observed illicit rate"); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    axh.set_yscale("log"); axh.set_xlabel("predicted P(illicit)"); axh.set_ylabel("nodes")
    fig.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig); return out


def ablation_bars(table, metric="illicit_f1", out="report/figures/feature_ablation.pdf"):
    x = np.arange(len(table)); w = 0.38
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.bar(x - w / 2, table["local"], w, label="local (93)")
    ax.bar(x + w / 2, table["all"], w, label="all (165)")
    ax.set_xticks(x); ax.set_xticklabels(table["model"]); ax.set_ylabel(metric); ax.legend(fontsize=7)
    fig.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig); return out
