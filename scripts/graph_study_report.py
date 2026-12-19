"""Tables, figures and RESULTS.md for the graph study, built only from study/runs.

    python -m scripts.graph_study_report --out study

Writes study/tables/runs.csv (one row per run and split, every seed),
study/tables/summary.csv (mean, std and per-seed values per configuration),
study/figures/*.png and study/RESULTS.md. Test columns appear only after the
final phase has run. No number in RESULTS.md is typed by hand.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.graph_features import EDGE_VIEWS  # noqa: E402
from src.study import LR_PARAMS, OOF_FOLDS, RECIPES, RF_PARAMS  # noqa: E402

# Categorical palette (fixed order), text inks and surface.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
SPLIT_COLOR = {"train": BLUE, "validation": ORANGE}
METRICS = ("illicit_f1", "pr_auc", "precision_at_100", "illicit_precision", "illicit_recall", "brier", "ece")
VARIANT_TEXT = {
    "base": "transaction features only (no graph)",
    "structure": "+ 5 structure columns: in/out degree, component size, 2-hop size, PageRank",
    "hop2": "+ 372 chain columns: mean local features of payers and payees, 1 and 2 hops",
    "structure+hop2": "+ structure and chain columns",
    "structure+hop2_shuffled": "+ structure and chain columns from the SHUFFLED graph (control)",
    "emb": "+ 64-d embedding of the selected GNN (out-of-fold on train)",
    "emb_noedges": "+ 64-d embedding of the same network trained WITHOUT edges (control)",
    "structure+hop2+emb": "+ structure, chain columns and GNN embedding",
}
MODEL_TEXT = {"lr": "Logistic regression", "rf": "Random forest", "mlp": "MLP", "gcn": "GCN",
              "sage": "GraphSAGE", "gat": "GAT"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 150,
                     "pdf.fonttype": 42, "ps.fonttype": 42})  # TrueType in PDFs: IEEE rejects Type 3 fonts


# IEEE two-column page: full width (figure*) 7.16 in, one column 3.5 in
IEEE_FULL, IEEE_COL = 7.16, 3.5
SHORT_VARIANT = {"base": "no graph columns", "structure": "+ structure", "hop2": "+ chain",
                 "structure+hop2": "+ structure + chain", "structure+hop2_shuffled": "+ struct. + chain, shuffled",
                 "emb": "+ GNN emb.", "emb_noedges": "+ GNN emb., no edges", "structure+hop2+emb": "+ all three"}


def save_figure(fig, default_path, ieee, name):
    """Default: the screen PNG in study/figures. With ieee (a folder): PDF + 300-dpi PNG for the report."""
    if ieee is None:
        fig.savefig(default_path)
        plt.close(fig)
        return default_path
    ieee = Path(ieee)
    ieee.mkdir(parents=True, exist_ok=True)
    fig.savefig(ieee / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ieee / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return ieee / f"{name}.png"


# ------------------------------------------------------------------- loading

def variant(config):
    name = config["name"]
    for tag in sorted(VARIANT_TEXT, key=len, reverse=True):
        if name.endswith("_" + tag):
            return tag
    return ""


def load(out):
    """One row per run and split (rolling: per run, step and split)."""
    rows = []
    for metrics_path in sorted((out / "runs").rglob("metrics.json")):
        folder = metrics_path.parent
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        training = metrics.get("training", {})
        base = {
            "phase": config["phase"], "config": config["name"], "seed": config["seed"],
            "model": config["model"], "features": config["features"], "edges": config["edges"],
            "recipe": config.get("recipe") or "", "variant": variant(config),
            "extras": "+".join(config["extras"]), "extras_graph": config["extras_graph"] if config["extras"] else "",
            "embedding": (f"{config['embedding']['model']}/{config['embedding']['edges']}"
                          if config["embedding"] else ""),
            "rolling_step": config.get("rolling_step", ""), "n_inputs": config["n_model_inputs"],
            "best_epoch": training.get("best_epoch", ""), "epochs_run": training.get("epochs_run", ""),
            "stopped_early": training.get("stopped_early", ""), "seconds": metrics.get("seconds_total"),
            "smoke_test": config.get("smoke_test", False), "folder": str(folder.relative_to(out)),
        }
        for split in ("train", "validation", "test"):
            if split in metrics:
                rows.append({**base, "split": split, "threshold": metrics[split]["threshold"],
                             **{m: metrics[split].get(m) for m in METRICS}})
    return pd.DataFrame(rows)


def summarise(runs):
    """Mean, std and per-seed values per configuration and split (rolling excluded)."""
    static = runs[runs.phase != "rolling"]
    keys = ["phase", "config", "model", "features", "edges", "recipe", "variant", "split"]
    out = []
    for key, group in static.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["n_seeds"] = group.seed.nunique()
        for m in ("illicit_f1", "pr_auc", "precision_at_100", "brier", "ece"):
            values = group.sort_values("seed")[m].astype(float)
            row[f"{m}_mean"], row[f"{m}_std"] = values.mean(), values.std(ddof=0)
            row[f"{m}_per_seed"] = " / ".join(f"{v:.3f}" for v in values)
        for m in ("best_epoch", "epochs_run"):
            values = pd.to_numeric(group[m], errors="coerce")
            row[f"{m}_mean"] = values.mean()
        row["stopped_early"] = f"{(group.stopped_early == True).sum()}/{len(group)}"  # noqa: E712
        row["seeds"] = " / ".join(str(s) for s in sorted(group.seed))
        out.append(row)
    return pd.DataFrame(out)


def cell(summary, phase, config, split, metric="illicit_f1"):
    hit = summary[(summary.phase == phase) & (summary.config == config) & (summary.split == split)]
    if hit.empty:
        return None
    return hit.iloc[0]


def fmt(row, metric):
    if row is None:
        return "–"
    return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"


# -------------------------------------------------------------------- figures

def fig_learning_curves(out, runs, selected, features, metric, ieee=None):
    """Train vs validation per epoch: reference recipe (top) vs selected recipe (bottom), seed 42.
    ieee: folder for the report version (IEEE full width, no title)."""
    models = ["mlp", "gcn", "sage", "gat"]
    fig, axes = plt.subplots(2, 4, figsize=(IEEE_FULL, 3.9) if ieee else (12, 5.2), sharey=True)
    drawn = False
    for col, model in enumerate(models):
        for row, recipe in enumerate(("reference", selected.get("recipes", {}).get(model))):
            ax = axes[row, col]
            hit = runs[(runs.phase == "recipe") & (runs.model == model) & (runs.features == features)
                       & (runs.recipe == recipe) & (runs.split == "validation")].sort_values("seed")
            if hit.empty or recipe is None:
                ax.set_visible(False)
                continue
            first = hit.iloc[0]
            curve = pd.read_csv(out / first.folder / "curve.csv.gz")
            for split, prefix in (("train", "train"), ("validation", "val")):
                ax.plot(curve.epoch, curve[f"{prefix}_{metric}"], color=SPLIT_COLOR[split], lw=1.6, label=split)
            ax.axvline(first.best_epoch, color=INK2, lw=0.8, ls=":")
            ax.text(first.best_epoch, 0.02, f" best {int(first.best_epoch)}", transform=ax.get_xaxis_transform(),
                    color=INK2, fontsize=7)
            ax.set_title(f"{MODEL_TEXT[model]} · {recipe}", fontsize=7 if ieee else 9, color=INK)
            if col == 0:
                ax.set_ylabel(("loss" if metric == "loss" else "PR-AUC") + ("\n(original recipe)" if row == 0 else "\n(selected recipe)"))
            if row == 1:
                ax.set_xlabel("epoch")
            drawn = True
    if not drawn:
        plt.close(fig)
        return None
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in SPLIT_COLOR.values()]
    fig.legend(handles, ["train", "validation"], loc="upper right", frameon=False, ncol=2)
    if not ieee:
        fig.suptitle(f"Learning curves, {features} features, seed {int(first.seed)}: "
                     f"a widening train–validation gap means overfitting; both still rising means underfitting",
                     fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93 if ieee else 0.95))
    return save_figure(fig, out / "figures" / f"curves_{metric}_{features}.png", ieee,
                       f"appendix_learning_curves_{metric}_{features}")


def fig_fit_gap(out, runs, ieee=None):
    """Train vs validation PR-AUC of every neural run at its chosen epoch.
    ieee: folder for the report version (one IEEE column, no title)."""
    neural = runs[runs.model.isin(["mlp", "gcn", "sage", "gat"]) & runs.phase.isin(["recipe", "edges"])]
    if neural.empty:
        return None
    wide = neural.pivot_table(index=["phase", "config", "seed", "recipe"], columns="split", values="pr_auc").reset_index()
    fig, ax = plt.subplots(figsize=(IEEE_COL, 3.2) if ieee else (5.2, 4.6))
    groups = (("reference recipe", wide.recipe == "reference", GREY),
              ("longer-training recipes", wide.recipe != "reference", BLUE))
    for label, keep, color in groups:
        part = wide[keep]
        ax.scatter(part.train, part.validation, s=14, color=color, alpha=0.75, label=label, edgecolor="white", lw=0.4)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    if ieee:
        ax.text(0.42, 0.36, "train = validation", rotation=41, ha="center", color=INK2, fontsize=7)
    else:
        ax.text(0.97, 0.9, "train = validation", rotation=0, ha="right", color=INK2, fontsize=7, transform=ax.transAxes)
    ax.set_xlabel("train PR-AUC (steps 1–29)")
    ax.set_ylabel("validation PR-AUC (steps 30–34)")
    if not ieee:
        ax.set_title("Over- or underfitting? Far below the line = overfit;\nlow on both axes = underfit",
                     fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=7 if ieee else None)
    fig.tight_layout()
    return save_figure(fig, out / "figures" / "fit_gap.png", ieee, "appendix_fit_gap")


def _dot_panel(ax, rows, labels, metric, reference=None, display=None):
    """Mean ± std (line) and each seed (small dots) per row label. display: tick labels to show
    instead of the raw labels (the raw labels still decide which rows are grey controls)."""
    for i, (label, values) in enumerate(zip(labels, rows)):
        if values is None or len(values) == 0:
            continue
        color = GREY if ("shuffled" in label or "none" in label or "noedges" in label) else BLUE
        mean, std = np.mean(values), np.std(values)
        ax.plot([mean - std, mean + std], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.scatter(values, [i] * len(values), s=10, color=color, alpha=0.5, zorder=3)
        ax.scatter([mean], [i], s=36, color=color, edgecolor="white", lw=1, zorder=4)
    if reference is not None:
        ax.axvline(reference, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(display or labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def fig_edges(out, runs, split, metric, ieee=None):
    """ieee: folder for the report version (IEEE full width, no title)."""
    part = runs[(runs.phase == ("final" if split == "test" else "edges")) & runs.model.isin(["gcn", "sage", "gat"])
                & (runs.split == split) & (runs.variant == "") & (runs.recipe != "reference")]
    if part.empty:
        return None
    views = list(EDGE_VIEWS)
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_FULL, 4.0) if ieee else (11, 5.4), sharex=True)
    for r, features in enumerate(("local", "all")):
        for c, model in enumerate(("gcn", "sage", "gat")):
            ax = axes[r, c]
            sel = part[(part.model == model) & (part.features == features)]
            rows = [sel[sel.edges == v][metric].astype(float).values for v in views]
            none = sel[sel.edges == "none"][metric].astype(float)
            _dot_panel(ax, rows, views, metric, none.mean() if len(none) else None)
            ax.set_title(f"{MODEL_TEXT[model]}, {features} features", fontsize=8 if ieee else 9, color=INK, loc="left")
            if r == 1:
                ax.set_xlabel(f"{split} {metric.replace('_', ' ')}")
    if not ieee:
        fig.suptitle(f"Which way should the graph be read? ({split}; dotted line = no edges; grey = controls)",
                     fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 if ieee else 0.95))
    return save_figure(fig, out / "figures" / f"edges_{split}_{metric}.png", ieee, f"rq3_edges_{split}_{metric}")


def fig_features(out, runs, split, metric, ieee=None):
    """ieee: folder for the report version (IEEE full width, short row labels, no title)."""
    phase = "final" if split == "test" else "features"
    part = runs[(runs.phase == phase) & (runs.split == split) & (runs.variant != "") & (runs.variant != "reference")]
    if part.empty:
        return None
    variants = list(VARIANT_TEXT)
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_FULL, 4.3) if ieee else (12, 5.8), sharey=True)
    for r, features in enumerate(("local", "all")):
        for c, model in enumerate(("lr", "rf", "mlp")):
            ax = axes[r, c]
            sel = part[(part.model == model) & (part.features == features)]
            rows = [sel[sel.variant == v][metric].astype(float).values for v in variants]
            base = sel[sel.variant == "base"][metric].astype(float)
            _dot_panel(ax, rows, variants, metric, base.mean() if len(base) else None,
                       display=[SHORT_VARIANT[v] for v in variants] if ieee else None)
            name = {"lr": "Logistic reg."}.get(model, MODEL_TEXT[model]) if ieee else MODEL_TEXT[model]
            ax.set_title(f"{name}, {features} features", fontsize=8 if ieee else 9, color=INK, loc="left")
            if r == 1:
                ax.set_xlabel(f"{split} {metric.replace('_', ' ')}")
    if not ieee:
        fig.suptitle(f"Same model, with and without graph information ({split}; dotted line = no graph; grey = controls)",
                     fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 if ieee else 0.95))
    return save_figure(fig, out / "figures" / f"features_{split}_{metric}.png", ieee, f"rq2_rq4_features_{split}_{metric}")


def fig_rolling(out, runs):
    part = runs[(runs.phase == "rolling") & (runs.split == "test")]
    if part.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, MAGENTA]
    for color, (name, group) in zip(colors, part.groupby("config", sort=True)):
        steps = group.groupby("rolling_step").illicit_f1.mean()
        ax.plot(steps.index, steps.values, marker="o", ms=4, lw=1.6, color=color, label=name)
    ax.axvline(42.5, color=INK2, lw=0.8, ls=":")
    ax.text(42.6, 0.98, "dark-market shutdown", color=INK2, fontsize=7, transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel("test time step (each scored by a model trained up to t−6)")
    ax.set_ylabel("illicit F1 (mean over seeds)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_title("Rolling retrain on the test steps", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    path = out / "figures" / "rolling_test_f1.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ markdown

def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def results_md(out, runs, summary, selected, figures):
    has_test = (summary.split == "test").any()
    smoke = bool(runs.smoke_test.any())
    lines = ["# Graph study results", ""]
    if smoke:
        lines += ["> **SMOKE TEST OUTPUT.** Few epochs and stand-in splits; these numbers check the pipeline only.", ""]
    lines += [
        "Generated by `python -m scripts.graph_study_report` from `runs/`. Every number is mean ± std over seeds "
        f"{sorted(runs.seed.unique().tolist())}; per-seed values are in `tables/summary.csv` and the appendix.",
        "",
        "## How every configuration is built",
        "",
        "- **Data:** Elliptic, temporal split. Train = steps 1–29, validation = 30–34, test = 35–49. "
        "Unknown-label nodes stay in the graph but add no loss and no metric.",
        "- **Features:** `local` = 93 transaction features; `all` = 93 local + 72 neighbour aggregates "
        "made by the dataset authors. The time step is never a feature.",
        "- **Threshold:** chosen to maximise illicit F1 on validation, then applied unchanged to test.",
        "- **Class imbalance:** inverse-frequency class weights (neural), `class_weight=balanced` (LR, RF).",
        "- **Neural architecture (fixed):** 2 layers, hidden 64, dropout 0.3, ReLU, GAT 4 heads, AdamW, gradient clip 1.0, "
        "full-batch. The best-epoch weights are restored after training.",
        f"- **Logistic regression:** {LR_PARAMS}. **Random forest:** {RF_PARAMS}.",
        f"- **Embeddings:** hidden layer (64 columns) of a GNN. Train nodes are embedded out-of-fold "
        f"({OOF_FOLDS} contiguous groups of train steps, each embedded by a GNN trained without it); validation and "
        "test nodes by the GNN trained on all train steps.",
        "",
        "**Training recipes** (neural models):",
        "",
        md_table(["recipe", "learning rate", "weight decay", "max epochs", "no stop before", "patience", "early stop on"],
                 [[n, r["lr"], r["weight_decay"], r["max_epochs"], r["min_epochs"], r["patience"],
                   "validation F1" if r["stop_metric"] == "f1" else "validation PR-AUC"] for n, r in RECIPES.items()]),
        "",
        "`reference` is the team's original setting. **Edge views** (GNNs):",
        "",
        md_table(["view", "meaning"], [[k, v] for k, v in EDGE_VIEWS.items()]),
        "",
        "**Feature variants** (LR, RF, MLP):",
        "",
        md_table(["variant", "model input"], [[k, v] for k, v in VARIANT_TEXT.items()]),
        "",
        "## Choices made on validation (frozen before test)",
        "",
        "```json", json.dumps({k: v for k, v in selected.items() if not k.endswith("pr_auc")}, indent=2), "```",
        "",
    ]

    # Phase 1
    rec = summary[(summary.phase == "recipe") & (summary.split == "validation")]
    if not rec.empty:
        train = summary[(summary.phase == "recipe") & (summary.split == "train")].set_index("config")
        rows = []
        for _, r in rec.iterrows():
            rows.append([MODEL_TEXT[r.model], r.features, r.recipe, fmt(r, "pr_auc"), fmt(r, "illicit_f1"),
                         f"{train.loc[r.config].pr_auc_mean:.3f}", f"{r.best_epoch_mean:.0f}",
                         f"{r.epochs_run_mean:.0f}", r.stopped_early])
        lines += ["## 1. Training recipe (validation)", "",
                  md_table(["model", "features", "recipe", "val PR-AUC", "val F1", "train PR-AUC", "best epoch",
                            "epochs run", "stopped early"], rows), ""]

    # Phase 2
    edges_rows = []
    for split in ("validation", "test") if has_test else ("validation",):
        phase = "final" if split == "test" else "edges"
        part = summary[(summary.phase == phase) & (summary.split == split) & (summary.variant == "")
                       & (summary.recipe != "reference")]
        for _, r in part.iterrows():
            edges_rows.append([split, MODEL_TEXT[r.model], r.features, r.edges, r.recipe, fmt(r, "illicit_f1"),
                               fmt(r, "pr_auc"), fmt(r, "precision_at_100"), f"{r.best_epoch_mean:.0f}"])
    if edges_rows:
        lines += ["## 2. Edge views", "", md_table(["split", "model", "features", "edges", "recipe", "illicit F1",
                                                     "PR-AUC", "P@100", "best epoch"], edges_rows), ""]

    # Phase 3 with paired lift against the base variant of the same model, features and seed
    lift_rows = []
    for split in ("validation", "test") if has_test else ("validation",):
        phase = "final" if split == "test" else "features"
        part = runs[(runs.phase == phase) & (runs.split == split) & runs.variant.isin(VARIANT_TEXT)]
        for (model, features), group in part.groupby(["model", "features"], sort=False):
            base = group[group.variant == "base"].set_index("seed")
            for v in VARIANT_TEXT:
                sel = group[group.variant == v].set_index("seed")
                if sel.empty:
                    continue
                f1, pr, p100 = (sel[m].astype(float) for m in ("illicit_f1", "pr_auc", "precision_at_100"))
                delta = (f1 - base.illicit_f1.astype(float)).dropna()
                lift_rows.append([split, MODEL_TEXT[model], features, v, f"{f1.mean():.3f} ± {f1.std(ddof=0):.3f}",
                                  "–" if v == "base" else f"{delta.mean():+.3f} ± {delta.std(ddof=0):.3f}",
                                  f"{pr.mean():.3f}", f"{p100.mean():.3f}",
                                  " / ".join(f"{x:.3f}" for x in f1.sort_index())])
    if lift_rows:
        lines += ["## 3. Graph information for feature-only models", "",
                  "Δ F1 is paired: the same model, features and seed, minus the `base` variant.", "",
                  md_table(["split", "model", "features", "variant", "illicit F1", "Δ F1 vs base", "PR-AUC", "P@100",
                            "F1 per seed"], lift_rows), ""]

    # Phase 4: original vs selected recipe on test
    if has_test:
        ref = summary[(summary.phase == "final") & (summary.split == "test") & (summary.recipe == "reference")]
        rows = [[MODEL_TEXT[r.model], r.features, fmt(r, "illicit_f1"), fmt(r, "pr_auc")] for _, r in ref.iterrows()]
        lines += ["## 4. Test: original training recipe (for comparison with section 2)", "",
                  md_table(["model", "features", "illicit F1", "PR-AUC"], rows), ""]

    roll = runs[(runs.phase == "rolling") & (runs.split == "test")]
    if not roll.empty:
        rows = []
        for name, group in roll.groupby("config"):
            pre = group[group.rolling_step.astype(int) < 43].groupby("seed").illicit_f1.mean()
            post = group[group.rolling_step.astype(int) >= 43].groupby("seed").illicit_f1.mean()
            rows.append([name, f"{pre.mean():.3f}", f"{post.mean():.3f}", f"{(pre - post).mean():.3f}"])
        lines += ["## 5. Rolling retrain (test steps; separate protocol)", "",
                  "Each test step t is scored by a model trained on steps 1..t−6 and thresholded on t−5..t−1.", "",
                  md_table(["configuration", "mean F1 steps 35–42", "mean F1 steps 43–49", "drop"], rows), ""]

    lines += ["## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in figures if p] + [""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="study")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    runs = load(out)
    if runs.empty:
        raise SystemExit(f"No finished runs under {out / 'runs'}")
    summary = summarise(runs)
    runs.to_csv(out / "tables" / "runs.csv", index=False)
    summary.to_csv(out / "tables" / "summary.csv", index=False)
    selected_path = out / "selected.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8")) if selected_path.is_file() else {}

    figures = []
    for features in ("all", "local"):
        for metric in ("pr_auc", "loss"):
            figures.append(fig_learning_curves(out, runs, selected, features, metric))
    figures.append(fig_fit_gap(out, runs))
    for split in ("validation", "test"):
        for metric in ("pr_auc", "illicit_f1"):
            figures.append(fig_edges(out, runs, split, metric))
            figures.append(fig_features(out, runs, split, metric))
    figures.append(fig_rolling(out, runs))
    results_md(out, runs, summary, selected, figures)
    print(f"{len(runs)} rows; wrote {out / 'RESULTS.md'} and {sum(p is not None for p in figures)} figures")


if __name__ == "__main__":
    main()
