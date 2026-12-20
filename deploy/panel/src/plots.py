"""Report figures and tables, built only from run folders (CLAUDE.md section 7).

Reads config.json, metrics.json and per_timestep.csv of every run and writes
PNG figures plus results.csv / results.md (mean ± std over seeds). Figures
whose runs are missing are skipped, so it works on a partial sweep.

    python -m src.plots --runs runs --output report/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.shift import SHIFT_STEP  # noqa: E402
from src.plots_calibration import reliability_diagram  # noqa: E402

# Fixed colour per model (colour follows the entity in every figure).
MODEL_COLORS = {
    "rf": "#257de0", "lr": "#f47230", "mlp": "#00b894", "gcn": "#f2a600",
    "sage": "#ee7fac", "gat": "#008a17", "hybrid (gcn)": "#6a4ce2",
    "hybrid (sage)": "#ec4647", "hybrid (gat)": "#8a8a8a", "hybrid (mlp)": "#b0b0b0",
}
MODEL_ORDER = list(MODEL_COLORS)
GROUP_COLORS = ["#257de0", "#f47230", "#00b894"]  # first three slots: safe for any pairing
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = ["illicit_f1", "illicit_precision", "illicit_recall", "accuracy",
           "pr_auc", "precision_at_50", "precision_at_100", "precision_at_200",
           "precision_at_500", "brier", "ece"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "figure.constrained_layout.use": True,
})


def accuracy(summary):
    """Accuracy recovered exactly from precision, recall and the counts."""
    n, positives = summary["n_labelled"], summary["n_illicit"]
    if summary["illicit_precision"] == 0:
        return None  # no true positive: the number of false alarms is unknown
    true_pos = summary["illicit_recall"] * positives
    false_pos = true_pos / summary["illicit_precision"] - true_pos
    true_neg = (n - positives) - false_pos
    return float((true_pos + true_neg) / n)


def load_runs(runs_dir):
    """One dict per run folder that has config.json and metrics.json."""
    runs = []
    for folder in sorted(Path(runs_dir).iterdir()):
        config_path, metrics_path = folder / "config.json", folder / "metrics.json"
        if not (config_path.is_file() and metrics_path.is_file()):
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        model = config["model"]
        if model == "hybrid":
            model = f"hybrid ({config['gnn_model']})"
        steps_path = folder / "per_timestep.csv"
        runs.append({
            "name": folder.name,
            "protocol": config.get("protocol", "static"),
            "model": model,
            "features": config.get("features"),
            "edges": config.get("edge_mode", "none"),
            "seed": config.get("seed"),
            "config": config,
            "metrics": metrics,
            "steps": pd.read_csv(steps_path) if steps_path.is_file() else None,
        })
    return runs


def summary_rows(runs):
    """Long table: one row per static run and split with every metric."""
    rows = []
    for run in runs:
        if run["protocol"] != "static":
            continue
        for split in ("validation", "test"):
            summary = run["metrics"].get(split)
            if summary is None:
                continue
            rows.append({
                "model": run["model"], "features": run["features"], "edges": run["edges"],
                "seed": run["seed"], "split": split,
                **{key: summary.get(key) for key in METRICS if key != "accuracy"},
                "accuracy": accuracy(summary),
                "random_precision": summary.get("random_precision"),
            })
    return pd.DataFrame(rows)


def results_table(table):
    """Mean ± std over seeds per model, features and edges (test, with validation F1)."""
    if table.empty or "test" not in set(table["split"]):
        return None
    keys = ["model", "features", "edges"]
    test = table[table["split"] == "test"].groupby(keys)
    mean, std = test[METRICS].mean(), test[METRICS].std(ddof=1)
    out = pd.DataFrame(index=mean.index)
    out["seeds"] = test.size()
    validation = table[table["split"] == "validation"].groupby(keys)["illicit_f1"]
    out["validation_f1_mean"] = validation.mean()
    for metric in METRICS:
        out[f"{metric}_mean"], out[f"{metric}_std"] = mean[metric], std[metric]
    out = out.reset_index()
    out["order"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return out.sort_values(["order", "features", "edges"]).drop(columns="order")


def write_markdown(results, path):
    """Readable Markdown version of the results table."""
    shown = ["illicit_f1", "illicit_precision", "illicit_recall", "accuracy",
             "pr_auc", "precision_at_100", "brier", "ece"]
    header = ["Model", "Features", "Edges", "Val F1", "Test F1", "Precision", "Recall",
              "Accuracy", "PR-AUC", "P@100", "Brier", "ECE"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, row in results.iterrows():
        cells = [row["model"], row["features"], row["edges"], f"{row['validation_f1_mean']:.3f}"]
        for metric in shown:
            mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
            cells.append("–" if pd.isna(mean) else f"{mean:.3f} ± {0 if pd.isna(std) else std:.3f}")
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    note = ("\nTest split (steps 35-49), mean ± sample std over seeds. Threshold chosen on "
            "validation. Accuracy is recovered from precision, recall and counts.\n")
    Path(path).write_text("\n".join(lines) + "\n" + note, encoding="utf-8")


MODEL_LABELS = {
    "rf": "Random Forest", "lr": "Logistic Regression", "mlp": "MLP (no graph)",
    "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT",
    "hybrid (gcn)": "RF + GCN embeddings", "hybrid (sage)": "RF + GraphSAGE embeddings",
    "hybrid (gat)": "RF + GAT embeddings", "hybrid (mlp)": "RF + MLP embeddings",
}
EXPECTED_SEEDS = 3  # captions say "3 seeds" (src.reproducibility.DEFAULT_SEEDS)
SEEDS_NOTE = "Bars and lines = mean of 3 seeds; whiskers / bands = spread (std) between seeds."
EDGE_LABELS = {
    "real": "real edges, both directions (true money flows)",
    "directed": "real edges, money direction only (from sources)",
    "reversed": "real edges, reversed direction (from destinations)",
    "shuffled": "shuffled edges (same number of links, random partners)",
    "none": "no edges (graph removed)",
}
FEATURE_LABELS = {"local": "local features only (93)", "all": "local + neighbour summaries (165)"}
# Fixed colour per edge mode / feature set, so a setting keeps its colour in every figure.
SETTING_COLORS = {"real": "#257de0", "shuffled": "#f47230", "none": "#00b894", "directed": "#f2a600",
                  "reversed": "#6a4ce2", "local": "#257de0", "all": "#f47230"}


def label(model):
    return MODEL_LABELS.get(model, model)


def save(fig, output, name):
    fig.savefig(Path(output) / f"{name}.png")
    plt.close(fig)
    print(f"  {name}.png")


def headline(fig, title, subtitle):
    """Bold title plus a one-line 'how to read this' subtitle above the plot area."""
    fig.suptitle(f"{title}\n", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 1.0, subtitle, ha="left", va="top", fontsize=9.5, color=MUTED,
             transform=fig.transFigure + matplotlib.transforms.ScaledTranslation(0, -0.30, fig.dpi_scale_trans))


def shift_line(ax, with_label=True):
    ax.axvline(SHIFT_STEP - 0.5, color=TEXT, linestyle="--", linewidth=1.2,
               label="step 43: dark market shut down" if with_label else None)


def random_line(ax, value):
    ax.axhline(value, color=MUTED, linestyle=":", linewidth=1.5,
               label=f"random guess ({value:.1%} of test cases are illicit)")


def model_legend(fig, models, extra=()):
    handles = [matplotlib.patches.Patch(color=MODEL_COLORS.get(m, MUTED), label=label(m)) for m in models]
    fig.legend(handles=[*handles, *extra], loc="outside lower center", ncol=min(5, len(handles) + len(extra)),
               fontsize=9)


def bar_panel(ax, models, means, stds, ylabel, title=None, ylim=1.08):
    positions = np.arange(len(models))
    ax.bar(positions, means, yerr=stds, color=[MODEL_COLORS.get(m, MUTED) for m in models], width=0.65,
           capsize=3, error_kw={"elinewidth": 1, "ecolor": TEXT}, edgecolor="white", linewidth=2)
    for x, value, spread in zip(positions, means, stds):
        top = value + (0 if pd.isna(spread) else spread)
        ax.text(x, top + ylim * 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(positions, [label(m) for m in models], rotation=25, ha="right")
    ax.set_ylim(0, ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if title:
        ax.set_title(title, loc="left", fontsize=10.5)


def pick(results, **where):
    part = results
    for key, value in where.items():
        part = part[part[key].isin(value if isinstance(value, (list, tuple)) else [value])]
    return part


def main_setting(results, hybrids=False):
    """One row per model and features: real edges, or no edges for LR/RF."""
    part = results[(results["edges"] == "real") | results["model"].isin(["lr", "rf"])]
    return part if hybrids else part[~part["model"].str.startswith("hybrid")]


def fig_models(results, output, random_precision):
    """RQ1: every model on local features (graph models with real edges)."""
    part = main_setting(pick(results, features="local"))
    if part.empty:
        return
    models = list(part["model"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    panels = (("illicit_f1", "Illicit F1 (higher = better)", "Overall detection quality"),
              ("pr_auc", "PR-AUC (higher = better)", "Ranking quality at every threshold"),
              ("precision_at_100", "Precision@100 (higher = better)", "Share illicit in the 100 most suspicious"))
    for ax, (metric, ylabel, title) in zip(axes, panels):
        bar_panel(ax, models, part[f"{metric}_mean"], part[f"{metric}_std"], ylabel, title)
        if metric != "illicit_f1":
            random_line(ax, random_precision)
    extra = [matplotlib.lines.Line2D([], [], color=MUTED, linestyle=":", linewidth=1.5,
                                     label=f"random guess ({random_precision:.1%} illicit)")]
    model_legend(fig, models, extra)
    headline(fig, "RQ1 · Do graph models beat feature-only models?",
             "Test steps 35–49, local features; graph models use the real transaction graph. " + SEEDS_NOTE)
    save(fig, output, "rq1_models")


def fig_accuracy_vs_f1(results, output):
    """Why accuracy is not used: it stays high even for weak models."""
    part = main_setting(pick(results, features="local"))
    part = part[part["accuracy_mean"].notna()]
    if part.empty:
        return
    models = list(part["model"])
    metrics = (("accuracy", "Accuracy"), ("illicit_f1", "Illicit F1"), ("pr_auc", "PR-AUC"))
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(models) + 3), 4.4))
    width = 0.8 / len(metrics)
    for index, (metric, name) in enumerate(metrics):
        x = np.arange(len(models)) + (index - 1) * width
        ax.bar(x, part[f"{metric}_mean"], width, yerr=part[f"{metric}_std"], color=GROUP_COLORS[index],
               label=name, capsize=2, error_kw={"elinewidth": 1, "ecolor": TEXT}, edgecolor="white", linewidth=2)
        for xi, value, spread in zip(x, part[f"{metric}_mean"], part[f"{metric}_std"].fillna(0)):
            ax.text(xi, value + spread + 0.015, f"{value:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(np.arange(len(models)), [label(m) for m in models], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score on test steps (higher = better)")
    ax.grid(axis="x", visible=False)
    fig.legend(title="Metric", loc="outside lower center", ncol=3)
    headline(fig, "Why we don't report accuracy",
             "About 9 in 10 labelled transactions are licit, so accuracy stays high even when few illicit ones are caught.")
    save(fig, output, "metrics_accuracy_vs_f1")


def grouped_bars(results, output, name, title, subtitle, models, group_key, groups, legend_title,
                 metric="illicit_f1", ylabel="Illicit F1 on test (higher = better)"):
    part = pick(results, model=models)
    if part.empty:
        return
    models = [m for m in models if m in set(part["model"])]
    groups = [g for g in groups if g in set(part[group_key])]
    if len(groups) < 2:
        return
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(models) + 4), 4.4))
    width = 0.8 / len(groups)
    labels = EDGE_LABELS if group_key == "edges" else FEATURE_LABELS
    for index, group in enumerate(groups):
        rows = [part[(part["model"] == m) & (part[group_key] == group)] for m in models]
        means = [r[f"{metric}_mean"].iloc[0] if len(r) else np.nan for r in rows]
        stds = [r[f"{metric}_std"].iloc[0] if len(r) else np.nan for r in rows]
        x = np.arange(len(models)) + (index - (len(groups) - 1) / 2) * width
        ax.bar(x, means, width, yerr=stds, label=labels[group], color=SETTING_COLORS[group], capsize=3,
               error_kw={"elinewidth": 1, "ecolor": TEXT}, edgecolor="white", linewidth=2)
        for xi, value, spread in zip(x, means, stds):
            if not np.isnan(value):
                ax.text(xi, value + (0 if np.isnan(spread) else spread) + 0.015, f"{value:.2f}",
                        ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(models)), [label(m) for m in models])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    fig.legend(title=legend_title, loc="outside lower center", ncol=2 if group_key == "edges" else len(groups))
    headline(fig, title, subtitle)
    save(fig, output, name)


def fig_hybrid(results, output, edges="real", name="rq4_hybrid"):
    """RQ4: RF alone vs GNN alone vs hybrid, per GNN; GNNs and hybrids use the given edge mode."""
    hybrids = results[results["model"].str.startswith("hybrid") & (results["edges"] == edges)]
    gnns = list(dict.fromkeys(m.split("(")[1].rstrip(")") for m in hybrids["model"]))
    if not gnns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    shown = []
    for ax, features in zip(axes, ("local", "all")):
        models, means, stds = [], [], []
        for model in ["rf", *gnns, *[f"hybrid ({g})" for g in gnns]]:
            rows = pick(results, model=model, features=features)
            if model != "rf":
                rows = rows[rows["edges"] == edges]
            if len(rows):
                models.append(model)
                means.append(rows["illicit_f1_mean"].iloc[0])
                stds.append(rows["illicit_f1_std"].iloc[0])
        if models:
            bar_panel(ax, models, means, stds, "Illicit F1 on test (higher = better)", FEATURE_LABELS[features])
            shown += [m for m in models if m not in shown]
    model_legend(fig, shown)
    headline(fig, "RQ4 · Does adding GNN embeddings to Random Forest help?",
             "Hybrid = Random Forest on the features + the frozen GNN's hidden layer. "
             f"GNNs use {EDGE_LABELS[edges]}. Mean of 3 seeds; whiskers = std.")
    save(fig, output, name)


def mean_steps(runs, model, features, edges, protocol="static", column="illicit_f1"):
    frames = [
        run["steps"][run["steps"]["split"] == "test"][["step", column]]
        for run in runs
        if run["model"] == model and run["features"] == features and run["edges"] == edges
        and run["protocol"] == protocol and run["steps"] is not None
    ]
    if not frames or all(frame.empty for frame in frames):
        return None
    return pd.concat(frames).groupby("step")[column].agg(["mean", "std"])


def illicit_counts(runs):
    for run in runs:
        if run["steps"] is not None and (run["steps"]["split"] == "test").any():
            test = run["steps"][run["steps"]["split"] == "test"]
            return test.set_index("step")["n_illicit"]
    return None


def fig_per_step(runs, output):
    """RQ5: per-step test F1 for every static model, with illicit counts below."""
    counts = illicit_counts(runs)
    if counts is None:
        return
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.2]})
    for model in MODEL_ORDER:
        series = mean_steps(runs, model, "local", "none" if model in ("lr", "rf") else "real")
        if series is not None:
            top.plot(series.index, series["mean"], marker="o", markersize=5,
                     color=MODEL_COLORS[model], label=label(model))
    top.set_ylim(0, 1.05)
    top.set_ylabel("Illicit F1 in that step\n(higher = better)")
    shift_line(top)
    fig.legend(*top.get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=9)
    bottom.bar(counts.index, counts.values, color=MUTED, edgecolor="white", linewidth=1.5,
               label="illicit transactions in the step")
    for step, value in counts.items():
        bottom.text(step, value, str(int(value)), ha="center", va="bottom", fontsize=7.5)
    bottom.set_ylabel("Illicit cases")
    bottom.set_ylim(0, counts.max() * 1.3)
    bottom.set_xlabel("Time step (each step ≈ 2 weeks)")
    shift_line(bottom, with_label=False)
    bottom.set_xticks(counts.index)
    bottom.legend(loc="upper right", fontsize=8.5)
    headline(fig, "RQ5 · What happens after the dark market shut down at step 43?",
             "Top: test F1 per time step (local features, mean of 3 seeds). "
             "Bottom: how many illicit transactions each step has.")
    save(fig, output, "rq5_per_step_f1")


def fig_rolling(runs, output):
    """RQ5: static vs rolling retrain for each model that has rolling runs."""
    rolled = sorted({(r["model"], r["features"], r["edges"]) for r in runs if r["protocol"] == "rolling"})
    if not rolled:
        return
    fig, axes = plt.subplots(len(rolled), 2, figsize=(13, 3.6 * len(rolled) + 0.8), squeeze=False, sharex=True)
    protocols = (("static", GROUP_COLORS[0], "static: trained once on steps 1–29"),
                 ("rolling", GROUP_COLORS[1], "rolling: retrained for each step t on steps 1…t−6"))
    for row, (model, features, edges) in enumerate(rolled):
        static_edges = "none" if model in ("rf", "lr") else edges
        for col, (column, ylabel) in enumerate((("illicit_f1", "Illicit F1 in that step\n(higher = better)"),
                                                ("precision_at_20", "Precision@20 in that step\n(higher = better)"))):
            ax = axes[row][col]
            for protocol, color, name in protocols:
                series = mean_steps(runs, model, features, static_edges if protocol == "static" else edges,
                                    protocol, column)
                if series is not None:
                    ax.plot(series.index, series["mean"], marker="o", markersize=5, color=color,
                            label=name if (row, col) == (0, 0) else None)
                    spread = series["std"].fillna(0)
                    ax.fill_between(series.index, series["mean"] - spread, series["mean"] + spread,
                                    color=color, alpha=0.15, linewidth=0)
            shift_line(ax, with_label=(row, col) == (0, 0))
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(ylabel)
            metric_name = "Illicit F1" if col == 0 else "Precision@20 (share illicit in 20 most suspicious)"
            ax.set_title(f"{label(model)}, {FEATURE_LABELS[features]} · {metric_name}", loc="left", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Test time step")
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    headline(fig, "RQ5 · Does retraining on fresher data recover performance after step 43?",
             "Rolling uses labels up to 6 steps before the scored step (labels arrive late). "
             "Lines = mean of 3 seeds, bands = spread.")
    save(fig, output, "rq5_rolling_vs_static")


def fig_precision_at_k(results, output, random_precision):
    """RQ6: analyst view, precision of the top-k ranked transactions."""
    part = main_setting(pick(results, features="local"))
    ks = [50, 100, 200, 500]
    if part.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for _, row in part.iterrows():
        ax.plot(ks, [row[f"precision_at_{k}_mean"] for k in ks], marker="o", markersize=6,
                color=MODEL_COLORS.get(row["model"], MUTED), label=label(row["model"]))
    random_line(ax, random_precision)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("k = number of top-ranked transactions an analyst reviews")
    ax.set_ylabel("Share that is truly illicit\n(higher = better)")
    fig.legend(loc="outside lower center", ncol=5, fontsize=9)
    headline(fig, "RQ6 · If an analyst checks the k most suspicious transactions, how many are illicit?",
             "Precision@k on test steps 35–49, local features, mean of 3 seeds.")
    save(fig, output, "rq6_precision_at_k")


def fig_calibration(results, output):
    part = main_setting(pick(results, features="local"))
    if part.empty:
        return
    models = list(part["model"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    panels = (("brier", "Brier score (lower = better)", "Brier: mean squared error of the risk score"),
              ("ece", "ECE (lower = better)", "ECE: gap between predicted risk and real illicit rate"))
    for ax, (metric, ylabel, title) in zip(axes, panels):
        top = max(0.05, float((part[f"{metric}_mean"] + part[f"{metric}_std"].fillna(0)).max()) * 1.25)
        bar_panel(ax, models, part[f"{metric}_mean"], part[f"{metric}_std"], ylabel, title, ylim=top)
    model_legend(fig, models)
    headline(fig, "RQ6 · Can the risk scores be trusted as probabilities?",
             "Calibration on test steps 35–49, local features. " + SEEDS_NOTE)
    save(fig, output, "rq6_calibration")


def fig_val_vs_test(results, output):
    part = main_setting(pick(results, features="local"))
    if part.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(part) + 2.2))
    y = np.arange(len(part))
    for yi, (_, row) in zip(y, part.iterrows()):
        color = MODEL_COLORS.get(row["model"], MUTED)
        ax.plot([row["validation_f1_mean"], row["illicit_f1_mean"]], [yi, yi], color=GRID, linewidth=4)
        ax.plot(row["validation_f1_mean"], yi, "o", color=color, markersize=9, markerfacecolor="white",
                markeredgewidth=2)
        ax.plot(row["illicit_f1_mean"], yi, "o", color=color, markersize=9)
        change = row["illicit_f1_mean"] - row["validation_f1_mean"]
        ax.annotate(f"{change:+.2f}", ((row["illicit_f1_mean"] + row["validation_f1_mean"]) / 2, yi),
                    xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_yticks(y, [label(m) for m in part["model"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Illicit F1 (higher = better)")
    ax.grid(axis="y", visible=False)
    legend = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", color=TEXT, markerfacecolor="white",
                                      markeredgewidth=2, markersize=9, label="validation (steps 30–34)"),
              matplotlib.lines.Line2D([], [], marker="o", linestyle="", color=TEXT, markersize=9,
                                      label="test (steps 35–49)")]
    fig.legend(handles=legend, loc="outside lower center", ncol=2)
    headline(fig, "How much does performance drop from validation to the later test period?",
             "Same model, same threshold; the number is the change in F1. Local features, mean of 3 seeds.")
    save(fig, output, "val_vs_test_gap")


def fig_training_curves(runs, output, seed=42):
    """Per-epoch training logs of the neural models (local features, real edges)."""
    chosen = [r for r in runs if r["protocol"] == "static" and r["seed"] == seed
              and r["features"] == "local" and r["edges"] == "real" and "history" in r["metrics"]]
    if not chosen:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = (("train_loss", "Training loss (lower = better)", "Training loss (class-weighted)"),
              ("validation_loss", "Validation loss (lower = better)", "Validation loss"),
              ("validation_illicit_f1", "Validation illicit F1 (higher = better)", "Validation F1 (used for early stopping)"))
    order = sorted(chosen, key=lambda r: MODEL_ORDER.index(r["model"]) if r["model"] in MODEL_ORDER else 99)
    for run in order:
        history = pd.DataFrame(run["metrics"]["history"])
        color = MODEL_COLORS.get(run["model"], MUTED)
        best = run["metrics"].get("best_epoch")
        for ax, (column, _, _) in zip(axes, panels):
            ax.plot(history["epoch"], history[column], color=color, linewidth=1.8)
            if best is not None:
                ax.plot(best, history.loc[history["epoch"] == best, column], "o", color=color,
                        markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    for ax, (_, ylabel, title) in zip(axes, panels):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10.5)
    best_marker = matplotlib.lines.Line2D([], [], marker="o", linestyle="", color=TEXT, markersize=8,
                                          label="best epoch (weights kept)")
    model_legend(fig, [r["model"] for r in order], [best_marker])
    headline(fig, f"Training curves of the neural models (seed {seed})",
             "Local features, real edges. Training stops when validation F1 has not improved for "
             "'patience' epochs; the dot marks the epoch whose weights are kept.")
    save(fig, output, "training_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="report/figures")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    print(f"{len(runs)} runs found in {args.runs}")
    table = summary_rows(runs)
    if not table.empty:
        table.to_csv(output / "all_runs.csv", index=False)
    results = results_table(table)
    if results is None:
        print("No test results yet: only training curves are drawn.")
        fig_training_curves(runs, output)
        return
    results.to_csv(output / "results.csv", index=False)
    write_markdown(results, output / "results.md")
    incomplete = results[results["seeds"] != EXPECTED_SEEDS]
    for row in incomplete.itertuples():
        print(f"WARNING: {row.model} / {row.features} / {row.edges} has {row.seeds} seeds, "
              f"not {EXPECTED_SEEDS}: a run is missing or failed (captions say {EXPECTED_SEEDS}).")
    random_precision = float(table.loc[table["split"] == "test", "random_precision"].iloc[0])

    fig_models(results, output, random_precision)
    fig_accuracy_vs_f1(results, output)
    grouped_bars(main_setting(results), output, "rq2_features",
                 "RQ2 · Do the 72 neighbour-summary features matter?",
                 "Each model with 93 local features vs all 165. Graph models use real edges. " + SEEDS_NOTE,
                 [m for m in MODEL_ORDER if not m.startswith("hybrid")], "features", ["local", "all"],
                 "Feature set")
    graph_models = [m for m in ("gcn", "sage", "gat") if m in set(results["model"])]
    edges_note = ("If shuffled ≈ real, the model is not using who-paid-whom. "
                  "Local features. " + SEEDS_NOTE)
    grouped_bars(pick(results, features="local"), output, "rq3_edges",
                 "RQ3 · Does the real transaction graph help? (F1)", edges_note, graph_models, "edges",
                 ["real", "shuffled", "none"], "Graph given to the model")
    grouped_bars(pick(results, features="local"), output, "rq3_edges_prauc",
                 "RQ3 · Does the real transaction graph help? (PR-AUC)", edges_note, graph_models, "edges",
                 ["real", "shuffled", "none"], "Graph given to the model", metric="pr_auc",
                 ylabel="PR-AUC on test (higher = better)")
    direction_note = ("Same real graph; only the direction messages travel changes. "
                      "Local features. " + SEEDS_NOTE)
    for metric, suffix, ylabel in (("illicit_f1", "f1", "Illicit F1 on test (higher = better)"),
                                   ("pr_auc", "prauc", "PR-AUC on test (higher = better)")):
        grouped_bars(pick(results, features="local"), output, f"rq3_direction_{suffix}",
                     "RQ3 · Does the direction of money flow add value?", direction_note, graph_models,
                     "edges", ["real", "directed", "reversed"], "Graph given to the model",
                     metric=metric, ylabel=ylabel)
    fig_hybrid(results, output)
    fig_hybrid(results, output, edges="reversed", name="rq4_hybrid_reversed")
    fig_per_step(runs, output)
    fig_rolling(runs, output)
    fig_precision_at_k(results, output, random_precision)
    fig_calibration(results, output)
    # RQ6 reliability diagram (Jale's src/plots_calibration.py): same setting as fig_calibration.
    if any("reliability" in run["metrics"].get("test", {}) for run in runs):
        reliability_diagram(args.runs, split="test", features="local", edges="real",
                            out=str(output / "rq6_reliability.png"))
    else:
        print("No reliability bins in metrics.json yet: rq6_reliability skipped.")
    fig_val_vs_test(results, output)
    fig_training_curves(runs, output)


if __name__ == "__main__":
    main()
