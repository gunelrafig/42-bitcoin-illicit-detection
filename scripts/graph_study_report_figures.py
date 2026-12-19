"""All report figures of the graph study in one folder, built only from study/runs and study/tables.

    python -m scripts.graph_study_report_figures --out study

Writes study/report_figures/ (each figure as .pdf for LaTeX and 300-dpi .png), sized for an IEEE
two-column page (7.16 in full width = figure*, 3.5 in one column). Titles and notes on data and
selection belong in the LaTeX caption (see study/report_figures/README.md):
- rq1_main_comparison       test F1 and PR-AUC per model, local (93) vs all (165) features; for every
                            model and feature set the variant chosen on validation PR-AUC (GNN edge view
                            among the real-graph views; shuffled/no-edge controls excluded)
- rq2_rq4_features_test_illicit_f1   same model with and without graph columns, with controls
- rq3_edges_test_illicit_f1          GNNs with every edge view, with controls
- rq5_static_vs_rolling     per-step test F1, trained once vs rolling retrain, plus illicit cases per step
- rq6_calibration_reliability, rq6_calibration_brier_ece   reliability diagram and Brier / ECE
- appendix_fit_gap, appendix_learning_curves_pr_auc_all     training recipe (validation only)

Numbers are test steps 35-49, mean over seeds 42-44, unless the caption says validation. Selection
uses validation only; test is read, never used to choose. Run scripts.graph_study_report first.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cycler import cycler

from scripts.graph_study_report import (AQUA, BLUE, GREEN, GREY, IEEE_FULL, INK, INK2, MAGENTA,
                                        MODEL_TEXT, ORANGE, VIOLET, plt, save_figure)
from src.plots_calibration import reliability_diagram
from src.shift import SHIFT_STEP

SEEDS = (42, 43, 44)
REAL_VIEWS = ("real", "directed", "reversed", "bidir")

# RQ6: the main comparison on all features (config name -> short label, legend order)
CALIBRATION = {
    "rf_all_emb": "RF + GNN emb.",
    "rf_all_base": "RF",
    "sage_all_real": "GraphSAGE",
    "mlp_all_none": "MLP",
    "lr_all_emb": "LR + GNN emb.",
    "lr_all_base": "LR",
}
CAL_COLORS = [BLUE, ORANGE, AQUA, VIOLET, MAGENTA, GREEN]


def save(fig, out_dir, name):
    return save_figure(fig, None, out_dir, name)


# ------------------------------------------------------------------ RQ1

def main_selection(summary):
    """(label, features) -> config chosen on validation PR-AUC."""
    val = summary[summary.phase.isin(["edges", "features"]) & (summary.split == "validation")]
    val = val.drop_duplicates("config").set_index("config").pr_auc_mean
    candidates = {
        "Logistic regression": lambda f: [f"lr_{f}_base"],
        "MLP": lambda f: [f"mlp_{f}_none"],
        "GCN": lambda f: [f"gcn_{f}_{v}" for v in REAL_VIEWS],
        "GraphSAGE": lambda f: [f"sage_{f}_{v}" for v in REAL_VIEWS],
        "GAT": lambda f: [f"gat_{f}_{v}" for v in REAL_VIEWS],
        "Random forest": lambda f: [f"rf_{f}_base"],
        "RF + GNN emb.": lambda f: [f"rf_{f}_emb"],
    }
    chosen = {}
    for label, make in candidates.items():
        for features in ("local", "all"):
            options = [c for c in make(features) if c in val.index]
            chosen[(label, features)] = max(options, key=lambda c: val[c])
    return chosen


def fig_main_comparison(summary, runs_dir, out_dir):
    chosen = main_selection(summary)
    test = summary[(summary.phase == "final") & (summary.split == "test")].set_index("config")
    labels = list(dict.fromkeys(label for label, _ in chosen))
    # PR-AUC of a random ranking = illicit share among labelled test nodes (same for every run)
    any_run = runs_dir / "final" / f"{chosen[labels[0], 'local']}_s{SEEDS[0]}" / "metrics.json"
    random_pr = json.loads(any_run.read_text(encoding="utf-8"))["test"]["random_precision"]
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 3.0), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (metric, title) in zip(axes, (("illicit_f1", "Illicit F1"), ("pr_auc", "PR-AUC"))):
        for k, (features, color, text) in enumerate((("local", BLUE, "local (93)"), ("all", ORANGE, "all (165)"))):
            cfgs = [chosen[(label, features)] for label in labels]
            mean = test.loc[cfgs, f"{metric}_mean"].to_numpy()
            std = test.loc[cfgs, f"{metric}_std"].fillna(0).to_numpy()
            pos = y + (0.19 if k == 0 else -0.19)
            ax.barh(pos, mean, xerr=std, height=0.36, color=color, label=text,
                    error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
            for p, m, s in zip(pos, mean, std):
                ax.text(m + s + 0.01, p, f"{m:.2f}", va="center", fontsize=6.5, color=INK2)
        if metric == "pr_auc":
            ax.axvline(random_pr, color=GREY, ls=":", lw=1)
            ax.text(random_pr + 0.01, y[0] + 0.55, f"random ranking {random_pr:.3f}", fontsize=6.5, color=GREY)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, fontsize=7, frameon=False,
               title="features:", title_fontsize=7, alignment="left", bbox_to_anchor=(0.99, 1.07))
    fig.tight_layout()
    return save(fig, out_dir, "rq1_main_comparison"), chosen


# ------------------------------------------------------------------ RQ5

def per_step_static(runs_dir, config):
    rows = []
    for seed in SEEDS:
        df = pd.read_csv(runs_dir / "final" / f"{config}_s{seed}" / "per_timestep.csv")
        rows.append(df[df.split == "test"].set_index("step")[["illicit_f1", "n_illicit"]].assign(seed=seed))
    return pd.concat(rows)


def per_step_rolling(runs_dir, config):
    rows = []
    for seed in SEEDS:
        for step_dir in sorted((runs_dir / "rolling" / f"{config}_s{seed}").glob("t*")):
            test = json.loads((step_dir / "metrics.json").read_text(encoding="utf-8"))["test"]
            rows.append({"step": int(step_dir.name[1:]), "seed": seed, "illicit_f1": test["illicit_f1"]})
    return pd.DataFrame(rows).set_index("step")


def config_label(config):
    model, features, rest = config.split("_", 2)
    extra = {"base": "", "hop2": " + chain cols", "reversed": ", reversed"}.get(rest, f", {rest}")
    short = {"lr": "LR", "rf": "Random forest", "mlp": "MLP", "sage": "GraphSAGE"}.get(model, MODEL_TEXT[model])
    return f"{short} ({features}{extra})"


def fig_static_vs_rolling(runs_dir, out_dir):
    configs = sorted({d.name.rsplit("_s", 1)[0] for d in (runs_dir / "rolling").iterdir() if d.is_dir()})
    configs = [c for c in configs if (runs_dir / "final" / f"{c}_s42").is_dir()]
    configs.sort(key=lambda c: c != "rf_all_base")  # headline model first
    n = len(configs) + 1
    cols = 3
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(IEEE_FULL, 2.2 * ((n + cols - 1) // cols)),
                             sharex=True)
    axes = axes.ravel()
    counts = None
    for ax, config in zip(axes, configs):
        static, rolling = per_step_static(runs_dir, config), per_step_rolling(runs_dir, config)
        s, r = static.groupby(level=0).illicit_f1.mean(), rolling.groupby(level=0).illicit_f1.mean()
        counts = static[static.seed == SEEDS[0]].n_illicit
        ax.plot(s.index, s.values, color=GREY, marker="o", ms=2.5, lw=1.4, label="trained once")
        ax.plot(r.index, r.values, color=BLUE, marker="o", ms=2.5, lw=1.6, label="rolling retrain")
        ax.axvline(SHIFT_STEP - 0.5, color=INK2, ls=":", lw=0.9)
        post_s, post_r = s[s.index >= SHIFT_STEP].mean(), r[r.index >= SHIFT_STEP].mean()
        ax.set_title(config_label(config), fontsize=7.5, loc="left")
        ax.text(0.98, 0.97, f"mean after {SHIFT_STEP}\n{post_s:.2f} → {post_r:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.3)
        ax.set_ylim(0, 1.02)
    ax = axes[len(configs)]
    ax.bar(counts.index, counts.values, color=GREY, width=0.7)
    ax.axvline(SHIFT_STEP - 0.5, color=INK2, ls=":", lw=0.9)
    for step, value in counts.items():
        ax.text(step, value + 3, str(int(value)), ha="center", fontsize=5.5, color=INK2)
    ax.set_title("Illicit cases per test step", fontsize=7.5, loc="left")
    for extra in axes[n:]:
        extra.set_visible(False)
    for ax in axes[:n]:
        ax.tick_params(labelsize=7)
        ax.set_xticks(range(35, 50, 2))
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.supylabel("illicit F1 per step", fontsize=8)
    fig.supxlabel(f"test time step (dotted line: dark-market shutdown at {SHIFT_STEP})", fontsize=8)
    fig.tight_layout()
    return save(fig, out_dir, "rq5_static_vs_rolling"), configs


# ------------------------------------------------------------------ RQ6

def fig_brier_ece(summary, out_dir):
    rows = summary[(summary.phase == "final") & (summary.split == "test") & summary.config.isin(CALIBRATION)]
    rows = rows.set_index("config").loc[[c for c in CALIBRATION if c in set(rows.config)]]
    labels = [CALIBRATION[c] for c in rows.index][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_FULL, 2.6), sharey=True)
    for ax, (metric, title) in zip(axes, (("brier", "Brier score (lower = better)"), ("ece", "ECE (lower = better)"))):
        mean = rows[f"{metric}_mean"].to_numpy()[::-1]
        std = rows[f"{metric}_std"].fillna(0).to_numpy()[::-1]
        ax.barh(labels, mean, xerr=std, color=CAL_COLORS[:len(mean)][::-1], height=0.6,
                error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
        for y, (m, s) in enumerate(zip(mean, std)):
            ax.text(m + s + mean.max() * 0.02, y, f"{m:.3f}", va="center", fontsize=7, color=INK2)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(0, (mean + std).max() * 1.25)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, out_dir, "rq6_calibration_brier_ece")


def fig_reliability(runs_dir, out_dir):
    # reliability_diagram draws at one IEEE column (3.4 in) already
    with plt.rc_context({"axes.prop_cycle": cycler(color=CAL_COLORS), "savefig.dpi": 300}):
        for ext in ("png", "pdf"):
            reliability_diagram(runs_dir / "final", split="test", configs=CALIBRATION,
                                out=str(out_dir / f"rq6_calibration_reliability.{ext}"), legend_loc="upper left")
    return out_dir / "rq6_calibration_reliability.png"


# ------------------------------------------------------------------ RQ2-RQ4 as labelled bars

TEST_LABEL = "Test illicit F1 (steps 35-49)"
EDGE_ROWS = {"none": "no edges (control)", "real": "real, undirected", "shuffled": "shuffled (control)",
             "directed": "real, money direction", "reversed": "real, reversed direction",
             "bidir": "real, both directions"}
FEATURE_ROWS = {"base": "no network columns (baseline)", "structure": "+ structure (5)", "hop2": "+ chain (372)",
                "structure+hop2": "+ structure + chain", "structure+hop2_shuffled": "+ structure + chain, shuffled (control)",
                "emb": "+ GNN embedding (64)", "emb_noedges": "+ GNN embedding, no edges (control)",
                "structure+hop2+emb": "+ structure + chain + GNN emb."}
CONTROLS = ("none", "shuffled", "structure+hop2_shuffled", "emb_noedges")
FEATURE_TEXT = {"local": "local features (93)", "all": "all features (165)"}


def _bar_panel(ax, labels, mean, std, controls, reference, reference_text):
    """Horizontal bars with the value printed; grey = control, dotted line = baseline."""
    y = np.arange(len(labels))[::-1]
    colors = [GREY if c else BLUE for c in controls]
    ax.barh(y, mean, xerr=std, height=0.66, color=colors,
            error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
    for yy, m, sd in zip(y, mean, std):
        ax.text(min(m + sd + 0.015, 0.93), yy, f"{m:.3f}", va="center", fontsize=6.3, color=INK)
    ax.axvline(reference, color=INK, ls=":", lw=0.9)
    ax.text(reference, y[0] + 0.62, reference_text, fontsize=5.8, color=INK2, ha="center")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel(TEST_LABEL, fontsize=7)
    ax.grid(axis="y", visible=False)
    return y


def fig_edges_bars(summary, out_dir):
    test = summary[(summary.phase == "final") & (summary.split == "test")].drop_duplicates("config").set_index("config")
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_FULL, 4.6), sharey=True)
    views = list(EDGE_ROWS)
    for r, features in enumerate(("local", "all")):
        for c, model in enumerate(("gcn", "sage", "gat")):
            ax = axes[r, c]
            rows = test.loc[[f"{model}_{features}_{v}" for v in views]]
            y = _bar_panel(ax, [EDGE_ROWS[v] for v in views], rows.illicit_f1_mean.to_numpy(),
                           rows.illicit_f1_std.fillna(0).to_numpy(), [v in CONTROLS for v in views],
                           rows.loc[f"{model}_{features}_none", "illicit_f1_mean"], "no edges")
            ax.set_title(f"{MODEL_TEXT[model]}, {FEATURE_TEXT[features]}", fontsize=7.5, loc="left")
            if c == 0:
                ax.set_yticks(y, [EDGE_ROWS[v] for v in views], fontsize=6.5)
    fig.tight_layout(h_pad=1.2)
    return save(fig, out_dir, "rq3_edges_test_illicit_f1")


def fig_features_bars(summary, out_dir):
    test = summary[(summary.phase == "final") & (summary.split == "test")].drop_duplicates("config").set_index("config")
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_FULL, 5.0), sharey=True)
    variants = list(FEATURE_ROWS)
    for r, features in enumerate(("local", "all")):
        for c, model in enumerate(("lr", "rf", "mlp")):
            ax = axes[r, c]
            rows = test.loc[[f"{model}_{features}_{v}" for v in variants]]
            y = _bar_panel(ax, [FEATURE_ROWS[v] for v in variants], rows.illicit_f1_mean.to_numpy(),
                           rows.illicit_f1_std.fillna(0).to_numpy(), [v in CONTROLS for v in variants],
                           rows.loc[f"{model}_{features}_base", "illicit_f1_mean"], "baseline")
            name = {"lr": "Logistic reg.", "rf": "Random forest", "mlp": "MLP"}[model]
            ax.set_title(f"{name}, {features} ({93 if features == 'local' else 165})", fontsize=7.5, loc="left")
            if c == 0:
                ax.set_yticks(y, [FEATURE_ROWS[v] for v in variants], fontsize=6.3)
    fig.tight_layout(h_pad=1.2)
    return save(fig, out_dir, "rq2_rq4_features_test_illicit_f1")


TRAINING_CURVES = {"mlp_all_none": "MLP", "gcn_all_bidir": "GCN (both directions)",
                   "sage_all_real": "GraphSAGE (real, undirected)", "gat_all_reversed": "GAT (reversed)"}


def fig_training_curves(runs_dir, out_dir, seed=SEEDS[0]):
    """Train vs validation loss and PR-AUC per epoch of the final neural models (all features, one seed)."""
    fig, axes = plt.subplots(2, 4, figsize=(IEEE_FULL, 3.6), sharex="col")
    for c, (config, title) in enumerate(TRAINING_CURVES.items()):
        folder = runs_dir / "final" / f"{config}_s{seed}"
        curve = pd.read_csv(folder / "curve.csv.gz")
        best = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["training"]["best_epoch"]
        for r, (metric, label) in enumerate((("loss", "loss (unweighted)"), ("pr_auc", "PR-AUC"))):
            ax = axes[r, c]
            ax.plot(curve.epoch, curve[f"train_{metric}"], color=BLUE, lw=1.3, label="train (steps 1-29)")
            ax.plot(curve.epoch, curve[f"val_{metric}"], color=ORANGE, lw=1.3, label="validation (steps 30-34)")
            ax.axvline(best, color=INK2, ls=":", lw=0.9)
            if r == 1:
                ax.set_ylim(0, 1.02)
                ax.set_xlabel("epoch", fontsize=7)
                ax.text(best, 0.04, f" kept: {best}", fontsize=6, color=INK2)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
            ax.tick_params(labelsize=6.5)
        axes[0, c].set_title(title, fontsize=7.5, loc="left")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.99, 1.04))
    fig.tight_layout()
    return save(fig, out_dir, "training_curves_all")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="study", help="study folder (runs/, tables/, figures/)")
    args = parser.parse_args()
    out = Path(args.out)
    figures = out / "report_figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(out / "tables" / "summary.csv")

    path, chosen = fig_main_comparison(summary, out / "runs", figures)
    print(path)
    for (label, features), config in chosen.items():
        print(f"  {label:20s} {features:5s} -> {config}")
    path, configs = fig_static_vs_rolling(out / "runs", figures)
    print(path, "configs:", ", ".join(configs))
    print(fig_reliability(out / "runs", figures))
    print(fig_brier_ece(summary, figures))
    print(fig_features_bars(summary, figures))
    print(fig_edges_bars(summary, figures))
    print(fig_training_curves(out / "runs", figures))


if __name__ == "__main__":
    main()
