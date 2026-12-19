"""Describe the Elliptic data per time step and check how much the features drift over time.

Writes, under --out (default: study):
  tables/data_per_step.csv     labelled / unknown / illicit / licit counts per time step
  tables/data_per_period.csv   the same, summed per period (train, validation, test before / after step 43)
  tables/drift_check.csv       "adversarial validation": how well a Random Forest tells two periods apart
  report_figures/data_per_step.{pdf,png}   transactions, illicit cases and illicit share per time step

Drift check: a classifier is asked to tell whether a transaction comes from period A or period B, using only the
93 local features. ROC-AUC 0.5 means the periods look alike; 1.0 means they are fully separable. This uses no
illicit/licit label in the all-node rows; the class-restricted rows use labels only to pick which nodes to compare.
It chooses nothing for any model and is purely descriptive.

Run: python -m scripts.data_drift_report --out study
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import N_LOCAL_FEATURES, PERIODS
from src.shift import SHIFT_STEP

PERIOD_STEPS = {
    "train (1-29)": (1, 29),
    "validation (30-34)": (30, 34),
    "test before shutdown (35-42)": (35, SHIFT_STEP - 1),
    "test after shutdown (43-49)": (SHIFT_STEP, 49),
}
DRIFT_PAIRS = [
    # (name A, steps A, name B, steps B, which nodes)
    ("steps 1-14", (1, 14), "steps 15-29", (15, 29), "all"),
    ("train 1-29", (1, 29), "validation 30-34", (30, 34), "all"),
    ("train 1-29", (1, 29), "test 35-42", (35, 42), "all"),
    ("train 1-29", (1, 29), "test 43-49", (43, 49), "all"),
    ("test 35-42", (35, 42), "test 43-49", (43, 49), "all"),
    ("train 1-29", (1, 29), "test 35-42", (35, 42), "illicit"),
    ("train 1-29", (1, 29), "test 43-49", (43, 49), "illicit"),
    ("train 1-29", (1, 29), "test 35-42", (35, 42), "licit"),
    ("train 1-29", (1, 29), "test 43-49", (43, 49), "licit"),
]


def edges_per_step(root: Path, frame: pd.DataFrame) -> pd.Series:
    """Directed edges per time step (no edge crosses a time step, so the source step is the edge's step)."""
    edges = pd.read_csv(root / "elliptic_txs_edgelist.csv")
    step = frame.set_index("txId").step
    return edges.txId1.map(step).value_counts().sort_index().rename("edges")


def load_raw(root: Path) -> pd.DataFrame:
    """Raw features with time step and label (illicit / licit / unknown)."""
    features = pd.read_csv(root / "elliptic_txs_features.csv", header=None)
    features = features.rename(columns={0: "txId", 1: "step"})
    classes = pd.read_csv(root / "elliptic_txs_classes.csv", dtype={"class": str})
    label = classes.set_index("txId")["class"].map({"1": "illicit", "2": "licit", "unknown": "unknown"})
    features["label"] = features.txId.map(label)
    return features


def counts(frame: pd.DataFrame, by) -> pd.DataFrame:
    table = frame.groupby(by)["label"].value_counts().unstack(fill_value=0)
    table = table.reindex(columns=["illicit", "licit", "unknown"], fill_value=0)
    table["transactions"] = table.sum(axis=1)
    table["labelled"] = table.illicit + table.licit
    table["illicit_share_of_labelled"] = (table.illicit / table.labelled).round(4)
    table["labelled_share"] = (table.labelled / table.transactions).round(4)
    return table


def period_of(step: int) -> str:
    for name, (lo, hi) in PERIOD_STEPS.items():
        if lo <= step <= hi:
            return name
    raise ValueError(step)


def drift_check(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    local = list(range(2, 2 + N_LOCAL_FEATURES))
    rows = []
    for name_a, (a0, a1), name_b, (b0, b1), nodes in DRIFT_PAIRS:
        part = frame if nodes == "all" else frame[frame.label == nodes]
        a = part[part.step.between(a0, a1)]
        b = part[part.step.between(b0, b1)]
        x = pd.concat([a[local], b[local]]).to_numpy()
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        x_fit, x_eval, y_fit, y_eval = train_test_split(x, y, test_size=0.5, stratify=y, random_state=seed)
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced",
                                       n_jobs=-1, random_state=seed).fit(x_fit, y_fit)
        auc = roc_auc_score(y_eval, model.predict_proba(x_eval)[:, 1])
        rows.append({"nodes": nodes, "period_a": name_a, "period_b": name_b, "n_a": len(a), "n_b": len(b),
                     "roc_auc": round(auc, 3)})
        print(rows[-1])
    return pd.DataFrame(rows)


def fig_data_per_step(per_step: pd.DataFrame, out_dir: Path):
    """Three aligned panels: transactions by label, illicit cases, illicit share of labelled transactions."""
    from scripts.graph_study_report_figures import BLUE, GREY, IEEE_FULL, INK, INK2, MAGENTA, plt, save

    steps = per_step.index.to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(IEEE_FULL, 4.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    a, b, c = axes
    a.bar(steps, per_step.unknown, color="#d9d9d9", width=0.8, label="unknown (no label)")
    a.bar(steps, per_step.licit, bottom=per_step.unknown, color=BLUE, width=0.8, label="licit")
    a.bar(steps, per_step.illicit, bottom=per_step.unknown + per_step.licit, color=MAGENTA, width=0.8,
          label="illicit")
    a.set_ylabel("transactions", fontsize=7)
    fig.legend(*a.get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.99, 1.035))
    b.bar(steps, per_step.illicit, color=MAGENTA, width=0.8)
    b.set_ylabel("illicit cases", fontsize=7)
    c.plot(steps, 100 * per_step.illicit_share_of_labelled, color=INK, lw=1.2, marker="o", ms=2.5)
    c.set_ylabel("illicit % of\nlabelled", fontsize=7)
    c.set_xlabel("time step (about two weeks each)", fontsize=7)
    c.set_xticks([1, 5, 10, 15, 20, 25, 29, 34, 39, 43, 49])
    for ax in axes:
        ax.tick_params(labelsize=6.5)
        ax.axvspan(29.5, 34.5, color="#f2f2f2", lw=0, zorder=0)
        ax.axvspan(34.5, 49.5, color="#e6e6e6", lw=0, zorder=0)
        ax.axvline(42.5, color=INK, ls=":", lw=0.9, zorder=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
    top = a.get_ylim()[1]
    for x, text in ((15, "train (steps 1-29)"), (32, "validation"), (38.5, "test (steps 35-49)")):
        a.text(x, top * 0.93, text, ha="center", fontsize=6.5, color=INK2)
    c.text(42.8, 28, "dark-market shutdown\n(step 43)", fontsize=6, color=INK2)
    fig.tight_layout(h_pad=0.4)
    return save(fig, out_dir, "data_per_step")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/elliptic/raw")
    parser.add_argument("--out", default="study")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tables = Path(args.out) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    assert PERIODS["train"] == (1, 29) and PERIODS["test"] == (35, 49)

    frame = load_raw(Path(args.raw))
    per_step = counts(frame, "step")
    per_step["edges"] = edges_per_step(Path(args.raw), frame)
    per_step.to_csv(tables / "data_per_step.csv")
    print(fig_data_per_step(per_step, Path(args.out) / "report_figures"))
    frame["period"] = frame.step.map(period_of)
    per_period = counts(frame, "period").reindex(list(PERIOD_STEPS))
    per_period["edges"] = [per_step.edges.loc[lo:hi].sum() for lo, hi in PERIOD_STEPS.values()]
    per_period.to_csv(tables / "data_per_period.csv")
    print(per_period.to_string())
    drift_check(frame, args.seed).to_csv(tables / "drift_check.csv", index=False)


if __name__ == "__main__":
    main()
