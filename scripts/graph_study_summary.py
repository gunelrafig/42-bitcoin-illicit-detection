"""Plain-language summary of the graph study: study/SUMMARY.md.

Every number comes from study/tables/summary.csv, study/tables/runs.csv and the
per-step files, written by scripts.graph_study_report (run that first). Every
"best" configuration is chosen on validation PR-AUC; its test number is only
reported, never used to choose.

    python -m scripts.graph_study_summary --out study
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.shift import SHIFT_STEP

MODEL = {"lr": "Logistic regression", "rf": "Random forest", "mlp": "MLP (neural net, no graph)",
         "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT"}
VIEW = {"none": "no edges", "real": "real edges (undirected)", "shuffled": "shuffled edges (control)",
        "directed": "money direction (hears from payers)", "reversed": "reversed (hears from payees)",
        "bidir": "both directions, separate weights"}
VARIANT = {
    "base": "transaction features only",
    "structure": "+ structure",
    "hop2": "+ chain columns",
    "structure+hop2": "+ structure + chain",
    "structure+hop2_shuffled": "+ structure + chain from SHUFFLED graph (control)",
    "emb": "+ GNN embedding",
    "emb_noedges": "+ embedding of a network trained WITHOUT edges (control)",
    "structure+hop2+emb": "+ structure + chain + GNN embedding",
}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ms(row, metric):
    if row is None:
        return "–"
    return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"


def m(row, metric, digits=3):
    return "–" if row is None else f"{row[f'{metric}_mean']:.{digits}f}"


class Study:
    def __init__(self, out):
        self.out = out
        self.s = pd.read_csv(out / "tables" / "summary.csv")
        self.runs = pd.read_csv(out / "tables" / "runs.csv")
        self.selected = json.loads((out / "selected.json").read_text(encoding="utf-8"))
        self.has_test = (self.s.split == "test").any()

    def row(self, phase, config, split):
        hit = self.s[(self.s.phase == phase) & (self.s.config == config) & (self.s.split == split)]
        return None if hit.empty else hit.iloc[0]

    def dev(self, config, split="validation"):
        """Validation row from the development phases."""
        for phase in ("features", "edges", "recipe"):
            r = self.row(phase, config, split)
            if r is not None:
                return r
        return None

    def test(self, config):
        return self.row("final", config, "test")

    def final_val(self, config):
        return self.row("final", config, "validation")

    def best_by_validation(self, configs):
        scored = [(self.dev(c)["pr_auc_mean"], c) for c in configs if self.dev(c) is not None]
        return max(scored)[1] if scored else None

    def pre_post(self, config):
        """Mean per-step test F1 before and after step 43, averaged over seeds."""
        part = self.runs[(self.runs.phase == "final") & (self.runs.config == config) & (self.runs.split == "test")]
        if part.empty:
            return None, None
        pre, post = [], []
        for folder in part.folder:
            steps = pd.read_csv(self.out / folder / "per_timestep.csv")
            steps = steps[(steps.split == "test") & steps.illicit_f1.notna()]
            pre.append(steps[steps.step < SHIFT_STEP].illicit_f1.mean())
            post.append(steps[steps.step >= SHIFT_STEP].illicit_f1.mean())
        return float(np.mean(pre)), float(np.mean(post))


def random_share(st):
    """Illicit share among labelled test nodes = precision of a random review list."""
    folder = st.runs[(st.runs.phase == "final") & (st.runs.split == "test")].folder.iloc[0]
    return json.loads((st.out / folder / "metrics.json").read_text(encoding="utf-8"))["test"]["random_precision"]


def key_findings(st):
    """Headline findings, every number computed from the run files."""
    t, v = st.test, st.dev
    rf, rf_val = t("rf_local_base"), v("rf_local_base")
    rf_chain, rf_shuf = t("rf_local_hop2"), t("rf_local_structure+hop2_shuffled")
    rf_emb, rf_emb_ctrl = t("rf_all_emb"), t("rf_all_emb_noedges")
    rf_pre, rf_post = st.pre_post("rf_local_base")
    lr, lr_g, lr_ctrl = t("lr_local_base"), t("lr_local_structure+hop2+emb"), t("lr_local_emb_noedges")
    gnn_real = np.mean([t(f"{m}_{f}_real").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")])
    gnn_shuf = np.mean([t(f"{m}_{f}_shuffled").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")])
    gnn_none = np.mean([t(f"{m}_{f}_none").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")])
    best_gnn = st.best_by_validation([f"{m}_{f}_{e}" for m in ("gcn", "sage", "gat") for f in ("local", "all")
                                      for e in ("real", "directed", "reversed", "bidir")])
    bg = t(best_gnn)
    posts = [st.pre_post(c)[1] for c in ("rf_local_base", "rf_all_base", "lr_local_base", "mlp_local_none", best_gnn)]

    def d(a, b):
        return f"{a.illicit_f1_mean - b.illicit_f1_mean:+.3f}"

    def seeds_up(a, b):
        test = st.runs[(st.runs.phase == "final") & (st.runs.split == "test")]
        x = test[test.config == a].set_index("seed").illicit_f1
        y = test[test.config == b].set_index("seed").illicit_f1
        return f"{int(((x - y) > 0).sum())} of {len(x)} seeds"

    lines = ["## Key findings (test steps 35–49, scored once)", "",
             table(["#", "finding", "evidence"], [
                 [1, "**Random Forest is the best model, and it is simple.**",
                  f"RF (local features) test F1 {ms(rf, 'illicit_f1')}, test PR-AUC {m(rf, 'pr_auc')}; "
                  f"its test top-100 list is {rf.precision_at_100_mean * 100:.0f}% illicit (a random list: "
                  f"{random_share(st) * 100:.0f}%). "
                  f"Best GNN chosen on validation ({best_gnn}): test F1 {ms(bg, 'illicit_f1')}."],
                 [2, "**The graph carries real signal**: scrambling the links hurts every GNN (6 of 6 model × feature pairs).",
                  f"Mean GNN test F1: real edges {gnn_real:.3f}, shuffled edges {gnn_shuf:.3f}, no edges {gnn_none:.3f}."],
                 [3, "**…but GNNs do not use it better than RF uses plain features.**",
                  f"No GNN configuration reaches RF; GNNs without edges are about as good as with real undirected edges "
                  f"({gnn_none:.3f} vs {gnn_real:.3f})."],
                 [4, "**Graph columns give Random Forest a small extra gain, which the controls support.**",
                  f"Test F1. RF local + chain columns: {ms(rf_chain, 'illicit_f1')} ({d(rf_chain, rf)}, higher in "
                  f"{seeds_up('rf_local_hop2', 'rf_local_base')}); same columns from the "
                  f"shuffled graph: {d(rf_shuf, rf)}. RF all + GNN embedding: {d(rf_emb, t('rf_all_base'))} "
                  f"(no-edge control {d(rf_emb_ctrl, t('rf_all_base'))})."],
                 [5, "**For logistic regression the gain does not survive the test period.**",
                  f"On validation the graph lifted LR a lot; on test LR local {ms(lr, 'illicit_f1')} → with graph "
                  f"{ms(lr_g, 'illicit_f1')}, but an embedding trained WITHOUT edges gives {ms(lr_ctrl, 'illicit_f1')}: "
                  f"the gain is non-linearity, not the graph."],
                 [6, "**Every model breaks after the dark-market shutdown (step 43).**",
                  f"RF mean per-step test F1 {rf_pre:.3f} on steps 35–42 vs {rf_post:.3f} on 43–49; after step 43 every "
                  f"headline model (RF, LR, MLP, best GNN) scores {min(posts):.3f}–{max(posts):.3f}. Retraining "
                  f"every period lifts RF to {rolling_post(st, 'rf_all_base') or float('nan'):.3f} (section 6). The model choice matters far less than the shift."],
                 [7, "**The earlier 'overfitting' was under-training; validation still over-promises.**",
                  f"Longer training made neural models stable across seeds (see section 2), but validation "
                  f"(steps 30–34) is far above test for every model (RF val F1 {rf_val.illicit_f1_mean:.3f} → test F1 "
                  f"{rf.illicit_f1_mean:.3f}), because test spans the regime change."],
             ]), ""]
    return lines


def rolling_post(st, config):
    """Mean rolling-retrain F1 on steps 43-49 (None if not run)."""
    roll = st.runs[(st.runs.phase == "rolling") & (st.runs.split == "test") & (st.runs.config == config)]
    if roll.empty:
        return None
    steps = roll.rolling_step.astype(int)
    return float(roll[steps >= SHIFT_STEP].groupby("seed").illicit_f1.mean().mean())


def presentation(st):
    """Slide recommendations for graduation day, numbers computed."""
    t = st.test
    rf, rf_chain, rf_shuf = t("rf_local_base"), t("rf_local_hop2"), t("rf_local_structure+hop2_shuffled")
    pre, post = st.pre_post("rf_local_base")
    real = np.mean([t(f"{m}_{f}_real").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")])
    shuf = np.mean([t(f"{m}_{f}_shuffled").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")])
    best_gnn = max(t(f"{m}_{f}_{e}").illicit_f1_mean for m in ("gcn", "sage", "gat") for f in ("local", "all")
                   for e in ("real", "directed", "reversed", "bidir"))
    roll_rf = rolling_post(st, "rf_all_base")
    _, static_rf_all_post = st.pre_post("rf_all_base")
    rows = [
        ["Hook (banks)", f"\"Give an analyst 100 alerts: Random Forest's 100 were {rf.precision_at_100_mean * 100:.0f}% "
         f"truly illicit, on 15 later periods it never saw. A random list: {random_share(st) * 100:.0f}%.\"",
         "test precision top 100, mean of 3 seeds"],
        ["Does the network matter?", f"\"Yes, the links carry signal: scramble them and GNN F1 falls from "
         f"{real:.2f} to {shuf:.2f}.\"", "test F1, real vs shuffled edges, mean of 6 GNN settings"],
        ["Do you need a GNN?", f"\"No: Random Forest on the transaction's own features scores F1 {rf.illicit_f1_mean:.2f}; "
         f"even the best GNN setting (picked on test, so an upper bound) {best_gnn:.2f}.\"", "test F1"],
        ["What the graph adds", f"\"Adding money-chain features (who paid in, who was paid, 2 steps) lifts Random Forest "
         f"from {rf.illicit_f1_mean:.3f} to {rf_chain.illicit_f1_mean:.3f}; the same features from a scrambled "
         f"network give {rf_shuf.illicit_f1_mean:.3f}.\" Small, but real.", "test F1, 3 seeds; shuffled control"],
        ["The real risk", f"\"Before the dark-market shutdown F1 {pre:.2f}; after it {post:.2f}, for every model.\""
         + ("" if roll_rf is None else f" Random Forest (all features) retrained every period: {static_rf_all_post:.2f} → {roll_rf:.2f} after the shock."),
         "test per-step F1, steps 35–42 vs 43–49"],
    ]
    return [
        "## What to show on graduation day (recommendation)", "",
        "Lead with numbers a bank understands (an analyst's review list, before/after a shock), then the honest "
        "graph answer. Do **not** headline 'logistic regression + graph': it looked large on validation but does "
        "not hold on test (finding 5).", "",
        table(["slide", "message (numbers from this study)", "source"], rows), "",
        "**Suggested storyline:** (1) the analyst's top-100 list, (2) the network is real (shuffle test), "
        "(3) but a simple model already captures most of it, and network features add a little, "
        "(4) the shock at step 43 matters more than the model, so plan for monitoring and retraining.", "",
        "**What to say about the earlier slides:** '6/6 shuffled checks' still holds (finding 2). Replace "
        "'0.97' (validation) with the test numbers above, and say which period they come from.", "",
        "## Limitations", "",
        "- One dataset (Elliptic, 2019), anonymised features: we cannot say which feature means what.",
        "- Validation (steps 30–34) lies before the shock, so choices made on it can be wrong after step 43; "
        "the test was used once, so this is reported, not fixed.",
        "- Few illicit cases after step 43 make per-step F1 noisy; PR-AUC and precision-at-k are shown next to it.",
        "- Logistic regression is deterministic, so its std over seeds is 0; Random Forest and the networks vary.",
        "- GPU training is not bit-identical across runs; the final phase retrains each configuration and stores "
        "its validation score next to test, so differences are visible.",
        "- Rolling retrain assumes labels arrive 5 steps late; a real bank's delay may differ.", ""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="study")
    args = parser.parse_args()
    out = Path(args.out)
    st = Study(out)
    split = "test" if st.has_test else "validation"
    pick = st.test if st.has_test else st.dev
    L = []

    L += ["# Graph study: plain-language summary", "",
          "Generated by `python -m scripts.graph_study_summary` from the run files; no number is typed by hand.",
          f"Main split shown: **{split}**" + (" (steps 35–49, scored once after every choice was frozen on validation)."
                                                if st.has_test else " (steps 30–34; the test phase has not run yet)."),
          "Every value is mean ± std over seeds 42, 43, 44. Full per-seed tables: `RESULTS.md`, `tables/summary.csv`.",
          ""]

    rand = f"{random_share(st) * 100:.0f}%" if st.has_test else "the illicit share"
    L += ["## How to read the numbers", "",
          "Every column name says which period it comes from: **val** = validation, steps 30–34 (used to choose "
          "settings); **test** = steps 35–49 (scored once, after every choice was frozen, never used to choose).", "",
          table(["metric", "what it means", "range"], [
              ["illicit F1", "balance of catching illicit transactions (recall) and not raising false alarms "
               "(precision), at the threshold chosen on validation", "0–1, higher is better"],
              ["PR-AUC", "ranking quality over every possible threshold: do illicit transactions get higher scores "
               "than licit ones? Does not depend on the threshold", "0–1; a random model scores about the illicit share"],
              ["precision top 100", "rank labelled test transactions by risk score, give an analyst the top 100: the "
               "share that is truly illicit", "0–1"],
              ["mean F1 steps 35–42 / 43–49", "F1 computed separately for each test step, then averaged before and "
               "after the dark-market shutdown at step 43", "0–1"],
              ["± value", "standard deviation over the 3 seeds (how much the result moves with the random start)", ""],
          ]), "",
          f"**Random list = {rand}.** Among labelled test transactions, about {rand} are illicit. If an analyst "
          f"picked 100 transactions at random, about {rand} of them would be illicit. That is the baseline any "
          "model's 'precision top 100' must beat.", ""]

    if st.has_test:
        L += key_findings(st)

    # ---------------------------------------------------------- 1. features
    L += ["## 1. What information the models get", "",
          table(["group", "columns", "what it is", "how it is made", "uses labels?"], [
              ["local", 93, "the transaction itself: inputs/outputs, fees, amounts, timing (anonymised)",
               "given in the dataset", "no"],
              ["aggregates", 72, "summaries of the 1-hop neighbours (max, min, mean, std of their features)",
               "given in the dataset (Weber et al.)", "no"],
              ["structure", 5, "in-degree, out-degree, size of the connected group, number of 2-hop neighbours, PageRank",
               "computed by us from the edges of the time step", "no"],
              ["chain (hop2)", 372, "average local features of who paid into the transaction and who it paid, "
               "1 and 2 steps away (4 × 93)", "computed by us; follows the money in both directions", "no"],
              ["GNN embedding", 64, "the 64 numbers of a trained GNN's last hidden layer: a learned summary of the "
               "transaction and its neighbourhood", "trained network; train nodes embedded out-of-fold",
               "yes, training labels only"],
          ]), "",
          "`local` = 93 columns; `all` = local + aggregates = 165 columns. The time step is never a feature. "
          "Structure and chain columns use no labels, so they can be computed for a new transaction at once.", "",
          "**Structure vs chain vs GNN embedding.** All three describe the transaction's place in the network; they "
          "are added as extra columns next to the normal features, so a model that cannot see the graph "
          "(Random Forest, logistic regression, MLP) can still use it.", "",
          "- **Structure (5):** the *shape* only: how many links in and out, how big the connected group is. "
          "It looks at no neighbour's features.",
          "- **Chain (372):** what the neighbours *look like*. For each of the 93 local features we take the average "
          "over (1) who paid into the transaction, (2) who it paid, (3) who paid those payers, (4) who those payees "
          "paid: 4 × 93 = 372. A fixed rule (a plain average), no learning, no labels; each column has a readable "
          "meaning, e.g. 'average feature 12 of the payers'.",
          "- **GNN embedding (64):** the same neighbourhood, but summarised by a trained graph neural network instead "
          "of a fixed average. The network learns, from illicit/licit labels, which features and mixes matter. "
          "Each column is a learned mix of all features of the transaction and its neighbours, so no single column "
          "has a name, and column meanings differ between seeds.", "",
          "**Why 64 columns and not 1?** Every GNN here has a hidden layer of 64 numbers (`hidden=64`), so each "
          "transaction gets 64 numbers, however many neighbours it has (the neighbours are averaged first). The "
          "embedding is one feature group, but Random Forest and logistic regression read one number per cell, so "
          "the 64 numbers are stored as 64 columns. Using only the GNN's final illicit probability (1 column) would "
          "be a different method (stacking) and gives the next model less to work with.", "",
          "**Which GNN makes the embedding?** Not fixed in advance: for each feature set, GCN, GraphSAGE and GAT × "
          "4 real-graph edge views were compared on **validation** PR-AUC, and the best one was used. GraphSAGE won "
          "for both (`selected.json`). Training nodes get their embedding from a network that did not train on "
          "their time steps (out-of-fold), so the embedding cannot simply repeat a label the network memorised.", ""]

    # ----------------------------------------------------- 2. training fix
    rows = []
    for model in ("mlp", "gcn", "sage", "gat"):
        for f in ("local", "all"):
            edges = "none" if model == "mlp" else "real"
            ref = f"{model}_{f}_{edges}_reference"
            new = f"{model}_{f}_{edges}_{st.selected['recipes'][model]}"
            rv, nv = st.dev(ref), st.dev(new)
            rt = st.test(f"{model}_{f}_reference") if st.has_test else None
            nt = st.test(f"{model}_{f}_{edges}") if st.has_test else None
            rows.append([MODEL[model], f, ms(rv, "illicit_f1"), ms(nv, "illicit_f1"), m(rv, "best_epoch", 0),
                         m(nv, "best_epoch", 0), ms(rt, "illicit_f1"), ms(nt, "illicit_f1")])
    L += ["## 2. The earlier 'overfitting' was under-training", "",
          "Original recipe: Adam lr 0.001, at most 200 epochs, stop after 20 epochs without a better validation F1. "
          "New recipe (chosen per model on validation PR-AUC): lr 0.003 or 0.01, up to 1000 epochs, no stop before "
          "epoch 100, stop after 100 epochs without a better validation PR-AUC.", "",
          table(["model", "features", "val F1 original", "val F1 new", "best epoch original", "best epoch new",
                 "test F1 original", "test F1 new"], rows), "",
          "With the original recipe the best epoch sits at the 200 cap (still improving) or very early (a noisy "
          "start stopped training); the large std across seeds comes from those early stops. With the new "
          "recipe the curves show the opposite end: training PR-AUC climbs to about 1.0 while validation levels off, "
          "and early stopping keeps the epoch where validation was best, before the gap grows. See "
          "`figures/curves_pr_auc_all.png`, `figures/curves_loss_all.png` and `figures/fit_gap.png`.", ""]

    # ------------------------------------------------- 3. headline compare
    headline = []
    for model in ("lr", "rf", "mlp"):
        for f in ("local", "all"):
            base = f"{model}_{f}_base"
            graph_configs = [f"{model}_{f}_{v}" for v in VARIANT if v not in ("base",) and not v.endswith(
                ("shuffled", "noedges"))]
            best = st.best_by_validation(graph_configs)
            headline.append((MODEL[model], f, "no graph", base))
            headline.append((MODEL[model], f, f"with graph: {VARIANT[best.split('_', 2)[2]]}", best))
    for model in ("gcn", "sage", "gat"):
        for f in ("local", "all"):
            best = st.best_by_validation([f"{model}_{f}_{v}" for v in ("real", "directed", "reversed", "bidir")])
            headline.append((MODEL[model], f, VIEW[best.split("_")[2]], best))
    rows = []
    for name, f, what, config in headline:
        r = pick(config)
        pre, post = st.pre_post(config) if st.has_test else (None, None)
        rows.append([name, f, what, ms(r, "illicit_f1"), m(r, "pr_auc"), m(r, "precision_at_100"),
                     "–" if pre is None else f"{pre:.3f}", "–" if post is None else f"{post:.3f}"])
    L += [f"## 3. Main comparison ({split})", "",
          "For each model the graph variant / edge view shown is the one with the best **validation** PR-AUC.", "",
          table(["model", "features", "graph information", f"{split} illicit F1", f"{split} PR-AUC",
                 f"{split} precision top 100", f"{split} mean F1 steps 35–42", f"{split} mean F1 steps 43–49"], rows), ""]

    # ----------------------------------------------------- 4. feature lift
    rows = []
    for model in ("lr", "rf", "mlp"):
        for f in ("local", "all"):
            base = pick(f"{model}_{f}_base")
            for v in VARIANT:
                r = pick(f"{model}_{f}_{v}")
                if r is None:
                    continue
                delta = "–" if v == "base" else f"{r.illicit_f1_mean - base.illicit_f1_mean:+.3f}"
                rows.append([MODEL[model], f, VARIANT[v], ms(r, "illicit_f1"), delta, m(r, "pr_auc"),
                             m(r, "precision_at_100")])
    L += [f"## 4. What each kind of graph information adds ({split})", "",
          "Same model, same features, same seeds; only the added columns change. The two controls test whether a "
          "gain comes from the real graph: the shuffled graph has the same number of links per step but random "
          "partners, and the no-edge embedding is the same network trained without any links.", "",
          table(["model", "features", "input", f"{split} illicit F1", f"{split} Δ F1 vs no graph", f"{split} PR-AUC",
                 f"{split} precision top 100"],
                rows), ""]

    # ------------------------------------------------------ 5. edge views
    rows = []
    for model in ("gcn", "sage", "gat"):
        for f in ("local", "all"):
            for v in VIEW:
                r = pick(f"{model}_{f}_{v}")
                rows.append([MODEL[model], f, VIEW[v], ms(r, "illicit_f1"), m(r, "pr_auc"),
                             m(r, "precision_at_100")])
    L += [f"## 5. Which way should a GNN read the graph? ({split})", "",
          table(["model", "features", "edges", f"{split} illicit F1", f"{split} PR-AUC", f"{split} precision top 100"], rows), ""]

    # ------------------------------------------------------- 6. rolling
    roll = st.runs[(st.runs.phase == "rolling") & (st.runs.split == "test")]
    if not roll.empty:
        rows = []
        for config, g in roll.groupby("config"):
            g = g.assign(step=g.rolling_step.astype(int))
            pre = g[g.step < SHIFT_STEP].groupby("seed").illicit_f1.mean()
            post = g[g.step >= SHIFT_STEP].groupby("seed").illicit_f1.mean()
            static_pre, static_post = st.pre_post(config)
            rows.append([config, "–" if static_pre is None else f"{static_pre:.3f}",
                         "–" if static_post is None else f"{static_post:.3f}", f"{pre.mean():.3f}",
                         f"{post.mean():.3f}"])
        L += ["## 6. After the dark-market shutdown (step 43): does retraining help?", "",
              "Static = trained once on steps 1–29. Rolling = for each test step t, retrained on steps 1…t−6, "
              "threshold on t−5…t−1 (labels assumed to arrive 5 steps late). Values are mean per-step test F1.", "",
              table(["configuration", "static test F1 35–42", "static test F1 43–49", "rolling test F1 35–42",
                     "rolling test F1 43–49"],
                    rows), "", "![rolling](figures/rolling_test_f1.png)", ""]

    if st.has_test:
        L += presentation(st)

    L += ["## Figures", "",
          "- `figures/curves_pr_auc_*.png`, `figures/curves_loss_*.png`: learning curves, original vs new recipe.",
          "- `figures/fit_gap.png`: train vs validation PR-AUC for every neural run (over/underfitting).",
          "- `figures/edges_*`: edge views; `figures/features_*`: same model with and without graph information.", ""]
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
