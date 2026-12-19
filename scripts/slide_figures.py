"""Slide-sized figures for the defence deck (presentation/figures), built only from stored result files.

Same numbers as the paper figures, drawn larger with fewer panels so they stay readable on a projector.

    python -m scripts.slide_figures
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.graph_study_report import BLUE, GREEN, GREY, INK, INK2, MAGENTA, ORANGE, VIOLET, AQUA, plt

SEEDS = (42, 43, 44)
FULL, COL, HALF = 6.2, 4.2, 3.2  # inches: full frame width, a 60% column, a 40% column
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out / f"{name}.pdf"


def final_test(summary):
    return summary[(summary.phase == "final")].drop_duplicates(["config", "split"]).set_index(["config", "split"])


def per_seed(cell):
    return [float(v) for v in str(cell).split(" / ")]


# ------------------------------------------------------------------ data

def fig_data(study, out):
    d = pd.read_csv(study / "tables" / "data_per_step.csv", index_col=0)
    steps = d.index.to_numpy()
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    a.bar(steps, d.unknown, color="#d9d9d9", width=0.8, label="unknown")
    a.bar(steps, d.licit, bottom=d.unknown, color=BLUE, width=0.8, label="licit")
    a.bar(steps, d.illicit, bottom=d.unknown + d.licit, color=MAGENTA, width=0.8, label="illicit")
    a.set_ylabel("transactions")
    a.legend(ncol=3, loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.3), fontsize=8.5)
    b.plot(steps, 100 * d.illicit_share_of_labelled, color=INK, lw=1.3, marker="o", ms=2.5)
    b.set_ylabel("illicit %\nof labelled")
    b.set_xlabel("time step (about two weeks each)")
    b.set_xticks([1, 10, 20, 29, 34, 43, 49])
    b.tick_params(axis="x", labelsize=8)
    for ax in (a, b):
        ax.axvspan(29.5, 34.5, color="#f2f2f2", lw=0, zorder=0)
        ax.axvspan(34.5, 49.5, color="#e6e6e6", lw=0, zorder=0)
        ax.axvline(42.5, color=INK, ls=":", lw=1, zorder=3)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    top = a.get_ylim()[1]
    for x, text in ((15, "train"), (32, "val."), (39, "test")):
        a.text(x, top * 0.9, text, ha="center", color=INK2, fontsize=9)
    b.text(43, 30, " step 43:\n shutdown", color=INK2, fontsize=8.5, va="top")
    fig.tight_layout(h_pad=0.3)
    return save(fig, out, "data")


# ------------------------------------------------------------------ RQ3 edges

def fig_edges(summary, out):
    test = final_test(summary)
    views = [("none", "none\n(control)"), ("real", "real\n(undir.)"), ("shuffled", "shuffled\n(control)"),
             ("directed", "money\ndir."), ("reversed", "reversed"), ("bidir", "both\ndir.")]
    pairs = [(m, f) for m in ("gcn", "sage", "gat") for f in ("local", "all")]
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    for i, (view, _) in enumerate(views):
        vals = [test.loc[(f"{m}_{f}_{view}", "test"), "illicit_f1_mean"] for m, f in pairs]
        control = view in ("none", "shuffled")
        ax.bar(i, np.mean(vals), color=GREY if control else BLUE, width=0.62)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.2, 0.2, len(vals)), vals, s=12, color=INK, zorder=3)
        ax.text(i, 0.03, f"{np.mean(vals):.3f}", ha="center", fontsize=8, color="white", fontweight="bold")
    ax.set_xticks(range(len(views)), [v[1] for v in views], fontsize=8.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("test illicit F1 (35-49)")
    ax.grid(axis="x", visible=False)
    ax.text(5.45, 0.84, "bar = mean of 6 model/feature pairs\ndot = one pair (mean of 3 seeds)", ha="right",
            va="top", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return save(fig, out, "edges")


# ------------------------------------------------------------------ RQ4 RF + network columns

def fig_rf_columns(summary, out):
    """One panel: RF with and without network columns; diamond = mean of seeds, dots = seeds, grey = control."""
    test = final_test(summary)
    rows = [("rf_local_base", "local (93): baseline", False),
            ("rf_local_hop2", "local + chain (372)", False),
            ("rf_local_structure+hop2", "local + structure + chain", False),
            ("rf_local_structure+hop2_shuffled", "local + same, shuffled graph", True),
            ("rf_all_base", "all (165): baseline", False),
            ("rf_all_emb", "all + GNN embedding (64)", False),
            ("rf_all_emb_noedges", "all + embedding, no edges", True)]
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    y = np.array([7, 6, 5, 4, 2.4, 1.4, 0.4])
    for yy, (cfg, label, control) in zip(y, rows):
        m = test.loc[(cfg, "test"), "illicit_f1_mean"]
        seeds = per_seed(test.loc[(cfg, "test"), "illicit_f1_per_seed"])
        color = GREY if control else BLUE
        ax.plot([min(seeds), max(seeds)], [yy, yy], color=color, lw=1.2, alpha=0.7)
        ax.scatter(seeds, [yy] * 3, s=16, color=color, alpha=0.8, zorder=3)
        ax.scatter([m], [yy], s=80, marker="D", color=color, edgecolor=INK, lw=0.6, zorder=4)
        ax.text(0.806, yy, f"{m:.3f}", va="center", ha="left", fontsize=9, color=INK, fontweight="bold")
    for cfg, lo, hi in (("rf_local_base", 3.6, 7.4), ("rf_all_base", 0.0, 2.8)):
        base = test.loc[(cfg, "test"), "illicit_f1_mean"]
        ax.plot([base, base], [lo, hi], color=INK, ls=":", lw=1)
    ax.axhline(3.2, color=GREY, lw=0.6)
    ax.set_yticks(y, [r[1] for r in rows], fontsize=8.5)
    ax.set_xlim(0.735, 0.822)
    ax.set_xticks([0.74, 0.76, 0.78, 0.80])
    ax.set_xlabel("RF test illicit F1 (steps 35-49)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, out, "rf_columns")


# ------------------------------------------------------------------ overfitting

GAP = {"lr_local_base": "LR (local)", "mlp_local_none": "MLP (local)", "mlp_all_none": "MLP (all)",
       "gcn_all_bidir": "GCN (all, both dir.)", "sage_all_real": "GraphSAGE (all, real)",
       "gat_local_reversed": "GAT (local, reversed)", "rf_local_base": "RF (local)", "rf_all_emb": "RF + GNN emb. (all)"}


def fig_gap(summary, out):
    s = final_test(summary)
    names = list(GAP)
    y = np.arange(len(names))[::-1]
    h = 0.27
    fig, ax = plt.subplots(figsize=(COL, 3.4))
    for i, (split, color, label) in enumerate((("train", BLUE, "train 1-29"), ("validation", ORANGE, "validation 30-34"),
                                               ("test", INK2, "test 35-49"))):
        vals = [s.loc[(n, split), "illicit_f1_mean"] for n in names]
        ax.barh(y + (1 - i) * h, vals, height=h, color=color, label=label)
        for yy, v in zip(y + (1 - i) * h, vals):
            ax.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [GAP[n] for n in names], fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("illicit F1 (mean of seeds 42-44)")
    ax.legend(ncol=3, loc="upper left", frameon=False, bbox_to_anchor=(-0.45, 1.1), fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, out, "gap")


CURVES = {"mlp_all_none": "MLP", "gcn_all_bidir": "GCN (both dir.)", "sage_all_real": "GraphSAGE (real)",
          "gat_all_reversed": "GAT (reversed)"}


def fig_curves(study, out, seed=42):
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.9))
    for ax, (cfg, title) in zip(axes, CURVES.items()):
        folder = study / "runs" / "final" / f"{cfg}_s{seed}"
        c = pd.read_csv(folder / "curve.csv.gz")
        best = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["training"]["best_epoch"]
        ax.plot(c.epoch, c.train_loss, color=BLUE, lw=1.4, label="train")
        ax.plot(c.epoch, c.val_loss, color=ORANGE, lw=1.4, label="validation")
        ax.axvline(best, color=INK2, ls=":", lw=1)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("epoch", fontsize=9)
        ax.set_ylim(0, 0.85)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(w_pad=0.6)
    return save(fig, out, "curves")


# ------------------------------------------------------------------ step 43

def fig_step43(study, out, config="rf_all_base"):
    runs = study / "runs"
    static = pd.concat(pd.read_csv(runs / "final" / f"{config}_s{s}" / "per_timestep.csv").assign(seed=s) for s in SEEDS)
    static = static[static.split == "test"].groupby("step")[["illicit_f1", "precision_at_20", "n_illicit"]].mean()
    rows = []
    for s in SEEDS:
        for d in sorted((runs / "rolling" / f"{config}_s{s}").glob("t*")):
            rows.append({"step": int(d.name[1:]),
                         "f1": json.loads((d / "metrics.json").read_text(encoding="utf-8"))["test"]["illicit_f1"]})
    rolling = pd.DataFrame(rows).groupby("step").f1.mean()
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a.plot(static.index, static.illicit_f1, color=GREY, marker="o", ms=3.5, lw=1.5, label="trained once (static)")
    a.plot(rolling.index, rolling.values, color=BLUE, marker="o", ms=3.5, lw=1.5, label="rolling retraining")
    a.set_ylabel("illicit F1 per step")
    a.set_ylim(0, 1.02)
    a.legend(frameon=False, loc="upper right", fontsize=8)
    b.bar(static.index, static.n_illicit, color=MAGENTA, width=0.7)
    for x, v in static.n_illicit.items():
        b.text(x, v + 8, f"{int(v)}", ha="center", fontsize=6.5, color=INK2)
    b.set_ylabel("illicit\ncases")
    b.set_ylim(0, 290)
    b.set_xlabel("test time step")
    b.set_xticks(range(35, 50, 2))
    for ax in (a, b):
        ax.axvline(42.5, color=INK, ls=":", lw=1)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=0.3)
    return save(fig, out, "step43")


# ------------------------------------------------------------------ calibration

CAL = {"rf_all_base": ("RF", ORANGE), "rf_all_emb": ("RF + GNN emb.", BLUE), "sage_all_real": ("GraphSAGE", AQUA),
       "mlp_all_none": ("MLP", VIOLET), "lr_all_base": ("LR", GREEN)}


def fig_calibration(study, out):
    fig, ax = plt.subplots(figsize=(HALF, 2.9))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for cfg, (label, color) in CAL.items():
        bins = [json.loads((study / "runs" / "final" / f"{cfg}_s{s}" / "metrics.json").read_text(encoding="utf-8"))
                ["test"]["reliability"] for s in SEEDS]
        w = np.array([b["count"] for b in bins], float)
        conf = np.array([[0 if v is None else v for v in b["confidence"]] for b in bins])
        acc = np.array([[0 if v is None else v for v in b["accuracy"]] for b in bins])
        tot = w.sum(0)
        ok = tot > 0
        ax.plot((conf * w).sum(0)[ok] / tot[ok], (acc * w).sum(0)[ok] / tot[ok], marker="o", ms=3, color=color,
                label=label, lw=1.4)
    ax.set_xlabel("predicted P(illicit)")
    ax.set_ylabel("observed illicit rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return save(fig, out, "calibration")


# ------------------------------------------------------------------ tables (LaTeX, for the beamer deck)

TABLE_ROWS = [("lr_local_base", "LR", "local (93)", "--"), ("lr_all_base", "LR", "all (165)", "--"),
              ("mlp_local_none", "MLP", "local", "none"), ("mlp_all_none", "MLP", "all", "none"),
              ("gcn_local_reversed", "GCN", "local", "reversed"), ("gcn_all_bidir", "GCN", "all", "both dir."),
              ("sage_local_reversed", "GraphSAGE", "local", "reversed"), ("sage_all_real", "GraphSAGE", "all", "real"),
              ("gat_local_reversed", "GAT", "local", "reversed"), ("gat_all_reversed", "GAT", "all", "reversed"),
              ("rf_local_base", "RF", "local", "--"), ("rf_all_base", "RF", "all", "--"),
              ("rf_local_hop2", "RF + chain (372)", "local", "real, 2 hops"),
              ("rf_all_emb", "RF + GNN emb. (64)", "all", "real, 2 hops")]


def _seed_metrics(study, cfg, split="test"):
    return [json.loads((study / "runs" / "final" / f"{cfg}_s{s}" / "metrics.json").read_text(encoding="utf-8"))[split]
            for s in SEEDS]


def write_main_table(study, out):
    """Test 35-49, mean of seeds: precision, recall, F1 (+-std), PR-AUC, P@100. Best value per column in bold."""
    rows = []
    for cfg, model, feats, edges in TABLE_ROWS:
        m = _seed_metrics(study, cfg)
        f1 = [x["illicit_f1"] for x in m]
        rows.append((model, feats, edges, np.mean([x["illicit_precision"] for x in m]),
                     np.mean([x["illicit_recall"] for x in m]), np.mean(f1), np.std(f1),
                     np.mean([x["pr_auc"] for x in m]), np.mean([x["precision_at_100"] for x in m])))
    best = {i: max(r[i] for r in rows) for i in (3, 4, 5, 7, 8)}
    fmt = lambda v, i: (r"\textbf{%.3f}" % v) if round(v, 3) == round(best[i], 3) else "%.3f" % v
    lines = []
    for i, r in enumerate(rows):
        if i in (2, 10):
            lines.append(r"\midrule")
        lines.append(f"{r[0]} & {r[1]} & {r[2]} & {fmt(r[3], 3)} & {fmt(r[4], 4)} & {fmt(r[5], 5)}"
                     f"\\,{{\\scriptsize$\\pm${r[6]:.3f}}} & {fmt(r[7], 7)} & {fmt(r[8], 8)} \\\\")
    (out / "main_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


PERIOD_ROWS = [("lr_local_base", "LR, local"), ("mlp_local_none", "MLP, local"),
               ("gcn_local_reversed", "GCN, local, reversed$^\\dagger$"), ("sage_all_real", "GraphSAGE, all, real$^\\dagger$"),
               ("gat_local_reversed", "GAT, local, reversed$^\\dagger$"), ("rf_local_base", "RF, local"),
               ("rf_all_base", "RF, all"), ("rf_local_hop2", "RF + chain, local"), ("rf_all_emb", "RF + GNN emb., all$^\\dagger$")]


def write_period_table(study, out):
    """Pooled precision / recall / F1 per test period from the period_breakdown re-run (mean of seeds)."""
    t = pd.read_csv(study / "tables" / "period_breakdown.csv")
    mean = t.groupby(["config", "period"])[["illicit_precision", "illicit_recall", "illicit_f1"]].mean()
    lines = []
    for cfg, label in PERIOD_ROWS:
        cells = [f"{mean.loc[(cfg, p), m]:.2f}" for p in ("35-49", "35-42", "43-49")
                 for m in ("illicit_precision", "illicit_recall", "illicit_f1")]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    (out / "period_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # How far the re-run is from the stored final runs (overall test F1, per seed).
    over = t[(t.period == "35-49") & t.config.isin([c for c, _ in PERIOD_ROWS])]
    diff = (over.illicit_f1 - over.stored_test_f1).abs().groupby(over.config).max()
    diff.round(4).to_csv(out / "period_rerun_difference.csv", header=["max_abs_f1_difference"])
    (out / "period_maxdiff.tex").write_text(f"{diff.max():.3f}%\n", encoding="utf-8")
    return diff


VARIANTS = [("base", "no graph columns (baseline)"), ("structure", "+ structure (5)"), ("hop2", "+ chain (372)"),
            ("structure+hop2", "+ structure + chain"), ("structure+hop2_shuffled", "+ structure + chain, shuffled graph"),
            ("emb", "+ GNN embedding (64)"), ("emb_noedges", "+ embedding of a no-edge network"),
            ("structure+hop2+emb", "+ all three")]
CONTROL_VARIANTS = ("structure+hop2_shuffled", "emb_noedges")


def write_variants_table(summary, out):
    test = final_test(summary)
    lines = []
    for variant, label in VARIANTS:
        cells = [f"{test.loc[(f'{m}_{f}_{variant}', 'test'), 'illicit_f1_mean']:.3f}"
                 for m in ("rf", "lr", "mlp") for f in ("local", "all")]
        row = label + " & " + " & ".join(cells) + r" \\"
        lines.append((r"\rowcolor{soft}" if variant in CONTROL_VARIANTS else "") + row)
    (out / "variants_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ motivation: real vs shuffled links

NETWORK_STEP, NETWORK_SEED = 29, 42
# Same shuffle as the network figure in notebooks/01_eda.ipynb; colours as in the deck's data figure.
NET_COLORS = {"licit": BLUE, "illicit": MAGENTA, "unknown": "#bdbdbd"}
OTHER_LINK = "#cfcfcf"


def _raw_network(root):
    """Time step of every transaction, its label, and the raw directed edge list."""
    raw = Path(root) / "raw"
    feats = pd.read_csv(raw / "elliptic_txs_features.csv", header=None, usecols=[0, 1])
    classes = pd.read_csv(raw / "elliptic_txs_classes.csv", dtype={"class": str})
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")
    step_of = feats.set_index(0)[1]
    label_of = classes.set_index("txId")["class"].map({"1": "illicit", "2": "licit"}).fillna("unknown")
    edges["step"] = edges["txId1"].map(step_of)
    return step_of, label_of, edges


def _shuffle_targets(table, seed):
    """Keep every source, permute the targets within the step (degrees kept)."""
    out = table.copy()
    out["txId2"] = np.random.default_rng(seed).permutation(table["txId2"].to_numpy())
    return out


def _view(table, focus):
    """Undirected graph of the focus transactions and every edge touching them, self-loops removed."""
    import networkx as nx
    touching = table[table["txId1"].isin(focus) | table["txId2"].isin(focus)]
    G = nx.Graph()
    G.add_nodes_from(focus)
    G.add_edges_from(touching[["txId1", "txId2"]].itertuples(index=False, name=None))
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G


def _illicit_groups(G, label_of):
    """Illicit-illicit links and the groups they form (largest first)."""
    import networkx as nx
    links = [(u, v) for u, v in G.edges if label_of[u] == "illicit" and label_of[v] == "illicit"]
    groups = sorted(nx.connected_components(nx.Graph(links)), key=len, reverse=True) if links else [set()]
    return links, groups


def _packed(G, seed=0, spread=2.0):
    """Lay out each connected group on its own and pack them in rows, largest first."""
    import networkx as nx
    groups = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    width = spread * np.sqrt(G.number_of_nodes())
    pos, x, y, row = {}, 0.0, 0.0, 0.0
    for group in groups:
        sub, n = G.subgraph(group), len(group)
        if n == 1:
            local = {next(iter(group)): np.zeros(2)}
        elif n <= 30:
            local = nx.kamada_kawai_layout(sub)
        else:
            local = nx.spring_layout(sub, seed=seed, iterations=300, k=1.5 / np.sqrt(n))
        xy = np.array([local[v] for v in sub.nodes], dtype=float)
        xy -= xy.mean(0)
        r = 0.55 * np.sqrt(n) + 0.2
        xy *= r / (np.abs(xy).max() or 1.0)
        if x > 0 and x + 2 * r > width:
            x, y, row = 0.0, y - row - 0.5, 0.0
        for v, pt in zip(sub.nodes, xy):
            pos[v] = pt + (x + r, y - r)
        x += 2 * r + 0.5
        row = max(row, 2 * r)
    return pos


def _draw_network(ax, G, label_of, pos):
    import networkx as nx
    links = {e for e in G.edges if label_of[e[0]] == "illicit" and label_of[e[1]] == "illicit"}
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.35, edge_color=OTHER_LINK,
                           edgelist=[e for e in G.edges if e not in links])
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=list(links), width=1.1, edge_color=NET_COLORS["illicit"])
    nodes = sorted(G.nodes, key=lambda n: label_of[n] == "illicit")
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=nodes, linewidths=0,
                           node_color=[NET_COLORS[label_of[n]] for n in nodes],
                           node_size=[4.5 if label_of[n] == "illicit" else 1.5 for n in nodes])
    ax.set_axis_off()


def fig_real_vs_shuffled(out, root="data/elliptic", step=NETWORK_STEP, seed=NETWORK_SEED):
    """Largest illicit group of one training step: real money flows vs the same transactions with shuffled edges."""
    step_of, label_of, edges = _raw_network(root)
    table = edges.loc[edges["step"] == step, ["txId1", "txId2"]].reset_index(drop=True)
    illicit = set(label_of.index[(label_of == "illicit").to_numpy() & (label_of.index.map(step_of) == step)])
    real, shuffled = _view(table, illicit), _view(_shuffle_targets(table, seed), illicit)
    stats = {}
    for name, G in (("real", real), ("shuffled", shuffled)):
        links, groups = _illicit_groups(G, label_of)
        stats[name] = (len(illicit), len(links), len(groups[0]))
    train = {"real": 0, "shuffled": 0}
    for t in range(1, 30):
        tab = edges.loc[edges["step"] == t, ["txId1", "txId2"]].reset_index(drop=True)
        foc = set(label_of.index[(label_of == "illicit").to_numpy() & (label_of.index.map(step_of) == t)])
        train["real"] += len(_illicit_groups(_view(tab, foc), label_of)[0])
        train["shuffled"] += len(_illicit_groups(_view(_shuffle_targets(tab, seed), foc), label_of)[0])
    stats["train_steps_1_29"] = (train["real"], train["shuffled"])

    import networkx as nx
    group = _illicit_groups(real, label_of)[1][0]          # the largest real group (183 illicit)
    parts = {name: G.subgraph(set(group) | {v for u in group for v in G.neighbors(u)})
             for name, G in (("real", real), ("shuffled", shuffled))}
    n_real = len(parts["real"])
    pos = {"real": nx.spring_layout(parts["real"], seed=0, iterations=300, k=1.5 / np.sqrt(n_real)),
           "shuffled": _packed(parts["shuffled"], spread=2.5)}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw={"width_ratios": [1, 1.45]})
    for ax, name in zip(axes, ("real", "shuffled")):
        _draw_network(ax, parts[name], label_of, pos[name])
        links, groups = _illicit_groups(parts[name], label_of)   # every pink line drawn in the panel
        stats[f"shown_{name}"] = (len(group), len(links), len(groups[0]))
        if name == "real":
            head = f"Real money flows\nlargest illicit group: {len(group)} transactions"
            note = f"{len(links)} illicit\u2013illicit payments\njoin all {len(group)} into one chain"
        else:
            head = f"Same {len(group)} transactions\nedges shuffled (each keeps its edge count)"
            note = (f"only {len(links)} illicit\u2013illicit payments left;\n"
                    f"longest piece: {len(groups[0])} transactions")
        ax.set_title(head, fontsize=8.5, color=INK, loc="left", fontweight="bold")
        ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=8, color=INK, va="top", linespacing=1.3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.02)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=NET_COLORS["illicit"], markersize=5, label="illicit"),
               Line2D([], [], marker="o", ls="", color=NET_COLORS["licit"], markersize=3.5, label="licit"),
               Line2D([], [], marker="o", ls="", color=NET_COLORS["unknown"], markersize=3.5, label="unknown"),
               Line2D([], [], color=NET_COLORS["illicit"], lw=1.8, label="payment between two illicit"),
               Line2D([], [], color=OTHER_LINK, lw=1.2, label="payment with licit or unknown")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.25, wspace=0.08)
    fig.savefig(out / "real_vs_shuffled.pdf", facecolor="white", bbox_inches="tight")
    fig.savefig(out / "real_vs_shuffled.png", facecolor="white", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="study")
    parser.add_argument("--out", default="presentation/figures")
    parser.add_argument("--tables", default="presentation/tables")
    args = parser.parse_args()
    study, out = Path(args.study), Path(args.out)
    summary = pd.read_csv(study / "tables" / "summary.csv")
    for path in (fig_data(study, out), fig_edges(summary, out), fig_rf_columns(summary, out), fig_gap(summary, out),
                 fig_curves(study, out), fig_step43(study, out), fig_calibration(study, out)):
        print(path)
    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    write_main_table(study, tables)
    write_variants_table(summary, tables)
    print("real vs shuffled (illicit, links, largest group):", fig_real_vs_shuffled(out))
    if (study / "tables" / "period_breakdown.csv").is_file():
        print(write_period_table(study, tables))


if __name__ == "__main__":
    main()
