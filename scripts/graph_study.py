"""Graph study: does the transaction graph add anything, once models are trained properly?

Phases (each resumes: a run whose metrics.json exists is skipped):

  recipe    MLP, GCN, GraphSAGE, GAT x local/all x 5 training recipes x 3 seeds.
            Selects one recipe per model: best mean validation PR-AUC.
  edges     GCN, GraphSAGE, GAT x local/all x 6 edge views x 3 seeds (+ MLP reference),
            with each model's selected recipe. Selects the embedding GNN per feature set.
  features  LR, RF, MLP x local/all x 8 feature variants x 3 seeds: the same simple
            model with and without graph columns, plus shuffled-graph and no-edge controls.
  final     Retrains every frozen configuration above and scores the test steps once.
  rolling   Rolling retrain (src.shift windows) for the headline models, test steps.

recipe, edges and features never load test labels. final and rolling do; run them
only after the validation results are reviewed (CLAUDE.md section 4).

    python -m scripts.graph_study --phase recipe edges features
    python -m scripts.graph_study --phase final rolling
    python -m scripts.graph_study --smoke --phase recipe edges features final rolling
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from src.data import load_graphs
from src.reproducibility import DEFAULT_SEEDS
from src.shift import TEST_STEPS, load_steps, rolling_windows, step_window
from src.study import CANDIDATE_RECIPES, RECIPES, run_spec

GNNS = ("gcn", "sage", "gat")
EDGE_VIEWS = ("none", "real", "shuffled", "directed", "reversed", "bidir")
GRAPH_VIEWS = ("real", "directed", "reversed", "bidir")  # views that use the true graph
FEATURE_SETS = ("local", "all")
PHASES = ("recipe", "edges", "features", "final", "rolling")


def spec(phase, model, features, edges="none", recipe=None, extras=(), extras_graph="real", embedding=None, tag=""):
    parts = [model, features, edges if model not in ("lr", "rf") and not tag else None, recipe if phase == "recipe" else None, tag or None]
    return {
        "name": "_".join(p for p in parts if p),
        "phase": phase, "model": model, "features": features, "edges": edges,
        "recipe": recipe, "extras": list(extras), "extras_graph": extras_graph, "embedding": embedding,
    }


# ------------------------------------------------------------------ the grid

def recipe_specs():
    return [spec("recipe", m, f, "none" if m == "mlp" else "real", r)
            for m in ("mlp",) + GNNS for f in FEATURE_SETS for r in RECIPES]


def edges_specs(selected):
    specs = [spec("edges", m, f, e, selected["recipes"][m]) for m in GNNS for f in FEATURE_SETS for e in EDGE_VIEWS]
    specs += [spec("edges", "mlp", f, "none", selected["recipes"]["mlp"]) for f in FEATURE_SETS]
    return specs


FEATURE_VARIANTS = {
    # tag: (extras, extras_graph, embedding source) -- see feature_specs
    "base": ((), "real", None),
    "structure": (("structure",), "real", None),
    "hop2": (("hop2",), "real", None),
    "structure+hop2": (("structure", "hop2"), "real", None),
    "structure+hop2_shuffled": (("structure", "hop2"), "shuffled", None),
    "emb": ((), "real", "graph"),
    "emb_noedges": ((), "real", "noedges"),
    "structure+hop2+emb": (("structure", "hop2"), "real", "graph"),
}


def feature_specs(selected):
    specs = []
    for f in FEATURE_SETS:
        embedder = selected["embedder"][f]
        sources = {"graph": embedder, "noedges": {**embedder, "edges": "none"}}
        for model in ("lr", "rf", "mlp"):
            for tag, (extras, graph, source) in FEATURE_VARIANTS.items():
                specs.append(spec("features", model, f, "none", selected["recipes"]["mlp"] if model == "mlp" else None,
                                  extras, graph, sources.get(source), tag))
    return specs


# ----------------------------------------------------------------- selection

def _validation(out, phase, name, seed, metric="pr_auc"):
    path = out / "runs" / phase / f"{name}_s{seed}" / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing run {path}; finish phase '{phase}' first")
    return json.loads(path.read_text(encoding="utf-8"))["validation"][metric]


def select(out, seeds):
    """Choices made on validation only, written to selected.json and never on test."""
    selected_path = out / "selected.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8")) if selected_path.is_file() else {}

    if (out / "runs" / "recipe").is_dir() and "recipes" not in selected:
        recipes, table = {}, {}
        for model in ("mlp",) + GNNS:
            means = {}
            for recipe in CANDIDATE_RECIPES:
                try:
                    values = [_validation(out, "recipe", s["name"], seed)
                              for s in recipe_specs() if s["model"] == model and s["recipe"] == recipe
                              for seed in seeds]
                except FileNotFoundError:
                    return selected  # phase not finished yet: select nothing
                means[recipe] = statistics.mean(values)
            recipes[model] = max(means, key=means.get)
            table[model] = means
        selected["recipes"] = recipes
        selected["recipe_rule"] = ("per model, the candidate recipe with the highest validation PR-AUC, "
                                   "averaged over local/all features and seeds " + str(list(seeds)))
        selected["recipe_validation_pr_auc"] = table

    if (out / "runs" / "edges").is_dir() and "embedder" not in selected and "recipes" in selected:
        embedder, table = {}, {}
        for f in FEATURE_SETS:
            means = {}
            for s in edges_specs(selected):
                if s["features"] == f and s["model"] in GNNS and s["edges"] in GRAPH_VIEWS:
                    try:
                        means[f"{s['model']}|{s['edges']}"] = statistics.mean(
                            _validation(out, "edges", s["name"], seed) for seed in seeds)
                    except FileNotFoundError:
                        return selected  # phase not finished yet
            best = max(means, key=means.get)
            model, edges = best.split("|")
            embedder[f] = {"model": model, "edges": edges, "recipe": selected["recipes"][model]}
            table[f] = means
        selected["embedder"] = embedder
        selected["embedder_rule"] = ("per feature set, the GNN and true-graph edge view with the highest mean "
                                     "validation PR-AUC in phase 'edges'")
        selected["embedder_validation_pr_auc"] = table

    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return selected


# ------------------------------------------------------------------- running

def run_all(specs, graphs_by_features, seeds, out, device, smoke, phase_dir, force=False):
    cache = {}
    todo = [(s, seed) for s in specs for seed in seeds]
    started = time.perf_counter()
    for i, (s, seed) in enumerate(todo, 1):
        folder = out / "runs" / phase_dir / f"{s['name']}_s{seed}"
        if (folder / "metrics.json").is_file() and not force:
            continue
        metrics = run_spec(s, graphs_by_features[s["features"]], seed, device, folder, smoke, cache)
        val = metrics["validation"]
        test = metrics.get("test")
        print(f"[{phase_dir} {i}/{len(todo)} {time.perf_counter() - started:7.0f}s] {s['name']}_s{seed}: "
              f"val PR-AUC {val['pr_auc']:.3f} F1 {val['illicit_f1']:.3f}"
              + (f" | test PR-AUC {test['pr_auc']:.3f} F1 {test['illicit_f1']:.3f}" if test else "")
              + f" | epochs {metrics['training'].get('epochs_run', '-')} best {metrics['training'].get('best_epoch', '-')}",
              flush=True)


def development_graphs(root):
    """Train and validation graphs only: test labels are never read."""
    return {f: load_graphs(root=root, feature_set=f, splits=("train", "validation")) for f in FEATURE_SETS}


def smoke_stand_in(root):
    """Smoke test of the final phase without test labels: train 1-24, validation 25-29, "test" 30-34."""
    graphs = {}
    for f in FEATURE_SETS:
        full = load_steps(root, f, 34)
        graphs[f] = {"train": step_window(full, 1, 24), "validation": step_window(full, 25, 29),
                     "test": step_window(full, 30, 34)}
    return graphs


def final_specs(selected):
    """Every frozen configuration: reference vs selected recipe on real edges, all edge views, all feature variants."""
    specs = [spec("final", m, f, "none" if m == "mlp" else "real", "reference", tag="reference")
             for m in ("mlp",) + GNNS for f in FEATURE_SETS]
    specs += [{**s, "phase": "final"} for s in edges_specs(selected)]
    specs += [{**s, "phase": "final"} for s in feature_specs(selected)]
    return specs


def rolling_specs(out, selected, seeds):
    """Headline models, chosen on validation: RF and LR base, LR with its best graph variant, best GNN."""
    best_lr, best_value = None, -1.0
    for s in feature_specs(selected):
        if s["model"] == "lr" and s["features"] == "all" and s["name"] != "lr_all_base":
            value = statistics.mean(_validation(out, "features", s["name"], seed) for seed in seeds)
            if value > best_value:
                best_lr, best_value = s, value
    gnn_feature = max(FEATURE_SETS, key=lambda f: selected["embedder_validation_pr_auc"][f][
        f"{selected['embedder'][f]['model']}|{selected['embedder'][f]['edges']}"])
    gnn = selected["embedder"][gnn_feature]
    chosen = [s for s in feature_specs(selected) if s["name"] in ("rf_all_base", "lr_all_base", "mlp_all_base")]
    chosen += [best_lr, spec("rolling", gnn["model"], gnn_feature, gnn["edges"], gnn["recipe"])]
    return [{**s, "phase": "rolling"} for s in chosen]


def run_rolling(specs, root, seeds, out, device, smoke):
    # Smoke runs score validation steps 33-34 instead, so they never read test labels.
    steps = (33, 34) if smoke else TEST_STEPS
    full = {f: load_steps(root, f, max(steps)) for f in FEATURE_SETS}
    cache = {}
    for s in specs:
        for seed in seeds:
            for t in steps:
                windows = rolling_windows(t)
                folder = out / "runs" / "rolling" / f"{s['name']}_s{seed}" / f"t{t}"
                if (folder / "metrics.json").is_file():
                    continue
                graphs = {"train": step_window(full[s["features"]], *windows["train"]),
                          "validation": step_window(full[s["features"]], *windows["validation"]),
                          "test": step_window(full[s["features"]], *windows["score"])}
                metrics = run_spec({**s, "rolling_step": t}, graphs, seed, device, folder, smoke, cache)
                print(f"[rolling] {s['name']}_s{seed} t={t}: F1 {metrics['test']['illicit_f1']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", nargs="+", choices=PHASES, required=True)
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--out", default=None, help="default: study (or study_smoke with --smoke)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="few epochs, 2 folds, 10 trees: checks the pipeline only")
    parser.add_argument("--force", action="store_true", help="re-run finished runs")
    args = parser.parse_args()

    out = Path(args.out or ("study_smoke" if args.smoke else "study"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"device {args.device}, seeds {args.seeds}, output {out}", flush=True)

    dev = None
    for phase in args.phase:
        if phase in ("recipe", "edges", "features"):
            dev = dev or development_graphs(args.root)
            selected = select(out, args.seeds)
            if phase == "recipe":
                specs = recipe_specs()
            elif phase == "edges":
                specs = edges_specs(selected)
            else:
                specs = feature_specs(selected)
            run_all(specs, dev, args.seeds, out, args.device, args.smoke, phase, args.force)
            select(out, args.seeds)
        elif phase == "final":
            selected = select(out, args.seeds)
            if "embedder" not in selected:
                sys.exit("Finish phases recipe and edges first")
            graphs = smoke_stand_in(args.root) if args.smoke else {
                f: load_graphs(root=args.root, feature_set=f) for f in FEATURE_SETS}
            run_all(final_specs(selected), graphs, args.seeds, out, args.device, args.smoke, "final", args.force)
        else:
            selected = select(out, args.seeds)
            run_rolling(rolling_specs(out, selected, args.seeds), args.root, args.seeds, out, args.device, args.smoke)


if __name__ == "__main__":
    main()
