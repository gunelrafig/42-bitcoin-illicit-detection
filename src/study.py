"""Engine of the graph study: one function trains and scores any configuration.

A configuration ("spec") is a plain dict, written unchanged to config.json:

    name        unique folder name
    phase       recipe | edges | features | final | rolling
    model       mlp | gcn | sage | gat (neural) or lr | rf (scikit-learn)
    features    local (93 columns) | all (165 columns)
    edges       edge view of a GNN (src.graph_features.EDGE_VIEWS); "none" otherwise
    recipe      training recipe of a neural model (RECIPES)
    extras      extra graph columns: [] or a subset of ("structure", "hop2")
    extras_graph "real" or "shuffled": which edges the extra columns come from
    embedding   None, or the GNN whose hidden layer is added as 64 extra columns:
                {"model", "edges", "recipe"}; train-node embeddings are out-of-fold

Every choice is made on validation (steps 30-34). Test steps are read only when
the caller passes a test graph, which only the final and rolling phases do.
"""

import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from src.graph_features import EDGE_VIEWS, edge_view, graph_feature_block
from src.metrics import per_step_metrics, select_threshold, summarize, write_per_step_csv
from src.models import GAT, GCN, MLP, SAGE
from src.reproducibility import set_seed
from src.shift import SHIFT_STEP

HIDDEN, DROPOUT, GAT_HEADS = 64, 0.3, 4  # architecture fixed for the whole study
OOF_FOLDS = 5  # contiguous groups of train steps for out-of-fold embeddings

# Training recipes. "reference" is the team's original setting (src/training.fit
# defaults): Adam lr 1e-3, 200 epochs, early stop on validation F1 with patience 20.
# The candidates train longer, stop on validation PR-AUC (threshold-free, so less
# noisy) and may not stop before min_epochs. AdamW with weight_decay 0 equals Adam.
RECIPES = {
    "reference": {"lr": 1e-3, "weight_decay": 0.0, "max_epochs": 200, "min_epochs": 0,
                  "patience": 20, "stop_metric": "f1"},
    "lr3e-3": {"lr": 3e-3, "weight_decay": 0.0, "max_epochs": 1000, "min_epochs": 100,
               "patience": 100, "stop_metric": "pr_auc"},
    "lr3e-3_wd5e-4": {"lr": 3e-3, "weight_decay": 5e-4, "max_epochs": 1000, "min_epochs": 100,
                      "patience": 100, "stop_metric": "pr_auc"},
    "lr1e-2": {"lr": 1e-2, "weight_decay": 0.0, "max_epochs": 1000, "min_epochs": 100,
               "patience": 100, "stop_metric": "pr_auc"},
    "lr1e-2_wd5e-4": {"lr": 1e-2, "weight_decay": 5e-4, "max_epochs": 1000, "min_epochs": 100,
                      "patience": 100, "stop_metric": "pr_auc"},
}
CANDIDATE_RECIPES = tuple(name for name in RECIPES if name != "reference")
SMOKE_RECIPE = {"max_epochs": 6, "min_epochs": 2, "patience": 2}

NEURAL, SKLEARN = ("mlp", "gcn", "sage", "gat"), ("lr", "rf")
LR_PARAMS = {"C": 1.0, "class_weight": "balanced", "max_iter": 2000, "scaler": "standard"}
RF_PARAMS = {"n_estimators": 100, "max_depth": None, "class_weight": "balanced"}


# --------------------------------------------------------------------- models

class BiDir(nn.Module):
    """Two-layer GNN with separate weights for incoming and outgoing edges.

    Each layer sums one convolution over the money direction (source -> target)
    and one over the reversed edges, so "where my money came from" and "where
    it went" are learned apart. Same width, dropout and depth as the others.
    """

    def __init__(self, conv, in_channels, hidden_channels=HIDDEN, dropout=DROPOUT, heads=GAT_HEADS):
        super().__init__()

        def make(i, o, last):
            if conv == "gcn":
                return GCNConv(i, o)
            if conv == "sage":
                return SAGEConv(i, o)
            if conv == "gat":
                return GATConv(i, o, heads=1) if last else GATConv(i, o // heads, heads=heads)
            raise ValueError(f"Unknown convolution {conv!r}")

        self.in_fwd, self.in_bwd = make(in_channels, hidden_channels, False), make(in_channels, hidden_channels, False)
        self.out_fwd, self.out_bwd = make(hidden_channels, 2, True), make(hidden_channels, 2, True)
        self.dropout = dropout

    def forward(self, x, edge_index, return_emb=False):
        reverse = edge_index.flip(0)
        x = F.relu(self.in_fwd(x, edge_index) + self.in_bwd(x, reverse))
        if return_emb:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.out_fwd(x, edge_index) + self.out_bwd(x, reverse)


def build_neural(model, edges, in_channels):
    if model == "mlp":
        return MLP(in_channels, HIDDEN, DROPOUT)
    if edges == "bidir":
        return BiDir(model, in_channels)
    cls = {"gcn": GCN, "sage": SAGE, "gat": GAT}[model]
    return cls(in_channels, HIDDEN, DROPOUT)


def class_weights(graph, device):
    """Inverse-frequency weights from labelled training nodes (as scripts/train.py)."""
    labels = graph.y[graph.labeled_mask]
    counts = torch.bincount(labels, minlength=2).to(torch.float32)
    if (counts == 0).any():
        raise ValueError("Both classes must be present in the training labels")
    return (counts.sum() / (2 * counts)).to(device)


# ------------------------------------------------------------ neural training

def _scores(model, graph):
    """Unweighted loss, illicit probabilities and targets of labelled nodes (eval mode)."""
    model.eval()
    with torch.no_grad():
        logits = model(graph.x, graph.edge_index)[graph.labeled_mask]
        targets = graph.y[graph.labeled_mask]
        loss = F.cross_entropy(logits, targets).item()
        probs = torch.softmax(logits, dim=1)[:, 1]
    if not np.isfinite(loss):
        raise FloatingPointError("Evaluation loss is not finite")
    y, p = targets.cpu().numpy(), probs.cpu().numpy()
    return loss, y, p


def _epoch_metrics(loss, y, p):
    return {
        "loss": loss,
        "pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "f1": float(f1_score(y, (p >= 0.5).astype(int), zero_division=0)),  # argmax F1, as src.training
    }


def train_neural(model, train_graph, validation_graph, recipe, seed, curve=None):
    """Full-batch training with early stopping on validation; restores the best weights.

    Returns a dict with best_epoch, epochs_run, stopped_early and seconds. If
    curve is a list, one row per epoch is appended (train and validation loss,
    PR-AUC and F1 at 0.5), the data of the learning-curve figures.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    weights = class_weights(train_graph, train_graph.x.device)
    mask = train_graph.labeled_mask
    best, best_epoch, best_state = -np.inf, 0, None
    started, epoch = time.perf_counter(), 0
    stopped_early = False
    for epoch in range(1, recipe["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_graph.x, train_graph.edge_index)
        loss = F.cross_entropy(logits[mask], train_graph.y[mask], weight=weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Training loss is not finite at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        val = _epoch_metrics(*_scores(model, validation_graph))
        if curve is not None:
            train = _epoch_metrics(*_scores(model, train_graph))
            curve.append({"epoch": epoch, "train_weighted_loss": loss.item(),
                          **{f"train_{k}": v for k, v in train.items()},
                          **{f"val_{k}": v for k, v in val.items()}})
        score = val[recipe["stop_metric"]]
        if np.isfinite(score) and score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch > recipe["min_epochs"] and epoch - best_epoch >= recipe["patience"]:
            stopped_early = True
            break
    if best_state is None:
        raise RuntimeError("Validation score was never finite")
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs_run": epoch, "stopped_early": stopped_early,
            "best_validation_score": float(best), "seconds": round(time.perf_counter() - started, 2)}


def resolve_recipe(name, smoke=False):
    recipe = dict(RECIPES[name])
    if smoke:
        recipe.update(SMOKE_RECIPE)
    return recipe


def fit_gnn(model_name, edges, recipe, graphs, seed, device, curve=None):
    """Seeded GNN/MLP trained on graphs['train'], early-stopped on graphs['validation']."""
    views = {split: edge_view(g, "none" if model_name == "mlp" else edges, seed).to(device)
             for split, g in graphs.items()}
    set_seed(seed)
    model = build_neural(model_name, edges, views["train"].num_node_features).to(device)
    info = train_neural(model, views["train"], views["validation"], recipe, seed, curve)
    return model, views, info


# ------------------------------------------------------ out-of-fold embedding

def _embed(model, graph):
    model.eval()
    with torch.no_grad():
        return model(graph.x, graph.edge_index, return_emb=True).cpu().numpy()


def step_folds(steps, k=OOF_FOLDS):
    """Split the distinct time steps into k contiguous groups."""
    unique = np.unique(np.asarray(steps))
    return [tuple(int(s) for s in group) for group in np.array_split(unique, k)]


def gnn_embeddings(embedding, graphs, seed, device, smoke=False):
    """Hidden-layer embeddings (64 columns) for every node of every split.

    Validation and test nodes are embedded by a GNN trained on all train steps.
    Train nodes are embedded out-of-fold: each group of train steps by a GNN
    trained without those steps (no edge crosses steps, so the group is fully
    held out). Otherwise train embeddings would be overfit and the downstream
    model would trust them more than it should on later steps.
    """
    recipe = resolve_recipe(embedding["recipe"], smoke)
    model, views, info = fit_gnn(embedding["model"], embedding["edges"], recipe, graphs, seed, device)
    result = {split: _embed(model, view) for split, view in views.items() if split != "train"}

    train = graphs["train"]
    oof = np.full((train.num_nodes, HIDDEN), np.nan, dtype=np.float32)
    fold_info = []
    for fold in step_folds(train.time_step.numpy(), 2 if smoke else OOF_FOLDS):
        held = torch.isin(train.time_step, torch.tensor(fold))
        fold_graphs = {"train": train.subgraph(~held), "validation": graphs["validation"]}
        fold_model, fold_views, fold_fit = fit_gnn(embedding["model"], embedding["edges"], recipe,
                                                   fold_graphs, seed, device)
        held_view = edge_view(train.subgraph(held), "none" if embedding["model"] == "mlp" else embedding["edges"],
                              seed).to(device)
        oof[held.numpy()] = _embed(fold_model, held_view)
        fold_info.append({"held_out_steps": list(fold), **fold_fit})
    if np.isnan(oof).any():
        raise RuntimeError("Some train nodes got no out-of-fold embedding")
    result["train"] = oof
    return result, {"full": info, "folds": fold_info}


# ------------------------------------------------------- feature-only models

def _extra_columns(spec, graphs, seed, device, smoke, cache):
    """Graph columns and embeddings for every split, plus their names and fit info."""
    blocks = {split: [] for split in graphs}
    names, info = [], {}
    if spec["extras"]:
        for split, graph in graphs.items():
            block, block_names = graph_feature_block(graph, spec["extras"], spec["extras_graph"], seed)
            blocks[split].append(block)
        names += block_names
    if spec["embedding"]:
        key = (json.dumps(spec["embedding"], sort_keys=True), spec["features"], seed, tuple(sorted(graphs)),
               _graph_key(graphs))
        if key not in cache:
            cache[key] = gnn_embeddings(spec["embedding"], graphs, seed, device, smoke)
        embeddings, info["embedding_fit"] = cache[key]
        for split in graphs:
            blocks[split].append(embeddings[split])
        names += [f"emb_{i}" for i in range(HIDDEN)]
    return {split: (np.hstack(parts) if parts else None) for split, parts in blocks.items()}, names, info


def _graph_key(graphs):
    """Identify the step windows, so rolling windows never share cached embeddings."""
    return tuple((split, int(g.time_step.min()), int(g.time_step.max()), int(g.num_nodes))
                 for split, g in sorted(graphs.items()))


def build_sklearn(model, seed, smoke=False):
    if model == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=LR_PARAMS["C"], class_weight=LR_PARAMS["class_weight"], max_iter=LR_PARAMS["max_iter"],
            random_state=seed))
    return RandomForestClassifier(
        n_estimators=10 if smoke else RF_PARAMS["n_estimators"], max_depth=RF_PARAMS["max_depth"],
        class_weight=RF_PARAMS["class_weight"], n_jobs=-1, random_state=seed)


# ----------------------------------------------------------------- one config

def run_spec(spec, graphs, seed, device, out_dir, smoke=False, cache=None):
    """Train one configuration on graphs['train'], choose its threshold on
    graphs['validation'] and score every split it was given.

    Writes config.json, metrics.json, per_timestep.csv and, for neural models,
    curve.csv.gz into out_dir. Returns the metrics dict. Test is scored only if a
    "test" graph is passed.
    """
    cache = {} if cache is None else cache
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    scores, training, curve, extra_names = {}, {}, None, []
    has_extras = bool(spec["extras"] or spec["embedding"])

    if spec["model"] in NEURAL and not (spec["model"] == "mlp" and has_extras):
        recipe = resolve_recipe(spec["recipe"], smoke)
        curve = []
        model, views, training = fit_gnn(spec["model"], spec["edges"], recipe, graphs, seed, device, curve)
        for split, view in views.items():
            _, y, p = _scores(model, view)
            scores[split] = (y, p, view.time_step[view.labeled_mask].cpu().numpy())
        n_inputs = views["train"].num_node_features
    else:
        extra, extra_names, training = _extra_columns(spec, graphs, seed, device, smoke, cache)
        arrays = {}
        for split, graph in graphs.items():
            x = graph.x.numpy()
            if extra[split] is not None:
                x = np.hstack([x, extra[split]])
            mask = graph.labeled_mask.numpy()
            arrays[split] = (x, mask, graph)
        n_inputs = arrays["train"][0].shape[1]
        if spec["model"] in SKLEARN:
            set_seed(seed)
            fitted_at = time.perf_counter()
            estimator = build_sklearn(spec["model"], seed, smoke)
            x, mask, graph = arrays["train"]
            estimator.fit(x[mask], graph.y[graph.labeled_mask].numpy())
            positive = int(np.flatnonzero(estimator.classes_ == 1)[0])
            training["seconds"] = round(time.perf_counter() - fitted_at, 2)
            for split, (x, mask, graph) in arrays.items():
                scores[split] = (graph.y[graph.labeled_mask].numpy(), estimator.predict_proba(x[mask])[:, positive],
                                 graph.time_step[graph.labeled_mask].numpy())
        else:  # MLP on [x ; graph columns]: scale extra columns with train statistics
            columns = slice(graphs["train"].num_node_features, None)
            mean = arrays["train"][0][:, columns].mean(axis=0)
            std = arrays["train"][0][:, columns].std(axis=0) + 1e-6
            scaled = {}
            for split, (x, mask, graph) in arrays.items():
                x = x.copy()
                x[:, columns] = (x[:, columns] - mean) / std
                g = graph.clone()
                g.x = torch.from_numpy(x.astype(np.float32))
                scaled[split] = g
            recipe = resolve_recipe(spec["recipe"], smoke)
            curve = []
            model, views, fit_info = fit_gnn("mlp", "none", recipe, scaled, seed, device, curve)
            training.update(fit_info)
            for split, view in views.items():
                _, y, p = _scores(model, view)
                scores[split] = (y, p, view.time_step[view.labeled_mask].cpu().numpy())

    threshold = select_threshold(scores["validation"][0], scores["validation"][1])
    metrics = {"threshold_from": "validation", "training": training}
    for split, (y, p, steps) in scores.items():
        metrics[split] = summarize(y, p, threshold)
        write_per_step_csv(per_step_metrics(y, p, steps, threshold), out_dir / "per_timestep.csv", split)
    if "test" in scores and "rolling_step" not in spec:
        # Same predictions and threshold, pooled separately before and after the shutdown (RQ5).
        y, p, steps = scores["test"]
        before, after = steps < SHIFT_STEP, steps >= SHIFT_STEP
        if before.any() and after.any():
            metrics["test_by_period"] = {
                f"before_{SHIFT_STEP}": summarize(y[before], p[before], threshold),
                f"from_{SHIFT_STEP}": summarize(y[after], p[after], threshold),
            }
    metrics["seconds_total"] = round(time.perf_counter() - started, 2)

    config = describe(spec, seed, graphs, n_inputs, extra_names, smoke, device)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if curve:
        _write_curve(curve, out_dir / "curve.csv.gz")
    # metrics.json last: its presence marks the run as complete (used to resume).
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _write_curve(rows, path):
    keys = list(rows[0])
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        stream.write(",".join(keys) + "\n")
        for row in rows:
            stream.write(",".join(f"{row[k]:.6g}" if isinstance(row[k], float) else str(row[k]) for k in keys) + "\n")


def describe(spec, seed, graphs, n_inputs, extra_names, smoke, device):
    """config.json: the spec plus every resolved setting, in words and numbers."""
    neural = spec["model"] in NEURAL
    config = {
        **spec,
        "seed": seed,
        "smoke_test": smoke,
        "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else str(device),
        "feature_columns": {"local": "93 local transaction features", "all": "93 local + 72 neighbour aggregates"}[spec["features"]],
        "n_model_inputs": int(n_inputs),
        "n_extra_columns": len(extra_names),
        "edges_meaning": EDGE_VIEWS.get(spec["edges"], "no edges"),
        "splits": {split: {"steps": [int(g.time_step.min()), int(g.time_step.max())],
                           "nodes": int(g.num_nodes), "edges": int(g.edge_index.shape[1]),
                           "labelled": int(g.labeled_mask.sum()), "illicit": int((g.y == 1).sum())}
                   for split, g in graphs.items()},
        "threshold_rule": "maximise illicit F1 on validation, apply unchanged to other splits",
        "class_imbalance": "inverse-frequency class weights" if neural or spec["model"] == "mlp" else "class_weight=balanced",
    }
    if spec.get("recipe"):
        config["recipe_settings"] = {**resolve_recipe(spec["recipe"], smoke), "optimizer": "AdamW",
                                     "gradient_clip": 1.0, "hidden": HIDDEN, "dropout": DROPOUT,
                                     "layers": 2, "gat_heads": GAT_HEADS if spec["model"] == "gat" else None}
    if spec["model"] == "lr":
        config["sklearn_settings"] = LR_PARAMS
    if spec["model"] == "rf":
        config["sklearn_settings"] = {**RF_PARAMS, "n_estimators": 10 if smoke else RF_PARAMS["n_estimators"]}
    if spec["embedding"]:
        config["embedding_settings"] = {**spec["embedding"], "dim": HIDDEN, "train_nodes": f"out-of-fold, {OOF_FOLDS} contiguous step groups",
                                        "recipe_settings": resolve_recipe(spec["embedding"]["recipe"], smoke)}
    return config
