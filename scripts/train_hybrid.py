"""Train a Random Forest on node features plus frozen GNN embeddings.

The GNN comes from a finished scripts.train run folder (its best.pt). The
graphs get the same features, edge mode and seed as that run, the RF the
same defaults as scripts.train_baselines, and the threshold is chosen on
validation as for every other model.

    python -m scripts.train_hybrid --gnn-run runs/gcn_local_real_s42 --output runs/hybrid_gcn_local_real_s42
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import joblib
import torch

from scripts.train import MODELS
from scripts.train_baselines import build_model, illicit_probabilities
from src.data import N_LOCAL_FEATURES, load_graphs, prepare_edges
from src.hybrid import hybrid_arrays
from src.metrics import per_step_metrics, select_threshold, summarize, write_per_step_csv
from src.reproducibility import set_seed


def load_gnn(run_dir):
    """Rebuild the frozen GNN saved by scripts.train in run_dir/best.pt."""
    saved = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    gnn_config = saved["config"]
    in_channels = N_LOCAL_FEATURES if gnn_config["features"] == "local" else 165
    model = MODELS[gnn_config["model"]](
        in_channels=in_channels,
        hidden_channels=gnn_config["hidden"],
        dropout=gnn_config["dropout"],
    )
    model.load_state_dict(saved["model"])
    model.eval()
    return model, gnn_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gnn-run", required=True, help="Folder of a finished scripts.train run")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--root", default=None, help="Default: the GNN run's data_root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.n_estimators < 1 or (args.max_depth is not None and args.max_depth < 1):
        parser.error("Invalid Random Forest settings")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    model, gnn_config = load_gnn(args.gnn_run)
    seed = gnn_config["seed"]
    set_seed(seed)
    root = args.root or gnn_config["data_root"]
    splits = ("train", "validation", "test") if args.final_test else ("train", "validation")
    graphs = load_graphs(root=root, feature_set=gnn_config["features"], splits=splits)
    arrays = {
        name: hybrid_arrays(model, prepare_edges(graph, gnn_config["edge_mode"], seed))
        for name, graph in graphs.items()
    }

    config = {
        "model": "hybrid",
        "gnn_model": gnn_config["model"],
        "gnn_run": args.gnn_run,
        "features": gnn_config["features"],
        "edge_mode": gnn_config["edge_mode"],
        "seed": seed,
        "embedding_dim": gnn_config["hidden"],
        "inputs": "node features + frozen GNN embeddings (AF + NE)",
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "class_weight": "balanced",
        "data_root": root,
        "split": "train:1-29;validation:30-34;test:35-49",
        "final_test": args.final_test,
    }
    print(json.dumps(config, indent=2), flush=True)

    forest = build_model(Namespace(
        model="rf", C=1.0, n_estimators=args.n_estimators,
        max_depth=args.max_depth, class_weight="balanced", seed=seed,
    ))
    x_train, y_train, _ = arrays["train"]
    forest.fit(x_train, y_train)

    x_validation, y_validation, validation_steps = arrays["validation"]
    validation_scores = illicit_probabilities(forest, x_validation)
    threshold = select_threshold(y_validation, validation_scores)
    result = {
        "threshold": float(threshold),
        "train": summarize(y_train, illicit_probabilities(forest, x_train), threshold),
        "validation": summarize(y_validation, validation_scores, threshold),
        "config": config,
    }
    write_per_step_csv(
        per_step_metrics(y_validation, validation_scores, validation_steps, threshold),
        output / "per_timestep.csv", "validation",
    )
    if args.final_test:
        x_test, y_test, test_steps = arrays["test"]
        test_scores = illicit_probabilities(forest, x_test)
        result["test"] = summarize(y_test, test_scores, threshold)
        write_per_step_csv(
            per_step_metrics(y_test, test_scores, test_steps, threshold),
            output / "per_timestep.csv", "test",
        )

    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    joblib.dump({"model": forest, "config": config}, output / "model.joblib")
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output / "metrics.json")
    print(f"Validation illicit F1: {result['validation']['illicit_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
