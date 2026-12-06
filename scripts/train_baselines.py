"""Train Logistic Regression or Random Forest on temporal train/validation graphs."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_graphs, prepare_edges
from src.metrics import per_step_metrics, select_threshold, summarize, write_per_step_csv
from src.reproducibility import DEFAULT_SEEDS, set_seed


def labeled_arrays(graph):
    """Return features, binary labels and time steps for labeled nodes."""
    mask = graph.labeled_mask.numpy()
    return graph.x.numpy()[mask], graph.y.numpy()[mask], graph.time_step.numpy()[mask]


def illicit_probabilities(model, x):
    """Return illicit probabilities using the estimator's actual class order."""
    classes = model.classes_
    positive_columns = np.flatnonzero(classes == 1)
    if positive_columns.size != 1:
        raise ValueError("Training data must contain the illicit class (label 1)")
    return model.predict_proba(x)[:, positive_columns.item()]


def build_model(args):
    class_weight = None if args.class_weight == "none" else "balanced"

    if args.model == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=args.C,
                class_weight=class_weight,
                max_iter=2000,
                random_state=args.seed,
            ),
        )

    return RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=args.seed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lr", "rf"], required=True)
    parser.add_argument("--features", choices=["local", "all"], default="local")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.C <= 0 or args.n_estimators < 1:
        parser.error("Invalid model settings")
    if args.max_depth is not None and args.max_depth < 1:
        parser.error("--max-depth must be positive")

    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    splits = ("train", "validation", "test") if args.final_test else ("train", "validation")
    graphs = load_graphs(root=args.root, feature_set=args.features, splits=splits)
    graphs = {name: prepare_edges(graph, "none", args.seed) for name, graph in graphs.items()}
    x_train, y_train, _ = labeled_arrays(graphs["train"])
    x_validation, y_validation, validation_steps = labeled_arrays(graphs["validation"])

    config = {
        "model": args.model,
        "features": args.features,
        "seed": args.seed,
        "C": args.C,
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "class_weight": args.class_weight,
        "data_root": str(Path(args.root).resolve()),
        "split": "train:1-29;validation:30-34;test:35-49",
        "preprocessing": "StandardScaler fitted on train" if args.model == "lr" else "original dataset features",
        "edges": "not used",
        "edge_mode": "none",
        "final_test": args.final_test,
    }
    print(json.dumps(config, indent=2), flush=True)

    model = build_model(args)
    model.fit(x_train, y_train)
    train_scores = illicit_probabilities(model, x_train)
    validation_scores = illicit_probabilities(model, x_validation)
    threshold = select_threshold(y_validation, validation_scores)
    train_metrics = summarize(y_train, train_scores, threshold)
    validation_metrics = summarize(y_validation, validation_scores, threshold)
    write_per_step_csv(
        per_step_metrics(y_validation, validation_scores, validation_steps, threshold),
        output / "per_timestep.csv", "validation",
    )
    result = {
        "best_validation_illicit_f1": validation_metrics["illicit_f1"],
        "threshold": float(threshold),
        "train": train_metrics,
        "validation": validation_metrics,
        "config": config,
    }
    if args.final_test:
        x_test, y_test, test_steps = labeled_arrays(graphs["test"])
        test_scores = illicit_probabilities(model, x_test)
        result["test"] = summarize(y_test, test_scores, threshold)
        write_per_step_csv(
            per_step_metrics(y_test, test_scores, test_steps, threshold),
            output / "per_timestep.csv", "test",
        )

    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "config": config}, output / "model.joblib")
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output / "metrics.json")
    print(
        f"Validation illicit F1: {validation_metrics['illicit_f1']:.4f} | "
        f"PR-AUC: {validation_metrics['pr_auc'] if validation_metrics['pr_auc'] is not None else 'undefined (one class)'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
