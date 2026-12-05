"""Train Logistic Regression or Random Forest on temporal train/validation graphs."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_graphs
from src.reproducibility import DEFAULT_SEEDS, set_seed


def labeled_arrays(graph):
    """Return features and binary labels of labeled nodes only."""
    mask = graph.labeled_mask.numpy()
    return graph.x.numpy()[mask], graph.y.numpy()[mask]


def evaluate(model, x, y):
    """Return illicit-class metrics, handling class order and single-class y."""
    classes = model.classes_
    positive_columns = np.flatnonzero(classes == 1)
    if positive_columns.size != 1:
        raise ValueError("Training data must contain the illicit class (label 1)")
    probabilities = model.predict_proba(x)[:, positive_columns.item()]
    predictions = (probabilities >= 0.5).astype(np.int64)

    return {
        "illicit_f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
        "illicit_precision": float(precision_score(y, predictions, pos_label=1, zero_division=0)),
        "illicit_recall": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
        "pr_auc": (
            float(average_precision_score(y, probabilities))
            if np.unique(y).size == 2
            else None
        ),
        "labeled_nodes": int(len(y)),
    }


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
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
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
    graphs = load_graphs(root=args.root, feature_set=args.features)
    x_train, y_train = labeled_arrays(graphs["train"])
    x_validation, y_validation = labeled_arrays(graphs["validation"])
    del graphs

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
    }
    print(json.dumps(config, indent=2), flush=True)

    model = build_model(args)
    model.fit(x_train, y_train)
    train_metrics = evaluate(model, x_train, y_train)
    validation_metrics = evaluate(model, x_validation, y_validation)
    result = {
        "best_validation_illicit_f1": validation_metrics["illicit_f1"],
        "train": train_metrics,
        "validation": validation_metrics,
        "config": config,
    }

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
