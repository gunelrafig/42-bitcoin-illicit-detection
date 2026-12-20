"""Threshold analysis for a saved GraphSAGE checkpoint on validation (development only).

Uses the same grid and rule as the reported runs (src.metrics.select_threshold),
so the best threshold here is the one scripts/train.py picks for the same model.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.data import EDGE_MODES, load_graphs, prepare_edges
from src.metrics import THRESHOLD_GRID, select_threshold, threshold_metrics
from src.models import SAGE
from src.reproducibility import set_seed


EXPECTED_CONFIG = {
    "model": "sage",
    "features": "local",
    "seed": 42,
    "hidden": 64,
    "learning_rate": 0.001,
    "optimizer": "Adam",
    "edge_mode": "real",
    "edges": EDGE_MODES["real"],
    "split": "train:1-29;validation:30-34;test:35-49",
}


def score_thresholds(targets, probabilities):
    """Score every threshold of the shared grid; pick the best with select_threshold."""
    rows = []
    for value in THRESHOLD_GRID:
        threshold = float(value)
        scores = threshold_metrics(targets, probabilities, threshold)
        predictions = (probabilities >= threshold).astype(np.int64)
        rows.append({
            "threshold": threshold,
            "illicit_f1": scores["illicit_f1"],
            "precision": scores["illicit_precision"],
            "recall": scores["illicit_recall"],
            "confusion_matrix": confusion_matrix(
                targets, predictions, labels=[0, 1]
            ).tolist(),
        })

    best_threshold = select_threshold(targets, probabilities)
    best = next(row for row in rows if row["threshold"] == best_threshold)
    baseline = next(row for row in rows if row["threshold"] == 0.50)
    return rows, best, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="runs/sage_local_real_s42_50ep/best.pt",
    )
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--output",
        default="runs/threshold_analysis_sage_local_real_s42",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--require-class-weighting",
        action="store_true",
        help="Fail unless the checkpoint was trained with class weights.",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new, empty output directory")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu")
    device = torch.device(args.device)

    # This checkpoint contains only model weights and its run config.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint.get("config", {})
    mismatches = {
        key: (config.get(key), value)
        for key, value in EXPECTED_CONFIG.items()
        if config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Checkpoint does not match the requested run: {mismatches}")
    try:
        hidden_channels = int(config["hidden"])
        dropout = float(config["dropout"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Checkpoint must record valid hidden and dropout settings"
        ) from error
    if hidden_channels < 1 or not 0 <= dropout < 1:
        raise ValueError("Checkpoint has invalid hidden or dropout settings")
    if args.require_class_weighting and not config.get("class_weighting"):
        raise ValueError("Checkpoint configuration does not record class weighting")
    if args.require_class_weighting and len(config.get("class_weights", [])) != 2:
        raise ValueError("Expected two saved class weights in checkpoint config")

    set_seed(int(config["seed"]))
    data_root = args.root or config["data_root"]
    if Path(data_root).is_absolute():
        try:
            data_root = os.path.relpath(data_root, Path.cwd())
        except ValueError:
            pass
    summary_checkpoint_config = dict(config)
    summary_checkpoint_config["data_root"] = str(data_root)
    validation = load_graphs(
        root=data_root,
        feature_set=config["features"],
        splits=("validation",),
    )["validation"]
    validation = prepare_edges(validation, config["edge_mode"], int(config["seed"])).to(device)

    model = SAGE(
        in_channels=validation.num_node_features,
        hidden_channels=hidden_channels,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    with torch.inference_mode():
        logits = model(validation.x, validation.edge_index)
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        mask = validation.labeled_mask
        targets = validation.y[mask].cpu().numpy()
        positive_probabilities = probabilities[mask].cpu().numpy()

    rows, best, baseline = score_thresholds(targets, positive_probabilities)
    gain = best["illicit_f1"] - baseline["illicit_f1"]
    summary = {
        "checkpoint": str(checkpoint_path),
        "data_root": str(data_root),
        "model_config": {
            **EXPECTED_CONFIG,
            "dropout": dropout,
        },
        "checkpoint_config": summary_checkpoint_config,
        "class_weighting": config.get("class_weighting", False),
        "class_weights": config.get("class_weights"),
        "evaluated_split": "validation (time steps 30-34) only",
        "labeled_validation_nodes": int(mask.sum().item()),
        "threshold_rule": "predict illicit (1) when softmax probability >= threshold",
        "threshold_grid": {"start": 0.01, "stop": 0.99, "step": 0.01},
        "tie_breaking": (
            "src.metrics.select_threshold: highest F1; then closest "
            "to 0.50; then higher precision; then lower threshold"
        ),
        "best": best,
        "threshold_0_50": baseline,
        "absolute_f1_gain_over_0_50": gain,
        "material_improvement_absolute_f1_threshold": 0.02,
        "materially_improves_f1": gain >= 0.02,
        "validation_threshold_tuning_note": (
            "The best threshold is selected and scored on the same validation set; "
            "this is a development result, not an unbiased final estimate."
        ),
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "threshold_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output / "threshold_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "threshold", "illicit_f1", "precision", "recall",
                "confusion_matrix",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "confusion_matrix": json.dumps(row["confusion_matrix"]),
            })

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
