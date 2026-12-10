"""Rolling retrain over test steps (CLAUDE.md section 4, src/shift.py).

For each step t: train on 1..t-6, early-stop and choose the threshold on
t-5..t-1, score step t once. Steps 30-34 are a development run that never
reads test labels; steps from 35 on need --final-test.

    python -m scripts.rolling_retrain --model rf --final-test --output runs/rolling_rf_local_s42
    python -m scripts.rolling_retrain --model gcn --steps 30-34 --device cpu --epochs 5 --output runs/dev_rolling_gcn
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from scripts.train import MODELS, training_class_weights
from scripts.train_baselines import build_model, illicit_probabilities, labeled_arrays
from src.data import EDGE_MODES, PERIODS, prepare_edges
from src.metrics import (
    PER_STEP_K, per_step_metrics, select_threshold, summarize, threshold_metrics,
    write_per_step_csv,
)
from src.reproducibility import DEFAULT_SEEDS, set_seed
from src.shift import SHIFT_STEP, load_steps, rolling_windows, step_window
from src.training import fit, predict_labelled

SKLEARN_MODELS = ("lr", "rf")


def parse_steps(text):
    first, _, last = text.partition("-")
    first, last = int(first), int(last or first)
    if not 1 <= first <= last <= PERIODS["test"][1]:
        raise argparse.ArgumentTypeError("steps must look like 35-49")
    return list(range(first, last + 1))


def score_sklearn(args, windows):
    """Fit RF/LR on the train window; return validation and score-step predictions."""
    x_train, y_train, _ = labeled_arrays(windows["train"])
    model = build_model(Namespace(
        model=args.model, C=1.0, n_estimators=args.n_estimators,
        max_depth=args.max_depth, class_weight="balanced", seed=args.seed,
    ))
    model.fit(x_train, y_train)
    outputs = {}
    for name in ("validation", "score"):
        x, y, steps = labeled_arrays(windows[name])
        outputs[name] = (y, illicit_probabilities(model, x), steps)
    return outputs, {}


def score_neural(args, windows, device):
    """Train a fresh model with early stopping on the validation window."""
    train = windows["train"].to(device)
    validation = windows["validation"].to(device)
    _, class_weights = training_class_weights(train, device)
    model = MODELS[args.model](
        in_channels=train.num_node_features, hidden_channels=args.hidden, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    result = fit(model, train, validation, optimizer, epochs=args.epochs,
                 patience=args.patience, class_weights=class_weights)
    outputs = {
        "validation": predict_labelled(model, validation),
        "score": predict_labelled(model, windows["score"].to(device)),
    }
    return outputs, {
        "best_epoch": result["best_epoch"],
        "epochs_completed": len(result["history"]),
        "history": result["history"],  # per-epoch losses and F1, for src.plots
    }


def pooled(y, scores, thresholds):
    """Threshold metrics over many steps, each step with its own threshold."""
    predictions = (scores >= thresholds).astype(float)
    # threshold_metrics at 0.5 on 0/1 predictions = metrics of those predictions.
    return threshold_metrics(y, predictions, 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=[*SKLEARN_MODELS, *MODELS], required=True)
    parser.add_argument("--features", choices=["local", "all"], default="local")
    parser.add_argument("--edges", choices=list(EDGE_MODES), default="real")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--steps", type=parse_steps, default=parse_steps("35-49"))
    parser.add_argument("--final-test", action="store_true",
                        help="Required for steps from 35 on; final frozen runs only.")
    # Neural settings (same defaults as scripts.train)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    # Random Forest settings (same defaults as scripts.train_baselines)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if max(args.steps) >= PERIODS["test"][0] and not args.final_test:
        parser.error("Steps from 35 on score test labels: add --final-test (final sweep only)")
    sklearn_model = args.model in SKLEARN_MODELS
    if sklearn_model or args.model == "mlp":
        args.edges = "none" if sklearn_model else "real"  # these models ignore edges
    if not sklearn_model and args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Run on a Slurm GPU allocation, or use --device cpu")
    device = torch.device("cpu" if sklearn_model else args.device)

    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new output directory")
    output.mkdir(parents=True, exist_ok=True)

    config = {
        "protocol": "rolling",
        "rule": "score t: train 1..t-6, early-stop and threshold on t-5..t-1",
        "label_delay_steps": 5,
        "model": args.model,
        "features": args.features,
        "edge_mode": args.edges,
        "edges": EDGE_MODES[args.edges],
        "seed": args.seed,
        "steps": f"{args.steps[0]}-{args.steps[-1]}",
        "final_test": args.final_test,
        "data_root": args.root,
        "class_weighting": True,
    }
    if sklearn_model:
        config.update(n_estimators=args.n_estimators, max_depth=args.max_depth,
                      class_weight="balanced", C=1.0)
    else:
        config.update(hidden=args.hidden, dropout=args.dropout, learning_rate=args.lr,
                      optimizer="Adam", max_epochs=args.epochs, patience=args.patience)
    print(json.dumps(config, indent=2), flush=True)

    graph = load_steps(args.root, args.features, last_step=max(args.steps))
    windows_out, step_rows, collected = [], {}, []
    for t in args.steps:
        set_seed(args.seed)  # same start for every step; t = 35 matches the static run
        ranges = rolling_windows(t)
        windows = {
            name: prepare_edges(step_window(graph, *bounds), args.edges, args.seed)
            for name, bounds in ranges.items()
        }
        if sklearn_model:
            outputs, extra = score_sklearn(args, windows)
        else:
            outputs, extra = score_neural(args, windows, device)
        threshold = select_threshold(*outputs["validation"][:2])
        y, scores, steps = outputs["score"]

        split = "test" if t >= PERIODS["test"][0] else "validation"
        step_rows.setdefault(split, []).extend(per_step_metrics(y, scores, steps, threshold))
        collected.append((t, y, scores, threshold))
        windows_out.append({
            "step": t,
            "train_steps": "{}-{}".format(*ranges["train"]),
            "validation_steps": "{}-{}".format(*ranges["validation"]),
            "threshold": float(threshold),
            **extra,
            "scored": summarize(y, scores, threshold, ks=(PER_STEP_K, 50, 100)),
        })
        print(f"step {t}: trained on {windows_out[-1]['train_steps']}, "
              f"threshold {threshold:.2f} chosen on {windows_out[-1]['validation_steps']}", flush=True)

    for split, rows in step_rows.items():
        write_per_step_csv(rows, output / "per_timestep.csv", split)

    result = {"config": config, "windows": windows_out}
    for name, keep in (("pre_shift", lambda t: t < SHIFT_STEP), ("post_shift", lambda t: t >= SHIFT_STEP)):
        part = [item for item in collected if keep(item[0])]
        if part:
            y = np.concatenate([item[1] for item in part])
            scores = np.concatenate([item[2] for item in part])
            thresholds = np.concatenate([np.full(item[1].size, item[3]) for item in part])
            result[name] = {"steps": [item[0] for item in part], "n_illicit": int(y.sum()),
                            **pooled(y, scores, thresholds)}

    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output / "metrics.json")
    print(f"Wrote {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
