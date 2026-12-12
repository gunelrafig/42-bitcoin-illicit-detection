"""Shared evaluation metrics for every model (neural, baselines, hybrid).

All functions take labelled nodes only: y_true in {0, 1} (1 = illicit) and
scores = predicted probability of the illicit class, as 1-D NumPy arrays.

Choose the decision threshold on validation with select_threshold() and
apply that same threshold, unchanged, to test. Ranking metrics (PR-AUC,
Precision@k) and calibration metrics (Brier, ECE) do not use the threshold.
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)


THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
DEFAULT_KS = (50, 100, 200, 500)
PER_STEP_K = 20


def _check_inputs(y_true, scores):
    """Return validated 1-D arrays of equal length."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape != scores.shape:
        raise ValueError("y_true and scores must have the same length")
    if y_true.size == 0:
        raise ValueError("Metrics need at least one labelled node")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (licit) and 1 (illicit)")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    return y_true, scores


def threshold_metrics(y_true, scores, threshold):
    """Illicit-class F1, precision and recall at one decision threshold."""
    y_true, scores = _check_inputs(y_true, scores)
    predictions = (scores >= threshold).astype(np.int64)
    return {
        "illicit_f1": float(f1_score(y_true, predictions, zero_division=0)),
        "illicit_precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "illicit_recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def select_threshold(y_true, scores, grid=THRESHOLD_GRID):
    """Return the threshold with the best illicit F1 (use validation only).

    Ties: closest to 0.50, then higher precision, then lower threshold.
    """
    candidates = []
    for threshold in grid:
        row = threshold_metrics(y_true, scores, float(threshold))
        candidates.append((
            -row["illicit_f1"],
            abs(float(threshold) - 0.5),
            -row["illicit_precision"],
            float(threshold),
        ))
    return min(candidates)[3]


def precision_at_k(y_true, scores, k):
    """Share of true illicit nodes among the k highest-scored nodes.

    Models an analyst who can review only k transactions. If k is larger than
    the number of nodes, all nodes are used.

    Ties: nodes with equal scores keep their input order (stable sort). When
    many scores tie at the cut-off (e.g. Random Forest giving 1.0 to many
    nodes), which tied nodes enter the top k depends only on that order.
    """
    y_true, scores = _check_inputs(y_true, scores)
    if k is None or k >= y_true.size:
        k = y_true.size
    if k < 1:
        raise ValueError("k must be a positive integer")
    order = np.argsort(-scores, kind="stable")
    top = order[:k]
    return float(y_true[top].mean())


def reliability_bins(y_true, scores, n_bins=10):
    """Per-bin data for a reliability diagram, with equal-width probability bins.

    Bin i holds scores in (i/n_bins, (i+1)/n_bins]; score 0 goes to bin 0.
    Per bin: count = number of nodes, confidence = mean predicted probability,
    accuracy = observed illicit share (None for an empty bin). ECE uses the
    same bins, so the diagram and the ECE number always agree.
    """
    y_true, scores = _check_inputs(y_true, scores)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.searchsorted(edges, scores, side="left") - 1, 0, n_bins - 1)
    count, confidence, accuracy = [], [], []
    for b in range(n_bins):
        in_bin = bins == b
        count.append(int(in_bin.sum()))
        confidence.append(float(scores[in_bin].mean()) if in_bin.any() else None)
        accuracy.append(float(y_true[in_bin].mean()) if in_bin.any() else None)
    return {"n_bins": n_bins, "count": count, "confidence": confidence, "accuracy": accuracy}


def expected_calibration_error(y_true, scores, n_bins=10):
    """ECE with equal-width probability bins (Guo et al., 2017).

    For each bin: |observed illicit rate - mean predicted probability|,
    weighted by the share of nodes in the bin. Bins from reliability_bins().
    """
    bins = reliability_bins(y_true, scores, n_bins)
    total = sum(bins["count"])
    ece = 0.0
    for count, confidence, accuracy in zip(bins["count"], bins["confidence"], bins["accuracy"]):
        if count:
            ece += count / total * abs(accuracy - confidence)
    return float(ece)


def summarize(y_true, scores, threshold, ks=DEFAULT_KS):
    """All headline metrics for one split at a fixed threshold."""
    y_true, scores = _check_inputs(y_true, scores)
    both_classes = np.unique(y_true).size == 2
    result = {
        "threshold": float(threshold),
        "n_labelled": int(y_true.size),
        "n_illicit": int(y_true.sum()),
        # Precision of a random ranking = illicit share among labelled nodes.
        "random_precision": float(y_true.mean()),
        **threshold_metrics(y_true, scores, threshold),
        "pr_auc": (
            float(average_precision_score(y_true, scores)) if both_classes else None
        ),
        "brier": float(brier_score_loss(y_true, scores)),
        "ece": expected_calibration_error(y_true, scores),
        # Per-bin data for the reliability diagram (src/plots_calibration.py).
        "reliability": reliability_bins(y_true, scores),
    }
    for k in ks:
        result[f"precision_at_{k}"] = precision_at_k(y_true, scores, k)
    return result


def per_step_metrics(y_true, scores, time_steps, threshold, k=PER_STEP_K):
    """One row per time step: counts, illicit F1 and Precision@k.

    illicit_f1 is None for a step with no illicit nodes: F1 is undefined
    there (like pr_auc in summarize), not a failure.
    """
    y_true, scores = _check_inputs(y_true, scores)
    time_steps = np.asarray(time_steps).ravel()
    if time_steps.shape != y_true.shape:
        raise ValueError("time_steps must match y_true")

    rows = []
    for step in np.unique(time_steps):
        selected = time_steps == step
        step_y, step_scores = y_true[selected], scores[selected]
        rows.append({
            "step": int(step),
            "n_labelled": int(step_y.size),
            "n_illicit": int(step_y.sum()),
            "illicit_f1": (
                threshold_metrics(step_y, step_scores, threshold)["illicit_f1"]
                if step_y.any() else None
            ),
            f"precision_at_{k}": precision_at_k(step_y, step_scores, k),
        })
    return rows


SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}


def write_per_step_csv(rows, path, split):
    """Write the per-step rows of one split to CSV.

    Rows of the same split already in the file are replaced, so re-running
    into the same output folder never duplicates them. Rows of other splits
    are kept. None is written as an empty cell.
    """
    if not rows:
        raise ValueError("No per-step rows to write")
    path = Path(path)
    new_rows = [{"split": split, **row} for row in rows]
    kept = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            kept = [row for row in csv.DictReader(stream) if row["split"] != split]
    all_rows = sorted(
        kept + new_rows,
        key=lambda row: (SPLIT_ORDER.get(row["split"], len(SPLIT_ORDER)), int(row["step"])),
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(new_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
