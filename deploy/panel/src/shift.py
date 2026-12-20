"""Regime shift at step 43: rolling-retrain windows and a pre/post summary.

Rolling retrain (CLAUDE.md section 4): to score test step t, train on steps
1..t-6, early-stop and choose the threshold on t-5..t-1, and score step t once.
At t = 35 these windows are exactly the static train/validation split.

The pre/post summary reads per_timestep.csv of any run folder (static or
rolling) and compares test steps 35-42 with 43-49.

    python -m src.shift --runs runs --output runs/shift_summary.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from src.data import PERIODS, load_graphs
from src.metrics import PER_STEP_K

SHIFT_STEP = 43  # first step after the dark-market shutdown
TEST_STEPS = tuple(range(PERIODS["test"][0], PERIODS["test"][1] + 1))
WINDOW = 5  # validation window length; also the label delay


def rolling_windows(t: int) -> dict:
    """Inclusive step ranges used to score step t."""
    if t - WINDOW - 1 < 1:
        raise ValueError(f"Step {t} leaves no training steps")
    return {
        "train": (1, t - WINDOW - 1),
        "validation": (t - WINDOW, t - 1),
        "score": (t, t),
    }


def load_steps(root: str, feature_set: str, last_step: int) -> Data:
    """One graph holding every step up to last_step.

    Loads only the splits needed, so a development run (last_step <= 34)
    never reads test labels. Nodes keep the train, validation, test order of
    load_graphs; no edges cross time steps, so joining the splits is exact.
    """
    names = [name for name, (first, _) in PERIODS.items() if first <= last_step]
    graphs = load_graphs(root=root, feature_set=feature_set, splits=names)
    parts = [graphs[name] for name in names]
    offsets = np.cumsum([0] + [part.num_nodes for part in parts[:-1]])
    joined = Data(
        x=torch.cat([part.x for part in parts]),
        edge_index=torch.cat(
            [part.edge_index + int(offset) for part, offset in zip(parts, offsets)], dim=1
        ),
        y=torch.cat([part.y for part in parts]),
        tx_id=torch.cat([part.tx_id for part in parts]),
        time_step=torch.cat([part.time_step for part in parts]),
    )
    joined.labeled_mask = joined.y >= 0
    joined.validate(raise_on_error=True)
    return joined


def step_window(graph: Data, first: int, last: int) -> Data:
    """Subgraph of steps first..last, nodes relabelled from zero."""
    mask = (graph.time_step >= first) & (graph.time_step <= last)
    if not mask.any().item():
        raise ValueError(f"No nodes in steps {first}-{last}")
    return graph.subgraph(mask)


def read_test_rows(path: Path) -> list:
    """Test rows of a per_timestep.csv as dicts with numbers (None if empty)."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    for row in rows:
        for key, value in row.items():
            if key != "split":
                row[key] = None if value == "" else float(value)
    return rows


def pre_post(rows: list, k: int = PER_STEP_K) -> dict:
    """Mean per-step illicit F1 and P@k before and after SHIFT_STEP.

    Steps with no illicit node have no F1, and missing values are skipped.
    """
    result = {}
    for name, keep in (("pre", lambda s: s < SHIFT_STEP), ("post", lambda s: s >= SHIFT_STEP)):
        part = [row for row in rows if keep(row["step"])]
        f1 = [row["illicit_f1"] for row in part if row["illicit_f1"] is not None]
        result[f"{name}_steps"] = len(part)
        result[f"{name}_illicit"] = int(sum(row["n_illicit"] for row in part))
        result[f"{name}_f1"] = float(np.mean(f1)) if f1 else None
        precision = [row[f"precision_at_{k}"] for row in part if row[f"precision_at_{k}"] is not None]
        result[f"{name}_p{k}"] = float(np.mean(precision)) if precision else None
    for metric in ("f1", f"p{k}"):
        pre, post = result[f"pre_{metric}"], result[f"post_{metric}"]
        result[f"{metric}_drop"] = None if pre is None or post is None else pre - post
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    table = []
    for path in sorted(Path(args.runs).glob("*/per_timestep.csv")):
        rows = read_test_rows(path)
        if not rows:
            continue  # development run without test rows
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        table.append({
            "run": path.parent.name,
            "protocol": config.get("protocol", "static"),
            "model": config.get("model"),
            "features": config.get("features"),
            "edges": config.get("edge_mode"),
            "seed": config.get("seed"),
            **pre_post(rows),
        })
    if not table:
        raise SystemExit(f"No run in {args.runs} has test rows in per_timestep.csv")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Wrote {len(table)} runs to {output}")


if __name__ == "__main__":
    main()
