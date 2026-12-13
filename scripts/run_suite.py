"""Freeze and execute reproducible suites; reuse complete matching runs only.

Defaults reproduce validation results. --final-test explicitly opts into the
final frozen protocol. Interrupted neural runs resume from latest.pt.
No thresholds or hyperparameters are selected from test results.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from src.reproducibility import DEFAULT_SEEDS


def make_plan(args):
    """Return independent commands with fixed settings and stable run names."""
    models = args.models or ({"neural": ["mlp", "gcn", "sage", "gat"],
                             "baselines": ["lr", "rf"], "rolling": ["rf", "gcn"],
                             "hybrid": ["gcn", "sage", "gat"]}[args.suite])
    allowed = {"neural": {"mlp", "gcn", "sage", "gat"},
               "baselines": {"lr", "rf"}, "rolling": {"rf", "gcn", "mlp", "sage", "gat", "lr"},
               "hybrid": {"gcn", "sage", "gat"}}
    if not set(models) <= allowed[args.suite]:
        raise ValueError("Model is not supported by the requested suite")
    plan = []
    for model in models:
        for features in args.features:
            modes = ["real"] if model == "mlp" else ["none"] if model in {"rf", "lr"} else args.edges
            if args.suite in {"rolling", "hybrid"}:
                modes = ["none"] if model in {"rf", "lr"} else ["real"]
            for mode in modes:
                for seed in args.seeds:
                    suffix = f"{model}_{features}" + (f"_{mode}" if model not in {"rf", "lr"} else "") + f"_s{seed}"
                    name = ("rolling_" if args.suite == "rolling" else "") + suffix
                    output = Path(args.runs) / name
                    if args.suite == "hybrid":
                        gnn_run = Path(args.runs) / suffix
                        name = "hybrid_" + suffix
                        output = Path(args.runs) / name
                        command = [sys.executable, "-m", "scripts.train_hybrid", "--gnn-run", str(gnn_run),
                                   "--root", args.root, "--output", str(output)]
                        if args.final_test:
                            command.append("--final-test")
                        expected = dict(model="hybrid", gnn_model=model, gnn_run=str(gnn_run),
                                        features=features, edge_mode=mode, seed=seed, data_root=args.root,
                                        final_test=args.final_test, n_estimators=100, max_depth=None,
                                        class_weight="balanced")
                        plan.append(dict(name=name, output=str(output), command=command, expected=expected))
                        continue
                    module = "scripts.rolling_retrain" if args.suite == "rolling" else "scripts.train_baselines" if model in {"lr", "rf"} else "scripts.train"
                    command = [sys.executable, "-m", module, "--model", model, "--features", features,
                               "--seed", str(seed), "--root", args.root, "--output", str(output)]
                    expected = {"model": model, "features": features, "seed": seed,
                                "data_root": args.root, "final_test": args.final_test}
                    if model not in {"lr", "rf"}:
                        command += ["--edges", mode, "--device", args.device, "--epochs", str(args.epochs),
                                    "--patience", str(args.patience), "--hidden", "64", "--dropout", "0.3", "--lr", "0.001"]
                        expected.update(edge_mode=mode, max_epochs=args.epochs, patience=args.patience,
                                        hidden=64, dropout=0.3, learning_rate=0.001, class_weighting=True)
                    else:
                        expected.update(n_estimators=100, max_depth=None, class_weight="balanced", C=1.0)
                    if args.suite == "rolling":
                        steps = "35-49" if args.final_test else "30-34"
                        command += ["--steps", steps]
                        expected.update(protocol="rolling", steps=steps)
                    if args.final_test:
                        command.append("--final-test")
                    plan.append({"name": name, "output": str(output), "command": command, "expected": expected})
    return plan


def complete(entry):
    """Refuse incompatible folders instead of overwriting or mixing protocols."""
    output = Path(entry["output"])
    config_path, metrics_path = output / "config.json", output / "metrics.json"
    if not metrics_path.is_file():
        return False
    if not config_path.is_file():
        raise ValueError(f"Metrics without configuration: {output}")
    config = json.loads(config_path.read_text())
    mismatches = {key: (config.get(key), val) for key, val in entry["expected"].items() if config.get(key) != val}
    if mismatches:
        raise ValueError(f"Incompatible existing run {output}: {mismatches}. Use a new runs folder.")
    metrics = json.loads(metrics_path.read_text())
    if config.get("protocol") == "rolling":
        return bool(metrics.get("windows")) and (output / "per_timestep.csv").is_file()
    split = "test" if config["final_test"] else "validation"
    artifact = output / ("model.joblib" if config["model"] in {"rf", "lr", "hybrid"} else "best.pt")
    block = metrics.get(split, {})
    score = block.get("illicit_f1")
    threshold = metrics.get("threshold")
    return (isinstance(score, (int, float)) and math.isfinite(score)
            and isinstance(threshold, (int, float)) and math.isfinite(threshold)
            and (output / "per_timestep.csv").is_file() and artifact.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["neural", "baselines", "rolling", "hybrid"], default="neural")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--features", nargs="+", choices=["local", "all"], default=["local", "all"])
    parser.add_argument("--edges", nargs="+", choices=["real", "shuffled", "none"], default=["real", "shuffled", "none"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=DEFAULT_SEEDS, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs and patience must be positive")
    plan = make_plan(args)
    canonical = json.dumps(plan, sort_keys=True)
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    manifest = Path(args.runs) / "manifests" / f"{args.suite}-{digest}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"protocol": "final frozen" if args.final_test else "validation development",
                                    "plan_sha256": digest, "runs": plan}, indent=2), encoding="utf-8")
    print(f"Frozen plan: {manifest} ({len(plan)} runs)", flush=True)
    if args.plan_only:
        return
    for index, entry in enumerate(plan, 1):
        if complete(entry):
            print(f"[{index}/{len(plan)}] Reusing {entry['name']}", flush=True)
            continue
        command = list(entry["command"])
        output = Path(entry["output"])
        if output.exists() and any(output.iterdir()):
            if (output / "latest.pt").is_file() and args.suite == "neural":
                command.append("--resume")
            else:
                raise ValueError(f"Incomplete non-resumable folder: {output}; preserve it and use a new run root")
        print(f"[{index}/{len(plan)}] Running {entry['name']}", flush=True)
        subprocess.run(command, check=True)
        if not complete(entry):
            raise RuntimeError(f"Run did not create the required artifacts: {output}")
    print(f"Suite complete: {len(plan)} runs. Manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
