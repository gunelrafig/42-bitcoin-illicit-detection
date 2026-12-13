"""Score frozen static checkpoints on test without fitting or changing thresholds.

Creates a fingerprinted manifest before reading test. Completed identical results
are reused. An interrupted test attempt requires inspection, never an automatic
repeat. Only load trusted project checkpoints and joblib estimators.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib
import torch

from scripts.train_hybrid import load_gnn
from scripts.train_baselines import labeled_arrays, illicit_probabilities
from src.data import load_graphs, prepare_edges
from src.hybrid import hybrid_arrays
from src.metrics import summarize, per_step_metrics, write_per_step_csv
from src.training import predict_labelled


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evidence(source):
    source = Path(source).resolve()
    config = json.loads((source / "config.json").read_text())
    metrics = json.loads((source / "metrics.json").read_text())
    if config.get("protocol", "static") != "static" or config.get("final_test") or "test" in metrics:
        raise ValueError(f"Expected an untested static validation run: {source}")
    if metrics.get("config") != config or not metrics.get("validation"):
        raise ValueError(f"Configuration/evidence mismatch: {source}")
    threshold = metrics.get("threshold")
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"Invalid frozen validation threshold: {source}")
    artifact = "model.joblib" if config["model"] in {"lr", "rf", "hybrid"} else "best.pt"
    files = {name: digest(source / name) for name in
             ("config.json", "metrics.json", "per_timestep.csv", artifact)}
    if config["model"] == "hybrid":
        files["gnn_checkpoint"] = digest(Path(config["gnn_run"]) / "best.pt")
    return {"source": str(source), "files": files, "config": config}


def score_frozen(entry, output, device="cpu"):
    source, output = Path(entry["source"]), Path(output)
    if evidence(source) != entry:
        raise ValueError("Source changed after the final plan was frozen")
    receipt = output / "source.json"
    if (output / "metrics.json").is_file():
        if json.loads(receipt.read_text()) != entry:
            raise ValueError("Existing final result has different provenance")
        return  # Never read test a second time for a completed run.
    if output.exists():
        raise FileExistsError(f"Inspect the interrupted final attempt before proceeding: {output}")
    config = dict(entry["config"])
    result = json.loads((source / "metrics.json").read_text())
    neural = config["model"] not in {"lr", "rf", "hybrid"}
    if neural:
        model, saved = load_gnn(source)
        model = model.to(device)
    else:
        saved = joblib.load(source / "model.joblib")
        model, saved = saved["model"], saved["config"]
    if saved != config:
        raise ValueError("Saved model configuration differs from the frozen run")
    gnn = None
    if config["model"] == "hybrid":
        gnn, gnn_config = load_gnn(config["gnn_run"])
        for key in ("features", "edge_mode", "seed"):
            if config[key] != gnn_config[key]:
                raise ValueError("Hybrid and embedding source disagree")
    output.mkdir(parents=True)
    receipt.write_text(json.dumps(entry, indent=2))
    (output / "TEST_STARTED").write_text("Frozen test attempt; inspect before any retry.\n")
    graph = load_graphs(root=config["data_root"], feature_set=config["features"], splits=("test",))["test"]
    graph = prepare_edges(graph, config["edge_mode"], config["seed"])
    if neural:
        y, scores, steps = predict_labelled(model, graph.to(device))
    else:
        x, y, steps = hybrid_arrays(gnn, graph) if gnn is not None else labeled_arrays(graph)
        scores = illicit_probabilities(model, x)
    result["test"] = summarize(y, scores, result["threshold"])
    config.update(final_test=True, source_run=str(source), evaluation="frozen checkpoint; no refitting")
    result["config"] = config
    result["source_fingerprints"] = entry["files"]
    shutil.copy2(source / "per_timestep.csv", output / "per_timestep.csv")
    write_per_step_csv(per_step_metrics(y, scores, steps, result["threshold"]), output / "per_timestep.csv", "test")
    (output / "config.json").write_text(json.dumps(config, indent=2))
    if neural:
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "config": config}, output / "best.pt")
    else:
        joblib.dump({"model": model, "config": config}, output / "model.joblib")
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(output / "metrics.json")
    print(f"Finalized {source.name}", flush=True)



def validate_matrix(runs):
    """Require exactly the declared 90 validation runs, with no stray run folders."""
    from argparse import Namespace
    from scripts.run_suite import make_plan, complete
    planned = []
    for suite in ("neural", "baselines", "hybrid"):
        planned += make_plan(Namespace(suite=suite, models=None, features=["local", "all"],
            edges=["real", "shuffled", "none"], seeds=[42, 43, 44], runs=str(runs),
            root="unused", final_test=False, device="cpu", epochs=200, patience=20))
    expected = {entry["name"] for entry in planned}
    actual = {p.name for p in Path(runs).iterdir() if p.is_dir() and p.name != "manifests"}
    if actual != expected:
        raise ValueError(f"Validation matrix mismatch: missing={sorted(expected-actual)}, stray={sorted(actual-expected)}")
    for entry in planned:
        config = json.loads((Path(entry["output"]) / "config.json").read_text())
        entry["expected"]["data_root"] = config["data_root"]
        if not complete(entry):
            raise ValueError(f"Incomplete validation run: {entry['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="final_runs")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--final-test", action="store_true", required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA scoring requires a Slurm allocation")
    if args.require_complete:
        validate_matrix(args.runs)
    output = Path(args.output)
    manifest = output / "frozen.json"
    entries = [evidence(p.parent) for p in sorted(Path(args.runs).glob("*/metrics.json"))
               if not p.parent.name.startswith("rolling_")]
    if not entries:
        parser.error("No completed validation runs found")
    if manifest.exists():
        if json.loads(manifest.read_text()) != entries:
            raise ValueError("The final source plan changed")
    else:
        output.mkdir(parents=True, exist_ok=True)
        with manifest.open("x") as stream:
            json.dump(entries, stream, indent=2)
    for entry in entries:
        score_frozen(entry, output / Path(entry["source"]).name, args.device)


if __name__ == "__main__":
    main()
