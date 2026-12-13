"""Execute the fixed comparison without refitting completed static models.

Validation training -> frozen checkpoint test -> separate rolling protocol.
No search or parameter changes are performed after test is opened.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="final_runs")
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--plan", default="outputs/comparison-plan.json")
    args = parser.parse_args()
    commands = [[sys.executable, "-m", "scripts.run_suite", "--suite", suite, "--runs", args.runs, "--root", args.root, "--device", args.device]
                for suite in ("neural", "baselines", "hybrid")]
    sources = [Path(name) for name in (
        "src/models.py", "src/data.py", "src/training.py", "src/metrics.py",
        "src/checkpoint.py", "src/reproducibility.py", "src/hybrid.py", "src/shift.py",
        "scripts/train.py", "scripts/train_baselines.py", "scripts/train_hybrid.py",
        "scripts/rolling_retrain.py", "scripts/run_suite.py", "scripts/finalize.py",
    ) if Path(name).is_file()]
    plan = dict(static_suites=["neural", "baselines", "hybrid"], seeds=[42, 43, 44],
                features=["local", "all"], edges=["real", "shuffled", "none"],
                hidden=64, dropout=0.3, learning_rate=0.001, max_epochs=200, patience=20,
                runs=args.runs, data_root=args.root,
                source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    target = Path(args.plan)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if json.loads(target.read_text()) != plan:
            raise ValueError("Comparison plan changed; preserve prior evidence and inspect before proceeding")
    else:
        with target.open("x") as stream:
            json.dump(plan, stream, indent=2)
    if not args.final_test and not args.rolling:
        for command in commands:
            subprocess.run(command + ["--plan-only"], check=True)
        for command in commands:
            subprocess.run(command, check=True)
    if args.final_test:
        Path(args.output).mkdir(parents=True,exist_ok=True)
        shutil.copy2(target, Path(args.output) / "comparison-plan.json")
        subprocess.run([sys.executable, "-m", "scripts.finalize", "--runs", args.runs,
                        "--output", args.output, "--device", args.device, "--root", args.root, "--require-complete", "--final-test"], check=True)
    if args.rolling:
        command = [sys.executable, "-m", "scripts.run_suite", "--suite", "rolling",
                   "--runs", args.output if args.final_test else args.runs + "_rolling_validation", "--root", args.root, "--device", args.device]
        if args.final_test:
            command.append("--final-test")
        subprocess.run(command, check=True)
    if args.final_test:
        subprocess.run([sys.executable, "-m", "src.shift", "--runs", args.output,
                        "--output", str(Path(args.output) / "shift_summary.csv")], check=True)
        subprocess.run([sys.executable, "-m", "src.ablation", "--runs", args.output,
                        "--split", "test", "--out", "report/tables"], check=True)
    subprocess.run([sys.executable, "-m", "src.plots", "--runs",
                    args.output if args.final_test else args.runs, "--output", "report/figures"], check=True)
    print("Comparison complete. No test-based tuning was performed.", flush=True)


if __name__ == "__main__":
    main()
