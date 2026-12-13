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
    args = parser.parse_args()
    commands = [[sys.executable, "-m", "scripts.run_suite", "--suite", suite, "--runs", "runs"]
                for suite in ("neural", "baselines", "hybrid")]
    sources = sorted(Path("src").glob("*.py")) + sorted(Path("scripts").glob("*.py"))
    plan = dict(static_suites=["neural", "baselines", "hybrid"], seeds=[42, 43, 44],
                features=["local", "all"], edges=["real", "shuffled", "none"],
                hidden=64, dropout=0.3, learning_rate=0.001, max_epochs=200, patience=20,
                final_test=args.final_test, rolling=args.rolling,
                source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    target = Path("outputs/comparison-plan.json")
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        if json.loads(target.read_text()) != plan:
            raise ValueError("Comparison plan changed; preserve prior evidence and inspect before proceeding")
    else:
        with target.open("x") as stream:
            json.dump(plan, stream, indent=2)
    for command in commands:
        subprocess.run(command + ["--plan-only"], check=True)
    for command in commands:
        subprocess.run(command, check=True)
    if args.final_test:
        Path("final_runs").mkdir(exist_ok=True)
        shutil.copy2(target, "final_runs/comparison-plan.json")
        subprocess.run([sys.executable, "-m", "scripts.finalize", "--runs", "runs",
                        "--output", "final_runs", "--device", "cuda", "--final-test"], check=True)
    if args.rolling:
        command = [sys.executable, "-m", "scripts.run_suite", "--suite", "rolling",
                   "--runs", "final_runs" if args.final_test else "rolling_validation"]
        if args.final_test:
            command.append("--final-test")
        subprocess.run(command, check=True)
    if args.final_test:
        subprocess.run([sys.executable, "-m", "src.shift", "--runs", "final_runs",
                        "--output", "final_runs/shift_summary.csv"], check=True)
        subprocess.run([sys.executable, "-m", "src.ablation", "--runs", "final_runs",
                        "--split", "test", "--out", "report/tables"], check=True)
    subprocess.run([sys.executable, "-m", "src.plots", "--runs",
                    "final_runs" if args.final_test else "runs", "--output", "report/figures"], check=True)
    print("Comparison complete. No test-based tuning was performed.", flush=True)


if __name__ == "__main__":
    main()
