"""Back up run evidence without raw data; checkpoints are opt-in, never Git inputs."""
import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="outputs/team42-results.zip")
    parser.add_argument("--checkpoints", action="store_true")
    args = parser.parse_args()
    root, output = Path(args.runs), Path(args.output)
    if output.exists():
        raise FileExistsError("Choose a new backup filename")
    allowed = {"config.json", "metrics.json", "per_timestep.csv", "source.json"}
    if args.checkpoints:
        allowed |= {"best.pt", "model.joblib"}
    paths = sorted(p for p in root.glob("*/*") if p.is_file() and p.name in allowed)
    paths += sorted((root / "manifests").glob("*.json"))
    paths += [root / name for name in ("frozen.json", "comparison-plan.json", "shift_summary.csv")
              if (root / name).is_file()]
    if not paths:
        raise FileNotFoundError("No run artifacts found")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in paths:
            archive.write(item, "runs/" + item.relative_to(root).as_posix())
    print(f"Backed up {len(paths)} artifacts to {output}")


if __name__ == "__main__":
    main()
