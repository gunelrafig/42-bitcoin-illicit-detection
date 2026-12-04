"""Train MLP or GCN using temporal training and validation graphs."""

import argparse
import json
from pathlib import Path

import torch

from src.data import load_graphs
from src.models import MLP, GCN
from src.reproducibility import DEFAULT_SEEDS, set_seed
from src.training import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "gcn"], required=True)
    parser.add_argument("--features", choices=["local", "all"], default="local")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.hidden < 1 or not 0 <= args.dropout < 1 or args.lr <= 0:
        parser.error("Invalid model or optimizer settings")

    if not torch.cuda.is_available():
        raise RuntimeError("Run this script in a Slurm GPU allocation")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    set_seed(args.seed)

    output = Path(args.output)
    checkpoint = output / "latest.pt"

    if args.resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)

    graphs = load_graphs(root=args.root, feature_set=args.features)
    train = graphs.pop("train").to(device)
    validation = graphs.pop("validation").to(device)
    del graphs

    model_class = {"mlp": MLP, "gcn": GCN}[args.model]
    model = model_class(
        in_channels=train.num_node_features,
        hidden_channels=args.hidden,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    config = {
        "model": args.model,
        "features": args.features,
        "seed": args.seed,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "data_root": str(Path(args.root).resolve()),
        "split": "train:1-29;validation:30-34;test:35-49",
        "preprocessing": "original dataset features",
        "edges": "original directed edges",
        "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(device),
    }

    print(json.dumps(config, indent=2), flush=True)

    result = fit(
        model,
        train,
        validation,
        optimizer,
        epochs=args.epochs,
        patience=args.patience,
        checkpoint_path=checkpoint,
        resume=args.resume,
        config=config,
    )

    torch.cuda.synchronize(device)
    result["config"] = config
    result["parameter_count"] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    result["peak_allocated_gib"] = (
        torch.cuda.max_memory_allocated(device) / 1024**3
    )
    result["peak_reserved_gib"] = (
        torch.cuda.max_memory_reserved(device) / 1024**3
    )

    torch.save(
        {"model": model.state_dict(), "config": config},
        output / "best.pt",
    )

    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output / "metrics.json")

    print(
        f"Best validation illicit F1: "
        f"{result['best_validation_illicit_f1']:.4f}",
        flush=True,
    )
    print(
        f"Peak allocated GPU memory: "
        f"{result['peak_allocated_gib']:.3f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
