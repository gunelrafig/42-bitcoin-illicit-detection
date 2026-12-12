"""Train MLP, GCN, GraphSAGE or GAT on the temporal graphs."""

import argparse
import json
from pathlib import Path

import torch
from src.data import EDGE_MODES, load_graphs, prepare_edges
from src.metrics import per_step_metrics, select_threshold, summarize, write_per_step_csv
from src.models import MLP, GCN, SAGE, GAT
from src.reproducibility import DEFAULT_SEEDS, set_seed
from src.training import fit, predict_labelled


MODELS = {"mlp": MLP, "gcn": GCN, "sage": SAGE, "gat": GAT}


def training_class_weights(graph, device):
    """Compute inverse-frequency weights from labeled training nodes only."""
    labels = graph.y[graph.labeled_mask]
    if labels.numel() == 0 or (labels < 0).any().item():
        raise ValueError("Expected labeled training nodes with labels 0 or 1")
    counts = torch.bincount(labels, minlength=2)
    if (counts == 0).any().item():
        raise ValueError("Both classes must be present in labeled training nodes")
    total = counts.sum()
    weights = total.to(torch.float32) / (2 * counts.to(torch.float32))
    return counts, weights.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--features", choices=["local", "all"], default="local")
    parser.add_argument("--edges", choices=list(EDGE_MODES), default="real")
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=42)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--root", default="data/elliptic")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Also score test with the validation threshold; final frozen runs only.",
    )
    args = parser.parse_args()

    if (args.hidden < 1 or not 0 <= args.dropout < 1 or args.lr <= 0
            or args.epochs < 1 or args.patience < 1):
        parser.error("Invalid model or optimizer settings")

    if args.model == "mlp" and args.edges != "real":
        parser.error("MLP does not use edges; keep --edges real")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Run on a Slurm GPU allocation, or use --device cpu")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    set_seed(args.seed)

    output = Path(args.output)
    checkpoint = output / "latest.pt"

    if args.resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not args.resume and output.exists() and (
        not output.is_dir() or any(output.iterdir())
    ):
        raise FileExistsError("Use a new output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)

    splits = ("train", "validation", "test") if args.final_test else ("train", "validation")
    graphs = load_graphs(root=args.root, feature_set=args.features, splits=splits)
    graphs = {
        name: prepare_edges(graph, args.edges, args.seed)
        for name, graph in graphs.items()
    }
    train = graphs.pop("train").to(device)
    validation = graphs.pop("validation").to(device)
    test = graphs.pop("test", None)  # Keep test on CPU until final scoring.
    del graphs

    model_class = MODELS[args.model]
    model = model_class(
        in_channels=train.num_node_features,
        hidden_channels=args.hidden,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    class_counts = None
    class_weights = None
    if args.class_weights:
        class_counts, class_weights = training_class_weights(train, device)

    config = {
        "model": args.model,
        "features": args.features,
        "seed": args.seed,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "data_root": args.root,
        "final_test": args.final_test,
        "split": "train:1-29;validation:30-34;test:35-49",
        "preprocessing": "original dataset features",
        "edges": EDGE_MODES[args.edges],
        "edge_mode": args.edges,
        "class_weighting": args.class_weights,
        "class_counts": (
            {"licit_0": int(class_counts[0].item()),
             "illicit_1": int(class_counts[1].item())}
            if class_counts is not None
            else None
        ),
        "class_weights": (
            class_weights.detach().cpu().tolist()
            if class_weights is not None
            else None
        ),
        "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    print(json.dumps(config, indent=2), flush=True)

    result = fit(
        model,
        train,
        validation,
        optimizer,
        epochs=args.epochs,
        patience=args.patience,
        class_weights=class_weights,
        checkpoint_path=checkpoint,
        resume=args.resume,
        config=config,
    )

    best_epoch_record = next(
        item for item in result["history"]
        if item["epoch"] == result["best_epoch"]
    )
    result["best_epoch_train_loss"] = best_epoch_record["train_loss"]
    result["epochs_completed"] = len(result["history"])
    validation_y, validation_scores, validation_steps = predict_labelled(model, validation)
    threshold = select_threshold(validation_y, validation_scores)
    result["threshold"] = float(threshold)
    result["validation"] = summarize(validation_y, validation_scores, threshold)
    write_per_step_csv(
        per_step_metrics(validation_y, validation_scores, validation_steps, threshold),
        output / "per_timestep.csv", "validation",
    )

    if test is not None:
        # Reuse the validation threshold unchanged; never select it on test.
        test_y, test_scores, test_steps = predict_labelled(model, test.to(device))
        result["test"] = summarize(test_y, test_scores, threshold)
        write_per_step_csv(
            per_step_metrics(test_y, test_scores, test_steps, threshold),
            output / "per_timestep.csv", "test",
        )

    if class_counts is not None:
        result["training_class_counts"] = config["class_counts"]
        result["class_weights"] = config["class_weights"]

    # Added after fit so --resume may still extend --epochs (fit checks patience itself).
    config["max_epochs"] = args.epochs
    config["patience"] = args.patience
    result["config"] = config
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    result["parameter_count"] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        result["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 1024**3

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
        f"Best epoch: {result['best_epoch']} | "
        f"precision={result['validation']['illicit_precision']:.4f} | "
        f"recall={result['validation']['illicit_recall']:.4f} | "
        f"early_stopping={result['early_stopping_occurred']}",
        flush=True,
    )
    if "test" in result:
        print(f"Test illicit F1: {result['test']['illicit_f1']:.4f}", flush=True)
    if device.type == "cuda":
        print(f"Peak allocated GPU memory: {result['peak_allocated_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
