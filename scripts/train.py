"""Train MLP or GCN using temporal training and validation graphs."""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.data import load_graphs, shuffle_edges
from src.models import MLP, GCN, SAGE
from src.reproducibility import DEFAULT_SEEDS, set_seed
from src.training import fit


MODELS = {"mlp": MLP, "gcn": GCN, "sage": SAGE}
EDGE_DESCRIPTIONS = {
    "real": "original directed edges",
    "shuffled": "destinations shuffled within each time step",
    "none": "no edges",
}


def prepare_edges(graph, mode, seed):
    """Return a graph with requested edges; shuffle while still on CPU."""
    if mode == "real":
        return graph
    if mode == "shuffled":
        return shuffle_edges(graph, seed)
    graph = graph.clone()
    graph.edge_index = torch.empty((2, 0), dtype=torch.long)
    return graph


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


@torch.no_grad()
def validation_classification_metrics(model, graph):
    """Calculate threshold-0.50 metrics on labeled validation nodes."""
    mask = graph.labeled_mask
    logits = model(graph.x, graph.edge_index)[mask]
    targets = graph.y[mask].cpu().numpy()
    predictions = logits.argmax(dim=1).cpu().numpy()
    return {
        "precision": float(precision_score(
            targets, predictions, pos_label=1, zero_division=0
        )),
        "recall": float(recall_score(
            targets, predictions, pos_label=1, zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--features", choices=["local", "all"], default="local")
    parser.add_argument("--edges", choices=list(EDGE_DESCRIPTIONS), default="real")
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
    parser.add_argument("--class-weights", action="store_true")
    args = parser.parse_args()

    if args.hidden < 1 or not 0 <= args.dropout < 1 or args.lr <= 0:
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

    graphs = load_graphs(
        root=args.root,
        feature_set=args.features,
        splits=("train", "validation"),
    )
    train = prepare_edges(graphs.pop("train"), args.edges, args.seed).to(device)
    validation = prepare_edges(
        graphs.pop("validation"), args.edges, args.seed
    ).to(device)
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
        "data_root": str(Path(args.root).resolve()),
        "split": "train:1-29;validation:30-34;test:35-49",
        "preprocessing": "original dataset features",
        "edges": EDGE_DESCRIPTIONS[args.edges],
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
    result.update(validation_classification_metrics(model, validation))
    if class_counts is not None:
        result["training_class_counts"] = config["class_counts"]
        result["class_weights"] = config["class_weights"]

    result["config"] = config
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
        f"precision={result['precision']:.4f} | "
        f"recall={result['recall']:.4f} | "
        f"confusion_matrix={result['confusion_matrix']} | "
        f"early_stopping={result['early_stopping_occurred']}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"Peak allocated GPU memory: {result['peak_allocated_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
