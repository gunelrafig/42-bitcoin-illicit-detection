"""Shared training and evaluation steps for MLP, GCN and GraphSAGE."""

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def train_step(model, graph, optimizer, class_weights=None):
    """Perform one full-batch update using known training labels."""
    mask = graph.labeled_mask
    if not mask.any().item():
        raise ValueError("The training graph has no labeled nodes")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    logits = model(graph.x, graph.edge_index)
    loss = F.cross_entropy(
        logits[mask],
        graph.y[mask],
        weight=class_weights,
    )

    if not torch.isfinite(loss).item():
        raise FloatingPointError("Training loss is not finite")

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True,
    )
    optimizer.step()

    return loss.detach().item()


@torch.no_grad()
def evaluate(model, graph):
    """Evaluate known labels using unweighted loss and illicit F1."""
    mask = graph.labeled_mask
    if not mask.any().item():
        raise ValueError("The evaluation graph has no labeled nodes")

    model.eval()
    logits = model(graph.x, graph.edge_index)[mask]
    targets = graph.y[mask]

    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Evaluation logits are not finite")

    loss = F.cross_entropy(logits, targets).item()
    predictions = logits.argmax(dim=1)

    illicit_f1 = f1_score(
        targets.cpu().numpy(),
        predictions.cpu().numpy(),
        pos_label=1,
        average="binary",
        zero_division=0,
    )

    return {
        "loss": loss,
        "illicit_f1": float(illicit_f1),
        "labeled_nodes": int(mask.sum().item()),
    }



def fit(
    model,
    train_graph,
    validation_graph,
    optimizer,
    epochs=200,
    patience=20,
    class_weights=None,
    checkpoint_path=None,
    resume=False,
    config=None,
):
    """Train, checkpoint each epoch and restore the best weights.

    epochs is the total target epoch count, including resumed epochs.
    Resume requires the same data, model, optimizer and configuration.
    """
    import copy

    from src.checkpoint import load_checkpoint, save_checkpoint

    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if resume and checkpoint_path is None:
        raise ValueError("Resume requires a checkpoint path")
    if checkpoint_path is not None and config is None:
        raise ValueError("Checkpointing requires a run configuration")

    checkpoint_config = {
        "run": copy.deepcopy(config),
        "patience": patience,
        "class_weights": (
            class_weights.detach().cpu().tolist()
            if class_weights is not None
            else None
        ),
    }

    state = {
        "epoch": 0,
        "history": [],
        "best_state": None,
        "best_score": None,
        "best_epoch": None,
        "stale_epochs": 0,
    }

    if resume:
        state = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            expected_config=checkpoint_config,
        )

    if epochs < state["epoch"]:
        raise ValueError("epochs is smaller than the saved epoch")

    for epoch in range(state["epoch"] + 1, epochs + 1):
        if state["stale_epochs"] >= patience:
            break

        train_loss = train_step(
            model,
            train_graph,
            optimizer,
            class_weights=class_weights,
        )
        validation = evaluate(model, validation_graph)

        state["history"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation["loss"],
            "validation_illicit_f1": validation["illicit_f1"],
        })

        score = (
            validation["illicit_f1"],
            -validation["loss"],
        )

        if state["best_score"] is None or score > state["best_score"]:
            state["best_score"] = score
            state["best_epoch"] = epoch
            state["best_state"] = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            state["stale_epochs"] = 0
        else:
            state["stale_epochs"] += 1

        state["epoch"] = epoch

        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                training_state=state,
                config=checkpoint_config,
            )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation['loss']:.4f} | "
            f"validation_illicit_f1={validation['illicit_f1']:.4f}",
            flush=True,
        )

        if state["stale_epochs"] >= patience:
            print("Early stopping triggered.", flush=True)
            break

    model.load_state_dict(state["best_state"])
    model.eval()

    return {
        "history": state["history"],
        "best_epoch": state["best_epoch"],
        "best_validation_illicit_f1": state["best_score"][0],
        "best_validation_loss": -state["best_score"][1],
        "early_stopping_occurred": state["stale_epochs"] >= patience,
    }


@torch.no_grad()
def predict_labelled(model, graph) -> tuple:
    """Return labelled-node targets, illicit probabilities and time steps.

    Arrays follow the original node order. Unknown nodes remain available
    for message passing but are excluded from the returned predictions.
    """
    mask = graph.labeled_mask
    if not mask.any().item():
        raise ValueError("The graph has no labelled nodes")

    model.eval()
    logits = model(graph.x, graph.edge_index)[mask]

    if logits.shape != (int(mask.sum().item()), 2):
        raise ValueError("Expected two logits per labelled node")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Prediction logits are not finite")

    targets = graph.y[mask]
    if not ((targets == 0) | (targets == 1)).all().item():
        raise ValueError("Labelled targets must be 0 or 1")

    scores = torch.softmax(logits, dim=1)[:, 1]
    time_steps = graph.time_step[mask]

    return (
        targets.cpu().numpy(),
        scores.cpu().numpy(),
        time_steps.cpu().numpy(),
    )
