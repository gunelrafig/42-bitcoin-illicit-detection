"""Check uninterrupted and resumed training equivalence."""

import tempfile
from pathlib import Path

import torch
from torch_geometric.data import Data

from src.models import GCN, MLP, SAGE
from src.reproducibility import set_seed
from src.training import fit


def make_graph():
    graph = Data(
        x=torch.tensor([
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.2],
            [0.8, 0.1, 1.0],
            [0.2, 0.9, 0.0],
            [0.5, 0.5, 0.5],
        ]),
        edge_index=torch.tensor([
            [0, 1, 2, 3, 4],
            [1, 2, 3, 4, 0],
        ], dtype=torch.long),
        y=torch.tensor([0, 1, 0, 1, -1]),
    )
    graph.labeled_mask = graph.y >= 0
    return graph


def make_model(model_class):
    model = model_class(in_channels=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    return model, optimizer


def main():
    for model_class in (MLP, GCN, SAGE):
        graph = make_graph()

        set_seed(42)
        continuous_model, continuous_optimizer = make_model(model_class)
        continuous = fit(
            continuous_model,
            graph,
            graph,
            continuous_optimizer,
            epochs=4,
            patience=10,
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "latest.pt"
            config = {
                "model": model_class.__name__,
                "in_channels": 3,
                "hidden_channels": 64,
                "dropout": 0.3,
                "optimizer": "Adam",
                "learning_rate": 0.01,
                "seed": 42,
                "dataset": "synthetic-check",
            }

            set_seed(42)
            first_model, first_optimizer = make_model(model_class)
            fit(
                first_model,
                graph,
                graph,
                first_optimizer,
                epochs=2,
                patience=10,
                checkpoint_path=checkpoint,
                config=config,
            )

            resumed_model, resumed_optimizer = make_model(model_class)
            resumed = fit(
                resumed_model,
                graph,
                graph,
                resumed_optimizer,
                epochs=4,
                patience=10,
                checkpoint_path=checkpoint,
                resume=True,
                config=config,
            )

            assert continuous == resumed
            for name, value in continuous_model.state_dict().items():
                assert torch.equal(value, resumed_model.state_dict()[name]), name

        print(f"{model_class.__name__}: uninterrupted/resumed equivalence passed.")

    print("All training resume checks passed.")


if __name__ == "__main__":
    main()
