"""Hybrid model helpers: frozen GNN embeddings joined to node features.

Weber et al. (2019) "AF + NE": the GNN is trained, early-stopped and frozen
first (scripts.train); a Random Forest is then trained on [x_v ; h_v], where
h_v is the GNN's last hidden layer (forward(..., return_emb=True)).

Limitation: train-node embeddings come from a GNN that saw those labels, so
they can look more informative on train than on later steps. Always compare
with RF on x_v alone (scripts.train_baselines --model rf).
"""

import numpy as np
import torch


@torch.no_grad()
def labelled_embeddings(model, graph) -> np.ndarray:
    """Hidden-layer embeddings of labelled nodes, in predict_labelled order."""
    model.eval()
    embeddings = model(graph.x, graph.edge_index, return_emb=True)
    if not torch.isfinite(embeddings).all().item():
        raise FloatingPointError("Embeddings are not finite")
    return embeddings[graph.labeled_mask].cpu().numpy()


def hybrid_arrays(model, graph):
    """Return [x ; h], labels and time steps of labelled nodes."""
    mask = graph.labeled_mask
    features = np.hstack((graph.x[mask].cpu().numpy(), labelled_embeddings(model, graph)))
    return features, graph.y[mask].cpu().numpy(), graph.time_step[mask].cpu().numpy()
