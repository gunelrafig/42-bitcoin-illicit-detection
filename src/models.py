"""MLP and GCN models for binary transaction classification."""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLP(nn.Module):
    """Feature-only baseline returning two logits per node."""

    def __init__(self, in_channels, hidden_channels=64, dropout=0.3):
        super().__init__()
        self.input_layer = nn.Linear(in_channels, hidden_channels)
        self.output_layer = nn.Linear(hidden_channels, 2)
        self.dropout = dropout

    def forward(self, x, edge_index=None, return_emb=False):
        x = self.input_layer(x)
        x = F.relu(x)
        if return_emb:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_layer(x)


class GCN(nn.Module):
    """Two graph-convolution layers returning two logits per node."""

    def __init__(self, in_channels, hidden_channels=64, dropout=0.3):
        super().__init__()
        self.input_layer = GCNConv(
            in_channels,
            hidden_channels,
            cached=False,
        )
        self.output_layer = GCNConv(
            hidden_channels,
            2,
            cached=False,
        )
        self.dropout = dropout

    def forward(self, x, edge_index, return_emb=False):
        x = self.input_layer(x, edge_index)
        x = F.relu(x)
        if return_emb:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_layer(x, edge_index)


class SAGE(nn.Module):
    """Two GraphSAGE layers (mean aggregation) returning two logits per node."""

    def __init__(self, in_channels, hidden_channels=64, dropout=0.3):
        super().__init__()
        self.input_layer = SAGEConv(in_channels, hidden_channels)
        self.output_layer = SAGEConv(hidden_channels, 2)
        self.dropout = dropout

    def forward(self, x, edge_index, return_emb=False):
        x = self.input_layer(x, edge_index)
        x = F.relu(x)
        if return_emb:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_layer(x, edge_index)


class GAT(nn.Module):
    """Two graph-attention layers returning two logits per node.

    The first layer concatenates `heads` attention heads of size hidden_channels // heads, so
    the hidden size (and the embedding used by the hybrid) is hidden_channels, as for the
    other models. Dropout and ReLU follow MLP, GCN and SAGE; only the aggregation differs.
    """

    def __init__(self, in_channels, hidden_channels=64, dropout=0.3, heads=4):
        super().__init__()
        if hidden_channels % heads:
            raise ValueError("hidden_channels must be divisible by heads")
        self.input_layer = GATConv(in_channels, hidden_channels // heads, heads=heads)
        self.output_layer = GATConv(hidden_channels, 2, heads=1)
        self.dropout = dropout

    def forward(self, x, edge_index, return_emb=False):
        x = self.input_layer(x, edge_index)
        x = F.relu(x)
        if return_emb:
            return x
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_layer(x, edge_index)
