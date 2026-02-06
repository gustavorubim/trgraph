"""MLP baselines — node features only, no graph structure."""

import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 2, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h)

    def get_embeddings(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        h = F.relu(self.fc1(x))
        return h

    @property
    def uses_graph(self) -> bool:
        return False


class DeepMLP(nn.Module):
    """Deeper MLP baseline with comparable parameter count to graph models."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        out_dim: int = 2,
        num_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(num_layers):
            in_c = in_dim if i == 0 else hidden_dim
            self.layers.append(nn.Linear(in_c, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = layer(h)
            h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)

    def get_embeddings(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = layer(h)
            h = norm(h)
            h = F.relu(h)
        return h

    @property
    def uses_graph(self) -> bool:
        return False
