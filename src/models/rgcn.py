"""R-GCN baseline — uses edge types, ignores edge time."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class RGCNModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_relations: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_bases: int | None = None,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = dropout

        # Use basis decomposition if many relations to limit parameters
        if num_bases is None:
            num_bases = min(num_relations, 4)

        for i in range(num_layers):
            in_c = in_dim if i == 0 else hidden_dim
            self.convs.append(
                RGCNConv(in_c, hidden_dim, num_relations=num_relations, num_bases=num_bases)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, edge_index, edge_type)
            h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = h
        return self.classifier(x)

    def get_embeddings(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, edge_index, edge_type)
            h = norm(h)
            h = F.relu(h)
            x = h
        return x

    @property
    def uses_graph(self) -> bool:
        return True
