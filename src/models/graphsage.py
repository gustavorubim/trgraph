"""GraphSAGE baseline — standard message passing, ignores edge type and time."""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGEModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = dropout

        for i in range(num_layers):
            in_c = in_dim if i == 0 else hidden_dim
            out_c = hidden_dim
            self.convs.append(SAGEConv(in_c, out_c))
            self.norms.append(nn.LayerNorm(out_c))

        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, edge_index)
            h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = h
        return self.classifier(x)

    def get_embeddings(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, edge_index)
            h = norm(h)
            h = F.relu(h)
            x = h
        return x

    @property
    def uses_graph(self) -> bool:
        return True
