"""TR-GNN: Temporal-Relational Graph Neural Network.

Combines relation embeddings and time embeddings in the message function,
then uses mean aggregation and a residual update.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class TRGNNConv(MessagePassing):
    """Single TR-GNN convolution layer.

    Message: m = MLP([h_src || e_r || e_t])
    Aggregation: mean
    Update: h_dst = LayerNorm(h_dst + UpdateMLP(agg))
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rel_dim: int,
        time_dim: int,
        aggr: str = "mean",
        attn_heads: int = 4,
    ):
        if aggr not in {"mean", "sum", "add", "attn"}:
            raise ValueError(f"Unsupported aggregation '{aggr}'. Use one of: mean, sum, add, attn.")
        self.use_attention = aggr == "attn"
        pyg_aggr = "add" if aggr in {"sum", "attn"} else aggr
        super().__init__(aggr=pyg_aggr, flow="source_to_target")
        self.attn_heads = attn_heads
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_dim + rel_dim + time_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        if self.use_attention:
            self.attn_score = nn.Linear(2 * in_dim + rel_dim + time_dim, attn_heads)
        self.update_mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.norm = nn.LayerNorm(out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, edge_index, edge_rel_emb, edge_time_emb):
        agg = self.propagate(edge_index, x=x, edge_rel_emb=edge_rel_emb, edge_time_emb=edge_time_emb)
        h_update = self.update_mlp(agg)
        h_residual = self.residual_proj(x)
        return self.norm(h_residual + h_update)

    def message(self, x_i, x_j, edge_rel_emb, edge_time_emb, index):
        combined = torch.cat([x_j, edge_rel_emb, edge_time_emb], dim=-1)
        msg = self.msg_mlp(combined)
        if not self.use_attention:
            return msg

        attn_input = torch.cat([x_i, x_j, edge_rel_emb, edge_time_emb], dim=-1)
        alpha = self.attn_score(attn_input)
        alpha = F.leaky_relu(alpha, negative_slope=0.2)
        alpha = softmax(alpha, index=index)
        alpha = alpha.mean(dim=-1, keepdim=True)
        return msg * alpha


class TRGNN(nn.Module):
    """Temporal-Relational GNN with learned relation and time embeddings."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_relations: int = 1,
        num_time_steps: int = 100,
        rel_dim: int = 32,
        time_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        aggr: str = "mean",
        time_encoding: str = "absolute",
        attn_heads: int = 4,
        use_relation: bool = True,
        use_time: bool = True,
    ):
        super().__init__()
        self.use_relation = use_relation
        self.use_time = use_time
        self.dropout = dropout
        self.time_encoding = time_encoding
        self.num_time_steps = num_time_steps

        if self.time_encoding not in {"absolute", "relative"}:
            raise ValueError(
                f"Unsupported time_encoding '{self.time_encoding}'. Use 'absolute' or 'relative'."
            )

        actual_rel_dim = rel_dim if use_relation else 0
        actual_time_dim = time_dim if use_time else 0

        if use_relation:
            self.rel_embedding = nn.Embedding(num_relations, rel_dim)
        if use_time:
            self.time_embedding = nn.Embedding(num_time_steps, time_dim)

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_c = in_dim if i == 0 else hidden_dim
            self.convs.append(
                TRGNNConv(
                    in_c,
                    hidden_dim,
                    actual_rel_dim,
                    actual_time_dim,
                    aggr=aggr,
                    attn_heads=attn_heads,
                )
            )

        self.classifier = nn.Linear(hidden_dim, out_dim)

    def _compute_relative_edge_time(self, edge_index, edge_time):
        if edge_time is None:
            return edge_time
        if edge_time.numel() == 0:
            return edge_time

        num_nodes = int(edge_index.max().item()) + 1 if edge_index.numel() > 0 else 0
        if num_nodes == 0:
            return edge_time

        t_min = edge_time.min()
        node_latest = edge_time.new_full((num_nodes,), t_min)
        src, dst = edge_index[0], edge_index[1]
        node_latest.scatter_reduce_(0, src, edge_time, reduce="amax", include_self=True)
        node_latest.scatter_reduce_(0, dst, edge_time, reduce="amax", include_self=True)
        rel_time = node_latest[dst] - edge_time
        return rel_time.clamp(min=0, max=self.num_time_steps - 1)

    def _compute_edge_embeddings(self, x, edge_index, edge_type, edge_time):
        if self.use_relation and edge_type is not None:
            edge_rel_emb = self.rel_embedding(edge_type)
        else:
            edge_rel_emb = x.new_zeros(edge_index.size(1), 0)

        if self.use_time and edge_time is not None:
            if self.time_encoding == "relative":
                time_ids = self._compute_relative_edge_time(edge_index, edge_time)
            else:
                time_ids = edge_time
            edge_time_emb = self.time_embedding(time_ids)
        else:
            edge_time_emb = x.new_zeros(edge_index.size(1), 0)

        return edge_rel_emb, edge_time_emb

    def _run_convs(self, x, edge_index, edge_rel_emb, edge_time_emb):
        h = x
        for conv in self.convs:
            h = conv(h, edge_index, edge_rel_emb, edge_time_emb)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        edge_rel_emb, edge_time_emb = self._compute_edge_embeddings(x, edge_index, edge_type, edge_time)
        h = self._run_convs(x, edge_index, edge_rel_emb, edge_time_emb)
        return self.classifier(h)

    def get_embeddings(self, x, edge_index, edge_type=None, edge_time=None, **kwargs):
        edge_rel_emb, edge_time_emb = self._compute_edge_embeddings(x, edge_index, edge_type, edge_time)
        h = x
        for conv in self.convs:
            h = conv(h, edge_index, edge_rel_emb, edge_time_emb)
            h = F.relu(h)
        return h

    @property
    def uses_graph(self) -> bool:
        return True
