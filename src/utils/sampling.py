"""Neighbor sampling helpers for mini-batch GNN training."""

from __future__ import annotations

import torch
from typing import Any

from src.datasets.common import GraphData


def graphdata_to_pyg(data: GraphData) -> Any:
    """Convert our GraphData to a PyG Data object for use with loaders."""
    try:
        from torch_geometric.data import Data
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError(
            "torch_geometric is required for graph sampling utilities."
        ) from exc

    pyg = Data(
        x=data.x,
        y=data.y,
        edge_index=data.edge_index,
        edge_type=data.edge_type,
        edge_time=data.edge_time,
        train_mask=data.train_mask,
        val_mask=data.val_mask,
        test_mask=data.test_mask,
    )
    pyg.num_nodes = data.x.size(0)
    return pyg


def select_input_nodes(
    data: GraphData,
    mask: torch.Tensor,
    sampler_type: str = "standard",
    pos_fraction: float = 0.5,
) -> torch.Tensor:
    """Select seed nodes according to the configured sampling strategy."""
    if sampler_type not in {"standard", "balanced_pos"}:
        raise ValueError(
            f"Unknown sampler_type '{sampler_type}'. Use 'standard' or 'balanced_pos'."
        )

    all_idx = mask.nonzero(as_tuple=True)[0]
    if sampler_type == "standard":
        return all_idx

    if all_idx.numel() == 0:
        return all_idx

    y = data.y
    pos_idx = ((y == 1) & mask).nonzero(as_tuple=True)[0]
    neg_idx = ((y == 0) & mask).nonzero(as_tuple=True)[0]

    # Fall back when split lacks one class.
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return all_idx

    n_total = all_idx.numel()
    n_pos = int(round(n_total * pos_fraction))
    n_pos = max(1, min(n_total - 1, n_pos))
    n_neg = n_total - n_pos

    pos_choice = pos_idx[torch.randint(0, pos_idx.numel(), (n_pos,))]
    neg_choice = neg_idx[torch.randint(0, neg_idx.numel(), (n_neg,))]
    input_nodes = torch.cat([pos_choice, neg_choice], dim=0)
    perm = torch.randperm(input_nodes.numel())
    return input_nodes[perm]


def get_neighbor_loader(
    data: GraphData,
    mask: torch.Tensor,
    num_neighbors: list[int] | None = None,
    batch_size: int = 1024,
    shuffle: bool = True,
    sampler_type: str = "standard",
    pos_fraction: float = 0.5,
) -> Any:
    """Create a PyG NeighborLoader for mini-batch training.

    Args:
        data: GraphData instance.
        mask: Boolean mask selecting seed nodes.
        num_neighbors: Fanout per layer, e.g. [15, 10] for 2 layers.
        batch_size: Number of seed nodes per batch.
        shuffle: Whether to shuffle seed nodes.
        sampler_type: Seed-node sampler ('standard' or 'balanced_pos').
        pos_fraction: Positive-node target fraction for balanced sampling.
    """
    if num_neighbors is None:
        num_neighbors = [15, 10]

    try:
        from torch_geometric.loader import NeighborLoader
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError(
            "torch_geometric is required for graph neighbor sampling."
        ) from exc

    pyg_data = graphdata_to_pyg(data)
    input_nodes = select_input_nodes(
        data=data,
        mask=mask,
        sampler_type=sampler_type,
        pos_fraction=pos_fraction,
    )

    loader = NeighborLoader(
        pyg_data,
        num_neighbors=num_neighbors,
        input_nodes=input_nodes,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    return loader
