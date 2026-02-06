"""Neighbor sampling helpers for mini-batch GNN training."""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from src.datasets.common import GraphData


def graphdata_to_pyg(data: GraphData) -> Data:
    """Convert our GraphData to a PyG Data object for use with loaders."""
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


def get_neighbor_loader(
    data: GraphData,
    mask: torch.Tensor,
    num_neighbors: list[int] | None = None,
    batch_size: int = 1024,
    shuffle: bool = True,
) -> NeighborLoader:
    """Create a PyG NeighborLoader for mini-batch training.

    Args:
        data: GraphData instance.
        mask: Boolean mask selecting seed nodes.
        num_neighbors: Fanout per layer, e.g. [15, 10] for 2 layers.
        batch_size: Number of seed nodes per batch.
        shuffle: Whether to shuffle seed nodes.
    """
    if num_neighbors is None:
        num_neighbors = [15, 10]

    pyg_data = graphdata_to_pyg(data)
    input_nodes = mask.nonzero(as_tuple=True)[0]

    loader = NeighborLoader(
        pyg_data,
        num_neighbors=num_neighbors,
        input_nodes=input_nodes,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    return loader
