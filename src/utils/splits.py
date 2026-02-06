"""Temporal and official split logic."""

from __future__ import annotations

import torch

from src.datasets.common import GraphData


def apply_temporal_split_elliptic(
    data: GraphData,
    node_time: torch.Tensor,
    train_range: tuple[int, int] = (1, 34),
    val_range: tuple[int, int] = (35, 41),
    test_range: tuple[int, int] = (42, 49),
) -> GraphData:
    """Apply temporal splits to an Elliptic++ GraphData based on node time steps.

    Only labeled nodes (y >= 0) are included in masks.
    """
    labeled = data.y >= 0
    train_mask = labeled & (node_time >= train_range[0]) & (node_time <= train_range[1])
    val_mask = labeled & (node_time >= val_range[0]) & (node_time <= val_range[1])
    test_mask = labeled & (node_time >= test_range[0]) & (node_time <= test_range[1])

    return GraphData(
        x=data.x,
        y=data.y,
        edge_index=data.edge_index,
        edge_type=data.edge_type,
        edge_time=data.edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=data.num_classes,
        num_relations=data.num_relations,
        num_time_steps=data.num_time_steps,
    )


def apply_temporal_split_dgraphfin(
    data: GraphData,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> GraphData:
    """Apply temporal split to DGraphFin based on edge timestamps.

    Nodes are assigned to splits based on their latest edge activity time.
    """
    edge_time = data.edge_time
    t_min = edge_time.min().item()
    t_max = edge_time.max().item()
    t_range = t_max - t_min

    t_train_end = t_min + train_ratio * t_range
    t_val_end = t_min + (train_ratio + val_ratio) * t_range

    num_nodes = data.x.size(0)
    node_latest = torch.full((num_nodes,), t_min, dtype=edge_time.dtype)
    src, dst = data.edge_index[0], data.edge_index[1]
    node_latest.scatter_reduce_(0, src, edge_time, reduce="amax", include_self=True)
    node_latest.scatter_reduce_(0, dst, edge_time, reduce="amax", include_self=True)

    labeled = data.y >= 0
    train_mask = labeled & (node_latest <= t_train_end)
    val_mask = labeled & (node_latest > t_train_end) & (node_latest <= t_val_end)
    test_mask = labeled & (node_latest > t_val_end)

    return GraphData(
        x=data.x,
        y=data.y,
        edge_index=data.edge_index,
        edge_type=data.edge_type,
        edge_time=data.edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=data.num_classes,
        num_relations=data.num_relations,
        num_time_steps=data.num_time_steps,
    )
