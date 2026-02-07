from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class GraphData:
    """Common schema for all dataset loaders.

    Attributes:
        x: Node feature matrix [num_nodes, d].
        y: Node labels. -1 indicates unknown/unlabeled.
        edge_index: Directed edges [2, num_edges].
        edge_type: Integer relation id per edge [num_edges].
        edge_time: Integer timestamp per edge [num_edges].
        train_mask: Boolean mask for training nodes.
        val_mask: Boolean mask for validation nodes.
        test_mask: Boolean mask for test nodes.
        num_classes: Number of label classes (excluding unknown).
        num_relations: Number of distinct edge types.
        num_time_steps: Number of distinct time buckets.
    """

    x: Tensor
    y: Tensor
    edge_index: Tensor
    edge_type: Tensor
    edge_time: Tensor
    train_mask: Tensor
    val_mask: Tensor
    test_mask: Tensor
    num_classes: int = 2
    num_relations: int = 1
    num_time_steps: int = 1

    def to(self, device: torch.device | str) -> "GraphData":
        return GraphData(
            x=self.x.to(device),
            y=self.y.to(device),
            edge_index=self.edge_index.to(device),
            edge_type=self.edge_type.to(device),
            edge_time=self.edge_time.to(device),
            train_mask=self.train_mask.to(device),
            val_mask=self.val_mask.to(device),
            test_mask=self.test_mask.to(device),
            num_classes=self.num_classes,
            num_relations=self.num_relations,
            num_time_steps=self.num_time_steps,
        )

    def summary(self) -> str:
        labeled = (self.y >= 0).sum().item()
        lines = [
            f"Nodes: {self.x.size(0)}, Features: {self.x.size(1)}",
            f"Edges: {self.edge_index.size(1)}",
            f"Relations: {self.num_relations}, Time steps: {self.num_time_steps}",
            f"Labels: {self.num_classes} classes, {labeled} labeled",
            f"Train: {self.train_mask.sum().item()}, Val: {self.val_mask.sum().item()}, Test: {self.test_mask.sum().item()}",
        ]
        if labeled > 0:
            for c in range(self.num_classes):
                count = (self.y == c).sum().item()
                lines.append(f"  Class {c}: {count} ({100*count/labeled:.1f}%)")
        return "\n".join(lines)


def preprocess_features(
    x: Tensor,
    train_mask: Tensor,
    feature_scaling: str = "none",
    missing_indicators: bool = False,
    missing_sentinel: float = -1.0,
) -> Tensor:
    """Apply optional feature preprocessing using train-split statistics only."""
    if feature_scaling not in {"none", "zscore_train"}:
        raise ValueError(
            f"Unsupported feature_scaling '{feature_scaling}'. Use 'none' or 'zscore_train'."
        )

    x_proc = x.float()

    if feature_scaling == "zscore_train":
        train_x = x_proc[train_mask]
        if train_x.numel() > 0:
            mean = train_x.mean(dim=0, keepdim=True)
            std = train_x.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-6)
            x_proc = (x_proc - mean) / std

    if missing_indicators:
        indicators = (x == missing_sentinel).float()
        x_proc = torch.cat([x_proc, indicators], dim=1)

    return x_proc
