"""DGraphFin dataset loader wrapping PyG's dataset class."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .common import GraphData, preprocess_features


def load_dgraphfin(
    data_dir: str | Path = "data/dgraphfin",
    temporal_split: bool = False,
    num_time_bins: int = 100,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    feature_scaling: str = "none",
    missing_indicators: bool = False,
    time_binning: str = "uniform",
    add_reverse_edges: bool = False,
) -> GraphData:
    """Load DGraphFin dataset.

    Args:
        data_dir: Path containing raw DGraphFin.zip or extracted .npz.
        temporal_split: If True, use edge timestamps for splitting instead of
            the official masks.
        num_time_bins: Number of buckets to discretize edge timestamps.
        train_ratio: Fraction of timestamp range used for training when
            temporal_split=True.
        val_ratio: Fraction of timestamp range used for validation when
            temporal_split=True.
    """
    if temporal_split and (train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1):
        raise ValueError(
            "Invalid temporal split ratios. Expect train_ratio > 0, val_ratio >= 0, "
            "and train_ratio + val_ratio < 1."
        )

    data_dir = Path(data_dir)

    # Try loading from .npz directly (common distribution format)
    npz_candidates = list(data_dir.rglob("*.npz"))
    if npz_candidates:
        data = np.load(npz_candidates[0])
    else:
        # Fall back to PyG dataset class
        try:
            from torch_geometric.datasets import DGraphFin as DGraphFinDataset

            dataset = DGraphFinDataset(root=str(data_dir))
            pyg_data = dataset[0]
            return _from_pyg(
                pyg_data,
                temporal_split,
                num_time_bins,
                train_ratio,
                val_ratio,
                feature_scaling=feature_scaling,
                missing_indicators=missing_indicators,
                time_binning=time_binning,
                add_reverse_edges=add_reverse_edges,
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Cannot find DGraphFin data in {data_dir}. "
                "Place DGraphFin.zip or the extracted .npz file under "
                f"{data_dir}/raw/. Error: {e}"
            )

    x = torch.tensor(np.array(data["x"]), dtype=torch.float32)
    y = torch.tensor(np.array(data["y"]), dtype=torch.long)

    # edge_index may be [num_edges, 2] or [2, num_edges]
    raw_ei = np.array(data["edge_index"])
    if raw_ei.shape[0] > 2 and raw_ei.shape[1] == 2:
        raw_ei = raw_ei.T  # transpose to [2, num_edges]
    edge_index = torch.tensor(raw_ei, dtype=torch.long)

    # Edge type — shift to 0-based if needed
    if "edge_type" in data:
        et = np.array(data["edge_type"])
        if et.min() >= 1:
            et = et - 1  # shift from 1-based to 0-based
        edge_type = torch.tensor(et, dtype=torch.long)
    else:
        edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)

    # Edge timestamps
    if "edge_timestamp" in data:
        raw_time = torch.tensor(np.array(data["edge_timestamp"]), dtype=torch.long)
    elif "edge_time" in data:
        raw_time = torch.tensor(np.array(data["edge_time"]), dtype=torch.long)
    else:
        raw_time = torch.zeros(edge_index.size(1), dtype=torch.long)

    # Bin timestamps
    if add_reverse_edges:
        edge_index, edge_type, raw_time = _add_reverse_edges(edge_index, edge_type, raw_time)

    edge_time = _bin_timestamps(raw_time, num_time_bins, mode=time_binning)

    num_nodes = x.size(0)
    num_relations = int(edge_type.max().item()) + 1 if edge_type.numel() > 0 else 1

    if temporal_split:
        train_mask, val_mask, test_mask = _temporal_split_masks(
            edge_index, raw_time, num_nodes, train_ratio, val_ratio
        )
    else:
        # Official splits — may be boolean masks or index arrays
        train_mask = _to_bool_mask(np.array(data["train_mask"]), num_nodes)
        val_key = "valid_mask" if "valid_mask" in data else "val_mask"
        val_mask = _to_bool_mask(np.array(data[val_key]), num_nodes)
        test_mask = _to_bool_mask(np.array(data["test_mask"]), num_nodes)

    # Map labels: 0=normal->0, 1=fraud->1, 2,3=background->-1
    y_mapped = torch.full_like(y, -1)
    y_mapped[y == 0] = 0  # normal
    y_mapped[y == 1] = 1  # fraud

    # Restrict masks to labeled nodes only
    labeled = y_mapped >= 0
    train_mask = train_mask & labeled
    val_mask = val_mask & labeled
    test_mask = test_mask & labeled

    x = preprocess_features(
        x=x,
        train_mask=train_mask,
        feature_scaling=feature_scaling,
        missing_indicators=missing_indicators,
        missing_sentinel=-1.0,
    )

    return GraphData(
        x=x,
        y=y_mapped,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_time=edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=2,
        num_relations=num_relations,
        num_time_steps=num_time_bins,
    )


def _from_pyg(
    pyg_data,
    temporal_split: bool,
    num_time_bins: int,
    train_ratio: float,
    val_ratio: float,
    feature_scaling: str = "none",
    missing_indicators: bool = False,
    time_binning: str = "uniform",
    add_reverse_edges: bool = False,
) -> GraphData:
    """Convert a PyG Data object to our GraphData schema."""
    x = pyg_data.x
    y = pyg_data.y
    edge_index = pyg_data.edge_index

    edge_type = getattr(pyg_data, "edge_type", torch.zeros(edge_index.size(1), dtype=torch.long))
    raw_time = getattr(pyg_data, "edge_timestamp", getattr(pyg_data, "edge_time", torch.zeros(edge_index.size(1), dtype=torch.long)))

    if add_reverse_edges:
        edge_index, edge_type, raw_time = _add_reverse_edges(edge_index, edge_type, raw_time)

    edge_time = _bin_timestamps(raw_time, num_time_bins, mode=time_binning)
    num_nodes = x.size(0)
    num_relations = int(edge_type.max().item()) + 1 if edge_type.numel() > 0 else 1

    if temporal_split:
        train_mask, val_mask, test_mask = _temporal_split_masks(
            edge_index, raw_time, num_nodes, train_ratio, val_ratio
        )
    else:
        train_mask = pyg_data.train_mask.bool() if hasattr(pyg_data, "train_mask") else torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = (pyg_data.valid_mask if hasattr(pyg_data, "valid_mask") else pyg_data.val_mask).bool()
        test_mask = pyg_data.test_mask.bool()

    # Remap labels: 0=normal->0, 1=fraud->1, 2,3->-1
    y_mapped = torch.full_like(y, -1)
    y_mapped[y == 0] = 0
    y_mapped[y == 1] = 1

    labeled = y_mapped >= 0
    train_mask = train_mask & labeled
    val_mask = val_mask & labeled
    test_mask = test_mask & labeled

    x = preprocess_features(
        x=x,
        train_mask=train_mask,
        feature_scaling=feature_scaling,
        missing_indicators=missing_indicators,
        missing_sentinel=-1.0,
    )

    return GraphData(
        x=x,
        y=y_mapped,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_time=edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=2,
        num_relations=num_relations,
        num_time_steps=num_time_bins,
    )


def _to_bool_mask(arr: np.ndarray, num_nodes: int) -> torch.Tensor:
    """Convert an array to a boolean mask of size num_nodes.

    If the array is already boolean with the right length, use directly.
    Otherwise treat it as an index array.
    """
    if arr.dtype == bool and len(arr) == num_nodes:
        return torch.tensor(arr)
    # Index array
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    idx = torch.tensor(arr, dtype=torch.long)
    mask[idx] = True
    return mask


def _bin_timestamps(raw_time: torch.Tensor, num_bins: int, mode: str = "uniform") -> torch.Tensor:
    """Discretize continuous timestamps into integer buckets."""
    if raw_time.numel() == 0:
        return raw_time
    if mode not in {"uniform", "quantile"}:
        raise ValueError(
            f"Unsupported time_binning mode '{mode}'. Use 'uniform' or 'quantile'."
        )

    if mode == "uniform":
        t_min = raw_time.min()
        t_max = raw_time.max()
        if t_min == t_max:
            return torch.zeros_like(raw_time)
        normalized = (raw_time - t_min).float() / (t_max - t_min).float()
        return (normalized * (num_bins - 1)).long().clamp(0, num_bins - 1)

    # Quantile binning (equal-frequency bins)
    values = raw_time.detach().cpu().numpy().astype(np.float64)
    if np.all(values == values[0]):
        return torch.zeros_like(raw_time)
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(values, quantiles)
    # searchsorted over interior edges gives [0, num_bins-1]
    bins = np.searchsorted(edges[1:-1], values, side="right")
    binned = torch.tensor(bins, dtype=torch.long, device=raw_time.device)
    return binned.clamp(0, num_bins - 1)


def _add_reverse_edges(
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_time: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Add reverse edges with distinct relation IDs."""
    if edge_index.numel() == 0:
        return edge_index, edge_type, edge_time

    num_relations = int(edge_type.max().item()) + 1 if edge_type.numel() > 0 else 1
    rev_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
    rev_edge_type = edge_type + num_relations
    rev_edge_time = edge_time.clone()

    edge_index_aug = torch.cat([edge_index, rev_edge_index], dim=1)
    edge_type_aug = torch.cat([edge_type, rev_edge_type], dim=0)
    edge_time_aug = torch.cat([edge_time, rev_edge_time], dim=0)
    return edge_index_aug, edge_type_aug, edge_time_aug


def _temporal_split_masks(
    edge_index: torch.Tensor,
    edge_time: torch.Tensor,
    num_nodes: int,
    train_ratio: float,
    val_ratio: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create node masks based on edge timestamp ranges.

    A node is assigned to the split corresponding to its latest edge activity.
    """
    t_min = edge_time.min().item()
    t_max = edge_time.max().item()
    t_range = t_max - t_min

    t_train_end = t_min + train_ratio * t_range
    t_val_end = t_min + (train_ratio + val_ratio) * t_range

    # Compute latest edge time per node
    node_latest = torch.full((num_nodes,), t_min, dtype=edge_time.dtype)
    src, dst = edge_index[0], edge_index[1]
    node_latest.scatter_reduce_(0, src, edge_time, reduce="amax", include_self=True)
    node_latest.scatter_reduce_(0, dst, edge_time, reduce="amax", include_self=True)

    train_mask = node_latest <= t_train_end
    val_mask = (node_latest > t_train_end) & (node_latest <= t_val_end)
    test_mask = node_latest > t_val_end

    return train_mask, val_mask, test_mask
