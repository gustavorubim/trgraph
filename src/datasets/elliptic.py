"""Elliptic++ dataset loaders for tx-only and addr-only views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import GraphData, preprocess_features


def _map_labels(classes_series: pd.Series) -> torch.Tensor:
    """Map Elliptic++ labels: 1 -> illicit (1), 2 -> licit (0), 3 -> unknown (-1)."""
    mapping = {1: 1, 2: 0, 3: -1, "1": 1, "2": 0, "3": -1}
    labels = classes_series.map(mapping)
    labels = labels.fillna(-1).astype(int)
    return torch.tensor(labels.values, dtype=torch.long)


def _build_label_splits(
    y: torch.Tensor,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    stratified: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build train/val/test masks over labeled nodes, optionally stratified."""
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError(
            "Invalid split ratios. Expect train_ratio > 0, val_ratio >= 0, "
            "and train_ratio + val_ratio < 1."
        )

    num_nodes = y.size(0)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    labeled = y >= 0
    labeled_idx = labeled.nonzero(as_tuple=True)[0]
    if labeled_idx.numel() == 0:
        return train_mask, val_mask, test_mask

    if stratified:
        classes = torch.unique(y[labeled]).tolist()
        for c in classes:
            class_idx = (y == int(c)).nonzero(as_tuple=True)[0]
            if class_idx.numel() == 0:
                continue
            perm = torch.randperm(class_idx.numel())
            class_idx = class_idx[perm]

            n = class_idx.numel()
            n_train = int(train_ratio * n)
            n_val = int(val_ratio * n)

            train_mask[class_idx[:n_train]] = True
            val_mask[class_idx[n_train : n_train + n_val]] = True
            test_mask[class_idx[n_train + n_val :]] = True
        return train_mask, val_mask, test_mask

    perm = torch.randperm(labeled_idx.numel())
    shuffled = labeled_idx[perm]
    n_labeled = shuffled.numel()
    n_train = int(train_ratio * n_labeled)
    n_val = int(val_ratio * n_labeled)

    train_mask[shuffled[:n_train]] = True
    val_mask[shuffled[n_train : n_train + n_val]] = True
    test_mask[shuffled[n_train + n_val :]] = True
    return train_mask, val_mask, test_mask


def load_elliptic_tx(
    data_dir: str | Path = "data/elliptic",
    train_range: tuple[int, int] = (1, 34),
    val_range: tuple[int, int] = (35, 41),
    test_range: tuple[int, int] = (42, 49),
    feature_scaling: str = "none",
    missing_indicators: bool = False,
) -> GraphData:
    """Load Elliptic++ transaction-only view.

    Nodes = transactions, edges from txs_edgelist.csv,
    labels from txs_classes.csv, features from txs_features.csv.
    """
    data_dir = Path(data_dir)

    # Load features — has header row: txId, Time step, Local_feature_1, ...
    features_df = pd.read_csv(data_dir / "txs_features.csv", low_memory=False)
    tx_ids = features_df.iloc[:, 0].values
    time_steps = features_df.iloc[:, 1].values.astype(int)
    features = features_df.iloc[:, 2:].values.astype(np.float32)
    np.nan_to_num(features, copy=False, nan=0.0)

    tx_to_idx = {tx_id: i for i, tx_id in enumerate(tx_ids)}

    # Load labels — columns: txId, class
    classes_df = pd.read_csv(data_dir / "txs_classes.csv")
    id_to_label = dict(zip(classes_df.iloc[:, 0], classes_df.iloc[:, 1]))
    labels = [id_to_label.get(tx_id, 3) for tx_id in tx_ids]
    y = _map_labels(pd.Series(labels))

    # Load edges — columns: txId1, txId2
    edges_df = pd.read_csv(data_dir / "txs_edgelist.csv")
    src_ids = edges_df.iloc[:, 0].values
    dst_ids = edges_df.iloc[:, 1].values

    # Filter edges where both nodes exist
    valid = np.array([s in tx_to_idx and d in tx_to_idx for s, d in zip(src_ids, dst_ids)])
    src_idx = np.array([tx_to_idx[s] for s, v in zip(src_ids, valid) if v])
    dst_idx = np.array([tx_to_idx[d] for d, v in zip(dst_ids, valid) if v])

    edge_index = torch.tensor(np.stack([src_idx, dst_idx]), dtype=torch.long)
    # Time steps in Elliptic++ are 1-indexed (1-49). Convert to 0-indexed
    # for nn.Embedding compatibility, but use original values for split masks.
    node_time_raw = torch.tensor(time_steps, dtype=torch.long)
    edge_time = node_time_raw[torch.tensor(src_idx, dtype=torch.long)] - 1
    edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)

    # Temporal splits: train 1-34, val 35-41, test 42-49 (labeled only)
    labeled = y >= 0
    train_mask = labeled & (node_time_raw >= train_range[0]) & (node_time_raw <= train_range[1])
    val_mask = labeled & (node_time_raw >= val_range[0]) & (node_time_raw <= val_range[1])
    test_mask = labeled & (node_time_raw >= test_range[0]) & (node_time_raw <= test_range[1])

    x = torch.tensor(features, dtype=torch.float32)
    x = preprocess_features(
        x=x,
        train_mask=train_mask,
        feature_scaling=feature_scaling,
        missing_indicators=missing_indicators,
        missing_sentinel=-1.0,
    )

    return GraphData(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_time=edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=2,
        num_relations=1,
        num_time_steps=int(node_time_raw.max().item()),
    )


def load_elliptic_addr(
    data_dir: str | Path = "data/elliptic",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    stratified: bool = True,
    feature_scaling: str = "none",
    missing_indicators: bool = False,
) -> GraphData:
    """Load Elliptic++ address (wallet) only view.

    Nodes = wallets, edges from AddrAddr_edgelist.csv,
    labels from wallets_classes.csv, features from wallets_features.csv.
    """
    data_dir = Path(data_dir)

    # Load features — has header: address, Time step, num_txs_as_sender, ...
    features_df = pd.read_csv(data_dir / "wallets_features.csv", low_memory=False)
    addr_ids = features_df.iloc[:, 0].values
    # Column 1 is "Time step" — use it if available, otherwise skip
    time_col = features_df.iloc[:, 1]
    has_time = pd.to_numeric(time_col, errors="coerce").notna().all()
    if has_time:
        features = features_df.iloc[:, 2:].values.astype(np.float32)
    else:
        features = features_df.iloc[:, 1:].values.astype(np.float32)
    np.nan_to_num(features, copy=False, nan=0.0)

    addr_to_idx = {addr_id: i for i, addr_id in enumerate(addr_ids)}

    # Load labels — columns: address, class
    classes_df = pd.read_csv(data_dir / "wallets_classes.csv")
    id_to_label = dict(zip(classes_df.iloc[:, 0], classes_df.iloc[:, 1]))
    labels = [id_to_label.get(addr_id, 3) for addr_id in addr_ids]
    y = _map_labels(pd.Series(labels))

    # Load edges — columns: input_address, output_address
    edges_df = pd.read_csv(data_dir / "AddrAddr_edgelist.csv")
    src_ids = edges_df.iloc[:, 0].values
    dst_ids = edges_df.iloc[:, 1].values

    valid = np.array([s in addr_to_idx and d in addr_to_idx for s, d in zip(src_ids, dst_ids)])
    src_idx = np.array([addr_to_idx[s] for s, v in zip(src_ids, valid) if v])
    dst_idx = np.array([addr_to_idx[d] for d, v in zip(dst_ids, valid) if v])

    edge_index = torch.tensor(np.stack([src_idx, dst_idx]), dtype=torch.long)
    edge_time = torch.zeros(edge_index.size(1), dtype=torch.long)
    edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)

    # Split by label distribution — no natural temporal ordering in the address view.
    train_mask, val_mask, test_mask = _build_label_splits(
        y,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        stratified=stratified,
    )

    x = torch.tensor(features, dtype=torch.float32)
    x = preprocess_features(
        x=x,
        train_mask=train_mask,
        feature_scaling=feature_scaling,
        missing_indicators=missing_indicators,
        missing_sentinel=-1.0,
    )

    return GraphData(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_time=edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=2,
        num_relations=1,
        num_time_steps=1,
    )
