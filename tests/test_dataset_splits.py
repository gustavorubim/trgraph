import torch

from src.datasets.dgraphfin import _temporal_split_masks
from src.datasets.elliptic import _build_label_splits


def test_build_label_splits_stratified_preserves_class_ratio():
    y = torch.cat(
        [
            torch.zeros(900, dtype=torch.long),
            torch.ones(100, dtype=torch.long),
            torch.full((200,), -1, dtype=torch.long),
        ]
    )

    torch.manual_seed(7)
    train_mask, val_mask, test_mask = _build_label_splits(
        y,
        train_ratio=0.7,
        val_ratio=0.15,
        stratified=True,
    )

    # Masks partition labeled nodes.
    labeled = y >= 0
    assert torch.equal((train_mask | val_mask | test_mask), labeled)
    assert not (train_mask & val_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (val_mask & test_mask).any()

    # Fraud proportion should be close to global 10% in each split.
    for mask in (train_mask, val_mask, test_mask):
        split_y = y[mask]
        fraud_rate = (split_y == 1).float().mean().item()
        assert abs(fraud_rate - 0.10) < 0.02


def test_temporal_split_masks_respect_train_and_val_ratios():
    num_nodes = 10
    edge_index = torch.tensor(
        [
            list(range(num_nodes)),
            list(range(num_nodes)),
        ],
        dtype=torch.long,
    )
    edge_time = torch.arange(num_nodes, dtype=torch.long)

    train_mask, val_mask, test_mask = _temporal_split_masks(
        edge_index=edge_index,
        edge_time=edge_time,
        num_nodes=num_nodes,
        train_ratio=0.5,
        val_ratio=0.2,
    )

    # With times 0..9: train <=4.5 => {0..4}, val <=6.3 => {5,6}, test {7,8,9}.
    assert int(train_mask.sum()) == 5
    assert int(val_mask.sum()) == 2
    assert int(test_mask.sum()) == 3
    assert not (train_mask & val_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (val_mask & test_mask).any()
