"""Evaluation metrics: AUROC, AP, F1, Recall@K."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)


@dataclass
class MetricResult:
    auroc: float
    ap: float
    f1: float
    recall_at_100: float
    recall_at_1000: float

    def to_dict(self) -> dict[str, float]:
        return {
            "auroc": self.auroc,
            "ap": self.ap,
            "f1": self.f1,
            "recall@100": self.recall_at_100,
            "recall@1000": self.recall_at_1000,
        }

    def __str__(self) -> str:
        return (
            f"AUROC={self.auroc:.4f} | AP={self.ap:.4f} | "
            f"F1={self.f1:.4f} | R@100={self.recall_at_100:.4f} | R@1000={self.recall_at_1000:.4f}"
        )


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    threshold: float | None = None,
) -> MetricResult:
    """Compute all metrics on labeled nodes within mask.

    Args:
        logits: [N, 2] raw model outputs.
        targets: [N] integer labels (-1 = excluded).
        mask: [N] boolean mask.
        threshold: Classification threshold for F1. If None, use 0.5.
    """
    valid = targets >= 0
    if mask is not None:
        valid = valid & mask

    if valid.sum() == 0:
        return MetricResult(0.0, 0.0, 0.0, 0.0, 0.0)

    probs = torch.softmax(logits[valid], dim=-1)[:, 1].detach().cpu().numpy()
    y_true = targets[valid].detach().cpu().numpy()

    # Handle edge case: only one class present
    unique = np.unique(y_true)
    if len(unique) < 2:
        return MetricResult(0.0, 0.0, 0.0, 0.0, 0.0)

    auroc = roc_auc_score(y_true, probs)
    ap = average_precision_score(y_true, probs)

    if threshold is None:
        threshold = 0.5
    y_pred = (probs >= threshold).astype(int)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    recall_100 = _recall_at_k(y_true, probs, k=100)
    recall_1000 = _recall_at_k(y_true, probs, k=1000)

    return MetricResult(auroc, ap, f1, recall_100, recall_1000)


def find_best_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> float:
    """Find the F1-maximizing threshold on a validation set."""
    valid = targets >= 0
    if mask is not None:
        valid = valid & mask

    probs = torch.softmax(logits[valid], dim=-1)[:, 1].detach().cpu().numpy()
    y_true = targets[valid].detach().cpu().numpy()

    best_f1 = 0.0
    best_t = 0.5
    for t in np.arange(0.1, 0.9, 0.05):
        y_pred = (probs >= t).astype(int)
        f = f1_score(y_true, y_pred, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = t
    return float(best_t)


def _recall_at_k(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    """Fraction of true positives in the top-K predictions by probability."""
    k = min(k, len(probs))
    if k == 0:
        return 0.0
    top_k_idx = np.argsort(probs)[-k:]
    total_positives = (y_true == 1).sum()
    if total_positives == 0:
        return 0.0
    hits = y_true[top_k_idx].sum()
    return float(hits / total_positives)
