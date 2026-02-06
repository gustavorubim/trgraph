"""Loss functions for imbalanced node classification."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_class_weights(labels: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Compute inverse-frequency weights from labeled nodes only."""
    valid = labels[labels >= 0]
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        counts[c] = (valid == c).sum().float()
    # Inverse frequency, normalized
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy loss on labeled nodes within mask.

    Args:
        logits: [N, C] raw model outputs.
        targets: [N] integer labels, -1 = unlabeled.
        weight: [C] class weights.
        mask: [N] boolean mask (e.g., train_mask).
    """
    # Combine mask with labeled-only filter
    valid = targets >= 0
    if mask is not None:
        valid = valid & mask

    if valid.sum() == 0:
        return logits.new_tensor(0.0, requires_grad=True)

    return F.cross_entropy(logits[valid], targets[valid], weight=weight)


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal loss for handling class imbalance.

    Args:
        logits: [N, C] raw model outputs.
        targets: [N] integer labels, -1 = unlabeled.
        alpha: Weighting factor for the rare class.
        gamma: Focusing parameter (higher = more focus on hard examples).
        weight: [C] class weights (applied multiplicatively with alpha).
        mask: [N] boolean mask.
    """
    valid = targets >= 0
    if mask is not None:
        valid = valid & mask

    if valid.sum() == 0:
        return logits.new_tensor(0.0, requires_grad=True)

    logits_v = logits[valid]
    targets_v = targets[valid]

    ce = F.cross_entropy(logits_v, targets_v, weight=weight, reduction="none")
    probs = F.softmax(logits_v, dim=-1)
    p_t = probs.gather(1, targets_v.unsqueeze(1)).squeeze(1)

    focal_weight = alpha * (1.0 - p_t) ** gamma
    loss = (focal_weight * ce).mean()
    return loss
