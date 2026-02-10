"""Device helpers for CUDA/MPS/CPU compatibility."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_warned_mps_scatter_fallback = False


def resolve_device(requested: torch.device | str | None = None) -> torch.device:
    """Resolve requested device with availability-aware fallback."""
    if isinstance(requested, torch.device):
        requested = requested.type

    req = (requested or "auto").lower()
    if req not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(
            f"Unsupported device '{requested}'. Use one of: auto, cuda, mps, cpu."
        )

    if req == "cpu":
        return torch.device("cpu")

    if req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")

    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return torch.device("cpu")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def scatter_reduce_amax_1d_(
    out: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
) -> torch.Tensor:
    """In-place 1D amax scatter-reduce with MPS-safe CPU fallback."""
    global _warned_mps_scatter_fallback

    try:
        out.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
        return out
    except (RuntimeError, NotImplementedError):
        if out.device.type != "mps":
            raise
        if not _warned_mps_scatter_fallback:
            logger.warning(
                "MPS scatter_reduce_ fallback to CPU is active; this may be slower."
            )
            _warned_mps_scatter_fallback = True

        cpu_out = out.detach().to("cpu")
        cpu_index = index.to("cpu")
        cpu_src = src.to("cpu")
        cpu_out.scatter_reduce_(0, cpu_index, cpu_src, reduce="amax", include_self=True)
        out.copy_(cpu_out.to(out.device))
        return out
