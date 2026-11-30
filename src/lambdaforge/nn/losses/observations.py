"""Shared masking and per-sample weights for elementwise scalar objectives."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from lambdaforge.nn.losses.Reduction import Reduction


def observed_values(
    prediction: Tensor, target: Tensor, batch: Mapping[str, Any], mask_key: str | None
) -> tuple[Tensor, Tensor, Tensor]:
    if prediction.shape != target.shape or prediction.ndim == 0:
        raise ValueError("Masked/weighted loss requires matching shapes with a sample dimension.")
    mask = (
        torch.ones_like(target, dtype=torch.bool)
        if mask_key is None
        else batch[mask_key].to(device=prediction.device)
    )
    if mask.dtype != torch.bool or mask.shape != target.shape:
        raise ValueError("Observation mask must be boolean with the same shape as the target.")
    target = target.to(device=prediction.device, dtype=prediction.dtype)
    # Mask before evaluating the kernel; multiplying a NaN loss by zero cannot fix its gradient.
    return prediction.masked_fill(~mask, 0), target.masked_fill(~mask, 0), mask


def reduce_observations(
    losses: Tensor,
    mask: Tensor,
    batch: Mapping[str, Any],
    sample_weight_key: str | None,
    reduction: Reduction,
    empty: str,
) -> Tensor:
    if empty == "error" and not bool(mask.any()):
        raise ValueError("This batch has no observed targets.")
    if sample_weight_key is not None:
        weights = batch[sample_weight_key].to(device=losses.device, dtype=losses.dtype)
        if weights.shape != (losses.shape[0],) or not bool(
            torch.all(torch.isfinite(weights) & (weights >= 0))
        ):
            raise ValueError("Sample weights must be finite, nonnegative and shaped [N].")
        losses = losses * weights.reshape((-1,) + (1,) * (losses.ndim - 1))
    total = losses.masked_fill(~mask, 0).sum()
    return total if reduction is Reduction.SUM else total / mask.sum().clamp_min(1)
