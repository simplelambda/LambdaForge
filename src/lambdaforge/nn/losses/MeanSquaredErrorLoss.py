"""Mapping-based mean-squared-error loss."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from lambdaforge.nn.losses.Loss import Loss
from lambdaforge.nn.losses.observations import observed_values, reduce_observations
from lambdaforge.nn.losses.Reduction import Reduction


class MeanSquaredErrorLoss(Loss):
    """Measure squared regression error between configurable mapping keys."""

    def __init__(
        self,
        output_key: str = "prediction",
        target_key: str = "target",
        weight: float = 1.0,
        reduction: Reduction | str = Reduction.MEAN,
        name: str = "mean_squared_error",
        *,
        mask_key: str | None = None,
        sample_weight_key: str | None = None,
        empty: str = "error",
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.output_key = output_key
        self.target_key = target_key
        self.reduction = Reduction.from_value(reduction)
        if empty not in {"error", "zero"}:
            raise ValueError("empty must be 'error' or 'zero'.")
        self.mask_key, self.sample_weight_key, self.empty = mask_key, sample_weight_key, empty

    def forward(
        self,
        outputs: Mapping[str, Any],
        batch: Mapping[str, Any],
        context: object | None = None,
    ) -> torch.Tensor:
        del context
        prediction = outputs[self.output_key]
        if self.mask_key is not None or self.sample_weight_key is not None:
            prediction, target, mask = observed_values(
                prediction, batch[self.target_key], batch, self.mask_key
            )
            return self.weight * reduce_observations(
                F.mse_loss(prediction, target, reduction="none"),
                mask,
                batch,
                self.sample_weight_key,
                self.reduction,
                self.empty,
            )
        target = batch[self.target_key].to(device=prediction.device, dtype=prediction.dtype)
        return self.weight * F.mse_loss(prediction, target, reduction=self.reduction.value)
