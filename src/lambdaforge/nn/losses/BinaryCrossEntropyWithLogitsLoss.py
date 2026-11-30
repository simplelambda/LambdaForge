"""Implementation of the BinaryCrossEntropyWithLogitsLoss object."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from lambdaforge.nn.losses.Loss import Loss
from lambdaforge.nn.losses.observations import observed_values, reduce_observations
from lambdaforge.nn.losses.Reduction import Reduction


class BinaryCrossEntropyWithLogitsLoss(Loss):
    r"""Binary cross-entropy loss with logits.

    This loss expects raw logits, not sigmoid probabilities.

    Parameters
    ----------
    output_key : str
        Key used to read logits from model outputs.
    target_key : str
        Key used to read targets from the batch.
    weight : float
        Multiplicative factor applied to the loss.
    reduction : Reduction | str
        Scalar reduction mode: ``"mean"`` or ``"sum"``.
    pos_weight : torch.Tensor | Sequence[float] | None
        Optional positive class weights. Sequences are convenient in YAML.
    name : str
        Unique log name, useful when configuring multiple BCE terms.
    mask_key : str | None
        Optional Boolean observation mask, with the same shape as the labels.
    sample_weight_key : str | None
        Optional [N] weights; mean reduction divides by observed elements, not batch weight.
    empty : str
        Error on a batch without supervision by default; "zero" explicitly contributes zero.
    """

    def __init__(
        self,
        output_key: str = "logits",
        target_key: str = "target",
        weight: float = 1.0,
        reduction: Reduction | str = Reduction.MEAN,
        pos_weight: torch.Tensor | Sequence[float] | None = None,
        name: str = "binary_cross_entropy_with_logits",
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

        resolved_pos_weight = (
            None
            if pos_weight is None
            else torch.as_tensor(pos_weight, dtype=torch.float32).detach().clone()
        )
        if resolved_pos_weight is not None and resolved_pos_weight.numel() < 1:
            raise ValueError("pos_weight cannot be empty.")
        self.pos_weight: torch.Tensor | None
        self.register_buffer("pos_weight", resolved_pos_weight)

    def forward(
        self,
        outputs: Mapping[str, Any],
        batch: Mapping[str, Any],
        context: object | None = None,
    ) -> torch.Tensor:
        del context

        logits, target = outputs[self.output_key], batch[self.target_key]
        pos_weight = (
            None
            if self.pos_weight is None
            else self.pos_weight.to(device=logits.device, dtype=logits.dtype)
        )
        if self.mask_key is not None or self.sample_weight_key is not None:
            logits, target, mask = observed_values(logits, target, batch, self.mask_key)
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight, reduction="none"
            )
            return self.weight * reduce_observations(
                loss, mask, batch, self.sample_weight_key, self.reduction, self.empty
            )

        loss = F.binary_cross_entropy_with_logits(
            logits,
            target.to(device=logits.device, dtype=logits.dtype),
            pos_weight=pos_weight,
            reduction=self.reduction.value,
        )
        return self.weight * loss
