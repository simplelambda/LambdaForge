"""Model-independent Just Train Twice with an exact, auditable training population."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from numpy.typing import ArrayLike

from lambdaforge.ImmutableJson import FrozenJsonMapping

Model = TypeVar("Model")
JTTStart = Literal["initial", "best"]


def _training_ids(training_members: Iterable[str], error_weight: float) -> tuple[str, ...]:
    ids = tuple(training_members)
    if (
        not ids
        or any(not isinstance(key, str) or not key.strip() for key in ids)
        or len(set(ids)) != len(ids)
        or isinstance(error_weight, bool)
        or not math.isfinite(error_weight)
        or error_weight <= 1
    ):
        raise ValueError("JTT needs unique nonempty TRAIN IDs and a finite error weight above one.")
    return tuple(sorted(ids))


def _scan_weights(
    ids: tuple[str, ...], errors: Mapping[str, bool | None], error_weight: float
) -> tuple[tuple[str, ...], tuple[str, ...], bool, Mapping[str, float]]:
    if errors.keys() != set(ids) or any(
        value is not None and type(value) is not bool for value in errors.values()
    ):
        raise ValueError(
            "JTT scan must return a bool or None for every exact TRAIN ID and no others."
        )
    hard = tuple(key for key in ids if errors[key] is True)
    unassessed = tuple(key for key in ids if errors[key] is None)
    assessable = len(ids) - len(unassessed)
    needs_reweight = 0 < len(hard) < assessable
    # Neutral weight on unassessed members also makes the full-population average one.
    fraction = len(hard) / assessable if needs_reweight else 0.0
    normalizer = 1 + fraction * (error_weight - 1)
    weights = FrozenJsonMapping(
        {
            key: (
                1.0
                if errors[key] is None
                else (error_weight if needs_reweight and errors[key] else 1.0) / normalizer
            )
            for key in ids
        }
    )
    return hard, unassessed, needs_reweight, weights


@dataclass(frozen=True, slots=True)
class JTTResult(Generic[Model]):
    model: Model
    error_members: tuple[str, ...]
    population_size: int
    second_fit: bool
    error_weight: float
    start_from: JTTStart = "initial"


def multilabel_errors(
    probabilities: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    threshold: float | ArrayLike = 0.5,
) -> tuple[bool | None, ...]:
    """An error is any wrong observed label; completely unobserved samples return None."""
    from lambdaforge.evaluation.multilabel import _validated

    scores, truth, observed, limits = _validated(probabilities, targets, mask, threshold)
    errors = (((scores >= limits) != (truth == 1)) & observed).any(axis=1)
    return tuple(
        bool(errors[index]) if bool(observed[index].any()) else None
        for index in range(scores.shape[0])
    )


def just_train_twice(
    training_members: Iterable[str],
    *,
    fit: Callable[[Mapping[str, float]], Model],
    scan: Callable[[Model, tuple[str, ...]], Mapping[str, bool | None]],
    error_weight: float,
    refit: Callable[[Mapping[str, float]], Model] | None = None,
    start_from: JTTStart = "initial",
    continue_fit: Callable[[Model, Mapping[str, float]], Model] | None = None,
) -> JTTResult[Model]:
    """Fit once, scan exact TRAIN IDs once, and use fixed weights for the second stage.

    `fit` returns the chosen first-stage model, or a handle to its exact checkpoint.
    Choose "best" using inner validation or another predeclared rule inside `fit`, never
    using the outer fold. `scan` uses that same state; None means no assessable supervision.

    With `start_from="initial"`, `refit` (or `fit`) constructs a fresh model, optionally
    using the same pretrained initialization. An explicit `refit` permits a different final
    budget even when there is no differentiated weighting. With `start_from="best"`,
    `continue_fit(chosen, weights)` continues the exact chosen state. It can update the model
    in place or restore a managed checkpoint. The callback owns optimizer/scheduler state
    and the second-stage budget. Warm start skips the second fit when there is nothing to
    reweight. Both callbacks may be provided so callers can change only `start_from`.
    """
    if start_from not in ("initial", "best"):
        raise ValueError("JTT start_from must be 'initial' or 'best'.")
    if start_from == "best" and continue_fit is None:
        raise ValueError("JTT start_from='best' requires a continue_fit callback.")
    ids = _training_ids(training_members, error_weight)
    model = fit(FrozenJsonMapping({key: 1.0 for key in ids}))
    hard, _, needs_reweight, weights = _scan_weights(ids, scan(model, ids), error_weight)
    if not needs_reweight and (start_from == "best" or refit is None):
        return JTTResult(model, hard, len(ids), False, error_weight, start_from)
    if start_from == "best":
        assert continue_fit is not None
        final = continue_fit(model, weights)
    else:
        final = (refit or fit)(weights)
        if final is model:
            raise ValueError(
                "JTT initial mode must return a fresh model, not the error-scan model."
            )
    return JTTResult(final, hard, len(ids), True, error_weight, start_from)
