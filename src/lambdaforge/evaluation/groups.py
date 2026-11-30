"""Diagnostics over frozen group assignments; no clustering or label inference."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class GroupAssignment:
    status: Literal["assigned", "noise", "weak", "missing"]
    group: str | None = None
    strength: float | None = None

    def __post_init__(self) -> None:
        if (
            self.status not in ("assigned", "noise", "weak", "missing")
            or (self.status == "assigned" and self.group is None)
            or (
                self.group is not None
                and (not isinstance(self.group, str) or not self.group.strip())
            )
            or (self.strength is not None and not math.isfinite(self.strength))
        ):
            raise ValueError("Invalid frozen group assignment.")


def group_diagnostics(
    ids: Sequence[str],
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    assignments: Mapping[str, GroupAssignment],
    mask: ArrayLike | None = None,
    score: Callable[[np.ndarray, np.ndarray, np.ndarray], Mapping[str, Any]] | None = None,
    expected_groups: Sequence[str] = (),
) -> dict[str, Any]:
    """Summarize aligned numeric values and exact ID assignments, without ever refitting.

    Shapes of predictions, targets and mask agree, with samples on the first axis.
    NaN predictions and targets are treated as absent; infinities are invalid on active
    targets. The scorer receives arrays and a paired-observation mask. It defines task
    semantics (e.g. multilabel metrics or paired regression residuals). Empty support
    skips scoring; noise, weak assignments and missing groups stay in separate buckets.
    """
    ids = tuple(ids)
    if any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Diagnostics require unique nonempty sample IDs.")
    if set(assignments) - set(ids):
        raise ValueError("Group assignments contain unknown IDs.")
    if any(not isinstance(value, GroupAssignment) for value in assignments.values()):
        raise ValueError("Provide explicit GroupAssignment records.")
    groups = tuple(expected_groups)
    if any(not isinstance(key, str) or not key.strip() for key in groups):
        raise ValueError("Expected groups need nonempty names.")
    pred, truth = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
    if not pred.ndim or pred.shape != truth.shape or pred.shape[0] != len(ids):
        raise ValueError("Group diagnostics require aligned predictions, targets and IDs.")
    active = np.ones(truth.shape, dtype=bool) if mask is None else np.asarray(mask)
    if active.dtype != np.bool_ or active.shape != truth.shape:
        raise ValueError("Group diagnostic masks must be boolean and aligned.")
    if np.isinf(pred[active]).any() or np.isinf(truth[active]).any():
        raise ValueError("Active predictions and labels cannot contain infinities.")
    labels = active & np.isfinite(truth)
    paired = labels & np.isfinite(pred)
    by_group: dict[str, list[int]] = {group: [] for group in groups}
    excluded: dict[str, list[int]] = {status: [] for status in ("noise", "weak", "missing")}
    default = GroupAssignment("missing")
    members: dict[str, dict[str, Any]] = {}
    for index, key in enumerate(ids):
        row = assignments.get(key, default)
        members[key] = {"group": row.group, "status": row.status, "strength": row.strength}
        if row.status == "assigned":
            assert row.group is not None
            by_group.setdefault(row.group, []).append(index)
        else:
            excluded[row.status].append(index)

    def distribution(values: np.ndarray) -> dict[str, float] | None:
        if not values.size:
            return None
        return dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(),
                strict=True,
            )
        )

    def summarize(indices: list[int]) -> dict[str, Any]:
        p, t, known = pred[indices], truth[indices], paired[indices]
        labeled = labels[indices]
        support = int(known.sum())
        return {
            "samples": len(indices),
            "samples_with_pairs": int(known.reshape(len(indices), -1).any(axis=1).sum())
            if indices
            else 0,
            "paired_observations": support,
            "missing_labels": int(t.size - labeled.sum()),
            "missing_predictions_on_labeled_entries": int(labeled.sum()) - support,
            "predictions": distribution(p[np.isfinite(p)]),
            "targets": distribution(t[labeled]),
            "paired_predictions": distribution(p[known]),
            "metrics": dict(score(p, t, known)) if score is not None and support else None,
        }

    return {
        "groups": {name: summarize(by_group[name]) for name in sorted(by_group)},
        "excluded": {name: summarize(indices) for name, indices in excluded.items()},
        "population": summarize(list(range(len(ids)))),
        "assignment_counts": {
            "assigned": sum(map(len, by_group.values())),
            **{name: len(indices) for name, indices in excluded.items()},
        },
        "assignments": members,
    }
