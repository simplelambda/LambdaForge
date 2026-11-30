"""Exact evaluation for independent binary targets with explicit missing observations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def multilabel_metrics(
    probabilities: ArrayLike,
    targets: ArrayLike,
    *,
    labels: Sequence[str],
    mask: ArrayLike | None = None,
    threshold: float | Sequence[float] = 0.5,
) -> dict[str, Any]:
    """Measure per-label, pooled micro and macro scores on observed entries only.

    Arrays are [N, C] and may have multiple positive targets per row. Masked entries
    may contain NaN or sentinel values. Average precision is stepwise (not trapezoidal).
    Single-class ranking is undefined. Macro averages report their contributing label count.
    """
    scores, truth, observed, limits = _validated(probabilities, targets, mask, threshold)
    names = tuple(labels)
    if (
        not names
        or len(names) != scores.shape[1]
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Multilabel scores and targets need aligned [N, C] and unique labels.")
    known = scores[observed]
    prediction = scores >= limits
    positive = truth == 1
    correct = prediction == positive
    per_label = {}
    for i, name in enumerate(names):
        selected = observed[:, i]
        per_label[name] = _binary(
            scores[selected, i], positive[selected, i], prediction[selected, i]
        )
    complete = observed.all(axis=1)
    result: dict[str, Any] = {
        "labels": per_label,
        "samples": len(scores),
        "observations": int(observed.sum()),
        "fully_observed_samples": int(complete.sum()),
        "hamming_loss": float(1 - correct[observed].mean()) if observed.any() else None,
        "exact_match_ratio": float(correct[complete].all(axis=1).mean())
        if complete.any()
        else None,
        "micro": _binary(known, positive[observed], prediction[observed]),
    }
    macro = {}
    for metric in ("auroc", "average_precision", "f1", "balanced_accuracy"):
        defined = [value for row in per_label.values() if (value := row[metric]) is not None]
        macro[metric] = {
            "value": sum(defined) / len(defined) if defined else None,
            "labels": len(defined),
        }
    result["macro"] = macro
    return result


def _validated(
    probabilities: ArrayLike,
    targets: ArrayLike,
    mask: ArrayLike | None,
    threshold: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scores, truth = np.asarray(probabilities, dtype=float), np.asarray(targets, dtype=float)
    if scores.ndim != 2 or scores.shape != truth.shape or scores.shape[1] == 0:
        raise ValueError("Multilabel probabilities and targets need aligned [N, C].")
    observed = np.ones(scores.shape, dtype=bool) if mask is None else np.asarray(mask)
    if observed.shape != scores.shape or observed.dtype != np.bool_:
        raise ValueError("Multilabel mask must be boolean and match the targets.")
    limits = np.asarray(threshold, dtype=float)
    if (
        limits.shape not in {(), (scores.shape[1],)}
        or not (np.isfinite(limits) & (limits > 0) & (limits < 1)).all()
    ):
        raise ValueError("Provide one threshold or one per label in (0, 1).")
    known = scores[observed]
    if (
        not (np.isfinite(known) & (known >= 0) & (known <= 1)).all()
        or not np.isin(truth[observed], (0.0, 1.0)).all()
    ):
        raise ValueError("Observed scores must be probabilities and observed targets binary.")
    return scores, truth, observed, limits


def _binary(scores: Any, truth: Any, prediction: Any) -> dict[str, Any]:
    n = len(truth)
    positives = int(truth.sum())
    negatives = n - positives
    tp = int((truth & prediction).sum())
    fp = int((~truth & prediction).sum())
    tn, fn = negatives - fp, positives - tp
    ap = roc = None
    if positives and negatives:
        order = np.argsort(-scores, kind="stable")
        ordered = scores[order]
        ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), n - 1]
        cumulative_tp = truth[order].cumsum()[ends]
        cumulative_fp = ends + 1 - cumulative_tp
        recall = np.r_[0.0, cumulative_tp / positives]
        fpr = np.r_[0.0, cumulative_fp / negatives]
        ap = float(np.sum(np.diff(recall) * cumulative_tp / (ends + 1)))
        roc = float(np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) / 2))
    f1_denominator = 2 * tp + fp + fn
    return {
        "support": n,
        "positives": positives,
        "negatives": negatives,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "auroc": roc,
        "average_precision": ap,
        "accuracy": (tp + tn) / n if n else None,
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
        "balanced_accuracy": (tp / positives + tn / negatives) / 2
        if positives and negatives
        else None,
    }
