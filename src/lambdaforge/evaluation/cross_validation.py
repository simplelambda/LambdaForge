"""Model-independent CV inside the existing Work lifecycle."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from lambdaforge.evaluation.folds import Category, FoldPlan, plan_folds

Model = TypeVar("Model")
Prediction = TypeVar("Prediction")
MetricValues = Mapping[str, float | None]


@dataclass(frozen=True, slots=True)
class FoldFit:
    """Fit sees outer training IDs only. Inner splits never contain outer evaluation IDs."""

    fold: int
    seed: int
    training_members: tuple[str, ...]
    inner: FoldPlan | None

    @property
    def scope(self) -> str:
        """Stable namespace suffix for Work.checkpoints, logs and artifacts."""
        return f"fold-{self.fold}/seed-{self.seed}"


@dataclass(frozen=True, slots=True)
class CVResult(Generic[Prediction]):
    plan_identity: str
    evaluated_folds: tuple[int, ...]
    complete: bool
    predictions: Mapping[str, Prediction]
    per_fold: Mapping[int, MetricValues]
    pooled_metrics: MetricValues | None
    fold_summary: Mapping[str, Mapping[str, float | int | None]]
    fit_contexts: tuple[FoldFit, ...]


def cross_validate(
    plan: FoldPlan,
    *,
    fit: Callable[[FoldFit], Model],
    predict: Callable[[Model, tuple[str, ...]], Mapping[str, Prediction]],
    score: Callable[[Mapping[str, Prediction]], MetricValues] | None = None,
    folds: Sequence[int] | None = None,
    seed: int = 0,
    inner_splits: int | None = None,
    strata: Mapping[str, Mapping[str, Category]] | None = None,
    inner_require_coverage: bool = False,
    inner_plans: Mapping[int, FoldPlan] | None = None,
    on_fold: Callable[[FoldFit, Mapping[str, Prediction], MetricValues], None] | None = None,
) -> CVResult[Prediction]:
    """Run fresh fits and collect exact OOF predictions without defining another Work runner.

    The project supplies model construction, fit/pretraining and scoring. Fit receives only the
    outer training population and optional group-disjoint inner plan for model selection. Hooks
    may use native Work checkpoints/progress. Partial runs never report pooled metrics.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("CV seed must be a nonnegative integer.")
    if inner_splits is None and (strata is not None or inner_require_coverage):
        raise ValueError("Inner stratification needs inner_splits.")
    if inner_plans is not None and inner_splits is not None:
        raise ValueError("Supply frozen inner plans or generate them, not both.")
    if strata is not None and strata.keys() != plan.assignment.keys():
        raise ValueError("Inner strata must match the frozen plan's population.")
    selected = tuple(range(plan.n_splits)) if folds is None else tuple(folds)
    if not selected or any(type(number) is not int for number in selected):
        raise ValueError("Select at least one integer fold ID.")
    if len(set(selected)) != len(selected):
        raise ValueError("Select at least one fold and do not repeat folds.")
    partitions = [plan.fold(number) for number in sorted(selected)]
    if inner_plans is not None and (
        not set(selected).issubset(inner_plans)
        or any(type(key) is not int or not 0 <= key < plan.n_splits for key in inner_plans)
    ):
        raise ValueError("A frozen inner plan is required for every selected outer fold.")
    predictions: dict[str, Prediction] = {}
    metrics: dict[int, MetricValues] = {}

    def scored(rows: Mapping[str, Prediction]) -> MetricValues:
        report = dict(score(rows)) if score is not None else {}
        if any(value is not None and not math.isfinite(value) for value in report.values()):
            raise ValueError("Undefined CV metrics must return None, not NaN or infinity.")
        return report

    contexts = []
    for fold in partitions:
        fold_seed = int.from_bytes(
            hashlib.sha256(f"lambdaforge-cv:1/{seed}/{fold.number}".encode()).digest()[:4], "big"
        )
        inner = None
        if inner_plans is not None:
            inner = inner_plans[fold.number]
            if inner.assignment.keys() != set(fold.train):
                raise ValueError("Frozen inner membership differs from the outer training set.")
            assignment: dict[str, int] = {}
            for key in fold.train:
                number = inner.assignment[key]
                if assignment.setdefault(plan.groups[key], number) != number:
                    raise ValueError("Frozen inner plan splits an outer leakage group.")
        elif inner_splits is not None:
            inner = plan_folds(
                fold.train,
                groups={key: plan.groups[key] for key in fold.train},
                strata={key: strata[key] for key in fold.train} if strata is not None else None,
                n_splits=inner_splits,
                seed=fold_seed,
                require_coverage=inner_require_coverage,
            )
        contexts.append(FoldFit(fold.number, fold_seed, fold.train, inner))

    for fold, context in zip(partitions, contexts, strict=True):
        model = fit(context)
        rows = dict(predict(model, fold.evaluation))
        del model  # Allow the next independent fit to release accelerator resources.
        if rows.keys() != set(fold.evaluation):
            raise ValueError(f"Fold {fold.number} predictions do not match exact evaluation IDs.")
        predictions.update(rows)
        metrics[fold.number] = scored(rows)
        if on_fold is not None:
            on_fold(context, rows, metrics[fold.number])
    summary: dict[str, Mapping[str, float | int | None]] = {}
    for name in sorted({name for report in metrics.values() for name in report}):
        values = [value for report in metrics.values() if (value := report.get(name)) is not None]
        summary[name] = {
            "support": len(values),
            "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) >= 2 else None,
        }
    complete = len(selected) == plan.n_splits
    return CVResult(
        plan.identity,
        tuple(sorted(selected)),
        complete,
        predictions,
        metrics,
        scored(predictions) if complete and score is not None else None,
        summary,
        tuple(contexts),
    )
