"""Sparse MILP backend for exact class coverage and reproducible fold plans."""

from __future__ import annotations

import math
from typing import Any


def solve_assignment(
    vectors: list[list[int]],
    folds: int,
    classes: int,
    low: int,
    high: int,
    seed: int,
    strict: bool,
    *,
    time_limit: float,
    node_limit: int | None,
) -> tuple[list[int], dict[str, Any]]:
    import numpy as np

    try:
        import scipy
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as error:
        raise ImportError(
            "Stratified or size-constrained CV requires lambdaforge[evaluation]."
        ) from error

    counts = np.asarray(vectors, dtype=float)
    groups, columns = counts.shape
    assignments = groups * folds
    deviations = assignments + columns * folds
    total = deviations + (0 if strict else classes * folds)
    row_indices: list[int] = []
    col_indices: list[int] = []
    coefficients: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def row(entries: list[tuple[int, float]], minimum: float, maximum: float) -> None:
        index = len(lower)
        lower.append(minimum)
        upper.append(maximum)
        for column, coefficient in entries:
            row_indices.append(index)
            col_indices.append(column)
            coefficients.append(coefficient)

    for group in range(groups):
        row([(group * folds + fold, 1.0) for fold in range(folds)], 1.0, 1.0)

    desired = counts.sum(axis=0) / folds
    nonzero = [np.flatnonzero(counts[:, column]) for column in range(columns)]
    for fold in range(folds):
        for column, present in enumerate(nonzero):
            terms = [(int(group) * folds + fold, counts[group, column]) for group in present]
            if column == 0:
                row(terms, low, high)
            deviation = assignments + fold * columns + column
            for sign in (1.0, -1.0):
                row(
                    [(index, value * sign) for index, value in terms] + [(deviation, -1.0)],
                    -np.inf,
                    float(desired[column] * sign),
                )
            if 1 <= column <= classes:
                slack = [] if strict else [(deviations + fold * classes + column - 1, 1.0)]
                row(terms + slack, 1.0, np.inf)

    integrality = np.ones(total)
    integrality[assignments:deviations] = 0
    caps = np.ones(total)
    caps[assignments:deviations] = np.inf
    bounds = Bounds(np.zeros(total), caps)

    budget = {"time_limit": time_limit} if node_limit is None else {"node_limit": node_limit}

    def solve(objective: Any) -> Any:
        matrix = coo_matrix(
            (coefficients, (row_indices, col_indices)), shape=(len(lower), total)
        ).tocsc()
        return milp(
            objective,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(matrix, lower, upper),
            options={**budget, "mip_rel_gap": 0.0},
        )

    shortage = 0
    if classes and not strict:
        gaps = np.zeros(total)
        gaps[deviations:] = 1
        coverage = solve(gaps)
        if coverage.status == 2:
            raise ValueError(f"No group-disjoint assignment fits fold sizes [{low}, {high}].")
        if not coverage.success or coverage.fun is None:
            raise RuntimeError(
                "CV solver could not prove maximum class coverage; increase its solver budget."
            )
        shortage = round(coverage.fun)
        row([(index, 1.0) for index in range(deviations, total)], 0.0, shortage)

    objective = np.zeros(total)
    objective[:assignments] = np.random.default_rng(seed).random(assignments) * (1e-5 / assignments)
    weights = [4.0, *([2.0 / max(classes, 1)] * classes)]
    soft = columns - classes - 1
    weights.extend([1.0 / max(soft, 1)] * soft)
    objective[assignments:deviations] = np.tile(weights / np.maximum(desired, 1), folds)
    balanced = solve(objective)
    if balanced.status == 2:
        raise ValueError(
            f"No group-disjoint assignment satisfies coverage and fold sizes [{low}, {high}]."
        )
    if balanced.x is None or balanced.status not in {0, 1}:
        raise RuntimeError("CV solver found no feasible balance incumbent; increase its budget.")
    matrix = balanced.x[:assignments].reshape(groups, folds)
    rounded = np.rint(matrix)
    if np.max(np.abs(matrix - rounded)) > 1e-5 or not (rounded.sum(axis=1) == 1).all():
        raise RuntimeError("CV solver returned an invalid assignment.")
    assigned = rounded.argmax(axis=1)
    actual = rounded.T @ counts
    if (
        (actual[:, 0] < low).any()
        or (actual[:, 0] > high).any()
        or np.count_nonzero(actual[:, 1 : classes + 1] == 0) != shortage
    ):
        raise RuntimeError("CV solver returned an assignment that violates its constraints.")
    gap = getattr(balanced, "mip_gap", None)
    return assigned.tolist(), {
        "method": "scipy-milp-v1",
        "scipy_version": scipy.__version__,
        "budget_per_solve": budget,
        "minimum_missing_class_folds": shortage,
        "balance_optimal": balanced.status == 0,
        "balance_relative_gap": gap if gap is not None and math.isfinite(gap) else None,
    }
