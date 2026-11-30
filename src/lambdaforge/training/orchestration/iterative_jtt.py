"""Checkpoint-backed, validation-gated JTT within one ordinary Work Run."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from lambdaforge.ImmutableJson import FrozenJsonMapping
from lambdaforge.training.orchestration.jtt import JTTStart, _scan_weights, _training_ids
from lambdaforge.work.checkpoints import CheckpointCollection
from lambdaforge.work.managed import ManagedFile


@dataclass(frozen=True, slots=True)
class JTTRound:
    """Fit inputs for this round. The source file is immutable; write a new candidate."""

    number: int
    checkpoint_key: str
    source: ManagedFile
    training_ids: tuple[str, ...]
    weights: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class IterativeJTTResult:
    checkpoint: ManagedFile
    score: float
    history: tuple[Mapping[str, Any], ...]
    stop_reason: Literal["uniform_weights", "rejected", "max_rounds"]


def _reference(file: ManagedFile) -> dict[str, Any]:
    return {"key": file.key, "sha256": file.sha256, "size_bytes": file.size_bytes}


def _number(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("JTT validation must return a finite score or None.")
    return float(value)


def iterative_jtt(
    checkpoints: CheckpointCollection,
    training_members: Iterable[str],
    *,
    protocol_id: str,
    initial_checkpoint: str,
    fit: Callable[[JTTRound], None],
    scan: Callable[[ManagedFile, tuple[str, ...]], Mapping[str, bool | None]],
    evaluate: Callable[[ManagedFile], float | None],
    max_rounds: int,
    error_weight: float = 3.0,
    start_from: JTTStart = "initial",
    mode: Literal["max", "min"] = "max",
    minimum_improvement: float = 0.0,
    namespace: str = "iterative-jtt",
) -> IterativeJTTResult:
    """Resume committed rounds; evaluate a newly committed candidate before using it.

    Prepare and register initialization once (including any pretraining) outside this
    function. Fit writes the selected managed checkpoint at the requested key only after
    finishing its training, optionally resuming its own intermediate checkpoint. Evaluate
    must use validation data, not test. Scan receives only exact TRAIN IDs and the accepted
    checkpoint. Evaluation and scans may be repeated if interrupted before the round receipt.
    Protocol ID must identify the application data/fit/validation configuration for this Run.
    """
    ids = _training_ids(training_members, error_weight)
    if (
        type(max_rounds) is not int
        or max_rounds < 1
        or start_from not in ("initial", "best")
        or mode not in ("min", "max")
        or isinstance(minimum_improvement, bool)
        or not math.isfinite(minimum_improvement)
        or minimum_improvement < 0
        or not isinstance(protocol_id, str)
        or not protocol_id.strip()
        or not isinstance(namespace, str)
        or not namespace.strip()
    ):
        raise ValueError("Invalid iterative JTT protocol, initialization, or round policy.")
    namespace = namespace.strip().rstrip("/")
    if not namespace:
        raise ValueError("Provide a relative JTT checkpoint namespace.")
    plan_key = f"{namespace}/plan.json"
    initial = checkpoints.registered(initial_checkpoint)
    if initial is None:
        raise ValueError("JTT initialization must be an existing managed checkpoint.")
    if initial.key.startswith(f"{namespace}/"):
        raise ValueError("Initial checkpoint must be outside the iterative JTT namespace.")

    plan = {
        "schema": "lambdaforge-iterative-jtt:1",
        "protocol_id": protocol_id,
        "initial": _reference(initial),
        "training_ids": list(ids),
        "max_rounds": max_rounds,
        "error_weight": error_weight,
        "start_from": start_from,
        "mode": mode,
        "minimum_improvement": minimum_improvement,
    }
    recorded = checkpoints.registered(plan_key)
    if recorded is None:
        checkpoints.save_json(plan_key, plan)
    elif json.loads(recorded.path.read_text("utf-8")) != plan:
        raise ValueError("Iterative JTT recovery protocol or initialization differs from its plan.")

    accepted: ManagedFile | None = None
    incumbent: float | None = None
    weights: Mapping[str, float] = FrozenJsonMapping(dict.fromkeys(ids, 1.0))
    history: list[Mapping[str, Any]] = []
    for index in range(1, max_rounds + 1):
        prefix = f"{namespace}/round-{index}"
        receipt_key = f"{prefix}/decision.json"
        candidate_key = f"{prefix}/candidate.checkpoint"
        source = initial if index == 1 or start_from == "initial" else accepted
        assert source is not None
        receipt = checkpoints.registered(receipt_key)
        candidate = checkpoints.registered(candidate_key)
        if candidate is None and receipt is None:
            fit(JTTRound(index, candidate_key, source, ids, weights))
            candidate = checkpoints.registered(candidate_key)
        if candidate is None:
            raise ValueError(f"Round {index} requires a verified candidate at {candidate_key}.")
        facts = {
            "round": index,
            "source": _reference(source),
            "candidate": _reference(candidate),
            "fit_weights": dict(weights),
        }
        row = json.loads(receipt.path.read_text("utf-8")) if receipt is not None else None
        if receipt is not None and (
            not isinstance(row, dict) or any(row.get(key) != value for key, value in facts.items())
        ):
            raise ValueError(f"Iterative JTT round {index} evidence differs from its receipt.")
        score = _number(evaluate(candidate) if row is None else row["score"])
        if score is None and incumbent is None:
            raise ValueError("Initial JTT round needs a defined validation score.")
        if score is None:
            improved = False
        elif incumbent is None:
            improved = True
        else:
            gain = score - incumbent if mode == "max" else incumbent - score
            improved = gain > 0 and gain >= minimum_improvement

        stop: Literal["uniform_weights", "rejected", "max_rounds"] | None = None
        hard: tuple[str, ...]
        missing: tuple[str, ...]
        if not improved:
            stop = "rejected"
            hard, missing = (), ()
        else:
            assert score is not None
            if row is None:
                errors = scan(candidate, ids)
            else:
                hard_set, missing_set = set(row["error_ids"]), set(row["unassessed_ids"])
                errors = {key: None if key in missing_set else key in hard_set for key in ids}
            hard, missing, changed, weights = _scan_weights(ids, errors, error_weight)
            accepted, incumbent = candidate, score
            stop = "max_rounds" if index == max_rounds else None if changed else "uniform_weights"
        expected = {
            **facts,
            "score": score,
            "accepted": improved,
            "error_ids": list(hard),
            "unassessed_ids": list(missing),
            "stop_reason": stop,
        }
        if receipt is None:
            for file in (source, candidate):
                if (
                    checkpoints.restore_reference(
                        file.key, sha256=file.sha256, size_bytes=file.size_bytes
                    )
                    is None
                ):
                    raise ValueError("JTT callback altered a committed source or candidate.")
            checkpoints.save_json(receipt_key, expected, step=index)
        elif row != expected:
            raise ValueError(f"Iterative JTT round {index} decisions differ from its plan.")
        history.append(FrozenJsonMapping(expected))
        if stop is not None:
            assert accepted is not None and incumbent is not None
            return IterativeJTTResult(accepted, incumbent, tuple(history), stop)
    raise AssertionError("Iterative JTT round limit must terminate the loop.")
