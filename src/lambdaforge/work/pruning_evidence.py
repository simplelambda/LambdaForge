"""Scientific Study evidence scoring, early-stopping, pruning, and calibration policies."""


from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lambdaforge.diagnostics.failure import classify_failure
from lambdaforge.hpo.AdaptiveSampler import CandidateObservation
from lambdaforge.hpo.AdaptiveStatistics import AdaptiveSeedRacer
from lambdaforge.hpo.CurveEvidence import CompletedCurve, audit_pruner, predict_curve
from lambdaforge.hpo.ObjectiveUtility import (
    ObjectiveUtility,
    aggregate_constraint,
    constraint_satisfied,
)
from lambdaforge.work.checkpoints import checkpoint_payloads
from lambdaforge.work.models import (
    WorkResult,
    atomic_json,
)
from lambdaforge.work.runtime import WorkRuntime
from lambdaforge.work.study import StudyTelemetry

# Two curves identify an endpoint error, but do not calibrate a strong pruning decision.  Kept as
# an internal identifiability fact for old diagnostics; runtime readiness is quality-derived below.
_PRUNER_MIN_CALIBRATION_CANDIDATES = 2
_PRUNER_AUDIT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}





def _candidate_score(
    results: Sequence[WorkResult], metric: str, mode: str, confidence: float
) -> float | None:
    if any(result.pruned or result.termination_type != "completed" for result in results):
        return None
    values = [
        value
        for result in results
        if not result.pruned and result.termination_type == "completed"
        for value in [_result_objective(result, metric)]
        if value is not None
    ]
    if not values:
        return None
    mean = statistics.fmean(values)
    if len(values) < 2 or confidence == 0:
        return mean
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    return (
        mean - confidence * standard_error if mode == "max" else mean + confidence * standard_error
    )


def _sample_uncertainty(
    results: Sequence[WorkResult], metric: str
) -> Mapping[str, int | float | None] | None:
    """Return compact empirical uncertainty without inventing certainty for one seed."""
    if any(result.pruned or result.termination_type != "completed" for result in results):
        return None
    values = [
        value
        for result in results
        if not result.pruned and result.termination_type == "completed"
        for value in [_result_objective(result, metric)]
        if value is not None
    ]
    if not values:
        return None
    return {
        "samples": len(values),
        "mean": statistics.fmean(values),
        "standard_error": (
            statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        ),
    }


def _request_scheduler_preemption(
    specifications: Sequence[Mapping[str, Any]],
    *,
    alternatives: Sequence[Any],
    selected_action: str,
    selected_trial: int,
    metric: str,
    min_step: int,
    hysteresis_ratio: float = 0.5,
    minimum_runtime_seconds: float = 30.0,
) -> Mapping[str, Any] | None:
    """Cooperatively pause one resumable Run only for a materially better alternative."""
    ranked_alternatives = [
        value
        for value in alternatives
        if isinstance(value, Mapping)
        and isinstance(value.get("score"), int | float)
        and not isinstance(value.get("score"), bool)
        and not (
            str(value.get("action")) == selected_action
            and int(value.get("trial", -1)) == selected_trial
        )
    ]
    if not ranked_alternatives:
        return None
    alternative = max(ranked_alternatives, key=lambda value: float(value["score"]))
    alternative_score = float(alternative["score"])
    now = time.monotonic()
    candidates: list[tuple[float, Mapping[str, Any], int, float, float]] = []
    for specification in specifications:
        fidelity = specification.get("hpo_fidelity")
        if (
            specification.get("hpo_phase") == "confirmation"
            or not isinstance(fidelity, Mapping)
            or specification.get("hpo_resume_preempted")
        ):
            continue
        raw_stop = specification.get("hpo_stop_path")
        if raw_stop is None:
            continue
        stop = Path(str(raw_stop))
        if stop.is_file():
            continue
        started = specification.get("hpo_dispatched_monotonic")
        if not isinstance(started, int | float) or isinstance(started, bool):
            continue
        elapsed = max(0.0, now - float(started))
        if elapsed < minimum_runtime_seconds:
            continue
        raw_old_priority = specification.get("hpo_scheduler_priority")
        if (
            not isinstance(raw_old_priority, int | float)
            or isinstance(raw_old_priority, bool)
            or float(raw_old_priority) <= 0
        ):
            # Startup coverage has no comparable acquisition score. Do not interrupt it using a
            # synthetic priority: preemption is allowed only between auditable planned actions.
            continue
        if not _active_checkpoint_available(specification):
            continue
        history = _objective_history(Path(str(specification["hpo_metrics_path"])), metric)
        if not history or history[-1][0] < min_step:
            continue
        observed_step = history[-1][0]
        current = int(fidelity.get("current", 0))
        target = int(fidelity.get("target", 0))
        if observed_step <= current or observed_step >= target:
            continue
        completed_fraction = (observed_step - current) / max(1, target - current)
        remaining_cost = elapsed * (1.0 - completed_fraction) / max(completed_fraction, 1e-6)
        continue_information = 0.5 / math.sqrt(1 + observed_step)
        continue_priority = continue_information / max(remaining_cost, 1e-6)
        old_priority = max(float(raw_old_priority), continue_priority)
        improvement = alternative_score - old_priority * (1.0 + hysteresis_ratio)
        if improvement > 0:
            candidates.append((improvement, specification, observed_step, old_priority, elapsed))
    if not candidates:
        return None
    _improvement, selected, observed_step, old_priority, elapsed = max(
        candidates,
        key=lambda value: (
            value[0],
            -int(value[1].get("trial_index", 0)),
        ),
    )
    stop = Path(str(selected["hpo_stop_path"]))
    evidence = {
        "termination_type": "scheduler_preempted",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": int(selected["trial_index"]),
        "seed": selected.get("seed"),
        "observed_step": observed_step,
        "fidelity": dict(selected["hpo_fidelity"]),
        "old_action": str(selected.get("hpo_scheduler_action", "CONTINUE")),
        "new_action": str(alternative.get("action")),
        "old_priority": old_priority,
        "new_priority": alternative_score,
        "hysteresis_ratio": hysteresis_ratio,
        "minimum_runtime_seconds": minimum_runtime_seconds,
        "elapsed_seconds": elapsed,
        "checkpoint_required": True,
        "reason": ("checkpoint-safe alternative exceeded continuation priority plus hysteresis"),
        "evidence_revision": "new terminal Run changed information-per-cost ordering",
    }
    evidence_path = stop.with_name(stop.name + ".evidence.json")
    atomic_json(evidence_path, evidence)
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text(
        "scheduler requested a cooperative checkpoint-safe pause; "
        f"alternative={evidence['new_action']} old_priority={old_priority:.8g} "
        f"new_priority={alternative_score:.8g}\n",
        encoding="utf-8",
    )
    return evidence


def _active_checkpoint_available(specification: Mapping[str, Any]) -> bool:
    """Verify an active Run has an owned durable checkpoint before requesting a pause."""
    raw_manifest = specification.get("hpo_checkpoint_manifest_path")
    raw_execution = specification.get("execution_dir")
    if raw_manifest is None or raw_execution is None:
        return False
    manifest = Path(str(raw_manifest))
    if not manifest.is_file() or manifest.is_symlink():
        return False
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
        raw_root = value.get("checkpoint_root") if isinstance(value, Mapping) else None
        if not isinstance(raw_root, str):
            return False
        declared_root = Path(raw_root)
        if declared_root.is_symlink():
            return False
        root = declared_root.resolve(strict=True)
        owned = (Path(str(raw_execution)).resolve() / "runs").resolve()
        if not root.is_relative_to(owned) or not root.is_dir():
            return False
        return next(checkpoint_payloads(root), None) is not None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _result_checkpoint_available(result: WorkResult) -> bool:
    """Return whether a terminal Run retains a non-symlinked owned checkpoint payload."""
    if result.scalar_mirror_paths:
        # Execution-host paths are not local checkpoint authority. Fleet checkpoint
        # continuation remains gated until its owned transfer/binding protocol exists.
        return False
    try:
        run_root = result.run_dir.resolve().parent.parent
        checkpoint_root = run_root / "checkpoints"
        if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
            return False
        return next(checkpoint_payloads(checkpoint_root), None) is not None
    except OSError:
        return False


def _request_early_stops(
    specifications: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    mode: str,
    min_step: int,
    confirmations: int = 2,
    probability_threshold: float = 0.1,
    margin: float = 0.0,
    historical_results: Sequence[WorkResult] = (),
    objective: Mapping[str, Any] | None = None,
) -> None:
    """Request candidate-level pruning against active and comparable historical evidence."""
    if confirmations < 1:
        raise ValueError("early-stopping confirmations must be positive.")
    evaluator = ObjectiveUtility(objective or {"metric": metric, "mode": mode})
    histories: list[tuple[Mapping[str, Any], tuple[tuple[int, float], ...]]] = []
    for ordinal, specification in enumerate(specifications, 1):
        if _performance_pruning_protected(specification):
            continue
        resolved = dict(specification)
        resolved.setdefault("trial_index", ordinal)
        resolved.setdefault("seed", None)
        paths: tuple[Path, ...] = (Path(str(specification["hpo_metrics_path"])),)
        if specification.get("hpo_training_metrics_path"):
            paths += (Path(str(specification["hpo_training_metrics_path"])),)
        history = _utility_history(paths, evaluator)
        if history and history[-1][0] >= min_step:
            histories.append((resolved, history))
    if not histories:
        return
    common_step = min(history[-1][0] for _, history in histories)
    latest_values = [
        [value for step, value in history if step <= common_step][-1]
        for _, history in histories
        if any(step <= common_step for step, _ in history)
    ]
    pooled_deviation = statistics.stdev(latest_values) if len(latest_values) > 1 else 1.0
    calibration = _pruner_calibration(
        historical_results,
        evaluator,
        min_step=min_step,
        confirmations=confirmations,
        probability_threshold=probability_threshold,
        margin=margin,
    )
    if not calibration.get("strong_pruning_ready", False):
        # A probability threshold is meaningful only after complete curves have shown how prefix
        # predictions relate to actual endpoints. With no retrospective discrimination sample,
        # every startup candidate could previously be pruned against another equally provisional
        # curve. Two candidates are the identifiability minimum for a comparison, not a user-tuned
        # magic threshold. Clear prefix evidence so it cannot become a stale confirmation later.
        for specification, _history in histories:
            stop = Path(str(specification["hpo_stop_path"]))
            stop.unlink(missing_ok=True)
            stale_evidence_path = stop.with_name(
                f"trial-{int(specification['trial_index']):05d}.prune-evidence.json"
            )
            stale_evidence_path.unlink(missing_ok=True)
        return
    residual_quantile = calibration.get("endpoint_absolute_residual_q90")
    residual_count = int(calibration.get("endpoint_residual_count", 0) or 0)
    conformal_deviation = (
        float(residual_quantile) / 1.645 * (1.0 + 1.0 / math.sqrt(residual_count))
        if isinstance(residual_quantile, int | float)
        and not isinstance(residual_quantile, bool)
        and math.isfinite(float(residual_quantile))
        and residual_count > 0
        else 0.0
    )
    calibrated_prior = max(
        pooled_deviation,
        float(calibration.get("curve_rmse", 0.0) or 0.0),
        conformal_deviation,
        1e-6,
    )
    fidelity_targets = [
        int(value["hpo_fidelity"]["target"])
        for value, _history in histories
        if isinstance(value.get("hpo_fidelity"), Mapping)
    ]
    # Predict to the next *authored* decision boundary when fidelity defines one. ``min_step`` is
    # only an evidence-eligibility rule, not a scientific forecast horizon. Treating it as a
    # horizon made a study with min_step=40 extrapolate from epoch 44 to epoch 84. Without an
    # authored boundary, use only one observed local window: enough to recognize a genuinely slow
    # improving curve without inventing a long-range endpoint.
    local_spans = [
        history[-1][0] - history[-min(5, len(history))][0]
        for _specification, history in histories
        if history
    ]
    local_horizon = max(1, round(statistics.median(local_spans))) if local_spans else 1
    target_step = (
        max(common_step + 1, min(fidelity_targets))
        if fidelity_targets
        else common_step + local_horizon
    )
    observed: list[tuple[int, int | None, float, float, int, str]] = []
    current_by_trial: dict[int, list[float]] = {}
    for specification, history in histories:
        comparable = [(step, value) for step, value in history if step <= common_step]
        if comparable:
            trial = int(specification["trial_index"])
            current_by_trial.setdefault(trial, []).append(float(comparable[-1][1]))
            mean, deviation = predict_curve(
                comparable,
                target_step=target_step,
                prior_deviation=calibrated_prior,
            )
            observed.append(
                (
                    trial,
                    int(specification["seed"]) if specification.get("seed") is not None else None,
                    mean,
                    deviation,
                    comparable[-1][0],
                    "active",
                )
            )
    active_trials = {value[0] for value in observed}
    active_seed_keys = {(trial, seed) for trial, seed, *_rest in observed}
    latest_historical: dict[tuple[int, int | None], WorkResult] = {}
    for result in historical_results:
        if (
            result.termination_type != "completed"
            or result.study_phase == "confirmation"
            or result.trial is None
        ):
            continue
        trial = int(result.trial["index"])
        key = (trial, result.seed)
        if key in active_seed_keys:
            # A resumed seed's active cumulative curve already contains its earlier rung. Counting
            # the prior result as another seed would understate uncertainty and over-weight it.
            continue
        previous = latest_historical.get(key)
        target = int((result.fidelity or {}).get("target", 2**31 - 1))
        previous_target = int((previous.fidelity or {}).get("target", -1)) if previous else -1
        if target >= previous_target:
            latest_historical[key] = result
    for (trial, seed), result in latest_historical.items():
        history = _utility_history(
            result.scalar_paths,
            evaluator,
        )
        comparable = [(step, value) for step, value in history if step <= common_step]
        if not comparable:
            continue
        current_by_trial.setdefault(trial, []).append(float(comparable[-1][1]))
        mean, deviation = predict_curve(
            comparable,
            target_step=target_step,
            prior_deviation=calibrated_prior,
        )
        observed.append((trial, seed, mean, deviation, comparable[-1][0], "historical"))
    grouped: dict[int, list[tuple[int | None, float, float, int, str]]] = {}
    for trial, seed, mean, deviation, step, source in observed:
        grouped.setdefault(trial, []).append((seed, mean, deviation, step, source))
    estimates: dict[int, tuple[float, float, int]] = {}
    for trial, values in grouped.items():
        means = [value[1] for value in values]
        # Between-seed variance is estimable only after a second seed. The curve model already
        # carries a conservative prior for a single seed; adding the full cross-candidate spread
        # here would mistake signal between candidates for seed noise and disable pruning.
        between = statistics.variance(means) if len(means) > 1 else 0.0
        curve_variance = statistics.fmean(value[2] ** 2 for value in values)
        estimates[trial] = (
            statistics.fmean(means),
            math.sqrt(max(1e-12, between + curve_variance) / len(values)),
            len(values),
        )
    if len(estimates) < 2:
        return
    incumbent_trial = (max if mode == "max" else min)(
        estimates, key=lambda trial: estimates[trial][0]
    )
    incumbent = estimates[incumbent_trial]
    sign = 1.0 if mode == "max" else -1.0
    for trial in active_trials:
        if trial == incumbent_trial:
            continue
        mean, deviation, samples = estimates[trial]
        trial_by_seed = {
            seed: predicted
            for seed, predicted, _error, _step, _source in grouped[trial]
            if seed is not None
        }
        incumbent_by_seed = {
            seed: predicted
            for seed, predicted, _error, _step, _source in grouped[incumbent_trial]
            if seed is not None
        }
        shared_seeds = sorted(set(trial_by_seed).intersection(incumbent_by_seed))
        paired = [sign * (trial_by_seed[seed] - incumbent_by_seed[seed]) for seed in shared_seeds]
        if len(paired) >= 2:
            difference = statistics.fmean(paired)
            difference_error = statistics.stdev(paired) / math.sqrt(len(paired))
            comparison_method = "paired-seed-predicted-differences"
        else:
            difference = sign * (mean - incumbent[0])
            difference_error = math.sqrt(deviation**2 + incumbent[1] ** 2)
            comparison_method = "independent-candidate-posterior"
        probability = (
            1.0
            if difference_error <= 0 and difference >= -margin
            else 0.0
            if difference_error <= 0
            else 1.0 - statistics.NormalDist(difference, difference_error).cdf(-margin)
        )
        trial_specifications = [
            specification
            for specification, _history in histories
            if int(specification["trial_index"]) == trial
        ]
        if not trial_specifications:
            continue
        candidate_current = statistics.fmean(current_by_trial.get(trial, (mean,)))
        reference_current = statistics.fmean(current_by_trial.get(incumbent_trial, (incumbent[0],)))
        # A candidate that remains competitive at the exact common checkpoint must not be killed
        # solely because a short noisy slope projects poorly. Wait for another comparable step.
        if sign * (candidate_current - reference_current) >= -margin:
            evidence_path = Path(str(trial_specifications[0]["hpo_stop_path"])).with_name(
                f"trial-{trial:05d}.prune-evidence.json"
            )
            evidence_path.unlink(missing_ok=True)
            continue
        evidence_path = Path(str(trial_specifications[0]["hpo_stop_path"])).with_name(
            f"trial-{trial:05d}.prune-evidence.json"
        )
        if probability >= probability_threshold:
            evidence_path.unlink(missing_ok=True)
            continue
        prior: Mapping[str, Any] = {}
        if evidence_path.is_file() and not evidence_path.is_symlink():
            try:
                decoded = json.loads(evidence_path.read_text(encoding="utf-8"))
                prior = decoded if isinstance(decoded, Mapping) else {}
            except (OSError, json.JSONDecodeError):
                prior = {}
        prior_step = prior.get("common_step")
        prior_count = prior.get("confirmations")
        count = (
            int(prior_count) + 1
            if isinstance(prior_step, int)
            and prior_step < common_step
            and isinstance(prior_count, int)
            else int(prior_count)
            if prior_step == common_step and isinstance(prior_count, int)
            else 1
        )
        evidence = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "common_step": common_step,
            "confirmations": count,
            "required_confirmations": confirmations,
            "probability_competitive": probability,
            "threshold": probability_threshold,
            "equivalence_margin": margin,
            "candidate": trial,
            "reference_candidate": incumbent_trial,
            "current_utility": statistics.fmean(
                value[1] for value in grouped[trial] if value[4] == "active"
            ),
            "predicted_utility": mean,
            "predicted_standard_error": deviation,
            "reference_predicted_utility": incumbent[0],
            "reference_standard_error": incumbent[1],
            "candidate_seed_evidence": samples,
            "reference_seed_evidence": incumbent[2],
            "shared_seed_evidence": len(shared_seeds),
            "comparison_method": comparison_method,
            "target_step": target_step,
            "fidelity_targets": sorted(set(fidelity_targets)),
            "curve_model": "conservative-local-linear-last-5",
            "retrospective_calibration": calibration,
        }
        atomic_json(evidence_path, evidence)
        if count >= confirmations:
            for specification in trial_specifications:
                stop = Path(str(specification["hpo_stop_path"]))
                if stop.exists():
                    continue
                run_evidence = stop.with_name(stop.name + ".evidence.json")
                atomic_json(run_evidence, {**evidence, "seed": specification.get("seed")})
                stop.parent.mkdir(parents=True, exist_ok=True)
                stop.write_text(
                    "candidate-level probabilistic performance pruning requested: "
                    f"candidate={trial} reference={incumbent_trial} "
                    f"p_competitive={probability:.6f} threshold={probability_threshold:.6f} "
                    f"common_step={common_step} confirmations={count}/{confirmations}\n",
                    encoding="utf-8",
                )


def _cancel_queued_pruned_candidates(
    queued: deque[dict[str, Any]],
    active: Sequence[Mapping[str, Any]],
    *,
    telemetry: StudyTelemetry | None,
    on_cancel: Callable[[Mapping[str, Any]], None] | None,
) -> None:
    """Remove not-yet-started seeds after their candidate receives a prune decision."""
    pruned_trials = {
        int(specification["trial_index"])
        for specification in active
        if specification.get("hpo_phase") != "confirmation"
        and Path(str(specification["hpo_stop_path"])).is_file()
    }
    if not pruned_trials or not queued:
        return
    retained: deque[dict[str, Any]] = deque()
    while queued:
        specification = queued.popleft()
        trial = int(specification["trial_index"])
        if trial not in pruned_trials or _performance_pruning_protected(specification):
            retained.append(specification)
            continue
        if telemetry is not None:
            telemetry.queued_action_cancelled(
                specification,
                reason="candidate received a candidate-level performance-prune decision",
            )
        if on_cancel is not None:
            on_cancel(specification)
    queued.extend(retained)


def _performance_pruning_protected(specification: Mapping[str, Any]) -> bool:
    """Return whether a Run owes response evidence and cannot be performance-pruned."""
    requirement = specification.get("evidence_requirement")
    explicitly_required = bool(specification.get("evidence_required")) or (
        isinstance(requirement, Mapping) and bool(requirement.get("required"))
    )
    return bool(
        specification.get("hpo_startup_anchor")
        or specification.get("hpo_pruner_calibration")
        or specification.get("hpo_scientific_continuation")
        or specification.get("hpo_phase") in {"confirmation", "scientific_continuation"}
        or explicitly_required
    )


def _pruner_calibration(
    results: Sequence[WorkResult],
    evaluator: ObjectiveUtility,
    *,
    min_step: int,
    confirmations: int,
    probability_threshold: float,
    margin: float,
) -> dict[str, Any]:
    """Build the bounded candidate-level retrospective policy report."""
    completed_identity = tuple(
        (
            result.run_id,
            result.attempt_id,
            str(result.run_dir),
            result.termination_type,
        )
        for result in results
        if result.termination_type == "completed" and result.trial is not None
    )
    cache_key = (
        completed_identity,
        json.dumps(evaluator.objective, sort_keys=True, separators=(",", ":")),
        min_step,
        confirmations,
        probability_threshold,
        margin,
    )
    cached = _PRUNER_AUDIT_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    curves: list[CompletedCurve] = []
    for result in results:
        if result.termination_type != "completed" or result.trial is None:
            continue
        history = _utility_history(
            result.scalar_paths,
            evaluator,
        )
        if history:
            curves.append(
                CompletedCurve(
                    int(result.trial["index"]),
                    result.seed,
                    history,
                    result.duration_seconds,
                    result.gpu_index is not None or result.gpu_token is not None,
                )
            )
    report = audit_pruner(
        curves,
        mode=evaluator.mode,
        min_step=min_step,
        confirmations=confirmations,
        probability_threshold=probability_threshold,
        margin=margin,
    )
    calibration_error = report.get("curve_rmse")
    operational = bool(
        int(report.get("calibration_candidates", 0) or 0) >= _PRUNER_MIN_CALIBRATION_CANDIDATES
        and isinstance(calibration_error, int | float)
        and not isinstance(calibration_error, bool)
        and math.isfinite(float(calibration_error))
    )
    residual_count = int(report.get("endpoint_residual_count", 0) or 0)
    advertised_coverage = float(report.get("advertised_interval_coverage", 0.90))
    empirical_coverage = report.get("interval_coverage_90")
    resolution = report.get("calibration_resolution")
    brier = report.get("probability_brier_score")
    null_brier = report.get("null_brier_score")
    false_prune_rate = report.get("false_prune_rate")
    # A nominal p interval cannot be validated until finite-sample conformal resolution can
    # represent p.  This is derived from the advertised interval, not an arbitrary candidate
    # quota.  Coverage, discrimination and harmful-prune evidence must all support strong use.
    finite_sample_support = (
        residual_count > 0 and residual_count / (residual_count + 1) >= advertised_coverage
    )
    interval_calibrated = bool(
        isinstance(empirical_coverage, int | float)
        and not isinstance(empirical_coverage, bool)
        and isinstance(resolution, int | float)
        and float(empirical_coverage) + float(resolution) >= advertised_coverage
    )
    probability_calibrated = bool(
        isinstance(brier, int | float)
        and not isinstance(brier, bool)
        and isinstance(null_brier, int | float)
        and not isinstance(null_brier, bool)
        and float(brier) <= float(null_brier) + (float(resolution) if resolution else 0.0)
    )
    harmful_prunes_bounded = bool(
        isinstance(false_prune_rate, int | float)
        and not isinstance(false_prune_rate, bool)
        and float(false_prune_rate) <= probability_threshold
    )
    strong_ready = bool(
        operational
        and finite_sample_support
        and interval_calibrated
        and probability_calibrated
        and harmful_prunes_bounded
    )
    reasons: list[str] = []
    if not operational:
        reasons.append("endpoint prediction is not yet identifiable from completed curves")
    if not finite_sample_support:
        reasons.append(
            "finite-sample residual resolution cannot validate the advertised 90% interval"
        )
    if operational and not interval_calibrated:
        reasons.append("retrospective endpoint intervals under-cover their advertised probability")
    if operational and not probability_calibrated:
        reasons.append("competitive probabilities do not improve on the empirical null forecast")
    if operational and not harmful_prunes_bounded:
        reasons.append(
            "retrospective harmful-prune rate exceeds the authored probability threshold"
        )
    report.update(
        {
            # Backward-compatible field now means only that the model can be evaluated.  Strong
            # decisions must consume ``strong_pruning_ready``.
            "runtime_pruning_ready": operational,
            "operationally_available": operational,
            "strong_pruning_ready": strong_ready,
            "probability_calibrated": probability_calibrated,
            "interval_calibrated": interval_calibrated,
            "finite_sample_supports_advertised_interval": finite_sample_support,
            "harmful_prunes_bounded": harmful_prunes_bounded,
            "required_calibration_candidates": _PRUNER_MIN_CALIBRATION_CANDIDATES,
            "required_calibration_candidates_semantics": "identifiability-minimum-only",
            "runtime_pruning_reason": (
                "retrospective model is operational and calibrated for strong decisions"
                if strong_ready
                else "; ".join(reasons)
            ),
            "calibration_evidence": {
                "endpoint_residual_count": residual_count,
                "curve_rmse": calibration_error,
                "endpoint_absolute_residual_q90": report.get("endpoint_absolute_residual_q90"),
                "advertised_interval_coverage": advertised_coverage,
                "empirical_interval_coverage": empirical_coverage,
                "probability_brier_score": brier,
                "null_brier_score": null_brier,
                "harmful_false_prune_rate": false_prune_rate,
                "authored_probability_threshold": probability_threshold,
                "practical_margin": margin,
            },
        }
    )
    if len(_PRUNER_AUDIT_CACHE) >= 64:
        _PRUNER_AUDIT_CACHE.pop(next(iter(_PRUNER_AUDIT_CACHE)))
    _PRUNER_AUDIT_CACHE[cache_key] = report
    return dict(report)


def _objective_history(path: Path, metric: str) -> tuple[tuple[int, float], ...]:
    if not path.is_file() or path.is_symlink():
        return ()
    history: list[tuple[int, float]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            key = f"{value['split']}_{value['name']}" if value.get("split") else str(value["name"])
            step = value.get("step")
            if key == metric and isinstance(step, int):
                history.append((step, float(value["value"])))
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return ()
    return tuple(sorted(history))


def _utility_history(
    paths: Sequence[Path], evaluator: ObjectiveUtility
) -> tuple[tuple[int, float], ...]:
    """Build a same-checkpoint utility curve without mixing metric epochs."""
    records: dict[int, dict[str, float]] = {}
    synthesized: dict[int, float] = {}
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                value = json.loads(line)
                step = value.get("step")
                raw = value.get("value")
                if not isinstance(step, int) or isinstance(step, bool):
                    continue
                if not isinstance(raw, int | float) or isinstance(raw, bool):
                    continue
                key = (
                    f"{value['split']}_{value['name']}"
                    if value.get("split")
                    else str(value.get("name", ""))
                )
                if key == evaluator.metric:
                    synthesized[step] = float(raw)
                elif key in evaluator.required_metrics:
                    records.setdefault(step, {})[key] = float(raw)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    history: dict[int, float] = dict(synthesized)
    for step, values in records.items():
        if step in history:
            continue
        evaluated = evaluator.evaluate(values)
        if evaluated is not None:
            history[step] = float(evaluated["value"])
    return tuple(sorted(history.items()))


def _prune_reason(path: Path) -> str:
    """Return a compact persisted pruning explanation without making it resumable state."""
    try:
        detail = path.read_text(encoding="utf-8").strip()
    except OSError:
        detail = ""
    return f"adaptive-early-stopping: {detail}" if detail else "adaptive-early-stopping"


def _run_termination(
    *,
    status: str,
    failure: Mapping[str, Any] | None,
    stop_path: Path | None,
    completed_step: int | None = None,
    target_step: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Classify operational termination without confusing it with scientific quality."""
    # A stop request is only a pruning/preemption outcome when the Work reached its safe boundary
    # and returned normally. A coincident OOM or consumer exception remains the real termination.
    if status == "succeeded" and stop_path is not None and stop_path.is_file():
        evidence_path = stop_path.with_name(stop_path.name + ".evidence.json")
        evidence: dict[str, Any] = {}
        if evidence_path.is_file() and not evidence_path.is_symlink():
            try:
                decoded = json.loads(evidence_path.read_text(encoding="utf-8"))
                evidence = dict(decoded) if isinstance(decoded, Mapping) else {}
            except (OSError, json.JSONDecodeError):
                evidence = {}
        requested_type = str(evidence.get("termination_type", "performance_pruned"))
        if completed_step is not None and target_step is not None and completed_step >= target_step:
            return "completed", {
                "type": "completed",
                "stop_request_observed_after_target": requested_type,
                "completed_step": completed_step,
                "target_step": target_step,
            }
        if requested_type == "scheduler_preempted":
            return "scheduler_preempted", {
                "type": "scheduler_preempted",
                "reason": evidence.get("reason") or _prune_reason(stop_path),
                **evidence,
            }
        return "performance_pruned", {
            "type": "performance_pruned",
            "reason": _prune_reason(stop_path),
            **evidence,
        }
    if status == "succeeded":
        return "completed", {"type": "completed"}
    failure_type = str((failure or {}).get("type", ""))
    disposition = classify_failure(failure)
    selected = disposition.termination_type
    return selected, {
        "type": selected,
        "failure_type": failure_type or None,
        "reason": str((failure or {}).get("message", "")) or None,
        "failure_disposition": disposition.to_dict(),
    }


def _objective_observation(
    objective: Mapping[str, Any] | None,
    *,
    paths: Sequence[Path],
    fallback: Mapping[str, int | float],
) -> Mapping[str, Any] | None:
    """Separate current evidence from the best checkpoint used by HPO.

    Curve pruning deliberately consumes the comparable current curve elsewhere. Completed
    candidates, however, are ranked by the best observed validation checkpoint so a later
    overfitting epoch cannot silently make an otherwise strong Run look worse.
    """
    if not objective:
        return None
    records: list[Mapping[str, Any]] = []
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                value = json.loads(line)
                if isinstance(value, Mapping):
                    records.append(value)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    return ObjectiveUtility(objective).observation(records, fallback=fallback)


def _constraint_satisfied(value: Any, rule: Mapping[str, Any]) -> bool:
    """Evaluate one explicit outcome bound; missing evidence fails closed."""
    return constraint_satisfied(value, rule)


def _result_objective(result: WorkResult, metric: str) -> float | None:
    """Return the canonical best-observed value, with old-result compatibility."""
    observation = result.objective_observation
    if isinstance(observation, Mapping) and observation.get("metric") == metric:
        value = observation.get("best")
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    value = result.metrics.get(metric)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _candidate_values_by_rung(
    results_by_trial: Mapping[int, Sequence[WorkResult]],
    *,
    metric: str,
    objective: Mapping[str, Any],
) -> dict[tuple[int, int], dict[int, dict[int | None, float]]]:
    """Group candidate seed evidence by one exact cumulative-fidelity rung.

    A candidate may contribute observations at several rungs, but a mean is formed only from seeds
    that reached the same ``(target, maximum)`` pair. One performance-pruned seed censors the whole
    candidate at every rung, preventing survivor-only fitting.
    """
    selected: dict[tuple[int, int], dict[int, dict[int | None, tuple[int, float, WorkResult]]]] = {}
    for raw_trial, results in results_by_trial.items():
        trial = int(raw_trial)
        latest_by_seed: dict[int | None, WorkResult] = {}
        for result in results:
            previous = latest_by_seed.get(result.seed)
            if previous is None or result.attempt_number >= previous.attempt_number:
                latest_by_seed[result.seed] = result
        if any(
            result.pruned
            or result.termination_type == "performance_pruned"
            or (
                result.termination.get("scientific_continuation")
                and result.termination_type != "completed"
                and isinstance(result.termination.get("original_prune"), Mapping)
            )
            for result in latest_by_seed.values()
        ):
            continue
        for result in results:
            value = _result_objective(result, metric)
            if result.termination_type != "completed" or value is None:
                continue
            fidelity = result.fidelity or {}
            target = int(fidelity.get("target", 1))
            maximum = max(1, int(fidelity.get("maximum", target)))
            rung = (target, maximum)
            prior = selected.setdefault(rung, {}).setdefault(trial, {}).get(result.seed)
            if prior is None or result.attempt_number >= prior[0]:
                selected[rung][trial][result.seed] = (result.attempt_number, value, result)
    grouped: dict[tuple[int, int], dict[int, dict[int | None, float]]] = {}
    for rung, by_trial in selected.items():
        for trial, by_seed in by_trial.items():
            evidence = [result for _attempt, _value, result in by_seed.values()]
            if not _candidate_constraints(evidence, objective)["feasible"]:
                continue
            grouped.setdefault(rung, {})[trial] = {
                seed: value for seed, (_attempt, value, _result) in by_seed.items()
            }
    return grouped


def _candidate_observations(
    results_by_trial: Mapping[int, Sequence[WorkResult]],
    *,
    metric: str,
    objective: Mapping[str, Any],
    racer: AdaptiveSeedRacer,
) -> tuple[CandidateObservation, ...]:
    """Build the exact rung-aware observations consumed by every proposal sampler."""
    observations: list[CandidateObservation] = []
    grouped = _candidate_values_by_rung(results_by_trial, metric=metric, objective=objective)
    for (target, maximum), outcomes in sorted(
        grouped.items(), key=lambda item: (item[0][0] / max(1, item[0][1]), item[0])
    ):
        for trial, estimate in sorted(racer.estimates(outcomes).items()):
            observations.append(
                CandidateObservation(
                    trial=trial,
                    value=estimate.mean,
                    standard_error=estimate.standard_error,
                    fidelity=target / maximum,
                )
            )
    return tuple(observations)


def _candidate_constraints(
    results: Sequence[WorkResult], objective: Mapping[str, Any]
) -> dict[str, Any]:
    """Aggregate explicit outcome constraints across seeds at objective-best epochs.

    Constraints are candidate-level evidence: a lucky feasible seed cannot hide other completed
    seeds. Missing same-epoch evidence fails closed. The primary objective remains scalar, avoiding
    an implicit and irreproducible weighting of unrelated metrics.
    """
    raw_rules = objective.get("constraints", {})
    rules = raw_rules if isinstance(raw_rules, Mapping) else {}
    if not rules:
        return {"feasible": True, "constraints": {}}
    summary: dict[str, Any] = {}
    for name, raw_rule in rules.items():
        rule = raw_rule if isinstance(raw_rule, Mapping) else {}
        values: list[float] = []
        missing = 0
        for result in results:
            observation = result.objective_observation
            observation = observation if isinstance(observation, Mapping) else {}
            observed = observation.get("constraints", {})
            observed = observed if isinstance(observed, Mapping) else {}
            detail = observed.get(str(name), {})
            detail = detail if isinstance(detail, Mapping) else {}
            value = detail.get("value")
            if (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                values.append(float(value))
            else:
                missing += 1
        summary[str(name)] = aggregate_constraint(values, rule, missing=missing)
    return {
        "feasible": all(bool(value["satisfied"]) for value in summary.values()),
        "constraints": summary,
    }


def _adopt_hpo_objective(runtime: WorkRuntime) -> None:
    """Bring a Lightning-bridged objective into the canonical Work metric result."""
    metric = os.environ.get("LAMBDAFORGE_HPO_OBJECTIVE")
    path = os.environ.get("LAMBDAFORGE_HPO_METRICS_PATH")
    if not metric or not path or metric in runtime.metrics.latest:
        return
    history = _objective_history(Path(path), metric)
    if history:
        step, value = history[-1]
        runtime.metrics.log(metric, value, step=step)


def _adopt_training_metrics(runtime: WorkRuntime, path: Path) -> None:
    """Copy only final training scalars into the canonical result summary."""
    if not path.is_file() or path.is_symlink():
        return
    latest: dict[str, float] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            metric = value.get("value")
            if not isinstance(metric, int | float) or isinstance(metric, bool):
                continue
            name = str(value["name"])
            key = f"{value['split']}_{name}" if value.get("split") else name
            latest[key] = float(metric)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return
    for name, value in latest.items():
        if name not in runtime.metrics.latest:
            runtime.metrics.log(name, value)


@contextmanager
def _scoped_environment(values: Mapping[str, str]) -> Any:
    prior = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in prior.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value



__all__ = ['_active_checkpoint_available', '_adopt_hpo_objective', '_adopt_training_metrics', '_cancel_queued_pruned_candidates', '_candidate_constraints', '_candidate_observations', '_candidate_score', '_candidate_values_by_rung', '_constraint_satisfied', '_objective_history', '_objective_observation', '_performance_pruning_protected', '_prune_reason', '_pruner_calibration', '_request_early_stops', '_request_scheduler_preemption', '_result_checkpoint_available', '_result_objective', '_run_termination', '_sample_uncertainty', '_scoped_environment', '_utility_history']
