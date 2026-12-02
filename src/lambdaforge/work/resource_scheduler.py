"""Computational GPU/CPU scheduling, resource admission, retries, and live telemetry."""


from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, cast

from lambdaforge._version import VERSION
from lambdaforge.diagnostics.failure import classify_failure
from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.hpo.AdaptiveResources import (
    RESOURCE_FRONTIER_LIMIT,
    ActiveResourceCommitment,
    ActiveResourceEvidence,
    AdmissionDecision,
    AdmissionMode,
    BoundedResourceTrajectory,
    CandidateResourceAction,
    GPUPlacementPlanner,
    GPUResourceState,
    PlacementOOMEvidence,
    ResourceDemandModel,
    ResourceEvidenceQuality,
    ResourceHistoryStore,
    ResourcePhaseModel,
    ResourceProfileObservation,
    ResourceTrajectoryAnalyzer,
    ResourceTrajectorySample,
    ResourceTrajectoryStatistics,
    ScientificActionValue,
    WaitRegretTracker,
    oom_evidence,
    resource_identity,
)
from lambdaforge.hpo.AdaptiveSearch import AdaptiveSearchPolicy
from lambdaforge.hpo.HostResources import HostResourceLease
from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
from lambdaforge.runtime.SharedGPUAdmission import shared_gpu_launch
from lambdaforge.work.atomic import atomic_write_text
from lambdaforge.work.checkpoints import checkpoint_payloads
from lambdaforge.work.models import (
    WorkInput,
    WorkResult,
    atomic_json,
)
from lambdaforge.work.recovery import (
    read_owned_json,
)
from lambdaforge.work.study import StudyTelemetry

_GPU_ADMISSION_POLL_SECONDS = 1.0
_GPU_LAUNCH_STAGGER_SECONDS = 5.0
_GPU_RESOURCE_SAMPLE_SECONDS = 5.0
_GPU_WAIT_LOG_SECONDS = 30.0
_GPU_PROBE_FAILURE_LIMIT = 12
_HOST_HISTORY_LIMIT = 2048
_HOST_HISTORY_COMPACT_BYTES = 8 * 1024 * 1024


from lambdaforge.work.input_serialization import (
    _resolve_inputs,
    _work_resources,
    _work_result_from_mapping,
)
from lambdaforge.work.pruning_evidence import (
    _active_checkpoint_available,
    _cancel_queued_pruned_candidates,
    _request_early_stops,
    _run_termination,
)
from lambdaforge.work.run_executor import (
    _execute_run,
)


def _execute_cpu_isolated_runs(
    prepared: Sequence[dict[str, Any]],
    *,
    resources: ResourceRequest | None = None,
    policy: AdaptiveSearchPolicy,
    parallelism: int,
    objective_metric: str,
    objective_mode: str,
    objective: Mapping[str, Any] | None = None,
    historical_results: Sequence[WorkResult] = (),
    telemetry: StudyTelemetry | None,
    results: list[WorkResult],
    executors: list[ProcessPoolExecutor],
    on_result: Callable[
        [WorkResult, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
        Sequence[dict[str, Any]],
    ]
    | None = None,
    on_queued_cancel: Callable[[Mapping[str, Any]], None] | None = None,
) -> None:
    """Keep CPU Runs isolated so one killed worker cannot break unrelated candidates."""
    resources = resources or ResourceRequest()
    queued = deque(dict(value) for value in prepared)
    pending: dict[Any, tuple[dict[str, Any], ProcessPoolExecutor]] = {}
    while queued or pending:
        if telemetry is not None:
            telemetry.admission_state(
                {
                    "summary": "waiting_for_resources"
                    if queued and len(pending) >= parallelism
                    else "admissible",
                    "pending_runs": len(queued),
                    "max_parallel": policy.max_parallel,
                    "cpu_slots": parallelism,
                    "cpu_capacity": resources.cpu_cores,
                    "ram_capacity_bytes": resources.ram_bytes,
                    "active_runs": len(pending),
                    "resource": "max_parallel" if queued and len(pending) >= parallelism else "cpu",
                    "reason": "max_parallel"
                    if queued and len(pending) >= parallelism
                    else "admissible",
                    "retryable": True,
                }
            )
        while queued and len(pending) < parallelism:
            value = _apply_host_resource_lease(
                queued.popleft(),
                resources,
                active_runs=len(pending) + 1,
                parallelism=parallelism,
            )
            value["hpo_dispatched_monotonic"] = time.monotonic()
            pool = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
            )
            executors.append(pool)
            try:
                future = pool.submit(_execute_run, value)
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                executors.remove(pool)
                raise
            pending[future] = (value, pool)
        _rebalance_host_cpu_leases(
            [value for value, _pool in pending.values()], resources, parallelism
        )
        done, _ = wait(tuple(pending), timeout=0.5, return_when=FIRST_COMPLETED)
        for future in done:
            value, pool = pending.pop(future)
            try:
                result = future.result()
            except BaseException as error:
                retry = _retry_specification(
                    value,
                    reason=f"{type(error).__name__}: {error}",
                    policy=policy,
                    telemetry=telemetry,
                    controller_error=error,
                )
                if retry is not None:
                    queued.append(retry)
                else:
                    failure = _controller_failure_result(value, error)
                    results.append(failure)
                    if telemetry is not None:
                        telemetry.run_finished(value, failure)
                    if on_result is not None:
                        replacement = on_result(
                            failure,
                            tuple(queued),
                            tuple(item for item, _pool in pending.values()),
                        )
                        queued.clear()
                        queued.extend(replacement)
            else:
                retry = _retry_failed_result(
                    value,
                    result,
                    policy=policy,
                    telemetry=telemetry,
                )
                if retry is not None:
                    queued.append(retry)
                else:
                    results.append(result)
                    if on_result is not None:
                        replacement = on_result(
                            result,
                            tuple(queued),
                            tuple(item for item, _pool in pending.values()),
                        )
                        queued.clear()
                        queued.extend(replacement)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
                executors.remove(pool)
        if policy.early_stopping and pending:
            _request_early_stops(
                tuple(value for value, _pool in pending.values()),
                metric=objective_metric,
                mode=objective_mode,
                min_step=policy.early_stopping_min_step,
                confirmations=policy.early_stopping_confirmations,
                probability_threshold=policy.early_stopping_probability_threshold,
                margin=policy.early_stopping_equivalence_margin,
                historical_results=historical_results,
                objective=objective,
            )
            _cancel_queued_pruned_candidates(
                queued,
                tuple(value for value, _pool in pending.values()),
                telemetry=telemetry,
                on_cancel=on_queued_cancel,
            )
        if telemetry is not None:
            telemetry.refresh()


def _retry_specification(
    specification: Mapping[str, Any],
    *,
    reason: str,
    policy: AdaptiveSearchPolicy,
    telemetry: StudyTelemetry | None,
    controller_error: BaseException,
) -> dict[str, Any] | None:
    """Retry only evidence of a lost worker, never arbitrary consumer exceptions."""
    disposition = classify_failure(controller_error, phase="worker-process")
    retryable = disposition.reason == "lost_worker"
    return (
        _new_retry(specification, reason=reason, policy=policy, telemetry=telemetry)
        if retryable
        else None
    )


def _retry_failed_result(
    specification: Mapping[str, Any],
    result: WorkResult,
    *,
    policy: AdaptiveSearchPolicy,
    telemetry: StudyTelemetry | None,
) -> dict[str, Any] | None:
    """Retry one likely transient resource failure; deterministic science fails once."""
    if not isinstance(result, WorkResult):
        return None
    if result.ok or result.pruned or not isinstance(result.failure, Mapping):
        return None
    if not _is_gpu_memory_failure(result):
        return None
    kind = str(result.failure.get("type", ""))
    if specification.get("resource_admission_mode") == "EXPLORATORY_ADMISSION" or specification.get(
        "resumed_after_resource_failure"
    ):
        retry = dict(specification)
        retry.pop("gpu_index", None)
        retry["gpu_slot"] = None
        retry["resumed_after_resource_failure"] = True
        retry["resource_recovery"] = int(specification.get("resource_recovery", 0)) + 1
        if telemetry is not None:
            telemetry.run_retrying(
                specification,
                reason=f"resource exploration OOM: {result.failure.get('message', '')}",
                retry=int(retry["resource_recovery"]),
            )
        print(
            f"[hpo] RESOURCE_RECOVERY trial={specification['trial_index']} "
            f"seed={specification.get('seed')}: same logical Run will resume under a "
            "different non-dominated placement",
            flush=True,
        )
        return retry
    return _new_retry(
        specification,
        reason=f"{kind or 'resource failure'}: {result.failure.get('message', '')}",
        policy=policy,
        telemetry=telemetry,
    )


def _is_gpu_memory_failure(result: WorkResult) -> bool:
    """Recognize allocation failures that can benefit from safer GPU packing."""
    if not isinstance(result, WorkResult):
        return False
    if result.ok or result.pruned or not isinstance(result.failure, Mapping):
        return False
    return classify_failure(result.failure).reason == "gpu_memory_allocation"


def _new_retry(
    specification: Mapping[str, Any],
    *,
    reason: str,
    policy: AdaptiveSearchPolicy,
    telemetry: StudyTelemetry | None,
) -> dict[str, Any] | None:
    attempted = int(specification.get("controller_retry", 0))
    if attempted >= policy.failure_retries:
        return None
    retry = dict(specification)
    retry["controller_retry"] = attempted + 1
    # A retry is a new Attempt and may be admitted to a different granted GPU.
    retry.pop("gpu_index", None)
    retry["gpu_slot"] = None
    if telemetry is not None:
        telemetry.run_retrying(specification, reason=reason, retry=attempted + 1)
    print(
        f"[hpo] retrying trial={specification['trial_index']} seed={specification.get('seed')} "
        f"attempt={attempted + 1}/{policy.failure_retries}: {reason}",
        flush=True,
    )
    return retry


def _controller_failure_result(
    specification: Mapping[str, Any], error: BaseException
) -> WorkResult:
    """Persist one terminal failed Run after an isolated worker cannot return evidence."""
    definition = specification["definition"]
    encoded = json.dumps(
        {
            "work_class": definition["work_class"],
            "parameters": specification.get("parameters", {}),
            "trial_parameters": specification.get("trial_parameters", {}),
            "seed": specification.get("seed"),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    identity = "sha256:" + hashlib.sha256(encoded).hexdigest()
    recorded_parameters = dict(specification.get("parameters", {}))
    recorded_inputs: tuple[WorkInput, ...] = ()
    raw_design = definition.get("study_design")
    fixed = isinstance(raw_design, Mapping) and raw_design.get("type") in {"repeated", "sweep"}
    if fixed:
        # Fixed recovery has no adaptive controller to reconcile synthetic identities.
        # Even a worker lost before returning must retain the normal scientific Run ID.
        source = Path(specification["source"])
        _parameters, inputs, recorded_parameters = _resolve_inputs(
            specification["parameters"],
            source.parent,
            bindings=specification.get("recovery_file_bindings"),
        )
        identity = ScientificIdentity.from_payload(
            {
                "identity_version": 1,
                "work_class": definition["work_class"],
                "code": (
                    __import__("lambdaforge.work.runner", fromlist=["_code_identity"])._code_identity(
                        __import__(
                            "lambdaforge.work.runner", fromlist=["WorkRunner"]
                        ).WorkRunner._project_root(source.parent)
                    )
                ),
                "parameters": recorded_parameters,
                "inputs": [value.identity_dict() for value in inputs.values()],
                "seed": specification.get("seed"),
                "trial_parameters": dict(specification.get("trial_parameters", {})),
            }
        ).digest
        recorded_inputs = tuple(inputs.values())
    run_id = f"run-{identity.removeprefix('sha256:')[:20]}"
    if fixed and specification.get("study_recovery") and specification.get("recovery_run_id"):
        run_id = str(specification["recovery_run_id"])
        if not re.fullmatch(r"run-[0-9a-f]{20}", run_id):
            raise ValueError("Unsafe recovered logical Run identity.")
    run_root = Path(specification["execution_dir"]) / "runs" / run_id
    attempts = run_root / "attempts"
    attempt_number = 1 + len(tuple(attempts.glob("attempt-*"))) if attempts.is_dir() else 1
    attempt_id = f"attempt-{attempt_number:04d}"
    run_dir = attempts / attempt_id
    reuse_attempt = False
    if fixed and specification.get("hpo_checkpoint_manifest_path"):
        location = Path(str(specification["hpo_checkpoint_manifest_path"]))
        if location.exists():
            record = read_owned_json(location)
            owned = Path(str(record.get("run_dir", "")))
            if (
                record.get("run_id") != run_id
                or not owned.is_relative_to(attempts)
                or owned.resolve() != owned
                or not owned.is_dir()
                or not re.fullmatch(r"attempt-\d{4,}", owned.name)
            ):
                raise ValueError("Lost worker ownership does not match its fixed Run.")
            if (owned / "result.json").exists():
                return _work_result_from_mapping(read_owned_json(owned / "result.json"))
            run_dir, attempt_id = owned, owned.name
            attempt_number = int(attempt_id.removeprefix("attempt-"))
            reuse_attempt = True
    run_dir.mkdir(parents=True, exist_ok=reuse_attempt)
    message = f"{type(error).__name__}: {error}"
    with (run_dir / "work.log").open("a", encoding="utf-8") as log:
        log.write(
            "LambdaForge worker process failed before returning a complete WorkResult.\n"
            f"{message}\n"
        )
    now = datetime.now(timezone.utc).isoformat()
    failure = {
        "type": type(error).__name__,
        "exception_types": [base.__name__ for base in type(error).__mro__[:16]],
        "message": str(error),
        "phase": "worker-process",
        "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
    }
    resources = _work_resources(ResourceRequest.from_mapping(definition["resources"]).to_dict())
    termination_type, termination = _run_termination(
        status="failed", failure=failure, stop_path=None
    )
    result = WorkResult(
        name=str(definition["name"]),
        work_class=str(definition["work_class"]),
        execution_id=str(specification["execution_id"]),
        run_id=run_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        scientific_fingerprint=identity,
        status="failed",
        run_dir=run_dir,
        created_at_utc=now,
        started_at_utc=now,
        finished_at_utc=now,
        duration_seconds=0.0,
        seed=(int(specification["seed"]) if specification.get("seed") is not None else None),
        trial=(
            {
                "index": int(specification["trial_index"]),
                "parameters": dict(specification.get("trial_parameters", {})),
            }
            if not fixed or definition.get("has_variants", False)
            else None
        ),
        parameters=recorded_parameters,
        inputs=recorded_inputs,
        requested_resources=resources,
        failure=failure,
        job_id=os.environ.get("LAMBDAFORGE_JOB_ID"),
        gpu_index=(
            int(specification["gpu_index"]) if specification.get("gpu_index") is not None else None
        ),
        gpu_token=(
            str(specification["gpu_slot"]) if specification.get("gpu_slot") is not None else None
        ),
        study_phase=str(specification.get("hpo_phase", "search")),
        fidelity=(
            {
                "current": int(specification["hpo_fidelity"]["current"]),
                "target": int(specification["hpo_fidelity"]["target"]),
                "maximum": int(specification["hpo_fidelity"]["maximum"]),
            }
            if isinstance(specification.get("hpo_fidelity"), Mapping)
            else None
        ),
        termination_type=termination_type,
        termination=termination,
        seed_metadata=(
            dict(specification["seed_metadata"])
            if isinstance(specification.get("seed_metadata"), Mapping)
            else {}
        ),
    )
    result.write(run_dir / "result.json")
    atomic_json(run_root / "result.json", result.to_dict())
    return result


def _resource_frontier_identity(value: Mapping[str, Any]) -> tuple[str, str, str, int]:
    """Return the stable logical identity used to deduplicate bounded frontier requests."""
    raw_fidelity = value.get("hpo_fidelity")
    fidelity = raw_fidelity if isinstance(raw_fidelity, Mapping) else {}
    return (
        str(value.get("candidate_pool_index", value.get("trial_index", ""))),
        str(value.get("seed", "")),
        str(value.get("hpo_phase", "search")),
        int(fidelity.get("target", 0) or 0),
    )


def _resource_frontier_state(
    queued: Sequence[Mapping[str, Any]],
    active: Sequence[Mapping[str, Any]],
) -> str:
    """Identify one dispatcher state compactly without depending on terminal Run events."""
    identities = sorted(
        (
            *(("queued", *_resource_frontier_identity(value)) for value in queued),
            *(("active", *_resource_frontier_identity(value)) for value in active),
        )
    )
    encoded = json.dumps(identities, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resource_frontier_room(
    queued: Sequence[Mapping[str, Any]],
    active: Sequence[Mapping[str, Any]],
    *,
    parallelism: int,
) -> int:
    """Return bounded room for speculative scientific alternatives.

    The dispatcher needs more than one candidate to backfill heterogeneous GPUs, but an
    unavailable candidate must not make each newly proposed alternative look like permission to
    grow the queue again. The waiting frontier is bounded independently from already-running
    useful work, while remaining global parallelism still limits how much may be queued.
    """
    remaining_parallelism = max(0, parallelism - len(active))
    limit = min(RESOURCE_FRONTIER_LIMIT, remaining_parallelism)
    return max(0, limit - len(queued))


def _execute_gpu_admitted_runs(
    prepared: Sequence[dict[str, Any]],
    *,
    resources: ResourceRequest,
    policy: AdaptiveSearchPolicy,
    parallelism: int,
    visible_gpus: Sequence[str],
    objective_metric: str,
    objective_mode: str,
    objective: Mapping[str, Any] | None = None,
    historical_results: Sequence[WorkResult] = (),
    telemetry: StudyTelemetry | None,
    results: list[WorkResult],
    executors: list[ProcessPoolExecutor],
    on_result: Callable[
        [WorkResult, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
        Sequence[dict[str, Any]],
    ]
    | None = None,
    on_resource_blocked: Callable[
        [Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
        Sequence[dict[str, Any]],
    ]
    | None = None,
    on_resource_infeasible: Callable[[Sequence[Mapping[str, Any]], str], Sequence[dict[str, Any]]]
    | None = None,
    on_queued_cancel: Callable[[Mapping[str, Any]], None] | None = None,
) -> None:
    """Launch only Runs that currently fit, waiting through temporary VRAM pressure."""
    required = resources.gpu_memory_bytes
    # Dynamic packing always needs a physical baseline, including the automatic mode where no
    # legacy gpu_memory floor was authored.
    memory = _initial_gpu_memory_inventory(resources.gpu_count)
    _validate_gpu_memory_capacity(memory, required)
    hardware_labels = _gpu_hardware_labels(resources.gpu_count, memory)
    queued = deque(dict(value) for value in prepared)
    pending: dict[Any, tuple[dict[str, Any], int, ProcessPoolExecutor]] = {}
    active = [0] * resources.gpu_count
    last_launch = [float("-inf")] * resources.gpu_count
    # Numeric runs_per_gpu is a policy ceiling. Resource failures constrain exact packings, never
    # a permanent device-wide concurrency cap.
    run_limits = [
        policy.runs_per_gpu if policy.runs_per_gpu is not None else parallelism
    ] * resources.gpu_count
    raw_execution_dir = prepared[0].get("execution_dir")
    control_root = (
        Path(str(raw_execution_dir)) / "hpo-control" if raw_execution_dir is not None else None
    )
    resource_root = control_root / "resources" if control_root is not None else None
    raw_cache_root = os.environ.get("LAMBDAFORGE_CACHE_ROOT")
    shared_resource_root = (
        Path(raw_cache_root) / "resource-intelligence" if raw_cache_root else None
    )
    resource_store = ResourceHistoryStore(resource_root, shared_resource_root)
    resource_model = ResourceDemandModel(
        resource_store.load(),
        active_evidence=resource_store.load_active(),
        placement_failures=resource_store.load_placement_failures(),
        parameter_schema=policy.parameter_space,
    )
    wait_regret = WaitRegretTracker(resource_store.load_wait_regret())
    planner = GPUPlacementPlanner(resource_model, wait_regret=wait_regret)
    active_commitments: dict[Any, ActiveResourceCommitment] = {}
    resource_trajectories: dict[Any, BoundedResourceTrajectory] = {}
    resource_metadata: dict[Any, dict[str, Any]] = {}
    launch_blocks: dict[tuple[str, int], str] = {}
    code_fingerprint, environment_fingerprint = _resource_runtime_fingerprints(control_root)
    next_wait_log = 0.0
    consecutive_probe_failures = 0
    # A frontier request is bounded by the exact queued/pending scientific identities.  Adding
    # an alternative creates a new state that may request another one immediately; receiving no
    # new identity closes only that state.  This prevents both idle-until-terminal stalls and
    # repeated polling loops against an unchanged controller frontier.
    frontier_request_states: set[str] = set()
    frontier_identities: set[tuple[str, str, str, int]] = set()
    next_resource_sample = 0.0
    next_visibility_probe = 0.0
    granted_slots = set(range(len(visible_gpus)))
    visibility_probe_required = bool(os.environ.get("LAMBDAFORGE_GPU_VISIBILITY_COMMAND"))
    visibility_probe_available = not visibility_probe_required
    scheduling_started = time.monotonic()
    while queued or pending:
        done: set[Any] = set()
        if pending:
            done, _ = wait(tuple(pending), timeout=0.5, return_when=FIRST_COMPLETED)
        for future in done:
            next_resource_sample = 0.0
            value, slot, pool = pending.pop(future)
            retry: dict[str, Any] | None
            try:
                result = future.result()
            except BaseException as error:
                allocation_revoked = bool(value.pop("hpo_allocation_revoked", False))
                if not allocation_revoked and visibility_probe_required:
                    # The site may revoke a token and terminate its process between two normal
                    # controller probes.  Re-read the authoritative grant while classifying the
                    # resulting broken future so that allocation churn does not consume a normal
                    # failure retry or become a scientific failure.  An unavailable probe is not
                    # evidence of revocation and therefore continues through the ordinary path.
                    failure_grant = _current_gpu_grant(visible_gpus)
                    allocation_revoked = (
                        failure_grant is not None and visible_gpus[slot] not in failure_grant
                    )
                if allocation_revoked:
                    retry = dict(value)
                    retry["hpo_controller_restart"] = True
                    retry["resumed_after_allocation_revocation"] = True
                    retry["gpu_slot"] = None
                    retry["gpu_index"] = None
                    if telemetry is not None:
                        telemetry.run_retrying(
                            retry,
                            reason="allocated GPU token was revoked by the site",
                            retry=int(retry.get("failure_retry", 0) or 0),
                        )
                else:
                    retry = _retry_specification(
                        value,
                        reason=f"{type(error).__name__}: {error}",
                        policy=policy,
                        telemetry=telemetry,
                        controller_error=error,
                    )
                if retry is not None:
                    queued.append(retry)
                else:
                    failure = _controller_failure_result(value, error)
                    observation = _resource_observation_for_result(
                        value,
                        failure,
                        metadata=resource_metadata.get(future, {}),
                        memory_failure=False,
                    )
                    resource_store.append(observation)
                    resource_model = ResourceDemandModel(
                        resource_store.load(),
                        placement_failures=resource_store.load_placement_failures(),
                        parameter_schema=policy.parameter_space,
                    )
                    results.append(failure)
                    if telemetry is not None:
                        telemetry.run_finished(value, failure)
                    if on_result is not None:
                        replacement = on_result(
                            failure,
                            tuple(queued),
                            tuple(item for item, _slot, _pool in pending.values()),
                        )
                        queued.clear()
                        queued.extend(replacement)
            else:
                memory_failure = _is_gpu_memory_failure(result)
                if isinstance(result, WorkResult):
                    observation = _resource_observation_for_result(
                        value,
                        result,
                        metadata=resource_metadata.get(future, {}),
                        memory_failure=memory_failure,
                    )
                    resource_store.append(observation)
                    resource_store.record_event(
                        "RESOURCE_KNOWLEDGE_UPDATED",
                        {
                            "candidate": observation.candidate_key,
                            "state": observation.state,
                            "observed_peak_bytes": observation.observed_peak_bytes,
                            "measurement_quality": observation.measurement_quality,
                        },
                    )
                    if (
                        resource_metadata.get(future, {}).get("admission_mode")
                        == "EXPLORATORY_ADMISSION"
                        and not memory_failure
                        and (result.ok or result.pruned)
                    ):
                        resource_store.record_event(
                            "RESOURCE_PROBE_SUCCEEDED",
                            {
                                "candidate": observation.candidate_key,
                                "gpu": slot,
                                "observed_peak_bytes": observation.observed_peak_bytes,
                            },
                        )
                    resource_model = ResourceDemandModel(
                        resource_store.load(),
                        placement_failures=resource_store.load_placement_failures(),
                        parameter_schema=policy.parameter_space,
                    )
                exhausted_recovery = bool(
                    memory_failure
                    and value.get("resumed_after_resource_failure")
                    and not resource_metadata.get(future, {}).get("resident_candidates")
                    and all(
                        label == resource_metadata.get(future, {}).get("hardware")
                        for label in hardware_labels
                    )
                )
                retry = (
                    None
                    if exhausted_recovery
                    else _retry_failed_result(
                        value,
                        result,
                        policy=policy,
                        telemetry=telemetry,
                    )
                )
                if retry is not None and retry.get("resumed_after_resource_failure"):
                    resource_store.record_event(
                        "RESOURCE_RECOVER",
                        {
                            "trial": value.get("trial_index"),
                            "seed": value.get("seed"),
                            "same_logical_run": True,
                            "checkpoint_available": _active_checkpoint_available(value),
                        },
                    )
                if memory_failure:
                    placement = _placement_oom_evidence(
                        value,
                        result,
                        slot=slot,
                        metadata=resource_metadata.get(future, {}),
                        active_commitments=active_commitments,
                    )
                    resource_store.append_placement_failure(placement)
                    resource_store.record_event("RESOURCE_PROBE_OOM", placement.to_dict())
                    if (
                        resource_metadata.get(future, {}).get("admission_mode")
                        == "EXPLORATORY_ADMISSION"
                    ):
                        resource_store.record_event(
                            "RESOURCE_INVALIDATE_PACKING", placement.to_dict()
                        )
                    resource_model = ResourceDemandModel(
                        resource_store.load(),
                        placement_failures=resource_store.load_placement_failures(),
                        parameter_schema=policy.parameter_space,
                    )
                    # A recovery Attempt that OOMs while alone has already tested the safest
                    # packing available for this hardware class.  Repeating it cannot add
                    # information and would otherwise create an unbounded recovery loop.  Other
                    # device classes remain eligible because their capacity/allocator behaviour
                    # may differ.
                    if exhausted_recovery:
                        resource_store.record_event(
                            "RESOURCE_RECOVERY_EXHAUSTED",
                            {
                                **placement.to_dict(),
                                "reason": "same logical Run also OOMed without co-runners",
                            },
                        )
                if retry is not None:
                    queued.append(retry)
                else:
                    results.append(result)
                    if on_result is not None:
                        replacement = on_result(
                            result,
                            tuple(queued),
                            tuple(item for item, _slot, _pool in pending.values()),
                        )
                        queued.clear()
                        queued.extend(replacement)
                    print(
                        f"[hpo] finished trial={value['trial_index']} "
                        f"seed={value.get('seed')} on GPU {visible_gpus[slot]}; "
                        "worker exited and released its CUDA context",
                        flush=True,
                    )
            finally:
                # A long-lived CUDA worker retains its device context after the Run has
                # returned.  That idle context can keep enough VRAM reserved to prevent
                # the admission loop from ever launching the queued Runs.  One executor
                # per Run makes process exit the resource-release boundary.
                pool.shutdown(wait=True, cancel_futures=True)
                executors.remove(pool)
                active[slot] -= 1
                active_commitments.pop(future, None)
                resource_trajectories.pop(future, None)
                resource_metadata.pop(future, None)
                raw_identity = value.get("hpo_worker_identity_path")
                if raw_identity is not None:
                    Path(str(raw_identity)).unlink(missing_ok=True)

        if policy.early_stopping and pending:
            _request_early_stops(
                tuple(value for value, _slot, _pool in pending.values()),
                metric=objective_metric,
                mode=objective_mode,
                min_step=policy.early_stopping_min_step,
                confirmations=policy.early_stopping_confirmations,
                probability_threshold=policy.early_stopping_probability_threshold,
                margin=policy.early_stopping_equivalence_margin,
                historical_results=historical_results,
                objective=objective,
            )
            _cancel_queued_pruned_candidates(
                queued,
                tuple(value for value, _slot, _pool in pending.values()),
                telemetry=telemetry,
                on_cancel=on_queued_cancel,
            )
        if telemetry is not None:
            telemetry.refresh()

        now = time.monotonic()
        if now >= next_visibility_probe:
            observed_grant = _current_gpu_grant(visible_gpus)
            next_visibility_probe = now + _GPU_ADMISSION_POLL_SECONDS
            if observed_grant is not None:
                visibility_probe_available = True
                current_slots = {
                    index for index, token in enumerate(visible_gpus) if token in observed_grant
                }
                revoked_slots = granted_slots - current_slots
                restored_slots = current_slots - granted_slots
                # Recheck every still-running worker on a denied slot, rather than only on the
                # transition.  Its identity record may appear just after the first probe.
                for _future, (value, slot, _pool) in tuple(pending.items()):
                    if slot in current_slots:
                        continue
                    value["hpo_allocation_revoked"] = True
                    _terminate_revoked_gpu_worker(value)
                if revoked_slots:
                    resource_store.record_event(
                        "GPU_ALLOCATION_SHRUNK",
                        {
                            "requested_gpus": resources.gpu_count,
                            "initial_tokens": list(visible_gpus),
                            "previous_granted_tokens": [
                                visible_gpus[index] for index in sorted(granted_slots)
                            ],
                            "currently_granted_tokens": [
                                visible_gpus[index] for index in sorted(current_slots)
                            ],
                            "revoked_tokens": [
                                visible_gpus[index] for index in sorted(revoked_slots)
                            ],
                            "visibility_command": list(_configured_gpu_visibility_command() or ()),
                            "reason": (
                                "authoritative ownership probe no longer reported these "
                                "initially granted tokens"
                            ),
                        },
                    )
                    print(
                        f"[hpo] GPU_ALLOCATION_SHRUNK {len(granted_slots)} -> "
                        f"{len(current_slots)}; revoked token(s) "
                        + ", ".join(visible_gpus[index] for index in sorted(revoked_slots))
                        + ". The authoritative visibility command stopped reporting those "
                        "initially allocated tokens. Their Runs will resume from durable "
                        "checkpoints; unaffected GPUs continue normally.",
                        flush=True,
                    )
                if restored_slots:
                    resource_store.record_event(
                        "GPU_ALLOCATION_EXPANDED",
                        {
                            "requested_gpus": resources.gpu_count,
                            "initial_tokens": list(visible_gpus),
                            "previous_granted_tokens": [
                                visible_gpus[index] for index in sorted(granted_slots)
                            ],
                            "currently_granted_tokens": [
                                visible_gpus[index] for index in sorted(current_slots)
                            ],
                            "restored_tokens": [
                                visible_gpus[index] for index in sorted(restored_slots)
                            ],
                            "visibility_command": list(_configured_gpu_visibility_command() or ()),
                        },
                    )
                    print(
                        "[hpo] site GPU grant expanded; token(s) "
                        + ", ".join(visible_gpus[index] for index in sorted(restored_slots))
                        + " are eligible for admission again.",
                        flush=True,
                    )
                granted_slots = current_slots
            elif visibility_probe_required:
                # Losing the ownership probe is not proof that an existing token was revoked, so
                # healthy workers keep running.  It is also not permission to launch new work.
                visibility_probe_available = False
        if not queued and not pending:
            continue
        if now < next_resource_sample:
            if queued and not pending:
                time.sleep(min(_GPU_ADMISSION_POLL_SECONDS, next_resource_sample - now))
            continue
        try:
            memory, observed_slots = _refresh_gpu_memory_inventory(resources.gpu_count, memory)
        except RuntimeError as error:
            # Observation is not execution.  A transient NVML/driver/CUDA probe failure must
            # never tear down healthy Runs that are already using the allocation.
            consecutive_probe_failures += 1
            next_resource_sample = now + _GPU_RESOURCE_SAMPLE_SECONDS
            if now >= next_wait_log:
                print(
                    "[hpo] GPU admission probe unavailable; no new Run will start "
                    f"until observation recovers ({consecutive_probe_failures}/"
                    f"{_GPU_PROBE_FAILURE_LIMIT}): {error}",
                    flush=True,
                )
                next_wait_log = now + _GPU_WAIT_LOG_SECONDS
            if telemetry is not None:
                telemetry.admission_state(
                    {
                        "status": "probe-unavailable",
                        "safe_to_launch": False,
                        "consecutive_failures": consecutive_probe_failures,
                        "reason": str(error),
                        "active_runs": len(pending),
                        "queued_runs": len(queued),
                    }
                )
            if not pending and consecutive_probe_failures >= _GPU_PROBE_FAILURE_LIMIT:
                raise RuntimeError(
                    "CUDA GPU admission remained unavailable for "
                    f"{consecutive_probe_failures} consecutive probes while Runs were waiting. "
                    f"Last cause: {error}"
                ) from error
            time.sleep(_GPU_ADMISSION_POLL_SECONDS)
            continue
        else:
            next_resource_sample = now + _GPU_RESOURCE_SAMPLE_SECONDS
            if consecutive_probe_failures:
                print(
                    "[hpo] GPU admission probe recovered; queued Runs may start again.",
                    flush=True,
                )
            consecutive_probe_failures = 0

        live_evidence = (
            _update_active_resource_commitments(
                memory,
                pending={
                    future: item for future, item in pending.items() if item[1] in observed_slots
                },
                commitments=active_commitments,
                trajectories=resource_trajectories,
                metadata=resource_metadata,
                model=resource_model,
                now=now,
            )
            or ()
        )
        _persist_host_resource_snapshot(
            resource_root / "host-current.json" if resource_root is not None else None,
            resources=resources,
            pending=pending,
            metadata=resource_metadata,
            now=now,
        )
        resource_store.persist_active(live_evidence)
        active_sampling = any(
            value.resource_state in {"STARTING", "RAMPING"}
            or any(
                item.admission_mode == "EXPLORATORY_ADMISSION"
                and item.candidate_key == value.candidate_key
                for item in active_commitments.values()
            )
            for value in live_evidence
        )
        next_resource_sample = now + _GPU_RESOURCE_SAMPLE_SECONDS * (
            1.0 if active_sampling else 4.0
        )
        resource_model = ResourceDemandModel(
            resource_store.load(),
            active_evidence=live_evidence,
            placement_failures=resource_store.load_placement_failures(),
            parameter_schema=policy.parameter_space,
        )
        for resource_details in resource_metadata.values():
            if resource_details.pop("resource_plateau_event", False):
                resource_store.record_event(
                    "RESOURCE_PLATEAU",
                    {
                        "candidate": resource_details.get("candidate_key"),
                        "hardware": resource_details.get("hardware"),
                        "resource_state": resource_details.get("resource_state"),
                    },
                )
            if resource_details.pop("resource_packing_promoted", False):
                resource_store.record_event(
                    "RESOURCE_PROMOTE_PACKING",
                    {
                        "candidate": resource_details.get("candidate_key"),
                        "hardware": resource_details.get("hardware"),
                        "resource_state": resource_details.get("resource_state"),
                        "measurement_provenance": resource_details.get("measurement_provenance"),
                    },
                )

        devices = _resource_device_states(
            memory,
            active_commitments=active_commitments,
            pending=pending,
            visible_gpus=visible_gpus,
            run_limits=run_limits,
            hardware_labels=hardware_labels,
            external_activity=_gpu_compute_activity(visible_gpus),
        )
        devices = tuple(
            replace(
                device,
                observation_quality=(
                    "measured" if device.index in observed_slots else "unavailable"
                ),
            )
            for device in devices
        )
        admission_slots = (
            granted_slots.intersection(observed_slots) if visibility_probe_available else set()
        )
        # HPO planning used to refill only after a terminal Run event.  A narrow initial
        # frontier could therefore be fully admitted while another GPU stayed idle for hours;
        # the scientifically deferred actions were not the dispatcher's actual queue.  Resource
        # readiness is itself an event: ask once for a bounded frontier whenever useful physical
        # capacity exists and no dispatchable action remains.  The existing planner still decides
        # whether a second lane is safe/exploratory, so this does not bypass memory policy.
        frontier_state = _resource_frontier_state(
            tuple(queued),
            tuple(item for item, _slot, _pool in pending.values()),
        )
        frontier_room = _resource_frontier_room(
            tuple(queued),
            tuple(item for item, _slot, _pool in pending.values()),
            parallelism=parallelism,
        )
        if (
            not queued
            and on_resource_blocked is not None
            and frontier_state not in frontier_request_states
            and frontier_room > 0
            and len(pending) < parallelism
            and any(
                active[index] < run_limits[index]
                and (required <= 0 or memory[index][0] >= required)
                for index in sorted(admission_slots)
            )
        ):
            frontier_request_states.add(frontier_state)
            alternatives = tuple(
                on_resource_blocked(
                    (),
                    tuple(item for item, _slot, _pool in pending.values()),
                )
            )
            known = {_resource_frontier_identity(value) for value in queued}
            added = 0
            for alternative in alternatives:
                if added >= frontier_room:
                    break
                key = _resource_frontier_identity(alternative)
                if key not in known and key not in frontier_identities:
                    alternative["hpo_resource_frontier_extension"] = True
                    queued.append(alternative)
                    known.add(key)
                    frontier_identities.add(key)
                    added += 1
            if not added:
                resource_store.record_event(
                    "RESOURCE_FRONTIER_NO_NEW_ALTERNATIVE",
                    {
                        "reason": "scientific policy returned no unseen action for idle capacity",
                        "active_runs": len(pending),
                        "queued_runs": len(queued),
                    },
                )
        if not queued:
            resource_store.persist_ledger(devices)
            if telemetry is not None:
                telemetry.admission_state(
                    _resource_admission_diagnostics(
                        devices,
                        admitted=(),
                        blocked=(),
                        pending=0,
                        max_parallel=policy.max_parallel,
                        configured_runs_per_gpu=policy.runs_per_gpu,
                        user_minimum_bytes=required,
                        exploration_evaluations=(),
                        granted_slots=granted_slots,
                        allocation_probe_available=visibility_probe_available,
                        requested_gpu_count=resources.gpu_count,
                    )
                )
            continue
        actions = _resource_actions(
            tuple(queued),
            model=resource_model,
            devices=devices,
            user_minimum_bytes=required,
            code_fingerprint=code_fingerprint,
            environment_fingerprint=environment_fingerprint,
        )
        planner.update_model(resource_model)
        admitted, blocked = planner.place(
            actions,
            tuple(value for value in devices if value.index in admission_slots),
            max_launches=max(0, parallelism - len(pending)),
            now=now,
        )
        resource_store.record_exploration_evaluations(planner.last_exploration_evaluations)
        resource_store.persist_wait_regret(wait_regret)
        for evaluation in planner.last_exploration_evaluations:
            if evaluation.plan != "CHECKPOINT_THEN_EXPLORE":
                continue
            selected_device = next(
                (device for device in devices if device.index == evaluation.gpu), None
            )
            if selected_device is None:
                continue
            for commitment in selected_device.active:
                raw_request = commitment.checkpoint_request_path
                if raw_request is None:
                    continue
                request = Path(raw_request)
                if request.exists():
                    continue
                atomic_json(
                    request,
                    {
                        "reason": "resource-exploration-rollback-reduction",
                        "candidate": evaluation.candidate,
                        "gpu": evaluation.gpu,
                        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                resource_store.record_event("RESOURCE_CHECKPOINT_REQUESTED", evaluation.to_dict())
        frontier_state = _resource_frontier_state(
            tuple(queued),
            tuple(item for item, _slot, _pool in pending.values()),
        )
        frontier_room = _resource_frontier_room(
            tuple(queued),
            tuple(item for item, _slot, _pool in pending.values()),
            parallelism=parallelism,
        )
        if (
            not admitted
            and queued
            and on_resource_blocked is not None
            and frontier_state not in frontier_request_states
            and frontier_room > 0
        ):
            frontier_request_states.add(frontier_state)
            alternatives = tuple(
                on_resource_blocked(
                    tuple(queued),
                    tuple(item for item, _slot, _pool in pending.values()),
                )
            )
            known = {_resource_frontier_identity(value) for value in queued}
            added = 0
            for alternative in alternatives:
                if added >= frontier_room:
                    break
                key = _resource_frontier_identity(alternative)
                if key in known or key in frontier_identities:
                    continue
                alternative["hpo_resource_frontier_extension"] = True
                queued.append(alternative)
                known.add(key)
                frontier_identities.add(key)
                added += 1
            if added:
                print(
                    f"[hpo] expanded the scientific frontier with {added} additional "
                    "resource alternatives; placement will choose the highest-value safe action",
                    flush=True,
                )
                continue
            resource_store.record_event(
                "RESOURCE_FRONTIER_NO_NEW_ALTERNATIVE",
                {
                    "reason": "scientific policy returned no unseen resource alternative",
                    "active_runs": len(pending),
                    "queued_runs": len(queued),
                },
            )
        resource_store.record_decisions((*admitted, *blocked))
        resource_store.record_trace(
            elapsed_seconds=max(0.0, now - scheduling_started),
            devices=devices,
            actions=actions,
            decisions=(*admitted, *blocked),
            exploration_evaluations=planner.last_exploration_evaluations,
        )
        resource_store.persist_ledger(devices)
        by_candidate = {action.key: action for action in actions}
        slots = tuple(
            int(decision.target_gpu)
            for decision in admitted
            if decision.target_gpu is not None
            and int(decision.target_gpu) in admission_slots
            and now - last_launch[int(decision.target_gpu)] >= _GPU_LAUNCH_STAGGER_SECONDS
        )
        if telemetry is not None:
            telemetry.admission_state(
                _resource_admission_diagnostics(
                    devices,
                    admitted=admitted,
                    blocked=blocked,
                    pending=len(queued),
                    max_parallel=policy.max_parallel,
                    configured_runs_per_gpu=policy.runs_per_gpu,
                    user_minimum_bytes=required,
                    exploration_evaluations=planner.last_exploration_evaluations,
                    granted_slots=granted_slots,
                    allocation_probe_available=visibility_probe_available,
                    requested_gpu_count=resources.gpu_count,
                )
            )
        launched = False
        launch_waits: list[dict[str, Any]] = []
        for slot in slots:
            if not queued or len(pending) >= parallelism:
                break
            if now - last_launch[slot] < _GPU_LAUNCH_STAGGER_SECONDS:
                continue
            selected_decision = next(
                (
                    value
                    for value in admitted
                    if value.target_gpu == slot
                    and any(
                        action.key == value.candidate_key
                        for action in actions
                        if any(action.specification is item for item in queued)
                    )
                ),
                None,
            )
            if selected_decision is None:
                continue
            action = by_candidate[selected_decision.candidate_key]
            value = next(item for item in queued if item is action.specification)
            value = _apply_host_resource_lease(
                value,
                resources,
                active_runs=len(pending) + 1,
                parallelism=parallelism,
            )
            value["hpo_dispatched_monotonic"] = time.monotonic()
            value["gpu_slot"] = visible_gpus[slot]
            value["gpu_index"] = slot
            value["resource_controller_pid"] = os.getpid()
            value["resource_admission_mode"] = selected_decision.admission_mode
            value["resource_experiment_signature"] = selected_decision.exploration_signature
            started_run = _launch_gpu_run(
                value,
                token=visible_gpus[slot],
                slot=slot,
                resources=resources,
                action=action,
                device=devices[slot],
                model=resource_model,
                planner=planner,
                decision=selected_decision,
                devices=tuple(device for device in devices if device.index in admission_slots),
            )
            if started_run is None:
                # Another Study is checking/starting on this physical GPU, or its fresh
                # headroom no longer fits. Preserve the exact queued identity for the next poll.
                reason = value.get("resource_launch_block")
                launch_waits.append(
                    {
                        "candidate": action.key,
                        "trial": value.get("trial_index"),
                        "gpu": slot,
                        "reason": reason or "fresh-launch-check-did-not-admit",
                        "reservations": value.get("resource_launch_reservations", ()),
                    }
                )
                block_key = (action.key, slot)
                if isinstance(reason, str) and launch_blocks.get(block_key) != reason:
                    resource_store.record_event(
                        "RESOURCE_LAUNCH_WAIT",
                        {"reason": reason, "gpu": slot, "candidate": action.key},
                    )
                    launch_blocks[block_key] = reason
                continue
            launch_blocks.pop((action.key, slot), None)
            future, pool = started_run
            queued.remove(next(item for item in queued if item is action.specification))
            executors.append(pool)
            pending[future] = (value, slot, pool)
            selected_device = devices[slot]
            prediction = action.prediction_for(selected_device)
            identities = value.get("resource_device_identities", {})
            selected_identity = identities.get(slot) if isinstance(identities, Mapping) else None
            if isinstance(selected_identity, Sequence) and len(selected_identity) == 2:
                value["resource_candidate_key"] = str(selected_identity[0])
                value["resource_compatibility_key"] = str(selected_identity[1])
            effective_duration = resource_model.adjusted_duration(
                str(value.get("resource_compatibility_key", "")),
                prediction.predicted_duration_seconds,
                len(selected_device.active) + 1,
            )
            active_commitments[future] = ActiveResourceCommitment(
                action.key,
                prediction.commitment_bytes,
                future_peak_samples=prediction.samples,
                remaining_seconds=effective_duration,
                admission_mode=selected_decision.admission_mode,
                exploration_signature=selected_decision.exploration_signature,
                trial=_optional_int(value.get("trial_index")),
                seed=_optional_int(value.get("seed")),
                future_peak_weights=prediction.sample_weights,
            )
            resource_metadata[future] = {
                "candidate_key": value["resource_candidate_key"],
                "compatibility_key": value["resource_compatibility_key"],
                "hardware": devices[slot].hardware,
                "total_bytes": devices[slot].total_bytes,
                "headroom_bytes": devices[slot].predicted_headroom_bytes,
                "physical_free_bytes": devices[slot].free_bytes,
                "external_bytes": devices[slot].external_bytes,
                "co_runners": len(devices[slot].active),
                "max_co_runners": len(devices[slot].active),
                "prediction": prediction.to_dict(),
                "predicted_effective_duration_seconds": effective_duration,
                "code_fingerprint": code_fingerprint,
                "environment_fingerprint": environment_fingerprint,
                "trajectory": resource_trajectories.setdefault(future, BoundedResourceTrajectory()),
                "admission_mode": selected_decision.admission_mode,
                "exploration_signature": selected_decision.exploration_signature,
                "predicted_fit_probability": selected_decision.fit_probability,
                "resident_candidates": tuple(
                    sorted(item.candidate_key for item in selected_device.active)
                ),
            }
            if selected_decision.admission_mode == "EXPLORATORY_ADMISSION":
                resource_store.record_event("RESOURCE_EXPLORE", selected_decision.to_dict())
                print(
                    f"[hpo] RESOURCE_EXPLORE trial={value['trial_index']} "
                    f"seed={value.get('seed')} GPU={visible_gpus[slot]} "
                    f"P(fit)={selected_decision.fit_probability:.2f} "
                    f"rollback={selected_decision.rollback_cost_seconds:.1f}s "
                    f"resource_voi={selected_decision.resource_information_value:.3f}; "
                    f"reason={selected_decision.reason}",
                    flush=True,
                )
            active[slot] += 1
            last_launch[slot] = now
            free, _total = memory[slot]
            memory_state = (
                f"free={_memory_text(free)} commitment={_memory_text(prediction.commitment_bytes)} "
            )
            print(
                f"[hpo] admitted trial={value['trial_index']} seed={value.get('seed')} "
                f"on GPU {visible_gpus[slot]}: {memory_state}"
                f"P(fit)={selected_decision.fit_probability:.2f} "
                f"mode={selected_decision.admission_mode} "
                f"active={active[slot]}/{run_limits[slot]}",
                flush=True,
            )
            launched = True

        if telemetry is not None and launch_waits:
            telemetry.admission_state(
                _resource_admission_diagnostics(
                    devices,
                    admitted=admitted,
                    blocked=blocked,
                    pending=len(queued),
                    max_parallel=policy.max_parallel,
                    configured_runs_per_gpu=policy.runs_per_gpu,
                    user_minimum_bytes=required,
                    exploration_evaluations=planner.last_exploration_evaluations,
                    granted_slots=granted_slots,
                    allocation_probe_available=visibility_probe_available,
                    requested_gpu_count=resources.gpu_count,
                    launch_waits=launch_waits,
                )
            )

        _rebalance_host_cpu_leases(
            [value for value, _slot, _pool in pending.values()], resources, parallelism
        )

        if queued and not launched and now >= next_wait_log:
            states = ", ".join(
                f"GPU {device.token} physical_free={_memory_text(device.free_bytes)} "
                f"LF_current={_memory_text(sum(item.current_bytes for item in device.active))} "
                f"safe_headroom={_memory_text(device.predicted_headroom_bytes)} "
                f"provisional_headroom={_memory_text(device.provisional_headroom_bytes)} "
                f"active={len(device.active)}/{device.run_cap} "
                f"unmaterialized={sum(item.running_peak_bytes == 0 for item in device.active)} "
                "states="
                f"{'+'.join(item.resource_state.lower() for item in device.active) or 'idle'}"
                for device in devices
            )
            leading = blocked[0] if blocked else None
            cause = f"; leading blocked trial={leading.trial}: {leading.reason}" if leading else ""
            if launch_waits:
                cause = (
                    f"; launch blocked trial={launch_waits[0]['trial']}: "
                    f"{launch_waits[0]['reason']}"
                )
            exploration = next(
                (
                    value
                    for value in planner.last_exploration_evaluations
                    if value.candidate == (leading.candidate_key if leading else None)
                ),
                planner.last_exploration_evaluations[0]
                if planner.last_exploration_evaluations
                else None,
            )
            why_wait = (
                "; exploration="
                f"GPU {exploration.gpu} P(fit)={exploration.fit_probability:.2f} "
                f"peak_hazard={exploration.peak_hazard:.2f} "
                f"rollback={exploration.rollback_seconds:.1f}s "
                f"wait_regret={exploration.wait_regret:.3f} "
                f"decision={exploration.plan} reason={exploration.rejection_reason}"
                if exploration is not None
                else ""
            )
            print(
                f"[hpo] waiting for resource-aware admission: {len(queued)} Run(s) pending; "
                f"{states}{cause}{why_wait}",
                flush=True,
            )
            next_wait_log = now + _GPU_WAIT_LOG_SECONDS
        if (
            queued
            and not pending
            and not launched
            and actions
            and all(_resource_action_is_device_infeasible(action, devices) for action in actions)
        ):
            details = "; ".join(
                f"trial={action.specification.get('trial_index')} "
                f"lower_bound={_memory_text(action.prediction.known_lower_bound_bytes)}"
                for action in actions[:8]
            )
            totals = ", ".join(
                f"GPU {device.token}={_memory_text(device.total_bytes)}" for device in devices
            )
            reason = (
                "RESOURCE_INFEASIBLE_ON_DEVICE_TYPE: every pending scientific action has a "
                "known resource lower bound above every allocated GPU's physical capacity. "
                "LambdaForge stopped instead of waiting or retrying forever. "
                f"Allocated devices: {totals}. Pending evidence: {details}."
            )
            replacements = (
                tuple(on_resource_infeasible(tuple(queued), reason))
                if on_resource_infeasible is not None
                else ()
            )
            if replacements:
                queued.clear()
                queued.extend(replacements)
                continue
            raise RuntimeError(reason)
        if queued and not pending and not launched:
            time.sleep(_GPU_ADMISSION_POLL_SECONDS)

    # A terminal controller owns no live commitments.  Persist that fact explicitly so a later
    # inspection/resume cannot mistake the last pre-completion snapshot for active work.  Durable
    # observations and OOM lower bounds remain in their append-only history.
    terminal_devices = _resource_device_states(
        memory,
        active_commitments={},
        pending={},
        visible_gpus=visible_gpus,
        run_limits=run_limits,
        hardware_labels=hardware_labels,
    )
    resource_store.persist_ledger(terminal_devices)
    resource_store.persist_active(())


def _resource_action_is_device_infeasible(
    action: CandidateResourceAction,
    devices: Sequence[GPUResourceState],
) -> bool:
    """Return true only for a deterministic device-type impossibility, never pressure."""
    return bool(devices) and all(
        action.prediction_for(device).known_lower_bound_bytes > device.total_bytes
        for device in devices
    )


def _launch_gpu_run(
    value: dict[str, Any],
    *,
    token: str,
    slot: int,
    resources: ResourceRequest,
    action: CandidateResourceAction,
    device: GPUResourceState,
    model: ResourceDemandModel,
    planner: GPUPlacementPlanner | None = None,
    decision: AdmissionDecision | None = None,
    devices: Sequence[GPUResourceState] = (),
) -> tuple[Any, ProcessPoolExecutor] | None:
    """Start one fresh worker, coordinating shared-host admission across Studies."""
    value.pop("resource_launch_block", None)
    value.pop("resource_launch_reservations", None)
    raw_root = os.environ.get("LAMBDAFORGE_GPU_ADMISSION_ROOT")
    peer_startup_bytes = 0

    def capacity_check(extra: int) -> bool:
        nonlocal peer_startup_bytes
        peer_startup_bytes = extra
        return True  # The same native planner performs the fresh recheck inside launch().

    def launch() -> tuple[Any, ProcessPoolExecutor] | None:
        from lambdaforge.runtime.HostObservation import observe_host, process_tree_memory

        try:
            host = observe_host()
            run_resources = value.get("definition", {}).get("resources", {})
            required_ram = int(run_resources.get("ram_bytes", 0) or 0)
            available_ram = host["effective_available_bytes"]
            if available_ram is None or available_ram <= 0 or required_ram > available_ram:
                value["resource_launch_block"] = "host_ram_pressure_or_unavailable"
                return None
            if resources.ram_bytes:
                import psutil

                own_memory = process_tree_memory(os.getpid(), psutil.Process().create_time())
                resident = own_memory.get("pss_bytes")
                if resident is None:
                    # RSS is an explicitly conservative upper bound here, not unique RAM or
                    # a number to subtract from physical availability for another Job.
                    resident = own_memory.get("rss_bytes")
                native_lease = value.get("host_resource_lease")
                if (
                    resident is not None
                    and isinstance(native_lease, Mapping)
                    and native_lease.get("policy_version") == "elastic-host-lease-v1"
                    and native_lease.get("aggregate")
                    == {
                        "cpu": resources.cpu_cores,
                        "ram_bytes": resources.ram_bytes,
                        "storage_bytes": resources.storage_bytes,
                    }
                ):
                    # Derive and validate against the same fresh whole-tree observation.
                    # Only the native elastic share can shrink; an explicit independent
                    # per-Run RAM requirement must still fail closed below.
                    lease = HostResourceLease.allocate(
                        resources,
                        active_runs=int(native_lease["active_runs_at_dispatch"]),
                        hard_concurrency_ceiling=int(native_lease["hard_concurrency_ceiling"]),
                        controller_memory_bytes=int(native_lease["controller_memory_bytes"]),
                        resident_memory_bytes=resident,
                    )
                    required_ram = min(required_ram, lease.ram_commitment_bytes)
                    lease = replace(lease, ram_commitment_bytes=required_ram)
                    value["definition"] = {
                        **value["definition"],
                        "resources": {**run_resources, "ram_bytes": required_ram},
                    }
                    value["host_resource_lease"] = {**native_lease, **lease.to_dict()}
                if (
                    resident is None
                    or resident >= resources.ram_bytes
                    or required_ram <= 0
                    or resident + required_ram > resources.ram_bytes
                ):
                    value["resource_launch_block"] = "study_ram_allocation_headroom_or_unknown"
                    return None
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            value["resource_launch_block"] = "host_memory_observation_unavailable"
            return None
        if raw_root:
            try:
                from lambdaforge.runtime.GPUObservation import GPUObservationCache

                sample = GPUObservationCache().read(admission=True)
                row = _gpu_observation_slot(sample, resources.gpu_count, slot)
                if sample.get("quality") != "measured" or row.get("quality") != "measured":
                    raise RuntimeError("GPU memory observation unavailable.")
                free, total = int(row["free_bytes"]), int(row["total_bytes"])
            except RuntimeError:
                value["resource_launch_block"] = "gpu_observation_unavailable"
                return None  # Observation failure is not permission to start a Run.
            fresh = replace(
                device,
                free_bytes=free,
                total_bytes=total,
                peer_startup_bytes=peer_startup_bytes,
                external_bytes=max(
                    0, total - free - sum(item.current_bytes for item in device.active)
                ),
            )
            if planner is not None and decision is not None:
                allowed, reason = planner.recheck_launch(action, fresh, decision, devices=devices)
            else:
                # Standalone helper callers have no authorization for an exploratory step.
                admitted, blocked = GPUPlacementPlanner(model).place(
                    (action,), (fresh,), max_launches=1, now=time.monotonic()
                )
                allowed = bool(admitted) and admitted[0].admission_mode != "EXPLORATORY_ADMISSION"
                reason = (
                    "missing-native-exploration-approval"
                    if admitted and not allowed
                    else blocked[0].reason
                    if blocked
                    else "fresh-device-placement-unavailable"
                )
            if not allowed:
                value["resource_launch_block"] = reason
                return None
        pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_gpu_worker,
            initargs=(token, str(value.get("hpo_worker_identity_path", "")), os.getpid()),
        )
        try:
            return pool.submit(_execute_run, value), pool
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise

    stable_token = token
    observed_pids = {}
    if raw_root:
        from lambdaforge.runtime.GPUObservation import GPUObservationCache

        try:
            snapshot = GPUObservationCache().read(admission=True)
            row = _gpu_observation_slot(snapshot, resources.gpu_count, slot)
            stable_token = str(row["uuid"])
            observed_pids = {
                item["pid"]: item["used_bytes"]
                for item in row.get("processes", ())
                if item.get("used_bytes") is not None
            }
        except (OSError, RuntimeError, ValueError, KeyError):
            return None
    if not raw_root:
        return launch()
    try:
        from lambdaforge.runtime.ResourceSafetyPolicy import ResourceSafetyPolicy

        operational = ResourceSafetyPolicy.inherited()
        learned_startup = action.prediction_for(device).predicted_time_to_envelope_seconds
        startup_window = operational.startup_seconds
        if (
            isinstance(learned_startup, (int, float))
            and math.isfinite(learned_startup)
            and learned_startup > 0
        ):
            startup_window = min(3600.0, max(startup_window, learned_startup))

        def coordination_wait(reason: str) -> None:
            value["resource_launch_block"] = reason

        def coordination_blockers(rows: list[dict[str, Any]]) -> None:
            value["resource_launch_reservations"] = rows

        return shared_gpu_launch(
            Path(raw_root),
            stable_token,
            launch,
            stagger_seconds=_GPU_LAUNCH_STAGGER_SECONDS,
            startup_bytes=action.prediction_for(device).commitment_bytes,
            metadata={
                "job_state_path": str(
                    Path(os.environ["LAMBDAFORGE_JOB_RESULT_PATH"]).with_name("state.json")
                )
                if os.environ.get("LAMBDAFORGE_JOB_RESULT_PATH")
                else None,
                "job": os.environ.get("LAMBDAFORGE_JOB_ID"),
                "study": value.get("execution_id"),
                "run": value.get("run_id"),
                "attempt": value.get("attempt_number"),
                "priority": operational.priority,
                "expected_seconds": action.prediction_for(device).predicted_duration_seconds,
                "startup_window_source": "compatible-time-to-envelope"
                if startup_window > operational.startup_seconds
                else "operational-default",
                "worker_identity_path": str(value["hpo_worker_identity_path"])
                if value.get("hpo_worker_identity_path") is not None
                else None,
            },
            observed_pid_bytes=observed_pids,
            capacity_check=capacity_check,
            startup_seconds=startup_window,
            fairness_wait_seconds=operational.fairness_wait_seconds,
            waiter_ttl_seconds=operational.waiter_ttl_seconds,
            physical_free_bytes=int(row["free_bytes"])
            if row.get("quality") == "measured"
            else None,
            on_wait=coordination_wait,
            on_blockers=coordination_blockers,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        # A damaged/contended operational ledger cannot authorize a launch or kill healthy
        # siblings. The controller exposes a deduplicated wait event and collects Futures.
        value["resource_launch_block"] = f"shared_admission_unavailable:{type(error).__name__}"
        return None


_GPU_BOUND_IDENTITIES: dict[tuple[int, str | None, int], tuple[str, ...]] = {}


def _gpu_observation_slot(snapshot: Mapping[str, Any], count: int, slot: int) -> Mapping[str, Any]:
    """A failed sibling must not break this device's pinned original grant resolution."""
    from lambdaforge.runtime.GPUDeviceIdentity import visible_devices

    key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), count)
    bound = _GPU_BOUND_IDENTITIES.get(key)
    if bound is None:
        rows = visible_devices(snapshot["devices"], count)
        _GPU_BOUND_IDENTITIES[key] = tuple(str(row["uuid"]) for row in rows)
        return rows[slot]
    matches = [row for row in snapshot.get("devices", ()) if row.get("uuid") == bound[slot]]
    if len(matches) != 1:
        raise RuntimeError("Pinned granted GPU disappeared; no remapping is permitted.")
    return matches[0]


def _refresh_gpu_memory_inventory(
    gpu_count: int, previous: Sequence[tuple[int, int]]
) -> tuple[tuple[tuple[int, int], ...], set[int]]:
    """Retain labelled last-known capacity for failed slots, never admit using their numbers."""
    try:
        return _gpu_memory_inventory(gpu_count), set(range(gpu_count))
    except RuntimeError as original:
        from lambdaforge.runtime.GPUObservation import GPUObservationCache

        key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_count)
        if key not in _GPU_BOUND_IDENTITIES or len(previous) != gpu_count:
            raise
        sample = GPUObservationCache().read(admission=True)
        if sample.get("quality") != "measured":
            raise original
        values, observed = list(previous), set()
        for slot in range(gpu_count):
            try:
                row = _gpu_observation_slot(sample, gpu_count, slot)
                if row.get("quality") == "measured":
                    values[slot] = (int(row["free_bytes"]), int(row["total_bytes"]))
                    observed.add(slot)
            except RuntimeError:
                continue
        if not observed:
            raise original
        return tuple(values), observed


def _gpu_memory_inventory(gpu_count: int) -> tuple[tuple[int, int], ...]:
    """Read fresh shared NVML memory, never import Torch or allocate compute contexts."""
    if gpu_count <= 0:
        return ()
    from lambdaforge.runtime.GPUDeviceIdentity import visible_devices
    from lambdaforge.runtime.GPUObservation import GPUObservationCache

    try:
        snapshot = GPUObservationCache().read(admission=True)
        if snapshot.get("quality") != "measured":
            raise RuntimeError(str(snapshot.get("error", "GPU observation unavailable/backoff")))
        key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_count)
        devices = (
            tuple(_gpu_observation_slot(snapshot, gpu_count, slot) for slot in range(gpu_count))
            if key in _GPU_BOUND_IDENTITIES
            else visible_devices(snapshot["devices"], gpu_count)
        )
        if any(row.get("quality") != "measured" for row in devices):
            raise RuntimeError("A granted GPU has unavailable memory evidence.")
        _GPU_BOUND_IDENTITIES[(os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_count)] = (
            tuple(str(row["uuid"]) for row in devices)
        )
        return tuple((int(row["free_bytes"]), int(row["total_bytes"])) for row in devices)
    except Exception as error:
        raise RuntimeError(
            "GPU admission could not read fresh granted-device memory safely: "
            f"{type(error).__name__}: {error}"
        ) from error


def _gpu_hardware_labels(
    gpu_count: int,
    memory: Sequence[tuple[int, int]],
) -> tuple[str, ...]:
    """Read stable model labels once, retaining capacity-only compatibility as a safe fallback."""
    fallback = tuple(f"unknown-vram-{total}" for _free, total in memory)
    try:
        from lambdaforge.runtime.GPUDeviceIdentity import visible_devices
        from lambdaforge.runtime.GPUObservation import GPUObservationCache

        snapshot = GPUObservationCache().read()
        devices = visible_devices(snapshot["devices"], gpu_count)
        return tuple(
            f"{str(row['name']).strip() or 'unknown'}|vram-{memory[index][1]}"
            for index, row in enumerate(devices)
        )
    except Exception:
        # Model names improve transfer precision but are not admission authority.  The already
        # verified physical capacity remains a conservative compatibility class.
        return fallback


def _initial_gpu_memory_inventory(gpu_count: int) -> tuple[tuple[int, int], ...]:
    """Require a safe baseline, tolerating a short transient CUDA observation failure."""
    last_error: RuntimeError | None = None
    for attempt in range(1, 4):
        try:
            return _gpu_memory_inventory(gpu_count)
        except RuntimeError as error:
            last_error = error
            if attempt < 3:
                time.sleep(_GPU_ADMISSION_POLL_SECONDS)
    assert last_error is not None
    raise RuntimeError(
        "CUDA GPU admission could not establish a safe initial memory baseline after "
        f"3 probes. Last cause: {last_error}"
    ) from last_error


def _validate_gpu_memory_capacity(memory: Sequence[tuple[int, int]], required_bytes: int) -> None:
    """Reject only a bound that cannot ever fit any allocated physical device."""
    if required_bytes <= 0:
        return
    if not memory or all(required_bytes > total for _free, total in memory):
        totals = ", ".join(_memory_text(total) for _free, total in memory) or "none"
        raise ValueError(
            f"resources.gpu_memory={_memory_text(required_bytes)} exceeds total memory on every "
            f"allocated GPU ({totals}); no Run can ever be admitted."
        )


def _admissible_gpu_slots(
    memory: Sequence[tuple[int, int]],
    *,
    active: Sequence[int],
    last_launch: Sequence[float],
    required_bytes: int,
    runs_per_gpu: int | Sequence[int],
    now: float,
    launch_stagger_seconds: float,
    usable: Sequence[int],
) -> tuple[int, ...]:
    """Return devices that can accept one Run now, least-loaded and longest-idle first."""
    candidates = (
        index
        for index in usable
        if active[index] < _gpu_run_limit(runs_per_gpu, index)
        and now - last_launch[index] >= launch_stagger_seconds
        and (required_bytes <= 0 or memory[index][0] >= required_bytes)
    )
    # Stable index order used to starve a higher-index GPU whenever only one global slot became
    # free.  Prefer lower load, then the device that has waited longest, with index only as the
    # deterministic final tie-breaker.
    return tuple(sorted(candidates, key=lambda index: (active[index], last_launch[index], index)))


def _gpu_admission_diagnostics(
    memory: Sequence[tuple[int, int]],
    *,
    active: Sequence[int],
    required_bytes: int,
    runs_per_gpu: int | Sequence[int],
    configured_runs_per_gpu: int | None = None,
    max_parallel: int | None,
    pending: int,
    visible_gpus: Sequence[str],
    usable: Sequence[int],
    admissible: Sequence[int],
) -> dict[str, Any]:
    """Describe why queued Runs can or cannot consume each allocated GPU."""
    allowed = set(usable)
    ready = set(admissible)
    configured_limit = configured_runs_per_gpu or (
        runs_per_gpu if isinstance(runs_per_gpu, int) else max(runs_per_gpu, default=1)
    )
    devices: list[dict[str, Any]] = []
    for index, (free, total) in enumerate(memory):
        device_limit = _gpu_run_limit(runs_per_gpu, index)
        if index not in allowed:
            reason = "gpu_unavailable"
        elif active[index] >= device_limit:
            reason = "oom_backoff" if device_limit < configured_limit else "runs_per_gpu"
        elif required_bytes > 0 and free < required_bytes:
            reason = "insufficient_free_vram"
        elif index not in ready:
            reason = "launch_stagger_or_lease"
        else:
            reason = "admissible"
        devices.append(
            {
                "gpu": index,
                "token": visible_gpus[index] if index < len(visible_gpus) else str(index),
                "admitted": index in ready,
                "resource": "gpu_memory" if reason == "insufficient_free_vram" else "gpu",
                "reason": reason,
                "required": required_bytes,
                "available": free,
                "total": total,
                "active_runs": active[index],
                "runs_per_gpu": device_limit,
                "configured_runs_per_gpu": configured_limit,
                "retryable": reason not in {"gpu_unavailable"},
            }
        )
    return {
        "pending_runs": pending,
        "max_parallel": max_parallel,
        "runs_per_gpu": configured_runs_per_gpu or "auto",
        "effective_runs_per_gpu": min(
            (_gpu_run_limit(runs_per_gpu, index) for index in usable),
            default=configured_limit,
        ),
        "effective_runs_per_gpu_by_device": {
            visible_gpus[index] if index < len(visible_gpus) else str(index): _gpu_run_limit(
                runs_per_gpu, index
            )
            for index in range(len(memory))
        },
        "gpu_memory_semantics": "live-free-vram-threshold-per-new-run-not-a-reservation",
        "devices": devices,
        "summary": ("admissible" if ready else "waiting_for_resources" if pending else "idle"),
    }


def _resource_runtime_fingerprints(control_root: Path | None) -> tuple[str, str]:
    """Build portable code/runtime identities once for compatible resource history."""
    execution: Mapping[str, Any] = {}
    path = control_root.parent / "execution.json" if control_root is not None else None
    if path is not None and path.is_file() and not path.is_symlink():
        try:
            decoded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(decoded, Mapping):
                execution = decoded
        except (OSError, json.JSONDecodeError):
            pass
    code = execution.get("code_identity", {})
    if control_root is not None:
        revision = control_root.parent / "current-code.json"
        if revision.is_file() and not revision.is_symlink():
            code = read_owned_json(revision).get("code_identity", code)
    code_fingerprint = _stable_resource_digest(code if isinstance(code, Mapping) else {})
    try:
        torch_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch_version = None
    runtime_packages: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = str(distribution.metadata["Name"] or "").lower().replace("_", "-")
        if name in {"torch", "triton"} or name.startswith(("nvidia-", "cuda-")):
            runtime_packages[name] = str(distribution.version)
    environment_fingerprint = _stable_resource_digest(
        {
            "python": (
                f"{sys.implementation.name}-"
                f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            ),
            "torch": torch_version,
            "lambdaforge": VERSION,
            "accelerator_runtime_packages": runtime_packages,
        }
    )
    return code_fingerprint, environment_fingerprint


def _resource_device_states(
    memory: Sequence[tuple[int, int]],
    *,
    active_commitments: Mapping[Any, ActiveResourceCommitment],
    pending: Mapping[Any, tuple[dict[str, Any], int, ProcessPoolExecutor]],
    visible_gpus: Sequence[str],
    run_limits: Sequence[int],
    hardware_labels: Sequence[str],
    external_activity: Mapping[str, bool] | None = None,
) -> tuple[GPUResourceState, ...]:
    """Reconcile physical free VRAM with controller-owned future commitments."""
    values: list[GPUResourceState] = []
    for index, (free, total) in enumerate(memory):
        commitments = tuple(
            active_commitments[future]
            for future, (_value, slot, _pool) in pending.items()
            if slot == index and future in active_commitments
        )
        # Physical occupancy is authoritative. Current per-Run attribution is bounded by each
        # learned envelope; every remaining physical byte is external rather than silently
        # assigned to LambdaForge.
        physical_used = max(0, total - free)
        external = max(0, physical_used - sum(value.current_bytes for value in commitments))
        values.append(
            GPUResourceState(
                index=index,
                token=visible_gpus[index],
                hardware=(
                    hardware_labels[index]
                    if index < len(hardware_labels)
                    else f"unknown-vram-{total}"
                ),
                total_bytes=total,
                free_bytes=free,
                external_bytes=max(0, external),
                active=commitments,
                run_cap=int(run_limits[index]),
                external_busy=(external_activity or {}).get(visible_gpus[index]),
            )
        )
    return tuple(values)


def _gpu_compute_activity(visible_gpus: Sequence[str]) -> dict[str, bool]:
    """Observe compute occupancy without importing CUDA or expanding the permitted subset."""
    from lambdaforge.runtime.GPUDeviceIdentity import visible_devices
    from lambdaforge.runtime.GPUObservation import GPUObservationCache

    try:
        snapshot = GPUObservationCache().read()
        if snapshot.get("quality") != "measured":
            return {}
        devices = visible_devices(snapshot["devices"], len(visible_gpus))
        return {
            token: row["compute_process_count"] > 0
            for token, row in zip(visible_gpus, devices, strict=True)
            if row.get("compute_process_count") is not None
        }
    except (OSError, RuntimeError, ValueError, KeyError):
        return {}


def _read_live_resource_snapshot(specification: Mapping[str, Any]) -> dict[str, Any]:
    """Read bounded worker-owned phase, allocator, progress and checkpoint evidence."""
    raw_manifest = specification.get("hpo_checkpoint_manifest_path")
    if raw_manifest is None:
        return {}
    manifest = Path(str(raw_manifest))
    if not manifest.is_file() or manifest.is_symlink():
        return {}
    try:
        declared = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(declared, Mapping):
        return {}
    snapshot = dict(declared)
    raw_worker = specification.get("hpo_worker_identity_path")
    if raw_worker is not None:
        worker_path = Path(str(raw_worker))
        try:
            if worker_path.is_symlink() or worker_path.stat().st_size > 65536:
                return {}
            worker_identity = json.loads(worker_path.read_text())
            if (
                worker_identity.get("pid") != snapshot.get("pid")
                or worker_identity.get("controller_pid") != os.getpid()
            ):
                return {}
            snapshot["create_time"] = worker_identity.get("create_time")
        except (OSError, ValueError, TypeError, KeyError):
            return {}
    heartbeat_path = declared.get("resource_heartbeat")
    if isinstance(heartbeat_path, str):
        heartbeat = Path(heartbeat_path)
        try:
            value = json.loads(heartbeat.read_text(encoding="utf-8"))
            if isinstance(value, Mapping):
                snapshot.update(value)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    run_dir = declared.get("run_dir")
    if isinstance(run_dir, str):
        try:
            metric_progress = json.loads(
                (Path(run_dir) / "metric-progress.json").read_text(encoding="utf-8")
            )
            metric_step = _optional_int(metric_progress.get("step"))
            if snapshot.get("throughput") is None and isinstance(
                metric_progress.get("throughput"), int | float
            ):
                snapshot["throughput"] = metric_progress["throughput"]
                snapshot["throughput_unit"] = metric_progress.get("throughput_unit")
            if metric_step is not None and metric_step >= 0:
                snapshot["step"] = max(metric_step, _optional_int(snapshot.get("step")) or 0)
                if snapshot.get("phase") in {None, "startup"}:
                    snapshot["phase"] = "work-progress"
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        progress = Path(run_dir) / "progress.json"
        try:
            value = json.loads(progress.read_text(encoding="utf-8"))
            if isinstance(value, Mapping):
                completed = value.get("completed")
                if snapshot.get("throughput") is None and isinstance(
                    value.get("throughput"), int | float
                ):
                    snapshot["throughput"] = value["throughput"]
                    snapshot["throughput_unit"] = value.get("throughput_unit")
                if isinstance(completed, int) and not isinstance(completed, bool):
                    snapshot.setdefault("step", completed)
                if snapshot.get("phase") in {None, "startup"} and value.get("message"):
                    snapshot["phase"] = value.get("message")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    checkpoint_root = declared.get("checkpoint_root")
    if isinstance(checkpoint_root, str):
        root = Path(checkpoint_root)
        try:
            files = list(checkpoint_payloads(root))
        except OSError:
            files = []
        if files:
            try:
                latest = max(files, key=lambda path: path.stat().st_mtime)
                snapshot["checkpoint_resumable"] = True
                snapshot["checkpoint_mtime"] = latest.stat().st_mtime
                snapshot.setdefault("checkpoint_step", snapshot.get("step"))
            except OSError:
                pass
    return snapshot


def _descendant_pids(pid: int) -> set[int]:
    """Resolve a Linux process tree without adding a process-monitor dependency."""
    found = {pid}
    pending = [pid]
    while pending:
        parent = pending.pop()
        children_path = Path(f"/proc/{parent}/task/{parent}/children")
        try:
            children = [int(value) for value in children_path.read_text().split()]
        except (OSError, ValueError):
            continue
        for child in children:
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _process_tree_host_snapshot(specification: Mapping[str, Any]) -> dict[str, Any]:
    """Measure one owned worker process tree without mistaking only its parent for the Run."""
    raw_identity = specification.get("hpo_worker_identity_path")
    if raw_identity is None:
        return {}
    try:
        identity = json.loads(Path(str(raw_identity)).read_text(encoding="utf-8"))
        pid = int(identity["pid"])
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {}
    try:
        import psutil

        parent = psutil.Process(pid)
        if (
            parent.create_time() != identity.get("create_time")
            or identity.get("controller_pid") != os.getpid()
        ):
            return {}
        processes = [parent, *parent.children(recursive=True)]
        rss = 0
        cpu_seconds = 0.0
        live = 0
        for process in processes:
            try:
                memory = process.memory_info()
                cpu = process.cpu_times()
            except psutil.Error:
                continue
            rss += int(memory.rss)
            cpu_seconds += float(cpu.user + cpu.system)
            live += 1
        return {
            "pid": pid,
            "child_count": max(0, live - 1),
            "process_count": live,
            "rss_bytes": rss,
            "cpu_seconds": cpu_seconds,
        }
    except Exception:
        return {"pid": pid, "process_count": len(_descendant_pids(pid))}


def _persist_host_resource_snapshot(
    path: Path | None,
    *,
    resources: ResourceRequest,
    pending: Mapping[Any, tuple[dict[str, Any], int, ProcessPoolExecutor]],
    metadata: dict[Any, dict[str, Any]],
    now: float,
) -> None:
    """Persist one bounded host summary; high-frequency raw samples are intentionally omitted."""
    if path is None:
        return
    runs: list[dict[str, Any]] = []
    for future, (specification, slot, _pool) in pending.items():
        snapshot = _process_tree_host_snapshot(specification)
        details = metadata.setdefault(future, {})
        previous = details.get("host_sample")
        utilization: float | None = None
        if isinstance(previous, Mapping) and isinstance(snapshot.get("cpu_seconds"), int | float):
            elapsed = now - float(previous.get("at", now))
            delta = float(snapshot["cpu_seconds"]) - float(previous.get("cpu_seconds", 0.0))
            if elapsed > 0 and delta >= 0:
                utilization = 100.0 * delta / elapsed
        details["host_sample"] = {
            "at": now,
            "cpu_seconds": snapshot.get("cpu_seconds", 0.0),
        }
        lease = specification.get("host_resource_lease")
        runs.append(
            {
                "trial": specification.get("trial_index"),
                "seed": specification.get("seed"),
                "gpu": slot,
                "cpu_utilization_percent": utilization,
                "rss_bytes": snapshot.get("rss_bytes"),
                "child_count": snapshot.get("child_count"),
                "process_count": snapshot.get("process_count"),
                "lease": dict(lease) if isinstance(lease, Mapping) else None,
                "throughput": details.get("throughput"),
            }
        )
    try:
        import psutil

        host_ram = int(psutil.virtual_memory().total)
        available_ram = int(psutil.virtual_memory().available)
    except Exception:
        host_ram = resources.ram_bytes
        available_ram = None
    payload = {
        "host_telemetry_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "capacity": {
            "cpu": resources.cpu_cores,
            "ram_bytes": resources.ram_bytes or host_ram,
            "available_ram_bytes": available_ram,
            "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        },
        "active_runs": runs,
        "summary": {
            "process_tree_rss_bytes": sum(int(value.get("rss_bytes") or 0) for value in runs),
            "process_tree_cpu_utilization_percent": sum(
                float(value.get("cpu_utilization_percent") or 0.0) for value in runs
            ),
            "child_processes": sum(int(value.get("child_count") or 0) for value in runs),
        },
    }
    atomic_json(path, payload)
    history = path.with_name("host-history.jsonl")
    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    # This is diagnostic/replay evidence rather than an unbounded second result store.  Compact
    # only after a generous byte threshold so the ordinary sampling path remains append-only.
    try:
        if history.stat().st_size > _HOST_HISTORY_COMPACT_BYTES:
            retained = history.read_text(encoding="utf-8").splitlines()[-_HOST_HISTORY_LIMIT:]
            atomic_write_text(history, "\n".join(retained) + ("\n" if retained else ""))
    except OSError:
        # Losing one optional history compaction must never stop scientific scheduling; the
        # current atomic snapshot above remains the authoritative live host view.
        pass


def _rebalance_host_cpu_leases(
    specifications: Sequence[dict[str, Any]], resources: ResourceRequest, parallelism: int
) -> None:
    """Keep active Run process trees work-conserving without unbounded oversubscription."""
    if not specifications:
        return
    from lambdaforge.runtime.ProcessGuard import ProcessGuard

    guard = ProcessGuard()
    cpus = guard.available_cpu_ids()[: resources.cpu_cores]
    if not cpus:
        return
    width = max(1, len(cpus) // len(specifications))
    for index, specification in enumerate(specifications):
        start = min(index * width, max(0, len(cpus) - width))
        assigned = cpus[start : start + width]
        lease = HostResourceLease.allocate(
            resources,
            active_runs=len(specifications),
            hard_concurrency_ceiling=parallelism,
        )
        specification["host_resource_lease"] = {
            **lease.to_dict(),
            "cpu_affinity": assigned,
            "provenance": "live-process-tree-affinity-rebalance",
        }
        raw_identity = specification.get("hpo_worker_identity_path")
        if raw_identity is None:
            continue
        try:
            identity = json.loads(Path(str(raw_identity)).read_text(encoding="utf-8"))
            pid = int(identity["pid"])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
        try:
            if (
                __import__("psutil").Process(pid).create_time() != identity.get("create_time")
                or identity.get("controller_pid") != os.getpid()
            ):
                continue
        except Exception:
            continue
        for owned_pid in _descendant_pids(pid):
            guard.set_cpu_affinity(assigned, pid=owned_pid)


def _gpu_process_memory(
    visible_gpus: Sequence[str],
    snapshots: Mapping[Any, Mapping[str, Any]],
) -> tuple[dict[Any, int], ResourceEvidenceQuality]:
    """Attribute NVML physical VRAM to registered worker process trees when available."""
    pid_owner: dict[int, Any] = {}
    owner_birth: dict[Any, float] = {}
    for future, snapshot in snapshots.items():
        pid = snapshot.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            try:
                if __import__("psutil").Process(pid).create_time() != snapshot.get("create_time"):
                    continue
            except Exception:
                continue
            owner_birth[future] = float(snapshot["create_time"])
            for child in _descendant_pids(pid):
                pid_owner[child] = future
    if not pid_owner:
        return {}, "unavailable"
    try:
        from lambdaforge.runtime.GPUObservation import GPUObservationCache

        snapshot = GPUObservationCache().read()
        if snapshot.get("quality") != "measured":
            return {}, "unavailable"
    except (OSError, RuntimeError, ValueError):
        return {}, "unavailable"
    usage: dict[Any, int] = {}
    physical: dict[tuple[str, int, Any], int] = {}
    uncertain: set[Any] = set()
    devices = snapshot.get("devices", ())
    complete = bool(devices) and all(
        device.get("quality") == "measured"
        and device.get("process_inventory_complete") is True
        and type(device.get("compute_process_count")) is int
        and device["compute_process_count"] >= len(device.get("processes", ()))
        for device in devices
    )
    for device in devices:
        for observed in device.get("processes", ()):
            owner = pid_owner.get(observed.get("pid"))
            if owner is not None and type(observed.get("used_bytes")) is not int:
                uncertain.add(owner)
            if owner is not None and type(observed.get("used_bytes")) is int:
                try:
                    if (
                        __import__("psutil").Process(observed["pid"]).create_time()
                        != observed["create_time"]
                    ):
                        uncertain.add(owner)
                        continue
                except Exception:
                    uncertain.add(owner)
                    continue
                key = (str(device.get("parent_uuid") or device.get("uuid")), observed["pid"], owner)
                physical[key] = max(physical.get(key, 0), observed["used_bytes"])
    for (_device, _pid, owner), amount in physical.items():
        usage[owner] = usage.get(owner, 0) + amount
    for owner in uncertain:
        usage.pop(owner, None)
    if complete:
        # Absence in a complete, fresh owned-process inventory is observed zero, not missing
        # attribution. In particular, CPU-only Work initialization must not inherit driver-
        # reserved or external VRAM through the conservative aggregate fallback below.
        for owner in set(pid_owner.values()) - uncertain:
            evidence = snapshots[owner]
            observed_at = snapshot.get("observed_at")
            if (
                isinstance(observed_at, int | float)
                and not isinstance(observed_at, bool)
                and observed_at >= owner_birth[owner]
                and not any(
                    (_optional_int(evidence.get(key)) or 0) > 0
                    for key in ("cuda_allocated_bytes", "cuda_reserved_bytes")
                )
            ):
                usage.setdefault(owner, 0)
    return usage, "nvml-process-exact" if usage else "unavailable"


def _update_active_resource_commitments(
    memory: Sequence[tuple[int, int]],
    *,
    pending: Mapping[Any, tuple[dict[str, Any], int, ProcessPoolExecutor]],
    commitments: dict[Any, ActiveResourceCommitment],
    trajectories: dict[Any, BoundedResourceTrajectory],
    metadata: Mapping[Any, dict[str, Any]],
    model: ResourceDemandModel,
    now: float,
) -> tuple[ActiveResourceEvidence, ...]:
    """Incrementally update active future envelopes from bounded physical observations."""
    # Trajectories own live inference. Only independent recorded outcomes may supply their
    # historical residual prior: model.active_evidence contains these same trajectories'
    # previous posteriors. Feeding that forecast back as history manufactures evidence at
    # every poll, changes tail weights without progress, and propagates an unmaterialized
    # worker's full-device prior through otherwise measured residents. The placement model
    # still consumes the freshly produced live evidence below, once, across sibling GPUs.
    historical_model = ResourceDemandModel(
        model.observations,
        placement_failures=model.placement_failures,
        parameter_schema=model.parameter_schema,
    )
    snapshots = {
        future: _read_live_resource_snapshot(value) for future, (value, _, _) in pending.items()
    }
    process_memory, _ = _gpu_process_memory((), snapshots)
    evidence: list[ActiveResourceEvidence] = []
    for slot, (free, total) in enumerate(memory):
        futures = [
            future
            for future, (_value, selected, _pool) in pending.items()
            if selected == slot and future in commitments
        ]
        if not futures:
            continue
        physical_used = max(0, total - free)
        exact_owned = sum(process_memory.get(future, 0) for future in futures)
        allocator_owned = sum(
            int(snapshots[future].get("cuda_reserved_bytes", 0) or 0)
            for future in futures
            if future not in process_memory
        )
        physical_owned = min(physical_used, exact_owned + allocator_owned)
        if physical_owned <= 0:
            physical_owned = physical_used
        commitment_total = sum(commitments[future].commitment_bytes for future in futures)
        for future in futures:
            snapshot = snapshots[future]
            provenance: ResourceEvidenceQuality
            if future in process_memory:
                current = process_memory[future]
                provenance = "nvml-process-exact"
            elif isinstance(snapshot.get("cuda_reserved_bytes"), int):
                current = int(snapshot["cuda_reserved_bytes"])
                provenance = "allocator-process"
            else:
                current = (
                    min(
                        commitments[future].commitment_bytes,
                        int(
                            physical_owned
                            * commitments[future].commitment_bytes
                            / max(1, commitment_total)
                        ),
                    )
                    if commitment_total
                    else 0
                )
                provenance = "aggregate-inferred"
            specification = pending[future][0]
            details = metadata.get(future, {})
            prior_progress = details.get("progress_rate_sample")
            progress_step = _optional_int(snapshot.get("step"))
            if progress_step is not None:
                if isinstance(prior_progress, Mapping):
                    elapsed_progress = now - float(prior_progress["at"])
                    delta_progress = progress_step - int(prior_progress["step"])
                    if delta_progress > 0 and elapsed_progress > 0:
                        if snapshot.get("throughput") is None:
                            snapshot["throughput"] = delta_progress / elapsed_progress
                        details["progress_rate_sample"] = {"at": now, "step": progress_step}
                else:
                    details["progress_rate_sample"] = {"at": now, "step": progress_step}
            if provenance == "nvml-process-exact":
                details["nvml_peak_bytes"] = max(current, int(details.get("nvml_peak_bytes", 0)))
                details["nvml_samples"] = int(details.get("nvml_samples", 0)) + 1
                prior_poll = details.get("nvml_last_poll")
                if isinstance(prior_poll, int | float):
                    details["nvml_max_interval"] = max(
                        float(details.get("nvml_max_interval", 0)), now - prior_poll
                    )
                details["nvml_last_poll"] = now
                allocated_now = _optional_int(snapshot.get("cuda_allocated_bytes"))
                if allocated_now is not None:
                    details["nvml_allocator_overhead"] = max(
                        int(details.get("nvml_allocator_overhead", 0)),
                        current
                        - max(
                            allocated_now, _optional_int(snapshot.get("cuda_reserved_bytes")) or 0
                        ),
                    )
            for source, target in (
                ("cuda_max_allocated_bytes", "allocated_peak_bytes"),
                ("cuda_max_reserved_bytes", "reserved_peak_bytes"),
            ):
                amount = _optional_int(snapshot.get(source))
                if amount is not None:
                    details[target] = max(amount, int(details.get(target, 0)))
            trajectory = trajectories.setdefault(future, BoundedResourceTrajectory())
            phase = str(snapshot.get("phase")) if snapshot.get("phase") else None
            step = _optional_int(snapshot.get("step"))
            dispatched = specification.get("hpo_dispatched_monotonic")
            elapsed = (
                max(0.0, now - float(dispatched))
                if isinstance(dispatched, int | float) and not isinstance(dispatched, bool)
                else 0.0
            )
            checkpoint_elapsed: float | None = None
            checkpoint_mtime = snapshot.get("checkpoint_mtime")
            if isinstance(checkpoint_mtime, int | float) and not isinstance(checkpoint_mtime, bool):
                checkpoint_elapsed = max(
                    0.0, elapsed - max(0.0, time.time() - float(checkpoint_mtime))
                )
            trajectory.append(
                ResourceTrajectorySample(
                    elapsed_seconds=elapsed,
                    physical_bytes=current,
                    device_free_bytes=free,
                    external_bytes=max(0, physical_used - exact_owned - allocator_owned),
                    cuda_allocated_bytes=_optional_int(snapshot.get("cuda_allocated_bytes")),
                    cuda_reserved_bytes=_optional_int(snapshot.get("cuda_reserved_bytes")),
                    cuda_max_allocated_bytes=_optional_int(
                        snapshot.get("cuda_max_allocated_bytes")
                    ),
                    throughput=(
                        float(snapshot["throughput"])
                        if isinstance(snapshot.get("throughput"), int | float)
                        else None
                    ),
                    step=step,
                    phase=phase,
                    checkpoint_step=_optional_int(snapshot.get("checkpoint_step")),
                    checkpoint_duration_seconds=(
                        float(snapshot["checkpoint_duration_seconds"])
                        if isinstance(snapshot.get("checkpoint_duration_seconds"), int | float)
                        and not isinstance(snapshot.get("checkpoint_duration_seconds"), bool)
                        else None
                    ),
                    phases_seen=tuple(
                        str(value)
                        for value in snapshot.get("phases_seen", ())
                        if isinstance(value, str)
                    ),
                )
            )
            prediction = historical_model.predict(
                candidate_key=str(details.get("candidate_key", "")),
                compatibility_key=str(details.get("compatibility_key", "")),
                parameters=dict(specification.get("trial_parameters", {})),
                hardware=str(details.get("hardware", f"cuda-vram-{total}")),
                total_bytes=total,
                user_minimum_bytes=int(
                    specification.get("definition", {})
                    .get("resources", {})
                    .get("gpu_memory_bytes", 0)
                    or 0
                ),
                observed_prefix_peak_bytes=max(
                    current,
                    max(
                        (
                            sample.physical_bytes
                            for sample in trajectories.get(
                                future, BoundedResourceTrajectory()
                            ).values
                        ),
                        default=0,
                    ),
                ),
                phase=phase,
            )
            analysis = ResourceTrajectoryAnalyzer.analyze(
                trajectory.values,
                historical_residuals=(
                    prediction.future_residual_samples
                    if prediction.compatible_history_count
                    else ()
                ),
                historical_residual_weights=(
                    prediction.sample_weights if prediction.compatible_history_count else ()
                ),
                total_bytes=total,
                trajectory_statistics=trajectory.statistics,
                phase_model=historical_model.phase_model(
                    str(details.get("compatibility_key", "")),
                    str(details.get("hardware", f"cuda-vram-{total}")),
                ),
            )
            future_samples = tuple(
                max(analysis.running_peak_bytes, analysis.running_peak_bytes + residual)
                for residual in analysis.residual_samples
            )
            state = analysis.state
            commitment = max(current, max(future_samples, default=prediction.commitment_bytes))
            if (
                state in {"PROVISIONALLY_STABLE", "RESOURCE_STABLE"}
                and not prediction.is_provisional
                and (prediction.sampled_history_count > 0 or prediction.exact_history_count > 0)
            ):
                # A learned terminal envelope may bound a stable resident. The generic
                # trajectory's rare full-device tail remains in samples/weights for joint
                # fit risk; it must not become a permanent deterministic full-GPU reservation.
                commitment = max(
                    current,
                    analysis.running_peak_bytes,
                    min(commitment, prediction.commitment_bytes),
                )
            previous_state = details.get("resource_state")
            remaining = commitments[future].remaining_seconds
            raw_prediction = details.get("prediction")
            predicted_duration = details.get("predicted_effective_duration_seconds")
            if predicted_duration is None and isinstance(raw_prediction, Mapping):
                predicted_duration = raw_prediction.get("predicted_duration_seconds")
            if isinstance(predicted_duration, int | float) and not isinstance(
                predicted_duration, bool
            ):
                remaining = max(0.0, float(predicted_duration) - elapsed)
            prior_mode = commitments[future].admission_mode
            promoted = (
                prior_mode == "EXPLORATORY_ADMISSION"
                and state
                in {
                    "PROVISIONALLY_STABLE",
                    "RESOURCE_STABLE",
                }
                and all(
                    commitments[other].resource_state
                    in {"PLATEAU_UNCONFIRMED", "PROVISIONALLY_STABLE", "RESOURCE_STABLE"}
                    for other in futures
                    if other != future
                )
            )
            commitments[future] = ActiveResourceCommitment(
                commitments[future].candidate_key,
                commitment,
                current_bytes=current,
                running_peak_bytes=analysis.running_peak_bytes,
                future_peak_samples=future_samples,
                remaining_seconds=remaining,
                resource_state=state,
                phase=phase,
                step=step,
                checkpoint_step=_optional_int(snapshot.get("checkpoint_step")),
                checkpoint_elapsed_seconds=checkpoint_elapsed,
                checkpoint_resumable=bool(snapshot.get("checkpoint_resumable")),
                elapsed_seconds=elapsed,
                measurement_provenance=provenance,
                admission_mode="SAFE_ADMISSION" if promoted else prior_mode,
                exploration_signature=commitments[future].exploration_signature,
                trial=commitments[future].trial,
                seed=commitments[future].seed,
                future_peak_weights=analysis.residual_weights,
                growth_hazard=analysis.growth_hazard,
                expected_residual_growth_bytes=analysis.expected_residual_growth_bytes,
                next_decision_seconds=analysis.next_decision_seconds,
                next_decision_uncertainty_seconds=(analysis.next_decision_uncertainty_seconds),
                checkpoint_request_path=(
                    str(specification["hpo_checkpoint_request_path"])
                    if specification.get("hpo_checkpoint_request_path") is not None
                    and any(
                        item.phase in {"backward", "optimizer-step", "validation"}
                        for item in trajectory.values
                    )
                    else commitments[future].checkpoint_request_path
                ),
                evidence_cycles=analysis.evidence_cycles,
                phase_hazards=analysis.phase_hazards,
                tail_probability=analysis.tail_probability,
                last_material_peak_time=analysis.last_material_peak_time,
                checkpoint_cadence_seconds=analysis.checkpoint_cadence_seconds,
                checkpoint_duration_seconds=(
                    float(snapshot["checkpoint_duration_seconds"])
                    if isinstance(snapshot.get("checkpoint_duration_seconds"), int | float)
                    and not isinstance(snapshot.get("checkpoint_duration_seconds"), bool)
                    else commitments[future].checkpoint_duration_seconds
                ),
                throughput=(
                    float(snapshot["throughput"])
                    if isinstance(snapshot.get("throughput"), int | float)
                    and not isinstance(snapshot.get("throughput"), bool)
                    else commitments[future].throughput
                ),
            )
            details["resource_state"] = state
            if state in {"PLATEAU_UNCONFIRMED", "PROVISIONALLY_STABLE"} and state != previous_state:
                details["resource_plateau_event"] = True
            details["physical_free_bytes"] = free
            details["external_bytes"] = max(0, physical_used - exact_owned - allocator_owned)
            details["headroom_bytes"] = current + free
            details["max_co_runners"] = max(
                int(details.get("max_co_runners", details.get("co_runners", 0)) or 0),
                len(futures) - 1,
            )
            if state == "RESOURCE_STABLE":
                details.setdefault("time_to_stable_seconds", elapsed)
            details["measurement_provenance"] = provenance
            if isinstance(snapshot.get("throughput"), int | float):
                rate_identity = (
                    snapshot.get("step"),
                    snapshot.get("throughput"),
                    snapshot.get("throughput_unit"),
                )
                if rate_identity != details.get("throughput_identity"):
                    details["throughput"] = float(snapshot["throughput"])
                    details["throughput_concurrency"] = len(futures)
                    details["throughput_identity"] = rate_identity
            if promoted:
                details["resource_packing_promoted"] = True
            evidence.append(
                ActiveResourceEvidence(
                    candidate_key=str(details.get("candidate_key", "")),
                    compatibility_key=str(details.get("compatibility_key", "")),
                    parameters=dict(specification.get("trial_parameters", {})),
                    hardware=str(details.get("hardware", f"cuda-vram-{total}")),
                    total_bytes=total,
                    current_bytes=current,
                    running_peak_bytes=analysis.running_peak_bytes,
                    future_peak_samples=future_samples,
                    resource_state=state,
                    elapsed_seconds=elapsed,
                    phase=phase,
                    step=step,
                    checkpoint_step=_optional_int(snapshot.get("checkpoint_step")),
                    checkpoint_elapsed_seconds=checkpoint_elapsed,
                    checkpoint_resumable=bool(snapshot.get("checkpoint_resumable")),
                    throughput=(
                        float(snapshot["throughput"])
                        if isinstance(snapshot.get("throughput"), int | float)
                        else None
                    ),
                    co_runners=len(futures) - 1,
                    measurement_provenance=provenance,
                    trajectory=trajectory.values,
                    future_peak_weights=analysis.residual_weights,
                    growth_hazard=analysis.growth_hazard,
                    expected_residual_growth_bytes=analysis.expected_residual_growth_bytes,
                    next_decision_seconds=analysis.next_decision_seconds,
                    next_decision_uncertainty_seconds=(analysis.next_decision_uncertainty_seconds),
                    target_step=(
                        _optional_int(specification.get("hpo_fidelity", {}).get("target"))
                        if isinstance(specification.get("hpo_fidelity"), Mapping)
                        else None
                    ),
                    trajectory_statistics=trajectory.statistics.to_dict(),
                )
            )
    return tuple(evidence)


def _resource_actions(
    queued: Sequence[dict[str, Any]],
    *,
    model: ResourceDemandModel,
    devices: Sequence[GPUResourceState],
    user_minimum_bytes: int,
    code_fingerprint: str,
    environment_fingerprint: str,
) -> tuple[CandidateResourceAction, ...]:
    """Attach one auditable demand prediction to each scientifically ranked action."""
    if not devices:
        return ()
    # The current adaptive runtime allocates one logical device per child Run.  Condition every
    # prediction and compatibility identity on the actual device class; choosing from one shared
    # absolute-memory estimate would be unsafe on heterogeneous grants.
    reference = max(devices, key=lambda value: (value.total_bytes, -value.index))
    output: list[CandidateResourceAction] = []
    for position, specification in enumerate(queued):
        identities = {
            device.index: resource_identity(
                specification,
                code_fingerprint=code_fingerprint,
                environment_fingerprint=environment_fingerprint,
                hardware=device.hardware,
            )
            for device in devices
        }
        candidate, compatibility = identities[reference.index]
        specification["resource_candidate_key"] = candidate
        specification["resource_compatibility_key"] = compatibility
        specification["resource_device_identities"] = identities
        device_predictions = {
            device.index: model.predict(
                candidate_key=identities[device.index][0],
                compatibility_key=identities[device.index][1],
                parameters=dict(specification.get("trial_parameters", {})),
                hardware=device.hardware,
                total_bytes=device.total_bytes,
                user_minimum_bytes=user_minimum_bytes,
            )
            for device in devices
        }
        prediction = device_predictions[reference.index]
        priority = specification.get("hpo_scheduler_priority")
        scientific_value = (
            float(priority)
            if isinstance(priority, int | float) and not isinstance(priority, bool)
            else max(1e-9, 1.0 - position / max(1, len(queued)))
        )
        unique = (
            f"{candidate}:trial={specification.get('trial_index')}:"
            f"seed={specification.get('seed')}:retry={specification.get('controller_retry', 0)}"
        )
        raw_contract = specification.get("hpo_scientific_value")
        contract = None
        if isinstance(raw_contract, Mapping):
            normalized = raw_contract.get("normalized_value")
            contract = ScientificActionValue(
                rank=int(raw_contract.get("rank", position + 1)),
                normalized_value=(
                    min(1.0, max(0.0, float(normalized)))
                    if isinstance(normalized, int | float) and not isinstance(normalized, bool)
                    else None
                ),
                uncertainty=(
                    float(raw_contract["uncertainty"])
                    if isinstance(raw_contract.get("uncertainty"), int | float)
                    and not isinstance(raw_contract.get("uncertainty"), bool)
                    else None
                ),
                expected_cost_seconds=(
                    float(raw_contract["expected_cost_seconds"])
                    if isinstance(raw_contract.get("expected_cost_seconds"), int | float)
                    and not isinstance(raw_contract.get("expected_cost_seconds"), bool)
                    else None
                ),
                evidence_kind=str(raw_contract.get("evidence_kind", "rank-only")),
            )
        output.append(
            CandidateResourceAction(
                unique,
                specification,
                scientific_value,
                prediction,
                device_predictions,
                contract,
            )
        )
    return tuple(output)


def _resource_observation_for_result(
    specification: Mapping[str, Any],
    result: WorkResult,
    *,
    metadata: Mapping[str, Any],
    memory_failure: bool,
) -> ResourceProfileObservation:
    """Convert one terminal Run into exact or explicitly censored resource evidence."""
    peaks = _resource_metric_evidence(result.run_dir / "training-metrics.jsonl")
    allocated = (
        max(int(peaks.get("allocated_peak_bytes", 0)), int(metadata.get("allocated_peak_bytes", 0)))
        or None
    )
    reserved = (
        max(int(peaks.get("reserved_peak_bytes", 0)), int(metadata.get("reserved_peak_bytes", 0)))
        or None
    )
    raw_trajectory = metadata.get("trajectory")
    trajectory = (
        raw_trajectory.values if isinstance(raw_trajectory, BoundedResourceTrajectory) else ()
    )
    physical_samples = int(metadata.get("nvml_samples", len(trajectory)))
    physical_peak = max(
        max((sample.physical_bytes for sample in trajectory), default=0),
        int(metadata.get("nvml_peak_bytes", 0)),
        raw_trajectory.statistics.running_peak_bytes
        if isinstance(raw_trajectory, BoundedResourceTrajectory)
        else 0,
    )
    # Physical device delta is the packing target. Allocator peaks remain separate features: in
    # particular, reserved bytes are not relabelled as scientific working-set or a request.
    observed = max(
        physical_peak,
        int(allocated) if isinstance(allocated, int) else 0,
    )
    if peaks:
        terminal_trajectory = (
            raw_trajectory
            if isinstance(raw_trajectory, BoundedResourceTrajectory)
            else BoundedResourceTrajectory(trajectory)
        )
        terminal_trajectory.append(
            ResourceTrajectorySample(
                elapsed_seconds=max(0.0, result.duration_seconds),
                physical_bytes=physical_peak,
                cuda_allocated_bytes=(int(allocated) if isinstance(allocated, int) else None),
                cuda_reserved_bytes=(int(reserved) if isinstance(reserved, int) else None),
                cuda_max_allocated_bytes=(int(allocated) if isinstance(allocated, int) else None),
                throughput=(
                    float(peaks["throughput"])
                    if isinstance(peaks.get("throughput"), int | float)
                    else None
                ),
                step=_optional_int(peaks.get("peak_step")),
                phase="oom" if memory_failure else str(peaks.get("peak_phase") or "terminal"),
            )
        )
        trajectory = terminal_trajectory.values
    candidate = str(
        metadata.get("candidate_key") or specification.get("resource_candidate_key") or ""
    )
    compatibility = str(
        metadata.get("compatibility_key") or specification.get("resource_compatibility_key") or ""
    )
    definition = specification.get("definition", {})
    definition = definition if isinstance(definition, Mapping) else {}
    parameters = dict(specification.get("parameters", {}))
    varied = dict(specification.get("trial_parameters", {}))
    fixed = {key: value for key, value in parameters.items() if key not in varied}
    lower_bound = observed
    lower_source: str | None = "observed-process-peak" if observed else None
    if memory_failure:
        failure = result.failure if isinstance(result.failure, Mapping) else {}
        evidence = oom_evidence(
            str(failure.get("message", "")),
            candidate_key=candidate,
            compatibility_key=compatibility,
            hardware=str(metadata.get("hardware", "unknown")),
            total_bytes=int(metadata.get("total_bytes", 0) or 0),
            headroom_bytes=int(metadata.get("headroom_bytes", 0) or 0),
            resident_bytes=(
                observed or (int(allocated) if isinstance(allocated, int) else 0) or None
            ),
            physical_free_bytes=_optional_int(metadata.get("physical_free_bytes")),
            external_bytes=_optional_int(metadata.get("external_bytes")),
            active_co_runs=int(metadata.get("max_co_runners", metadata.get("co_runners", 0)) or 0),
            phase=str(peaks.get("peak_phase")) if peaks.get("peak_phase") else None,
            step=_optional_int(peaks.get("peak_step")),
        )
        lower_bound = evidence.lower_bound_bytes
        lower_source = evidence.lower_bound_source
        raw_execution = specification.get("execution_dir")
        if raw_execution is not None:
            resource_root = Path(str(raw_execution)) / "hpo-control" / "resources"
            ResourceHistoryStore._append_mapping(  # noqa: SLF001 - same persistence boundary
                resource_root / "oom-evidence.jsonl", evidence.to_dict()
            )
    state: Literal["completed", "oom", "pruned", "failed"] = (
        "oom"
        if memory_failure
        else "completed"
        if result.ok and not result.pruned
        else "pruned"
        if result.pruned
        else "failed"
    )
    # Scientific termination and resource completeness are independent. A scientifically pruned
    # Run can fully characterize its allocation phases; conversely, a completed Run observed only
    # through aggregate device deltas remains censored.
    co_runners = int(metadata.get("max_co_runners", metadata.get("co_runners", 0)) or 0)
    phases_seen = tuple(
        dict.fromkeys(
            str(phase)
            for sample in trajectory
            for phase in ((sample.phase,) if sample.phase is not None else ()) + sample.phases_seen
        )
    )
    prior_phase_model = ResourcePhaseModel()
    raw_execution = specification.get("execution_dir")
    if raw_execution is not None:
        prior = ResourceHistoryStore(Path(str(raw_execution)) / "hpo-control" / "resources").load()
        prior_phase_model = ResourcePhaseModel.from_observations(
            tuple(
                value
                for value in prior
                if value.compatibility_key == compatibility
                and value.hardware == str(metadata.get("hardware", "unknown"))
            )
        )
    known_complete, _missing_phases = prior_phase_model.completeness(phases_seen)
    trajectory_statistics = (
        raw_trajectory.statistics
        if isinstance(raw_trajectory, BoundedResourceTrajectory)
        else ResourceTrajectoryStatistics.from_samples(trajectory, reconstructed=True)
    )
    phase_complete = (
        known_complete
        and bool(phases_seen)
        and trajectory_statistics.cycles_since_material_peak >= 1
    )
    sampled_complete = (
        state in {"completed", "pruned"}
        and observed > 0
        and physical_samples >= 2
        and (
            metadata.get("measurement_provenance") == "nvml-process-exact"
            or int(metadata.get("nvml_samples", 0)) > 0
        )
        and (phase_complete or state == "completed")
    )
    # NVML is exact per PID at each sample, not an exact lifetime peak. Keep sampling
    # uncertainty and allocator high-water marks rather than discarding the entire trajectory.
    exact = False
    sampling_gap = float(metadata.get("nvml_max_interval", 0)) or None
    changes = [
        max(0, right.physical_bytes - left.physical_bytes)
        for left, right in zip(trajectory, trajectory[1:], strict=False)
    ]
    intervals = [
        right.elapsed_seconds - left.elapsed_seconds
        for left, right in zip(trajectory, trajectory[1:], strict=False)
        if right.elapsed_seconds > left.elapsed_seconds
    ]
    cadence_uncertainty = (
        max(1.0, sampling_gap / statistics.median(intervals))
        if sampling_gap is not None and intervals
        else 1.0
    )
    sampled_upper = max(
        physical_peak,
        (allocated or 0) + int(metadata.get("nvml_allocator_overhead", 0)),
    ) + int(max(changes, default=0) * cadence_uncertainty)
    if int(metadata.get("total_bytes", 0)) > 0:
        sampled_upper = min(sampled_upper, int(metadata["total_bytes"]))
    return ResourceProfileObservation(
        candidate_key=candidate,
        compatibility_key=compatibility,
        work_class=str(definition.get("work_class", result.work_class)),
        parameters=varied,
        fixed_arguments=fixed,
        fidelity=dict(result.fidelity or {}),
        hardware=str(metadata.get("hardware", "unknown")),
        total_bytes=int(metadata.get("total_bytes", 0) or 0),
        state=state,
        observed_peak_bytes=observed,
        peak_is_exact=exact,
        observation_version=3,
        physical_peak_bytes=physical_peak,
        sampled_peak_upper_bytes=sampled_upper if sampled_complete else None,
        sampling_interval_seconds=sampling_gap,
        sampled_complete=sampled_complete,
        duration_seconds=result.duration_seconds,
        trial=(
            int(result.trial["index"])
            if isinstance(result.trial, Mapping) and isinstance(result.trial.get("index"), int)
            else None
        ),
        seed=result.seed,
        run_id=result.run_id,
        started_at_utc=result.started_at_utc,
        finished_at_utc=result.finished_at_utc,
        time_to_peak_seconds=_resource_time_to_peak(trajectory, peaks),
        time_to_stable_seconds=(
            float(metadata["time_to_stable_seconds"])
            if isinstance(metadata.get("time_to_stable_seconds"), int | float)
            else None
        ),
        peak_phase=str(peaks.get("peak_phase")) if peaks.get("peak_phase") else None,
        peak_step=_optional_int(peaks.get("peak_step")),
        allocated_peak_bytes=allocated if isinstance(allocated, int) else None,
        reserved_peak_bytes=reserved if isinstance(reserved, int) else None,
        lower_bound_bytes=lower_bound,
        lower_bound_source=lower_source,
        batch_size=parameters.get("batch_size"),
        precision=parameters.get("precision"),
        dataset_signature=_stable_resource_digest(
            {
                key: value
                for key, value in fixed.items()
                if "dataset" in str(key).lower() or "input" in str(key).lower()
            }
        ),
        code_fingerprint=str(metadata.get("code_fingerprint", "")),
        environment_fingerprint=str(metadata.get("environment_fingerprint", "")),
        co_runners=co_runners,
        throughput_concurrency=_optional_int(metadata.get("throughput_concurrency")),
        throughput=(
            float(throughput)
            if isinstance(
                throughput := peaks.get("throughput", metadata.get("throughput")), int | float
            )
            else None
        ),
        trajectory=tuple(sample.to_dict() for sample in trajectory),
        measurement_quality=(
            "terminal-high-quality"
            if exact and metadata.get("measurement_provenance") == "nvml-process-exact"
            else "sampled-physical"
            if sampled_complete
            else "allocator-peak-supported"
            if allocated is not None
            else "sampled-physical"
            if observed
            else "lower-bound-only"
        ),
        scientific_termination=state,
        resource_profile_quality=(
            "PHASE_COMPLETE"
            if sampled_complete and phase_complete
            else "HIGH_QUALITY"
            if sampled_complete
            else "CENSORED"
        ),
        phases_seen=phases_seen,
        predicted_fit_probability=(
            float(metadata["predicted_fit_probability"])
            if isinstance(metadata.get("predicted_fit_probability"), int | float)
            else None
        ),
        placement_succeeded=(False if memory_failure else True if result.ok else None),
        admission_mode=(
            cast(AdmissionMode, str(metadata["admission_mode"]))
            if metadata.get("admission_mode")
            in {"BASELINE_ADMISSION", "SAFE_ADMISSION", "EXPLORATORY_ADMISSION"}
            else None
        ),
        predicted_peak_bytes=(
            int(prediction["predicted_peak_bytes"])
            if isinstance(prediction := metadata.get("prediction"), Mapping)
            and isinstance(prediction.get("predicted_peak_bytes"), int | float)
            else None
        ),
        predicted_time_to_envelope_seconds=(
            float(prediction["predicted_time_to_envelope_seconds"])
            if isinstance(prediction, Mapping)
            and isinstance(prediction.get("predicted_time_to_envelope_seconds"), int | float)
            else None
        ),
        checkpoint_duration_seconds=(
            statistics.median(trajectory_statistics.checkpoint_durations)
            if trajectory_statistics.checkpoint_durations
            else None
        ),
        trajectory_statistics=trajectory_statistics.to_dict(),
    )


def _placement_oom_evidence(
    specification: Mapping[str, Any],
    result: WorkResult,
    *,
    slot: int,
    metadata: Mapping[str, Any],
    active_commitments: Mapping[Any, ActiveResourceCommitment],
) -> PlacementOOMEvidence:
    """Persist what co-location failed without inventing an intrinsic candidate peak."""
    trajectory = metadata.get("trajectory")
    values = trajectory.values if isinstance(trajectory, BoundedResourceTrajectory) else ()
    candidate_resident = max((item.physical_bytes for item in values), default=0) or None
    failure = result.failure if isinstance(result.failure, Mapping) else {}
    extracted = oom_evidence(
        str(failure.get("message", "")),
        candidate_key=str(metadata.get("candidate_key", "")),
        compatibility_key=str(metadata.get("compatibility_key", "")),
        hardware=str(metadata.get("hardware", "unknown")),
        total_bytes=int(metadata.get("total_bytes", 0) or 0),
        headroom_bytes=int(metadata.get("headroom_bytes", 0) or 0),
        resident_bytes=(
            candidate_resident
            if metadata.get("measurement_provenance") in {"nvml-process-exact", "allocator-process"}
            else None
        ),
        physical_free_bytes=_optional_int(metadata.get("physical_free_bytes")),
        external_bytes=_optional_int(metadata.get("external_bytes")),
        active_co_runs=max(0, len(active_commitments) - 1),
        phase=str(metadata.get("phase")) if metadata.get("phase") else None,
        step=_optional_int(metadata.get("step")),
    )
    residents = tuple(str(value) for value in metadata.get("resident_candidates", ()))
    signature = str(metadata.get("exploration_signature") or "")
    if not signature:
        signature = _stable_resource_digest(
            {
                "hardware": metadata.get("hardware"),
                "candidate": metadata.get("candidate_key"),
                "residents": residents,
                "headroom": metadata.get("headroom_bytes"),
            }
        )
    total = int(metadata.get("total_bytes", 0) or 0)
    physical_free = _optional_int(metadata.get("physical_free_bytes"))
    return PlacementOOMEvidence(
        candidate_key=str(metadata.get("candidate_key", "")),
        compatibility_key=str(metadata.get("compatibility_key", "")),
        hardware=str(metadata.get("hardware", "unknown")),
        resident_candidates=residents,
        headroom_bytes=int(metadata.get("headroom_bytes", 0) or 0),
        physical_free_bytes=physical_free,
        aggregate_used_bytes=(max(0, total - physical_free) if physical_free is not None else None),
        attempted_allocation_bytes=extracted.attempted_allocation_bytes,
        candidate_resident_bytes=candidate_resident,
        evidence_quality=(
            "sampled-physical"
            if metadata.get("measurement_provenance") == "nvml-process-exact"
            else "lower-bound-only"
        ),
        experiment_signature=signature,
    )


def _resource_time_to_peak(
    trajectory: Sequence[ResourceTrajectorySample],
    metric_evidence: Mapping[str, Any],
) -> float | None:
    """Prefer the timestamp of the physical peak, falling back to scalar epoch evidence."""
    if trajectory:
        peak = max(trajectory, key=lambda sample: sample.physical_bytes)
        if peak.physical_bytes > 0:
            return peak.elapsed_seconds
    value = metric_evidence.get("time_to_peak_seconds")
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _resource_metric_evidence(path: Path) -> dict[str, Any]:
    """Stream scalar telemetry once and preserve its true resource extrema."""
    evidence: dict[str, Any] = {}
    if not path.is_file() or path.is_symlink():
        return evidence
    elapsed_by_step: dict[int, float] = {}
    peak = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                value = json.loads(line)
                if not isinstance(value, Mapping):
                    continue
                name = str(value.get("name", ""))
                numeric = value.get("value")
                if not isinstance(numeric, int | float) or isinstance(numeric, bool):
                    continue
                step = value.get("step")
                if name == "epoch_time_s" and isinstance(step, int):
                    elapsed_by_step[step] = float(numeric)
                amount: int | None = None
                if name == "gpu_mem_mb":
                    amount = int(float(numeric) * 1024**2)
                    evidence["allocated_peak_bytes"] = max(
                        amount, int(evidence.get("allocated_peak_bytes", 0))
                    )
                elif name in {"gpu_reserved_mb", "gpu_peak_reserved_mb"}:
                    amount = int(float(numeric) * 1024**2)
                    evidence["reserved_peak_bytes"] = max(
                        amount, int(evidence.get("reserved_peak_bytes", 0))
                    )
                elif name in {"items_per_second", "items_per_sec", "throughput"}:
                    evidence["throughput"] = float(numeric)
                else:
                    continue
                if amount is not None and amount > peak:
                    peak = amount
                    evidence["peak_step"] = step if isinstance(step, int) else None
                    evidence["peak_phase"] = "training"
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return evidence
    peak_step = evidence.get("peak_step")
    if isinstance(peak_step, int):
        evidence["time_to_peak_seconds"] = sum(
            duration for step, duration in elapsed_by_step.items() if step <= peak_step
        )
    return evidence


def _resource_admission_diagnostics(
    devices: Sequence[GPUResourceState],
    *,
    admitted: Sequence[Any],
    blocked: Sequence[Any],
    pending: int,
    max_parallel: int | None,
    configured_runs_per_gpu: int | None,
    user_minimum_bytes: int,
    exploration_evaluations: Sequence[Any] = (),
    granted_slots: set[int] | None = None,
    allocation_probe_available: bool = True,
    requested_gpu_count: int | None = None,
    launch_waits: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Expose the exact backend placement read model without frontend inference."""
    currently_granted = tuple(
        value.token for value in devices if granted_slots is None or value.index in granted_slots
    )

    def idle_reason(device: GPUResourceState) -> str | None:
        if device.observation_quality != "measured":
            return (
                "GPU memory observation unavailable; only new admissions on this device are paused"
            )
        if device.active:
            return None
        if granted_slots is not None and device.index not in granted_slots:
            return (
                "allocation ownership probe unavailable; admission is paused"
                if not allocation_probe_available
                else "GPU token was removed from the authoritative site allocation"
            )
        wait = next((row for row in launch_waits if row.get("gpu") == device.index), None)
        if wait is not None:
            return str(wait["reason"])
        if any(getattr(value, "target_gpu", None) == device.index for value in admitted):
            return "protected baseline admission selected; launch is pending"
        if user_minimum_bytes > 0 and device.free_bytes < user_minimum_bytes:
            return "physical free VRAM is below the authored gpu_memory safety floor"
        device_blocks = [
            str(note.get("reason", "resource policy blocked admission"))
            for decision in blocked
            for note in getattr(decision, "devices", ())
            if isinstance(note, Mapping) and note.get("gpu") == device.index
        ]
        if device_blocks:
            return device_blocks[0]
        if pending:
            return "awaiting a scientifically useful admissible frontier action"
        return "no pending scientific action is currently available"

    def capacity_wait_reason(device: GPUResourceState) -> str | None:
        if not pending or any(
            getattr(value, "target_gpu", None) == device.index for value in admitted
        ):
            return None
        launch_wait = next((row for row in launch_waits if row.get("gpu") == device.index), None)
        if launch_wait is not None:
            return str(launch_wait["reason"])
        evaluation = next(
            (value for value in exploration_evaluations if value.gpu == device.index), None
        )
        if evaluation is not None:
            return evaluation.rejection_reason
        return next(
            (
                str(note["reason"])
                for decision in blocked
                for note in getattr(decision, "devices", ())
                if note.get("gpu") == device.index and note.get("reason") is not None
            ),
            idle_reason(device),
        )

    waiting = {(row.get("candidate"), row.get("gpu")) for row in launch_waits}
    launchable = any(
        (getattr(item, "candidate_key", None), getattr(item, "target_gpu", None)) not in waiting
        for item in admitted
    )
    return {
        "admission_version": 3,
        "summary": "admissible" if launchable else "waiting_for_resources" if pending else "idle",
        "launch_waits": [dict(row) for row in launch_waits],
        "pending_runs": pending,
        "max_parallel": max_parallel if max_parallel is not None else "auto",
        "runs_per_gpu": (
            configured_runs_per_gpu if configured_runs_per_gpu is not None else "auto"
        ),
        "gpu_memory_semantics": (
            "user-safety-floor-and-learned-candidate-specific-future-envelope"
            if user_minimum_bytes
            else "automatic-learned-candidate-specific-future-envelope"
        ),
        "user_minimum_bytes": user_minimum_bytes,
        "allocation": {
            "requested_gpus": (
                requested_gpu_count if requested_gpu_count is not None else len(devices)
            ),
            "initial_cuda_visible_devices": [value.token for value in devices],
            "currently_granted_tokens": list(currently_granted),
            "admission_slots": [
                value.index
                for value in devices
                if value.observation_quality == "measured"
                and allocation_probe_available
                and (granted_slots is None or value.index in granted_slots)
            ],
            "visibility_command": list(_configured_gpu_visibility_command() or ()),
            "visibility_probe_available": allocation_probe_available,
            "visibility_semantics": (
                "The command must report reservation/ownership tokens, not merely GPUs with "
                "active compute processes. Reported tokens can only narrow or restore the "
                "initial CUDA_VISIBLE_DEVICES allocation."
            ),
        },
        "devices": [
            {
                "gpu": value.index,
                "token": value.token,
                "hardware": value.hardware,
                "total_bytes": value.total_bytes,
                "physical_free_bytes": value.free_bytes
                if value.observation_quality == "measured"
                else None,
                "observation_quality": value.observation_quality,
                "external_bytes": value.external_bytes,
                "lf_current_resident_bytes": sum(item.current_bytes for item in value.active),
                "future_committed_bytes": value.future_committed_bytes,
                "allocation_granted": (
                    True if granted_slots is None else value.index in granted_slots
                ),
                "allocation_state": (
                    "granted"
                    if granted_slots is None or value.index in granted_slots
                    else "revoked"
                    if allocation_probe_available
                    else "probe-unavailable"
                ),
                "grant_state": (
                    "granted"
                    if granted_slots is None or value.index in granted_slots
                    else "revoked"
                    if allocation_probe_available
                    else "unknown-probe-unavailable"
                ),
                "provisional_committed_bytes": value.provisional_committed_bytes,
                "predicted_headroom_bytes": value.predicted_headroom_bytes,
                "provisional_headroom_bytes": value.provisional_headroom_bytes,
                "admission_headroom_bytes": value.admission_headroom_bytes,
                "active_runs": len(value.active),
                # A submitted Run may spend substantial time inside consumer initialization
                # before allocating CUDA. Do not present that as a busy GPU or a free slot:
                # the pending native worker and its future demand still belong to admission.
                "unmaterialized_runs": sum(item.running_peak_bytes == 0 for item in value.active),
                "materialized_runs": sum(item.running_peak_bytes > 0 for item in value.active),
                "capacity_wait_reason": capacity_wait_reason(value),
                "runs_per_gpu": value.run_cap,
                "role": (
                    "packing-probe"
                    if any(item.admission_mode == "EXPLORATORY_ADMISSION" for item in value.active)
                    else "protected-baseline"
                    if any(item.admission_mode == "BASELINE_ADMISSION" for item in value.active)
                    else "safe-packed"
                    if value.active
                    else "idle"
                ),
                "idle_reason": idle_reason(value),
                "active": [
                    {
                        "candidate": item.candidate_key,
                        "trial": item.trial,
                        "seed": item.seed,
                        "current_bytes": item.current_bytes,
                        "elapsed_seconds": item.elapsed_seconds,
                        "running_peak_bytes": item.running_peak_bytes,
                        "future_commitment_bytes": item.commitment_bytes,
                        "future_peak_samples": list(item.future_peak_samples),
                        "remaining_seconds": item.remaining_seconds,
                        "resource_state": item.resource_state,
                        "phase": item.phase,
                        "step": item.step,
                        "checkpoint_step": item.checkpoint_step,
                        "checkpoint_elapsed_seconds": item.checkpoint_elapsed_seconds,
                        "checkpoint_resumable": item.checkpoint_resumable,
                        "measurement_provenance": item.measurement_provenance,
                        "admission_mode": item.admission_mode,
                        "growth_hazard": item.growth_hazard,
                        "evidence_cycles": item.evidence_cycles,
                        "phase_hazards": dict(item.phase_hazards),
                        "tail_probability": item.tail_probability,
                        "last_material_peak_time": item.last_material_peak_time,
                        "next_decision_seconds": item.next_decision_seconds,
                        "next_decision_uncertainty_seconds": (
                            item.next_decision_uncertainty_seconds
                        ),
                        "checkpoint_cadence_seconds": item.checkpoint_cadence_seconds,
                        "checkpoint_duration_seconds": item.checkpoint_duration_seconds,
                    }
                    for item in value.active
                ],
            }
            for value in devices
        ],
        "admitted": [value.to_dict() for value in admitted],
        "resource_blocked": [value.to_dict() for value in blocked],
        "exploration_evaluations": [value.to_dict() for value in exploration_evaluations],
    }


def _resource_conditioning_summary(resource_root: Path) -> dict[str, Any]:
    """Summarize the final resource-selection condition without refitting scientific evidence."""
    path = resource_root / "admission-decisions.jsonl"
    if not path.is_file() or path.is_symlink():
        return {
            "available": False,
            "reason": "no-resource-admission-history",
            "interpretation": (
                "Scientific evidence was not stratified by resource admission because no "
                "resource-aware placement record was persisted."
            ),
        }
    latest: dict[str, Mapping[str, Any]] = {}
    try:
        with path.open(encoding="utf-8") as stream:
            lines = deque(stream, maxlen=2048)
        for line in lines:
            value = json.loads(line)
            if isinstance(value, Mapping) and value.get("candidate_key"):
                latest[str(value["candidate_key"])] = value
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return {
            "available": False,
            "reason": f"unreadable-resource-admission-history: {type(error).__name__}",
        }
    counts: dict[str, int] = {}
    by_trial: dict[str, dict[str, int]] = {}
    backfills = 0
    for value in latest.values():
        state = str(value.get("state", "unknown"))
        counts[state] = counts.get(state, 0) + 1
        trial = value.get("trial")
        if isinstance(trial, int):
            trial_counts = by_trial.setdefault(str(trial), {})
            trial_counts[state] = trial_counts.get(state, 0) + 1
        backfills += int(bool(value.get("backfill")))
    return {
        "available": True,
        "latest_action_count": len(latest),
        "states": counts,
        "safe_backfill_admissions": backfills,
        "by_trial": by_trial,
        "interpretation": (
            "Observed candidates reflect both scientific ranking and physical feasibility. "
            "RESOURCE_BLOCKED entries are waiting conditions, not negative scientific evidence."
        ),
    }


def _optional_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _stable_resource_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _gpu_run_limit(value: int | Sequence[int], index: int) -> int:
    """Return one device's current packing ceiling from scalar or per-device state."""
    return value if isinstance(value, int) else int(value[index])


def _memory_text(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.1f}{unit}" if unit not in {"B", "KiB"} else f"{amount:.0f}{unit}"
        amount /= 1024
    return f"{value}B"


def _confirmation_backfill_room(
    *,
    parallelism: int,
    remaining_run_allowance: int,
    pending_runs: int,
    queued_confirmation_runs: int,
) -> int:
    """Return lanes confirmation leaves available to the existing scientific dispatcher."""
    occupied_or_reserved = max(0, pending_runs) + max(0, queued_confirmation_runs)
    return max(
        0,
        min(
            remaining_run_allowance - occupied_or_reserved,
            parallelism - occupied_or_reserved,
        ),
    )


def _adaptive_parallelism(
    resources: ResourceRequest,
    policy: AdaptiveSearchPolicy,
    *,
    evidence_runs: int | None = None,
) -> int:
    run_budget = (
        policy.max_runs
        or evidence_runs
        or (
            (policy.candidate_budget or policy.proposal_pool_size) * max(1, policy.min_seeds)
            + policy.confirmation_top_k * len(policy.confirmation_seeds)
        )
    )
    host_ceiling = max(1, min(resources.cpu_cores, run_budget))
    derived = (
        min(host_ceiling, resources.gpu_count * policy.runs_per_gpu)
        if resources.gpu_count and policy.runs_per_gpu is not None
        else host_ceiling
    )
    maximum = min(int(derived), policy.max_parallel) if policy.max_parallel else int(derived)
    return max(1, maximum)


def _adaptive_startup_trial_count(
    policy: AdaptiveSearchPolicy,
    *,
    parallelism: int | None = None,
    candidate_budget: int,
    geometry_required: int | None = None,
) -> int:
    """Compatibility helper for callers that already computed the scientific design size.

    ``parallelism`` is deliberately ignored. New controller code uses :class:`InitialDesignPlan`
    directly; this helper remains only for narrow external tests of the old internal function.
    """
    del parallelism
    requested = policy.startup_trials if policy.startup_trials is not None else geometry_required
    if requested is None:
        raise ValueError("Automatic startup size requires a geometry-derived design plan.")
    return min(candidate_budget, requested)


def _visible_gpu_tokens(gpu_count: int) -> tuple[str, ...]:
    """Return only GPUs inherited from an external allocation, failing closed when absent.

    A command launcher may grant fewer devices than the outer adaptive-study ceiling (for example
    when an opportunistic second GPU is unavailable).  In that mode the controller safely scales
    down to the observed tokens.  Scheduler allocations remain exact contracts.
    """
    from lambdaforge.runtime.EffectiveResourceGrant import parse_visible_gpu_tokens

    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    mode = os.environ.get("LAMBDAFORGE_GPU_ACCESS_MODE", "")
    if gpu_count <= 0:
        return ()
    try:
        parsed = parse_visible_gpu_tokens(raw)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if parsed is not None and len(parsed) == 0:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES is explicitly empty/disabled; refusing to invent or "
            "broaden the allocation. Wait for an authorized GPU grant before retrying."
        )
    if parsed:
        if len(parsed) < gpu_count and mode != "command":
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES grants {len(parsed)} GPU(s), but the Work requests "
                f"{gpu_count}; refusing to invent or broaden the allocation."
            )
        return parsed[:gpu_count]
    if gpu_count > 0 and mode in {"command", "scheduler"}:
        raise RuntimeError(
            f"GPU access mode {mode!r} did not provide CUDA_VISIBLE_DEVICES; refusing to use "
            "unallocated physical GPU indices. Correct the site wrapper/scheduler environment."
        )
    return tuple(str(index) for index in range(gpu_count))


def _configured_gpu_visibility_command() -> tuple[str, ...] | None:
    """Return the configured authoritative ownership probe as validated argv."""
    raw = os.environ.get("LAMBDAFORGE_GPU_VISIBILITY_COMMAND")
    if not raw:
        return None
    try:
        decoded = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(decoded, list)
        or not decoded
        or not all(isinstance(value, str) and value for value in decoded)
    ):
        return None
    return tuple(decoded)


def _current_gpu_grant(initial_tokens: Sequence[str]) -> frozenset[str] | None:
    """Read the site's current allocation without treating physical visibility as ownership.

    ``None`` means that an authoritative probe was not configured or was temporarily
    unavailable.  Callers preserve the last known grant in that case; they never broaden it.
    """
    command = _configured_gpu_visibility_command()
    if command is None:
        return None
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    from lambdaforge.runtime.GPUGrant import intersect_visibility, parse_visibility

    parsed = parse_visibility(completed.stdout)
    if parsed is None:
        return None
    pinned: dict[str, str] = {}
    aliases: dict[str, Sequence[str]] = {}
    if parsed and any(not token.isdigit() for token in parsed):
        try:
            from lambdaforge.runtime.GPUObservation import GPUObservationCache

            snapshot = GPUObservationCache().read()
            for slot, token in enumerate(initial_tokens):
                row = _gpu_observation_slot(snapshot, len(initial_tokens), slot)
                pinned[token] = str(row["uuid"])
                aliases[str(row["uuid"])] = row.get("aliases", ())
        except (OSError, RuntimeError, ValueError, KeyError):
            if any(token.isdigit() for token in initial_tokens):
                return None
    return intersect_visibility(initial_tokens, parsed, uuid_by_token=pinned, aliases=aliases)


def _terminate_revoked_gpu_worker(specification: Mapping[str, Any]) -> None:
    """Terminate only the verified one-Run worker attached to a revoked token."""
    raw = specification.get("hpo_worker_identity_path")
    if raw is None:
        return
    path = Path(str(raw))
    if not path.is_file() or path.is_symlink():
        return
    try:
        psutil = __import__("psutil")
    except ImportError:
        return
    try:
        identity = json.loads(path.read_text(encoding="utf-8"))
        pid = int(identity["pid"])
        controller_pid = int(identity["controller_pid"])
        if controller_pid != os.getpid():
            return
        process = psutil.Process(pid)
        if process.create_time() != float(identity["create_time"]):
            return
        ancestors = {parent.pid for parent in process.parents()}
        if controller_pid not in ancestors:
            return
        owned = [*process.children(recursive=True), process]
        for child in reversed(owned):
            try:
                child.terminate()
            except psutil.Error:
                pass
        _gone, alive = psutil.wait_procs(owned, timeout=2.0)
        for child in alive:
            try:
                child.kill()
            except psutil.Error:
                pass
    except (OSError, ValueError, TypeError, KeyError, psutil.Error):
        return


def _initialize_gpu_worker(slot: str, identity_path: str, controller_pid: int) -> None:
    """Narrow one worker to a token already present in the parent allocation."""
    os.environ["CUDA_VISIBLE_DEVICES"] = slot
    if identity_path:
        atomic_json(
            Path(identity_path),
            {
                "pid": os.getpid(),
                "controller_pid": controller_pid,
                "controller_create_time": __import__("psutil")
                .Process(controller_pid)
                .create_time(),
                "create_time": __import__("psutil").Process().create_time(),
                "process_group": os.getpgrp() if os.name == "posix" else os.getpid(),
                "gpu_token": slot,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )


def _adaptive_run_resources(resources: ResourceRequest, parallelism: int) -> ResourceRequest:
    """Return the first dispatch lease, not a permanent theoretical split.

    Kept as a narrow compatibility helper for callers/tests; subsequent dispatches use
    :class:`HostResourceLease` with the actual resident count.
    """
    return HostResourceLease.allocate(
        resources,
        active_runs=1,
        hard_concurrency_ceiling=parallelism,
    ).resources(resources)


def _apply_host_resource_lease(
    specification: Mapping[str, Any],
    resources: ResourceRequest,
    *,
    active_runs: int,
    parallelism: int,
) -> dict[str, Any]:
    """Attach one dispatch-time host lease to an isolated Run specification."""
    controller_ram = 0
    if resources.ram_bytes:
        try:
            import psutil

            current = psutil.Process()
            try:
                controller_ram = int(current.memory_full_info().pss)
            except (psutil.Error, AttributeError):
                controller_ram = int(current.memory_info().rss)
        except (OSError, psutil.Error):
            pass  # Unknown overhead remains labelled; physical/aggregate checks still apply.
    lease = HostResourceLease.allocate(
        resources,
        active_runs=max(1, active_runs),
        hard_concurrency_ceiling=parallelism,
        controller_memory_bytes=controller_ram,
    )
    value = dict(specification)
    raw_definition = value.get("definition")
    if isinstance(raw_definition, Mapping):
        definition = dict(raw_definition)
        definition["resources"] = lease.resources(resources).to_dict()
        value["definition"] = definition
    value["host_resource_lease"] = lease.to_dict()
    return value




def _execute_adaptive_dispatch(
    specifications: Sequence[dict[str, Any]],
    *,
    resources: ResourceRequest,
    policy: AdaptiveSearchPolicy,
    objective_metric: str,
    objective_mode: str,
    objective: Mapping[str, Any],
    historical_results: Sequence[WorkResult],
    parallelism: int,
    telemetry: StudyTelemetry | None = None,
    on_result: Callable[
        [WorkResult, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
        Sequence[dict[str, Any]],
    ]
    | None = None,
    on_resource_blocked: Callable[
        [Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]],
        Sequence[dict[str, Any]],
    ]
    | None = None,
    on_resource_infeasible: Callable[[Sequence[Mapping[str, Any]], str], Sequence[dict[str, Any]]]
    | None = None,
    on_queued_cancel: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[WorkResult, ...]:
    if not specifications:
        return ()
    control_root = Path(specifications[0]["execution_dir"]) / "hpo-control"
    visible_gpus = _visible_gpu_tokens(resources.gpu_count)
    effective_resources = resources
    effective_parallelism = parallelism
    if resources.gpu_count and len(visible_gpus) < resources.gpu_count:
        effective_resources = replace(resources, gpu_count=len(visible_gpus))
        gpu_ceiling = (
            len(visible_gpus) * policy.runs_per_gpu
            if policy.runs_per_gpu is not None
            else parallelism
        )
        effective_parallelism = min(parallelism, gpu_ceiling)
        print(
            f"[hpo] site granted {len(visible_gpus)} of the requested "
            f"{resources.gpu_count} GPU(s); continuing within the exact inherited allocation "
            f"with at most {effective_parallelism} concurrent Run(s).",
            flush=True,
        )
    prepared: list[dict[str, Any]] = []
    per_run = _adaptive_run_resources(effective_resources, effective_parallelism)

    def prepare_specification(specification: Mapping[str, Any]) -> dict[str, Any]:
        trial = int(specification["trial_index"])
        seed = specification.get("seed")
        token = f"trial-{trial:05d}-seed-{seed if seed is not None else 'none'}"
        metrics = control_root / f"{token}.metrics.jsonl"
        stop = control_root / f"{token}.stop"
        prune_evidence = stop.with_name(stop.name + ".evidence.json")
        checkpoint_manifest = control_root / f"{token}.checkpoint.json"
        checkpoint_request = control_root / f"{token}.resource-checkpoint-request"
        worker_identity = control_root / f"{token}.worker.json"
        raw_fidelity = specification.get("hpo_fidelity")
        continuing = (
            bool(specification.get("hpo_scientific_continuation"))
            or (isinstance(raw_fidelity, Mapping) and int(raw_fidelity.get("current", 0)) > 0)
            or bool(specification.get("hpo_controller_restart"))
        )
        if specification.get("study_recovery"):
            continuing = False
            if specification.get("recovery_checkpoint_root"):
                root = Path(str(specification["recovery_checkpoint_root"]))
                continuing = next(checkpoint_payloads(root), None) is not None
        if not continuing:
            metrics.unlink(missing_ok=True)
            checkpoint_manifest.unlink(missing_ok=True)
            checkpoint_request.unlink(missing_ok=True)
            worker_identity.unlink(missing_ok=True)
        stop.unlink(missing_ok=True)
        prune_evidence.unlink(missing_ok=True)
        value = dict(specification)
        value["hpo_fresh_recovery"] = bool(specification.get("study_recovery") and not continuing)
        definition = dict(value["definition"])
        definition["resources"] = per_run.to_dict()
        value.update(
            {
                "definition": definition,
                "gpu_slot": None,
                "hpo_metrics_path": metrics,
                "hpo_stop_path": stop,
                "hpo_checkpoint_manifest_path": checkpoint_manifest,
                "hpo_checkpoint_request_path": checkpoint_request,
                "hpo_worker_identity_path": worker_identity,
            }
        )
        raw_objective = specification["definition"].get("objective")
        if isinstance(raw_objective, Mapping) and (
            "metric" in raw_objective or "metrics" in raw_objective
        ):
            value["hpo_objective"] = objective_metric
            value["hpo_objective_config"] = dict(raw_objective)
        return value

    prepared.extend(prepare_specification(value) for value in specifications)

    def dispatch_refill(
        result: WorkResult,
        queued: Sequence[Mapping[str, Any]],
        pending: Sequence[Mapping[str, Any]],
    ) -> Sequence[dict[str, Any]]:
        if on_result is None:
            return ()
        return tuple(prepare_specification(value) for value in on_result(result, queued, pending))

    def dispatch_resource_frontier(
        queued: Sequence[Mapping[str, Any]],
        pending: Sequence[Mapping[str, Any]],
    ) -> Sequence[dict[str, Any]]:
        if on_resource_blocked is None:
            return ()
        return tuple(prepare_specification(value) for value in on_resource_blocked(queued, pending))

    def dispatch_resource_replacement(
        infeasible: Sequence[Mapping[str, Any]], reason: str
    ) -> Sequence[dict[str, Any]]:
        if on_resource_infeasible is None:
            return ()
        return tuple(
            prepare_specification(value) for value in on_resource_infeasible(infeasible, reason)
        )

    results: list[WorkResult] = []
    executors: list[ProcessPoolExecutor] = []
    try:
        if resources.gpu_count:
            _execute_gpu_admitted_runs(
                prepared,
                resources=effective_resources,
                policy=policy,
                parallelism=effective_parallelism,
                visible_gpus=visible_gpus,
                objective_metric=objective_metric,
                objective_mode=objective_mode,
                objective=objective,
                historical_results=historical_results,
                telemetry=telemetry,
                results=results,
                executors=executors,
                on_result=dispatch_refill if on_result is not None else None,
                on_resource_blocked=(
                    dispatch_resource_frontier if on_resource_blocked is not None else None
                ),
                on_resource_infeasible=(
                    dispatch_resource_replacement if on_resource_infeasible is not None else None
                ),
                on_queued_cancel=on_queued_cancel,
            )
        else:
            _execute_cpu_isolated_runs(
                prepared,
                resources=resources,
                policy=policy,
                parallelism=parallelism,
                objective_metric=objective_metric,
                objective_mode=objective_mode,
                objective=objective,
                historical_results=historical_results,
                telemetry=telemetry,
                results=results,
                executors=executors,
                on_result=dispatch_refill if on_result is not None else None,
                on_queued_cancel=on_queued_cancel,
            )
    finally:
        for pool in executors:
            pool.shutdown(wait=True, cancel_futures=True)
        if telemetry is not None:
            telemetry.refresh()
    return tuple(results)

__all__ = ['_GPU_BOUND_IDENTITIES', '_adaptive_parallelism', '_adaptive_run_resources', '_adaptive_startup_trial_count', '_admissible_gpu_slots', '_apply_host_resource_lease', '_configured_gpu_visibility_command', '_confirmation_backfill_room', '_controller_failure_result', '_current_gpu_grant', '_descendant_pids', '_execute_cpu_isolated_runs', '_execute_gpu_admitted_runs', '_gpu_admission_diagnostics', '_gpu_compute_activity', '_gpu_hardware_labels', '_gpu_memory_inventory', '_gpu_observation_slot', '_gpu_process_memory', '_gpu_run_limit', '_initial_gpu_memory_inventory', '_initialize_gpu_worker', '_is_gpu_memory_failure', '_launch_gpu_run', '_memory_text', '_new_retry', '_optional_int', '_persist_host_resource_snapshot', '_placement_oom_evidence', '_process_tree_host_snapshot', '_read_live_resource_snapshot', '_rebalance_host_cpu_leases', '_refresh_gpu_memory_inventory', '_resource_action_is_device_infeasible', '_resource_actions', '_resource_admission_diagnostics', '_resource_conditioning_summary', '_resource_device_states', '_resource_frontier_identity', '_resource_frontier_room', '_resource_frontier_state', '_resource_metric_evidence', '_resource_observation_for_result', '_resource_runtime_fingerprints', '_resource_time_to_peak', '_retry_failed_result', '_retry_specification', '_stable_resource_digest', '_terminate_revoked_gpu_worker', '_update_active_resource_commitments', '_validate_gpu_memory_capacity', '_visible_gpu_tokens']
