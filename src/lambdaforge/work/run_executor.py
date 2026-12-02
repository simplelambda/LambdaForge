"""Single-Run WorkRuntime execution, output collection, and evidence commitment."""


from __future__ import annotations

import gc
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lambdaforge.diagnostics.models import LambdaForgeError
from lambdaforge.EnvironmentManifest import EnvironmentManifest
from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.hpo.AdaptiveSearch import AdaptiveSearchPolicy
from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
from lambdaforge.work.cache import WorkCache
from lambdaforge.work.checkpoints import CheckpointCollection, checkpoint_payloads
from lambdaforge.work.config import RunDefinition, import_work_class
from lambdaforge.work.input_serialization import (
    _code_identity,
    _project_root,
    _resolve_inputs,
    _seed,
    _Tee,
    _work_resources,
)
from lambdaforge.work.models import (
    WorkConfiguration,
    WorkFidelity,
    WorkResult,
    WorkTrial,
    atomic_json,
)
from lambdaforge.work.paths import WorkPathContext
from lambdaforge.work.pruning_evidence import (
    _adopt_hpo_objective,
    _adopt_training_metrics,
    _objective_history,
    _objective_observation,
    _prune_reason,
    _run_termination,
    _scoped_environment,
)
from lambdaforge.work.recovery_dependencies import recovery_namespaces
from lambdaforge.work.RecoveryAllocationGuard import original_guard_values
from lambdaforge.work.runtime import WorkRuntime
from lambdaforge.work.study import StudyTelemetry


def _bounded_objective_range(objective: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return the fixed utility range used by sequential sweep inference."""
    if isinstance(objective.get("metrics"), Mapping):
        return (0.0, 1.0)
    raw = objective.get("range")
    if (
        isinstance(raw, Sequence)
        and not isinstance(raw, str | bytes)
        and len(raw) == 2
        and all(isinstance(value, int | float) and not isinstance(value, bool) for value in raw)
    ):
        low, high = float(raw[0]), float(raw[1])
        if math.isfinite(low) and math.isfinite(high) and low < high:
            return (low, high)
    return None


def _execute_run(specification: Mapping[str, Any]) -> WorkResult:
    """Apply process-local HPO/GPU context and execute one isolated Run."""
    environment: dict[str, str] = {}
    gpu_slot = specification.get("gpu_slot")
    if gpu_slot is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
    metrics_path = specification.get("hpo_metrics_path")
    stop_path = specification.get("hpo_stop_path")
    objective = specification.get("hpo_objective")
    objective_config = specification.get("hpo_objective_config")
    if metrics_path is not None:
        environment["LAMBDAFORGE_HPO_METRICS_PATH"] = str(metrics_path)
    if stop_path is not None:
        environment["LAMBDAFORGE_STOP_REQUEST_PATH"] = str(stop_path)
    if objective is not None:
        environment["LAMBDAFORGE_HPO_OBJECTIVE"] = str(objective)
    if isinstance(objective_config, Mapping):
        environment["LAMBDAFORGE_HPO_OBJECTIVE_CONFIG"] = json.dumps(
            objective_config, sort_keys=True, separators=(",", ":")
        )
    semaphore = specification.get("gpu_semaphore")
    if semaphore is not None:
        semaphore.acquire()
    try:
        with _scoped_environment(environment):
            try:
                if metrics_path is not None and multiprocessing.parent_process() is not None:
                    # The Job's native thread budget is aggregate, not a budget for every Run.
                    # Only fresh adaptive children may alter process-wide native thread pools.
                    from lambdaforge.runtime.ProcessGuard import ProcessGuard

                    cpu = int(specification["definition"]["resources"]["cpu_cores"])
                    ProcessGuard().configure_cpu_thread_limits(
                        torch_threads=max(1, cpu), interop_threads=1, override_env=True
                    )
                return _execute_run_inner(specification)
            except BaseException as error:
                telemetry = (
                    StudyTelemetry.from_environment()
                    if specification["definition"].get("study_expected") is True
                    else None
                )
                if telemetry is not None:
                    telemetry.run_crashed(specification, error)
                raise
    finally:
        if gpu_slot is not None:
            _release_unused_cuda_cache()
        if semaphore is not None:
            semaphore.release()


def _evidence_requirement_record(
    specification: Mapping[str, Any], *, kind: str, required: bool
) -> dict[str, Any]:
    """Return one transport-safe evidence identity for telemetry and restart."""
    raw_fidelity = specification.get("hpo_fidelity")
    fidelity = int(raw_fidelity.get("target", 0)) if isinstance(raw_fidelity, Mapping) else None
    candidate = int(specification["trial_index"])
    seed = specification.get("seed")
    phase = str(specification.get("hpo_phase", "search"))
    seed_token = "none" if seed is None else str(seed)
    fidelity_token = "none" if fidelity is None else str(fidelity)
    return {
        "key": (f"candidate-{candidate}:seed-{seed_token}:{phase}:fidelity-{fidelity_token}"),
        "candidate": candidate,
        "seed": seed,
        "phase": phase,
        "fidelity": fidelity,
        "kind": kind,
        "required": required,
        "state": "PLANNED",
    }


def _release_unused_cuda_cache() -> None:
    """Return one finished packed Run's unused allocator cache to its GPU."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        # Cleanup must never replace the scientific Run outcome.  The next
        # admission/launch still fails normally if the CUDA runtime is unhealthy.
        return


def _execute_run_inner(specification: Mapping[str, Any]) -> WorkResult:
    definition_value = specification["definition"]
    raw_policy = definition_value.get("search_policy")
    definition = RunDefinition(
        str(definition_value["name"]),
        str(definition_value["work_class"]),
        {},
        ResourceRequest.from_mapping(definition_value["resources"]),
        objective=definition_value.get("objective") or None,
        search_policy=(
            AdaptiveSearchPolicy.from_search(raw_policy)
            if isinstance(raw_policy, Mapping)
            else None
        ),
        study_expected=bool(definition_value.get("study_expected", False)),
    )
    source = Path(specification["source"])
    execution_dir = Path(specification["execution_dir"])
    project_root = _project_root(source.parent)
    parameters, inputs, identity_parameters = _resolve_inputs(
        specification["parameters"],
        source.parent,
        bindings=specification.get("recovery_file_bindings"),
    )
    operational_recovery = specification.get("operational_recovery", {})
    if operational_recovery and operational_recovery.get("contract") != "study-concurrency-v1":
        if not specification.get("study_recovery") or not specification.get("recovery_run_id"):
            raise ValueError(
                "Operational allocation controls require an owned recovered single Run."
            )
        identity_parameters = original_guard_values(identity_parameters, operational_recovery)
    seed = specification["seed"]
    trial_index = int(specification["trial_index"])
    code_identity = _code_identity(project_root)
    identity = ScientificIdentity.from_payload(
        {
            "identity_version": 1,
            "work_class": definition.work_class,
            "code": code_identity,
            "parameters": identity_parameters,
            "inputs": [value.identity_dict() for value in inputs.values()],
            "seed": seed,
            "trial_parameters": dict(specification.get("trial_parameters", {})),
        }
    ).digest
    run_id = f"run-{identity.removeprefix('sha256:')[:20]}"
    if specification.get("study_recovery") and specification.get("recovery_run_id"):
        preserved_id = str(specification["recovery_run_id"])
        if not re.fullmatch(r"run-[0-9a-f]{20}", preserved_id):
            raise ValueError("Unsafe recovered logical Run identity.")
        run_id = preserved_id
    run_root = execution_dir / "runs" / run_id
    checkpoint_root = run_root / "checkpoints"
    recovery_checkpoint = specification.get("recovery_checkpoint_root")
    if recovery_checkpoint is not None:
        checkpoint_root = Path(str(recovery_checkpoint))
        if (
            not checkpoint_root.is_relative_to(execution_dir / "runs")
            or checkpoint_root.resolve() != checkpoint_root
            or checkpoint_root.is_symlink()
        ):
            raise ValueError("Recovery checkpoint is outside the owned execution.")
    if specification["restart"] and checkpoint_root.exists():
        if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
            raise RuntimeError(f"Unsafe checkpoint root: {checkpoint_root}")
        shutil.rmtree(checkpoint_root)
    attempts = run_root / "attempts"
    attempt_number = 1 + max(
        (
            int(path.name.removeprefix("attempt-"))
            for path in attempts.glob("attempt-*")
            if path.name.removeprefix("attempt-").isdigit()
        ),
        default=0,
    )
    attempt_id = f"attempt-{attempt_number:04d}"
    run_dir = attempts / attempt_id
    run_dir.mkdir(parents=True, exist_ok=False)
    temp_dir = run_dir / "tmp"
    temp_dir.mkdir()
    checkpoints = CheckpointCollection(
        checkpoint_root,
        owner={
            "execution_id": str(specification["execution_id"]),
            "run_id": run_id,
            "attempt_id": attempt_id,
            "scientific_identity": identity,
        },
    )
    # Publish the scientific request before user code starts. A killed first Attempt has
    # no result yet, but recovery must still identify its exact logical evidence cell.
    atomic_json(
        run_dir / "request.json",
        {
            "execution_id": str(specification["execution_id"]),
            "name": definition.name,
            "work_class": definition.work_class,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "run_dir": str(run_dir),
            "parameters": identity_parameters,
            "seed": seed,
            "trial": {"index": trial_index},
            "operational_recovery": dict(operational_recovery),
            "effective_parameters": specification["parameters"],
            "seed_metadata": specification.get("seed_metadata"),
        },
    )
    resource_heartbeat_path = run_dir / "resource-heartbeat.json"
    atomic_json(
        resource_heartbeat_path,
        {
            "pid": os.getpid(),
            "run_id": run_id,
            "attempt_id": attempt_id,
            "phase": "startup",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    raw_checkpoint_manifest = specification.get("hpo_checkpoint_manifest_path")
    if raw_checkpoint_manifest is not None:
        atomic_json(
            Path(str(raw_checkpoint_manifest)),
            {
                "checkpoint_root": str(checkpoint_root.resolve()),
                "run_id": run_id,
                "attempt_id": attempt_id,
                "run_dir": str(run_dir.resolve()),
                "resource_heartbeat": str(resource_heartbeat_path.resolve()),
                "pid": os.getpid(),
                "controller_pid": specification.get("resource_controller_pid"),
                "gpu_token": specification.get("gpu_slot"),
                "gpu_index": specification.get("gpu_index"),
            },
        )
    resuming = next(checkpoint_payloads(checkpoint_root), None) is not None
    resources = _work_resources(definition.resources.to_dict())
    config_view = WorkConfiguration(
        definition.name,
        definition.work_class,
        parameters,
        resources,
    )
    trial_parameters = dict(specification.get("trial_parameters", {}))
    trial = (
        WorkTrial(trial_index, trial_parameters)
        if bool(definition_value.get("has_variants", False))
        else None
    )
    raw_fidelity = specification.get("hpo_fidelity")
    fidelity = (
        WorkFidelity(
            int(raw_fidelity["current"]),
            int(raw_fidelity["target"]),
            int(raw_fidelity["maximum"]),
        )
        if isinstance(raw_fidelity, Mapping)
        else None
    )
    runtime = WorkRuntime(
        config_view,
        inputs,
        resources,
        run_dir,
        temp_dir,
        project_root,
        checkpoints,
        WorkCache(
            Path(os.environ.get("LAMBDAFORGE_CACHE_ROOT", project_root / ".lambdaforge" / "cache"))
            / "work"
            / identity.removeprefix("sha256:"),
            hold_gc_lease=True,
            recovery_roots=tuple(
                Path(os.environ.get("LAMBDAFORGE_CACHE_ROOT", project_root / ".lambdaforge/cache"))
                / "work"
                / namespace
                for namespace in recovery_namespaces(run_root)
            )
            if specification.get("study_recovery")
            else (),
            recovering=bool(specification.get("study_recovery")),
            dependency_root=checkpoint_root,
        ),
        seed,
        trial,
        fidelity,
        resuming,
        identity,
        str(specification["execution_id"]),
        run_id,
        attempt_id,
        WorkPathContext.load(source),
        code_identity=code_identity,
        granted_gpu_tokens=(
            (str(specification["gpu_slot"]),) if specification.get("gpu_slot") else None
        ),
        strict_resources=bool(
            specification.get("strict_resources")
            or os.environ.get("LAMBDAFORGE_STRICT_RESOURCES", "").strip().lower()
            in {"1", "true", "yes"}
        ),
    )
    training_metrics_path = run_dir / "training-metrics.jsonl"
    atomic_json(
        run_dir / "cache-namespace.json",
        {
            "execution_id": str(specification["execution_id"]),
            "run_id": run_id,
            "cache_namespace": identity.removeprefix("sha256:"),
        },
    )
    telemetry = StudyTelemetry.from_environment() if definition.study_expected else None
    if telemetry is not None:
        telemetry.run_started(
            specification,
            run_dir=run_dir,
            metrics_path=run_dir / "metrics.jsonl",
            training_metrics_path=training_metrics_path,
        )
    created = datetime.now(timezone.utc)
    started = datetime.now(timezone.utc)
    started_clock = time.perf_counter()
    status = "succeeded"
    primary: Any = None
    failure: Mapping[str, Any] | None = None
    try:
        for input_name, recorded_input in inputs.items():
            if recorded_input.kind == "product":
                from lambdaforge.products.registry import ProductRegistry

                ProductRegistry(recorded_input.path.parents[2]).record_consumer(
                    recorded_input.logical_source,
                    {
                        "execution_id": str(specification["execution_id"]),
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "input": input_name,
                        "scientific_fingerprint": identity,
                    },
                )
        run_environment = {
            "LAMBDAFORGE_TRAINING_METRICS_PATH": str(training_metrics_path),
            "LAMBDAFORGE_PROGRESS_PATH": str(run_dir / "progress.json"),
            "LAMBDAFORGE_RESOURCE_HEARTBEAT_PATH": str(resource_heartbeat_path),
        }
        raw_resource_checkpoint_request = specification.get("hpo_checkpoint_request_path")
        if raw_resource_checkpoint_request is not None:
            run_environment.update(
                {
                    "LAMBDAFORGE_RESOURCE_CHECKPOINT_REQUEST_PATH": str(
                        raw_resource_checkpoint_request
                    ),
                    "LAMBDAFORGE_RESOURCE_CHECKPOINT_DIR": str(
                        checkpoint_root / "resource-admission"
                    ),
                }
            )
        if fidelity is not None:
            run_environment.update(
                {
                    "LAMBDAFORGE_FIDELITY_CURRENT": str(fidelity.current),
                    "LAMBDAFORGE_FIDELITY_TARGET": str(fidelity.target),
                    "LAMBDAFORGE_FIDELITY_MAX": str(fidelity.maximum),
                    "LAMBDAFORGE_HPO_CHECKPOINT_DIR": str(checkpoint_root / "lightning"),
                }
            )
        with _scoped_environment(run_environment):
            environment = EnvironmentManifest.capture(project_root)
            environment.write(run_dir / "environment.json")
            target = import_work_class(definition.work_class)
            instance = target()
            instance._bind(runtime)
            _seed(seed)
            with (run_dir / "work.log").open("a", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(_Tee(log, sys.stdout)), redirect_stderr(_Tee(log, sys.stderr)):
                    primary = instance.run(**parameters)
        json.dumps(primary, allow_nan=False)
        _adopt_training_metrics(runtime, training_metrics_path)
        _adopt_hpo_objective(runtime)
        runtime.outputs.finalize()
    except BaseException as error:
        status = "failed"
        # A rejected return value must not leak into the durable result envelope. This
        # matters for values such as JSON's non-standard NaN and Infinity extensions.
        primary = None
        failure = {
            "type": type(error).__name__,
            "exception_types": [base.__name__ for base in type(error).__mro__[:16]],
            "message": str(error),
            "phase": "run work",
            "errno": error.errno if isinstance(error, OSError) else None,
            "traceback": traceback.format_exc(),
        }
        if isinstance(error, LambdaForgeError):
            failure["diagnostic"] = error.diagnostic.to_dict()
        from lambdaforge.diagnostics import work_failure_diagnostic

        failure = {
            **failure,
            "diagnostic": work_failure_diagnostic(
                name=definition.name,
                source=source,
                error=failure,
                run_dir=run_dir,
            ).to_dict(),
        }
    finally:
        # The initial manifest guarantees a record even if Work construction fails. Re-capturing
        # here adds only external tools that the Work actually required or executed.
        try:
            EnvironmentManifest.capture(
                project_root,
                external_tools=runtime.tools.provenance,
            ).write(run_dir / "environment.json")
        except Exception:
            pass
        if temp_dir.exists() and temp_dir.is_dir() and not temp_dir.is_symlink():
            shutil.rmtree(temp_dir)
        runtime.cache.close()
    finished = datetime.now(timezone.utc)
    objective_observation = _objective_observation(
        definition.objective,
        paths=(run_dir / "metrics.jsonl", training_metrics_path),
        fallback=runtime.metrics.latest,
    )
    stop_path = (
        Path(str(specification["hpo_stop_path"])) if specification.get("hpo_stop_path") else None
    )
    termination_type, termination = _run_termination(
        status=status,
        failure=failure,
        stop_path=stop_path,
        completed_step=(
            max(
                (
                    step
                    for step, _value in _objective_history(
                        Path(str(specification["hpo_metrics_path"])),
                        str(specification.get("hpo_objective", "")),
                    )
                ),
                default=None,
            )
            if specification.get("hpo_metrics_path") and specification.get("hpo_objective")
            else None
        ),
        target_step=fidelity.target if fidelity is not None else None,
    )
    if specification.get("study_recovery"):
        termination = {
            **dict(termination),
            "recovery_checkpoint_root": str(checkpoint_root),
            "operational_recovery": dict(operational_recovery),
        }
    if specification.get("hpo_scientific_continuation"):
        termination = {
            **dict(termination),
            "scientific_continuation": True,
            "original_prune": dict(specification.get("hpo_original_prune", {})),
            "evidence_required": bool(specification.get("evidence_required")),
            "evidence_requirement": (
                dict(specification["evidence_requirement"])
                if isinstance(specification.get("evidence_requirement"), Mapping)
                else None
            ),
            "target_questions": list(specification.get("hpo_target_questions", ())),
            "checkpoint_used": resuming,
        }
    if specification.get("resumed_after_resource_failure"):
        termination = {
            **dict(termination),
            "resumed_after_resource_failure": True,
            "checkpoint_used": resuming,
            "resource_recovery_attempt": int(specification.get("resource_recovery", 1)),
        }
    result = WorkResult(
        definition.name,
        definition.work_class,
        str(specification["execution_id"]),
        run_id,
        attempt_id,
        attempt_number,
        identity,
        status,
        run_dir,
        created.isoformat(),
        started.isoformat(),
        finished.isoformat(),
        time.perf_counter() - started_clock,
        seed,
        {"index": trial.index, "parameters": dict(trial.parameters)} if trial else None,
        identity_parameters,
        tuple(inputs.values()),
        resources,
        primary,
        runtime.outputs.values,
        runtime.metrics.latest,
        runtime.metrics.count,
        runtime.outputs.artifacts,
        runtime.outputs.datasets,
        failure=failure,
        resumed_from_checkpoint=resuming,
        job_id=os.environ.get("LAMBDAFORGE_JOB_ID"),
        pruned=termination_type == "performance_pruned",
        prune_reason=(
            _prune_reason(Path(str(specification["hpo_stop_path"])))
            if termination_type == "performance_pruned"
            and specification.get("hpo_stop_path")
            and Path(str(specification["hpo_stop_path"])).is_file()
            else None
        ),
        gpu_index=(
            int(specification["gpu_index"]) if specification.get("gpu_index") is not None else None
        ),
        gpu_token=(
            str(specification["gpu_slot"]) if specification.get("gpu_slot") is not None else None
        ),
        study_phase=str(specification.get("hpo_phase", "search")),
        fidelity=(
            {
                "current": fidelity.current,
                "target": fidelity.target,
                "maximum": fidelity.maximum,
            }
            if fidelity is not None
            else None
        ),
        objective_observation=objective_observation,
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
    if telemetry is not None:
        telemetry.run_finished(specification, result)
    return result


__all__ = ['_bounded_objective_range', '_evidence_requirement_record', '_execute_run', '_execute_run_inner', '_release_unused_cuda_cache']
