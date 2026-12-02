"""Plan and execute the single Work runtime without historical execution adapters."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import tomli

from lambdaforge._version import VERSION
from lambdaforge.data.DatasetResolver import DatasetResolver
from lambdaforge.diagnostics.failure import classify_failure
from lambdaforge.diagnostics.models import LambdaForgeError
from lambdaforge.EnvironmentManifest import EnvironmentManifest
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
from lambdaforge.hpo.AdaptiveSampler import AdaptiveSampler, CandidateObservation
from lambdaforge.hpo.AdaptiveSearch import AdaptiveSearchPolicy
from lambdaforge.hpo.AdaptiveStatistics import AdaptiveSeedRacer
from lambdaforge.hpo.BayesianSampler import BayesianSampler
from lambdaforge.hpo.CandidateGenerator import DeterministicCandidateGenerator
from lambdaforge.hpo.CurveEvidence import CompletedCurve, audit_pruner, predict_curve
from lambdaforge.hpo.HostResources import HostResourceLease
from lambdaforge.hpo.InitialDesign import AnchorState, CoverageState, InitialDesignPlanner
from lambdaforge.hpo.ObjectiveUtility import (
    ObjectiveUtility,
    aggregate_constraint,
    constraint_satisfied,
    pareto_front,
)
from lambdaforge.hpo.ParameterSpace import ParameterSpace
from lambdaforge.hpo.ScientificDesign import (
    ExperimentalDesignPolicy,
    ScientificQuestionAnalyzer,
    SeedNoiseModel,
)
from lambdaforge.hpo.SequentialSweep import PairedSweepSequentialAnalyzer
from lambdaforge.hpo.SurvivalModel import (
    SurvivalAcquisitionPolicy,
    SurvivalModel,
    SurvivalObservation,
)
from lambdaforge.reproducibility.CodeIdentity import CodeIdentity
from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
from lambdaforge.reproducibility.SeedProvider import ProjectSeedStream
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
from lambdaforge.runtime.SharedGPUAdmission import shared_gpu_launch
from lambdaforge.work.atomic import atomic_write_text
from lambdaforge.work.cache import WorkCache
from lambdaforge.work.checkpoints import CheckpointCollection, checkpoint_payloads
from lambdaforge.work.config import RunDefinition, WorkConfig, import_work_class
from lambdaforge.work.dataset_inputs import (
    DatasetLookup,
    dataset_reference,
    dataset_registry,
    registered_dataset_id,
    verify_dataset_pin,
)
from lambdaforge.work.design import ExecutionPolicy, StudyConvergenceState
from lambdaforge.work.dispatcher import StudyDispatcher
from lambdaforge.work.managed import (
    CANONICAL_FINGERPRINT_ALGORITHM,
    LEGACY_FINGERPRINT_ALGORITHM,
    canonical_fingerprint,
    fingerprint,
)
from lambdaforge.work.models import (
    WorkConfiguration,
    WorkFidelity,
    WorkInput,
    WorkResources,
    WorkResult,
    WorkTrial,
    atomic_json,
)
from lambdaforge.work.paths import WorkPathContext
from lambdaforge.work.recovery import (
    fixed_inventory,
    fixed_requirements,
    latest_outcomes,
    read_owned_json,
    restore_seed_context,
    sequential_execution,
    sequential_inventory,
    validate_execution,
    validate_recovery_configuration,
)
from lambdaforge.work.recovery_dependencies import recovery_dependency_preview, recovery_namespaces
from lambdaforge.work.RecoveryAllocationGuard import original_guard_values
from lambdaforge.work.retention import compact_attempt
from lambdaforge.work.runtime import WorkRuntime
from lambdaforge.work.state import StudyState, execution_evidence
from lambdaforge.work.study import StudyTelemetry, study_run_key


from lambdaforge.work.execution_plan import WorkExecutionPlan, WorkExecutionResult  # noqa: E402

from lambdaforge.work.input_serialization import (
    _Tee,
    _bound_path_fingerprint,
    _code_identity,
    _config_source,
    _consumer_package,
    _expanded_variants,
    _identity_values,
    _path_fingerprint,
    _project_root,
    _resolve_inputs,
    _resolve_references,
    _seed,
    _work_resources,
    _work_result_from_mapping,
)
from lambdaforge.work.pruning_evidence import (
    _PRUNER_AUDIT_CACHE,
    _PRUNER_MIN_CALIBRATION_CANDIDATES,
    _active_checkpoint_available,
    _adopt_hpo_objective,
    _adopt_training_metrics,
    _cancel_queued_pruned_candidates,
    _candidate_constraints,
    _candidate_observations,
    _candidate_score,
    _candidate_values_by_rung,
    _constraint_satisfied,
    _objective_history,
    _objective_observation,
    _performance_pruning_protected,
    _prune_reason,
    _pruner_calibration,
    _request_early_stops,
    _request_scheduler_preemption,
    _result_checkpoint_available,
    _result_objective,
    _run_termination,
    _sample_uncertainty,
    _scoped_environment,
    _utility_history,
)
from lambdaforge.work.run_executor import (
    _bounded_objective_range,
    _evidence_requirement_record,
    _execute_run,
    _execute_run_inner,
    _release_unused_cuda_cache,
)
from lambdaforge.work.resource_scheduler import (
    _GPU_ADMISSION_POLL_SECONDS,
    _GPU_BOUND_IDENTITIES,
    _GPU_LAUNCH_STAGGER_SECONDS,
    _GPU_PROBE_FAILURE_LIMIT,
    _GPU_RESOURCE_SAMPLE_SECONDS,
    _GPU_WAIT_LOG_SECONDS,
    _HOST_HISTORY_COMPACT_BYTES,
    _HOST_HISTORY_LIMIT,
    _adaptive_parallelism,
    _adaptive_run_resources,
    _adaptive_startup_trial_count,
    _admissible_gpu_slots,
    _apply_host_resource_lease,
    _configured_gpu_visibility_command,
    _confirmation_backfill_room,
    _controller_failure_result,
    _current_gpu_grant,
    _descendant_pids,
    _execute_adaptive_dispatch,
    _execute_cpu_isolated_runs,
    _execute_gpu_admitted_runs,
    _gpu_admission_diagnostics,
    _gpu_compute_activity,
    _gpu_hardware_labels,
    _gpu_memory_inventory,
    _gpu_observation_slot,
    _gpu_process_memory,
    _gpu_run_limit,
    _initial_gpu_memory_inventory,
    _initialize_gpu_worker,
    _is_gpu_memory_failure,
    _launch_gpu_run,
    _memory_text,
    _new_retry,
    _optional_int,
    _persist_host_resource_snapshot,
    _placement_oom_evidence,
    _process_tree_host_snapshot,
    _read_live_resource_snapshot,
    _rebalance_host_cpu_leases,
    _refresh_gpu_memory_inventory,
    _resource_action_is_device_infeasible,
    _resource_actions,
    _resource_admission_diagnostics,
    _resource_conditioning_summary,
    _resource_device_states,
    _resource_frontier_identity,
    _resource_frontier_room,
    _resource_frontier_state,
    _resource_metric_evidence,
    _resource_observation_for_result,
    _resource_runtime_fingerprints,
    _resource_time_to_peak,
    _retry_failed_result,
    _retry_specification,
    _stable_resource_digest,
    _terminate_revoked_gpu_worker,
    _update_active_resource_commitments,
    _validate_gpu_memory_capacity,
    _visible_gpu_tokens,
)
from lambdaforge.work.adaptive_study import (
    AdaptiveBudgetTracker,
    AdaptiveControllerStateStore,
    AdaptiveStudyController,
    _execute_adaptive_group,
)
from lambdaforge.work.fixed_executor import (
    _execute_fixed_evidence_group,
    _execute_group,
    _validate_fixed_recovery,
    _validate_sequential_recovery,
)




class WorkRunner:
    """Establish runtime, invoke Work.run and finalize owned scientific evidence."""

    def __init__(
        self, *, dispatcher: StudyDispatcher | None = None, execution_root: Path | None = None
    ) -> None:
        self._dispatcher = dispatcher
        # Operational namespace only; the exact native scientific/Execution identities do not
        # change. An external owner must not reuse unrelated local or another Fleet's paths.
        self._execution_root_override = execution_root.resolve() if execution_root else None

    def plan(
        self,
        config: WorkConfig,
        *,
        rerun: bool = False,
        dataset_lookup: DatasetLookup | None = None,
    ) -> WorkExecutionPlan:
        """Resolve expansion/identity without constructing a Work or creating state."""
        source = self._source(config)
        self._verify_shared_bundle_inputs(source)
        study_identity = self._study_identity(config, dataset_lookup=dataset_lookup)
        execution_id = self._execution_id(study_identity, rerun=rerun)
        execution_dir = (
            self._execution_root_override or self._execution_root(source, config.name)
        ) / execution_id
        levels: list[tuple[Mapping[str, Any], ...]] = []
        for level in config.levels:
            planned = []
            for definition in level.runs:
                for index, variant, seed in self._expanded(definition):
                    planned.append(
                        {
                            "name": definition.name,
                            "class": definition.work_class,
                            "seed": seed,
                            "seed_metadata": self._seed_metadata(definition, seed),
                            "trial": index,
                            "parameters": {**dict(definition.parameters), **dict(variant)},
                            "resources": definition.resources.to_dict(),
                            "search": (
                                definition.search_policy.to_dict()
                                if definition.search_policy is not None
                                else (
                                    {
                                        "strategy": "fixed",
                                        "design": definition.study_design.to_dict(),
                                    }
                                    if definition.study_design is not None
                                    else None
                                )
                            ),
                            "execution": definition.execution_policy.to_dict(),
                        }
                    )
            levels.append(tuple(planned))
        existing = execution_dir / "result.json"
        if (execution_dir / "import.json").exists() or (execution_dir / "import.json").is_symlink():
            raise ValueError(
                "This Execution is imported portable evidence, not an executable workspace. "
                "Use --rerun for deliberate new science, not implicit imported recovery."
            )
        reusable = False
        if existing.is_file() and not rerun:
            try:
                reusable = (
                    json.loads(existing.read_text(encoding="utf-8")).get("status") == "succeeded"
                )
            except (OSError, ValueError, TypeError):
                reusable = False
        return WorkExecutionPlan(
            config.name,
            source,
            execution_id,
            study_identity,
            tuple(levels),
            config.resources.to_dict(),
            reusable,
            config.preflight(),
        )

    @staticmethod
    def _verify_shared_bundle_inputs(source: Path) -> None:
        """Recheck controller-declared shared bytes immediately before Work planning."""
        marker = source.parent / ".lambdaforge-shared-inputs.json"
        if not marker.exists():
            return
        if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 1024 * 1024:
            raise ValueError(f"Invalid shared-input identity file: {marker}")
        try:
            values = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid shared-input identity file: {marker}") from error
        if not isinstance(values, list):
            raise ValueError(f"Invalid shared-input identity file: {marker}")
        for value in values:
            if not isinstance(value, dict):
                raise ValueError(f"Invalid shared-input identity file: {marker}")
            path = Path(str(value.get("remote_path", "")))
            if not path.is_absolute():
                raise ValueError(f"Invalid shared-input identity file: {marker}")
            try:
                algorithm = str(value.get("fingerprint_algorithm", LEGACY_FINGERPRINT_ALGORITHM))
                if algorithm not in {
                    LEGACY_FINGERPRINT_ALGORITHM,
                    CANONICAL_FINGERPRINT_ALGORITHM,
                }:
                    raise ValueError(f"unsupported fingerprint algorithm {algorithm!r}")
                digest, size = (
                    canonical_fingerprint(path)
                    if algorithm == CANONICAL_FINGERPRINT_ALGORITHM
                    else fingerprint(path)
                )
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"Shared project input {value.get('configured')!r} is not usable at {path}: "
                    f"{error}"
                ) from error
            kind = "file" if path.is_file() else "directory"
            observed = {"kind": kind, "sha256": digest, "size_bytes": size}
            differences = [
                f"{field} expected={value.get(field)!r} observed={observed[field]!r}"
                for field in observed
                if value.get(field) != observed[field]
            ]
            if differences:
                raise ValueError(
                    f"Shared project input {value.get('configured')!r} changed before execution "
                    f"at {path}: {'; '.join(differences)}. Synchronize the mirror and retry."
                )

    def run(
        self,
        config: WorkConfig,
        *,
        dry_run: bool = False,
        rerun: bool = False,
        restart: bool = False,
        resume_execution: Path | None = None,
        resume_study_path: Path | None = None,
        accept_code_change: bool = False,
        accept_operational_changes: bool = False,
    ) -> WorkExecutionPlan | WorkExecutionResult:
        """Execute sequential levels and process-isolated parallel Work Runs."""
        if self._dispatcher is not None and (
            len(config.levels) != 1
            or len(config.levels[0].runs) != 1
            or not config.levels[0].runs[0].study_expected
        ):
            raise ValueError("An external dispatcher requires one Study, not composed Work.")
        if self._dispatcher is not None and "products" in config.raw:
            raise ValueError(
                "Declared Fleet product promotion is not integrated yet. "
                "Refusing to start a Study whose model publication cannot be fulfilled."
            )
        manifest: Mapping[str, Any] | None = None
        if resume_execution is None and config.operational_recovery:
            raise ValueError("Operational identity views are restricted to owned native recovery.")
        if resume_execution is not None:
            if rerun or restart:
                raise ValueError("Study recovery cannot be combined with --rerun or --restart.")
            execution_dir = Path(resume_execution).expanduser().absolute()
            manifest = validate_execution(execution_dir)
            config = restore_seed_context(config, manifest)
            if config.operational_recovery and not accept_operational_changes and not dry_run:
                raise ValueError(
                    "Operational recovery changes require --accept-operational-changes. Review "
                    "the exact recovery plan; code acknowledgement alone does not approve them."
                )
        elif accept_code_change or accept_operational_changes or resume_study_path is not None:
            raise ValueError("Recovery options require an existing Study execution.")
        plan = self.plan(config, rerun=rerun)
        if manifest is not None:
            cache_root = Path(
                os.environ.get(
                    "LAMBDAFORGE_CACHE_ROOT",
                    self._project_root(plan.source.parent) / ".lambdaforge/cache",
                )
            )
            dependencies = recovery_dependency_preview(execution_dir, cache_root)
            if dependencies["unavailable_observed"]:
                raise ValueError(
                    f"Missing original recovery input: {dependencies['unavailable_observed']} "
                    "observed/legacy dependencies are unavailable. Inspect lf jobs "
                    "recovery-dependencies; restore exact bytes or start a new acquisition."
                )
            if sequential_execution(manifest):
                _validate_sequential_recovery(config, execution_dir, manifest)
            elif config.levels[0].runs[0].search_policy is None:
                _validate_fixed_recovery(
                    config.levels[0].runs[0],
                    plan.source,
                    execution_dir,
                    manifest,
                    bindings=config.recovery_file_bindings.get(config.levels[0].runs[0].name, {}),
                    operational_recovery=config.operational_recovery,
                )
            validate_recovery_configuration(config, manifest)
            previous_identity = manifest.get("scientific_fingerprint")
            current_revision = execution_dir / "current-code.json"
            if current_revision.exists() or current_revision.is_symlink():
                previous_identity = read_owned_json(current_revision).get(
                    "scientific_fingerprint", previous_identity
                )
            if plan.scientific_fingerprint != previous_identity and not accept_code_change:
                raise ValueError(
                    "Consumer code changed. Use --accept-code-change only if previous metrics "
                    "and checkpoints remain scientifically compatible; otherwise start a new Study."
                )
            plan = replace(
                plan,
                execution_id=str(manifest["execution_id"]),
                reuse=False,
                operational_recovery=config.operational_recovery,
            )
        else:
            execution_dir = (
                self._execution_root_override or self._execution_root(plan.source, config.name)
            ) / plan.execution_id
        if dry_run:
            return plan
        from lambdaforge.controlplane.StorageAdmission import StorageAdmission
        from lambdaforge.work.ResultInput import hold_native_result_locations

        with (
            StorageAdmission.worker_lease(config.resources.storage_bytes),
            hold_native_result_locations(),
            CrossProcessFileLock(
                execution_dir / ".controller.lock",
                shared=False,
                timeout_seconds=0.1,
                poll_interval_seconds=0.01,
            ),
        ):
            return self._run_plan(
                config,
                plan,
                execution_dir,
                rerun=rerun,
                restart=restart,
                recovering=resume_execution is not None,
                resume_study_path=resume_study_path,
                accept_code_change=accept_code_change,
            )

    def _run_plan(
        self,
        config: WorkConfig,
        plan: WorkExecutionPlan,
        execution_dir: Path,
        *,
        rerun: bool,
        restart: bool,
        recovering: bool,
        resume_study_path: Path | None,
        accept_code_change: bool = False,
    ) -> WorkExecutionResult:
        existing = execution_dir / "result.json"
        if existing.is_file() and not rerun:
            prior_execution = self._read_execution(existing)
            if prior_execution.status == "succeeded":
                self._publish_job_result(prior_execution)
                self._compact_outcomes(prior_execution.runs)
                return prior_execution
        execution_dir.mkdir(parents=True, exist_ok=True)
        if recovering:
            origin = read_owned_json(execution_dir / "execution.json")
            if sequential_execution(origin):
                _validate_sequential_recovery(config, execution_dir, origin)
        atomic_json(
            execution_dir / "current-code.json",
            {
                "code_identity": _code_identity(self._project_root(plan.source.parent)),
                "scientific_fingerprint": plan.scientific_fingerprint,
            },
        )
        if recovering:
            self._restore_study_telemetry(resume_study_path)
            telemetry = StudyTelemetry.from_environment()
            if (
                telemetry is not None
                and config.operational_recovery.get("contract") == "study-concurrency-v1"
            ):
                telemetry.controller_decision(
                    {
                        "action": "RECOVERY_OPERATIONAL_OVERRIDE",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "execution_id": plan.execution_id,
                        "effective_execution": config.levels[0].runs[0].execution_policy.to_dict(),
                        "operational_recovery": dict(config.operational_recovery),
                        "operational_changes_approved": True,
                    }
                )
            with (execution_dir / "recovery-history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "job_id": os.environ.get("LAMBDAFORGE_JOB_ID"),
                            "scientific_fingerprint": plan.scientific_fingerprint,
                            "code_identity": _code_identity(self._project_root(plan.source.parent)),
                            "compatible_evidence_reuse": True,
                            "accept_code_change": accept_code_change,
                            "effective_resources": config.resources.to_dict(),
                            "effective_execution": config.levels[0]
                            .runs[0]
                            .execution_policy.to_dict(),
                            "operational_recovery": dict(config.operational_recovery),
                            "operational_changes_approved": bool(config.operational_recovery),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
        self._write_execution_manifest(config, plan, execution_dir, recovering=recovering)
        if "products" in config.raw and not (execution_dir / "products.json").exists():
            from lambdaforge.products.publication import pending_publications

            atomic_json(
                execution_dir / "products.json",
                pending_publications(config.raw, plan.execution_id),
            )
        return self._run_levels(config, plan, execution_dir, restart=restart, recovering=recovering)

    @staticmethod
    def _restore_study_telemetry(source: Path | None) -> None:
        telemetry = StudyTelemetry.from_environment()
        if source is None or telemetry is None or source == telemetry.root:
            return
        if source.resolve() != source or source.is_symlink():
            raise ValueError("Recovery telemetry source must not contain symlinks.")
        telemetry.root.mkdir(parents=True, exist_ok=True)
        # References only: no scalar histories, checkpoints, artifacts or heavyweight copies.
        for name in ("index.json", "controller.json", "controller-history.jsonl"):
            path = source / name
            if path.is_file() and not path.is_symlink():
                target = telemetry.root / name
                if target.exists():
                    continue
                shutil.copyfile(path, target)
        for directory in ("runs", "observations"):
            records = source / directory
            if records.is_dir() and not records.is_symlink():
                for path in records.glob("*.json"):
                    target = telemetry.root / directory / path.name
                    if path.is_file() and not path.is_symlink() and not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)

    def _write_execution_manifest(
        self,
        config: WorkConfig,
        plan: WorkExecutionPlan,
        execution_dir: Path,
        *,
        recovering: bool,
    ) -> None:
        if recovering:
            return  # The original scientific identity is immutable; revisions are audited above.
        atomic_json(
            execution_dir / "execution.json",
            {
                "execution_manifest_version": 1,
                "job_id": os.environ.get("LAMBDAFORGE_JOB_ID"),
                "name": config.name,
                "execution_id": plan.execution_id,
                "scientific_fingerprint": plan.scientific_fingerprint,
                "code_identity": _code_identity(self._project_root(plan.source.parent)),
                "consumer_package": _consumer_package(self._project_root(plan.source.parent)),
                "lambdaforge_version": VERSION,
                "source": str(plan.source),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "planned_runs": config.planned_runs,
                "study_designs": [
                    definition.study_design.to_dict()
                    for level in config.levels
                    for definition in level.runs
                    if definition.study_design is not None
                ],
                "resolved_configuration": config.resolved_configuration(),
                **(
                    {"expected_products": config.raw["products"]}
                    if "products" in config.raw
                    else {}
                ),
                "resources": config.resources.to_dict(),
                "ownership": {
                    "execution_dir": "owned",
                    "published_datasets": "durable-independent",
                    "environment": "shared",
                    "cache": "reconstructible",
                },
            },
        )
        # Retry must use the exact materialized authoring document that created this
        # Execution, even when the researcher later edits or removes the source YAML.
        atomic_json(execution_dir / "configuration.json", config.raw)
        atomic_json(
            execution_dir / "analysis-semantics.json",
            {
                definition.name: definition.analysis_semantics
                for level in config.levels
                for definition in level.runs
            },
        )
        atomic_json(execution_dir / "resolved-configuration.json", config.resolved_configuration())
        try:
            (execution_dir / "authored.yaml").write_text(
                plan.source.read_text(encoding="utf-8"), encoding="utf-8"
            )
        except OSError:
            pass

    def _run_levels(
        self,
        config: WorkConfig,
        plan: WorkExecutionPlan,
        execution_dir: Path,
        *,
        restart: bool,
        recovering: bool,
    ) -> WorkExecutionResult:
        existing = execution_dir / "result.json"
        outcomes: list[WorkResult] = []
        named_outputs: dict[str, Mapping[str, Any]] = {}
        for level in config.levels:
            groups: list[list[dict[str, Any]]] = []
            for definition in level.runs:
                parameters = self._resolve_references(definition.parameters, named_outputs)
                # Keep the candidate pool exactly once in ``RunDefinition``.  Embedding a fresh
                # copy of every candidate in every seed/candidate specification made adaptive
                # planning quadratic in the proposal-pool size (4096 candidates x 10 seeds used
                # tens of GiB before the first Run could start).  Child Runs need only know
                # whether this specification belongs to a parameterized trial.
                definition_payload = {
                    "name": definition.name,
                    "work_class": definition.work_class,
                    "resources": definition.resources.to_dict(),
                    "has_variants": definition.variants != ({},),
                    "objective": dict(definition.objective or {}),
                    "search_policy": (
                        definition.search_policy.to_dict()
                        if definition.search_policy is not None
                        else None
                    ),
                    "execution_policy": definition.execution_policy.to_dict(),
                    "study_design": (
                        definition.study_design.to_dict()
                        if definition.study_design is not None
                        else None
                    ),
                    "study_expected": definition.study_expected,
                    "analysis_semantics_path": str(execution_dir / "analysis-semantics.json"),
                }
                specifications: list[dict[str, Any]] = []
                for trial_index, variant, seed in self._expanded(definition):
                    specifications.append(
                        {
                            "definition": definition_payload,
                            "parameters": {**parameters, **dict(variant)},
                            "trial_parameters": dict(variant),
                            "seed": seed,
                            "seed_metadata": self._seed_metadata(definition, seed),
                            "trial_index": trial_index,
                            "execution_id": plan.execution_id,
                            "execution_dir": execution_dir,
                            "source": plan.source,
                            "restart": restart,
                            "study_recovery": recovering,
                            "operational_recovery": dict(config.operational_recovery),
                            "recovery_file_bindings": config.recovery_file_bindings.get(
                                definition.name, {}
                            ),
                        }
                    )
                groups.append(specifications)
            level_results: list[WorkResult] = []
            if len(groups) == 1:
                level_results.extend(
                    _execute_group(
                        groups[0],
                        dispatcher=self._dispatcher,
                        default_dispatcher=_execute_adaptive_dispatch,
                    )
                    if self._dispatcher is not None
                    else _execute_group(
                        groups[0],
                        default_dispatcher=_execute_adaptive_dispatch,
                    )
                )
            else:
                worker_limit = max(1, min(len(groups), os.cpu_count() or 1))
                with ProcessPoolExecutor(
                    max_workers=worker_limit,
                    mp_context=multiprocessing.get_context("spawn"),
                ) as pool:
                    futures = {
                        pool.submit(_execute_group, group): index
                        for index, group in enumerate(groups)
                    }
                    ordered: dict[int, tuple[WorkResult, ...]] = {}
                    for future in as_completed(futures):
                        ordered[futures[future]] = future.result()
                    for index in range(len(groups)):
                        level_results.extend(ordered[index])
            outcomes.extend(level_results)
            by_definition: dict[str, list[WorkResult]] = {}
            logical_level_results = latest_outcomes(level_results)
            for result in logical_level_results:
                by_definition.setdefault(result.name, []).append(result)
            for name, results in by_definition.items():
                if len(results) != 1:
                    named_outputs[name] = {"__multiple_runs__": len(results)}
                    continue
                selected = results[0]
                if selected.ok:
                    named_outputs[name] = {
                        **dict(selected.outputs),
                        **{
                            artifact.name: {"file": str(selected.run_dir / artifact.path)}
                            for artifact in selected.artifacts
                        },
                        **{
                            name: {"dataset": f"{record['name']}@{record['version']}"}
                            for name, record in selected.datasets.items()
                        },
                    }
            if any(not result.ok for result in logical_level_results):
                break
        summary = self._summary(config, outcomes, execution_dir=execution_dir)
        status = StudyState.from_execution(
            summary, [result.to_dict() for result in outcomes], status="completed"
        ).final_status
        execution_result = WorkExecutionResult(
            config.name,
            plan.execution_id,
            plan.scientific_fingerprint,
            status,
            execution_dir,
            tuple(outcomes),
            named_outputs,
            summary,
        )
        atomic_json(existing, execution_result.to_dict())
        study_definitions = [
            definition
            for level in config.levels
            for definition in level.runs
            if definition.study_expected and definition.objective is not None
        ]
        if study_definitions:
            try:
                from lambdaforge.analysis.StudyAnalysis import StudyAnalysis

                analysis_source = execution_result.to_dict()
                frozen_semantics = (
                    json.loads(
                        (execution_dir / "analysis-semantics.json").read_text(encoding="utf-8")
                    )
                    if (execution_dir / "analysis-semantics.json").is_file()
                    else {}
                )
                analysis_source["analysis_semantics"] = frozen_semantics.get(
                    study_definitions[0].name, {}
                )
                analysis_source["resource_conditioning"] = _resource_conditioning_summary(
                    execution_dir / "hpo-control" / "resources"
                )
                StudyAnalysis.persist(
                    analysis_source,
                    execution_dir / "analysis.json",
                    objective=study_definitions[0].objective,
                    authored_space=StudyAnalysis.authored_space(config.raw),
                    status="final",
                )
            except Exception as error:
                print(
                    f"[analysis] Final Study Analysis unavailable: {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
        if "products" in config.raw:
            from lambdaforge.products.publication import finalize_native_products
            from lambdaforge.products.registry import ProductRegistry

            finalize_native_products(
                config.raw,
                execution_result.to_dict(),
                execution_dir,
                ProductRegistry(
                    os.environ.get("LAMBDAFORGE_PRODUCT_ROOT")
                    or self._project_root(plan.source.parent) / ".lambdaforge/products"
                ),
            )
        self._publish_job_result(execution_result)
        from lambdaforge.work.result_projection import compact_index

        atomic_json(
            execution_dir / "result-index.json",
            compact_index(execution_result.to_dict(), config.raw),
        )
        self._compact_outcomes(outcomes)
        return execution_result

    @staticmethod
    def _seed_metadata(definition: RunDefinition, seed: int | None) -> dict[str, Any] | None:
        return next(
            (dict(value) for value in definition.seed_metadata if value.get("value") == seed),
            None,
        )

    def _compact_outcomes(self, outcomes: Sequence[WorkResult]) -> None:
        """Compact only content proven redundant after its result is durable."""
        if self._dispatcher is not None:
            # External results name execution-host paths. Never resolve/write/remove those
            # paths on the coordinator, even if an unrelated local path happens to exist.
            # The concrete owned worker compacts only after its envelope is durable.
            return
        for outcome in outcomes:
            try:
                compact_attempt(outcome)
            except Exception as error:
                print(
                    f"[retention] Could not compact {outcome.attempt_id}: "
                    f"{type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )

    @staticmethod
    def _publish_job_result(result: WorkExecutionResult) -> None:
        """Publish one exact Job-level copy for provider-independent diagnostics."""
        configured = os.environ.get("LAMBDAFORGE_JOB_RESULT_PATH")
        if configured:
            atomic_json(Path(configured).expanduser().resolve(), result.to_dict())

    @staticmethod
    def _summary(
        config: WorkConfig, outcomes: Sequence[WorkResult], *, execution_dir: Path | None = None
    ) -> Mapping[str, Any]:
        # Final scientific evidence uses latest physical outcomes of each native evidence cell.
        # Earlier failures/prunes remain in result envelopes, never survivor-only scientific data.
        outcomes = latest_outcomes(outcomes)
        objectives = [
            (definition.name, definition.objective)
            for level in config.levels
            for definition in level.runs
            if definition.objective is not None
        ]
        summary: dict[str, Any] = {
            "planned_runs": config.planned_runs,
            "completed_runs": sum(result.ok for result in outcomes),
            "failed_runs": sum(not result.ok for result in outcomes),
            "pruned_runs": sum(result.pruned for result in outcomes),
        }
        study_designs = [
            (definition.name, definition.study_design)
            for level in config.levels
            for definition in level.runs
            if definition.study_design is not None
        ]
        if study_designs:
            _, design = study_designs[0]
            summary["study_design"] = design.to_dict()

            def completion_design(design: Any) -> dict[str, Any]:
                projected = design.to_dict()
                if design.replication == "auto-blocks" and execution_dir is not None:
                    blocks = read_owned_json(execution_dir / "hpo-control" / "sweep-blocks.json")
                    projected["evidence"] = {
                        **projected["evidence"],
                        "requirements": fixed_requirements(projected, blocks),
                    }
                return cast(dict[str, Any], projected)

            evidence_by_work = {
                name: execution_evidence(
                    [
                        {
                            "trial": result.trial,
                            "seed": result.seed,
                            "status": result.status,
                            "termination_type": result.termination_type,
                            "attempt_number": result.attempt_number,
                            "pruned": result.pruned,
                            "study_phase": result.study_phase,
                            "fidelity": result.fidelity,
                        }
                        for result in outcomes
                        if result.name == name
                    ],
                    completion_design(design),
                )
                for name, design in study_designs
            }
            completion_evidence = {
                key: sum(value[key] for value in evidence_by_work.values())
                for key in (
                    "required_runs",
                    "required_completed",
                    "required_pruned",
                    "required_missing",
                    "required_failed",
                )
            }
            if len(evidence_by_work) > 1:
                summary["evidence_by_work"] = evidence_by_work
            required = completion_evidence["required_runs"]
            completed = completion_evidence["required_completed"]
            attempted = completed + completion_evidence["required_pruned"]
            summary["evidence"] = {
                "required_runs": required,
                "required_completed": completed,
                "required_attempted": attempted,
                "required_missing": completion_evidence["required_missing"],
                "required_failed": completion_evidence["required_failed"],
                "evidence_completion_fraction": (completed / required if required else 1.0),
                "design_status": (
                    "complete" if not completion_evidence["required_missing"] else "incomplete"
                ),
            }
        adaptive_definitions = [
            definition
            for level in config.levels
            for definition in level.runs
            if definition.search_policy is not None
        ]
        if adaptive_definitions:
            summary["adaptive_controller"] = {
                "strategy": "adaptive",
                "decisions": "hpo-control/decisions.jsonl",
                "state": "hpo-control/state.json",
                "policies": [
                    definition.search_policy.to_dict()
                    for definition in adaptive_definitions
                    if definition.search_policy is not None
                ],
            }
        if not objectives:
            return summary
        objective_name, objective = objectives[0]
        assert objective is not None
        metric, mode = objective["metric"], objective["mode"]
        objective_runs = [result for result in outcomes if result.name == objective_name]
        successful_all = [
            result
            for result in objective_runs
            if result.ok and not result.pruned and result.termination_type == "completed"
        ]
        latest: dict[tuple[int, int | None, str | None], WorkResult] = {}
        for result in successful_all:
            trial = result.trial or {"index": 0}
            key = (int(trial["index"]), result.seed, result.study_phase)
            target = int((result.fidelity or {}).get("target", 2**31 - 1))
            previous = latest.get(key)
            previous_target = (
                int((previous.fidelity or {}).get("target", 2**31 - 1))
                if previous is not None
                else -1
            )
            if previous is None or (target, result.attempt_number) >= (
                previous_target,
                previous.attempt_number,
            ):
                latest[key] = result
        successful = list(latest.values())
        censored_search_trials = {
            int((result.trial or {"index": 0})["index"])
            for result in objective_runs
            if result.study_phase != "confirmation"
            and result.termination_type == "performance_pruned"
        }
        if any(_result_objective(result, metric) is None for result in successful):
            missing = [
                result.run_id for result in successful if _result_objective(result, metric) is None
            ]
            summary["objective"] = dict(objective)
            summary["objective_error"] = f"Successful Runs missing metric {metric!r}: {missing}."
            return summary
        grouped: dict[int, list[WorkResult]] = {}
        for result in successful:
            trial = result.trial or {"index": 0, "parameters": {}}
            grouped.setdefault(int(trial["index"]), []).append(result)
        candidates: list[dict[str, Any]] = []
        selection_scores: dict[int, float] = {}
        confirmation_policies = [
            definition.search_policy
            for definition in adaptive_definitions
            if definition.name == objective_name and definition.search_policy is not None
        ]
        expected_confirmation_seeds = {
            seed for policy in confirmation_policies for seed in policy.confirmation_seeds
        }
        confirmation_attempts = [
            result for result in objective_runs if result.study_phase == "confirmation"
        ]
        if not expected_confirmation_seeds:
            expected_confirmation_seeds = {
                result.seed for result in confirmation_attempts if result.seed is not None
            }
        confirmation_trial_ids = {
            int((result.trial or {"index": -1})["index"]) for result in confirmation_attempts
        }
        has_confirmation = bool(expected_confirmation_seeds or confirmation_attempts)
        for trial_index, results in sorted(grouped.items()):
            search_results = [result for result in results if result.study_phase != "confirmation"]
            confirmation_results = [
                result for result in results if result.study_phase == "confirmation"
            ]
            failed_confirmation = [
                result
                for result in confirmation_attempts
                if int((result.trial or {"index": -1})["index"]) == trial_index and not result.ok
            ]
            completed_confirmation_seeds = {result.seed for result in confirmation_results}
            confirmation_expected = trial_index in confirmation_trial_ids
            confirmation_complete = (
                confirmation_expected
                and bool(expected_confirmation_seeds)
                and (
                    completed_confirmation_seeds == expected_confirmation_seeds
                    and not failed_confirmation
                )
            )
            evidence = confirmation_results or search_results
            feasibility = _candidate_constraints(evidence, objective)
            value = statistics.fmean(
                value
                for result in evidence
                for value in [_result_objective(result, metric)]
                if value is not None
            )
            candidate = {
                "trial": trial_index,
                "parameters": dict(results[0].trial["parameters"]) if results[0].trial else {},
                "value": value,
                "runs": [result.run_id for result in results],
                "seeds": sorted(
                    (result.seed for result in search_results),
                    key=lambda seed: -1 if seed is None else seed,
                ),
                "search_value": (
                    statistics.fmean(
                        value
                        for result in search_results
                        for value in [_result_objective(result, metric)]
                        if value is not None
                    )
                    if search_results
                    else None
                ),
                "confirmation_value": (
                    statistics.fmean(
                        value
                        for result in confirmation_results
                        for value in [_result_objective(result, metric)]
                        if value is not None
                    )
                    if confirmation_results
                    else None
                ),
                "confirmation_seeds": sorted(
                    (result.seed for result in confirmation_results),
                    key=lambda seed: -1 if seed is None else seed,
                ),
                "confirmation_expected": confirmation_expected,
                "confirmation_complete": confirmation_complete,
                "confirmation_incomplete": confirmation_expected and not confirmation_complete,
                "confirmation_failures": [result.run_id for result in failed_confirmation],
                "partially_censored": trial_index in censored_search_trials,
                "search_uncertainty": _sample_uncertainty(search_results, metric),
                "confirmation_uncertainty": _sample_uncertainty(confirmation_results, metric),
                "feasibility": feasibility,
                "fidelity": sorted(
                    {
                        int(result.fidelity["target"])
                        for result in results
                        if result.fidelity is not None
                    }
                ),
            }
            component_groups: dict[str, list[float]] = {}
            for result in evidence:
                observation = result.objective_observation or {}
                components = observation.get("components", {})
                if not isinstance(components, Mapping):
                    continue
                for name, raw_detail in components.items():
                    detail = raw_detail if isinstance(raw_detail, Mapping) else {}
                    raw = detail.get("raw")
                    if isinstance(raw, int | float) and not isinstance(raw, bool):
                        component_groups.setdefault(str(name), []).append(float(raw))
            if component_groups:
                candidate["raw_metrics"] = {
                    name: statistics.fmean(values) for name, values in component_groups.items()
                }
            candidates.append(candidate)
            if confirmation_complete and feasibility["feasible"]:
                selection_scores[trial_index] = value
            elif (
                not has_confirmation
                and feasibility["feasible"]
                and trial_index not in censored_search_trials
            ):
                score = _candidate_score(search_results, metric, mode, 1.0)
                if score is not None:
                    selection_scores[trial_index] = score
        selected = (
            (max if mode == "max" else min)(
                (candidate for candidate in candidates if candidate["trial"] in selection_scores),
                key=lambda item: selection_scores[int(item["trial"])],
            )
            if selection_scores
            else None
        )
        if selected is not None:
            selected = {
                **selected,
                "selection_score": selection_scores[int(selected["trial"])],
                "selection_basis": (
                    "fresh-confirmation-mean"
                    if selected["confirmation_seeds"]
                    else "conservative-search-bound"
                ),
            }
        summary["objective"] = dict(objective)
        pareto_trials = set(pareto_front(candidates, objective))
        for candidate in candidates:
            raw_trial = candidate["trial"]
            candidate["pareto_optimal"] = isinstance(raw_trial, int) and raw_trial in pareto_trials
        summary["candidates"] = candidates
        summary["best"] = selected
        if has_confirmation:
            complete_candidates = sum(
                bool(candidate.get("confirmation_complete")) for candidate in candidates
            )
            # Automatic confirmation freezes the full practically competitive set; it is not
            # constrained by the legacy ``confirmation_top_k`` override.  Derive the expected
            # cardinality from the persisted confirmation Runs themselves.
            expected_candidates = len(confirmation_trial_ids)
            confirmation_incomplete = complete_candidates < expected_candidates
            summary["confirmation"] = {
                "status": "incomplete" if confirmation_incomplete else "complete",
                "confirmation_incomplete": confirmation_incomplete,
                "expected_seeds": sorted(expected_confirmation_seeds),
                "expected_candidates": expected_candidates,
                "attempted_runs": len(confirmation_attempts),
                "completed_runs": sum(result.ok for result in confirmation_attempts),
                "failed_runs": sum(not result.ok for result in confirmation_attempts),
                "complete_candidates": complete_candidates,
                "selection_available": selected is not None,
            }
        return summary

    @staticmethod
    def _resolve_references(value: Any, outputs: Mapping[str, Mapping[str, Any]]) -> Any:
        if isinstance(value, Mapping):
            if set(value) in ({"product"}, {"result"}, {"dataset"}, {"file"}):
                # A typed input owns its nested schema. Product provenance's ``from`` is
                # not a composed step-output reference and must reach its native resolver.
                return dict(value)
            if set(value) == {"from"}:
                producer, _, output = str(value["from"]).partition(".")
                selected = outputs[producer]
                if "__multiple_runs__" in selected:
                    raise ValueError(
                        f"Output reference {value['from']!r} is ambiguous across "
                        f"{selected['__multiple_runs__']} Runs."
                    )
                if output not in selected:
                    raise KeyError(f"Work {producer!r} did not register output {output!r}.")
                return selected[output]
            return {
                str(key): WorkRunner._resolve_references(item, outputs)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [WorkRunner._resolve_references(item, outputs) for item in value]
        return value

    @staticmethod
    def _expanded(definition: RunDefinition) -> Sequence[tuple[int, Mapping[str, Any], int | None]]:
        if definition.study_design is None or definition.study_design.kind == "adaptive":
            return tuple(
                (trial_index, variant, seed)
                for trial_index, variant in enumerate(definition.variants, 1)
                for seed in definition.seeds
            )
        # Rotate treatments within deterministic seed blocks. ARI may still reorder for physical
        # feasibility, but the scientific priority no longer confounds one treatment with time.
        candidates = tuple(enumerate(definition.variants, 1))
        output: list[tuple[int, Mapping[str, Any], int | None]] = []
        for seed_index, seed in enumerate(definition.seeds):
            rotation = seed_index % max(1, len(candidates))
            ordered = candidates[rotation:] + candidates[:rotation]
            output.extend((trial, variant, seed) for trial, variant in ordered)
        return tuple(output)

    @staticmethod
    def _study_identity(
        config: WorkConfig,
        *,
        code_identity: Mapping[str, Any] | None = None,
        dataset_lookup: DatasetLookup | None = None,
    ) -> str:
        from lambdaforge.work.RecoveryConcurrency import identity_execution_policy

        source = WorkRunner._source(config)
        source_dir = source.parent
        payload = {
            "identity_version": 1,
            "name": config.name,
            "source": dict(code_identity)
            if code_identity is not None
            else _code_identity(WorkRunner._project_root(source.parent)),
            "levels": [
                [
                    {
                        "name": definition.name,
                        "work_class": definition.work_class,
                        "parameters": _identity_values(
                            original_guard_values(
                                definition.parameters, config.operational_recovery
                            ),
                            source_dir,
                            bindings=config.recovery_file_bindings.get(definition.name, {}),
                            dataset_lookup=dataset_lookup,
                        ),
                        "seeds": definition.seeds,
                        "variants": [dict(variant) for variant in definition.variants],
                        "objective": dict(definition.objective or {}),
                        "search_policy": (
                            identity_execution_policy(
                                definition.search_policy.to_dict(), config.operational_recovery
                            )
                            if definition.search_policy is not None
                            else None
                        ),
                        "execution_policy": identity_execution_policy(
                            definition.execution_policy.to_dict(), config.operational_recovery
                        ),
                        "study_design": (
                            definition.study_design.to_dict()
                            if definition.study_design is not None
                            else None
                        ),
                    }
                    for definition in level.runs
                ]
                for level in config.levels
            ],
        }
        return ScientificIdentity.from_payload(payload).digest

    @staticmethod
    def _source(config: WorkConfig) -> Path:
        if config.source is None:
            raise ValueError("Executing Work requires a source YAML path.")
        return config.source

    @staticmethod
    def _execution_root(source: Path, name: str) -> Path:
        configured = os.environ.get("LAMBDAFORGE_RUN_ROOT")
        project = WorkRunner._project_root(source.parent)
        root = Path(configured).expanduser() if configured else project / ".lambdaforge" / "runs"
        slug = "".join(
            character if character.isalnum() or character in "-_." else "-" for character in name
        ).strip(".-")
        return root.resolve() / (slug or "work")

    @staticmethod
    def _project_root(start: Path) -> Path:
        return next(
            (
                candidate
                for candidate in (start, *start.parents)
                if (candidate / "pyproject.toml").is_file()
            ),
            start,
        )

    @staticmethod
    def _execution_id(identity: str, *, rerun: bool) -> str:
        base = identity.removeprefix("sha256:")[:16]
        return f"execution-{base}-{uuid4().hex[:8]}" if rerun else f"execution-{base}"

    @staticmethod
    def _read_execution(path: Path) -> WorkExecutionResult:
        value = json.loads(path.read_text(encoding="utf-8"))
        runs = tuple(_work_result_from_mapping(item) for item in value.get("runs", ()))
        return WorkExecutionResult(
            str(value["name"]),
            str(value["execution_id"]),
            str(value["scientific_fingerprint"]),
            str(value["status"]),
            Path(str(value["execution_dir"])),
            runs,
            value.get("outputs", {}),
            value.get("summary", {}),
        )
