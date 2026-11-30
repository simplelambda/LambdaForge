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

_GPU_ADMISSION_POLL_SECONDS = 1.0
_GPU_LAUNCH_STAGGER_SECONDS = 5.0
_GPU_RESOURCE_SAMPLE_SECONDS = 5.0
_GPU_WAIT_LOG_SECONDS = 30.0
_GPU_PROBE_FAILURE_LIMIT = 12
# Two curves identify an endpoint error, but do not calibrate a strong pruning decision.  Kept as
# an internal identifiability fact for old diagnostics; runtime readiness is quality-derived below.
_PRUNER_MIN_CALIBRATION_CANDIDATES = 2
_PRUNER_AUDIT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_HOST_HISTORY_LIMIT = 2048
_HOST_HISTORY_COMPACT_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class WorkExecutionPlan:
    """Read-only expansion and placement plan for one Work document."""

    name: str
    source: Path
    execution_id: str
    scientific_fingerprint: str
    levels: tuple[tuple[Mapping[str, Any], ...], ...]
    resources: Mapping[str, Any]
    reuse: bool
    preflight: Mapping[str, Any] = field(default_factory=dict)
    operational_recovery: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON planning envelope."""
        return {
            "plan_version": 1,
            "name": self.name,
            "source": str(self.source),
            "execution_id": self.execution_id,
            "scientific_fingerprint": self.scientific_fingerprint,
            "levels": [[dict(run) for run in level] for level in self.levels],
            "resources": dict(self.resources),
            "reuse": self.reuse,
            "operational_recovery": dict(self.operational_recovery),
            "preflight": dict(self.preflight),
        }


@dataclass(frozen=True, slots=True)
class WorkExecutionResult:
    """Aggregate all Runs in one Work Execution."""

    name: str
    execution_id: str
    scientific_fingerprint: str
    status: str
    execution_dir: Path
    runs: tuple[WorkResult, ...]
    outputs: Mapping[str, Mapping[str, Any]]
    summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the durable human/machine execution view."""
        runs = [result.to_dict() for result in self.runs]
        return {
            "execution_result_version": 1,
            "name": self.name,
            "execution_id": self.execution_id,
            "scientific_fingerprint": self.scientific_fingerprint,
            "status": self.status,
            "execution_dir": str(self.execution_dir),
            "runs": runs,
            "lifecycle": StudyState.from_execution(
                self.summary, runs, status=self.status
            ).to_dict(),
            "outputs": {name: dict(values) for name, values in self.outputs.items()},
            "summary": dict(self.summary),
        }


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
                    _execute_group(groups[0], dispatcher=self._dispatcher)
                    if self._dispatcher is not None
                    else _execute_group(groups[0])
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


def _execute_group(
    specifications: Sequence[Mapping[str, Any]], *, dispatcher: StudyDispatcher | None = None
) -> tuple[WorkResult, ...]:
    """Execute one Work definition serially or through its adaptive controller."""
    if specifications:
        raw = specifications[0]["definition"].get("search_policy")
        if isinstance(raw, Mapping):
            return (
                _execute_adaptive_group(
                    specifications, AdaptiveSearchPolicy.from_search(raw), dispatcher=dispatcher
                )
                if dispatcher is not None
                else _execute_adaptive_group(specifications, AdaptiveSearchPolicy.from_search(raw))
            )
        design = specifications[0]["definition"].get("study_design")
        if isinstance(design, Mapping) and design.get("type") in {"sweep", "repeated"}:
            return (
                _execute_fixed_evidence_group(specifications, dispatcher=dispatcher)
                if dispatcher is not None
                else _execute_fixed_evidence_group(specifications)
            )
    if dispatcher is not None:
        raise ValueError("External execution requires a normalized Study design.")
    if specifications and specifications[0].get("study_recovery"):
        execution_dir = Path(specifications[0]["execution_dir"])
        manifest = read_owned_json(execution_dir / "execution.json")
        if sequential_execution(manifest):
            inventory = sequential_inventory(execution_dir, manifest)
            prior = inventory["latest"].get(specifications[0]["definition"]["name"])
            if prior is None:
                return (_execute_run(specifications[0]),)
            previous = tuple(
                _work_result_from_mapping(a)
                for a in inventory["attempts"]
                if a["name"] == prior["name"] and a["status"] != "interrupted"
            )
            if prior["status"] == "succeeded":
                return previous
            spec = {
                **specifications[0],
                "recovery_run_id": prior["run_id"],
                "recovery_checkpoint_root": str(
                    execution_dir / "runs" / prior["run_id"] / "checkpoints"
                ),
            }
            return (*previous, _execute_run(spec))
        inventory = fixed_inventory(execution_dir)
        if inventory["design"]["type"] != "single" or len(specifications) != 1:
            raise ValueError("Single Work recovery requires its original single Run.")
        prior = inventory["latest"][(1, None)]
        previous = (_work_result_from_mapping(prior),) if prior["status"] != "interrupted" else ()
        if prior["status"] == "succeeded":
            return previous
        spec = {
            **specifications[0],
            "recovery_run_id": prior["run_id"],
            "recovery_checkpoint_root": str(
                execution_dir / "runs" / prior["run_id"] / "checkpoints"
            ),
        }
        return (*previous, _execute_run(spec))
    definition = specifications[0]["definition"] if specifications else {}
    telemetry = (
        StudyTelemetry.from_environment() if definition.get("study_expected") is True else None
    )
    if telemetry is not None and specifications:
        telemetry.initialize(
            name=str(definition["name"]),
            execution_id=str(specifications[0]["execution_id"]),
            strategy="exhaustive",
            objective=definition.get("objective"),
            specifications=specifications,
        )
    outcomes: list[WorkResult] = []
    for specification in specifications:
        if telemetry is not None:
            telemetry.schedule((specification,))
        result = _execute_run(specification)
        outcomes.append(result)
        if telemetry is not None:
            telemetry.refresh()
        if not result.ok:
            break
    if telemetry is not None:
        telemetry.candidate_states(
            active=tuple(int(value["trial_index"]) for value in specifications[: len(outcomes)]),
            ranked=tuple(int(value["trial_index"]) for value in specifications),
            finished=True,
        )
    return tuple(outcomes)


def _validate_sequential_recovery(
    config: WorkConfig, execution_dir: Path, manifest: Mapping[str, Any]
) -> None:
    """Verify available resolved inputs and exact predecessor artifacts before any write."""
    inventory = sequential_inventory(execution_dir, manifest)
    outputs: dict[str, Mapping[str, Any]] = {}
    for level in config.levels:
        definition = level.runs[0]
        prior = inventory["latest"].get(definition.name)
        if prior is None:
            break
        parameters = WorkRunner._resolve_references(definition.parameters, outputs)
        source = WorkRunner._source(config)
        _values, _inputs, identity = _resolve_inputs(
            parameters,
            source.parent,
            bindings=config.recovery_file_bindings.get(definition.name, {}),
        )
        if identity != prior.get("parameters"):
            raise ValueError(f"Recovery step {definition.name}: exact input/parameter mismatch.")
        if prior["status"] != "succeeded":
            break
        result = _work_result_from_mapping(prior)
        restored = dict(result.outputs)
        for artifact in result.artifacts:
            path = result.run_dir / artifact.path
            if fingerprint(path) != (artifact.sha256, artifact.size_bytes):
                raise ValueError(
                    f"Recovery step {definition.name}: corrupt output {artifact.name}."
                )
            restored[artifact.name] = {"file": str(path)}
        for name, record in result.datasets.items():
            typed = {"dataset": f"{record['name']}@{record['version']}"}
            _v, inputs, _i = _resolve_inputs({name: typed}, source.parent)
            if inputs[name].content_id != record.get("dataset_id"):
                raise ValueError(
                    f"Recovery step {definition.name}: dataset output identity changed."
                )
            restored[name] = typed
        outputs[definition.name] = restored


def _validate_fixed_recovery(
    definition: RunDefinition,
    source: Path,
    execution_dir: Path,
    manifest: Mapping[str, Any],
    *,
    bindings: Mapping[str, Any] | None = None,
    operational_recovery: Mapping[str, Any] | None = None,
) -> None:
    """Validate per-cell identities before dry-run returns or recovery writes its audit."""
    inventory = fixed_inventory(execution_dir, manifest=manifest)
    if inventory["design"]["type"] == "single":
        from lambdaforge.work.recovery import checkpoint_collection_preview

        checkpoint_collection_preview(execution_dir, inventory["latest"][(1, None)]["run_id"])
    variants = {trial: variant for trial, variant, _seed in WorkRunner._expanded(definition)}
    for requirement in inventory["requirements"]:
        trial, seed = int(requirement["candidate"]), requirement.get("seed")
        if trial not in variants:
            raise ValueError("Persisted sweep block contains an unknown candidate.")
        variant = variants[trial]
        prior = inventory["latest"].get((trial, seed))
        if prior is None:
            continue
        _parameters, inputs, identity_parameters = _resolve_inputs(
            original_guard_values({**definition.parameters, **variant}, operational_recovery or {}),
            source.parent,
            bindings=bindings,
        )
        identity = ScientificIdentity.from_payload(
            {
                "identity_version": 1,
                "work_class": definition.work_class,
                "code": manifest["code_identity"],
                "parameters": identity_parameters,
                "inputs": [value.identity_dict() for value in inputs.values()],
                "seed": seed,
                "trial_parameters": dict(variant),
            }
        ).digest
        if prior["run_id"] != f"run-{identity.removeprefix('sha256:')[:20]}":
            raise ValueError(
                "Persisted fixed Run identity is incompatible with its original design."
            )
        if "parameters" in prior and prior["parameters"] != identity_parameters:
            raise ValueError(
                "Persisted fixed Run parameters/inputs differ from its original design."
            )
        checkpoints = execution_dir / "runs" / prior["run_id"] / "checkpoints"
        if checkpoints.is_symlink() or checkpoints.resolve() != checkpoints:
            raise ValueError("Recovery checkpoint is outside the owned execution.")
        if checkpoints.exists() and (
            not checkpoints.is_dir() or any(item.is_symlink() for item in checkpoints.rglob("*"))
        ):
            raise ValueError("Recovery requires regular, owned application checkpoints.")


def _execute_fixed_evidence_group(
    specifications: Sequence[Mapping[str, Any]],
    *,
    dispatcher: StudyDispatcher | None = None,
) -> tuple[WorkResult, ...]:
    """Execute every fixed evidence identity through the common ARI dispatcher."""
    if not specifications:
        return ()
    definition = specifications[0]["definition"]
    raw_execution = definition.get("execution_policy")
    execution = ExecutionPolicy.from_mapping(
        raw_execution if isinstance(raw_execution, Mapping) else None
    )
    raw_design = definition.get("study_design")
    design = raw_design if isinstance(raw_design, Mapping) else {}
    raw_space = design.get("space")
    space: Mapping[str, Any] = raw_space if isinstance(raw_space, Mapping) else {}
    candidate_count = len({int(value["trial_index"]) for value in specifications})
    policy = AdaptiveSearchPolicy(
        runs_per_gpu=execution.runs_per_gpu,
        max_parallel=execution.max_parallel,
        min_seeds=1,
        candidate_budget=max(1, candidate_count),
        proposal_pool_size=max(1, candidate_count),
        early_stopping=False,
        failure_retries=execution.failure_retries,
        confirmation_seeds=(),
        max_runs=execution.max_runs,
        max_time_seconds=execution.max_time_seconds,
        parameter_space={
            str(name): dict(value) for name, value in space.items() if isinstance(value, Mapping)
        },
    )
    resources = ResourceRequest.from_mapping(definition["resources"])
    objective = definition.get("objective")
    objective = objective if isinstance(objective, Mapping) else {}
    metric = str(objective.get("metric", ""))
    mode = str(objective.get("mode", "max"))
    automatic_blocks = design.get("replication") == "auto-blocks"
    sequential_analyzer: PairedSweepSequentialAnalyzer | None = None
    replicate_stream: ProjectSeedStream | None = None
    if automatic_blocks:
        bounds = _bounded_objective_range(objective)
        if bounds is None:
            raise ValueError(
                "Automatic sweep replication requires a bounded objective. Use a registered "
                "metric shorthand or declare objective.range: [low, high]."
            )
        raw_seed_source = design.get("seed_source")
        if (
            not isinstance(raw_seed_source, Mapping)
            or raw_seed_source.get("kind") != "project-stream"
        ):
            raise ValueError("Automatic sweep replication requires the project replicate stream.")
        replicate_stream = ProjectSeedStream.from_mapping({**raw_seed_source, "role": "replicate"})
        raw_reference = design.get("reference")
        reference_trial = (
            next(
                (
                    int(value["trial_index"])
                    for value in specifications
                    if all(
                        value.get("trial_parameters", {}).get(name) == expected
                        for name, expected in raw_reference.items()
                    )
                ),
                None,
            )
            if isinstance(raw_reference, Mapping)
            else None
        )
        sequential_analyzer = PairedSweepSequentialAnalyzer(
            mode=mode,
            bounds=bounds,
            practical_margin=(
                float(objective["practical_margin"])
                if isinstance(objective.get("practical_margin"), int | float)
                and not isinstance(objective.get("practical_margin"), bool)
                else None
            ),
            reference=reference_trial,
            alpha=float((design.get("replication_policy") or {}).get("family_alpha", 0.05)),
        )
    telemetry = StudyTelemetry.from_environment()
    recovering = bool(specifications[0].get("study_recovery"))
    recovery = fixed_inventory(Path(specifications[0]["execution_dir"])) if recovering else None
    prepared = [dict(value) for value in specifications]
    templates = {int(value["trial_index"]): dict(value) for value in prepared}
    if recovery is not None:
        known = {(int(value["trial_index"]), value.get("seed")) for value in prepared}
        for requirement in recovery["requirements"]:
            key = (int(requirement["candidate"]), requirement.get("seed"))
            if key in known:
                continue
            if key[0] not in templates:
                raise ValueError("Recovered sweep block contains an unknown candidate.")
            prepared.append(
                {
                    **templates[key[0]],
                    "seed": key[1],
                    "seed_metadata": requirement.get("seed_metadata"),
                    "hpo_phase": "sweep",
                }
            )
            known.add(key)
    requirement_by_identity = {
        (int(value.get("candidate", 0)), value.get("seed")): value
        for value in (
            recovery["requirements"]
            if recovery is not None
            else design.get("evidence", {}).get("requirements", ())
        )
        if isinstance(value, Mapping)
    }
    for value in prepared:
        requirement = requirement_by_identity.get((int(value["trial_index"]), value.get("seed")))
        if requirement is not None:
            value["evidence_requirement"] = dict(requirement)
            value["evidence_required"] = bool(requirement.get("required", False))
    if telemetry is not None:
        telemetry.initialize(
            name=str(definition["name"]),
            execution_id=str(specifications[0]["execution_id"]),
            strategy="sweep" if design.get("type") == "sweep" else "repeated",
            objective=objective,
            specifications=prepared,
            planned_runs=len(prepared),
            planned_candidates=candidate_count,
            design=design,
        )
        telemetry.schedule(prepared)
    parallelism = _adaptive_parallelism(resources, policy, evidence_runs=len(prepared))
    started = time.monotonic()
    terminal_results: list[WorkResult] = []
    reused: list[WorkResult] = []
    elapsed_before = float(recovery["elapsed_seconds"]) if recovery else 0.0
    if recovery is not None:
        origin = read_owned_json(Path(specifications[0]["execution_dir"]) / "execution.json")
        for value in tuple(prepared):
            _params, inputs, identity_parameters = _resolve_inputs(
                value["parameters"],
                Path(value["source"]).parent,
                bindings=value.get("recovery_file_bindings"),
            )
            fingerprint = ScientificIdentity.from_payload(
                {
                    "identity_version": 1,
                    "work_class": definition["work_class"],
                    "code": origin["code_identity"],
                    "parameters": identity_parameters,
                    "inputs": [item.identity_dict() for item in inputs.values()],
                    "seed": value.get("seed"),
                    "trial_parameters": dict(value.get("trial_parameters", {})),
                }
            ).digest
            original_id = f"run-{fingerprint.removeprefix('sha256:')[:20]}"
            prior = recovery["latest"].get((int(value["trial_index"]), value.get("seed")))
            if prior and prior["run_id"] != original_id:
                raise ValueError(
                    "Persisted fixed Run scientific identity differs from its original design."
                )
            if prior and "parameters" in prior and prior["parameters"] != identity_parameters:
                raise ValueError(
                    "Persisted fixed Run parameters/inputs differ from its original design."
                )
            value["recovery_run_id"] = original_id
            if prior and prior["status"] != "interrupted":
                previous_result = _work_result_from_mapping(prior)
                reused.append(previous_result)
                terminal_results.append(previous_result)
            if prior and prior["status"] == "succeeded":
                result = _work_result_from_mapping(prior)
                prepared.remove(value)
                if telemetry is not None:
                    telemetry.run_finished(value, result)
            else:
                value["recovery_checkpoint_root"] = str(
                    Path(value["execution_dir"]) / "runs" / original_id / "checkpoints"
                )
                value["failure_retry"] = policy.failure_retries
        if execution.max_runs is not None:
            prepared = prepared[: max(0, execution.max_runs - int(recovery["spent_runs"]))]
        if execution.max_time_seconds is not None and elapsed_before >= execution.max_time_seconds:
            prepared = []
    sequential_finish_reason: str | None = None
    sequential_path = (
        Path(str(specifications[0]["execution_dir"])) / "hpo-control" / "sweep-sequential.json"
    )
    block_progress_path = sequential_path.with_name("sweep-blocks.json")
    budget_path = sequential_path.with_name("fixed-recovery-state.json")
    segment_started = datetime.now(timezone.utc).isoformat()

    def spent_attempts() -> int:
        local = sum(
            1
            for _ in Path(specifications[0]["execution_dir"]).glob("runs/run-*/attempts/attempt-*")
        )
        # Fleet Attempts live on their members, not below the coordinator Execution.
        # Its persisted leases are the physical cost authority (including active/failure
        # history). Do not add mirrored results again or reset this counter on refill.
        remote_cost = getattr(dispatcher, "spent_attempts", None)
        return max(local, int(remote_cost())) if callable(remote_cost) else local

    def persist_budget() -> None:
        atomic_json(
            budget_path,
            {
                "state_version": 1,
                "execution_id": str(specifications[0]["execution_id"]),
                "prior_elapsed_seconds": elapsed_before,
                "segment_started_at_utc": segment_started,
                "elapsed_seconds": elapsed_before + time.monotonic() - started,
            },
        )

    persist_budget()
    committed_lookahead: int | None = None
    if automatic_blocks and recovery is not None:
        from lambdaforge.work.sweep_blocks import sweep_block_inventory

        _ordinals, committed_lookahead = sweep_block_inventory(recovery["sweep_blocks"])

    def block_ordinal(value: Mapping[str, Any]) -> int | None:
        metadata = value.get("seed_metadata")
        ordinal = metadata.get("ordinal") if isinstance(metadata, Mapping) else None
        return ordinal if isinstance(ordinal, int) and not isinstance(ordinal, bool) else None

    def make_block(ordinal: int, *, lookahead: bool) -> list[dict[str, Any]]:
        assert replicate_stream is not None
        identity = replicate_stream.at(ordinal)
        durations: dict[int, list[float]] = {}
        for observed in terminal_results:
            trial = int((observed.trial or {"index": 0})["index"])
            durations.setdefault(trial, []).append(max(0.0, observed.duration_seconds))
        predicted = {
            trial: statistics.median(values) for trial, values in durations.items() if values
        }
        block: list[dict[str, Any]] = []
        for trial in sorted(templates, key=lambda value: (-predicted.get(value, 0.0), value)):
            value = dict(templates[trial])
            value["seed"] = identity.value
            value["seed_metadata"] = identity.to_dict()
            value["hpo_phase"] = "sweep"
            value["sweep_block_ordinal"] = ordinal
            value["sweep_lookahead"] = lookahead
            value["predicted_duration_seconds"] = predicted.get(trial)
            value["evidence_required"] = True
            value["evidence_requirement"] = _evidence_requirement_record(
                value, kind="SHARED_SEED", required=True
            )
            block.append(value)
        return block

    def persist_block_progress(
        queued: Sequence[Mapping[str, Any]], pending: Sequence[Mapping[str, Any]]
    ) -> None:
        states: dict[int, dict[str, Any]] = {}
        for observed in terminal_results:
            ordinal = block_ordinal({"seed_metadata": observed.seed_metadata})
            if ordinal is None:
                continue
            state = states.setdefault(
                ordinal, {"completed": 0, "failed": 0, "active": 0, "queued": 0}
            )
            if observed.termination_type == "completed":
                state["completed"] += 1
            else:
                state["failed"] += 1
        for label, collection in (("queued", queued), ("active", pending)):
            for value in collection:
                ordinal = block_ordinal(value)
                if ordinal is not None:
                    state = states.setdefault(
                        ordinal, {"completed": 0, "failed": 0, "active": 0, "queued": 0}
                    )
                    state[label] += 1
        complete = {
            ordinal
            for ordinal, state in states.items()
            if state["completed"] == candidate_count and state["failed"] == 0
        }
        complete_prefix = 0
        while complete_prefix in complete:
            complete_prefix += 1
        atomic_json(
            block_progress_path,
            {
                "block_progress_version": 1,
                "blocks": [
                    {
                        "ordinal": ordinal,
                        "cells": candidate_count,
                        **states[ordinal],
                        "committed": ordinal == committed_lookahead,
                    }
                    for ordinal in sorted(states)
                ],
                "lookahead": {
                    "maximum_blocks": 1,
                    "committed_ordinal": committed_lookahead,
                },
                "inference_uses_blocks": (
                    {"first": 0, "last": complete_prefix - 1} if complete_prefix else None
                ),
            },
        )

    def retain_required_queue(
        result: WorkResult,
        queued: Sequence[Mapping[str, Any]],
        pending: Sequence[Mapping[str, Any]],
    ) -> Sequence[dict[str, Any]]:
        nonlocal committed_lookahead, sequential_finish_reason
        terminal_results.append(result)
        terminal_results[:] = {result.run_id: result for result in terminal_results}.values()
        persist_budget()
        if (
            execution.max_time_seconds is None
            or elapsed_before + time.monotonic() - started < execution.max_time_seconds
        ):
            retained = [dict(value) for value in queued]
        else:
            retained = []
            sequential_finish_reason = "TIME_BUDGET"
        if execution.max_runs is not None:
            # Active siblings can still be publishing their start metadata. Counting owned
            # Attempt directories suffices for physical cost; do not validate a half-written
            # live record as if this were a terminal recovery inspection.
            retained = retained[: max(0, execution.max_runs - spent_attempts())]
        for value in queued:
            if not retained and telemetry is not None:
                telemetry.queued_action_cancelled(
                    value,
                    reason="execution time budget exhausted before required evidence ran",
                )
        persist_block_progress(retained, pending)
        if not automatic_blocks:
            return retained
        assert sequential_analyzer is not None
        assert replicate_stream is not None
        by_candidate: dict[int, dict[int, float]] = {trial: {} for trial in templates}
        completed_cells: dict[int, set[int]] = {}
        observed_ordinals: set[int] = set()
        permanent_failure = False
        for observed in terminal_results:
            public_trial = int((observed.trial or {"index": 0})["index"])
            metadata = observed.seed_metadata
            ordinal = metadata.get("ordinal") if isinstance(metadata, Mapping) else None
            if (
                not isinstance(ordinal, int)
                or isinstance(ordinal, bool)
                or ordinal < 0
                or metadata != replicate_stream.at(ordinal).to_dict()
                or observed.seed != replicate_stream.at(ordinal).value
            ):
                raise ValueError(
                    "Sweep evidence has missing or conflicting seed acquisition metadata."
                )
            observed_ordinals.add(ordinal)
            objective_value = _result_objective(observed, metric)
            if (
                observed.termination_type == "completed"
                and objective_value is not None
                and observed.seed is not None
            ):
                by_candidate.setdefault(public_trial, {})[int(observed.seed)] = objective_value
                completed_cells.setdefault(ordinal, set()).add(public_trial)
            else:
                permanent_failure = True
        if permanent_failure:
            sequential_finish_reason = "INCOMPLETE_SHARED_SEED_BLOCK"
            atomic_json(
                sequential_path,
                {
                    "policy_version": "paired-pm-eb-cs-v2",
                    "stop": True,
                    "conclusion": "INCOMPLETE",
                    "reason": "A shared-seed cell remained failed after configured recovery.",
                },
            )
            return ()
        if retained:
            return retained
        if pending:
            # Statistical inference still consumes complete blocks only. Once the current block
            # has a straggler and every queued cell has launched, one next block may fill otherwise
            # idle hardware. A committed lookahead is always completed before another is opened.
            if committed_lookahead is not None:
                return ()
            scheduled = {
                ordinal
                for value in (*pending, *queued)
                if (ordinal := block_ordinal(value)) is not None
            } | observed_ordinals
            next_ordinal = max(scheduled, default=-1) + 1
            projected = spent_attempts() + candidate_count
            if execution.max_runs is not None and projected > execution.max_runs:
                return ()
            committed_lookahead = next_ordinal
            next_block = make_block(next_ordinal, lookahead=True)
            if telemetry is not None:
                telemetry.schedule(next_block)
                telemetry.controller_decision(
                    {
                        "event_version": 2,
                        "action": "COMMIT_SWEEP_LOOKAHEAD_BLOCK",
                        "seed_ordinal": next_ordinal,
                        "reason": (
                            "one-block lookahead fills capacity while the preceding complete-"
                            "evidence block waits for stragglers"
                        ),
                        "inference_excludes_partial_block": True,
                    }
                )
            persist_block_progress(next_block, pending)
            return next_block
        # No cell remains active: a previously speculative block is now complete and may enter
        # the formal decision. Only now can another block become eligible.
        committed_lookahead = None
        persist_block_progress((), ())
        ordered_ordinals = sorted(observed_ordinals)
        if ordered_ordinals != list(range(len(ordered_ordinals))):
            raise ValueError("Sweep evidence acquisition ordinals are discontinuous.")
        decision = sequential_analyzer.evaluate(
            by_candidate,
            seed_order=[replicate_stream.at(ordinal).value for ordinal in ordered_ordinals],
        )
        atomic_json(sequential_path, decision.to_dict())
        if decision.stop:
            sequential_finish_reason = decision.conclusion
            return ()
        if (
            execution.max_runs is not None
            and spent_attempts() + candidate_count > execution.max_runs
        ):
            sequential_finish_reason = "RUN_BUDGET"
            return ()
        completed_ordinals = {
            ordinal for ordinal, cells in completed_cells.items() if len(cells) == candidate_count
        }
        next_ordinal = max(completed_ordinals, default=-1) + 1
        next_block = make_block(next_ordinal, lookahead=False)
        identity = replicate_stream.at(next_ordinal)
        if telemetry is not None:
            telemetry.schedule(next_block)
            telemetry.controller_decision(
                {
                    "event_version": 2,
                    "action": "ADD_SHARED_SEED_BLOCK",
                    "seed": identity.value,
                    "seed_ordinal": identity.ordinal,
                    "reason": decision.reason,
                    "sequential_inference": decision.to_dict(),
                }
            )
        persist_block_progress(next_block, ())
        return next_block

    if automatic_blocks:
        persist_block_progress(prepared, ())
    outcomes = (dispatcher or _execute_adaptive_dispatch)(
        prepared,
        resources=resources,
        policy=policy,
        objective_metric=metric,
        objective_mode=mode,
        objective=objective,
        historical_results=tuple(reused),
        parallelism=parallelism,
        telemetry=telemetry,
        on_result=retain_required_queue,
    )
    persist_budget()
    if telemetry is not None:
        trials = tuple(sorted({int(value["trial_index"]) for value in specifications}))
        time_exhausted = (
            execution.max_time_seconds is not None
            and elapsed_before + time.monotonic() - started >= execution.max_time_seconds
        )
        telemetry.candidate_states(
            active=trials,
            ranked=trials,
            finished=True,
            finish_reason=(
                sequential_finish_reason
                or ("TIME_BUDGET" if time_exhausted else "FIXED_DESIGN_COMPLETE")
            ),
        )
    return (
        tuple({result.run_id: result for result in (*reused, *outcomes)}.values())
        if recovering
        else outcomes
    )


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
                    from lambdaforge.training.orchestration.ProcessGuard import ProcessGuard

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
    project_root = WorkRunner._project_root(source.parent)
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


def _execute_adaptive_group(
    specifications: Sequence[Mapping[str, Any]],
    policy: AdaptiveSearchPolicy,
    *,
    dispatcher: StudyDispatcher | None = None,
) -> tuple[WorkResult, ...]:
    """Interleave new candidates and probability-driven shared-seed evidence."""
    if not specifications:
        return ()
    study_execution_id = str(specifications[0]["execution_id"])
    definition = specifications[0]["definition"]
    resources = ResourceRequest.from_mapping(definition["resources"])
    objective = definition.get("objective") or {}
    metric = str(objective["metric"])
    mode = str(objective["mode"])
    objective_evaluator = ObjectiveUtility(objective)
    parallelism = _adaptive_parallelism(resources, policy)
    by_trial: dict[int, list[Mapping[str, Any]]] = {}
    for specification in specifications:
        by_trial.setdefault(int(specification["trial_index"]), []).append(specification)
    all_trials = sorted(by_trial)
    raw_design = definition.get("study_design")
    design_mapping = raw_design if isinstance(raw_design, Mapping) else {}
    raw_seed_source = design_mapping.get("seed_source")
    seed_source = raw_seed_source if isinstance(raw_seed_source, Mapping) else {}
    replicate_stream = (
        ProjectSeedStream.from_mapping({**seed_source, "role": "replicate"})
        if seed_source.get("kind") == "project-stream"
        else None
    )
    confirmation_stream = (
        ProjectSeedStream(
            str(seed_source["namespace"]),
            role="confirmation",
        )
        if policy.confirmation_auto and seed_source.get("namespace")
        else None
    )
    candidate_budget = min(policy.candidate_budget or len(all_trials), len(all_trials))
    candidate_parameters = {
        trial: dict(by_trial[trial][0].get("trial_parameters", {})) for trial in all_trials
    }
    parameter_space = ParameterSpace.from_schema(
        policy.parameter_space, tuple(candidate_parameters.values())
    )
    initial_design = InitialDesignPlanner.plan(
        candidate_parameters,
        parameter_space,
        candidate_budget=candidate_budget,
        startup_trials=policy.startup_trials,
    )
    startup_trial_count = len(initial_design.anchors)
    anchor_trials = set(initial_design.trials)
    anchor_states: dict[int, AnchorState] = {trial: "RESERVED" for trial in anchor_trials}
    anchor_obligations = {
        anchor.trial: tuple(anchor.obligations) for anchor in initial_design.anchors
    }
    anchor_replacements: list[dict[str, Any]] = []
    control_root = Path(str(specifications[0]["execution_dir"])) / "hpo-control"
    control_root.mkdir(parents=True, exist_ok=True)
    decisions_path = control_root / "decisions.jsonl"
    state_path = control_root / "state.json"
    restored_state: dict[str, Any] = {}
    if (
        not bool(specifications[0].get("restart"))
        and state_path.is_file()
        and not state_path.is_symlink()
    ):
        try:
            decoded_state = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                isinstance(decoded_state, dict)
                and int(decoded_state.get("state_version", 0)) >= 4
                and decoded_state.get("execution_id") == study_execution_id
            ):
                restored_state = decoded_state
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            restored_state = {}
    decision_number = 0
    if decisions_path.is_file():
        with decisions_path.open(encoding="utf-8") as existing_decisions:
            decision_number = sum(1 for _ in existing_decisions)

    def record_decision(action: str, **evidence: Any) -> None:
        nonlocal decision_number
        decision_number += 1
        event = {
            "event_version": 2,
            "decision": decision_number,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": action,
            **evidence,
        }
        with decisions_path.open("a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if telemetry is not None:
            telemetry.controller_decision(event)

    seed_count = max(len(values) for values in by_trial.values())
    completed: dict[int, list[WorkResult]] = {trial: [] for trial in all_trials}
    outcomes: list[WorkResult] = []
    telemetry = StudyTelemetry.from_environment()
    if telemetry is not None and (
        not restored_state or not (telemetry.root / "index.json").is_file()
    ):
        telemetry.initialize(
            name=str(definition["name"]),
            execution_id=str(specifications[0]["execution_id"]),
            strategy="adaptive",
            objective=objective,
            specifications=(),
            planned_runs=candidate_budget * seed_count
            + min(policy.confirmation_top_k, candidate_budget) * len(policy.confirmation_seeds),
            planned_candidates=candidate_budget,
            design=(
                {
                    **dict(definition.get("study_design", {})),
                    "evidence": {
                        "evidence_plan_version": 1,
                        "required_run_count": 0,
                        "optional_run_count": 0,
                        "requirements": [],
                        "dynamic": True,
                    },
                }
                if isinstance(definition.get("study_design"), Mapping)
                else None
            ),
        )
    print(
        f"[hpo] action-adaptive search: candidate_budget={candidate_budget} "
        f"proposal_pool={len(all_trials)} startup={startup_trial_count} "
        f"seeds={seed_count} "
        f"parallel={parallelism} runs_per_gpu={policy.runs_per_gpu}",
        flush=True,
    )
    record_decision(
        "INITIALIZE",
        candidate_budget=candidate_budget,
        proposal_pool_size=len(all_trials),
        startup_trials_configured=policy.startup_trials,
        startup_trials_effective=startup_trial_count,
        search_seed_budget=seed_count,
        slots_total=parallelism,
        policy=policy.to_dict(),
        objective=objective,
        seed_stream_metadata=seed_source,
        control_state_path=str(state_path),
        controller_value_policy={
            "meaning": "automatic-performance-and-scientific-value-per-observed-cost",
            "manual_weights": False,
        },
        survival_acquisition=SurvivalAcquisitionPolicy().to_dict(),
        initial_design=initial_design.to_dict(),
    )
    selector = AdaptiveSampler(
        candidate_parameters, mode=mode, parameter_space=policy.parameter_space
    )
    bayesian = BayesianSampler(
        candidate_parameters, mode=mode, parameter_space=policy.parameter_space
    )
    survival_model = SurvivalModel(candidate_parameters, parameter_space=parameter_space)
    racer = AdaptiveSeedRacer(
        mode=mode,
        margin=policy.equivalence_margin,
        probability_threshold=policy.seed_probability_threshold,
    )
    candidate_generator = (
        DeterministicCandidateGenerator(policy.parameter_space)
        if policy.candidate_budget is None
        and any(
            isinstance(rule, Mapping) and ("range" in rule or "when" in rule)
            for rule in policy.parameter_space.values()
        )
        else None
    )
    seed_templates = tuple(dict(value) for value in by_trial[all_trials[0]])
    first_trial_keys = set(candidate_parameters[all_trials[0]])
    fixed_parameters = {
        key: value
        for key, value in seed_templates[0]["parameters"].items()
        if key not in first_trial_keys
    }

    def extend_candidate_window() -> bool:
        """Materialize the next deterministic prefix only when planning needs it."""
        nonlocal candidate_budget, selector, bayesian, survival_model
        if candidate_generator is None:
            return False
        current = len(all_trials)
        batch = max(32, min(256, policy.proposal_pool_size))
        try:
            generated = candidate_generator.extend(current, batch)
        except ValueError:
            return False
        if not generated:
            return False
        for offset, parameters in enumerate(generated, current + 1):
            trial = offset
            templates_for_trial: list[Mapping[str, Any]] = []
            for raw_template in seed_templates:
                value = dict(raw_template)
                value["trial_index"] = trial
                value["trial_parameters"] = dict(parameters)
                value["parameters"] = {**fixed_parameters, **dict(parameters)}
                templates_for_trial.append(value)
            all_trials.append(trial)
            by_trial[trial] = templates_for_trial
            completed[trial] = []
            candidate_parameters[trial] = dict(parameters)
        candidate_budget = len(all_trials)
        selector = AdaptiveSampler(
            candidate_parameters, mode=mode, parameter_space=policy.parameter_space
        )
        bayesian = BayesianSampler(
            candidate_parameters, mode=mode, parameter_space=policy.parameter_space
        )
        survival_model = SurvivalModel(candidate_parameters, parameter_space=parameter_space)
        record_decision(
            "EXPAND_CANDIDATE_GENERATOR",
            generator_version=candidate_generator.version,
            previous_prefix=current,
            expanded_prefix=len(all_trials),
            reason="scientific planning requested candidates beyond the materialized prefix",
        )
        return True

    proposed: list[int] = []
    proposal_numbers: dict[int, int] = {}
    pool_trials_by_proposal: dict[int, int] = {}
    inflight_by_trial: dict[int, int] = {}
    pending_fidelity_by_trial: dict[int, float] = {}
    pending_observations: list[tuple[int, float]] = []
    scheduled_run_keys: set[tuple[int, int | None, str, int]] = set()
    pending_actions: dict[tuple[int, int | None, str, int], dict[str, Any]] = {}
    recovering = bool(specifications[0].get("study_recovery"))
    recovery_runs: list[tuple[int, WorkResult]] = []

    if restored_state:
        required_prefix = max(
            [
                *restored_state.get("proposed_pool_trials", ()),
                *(int(key) for key in restored_state.get("public_trial_map", {})),
                *(
                    int(value["candidate_pool_index"])
                    for value in restored_state.get("pending_actions", ())
                    if isinstance(value, Mapping) and value.get("candidate_pool_index") is not None
                ),
            ],
            default=0,
        )
        while required_prefix > len(all_trials):
            if not extend_candidate_window():
                raise ValueError("Cannot reconstruct the persisted candidate generator prefix.")
        raw_proposed = restored_state.get("proposed_pool_trials", ())
        proposed.extend(
            int(value)
            for value in raw_proposed
            if isinstance(value, int) and not isinstance(value, bool) and value in by_trial
        )
        raw_public = restored_state.get("public_trial_map", {})
        if isinstance(raw_public, Mapping):
            for raw_pool, raw_public_trial in raw_public.items():
                try:
                    pool_trial = int(raw_pool)
                    public_index = int(raw_public_trial)
                except (TypeError, ValueError):
                    continue
                if pool_trial in by_trial and public_index > 0:
                    proposal_numbers[pool_trial] = public_index
                    pool_trials_by_proposal[public_index] = pool_trial
        design_state = restored_state.get("initial_design", {})
        if isinstance(design_state, Mapping):
            raw_anchors = design_state.get("anchors", ())
            raw_replacement_anchors = design_state.get("replacement_anchors", ())
            anchors_to_restore = [
                value
                for collection in (raw_anchors, raw_replacement_anchors)
                if isinstance(collection, Sequence) and not isinstance(collection, str | bytes)
                for value in collection
            ]
            for raw_anchor in anchors_to_restore:
                if not isinstance(raw_anchor, Mapping):
                    continue
                raw_trial = raw_anchor.get("pool_trial")
                if not isinstance(raw_trial, int) or isinstance(raw_trial, bool):
                    continue
                state = str(raw_anchor.get("state", "RESERVED"))
                if state in {
                    "RESERVED",
                    "WAITING_FOR_RESOURCES",
                    "DISPATCHED",
                    "OBSERVED",
                    "CENSORED",
                    "INFEASIBLE",
                    "REPLACED",
                }:
                    anchor_states[raw_trial] = state  # type: ignore[assignment]
                obligations = raw_anchor.get("obligations", ())
                if isinstance(obligations, Sequence) and not isinstance(obligations, str | bytes):
                    anchor_obligations[raw_trial] = tuple(str(value) for value in obligations)
                if state not in {"INFEASIBLE", "REPLACED"}:
                    anchor_trials.add(raw_trial)
                else:
                    anchor_trials.discard(raw_trial)
            raw_replacements = design_state.get("replacements", ())
            if isinstance(raw_replacements, Sequence) and not isinstance(
                raw_replacements, str | bytes
            ):
                anchor_replacements.extend(
                    dict(value) for value in raw_replacements if isinstance(value, Mapping)
                )
        for raw_run in restored_state.get("runs", ()):
            if not isinstance(raw_run, Mapping):
                continue
            raw_path = raw_run.get("result_path")
            if not isinstance(raw_path, str):
                continue
            result_path = Path(raw_path)
            if not result_path.is_file() or result_path.is_symlink():
                continue
            raw_pool_trial = raw_run.get("pool_trial")
            if not isinstance(raw_pool_trial, int) or isinstance(raw_pool_trial, bool):
                continue
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                result = _work_result_from_mapping(payload)
                pool_trial = raw_pool_trial
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
            if result.execution_id != study_execution_id or pool_trial not in completed:
                continue
            completed[pool_trial].append(result)
            outcomes.append(result)
        if recovering:
            for pool_trial, results in completed.items():
                completed[pool_trial] = list(latest_outcomes(results))
                recovery_runs.extend(
                    (pool_trial, result) for result in completed[pool_trial] if not result.ok
                )
                completed[pool_trial] = [result for result in completed[pool_trial] if result.ok]

    def scheduling_key(specification: Mapping[str, Any]) -> tuple[int, int | None, str, int]:
        raw_fidelity = specification.get("hpo_fidelity")
        target = int(raw_fidelity.get("target", 0)) if isinstance(raw_fidelity, Mapping) else 0
        return (
            int(specification.get("candidate_pool_index", specification["trial_index"])),
            int(specification["seed"]) if specification.get("seed") is not None else None,
            str(specification.get("hpo_phase", "search")),
            target,
        )

    def public_trial(pool_trial: int) -> int:
        public_trial = proposal_numbers.get(pool_trial)
        if public_trial is None:
            public_trial = max(proposal_numbers.values(), default=0) + 1
            proposal_numbers[pool_trial] = public_trial
            pool_trials_by_proposal[public_trial] = pool_trial
        return public_trial

    def prepared(
        pool_trial: int, raw: Mapping[str, Any], *, phase: str = "search"
    ) -> dict[str, Any]:
        value = dict(raw)
        value["candidate_pool_index"] = pool_trial
        value["trial_index"] = public_trial(pool_trial)
        value["hpo_phase"] = phase
        value["evidence_required"] = phase in {"confirmation", "scientific_continuation"}
        value["evidence_requirement"] = _evidence_requirement_record(
            value,
            kind=(
                "CONFIRMATION"
                if phase == "confirmation"
                else "SCIENTIFIC_CONTINUATION"
                if phase == "scientific_continuation"
                else "ADAPTIVE_OPTIONAL"
            ),
            required=bool(value["evidence_required"]),
        )
        if policy.fidelity is not None:
            value["hpo_fidelity"] = {
                "current": 0,
                "target": policy.fidelity.minimum,
                "maximum": policy.fidelity.maximum,
            }
        return value

    def mark_startup_anchor(value: dict[str, Any]) -> None:
        """Promote one minimum seed identity to the protected coverage obligation."""
        value["hpo_startup_anchor"] = True
        value["evidence_required"] = True
        value["evidence_requirement"] = _evidence_requirement_record(
            value,
            kind="STARTUP_COVERAGE",
            required=True,
        )

    def initial_specifications(pool_trial: int) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        available = list(by_trial[pool_trial])
        if replicate_stream is not None:
            template = dict(available[0])
            known = {value.get("seed") for value in available}
            for identity in replicate_stream.take(policy.min_seeds):
                if identity.value in known:
                    continue
                generated = dict(template)
                generated["seed"] = identity.value
                generated["seed_metadata"] = identity.to_dict()
                available.append(generated)
                known.add(identity.value)
        for raw in available[: policy.min_seeds]:
            value = dict(raw)
            value["candidate_pool_index"] = pool_trial
            value["trial_index"] = public_trial(pool_trial)
            value["hpo_phase"] = "search"
            value["evidence_required"] = True
            value["evidence_requirement"] = _evidence_requirement_record(
                value,
                kind="MINIMUM_REPLICATION",
                required=True,
            )
            if policy.fidelity is not None:
                value["hpo_fidelity"] = {
                    "current": 0,
                    "target": policy.fidelity.minimum,
                    "maximum": policy.fidelity.maximum,
                }
            values.append(value)
        return values

    def next_seed_specification(
        pool_trial: int, *, preferred_seed: int | None = None
    ) -> dict[str, Any] | None:
        attempted = {result.seed for result in completed[pool_trial]}
        available = list(by_trial[pool_trial])
        if preferred_seed is not None:
            available.sort(key=lambda value: value.get("seed") != preferred_seed)
        for raw in available:
            value = prepared(pool_trial, raw)
            if raw.get("seed") not in attempted and scheduling_key(value) not in scheduled_run_keys:
                return value
        if replicate_stream is not None:
            used = {value.get("seed") for value in by_trial[pool_trial]} | attempted
            ordinal = 0
            while True:
                identity = replicate_stream.at(ordinal)
                ordinal += 1
                if identity.value in used:
                    continue
                raw = dict(by_trial[pool_trial][0])
                raw["seed"] = identity.value
                raw["seed_metadata"] = identity.to_dict()
                return prepared(pool_trial, raw)
        return None

    def resume_specification(result: WorkResult) -> dict[str, Any] | None:
        if policy.fidelity is None or result.fidelity is None or not result.ok or result.pruned:
            return None
        preempted = result.termination_type == "scheduler_preempted"
        raw_observed = result.termination.get("observed_step")
        current = (
            int(raw_observed)
            if preempted and isinstance(raw_observed, int) and not isinstance(raw_observed, bool)
            else int(result.fidelity["target"])
        )
        if current >= policy.fidelity.maximum:
            return None
        pool_trial = pool_trial_for(result)
        raw = next(
            (value for value in by_trial[pool_trial] if value.get("seed") == result.seed),
            None,
        )
        if raw is None:
            return None
        value = prepared(pool_trial, raw)
        target = (
            int(result.fidelity["target"])
            if preempted
            else min(
                policy.fidelity.maximum,
                max(current + 1, current * policy.fidelity.reduction_factor),
            )
        )
        if target <= current:
            return None
        value["hpo_fidelity"] = {
            "current": current,
            "target": target,
            "maximum": policy.fidelity.maximum,
        }
        if preempted:
            value["hpo_resume_preempted"] = True
        if scheduling_key(value) in scheduled_run_keys:
            return None
        return value

    def scientific_continuation_specification(
        result: WorkResult,
        *,
        target_questions: Sequence[str],
    ) -> dict[str, Any] | None:
        """Resume one censored logical Run as a new checkpoint-compatible Attempt."""
        if result.termination_type != "performance_pruned" or not _result_checkpoint_available(
            result
        ):
            return None
        pool_trial = pool_trial_for(result)
        raw = next(
            (value for value in by_trial[pool_trial] if value.get("seed") == result.seed),
            None,
        )
        if raw is None:
            return None
        value = prepared(pool_trial, raw, phase="scientific_continuation")
        value["hpo_scientific_continuation"] = True
        value["hpo_probe_purpose"] = "SCIENTIFIC_CONTINUATION"
        value["hpo_target_questions"] = list(target_questions)
        value["hpo_original_prune"] = dict(result.termination)
        if policy.fidelity is not None:
            observed = result.termination.get(
                "common_step", result.termination.get("observed_step")
            )
            current = (
                int(observed)
                if isinstance(observed, int) and not isinstance(observed, bool)
                else int((result.fidelity or {}).get("current", 0))
            )
            unfinished_target = int((result.fidelity or {}).get("target", policy.fidelity.minimum))
            target = min(policy.fidelity.maximum, max(current + 1, unfinished_target))
            if target <= current:
                return None
            value["hpo_fidelity"] = {
                "current": current,
                "target": target,
                "maximum": policy.fidelity.maximum,
            }
        if scheduling_key(value) in scheduled_run_keys:
            return None
        return value

    def pool_trial_for(result: WorkResult) -> int:
        public_trial = int((result.trial or {"index": 0})["index"])
        return pool_trials_by_proposal[public_trial]

    def values_by_trial(*, final_only: bool = True) -> dict[int, dict[int | None, float]]:
        """Return one exact comparable rung for seed racing or final selection."""
        grouped = _candidate_values_by_rung(completed, metric=metric, objective=objective)
        eligible_rungs = [rung for rung in grouped if not final_only or rung[0] >= rung[1]]
        if not eligible_rungs:
            return {}
        # A new seed always starts at the lowest authored rung, so ADD_SEED comparisons use that
        # exact rung. Final ranking uses the full-budget rung. No heterogeneous values are merged.
        selected_rung = (max if final_only else min)(
            eligible_rungs, key=lambda rung: (rung[0] / max(1, rung[1]), rung)
        )
        return grouped[selected_rung]

    def observations() -> list[CandidateObservation]:
        return list(
            _candidate_observations(
                completed,
                metric=metric,
                objective=objective,
                racer=racer,
            )
        )

    def scientific_snapshot() -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        for pool_trial in proposed:
            runs = []
            latest_results: dict[int | None, WorkResult] = {}
            for candidate_result in completed[pool_trial]:
                previous = latest_results.get(candidate_result.seed)
                if previous is None or candidate_result.attempt_number >= previous.attempt_number:
                    latest_results[candidate_result.seed] = candidate_result
            for result in latest_results.values():
                unresolved_original_prune = bool(
                    result.termination.get("scientific_continuation")
                    and result.termination_type != "completed"
                    and isinstance(result.termination.get("original_prune"), Mapping)
                )
                runs.append(
                    {
                        "seed": result.seed,
                        "phase": result.study_phase,
                        "state": (
                            "pruned"
                            if result.termination_type == "performance_pruned"
                            or unresolved_original_prune
                            else result.status
                        ),
                        "final_objective": (
                            _result_objective(result, metric)
                            if result.termination_type == "completed"
                            else None
                        ),
                        "best_observed_objective": _result_objective(result, metric),
                        "fidelity": dict(result.fidelity or {}),
                        "censored": (
                            result.termination_type == "performance_pruned"
                            or unresolved_original_prune
                        ),
                        "scientific_continuation": bool(
                            result.termination.get("scientific_continuation")
                        ),
                        "original_prune": result.termination.get("original_prune"),
                    }
                )
            candidates.append(
                {
                    "trial": pool_trial,
                    "parameters": candidate_parameters[pool_trial],
                    "runs": runs,
                    "state": (
                        "pruned"
                        if runs and all(value["state"] == "pruned" for value in runs)
                        else "observed"
                    ),
                }
            )
        return ScientificQuestionAnalyzer.analyze(
            candidates,
            objective,
            practical_margin=policy.scientific_margin,
            fingerprint=str(specifications[0]["execution_id"]),
            candidate_pool=candidate_parameters,
            parameter_space=policy.parameter_space,
        )

    def propose(count: int) -> tuple[int, ...]:
        evidence = observations()
        observed_trials = {value.trial for value in evidence}
        censored_trials = sorted(
            trial
            for trial in proposed
            if trial not in observed_trials and any(result.pruned for result in completed[trial])
        )
        pending_trials = sorted(
            trial for trial, active_count in inflight_by_trial.items() if active_count > 0
        )
        survival_observations: list[SurvivalObservation] = []
        for trial in proposed:
            scientific = [
                result
                for result in completed[trial]
                if result.termination_type in {"completed", "performance_pruned"}
            ]
            if not scientific:
                continue
            candidate_weight = 1.0 / len(scientific)
            for result in scientific:
                fidelity = result.fidelity or {}
                target = int(fidelity.get("target", 1))
                maximum = max(1, int(fidelity.get("maximum", target)))
                evidence_weight = 1.0
                if result.termination_type == "performance_pruned":
                    termination = result.termination
                    probability = termination.get("probability_competitive")
                    threshold = termination.get("threshold")
                    observed_confirmations = termination.get("confirmations")
                    required_confirmations = termination.get("required_confirmations")
                    probability_strength = (
                        min(
                            1.0,
                            max(0.1, 1.0 - float(probability) / max(float(threshold), 1e-9)),
                        )
                        if isinstance(probability, int | float)
                        and not isinstance(probability, bool)
                        and isinstance(threshold, int | float)
                        and not isinstance(threshold, bool)
                        else 0.5
                    )
                    confirmation_strength = (
                        min(1.0, float(observed_confirmations) / float(required_confirmations))
                        if isinstance(observed_confirmations, int | float)
                        and not isinstance(observed_confirmations, bool)
                        and isinstance(required_confirmations, int | float)
                        and not isinstance(required_confirmations, bool)
                        and float(required_confirmations) > 0
                        else 0.5
                    )
                    evidence_weight = probability_strength * confirmation_strength
                survival_observations.append(
                    SurvivalObservation(
                        trial,
                        result.termination_type == "completed",
                        fidelity=target / maximum,
                        weight=candidate_weight * evidence_weight,
                    )
                )
        survival = survival_model.predict_all(survival_observations)
        use_bayesian = policy.sampler == "botorch" or (
            policy.sampler == "auto" and BayesianSampler.available()
        )
        if use_bayesian:
            try:
                selected = bayesian.propose(
                    evidence,
                    selected=proposed,
                    pending=pending_trials,
                    pending_fidelity=pending_fidelity_by_trial,
                    pending_observations=pending_observations,
                    censored=censored_trials,
                    survival=survival,
                    count=count,
                )
                if selected:
                    print("[hpo] START_NEW selected by BoTorch qLogNEI", flush=True)
                    record_decision(
                        "PROPOSE",
                        backend="botorch-qlognei",
                        requested=count,
                        selected=list(selected),
                        observed=len(evidence),
                        censored_trials=censored_trials,
                        survival_evidence=len(survival_observations),
                        surrogate_belief=dict(bayesian.last_diagnostics),
                    )
                    return selected
            except Exception as error:
                print(
                    f"[hpo] Bayesian proposal unavailable ({type(error).__name__}: {error}); "
                    "using deterministic k-NN fallback",
                    flush=True,
                )
                record_decision(
                    "SURROGATE_FALLBACK",
                    requested=policy.sampler,
                    fallback="mixed-knn",
                    error_type=type(error).__name__,
                    error=str(error),
                )
        selected = selector.propose(
            evidence,
            selected=proposed,
            pending=pending_trials,
            pending_fidelity=pending_fidelity_by_trial,
            pending_observations=pending_observations,
            censored=censored_trials,
            survival=survival,
            count=count,
        )
        if selected:
            record_decision(
                "PROPOSE",
                backend="mixed-knn",
                requested=count,
                selected=list(selected),
                observed=len(evidence),
                censored_trials=censored_trials,
                survival_evidence=len(survival_observations),
                surrogate_belief=dict(selector.last_diagnostics),
            )
        return selected

    restored_controller = restored_state.get("controller", {})
    restored_controller = restored_controller if isinstance(restored_controller, Mapping) else {}
    raw_elapsed = restored_controller.get("elapsed_seconds")
    restored_elapsed = (
        max(0.0, float(raw_elapsed))
        if isinstance(raw_elapsed, int | float) and not isinstance(raw_elapsed, bool)
        else 0.0
    )
    started = time.monotonic() - restored_elapsed
    raw_best = restored_controller.get("best_value")
    best_value: float | None = (
        float(raw_best)
        if isinstance(raw_best, int | float) and not isinstance(raw_best, bool)
        else None
    )
    stale_events = int(restored_controller.get("stale_events", 0) or 0)
    search_converged = bool(restored_controller.get("search_converged", False))
    default_confirmation_complete = not bool(policy.confirmation_auto or policy.confirmation_seeds)
    raw_confirmation_complete = restored_controller.get("confirmation_complete")
    confirmation_complete = (
        raw_confirmation_complete
        if isinstance(raw_confirmation_complete, bool)
        else default_confirmation_complete
    )
    convergence_state: dict[str, Any] = dict(
        restored_controller.get("convergence_state", {})
        if isinstance(restored_controller.get("convergence_state"), Mapping)
        else {}
    )

    def evaluate_automatic_convergence() -> StudyConvergenceState:
        scientific = scientific_snapshot()
        estimates = racer.estimates(values_by_trial())
        finite_errors = [
            value.standard_error
            for value in estimates.values()
            if math.isfinite(value.standard_error)
        ]
        noise_resolution = statistics.median(finite_errors) if finite_errors else 0.0
        opportunity = float(scientific.get("optimization_opportunity", math.inf))
        questions = [
            value
            for key in ("parameter_questions", "interaction_questions")
            for value in scientific.get(key, ())
            if isinstance(value, Mapping)
        ]
        stable_kinds = {
            "PREFERRED",
            "PREFERRED_REGION",
            "PRACTICALLY_EQUIVALENT",
            "FLAT",
            "NO_MATERIAL_EFFECT",
            "CONTEXT_DEPENDENT",
        }
        questions_resolved = bool(questions) and all(
            value.get("conclusion_kind") in stable_kinds
            and float(value.get("descriptive_stability", value.get("confidence", 0.0)))
            >= policy.conclusion_stability
            for value in questions
        )
        best = (
            (max if mode == "max" else min)(estimates, key=lambda trial: estimates[trial].mean)
            if estimates
            else None
        )
        contenders_stable = False
        if best is not None:
            incumbent = estimates[best]
            sign = 1.0 if mode == "max" else -1.0
            contenders_stable = all(
                trial == best
                or sign * (incumbent.mean - estimate.mean)
                >= (
                    (incumbent.standard_error if math.isfinite(incumbent.standard_error) else 0.0)
                    + (estimate.standard_error if math.isfinite(estimate.standard_error) else 0.0)
                    + (policy.scientific_margin or 0.0)
                )
                for trial, estimate in estimates.items()
            )
        resolution = max(policy.scientific_margin or 0.0, noise_resolution)
        optimization_stable = bool(estimates) and opportunity <= resolution
        required_response_debt = any(
            anchor_states.get(trial) not in {"OBSERVED"} for trial in anchor_trials
        ) or any(bool(value.get("evidence_required")) for value in pending_actions.values())
        _action, scientific_work, _evidence = next_event_action(
            1,
            preview=True,
            scientific_only=True,
            scientific_state=scientific,
        )
        useful = not optimization_stable or required_response_debt or bool(scientific_work)
        return StudyConvergenceState(
            policy.goal,
            optimization_stable,
            contenders_stable,
            questions_resolved,
            useful,
            confirmation_complete,
            len(outcomes),
        )

    def allowance() -> int:
        if policy.max_runs is None:
            return 2**31 - 1
        return max(0, policy.max_runs - len(outcomes))

    def within_time() -> bool:
        return (
            policy.max_time_seconds is None or time.monotonic() - started < policy.max_time_seconds
        )

    def persist_state() -> None:
        scientific = scientific_snapshot()

        def coverage_trial_state(trial: int, results: Sequence[WorkResult]) -> str:
            if inflight_by_trial.get(trial, 0) > 0:
                return "active"
            if results:
                latest_by_seed: dict[int | None, WorkResult] = {}
                for candidate_result in results:
                    previous = latest_by_seed.get(candidate_result.seed)
                    if (
                        previous is None
                        or candidate_result.attempt_number >= previous.attempt_number
                    ):
                        latest_by_seed[candidate_result.seed] = candidate_result
                if any(
                    latest.termination_type == "performance_pruned"
                    or (
                        latest.termination.get("scientific_continuation")
                        and latest.termination_type != "completed"
                        and isinstance(latest.termination.get("original_prune"), Mapping)
                    )
                    for latest in latest_by_seed.values()
                ):
                    return "pruned"
                if any(
                    latest.termination_type == "completed" for latest in latest_by_seed.values()
                ):
                    return "completed"
            if trial in proposed:
                return "pending"
            return anchor_states.get(trial, "never_attempted")

        coverage = CoverageState.summarize(
            initial_design,
            candidate_parameters,
            {trial: coverage_trial_state(trial, results) for trial, results in completed.items()},
            parameter_space,
            relevant_interactions=tuple(
                tuple(str(name) for name in value.get("parameters", ())[:2])
                for value in scientific.get("interaction_questions", ())
                if isinstance(value, Mapping)
            ),
        )
        design_state = initial_design.to_dict(anchor_states)
        if anchor_replacements:
            design_state["replacements"] = list(anchor_replacements)
            design_state["replacement_anchors"] = [
                {
                    "pool_trial": trial,
                    "state": anchor_states.get(trial, "RESERVED"),
                    "obligations": list(anchor_obligations.get(trial, ())),
                    "selection_reason": "hard-infeasible anchor replacement",
                }
                for trial in sorted(anchor_trials - set(initial_design.trials))
            ]
            active_anchor_states = [anchor_states.get(trial, "RESERVED") for trial in anchor_trials]
            design_state.update(
                {
                    "anchors_observed": active_anchor_states.count("OBSERVED"),
                    "anchors_censored": active_anchor_states.count("CENSORED"),
                    "anchors_pending": sum(
                        state in {"RESERVED", "WAITING_FOR_RESOURCES", "DISPATCHED"}
                        for state in active_anchor_states
                    ),
                }
            )
        atomic_json(
            state_path,
            {
                "state_version": 5,
                "execution_id": study_execution_id,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "proposed_pool_trials": list(proposed),
                "public_trial_map": {
                    str(pool_trial): public for pool_trial, public in proposal_numbers.items()
                },
                "completed_runs": len(outcomes),
                "controller": {
                    "best_value": best_value,
                    "stale_events": stale_events,
                    "search_converged": search_converged,
                    "confirmation_complete": confirmation_complete,
                    "convergence_state": convergence_state,
                    "elapsed_seconds": max(0.0, time.monotonic() - started),
                },
                "pruner_calibration": (
                    _pruner_calibration(
                        outcomes,
                        objective_evaluator,
                        min_step=policy.early_stopping_min_step,
                        confirmations=policy.early_stopping_confirmations,
                        probability_threshold=policy.early_stopping_probability_threshold,
                        margin=policy.early_stopping_equivalence_margin,
                    )
                    if policy.early_stopping
                    else None
                ),
                "scientific_understanding": scientific,
                "initial_design": design_state,
                "coverage": coverage,
                "runs": [
                    {
                        "trial": int((result.trial or {"index": 0})["index"]),
                        "seed": result.seed,
                        "phase": result.study_phase,
                        "status": result.status,
                        "run_id": result.run_id,
                        "attempt_id": result.attempt_id,
                        "pool_trial": pool_trials_by_proposal.get(
                            int((result.trial or {"index": 0})["index"])
                        ),
                        "result_path": str((result.run_dir / "result.json").resolve()),
                        "objective": _result_objective(result, metric),
                        "fidelity": dict(result.fidelity or {}),
                    }
                    for result in outcomes
                ],
                "pending_actions": list(pending_actions.values()),
            },
        )

    def pending_record(specification: Mapping[str, Any]) -> dict[str, Any]:
        """Persist only the identity and controller semantics needed to rebuild a dispatch."""
        return {
            "candidate_pool_index": int(
                specification.get("candidate_pool_index", specification["trial_index"])
            ),
            "trial_index": int(specification["trial_index"]),
            "seed": specification.get("seed"),
            "seed_metadata": dict(specification.get("seed_metadata") or {}),
            "phase": str(specification.get("hpo_phase", "search")),
            "fidelity": dict(specification.get("hpo_fidelity", {})),
            "startup_anchor": bool(specification.get("hpo_startup_anchor")),
            "evidence_required": bool(specification.get("evidence_required")),
            "evidence_requirement": dict(specification.get("evidence_requirement", {})),
            "opportunistic": bool(specification.get("hpo_opportunistic")),
            "scientific_continuation": bool(specification.get("hpo_scientific_continuation")),
            "resume_preempted": bool(specification.get("hpo_resume_preempted")),
            "probe_purpose": specification.get("hpo_probe_purpose"),
            "target_questions": list(specification.get("hpo_target_questions", ())),
            "scheduler_action": specification.get("hpo_scheduler_action"),
            "scheduler_priority": specification.get("hpo_scheduler_priority"),
            "original_prune": dict(specification.get("hpo_original_prune", {})),
        }

    def persist_pending_state() -> None:
        """Patch the durable dispatch identities without recomputing scientific analysis."""
        if not state_path.is_file() or state_path.is_symlink():
            return
        try:
            current = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(current, dict) or current.get("execution_id") != study_execution_id:
            return
        current["pending_actions"] = list(pending_actions.values())
        current["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, current)

    def next_event_action(
        capacity: int,
        *,
        preview: bool = False,
        scientific_only: bool = False,
        scientific_state: Mapping[str, Any] | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Plan the real frontier, optionally rolling back every planning mutation.

        Automatic convergence uses the preview with ``scientific_only=True``.  It therefore
        asks the same planner that dispatch uses, while ordinary optimization proposals are
        excluded and provisional public Trial allocation is transactionally discarded.
        """
        if not preview:
            return _next_event_action(
                capacity,
                scientific_only=scientific_only,
                scientific_state=scientific_state,
            )
        if not scientific_only:
            raise ValueError("A planning preview must be restricted to scientific actions.")
        proposed_before = list(proposed)
        proposal_numbers_before = dict(proposal_numbers)
        pool_trials_before = dict(pool_trials_by_proposal)
        try:
            return _next_event_action(
                capacity,
                scientific_only=True,
                scientific_state=scientific_state,
            )
        finally:
            proposed[:] = proposed_before
            proposal_numbers.clear()
            proposal_numbers.update(proposal_numbers_before)
            pool_trials_by_proposal.clear()
            pool_trials_by_proposal.update(pool_trials_before)

    def _next_event_action(
        capacity: int,
        *,
        scientific_only: bool,
        scientific_state: Mapping[str, Any] | None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Choose one action for a newly free slot from all currently useful action types."""
        if capacity < 1 or allowance() < 1 or not within_time():
            return "WAIT", [], {"reason": "budget-or-time-exhausted"}
        screening_stable = search_converged or scientific_only
        if (
            policy.candidate_budget is None
            and not screening_stable
            and len(proposed) >= candidate_budget
        ):
            extend_candidate_window()
        # ``min_seeds`` is evidence debt, not a hint. Once a candidate is public, each of its
        # first distinct seed identities must at least be attempted. Candidate acquisition may
        # stop at its budget, but that cannot silently cancel minimum replication.
        required_debt: list[dict[str, Any]] = []
        for pool_trial in proposed:
            terminal_seeds = {result.seed for result in completed[pool_trial]}
            for raw in by_trial[pool_trial][: policy.min_seeds]:
                seed = raw.get("seed")
                value = prepared(pool_trial, raw)
                value["evidence_required"] = True
                value["evidence_requirement"] = _evidence_requirement_record(
                    value,
                    kind="MINIMUM_REPLICATION",
                    required=True,
                )
                if pool_trial in anchor_trials and anchor_states.get(pool_trial) not in {
                    "OBSERVED",
                    "CENSORED",
                }:
                    mark_startup_anchor(value)
                if seed in terminal_seeds or scheduling_key(value) in scheduled_run_keys:
                    continue
                required_debt.append(value)
        if required_debt:
            required_debt.sort(
                key=lambda value: (
                    not bool(value.get("hpo_startup_anchor")),
                    int(value["trial_index"]),
                    str(value.get("seed")),
                )
            )
            selected = required_debt[:capacity]
            action = (
                "STARTUP_ANCHOR"
                if selected and all(value.get("hpo_startup_anchor") for value in selected)
                else "MINIMUM_REPLICATION"
            )
            return (
                action,
                selected,
                {
                    "reason": (
                        "protected initial-design coverage remains required"
                        if action == "STARTUP_ANCHOR"
                        else "authored replication.minimum evidence remains required after "
                        "candidate proposal"
                    ),
                    "score": None,
                    "required": True,
                    "remaining_required_identities": len(required_debt),
                    "alternatives": [],
                },
            )
        durations = [
            result.duration_seconds
            for result in outcomes
            if result.duration_seconds > 0 and result.termination_type != "scheduler_preempted"
        ]
        default_cost = statistics.fmean(durations) if durations else None
        options: list[tuple[float, int, str, dict[str, Any], dict[str, Any]]] = []
        scientific = (
            dict(scientific_state)
            if isinstance(scientific_state, Mapping)
            else scientific_snapshot()
        )
        optimization_weight = float(scientific["optimization_weight"])
        information_weight = float(scientific["information_weight"])
        # Goal is a priority preference, not a Boolean science gate.  Automatic normalization
        # preserves positive scientific value under ``optimize`` and positive optimization value
        # under ``understand``.
        goal_factors = {
            "optimize": (1.0, 0.25),
            "balanced": (1.0, 1.0),
            "understand": (0.25, 1.0),
        }
        optimization_factor, information_factor = goal_factors.get(policy.goal, (1.0, 1.0))
        optimization_weight *= optimization_factor
        information_weight *= information_factor
        weight_total = optimization_weight + information_weight
        if weight_total > 0:
            optimization_weight /= weight_total
            information_weight /= weight_total

        provisional_values = values_by_trial(final_only=False)
        eligible = [trial for trial in proposed if next_seed_specification(trial) is not None]
        # Do not spend an extra seed while a peer at the comparison rung is already in flight.
        # This is an event-driven wait, not a round barrier: unrelated new candidates may still
        # fill a free slot below, and the next completion immediately replans every queued action.
        seed_decisions = (
            racer.decisions(
                provisional_values,
                eligible=eligible,
                available_seeds={
                    trial: [
                        int(value["seed"])
                        for value in by_trial[trial]
                        if isinstance(value.get("seed"), int)
                        and not isinstance(value.get("seed"), bool)
                    ]
                    for trial in eligible
                },
                scientific=scientific,
                parameters=candidate_parameters,
                parameter_space=parameter_space,
            )
            if len(provisional_values) >= 2 or not pending_observations
            else ()
        )
        seed_noise = SeedNoiseModel.fit(provisional_values)
        calibration_inflight = seed_noise.variance is None and any(
            inflight_by_trial.get(trial, 0) > 0 and bool(values)
            for trial, values in provisional_values.items()
        )
        for decision in seed_decisions:
            # Serialize initial scale identification only; provisional calibration can still
            # request informative shared seeds in other contexts while evidence arrives.
            # If initial identification is already running, do not repeat
            # an arbitrary (possibly poor) candidate before its evidence arrives.
            if decision.purpose == "CALIBRATE_SEED_NOISE" and calibration_inflight:
                continue
            specification = next_seed_specification(
                decision.trial, preferred_seed=decision.recommended_seed
            )
            if specification is None:
                continue
            candidate_costs = [
                result.duration_seconds
                for result in completed[decision.trial]
                if result.duration_seconds > 0
            ]
            cost = statistics.fmean(candidate_costs) if candidate_costs else default_cost
            information_value = min(1.0, max(0.0, decision.information_value))
            optimization_value = information_value * max(
                decision.probability_competitive,
                1.0 - decision.probability_competitive,
            )
            cost_ratio = (
                cost / max(default_cost, 1e-9)
                if cost is not None and default_cost is not None
                else 1.0
            )
            value_proxy = (
                optimization_weight * optimization_value + information_weight * information_value
            )
            options.append(
                (
                    value_proxy / max(cost_ratio, 1e-9),
                    1,
                    decision.purpose,
                    specification,
                    {
                        "purpose": decision.purpose,
                        "probability_competitive": decision.probability_competitive,
                        "current_standard_error": (
                            decision.current_standard_error
                            if math.isfinite(decision.current_standard_error)
                            else None
                        ),
                        "expected_uncertainty_reduction": (decision.expected_uncertainty_reduction),
                        "optimization_value": optimization_value,
                        "information_value": information_value,
                        "controller_value": value_proxy,
                        "value_basis": ("incumbent-challenger-comparison-uncertainty-reduction"),
                        "expected_cost_seconds": cost,
                        "cost_ratio": cost_ratio,
                        "completed_seeds": decision.completed_seeds,
                        "recommended_shared_seed": decision.recommended_seed,
                        "global_seed_calibration_value": decision.global_calibration_value,
                        "affected_scientific_questions": decision.affected_questions,
                        "seed_noise_model": seed_noise.to_dict(),
                        "comparison_trials": list(decision.comparison_trials),
                        "target_questions": [
                            f"Which of Trial {decision.trial} and its challengers is "
                            "practically competitive?"
                        ],
                        "reason": (
                            "calibrate within-candidate seed noise without using "
                            "between-candidate spread"
                            if decision.purpose == "CALIBRATE_SEED_NOISE"
                            else "reduce uncertainty in incumbent/challenger comparisons "
                            "using paired evidence"
                            if decision.purpose == "ADD_SHARED_SEED"
                            else "reduce uncertainty in the incumbent before declaring it stable"
                            if decision.purpose == "REPLICATE_INCUMBENT"
                            else "reduce uncertainty in a practically relevant candidate comparison"
                        ),
                    },
                )
            )

        comparable_rungs = _candidate_values_by_rung(completed, metric=metric, objective=objective)
        pending_fidelities = {fidelity for _trial, fidelity in pending_observations}
        provisional = tuple(
            decision
            for (target, maximum), rung_values in comparable_rungs.items()
            if len(rung_values) >= 2 or target / max(1, maximum) not in pending_fidelities
            for decision in racer.decisions(rung_values, eligible=proposed)
        )
        competitive = {decision.trial for decision in provisional}
        if seed_count == 1 and comparable_rungs:
            # With one explicitly authored seed, that shared seed is the complete estimand rather
            # than an uncalibrated population mean. Promote only the best practical set at a rung;
            # when more seeds exist, the conservative probabilistic racer remains authoritative.
            latest_rung = max(
                comparable_rungs,
                key=lambda rung: (rung[0] / max(1, rung[1]), rung),
            )
            rung_values = comparable_rungs[latest_rung]
            rung_fraction = latest_rung[0] / max(1, latest_rung[1])
            # Do not promote the only completed candidate while a peer at the same rung is still
            # running.  This is a local comparison wait, not a global round barrier: unrelated
            # candidate and seed actions may still fill other slots.
            rung_means = (
                {
                    trial: statistics.fmean(values.values())
                    for trial, values in rung_values.items()
                    if values
                }
                if len(rung_values) >= 2 or rung_fraction not in pending_fidelities
                else {}
            )
            if rung_means:
                best_rung_value = (max if mode == "max" else min)(rung_means.values())
                margin = policy.scientific_margin or 0.0
                competitive = {
                    trial
                    for trial, value in rung_means.items()
                    if (best_rung_value - value if mode == "max" else value - best_rung_value)
                    <= margin
                }
        latest_by_seed: dict[tuple[int, int | None], WorkResult] = {}
        for trial in proposed:
            for result in completed[trial]:
                key = (trial, result.seed)
                target = int((result.fidelity or {}).get("target", 2**31 - 1))
                previous = latest_by_seed.get(key)
                if previous is None or target >= int((previous.fidelity or {}).get("target", -1)):
                    latest_by_seed[key] = result
                if result.termination_type == "scheduler_preempted":
                    competitive.add(trial)
        pruner_calibration = (
            _pruner_calibration(
                outcomes,
                objective_evaluator,
                min_step=policy.early_stopping_min_step,
                confirmations=policy.early_stopping_confirmations,
                probability_threshold=policy.early_stopping_probability_threshold,
                margin=policy.early_stopping_equivalence_margin,
            )
            if policy.early_stopping
            else {}
        )
        observed_coverage = pruner_calibration.get("interval_coverage_90")
        calibration_value = (
            max(
                0.0,
                float(pruner_calibration.get("advertised_interval_coverage", 0.9))
                - float(observed_coverage or 0.0),
            )
            / (1.0 + int(pruner_calibration.get("endpoint_residual_count", 0) or 0))
            if pruner_calibration
            and not pruner_calibration.get("strong_pruning_ready")
            and (len(proposed) < candidate_budget or scientific.get("scientific_uncertainty", 0))
            else 0.0
        )
        for (trial, _seed), result in latest_by_seed.items():
            if trial not in competitive and calibration_value <= 0:
                continue
            specification = resume_specification(result)
            if specification is None:
                continue
            fidelity = specification["hpo_fidelity"]
            current, target = int(fidelity["current"]), int(fidelity["target"])
            incremental_fraction = max(1, target - current) / max(1, current)
            base_cost = result.duration_seconds if result.duration_seconds > 0 else default_cost
            cost = max(1e-9, base_cost * incremental_fraction) if base_cost is not None else None
            maximum = max(1, int(fidelity["maximum"]))
            fidelity_gain = max(0.0, min(1.0, (target - current) / maximum))
            calibration_probe = trial not in competitive and calibration_value > 0
            information_value = min(
                1.0,
                (
                    calibration_value
                    if calibration_probe
                    else max(calibration_value, float(scientific["scientific_uncertainty"]))
                )
                * math.sqrt(fidelity_gain),
            )
            optimization_value = min(1.0, math.sqrt(fidelity_gain)) if trial in competitive else 0.0
            if calibration_probe:
                specification["hpo_pruner_calibration"] = True
                specification["hpo_probe_purpose"] = "PRUNER_CALIBRATION_EVIDENCE"
            combined_value = (
                optimization_weight * optimization_value + information_weight * information_value
            )
            value_proxy = combined_value
            cost_ratio = (
                cost / max(default_cost, 1e-9)
                if cost is not None and default_cost is not None
                else 1.0
            )
            options.append(
                (
                    combined_value / max(cost_ratio, 1e-9),
                    2,
                    (
                        "PRUNER_CALIBRATION_EVIDENCE"
                        if calibration_probe
                        else "RESUME_PREEMPTED"
                        if specification.get("hpo_resume_preempted")
                        else "PROMOTE_FIDELITY"
                    ),
                    specification,
                    {
                        "controller_value": value_proxy,
                        "optimization_value": optimization_value,
                        "information_value": information_value,
                        "value_basis": "fidelity-evidence-value-under-current-study-balance",
                        "expected_cost_seconds": cost,
                        "cost_ratio": cost_ratio,
                        "current": current,
                        "target": target,
                        "purpose": "PRUNER_CALIBRATION_EVIDENCE"
                        if calibration_probe
                        else "PROMOTE_FIDELITY",
                        "pruner_calibration_value": calibration_value,
                        "target_questions": [],
                        "reason": (
                            "complete a checkpointed curve to reduce endpoint "
                            "calibration uncertainty"
                            if calibration_probe
                            else "higher-fidelity evidence remains competitive per incremental cost"
                        ),
                    },
                )
            )

        # Performance pruning answers an optimization question only. A checkpointed censored
        # Run may still be the cheapest matched observation for an unresolved scientific question.
        scientific_questions = [
            value
            for key in ("parameter_questions", "interaction_questions")
            for value in scientific.get(key, ())
            if isinstance(value, Mapping) and float(value.get("entropy", 0.0) or 0.0) > 1e-12
        ]
        exact_contexts = []
        for trial, results in completed.items():
            latest_results: dict[int | None, WorkResult] = {}
            for candidate_result in results:
                previous = latest_results.get(candidate_result.seed)
                if previous is None or candidate_result.attempt_number >= previous.attempt_number:
                    latest_results[candidate_result.seed] = candidate_result
            unresolved_prune = any(
                candidate_result.termination_type == "performance_pruned"
                or (
                    candidate_result.termination.get("scientific_continuation")
                    and candidate_result.termination_type != "completed"
                    and isinstance(candidate_result.termination.get("original_prune"), Mapping)
                )
                for candidate_result in latest_results.values()
            )
            if not unresolved_prune and any(
                candidate_result.termination_type == "completed"
                for candidate_result in latest_results.values()
            ):
                exact_contexts.append(candidate_parameters[trial])
        for (trial, _seed), result in latest_by_seed.items():
            if result.termination_type != "performance_pruned":
                continue
            parameters = candidate_parameters[trial]
            relevant: list[tuple[float, Mapping[str, Any], tuple[str, ...]]] = []
            for question in scientific_questions:
                names = (
                    (str(question["parameter"]),)
                    if question.get("parameter") is not None
                    else tuple(str(value) for value in question.get("parameters", ())[:2])
                )
                if not names or any(name not in parameter_space.names for name in names):
                    continue
                entropy = min(1.0, max(0.0, float(question.get("entropy", 0.0))))
                matched_context = min(
                    (
                        parameter_space.distance(parameters, context, ignore=names)
                        for context in exact_contexts
                    ),
                    default=1.0,
                )
                relevance = entropy * (0.5 + 0.5 * matched_context)
                relevant.append((relevance, question, names))
            if not relevant:
                continue
            relevance, question, names = max(relevant, key=lambda value: value[0])
            question_text = str(
                question.get(
                    "question",
                    "Resolve " + " × ".join(names) + " with matched continuation evidence",
                )
            )
            specification = scientific_continuation_specification(
                result, target_questions=(question_text,)
            )
            if specification is None:
                continue
            fidelity = result.fidelity or {}
            reached = int(fidelity.get("current", 0))
            maximum = max(1, int(fidelity.get("maximum", fidelity.get("target", 1))))
            remaining_fraction = max(1 / maximum, 1.0 - reached / maximum)
            expected_cost = (
                result.duration_seconds * remaining_fraction / max(1e-6, 1 - remaining_fraction)
                if result.duration_seconds > 0 and remaining_fraction < 1
                else default_cost
            )
            cost_ratio = (
                expected_cost / max(default_cost, 1e-9)
                if expected_cost is not None and default_cost is not None
                else 1.0
            )
            information_value = min(1.0, relevance * math.sqrt(remaining_fraction))
            controller_value = information_weight * information_value
            options.append(
                (
                    controller_value / max(cost_ratio, 1e-9),
                    3,
                    "SCIENTIFIC_CONTINUATION",
                    specification,
                    {
                        "purpose": "SCIENTIFIC_CONTINUATION",
                        "optimization_value": 0.0,
                        "information_value": information_value,
                        "controller_value": controller_value,
                        "expected_uncertainty_reduction": relevance,
                        "expected_cost_seconds": expected_cost,
                        "cost_ratio": cost_ratio,
                        "checkpoint": str(result.run_dir.resolve().parent.parent / "checkpoints"),
                        "original_prune": dict(result.termination),
                        "target_questions": [question_text],
                        "reason": (
                            "a checkpointed performance-pruned Run is the most relevant "
                            "matched context for an unresolved scientific question"
                        ),
                    },
                )
            )

        proposal: tuple[int, ...] = ()
        if len(proposed) < candidate_budget and not screening_stable:
            proposal = propose(1)
        if len(proposed) < candidate_budget and provisional_values:
            costs_by_trial = {
                trial: statistics.fmean(
                    result.duration_seconds
                    for result in completed[trial]
                    if result.duration_seconds > 0
                )
                for trial in proposed
                if any(result.duration_seconds > 0 for result in completed[trial])
            }
            designed = ExperimentalDesignPolicy(
                candidate_parameters,
                mode=mode,
                practical_margin=policy.scientific_margin,
                parameter_space=policy.parameter_space,
            ).rank(
                provisional_values,
                selected=proposed,
                scientific_state=scientific,
                costs=costs_by_trial,
                required_candidates=proposal,
                search_covered=tuple(
                    trial
                    for trial, results in completed.items()
                    if any(
                        result.termination_type in {"completed", "performance_pruned"}
                        for result in results
                    )
                ),
                decision_key=f"{study_execution_id}:{decision_number}",
            )
            # Scientific design exposes a bounded ranked frontier.  Placement, not this layer,
            # decides which member fits now; selecting one candidate here would hide useful
            # backfill work whenever the nominal winner is resource-blocked.
            frontier_width = min(8, max(4, capacity), candidate_budget - len(proposed))
            candidates_to_value = list(designed[:frontier_width])
            if screening_stable:
                candidates_to_value = [
                    value for value in candidates_to_value if value.purpose != "OPTIMIZE"
                ]
            if proposal:
                optimization_candidate = next(
                    (value for value in designed if value.trial == proposal[0]), None
                )
                if optimization_candidate is not None and all(
                    value.trial != optimization_candidate.trial for value in candidates_to_value
                ):
                    candidates_to_value.append(optimization_candidate)
            for design in candidates_to_value:
                # Keep frontier alternatives private until they are actually selected.  Calling
                # ``initial_specifications`` here would allocate public Trial IDs and consume the
                # candidate budget for actions that placement may never dispatch.
                specification = dict(by_trial[design.trial][0])
                specification["candidate_pool_index"] = design.trial
                specification["trial_index"] = design.trial
                specification["hpo_probe_purpose"] = design.purpose
                specification["hpo_target_questions"] = list(design.target_questions)
                evidence = design.to_dict()
                evidence["pool_trial"] = design.trial
                options.append(
                    (
                        design.score,
                        0,
                        str(evidence["action"]),
                        specification,
                        evidence,
                    )
                )
        elif proposal:
            # No comparable outcome exists yet; preserve deterministic space-filling startup.
            specification = dict(by_trial[proposal[0]][0])
            specification["candidate_pool_index"] = proposal[0]
            specification["trial_index"] = proposal[0]
            options.append(
                (
                    1.0,
                    0,
                    "START_NEW",
                    specification,
                    {
                        "purpose": "EXPLORE_COVERAGE",
                        "optimization_value": None,
                        "information_value": None,
                        "expected_cost_seconds": default_cost,
                        "cost_ratio": 1.0,
                        "pool_trial": proposal[0],
                        "target_questions": [],
                        "reason": "collect the first comparable objective evidence",
                    },
                )
            )
        options = [value for value in options if value[0] > 1e-12]
        if not options:
            return "WAIT", [], {"reason": "no-scientifically-useful-action"}
        ranked_options = sorted(
            options,
            key=lambda value: (value[0], -value[1], -int(value[3]["trial_index"])),
            reverse=True,
        )
        score, _tie, action, _specification, evidence = ranked_options[0]
        specifications: list[dict[str, Any]] = []
        frontier_records: list[dict[str, Any]] = []
        seen: set[tuple[int, int | None, str, int]] = set()
        selected_new_trials: set[int] = set()
        for (
            option_score,
            _option_tie,
            option_action,
            option_specification,
            option_evidence,
        ) in ranked_options:
            if len(specifications) >= min(8, max(1, capacity)):
                break
            selected_specification = dict(option_specification)
            if option_action in {
                "START_NEW",
                "DESIGNED_PROBE",
                "COVER_PARAMETER_VALUE",
                "COVER_INTERACTION_CELL",
            }:
                pool_trial = int(option_evidence["pool_trial"])
                if pool_trial not in proposed:
                    if len(proposed) + len(selected_new_trials) >= candidate_budget:
                        continue
                selected_specification = initial_specifications(pool_trial)[0]
                if option_action != "START_NEW":
                    selected_specification["hpo_probe_purpose"] = option_evidence.get("purpose")
                    selected_specification["hpo_target_questions"] = list(
                        option_evidence.get("target_questions", ())
                    )
            selected_key = scheduling_key(selected_specification)
            if selected_key in seen or selected_key in scheduled_run_keys:
                continue
            seen.add(selected_key)
            selected_specification["hpo_scheduler_action"] = option_action
            selected_specification["hpo_scheduler_priority"] = float(option_score)
            raw_optimization_value = option_evidence.get("optimization_value")
            raw_information_value = option_evidence.get("information_value")
            normalized_value = (
                optimization_weight * float(raw_optimization_value)
                + information_weight * float(raw_information_value)
                if isinstance(raw_optimization_value, int | float)
                and not isinstance(raw_optimization_value, bool)
                and isinstance(raw_information_value, int | float)
                and not isinstance(raw_information_value, bool)
                else None
            )
            selected_specification["hpo_scientific_value"] = {
                "score": float(option_score),
                "normalized_value": normalized_value,
                "rank": len(specifications) + 1,
                "optimization_value": raw_optimization_value,
                "information_value": raw_information_value,
                "uncertainty": option_evidence.get(
                    "expected_uncertainty_reduction",
                    scientific.get("scientific_uncertainty"),
                ),
                "expected_cost_seconds": option_evidence.get("expected_cost_seconds"),
                "evidence_kind": option_evidence.get(
                    "value_basis",
                    option_evidence.get(
                        "value_method", option_evidence.get("purpose", option_action)
                    ),
                ),
            }
            specifications.append(selected_specification)
            pool_trial = int(
                selected_specification.get(
                    "candidate_pool_index", selected_specification["trial_index"]
                )
            )
            if pool_trial not in proposed:
                selected_new_trials.add(pool_trial)
            frontier_records.append(
                {
                    "action": option_action,
                    "trial": int(selected_specification["trial_index"]),
                    "score": option_score,
                    "purpose": option_evidence.get("purpose"),
                }
            )
        proposed.extend(sorted(selected_new_trials))
        alternatives = [
            {
                "action": value[2],
                "trial": int(value[3]["trial_index"]),
                "score": value[0],
                "controller_value": value[4].get("controller_value"),
                "optimization_value": value[4].get("optimization_value"),
                "information_value": value[4].get("information_value"),
                "expected_cost_seconds": value[4].get("expected_cost_seconds"),
            }
            for value in sorted(options, key=lambda item: item[0], reverse=True)[:6]
        ]
        return (
            action,
            specifications,
            {
                **evidence,
                "score": score,
                "alternatives": alternatives,
                "scientific_frontier": frontier_records,
                "optimization_opportunity": scientific["optimization_opportunity"],
                "scientific_uncertainty": scientific["scientific_uncertainty"],
                "optimization_weight": optimization_weight,
                "information_weight": information_weight,
                "study_phase": scientific["phase"],
                "reason": evidence.get(
                    "reason", "highest combined performance-and-information value per cost"
                ),
                "pending_context": [
                    {"trial": trial, "target_fidelity": fidelity}
                    for trial, fidelity in sorted(pending_fidelity_by_trial.items())[:12]
                ],
            },
        )

    def execute(
        scheduled: Sequence[dict[str, Any]],
        observed_trials: Sequence[int],
        *,
        deferred: Sequence[dict[str, Any]] = (),
        enter_confirmation_when_stable: bool = False,
    ) -> None:
        limited = list(scheduled[: allowance()])
        if not limited:
            return
        deferred_queue = deque(dict(value) for value in deferred)

        def register(values: Sequence[dict[str, Any]]) -> None:
            if telemetry is not None:
                telemetry.schedule(values)
            for value in values:
                key = scheduling_key(value)
                scheduled_run_keys.add(key)
                pending_actions[key] = pending_record(value)
                trial = int(value.get("candidate_pool_index", value["trial_index"]))
                inflight_by_trial[trial] = inflight_by_trial.get(trial, 0) + 1
                if trial in anchor_trials:
                    anchor_states[trial] = "DISPATCHED"
            persist_pending_state()

        register(limited)

        def next_dispatch_action(
            capacity: int,
        ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
            """Use the same scientific queue on completion and physical-capacity events."""
            retained: deque[dict[str, Any]] = deque()
            for value in deferred_queue:
                trial = int(value.get("candidate_pool_index", value["trial_index"]))
                if scheduling_key(value) in scheduled_run_keys:
                    continue
                if any(
                    result.seed == value.get("seed")
                    or (result.pruned and not value.get("evidence_required"))
                    for result in completed[trial]
                ):
                    pending_actions.pop(scheduling_key(value), None)
                    continue
                retained.append(value)
            deferred_queue.clear()
            deferred_queue.extend(retained)
            # Finish the breadth-first initial design before spending a newly free lane on
            # replication.  Both are protected evidence, but an unobserved anchor covers a new
            # part of the authored space whereas another seed only deepens an already observed
            # candidate.  This priority is independent of queue insertion order.
            protected_index = next(
                (i for i, value in enumerate(deferred_queue) if value.get("hpo_startup_anchor")),
                None,
            )
            if protected_index is None:
                protected_index = next(
                    (i for i, value in enumerate(deferred_queue) if value.get("evidence_required")),
                    None,
                )
            if protected_index is not None:
                protected = deferred_queue[protected_index]
                del deferred_queue[protected_index]
                is_anchor = bool(protected.get("hpo_startup_anchor"))
                action = "STARTUP_ANCHOR" if is_anchor else "MINIMUM_REPLICATION"
                return (
                    action,
                    [protected],
                    {
                        "reason": (
                            "protected initial-design coverage obligation remains unresolved"
                            if is_anchor
                            else "required minimum-replication evidence remains unresolved"
                        ),
                        "controller_value": None,
                        "value_basis": "protected-initial-design-debt",
                        "expected_cost_seconds": None,
                        "score": None,
                        "alternatives": [],
                        "obligations": next(
                            (
                                list(anchor.obligations)
                                for anchor in initial_design.anchors
                                if anchor.trial == int(protected["candidate_pool_index"])
                            ),
                            [],
                        ),
                    },
                )
            if search_converged and policy.convergence_patience > 0:
                # A positive authored patience is an explicit record-level early-stop policy,
                # not the automatic screening-stable hand-off. Preserve that deliberate hard
                # stop after already-promised evidence has been discharged.
                return (
                    "EXPLICIT_CONVERGENCE",
                    [],
                    {
                        "reason": "authored convergence patience was reached",
                        "convergence_state": convergence_state,
                        "alternatives": [],
                    },
                )
            if enter_confirmation_when_stable and search_converged and not confirmation_complete:
                return (
                    "AUTO_CONVERGED",
                    [],
                    {
                        "reason": "optimization screening is stable; confirmation has priority",
                        "convergence_state": convergence_state,
                        "alternatives": [],
                    },
                )
            action, specifications, evidence = next_event_action(capacity)
            if not specifications and deferred_queue:
                specifications = [deferred_queue.popleft()]
                action = "OPPORTUNISTIC_COVERAGE"
                evidence = {
                    "reason": "otherwise idle capacity can collect useful initial seed coverage",
                    "alternatives": [],
                }
            selected = {scheduling_key(value) for value in specifications}
            retained = deque(
                value for value in deferred_queue if scheduling_key(value) not in selected
            )
            deferred_queue.clear()
            deferred_queue.extend(retained)
            return action, specifications, evidence

        def observed(
            result: WorkResult,
            queued_specifications: Sequence[Mapping[str, Any]],
            pending_specifications: Sequence[Mapping[str, Any]],
        ) -> Sequence[dict[str, Any]]:
            nonlocal best_value, search_converged, stale_events, convergence_state
            pending_runs = len(pending_specifications)
            pending_fidelity_by_trial.clear()
            pending_observations.clear()
            for pending in pending_specifications:
                pending_trial = int(pending.get("candidate_pool_index", pending["trial_index"]))
                raw_fidelity = pending.get("hpo_fidelity")
                pending_fraction = (
                    int(raw_fidelity.get("target", 1)) / max(1, int(raw_fidelity.get("maximum", 1)))
                    if isinstance(raw_fidelity, Mapping)
                    else 1.0
                )
                pending_fidelity_by_trial[pending_trial] = max(
                    pending_fraction, pending_fidelity_by_trial.get(pending_trial, 0.0)
                )
                pending_observations.append((pending_trial, pending_fraction))
            trial = pool_trial_for(result)
            completed_key = (
                trial,
                result.seed,
                str(result.study_phase or "search"),
                int((result.fidelity or {}).get("target", 0)),
            )
            pending_actions.pop(completed_key, None)
            if result.termination_type == "scheduler_preempted":
                scheduled_run_keys.discard(completed_key)
            inflight_by_trial[trial] = max(0, inflight_by_trial.get(trial, 1) - 1)
            completed[trial].append(result)
            outcomes.append(result)
            if trial in anchor_trials:
                anchor_states[trial] = (
                    "CENSORED"
                    if result.termination_type == "performance_pruned"
                    else "OBSERVED"
                    if result.termination_type == "completed"
                    else anchor_states.get(trial, "DISPATCHED")
                )
            result_fidelity = result.fidelity or {}
            reached_final_fidelity = int(result_fidelity.get("target", 1)) >= int(
                result_fidelity.get("maximum", 1)
            )
            if (
                result.termination_type == "completed"
                and reached_final_fidelity
                and result.study_phase != "confirmation"
            ):
                final_estimates = racer.estimates(values_by_trial())
                if final_estimates:
                    current = (
                        max(value.mean for value in final_estimates.values())
                        if mode == "max"
                        else min(value.mean for value in final_estimates.values())
                    )
                    improvement = (
                        math.inf
                        if best_value is None
                        else current - best_value
                        if mode == "max"
                        else best_value - current
                    )
                    if improvement > policy.min_improvement:
                        best_value, stale_events = current, 0
                    else:
                        stale_events += 1
                    if (
                        policy.convergence_patience
                        and stale_events >= policy.convergence_patience
                        and not search_converged
                    ):
                        search_converged = True
                        record_decision(
                            "STOP_PROPOSING",
                            reason="full-fidelity-evidence-convergence",
                            stale_evidence_events=stale_events,
                            best_objective=best_value,
                            minimum_improvement=policy.min_improvement,
                        )
            if policy.candidate_budget is None and policy.automatic_stop:
                evaluated = evaluate_automatic_convergence()
                convergence_state = evaluated.to_dict()
                if evaluated.screening_stable and not search_converged:
                    search_converged = True
                    record_decision(
                        "STOP_PROPOSING",
                        reason=(
                            f"CONVERGED_{policy.goal.upper()}"
                            if evaluated.converged
                            else "SCREENING_STABLE_SCIENTIFIC_BACKFILL"
                            if confirmation_complete
                            else "SCREENING_STABLE_ENTER_CONFIRMATION"
                        ),
                        convergence_state=convergence_state,
                    )
            persist_state()
            if result.termination_type == "scheduler_preempted":
                record_decision(
                    "PAUSE",
                    trial=int((result.trial or {"index": 0})["index"]),
                    seed=result.seed,
                    observed_step=result.termination.get("observed_step"),
                    reason=result.termination.get("reason"),
                    checkpoint_required=bool(result.termination.get("checkpoint_required")),
                )
            elif result.termination_type == "performance_pruned":
                prune_event = dict(result.termination)
                prune_event.setdefault("trial", int((result.trial or {"index": 0})["index"]))
                prune_event.setdefault("seed", result.seed)
                record_decision(
                    "PERFORMANCE_PRUNE",
                    **prune_event,
                )
            if result.study_phase == "scientific_continuation":
                record_decision(
                    "SCIENTIFIC_CONTINUATION_COMPLETE",
                    trial=int((result.trial or {"index": 0})["index"]),
                    seed=result.seed,
                    termination_type=result.termination_type,
                    checkpoint_used=result.resumed_from_checkpoint,
                    target_questions=list(result.termination.get("target_questions", ())),
                    reason=(
                        "target continuation boundary produced new evidence"
                        if result.termination_type == "completed"
                        else "scientific continuation ended before complete response evidence"
                    ),
                )
            if result.study_phase == "confirmation":
                retained_confirmation = [dict(value) for value in queued_specifications]
                room = _confirmation_backfill_room(
                    parallelism=parallelism,
                    remaining_run_allowance=allowance(),
                    pending_runs=pending_runs,
                    queued_confirmation_runs=len(retained_confirmation),
                )
                if room <= 0 or not within_time():
                    return retained_confirmation
                action, backfill, evidence = next_event_action(room)
                backfill = [
                    value
                    for value in backfill
                    if value.get("hpo_phase") != "confirmation"
                    and scheduling_key(value) not in scheduled_run_keys
                ][:room]
                if not backfill:
                    return retained_confirmation
                for specification in backfill:
                    specification["hpo_scheduler_action"] = action
                    specification["hpo_confirmation_backfill"] = True
                register(backfill)
                record_decision(
                    "SCIENTIFIC_BACKFILL",
                    scheduler_action=action,
                    trials=[int(value["trial_index"]) for value in backfill],
                    reason=(
                        "confirmation retained priority; otherwise idle capacity collects the "
                        "highest-value safe scientific evidence"
                    ),
                    scientific_evidence=evidence,
                )
                return [*retained_confirmation, *backfill]
            if any(
                value.get("hpo_phase") == "confirmation"
                for value in (*queued_specifications, *pending_specifications)
            ):
                # A scientific backfill completion must not invalidate queued confirmation
                # identities. Refill only genuinely spare lanes and leave the confirmation block
                # intact so shared-seed semantics remain auditable.
                retained_during_confirmation = [dict(value) for value in queued_specifications]
                room = _confirmation_backfill_room(
                    parallelism=parallelism,
                    remaining_run_allowance=allowance(),
                    pending_runs=pending_runs,
                    queued_confirmation_runs=len(retained_during_confirmation),
                )
                if room <= 0 or not within_time():
                    return retained_during_confirmation
                action, backfill, evidence = next_event_action(room)
                backfill = [
                    value
                    for value in backfill
                    if value.get("hpo_phase") != "confirmation"
                    and scheduling_key(value) not in scheduled_run_keys
                ][:room]
                if backfill:
                    for specification in backfill:
                        specification["hpo_scheduler_action"] = action
                        specification["hpo_confirmation_backfill"] = True
                    register(backfill)
                    record_decision(
                        "SCIENTIFIC_BACKFILL",
                        scheduler_action=action,
                        trials=[int(value["trial_index"]) for value in backfill],
                        reason="a scientific backfill lane reopened during confirmation",
                        scientific_evidence=evidence,
                    )
                return [*retained_during_confirmation, *backfill]
            stale_queue = [dict(value) for value in queued_specifications]
            for stale in stale_queue:
                scheduled_run_keys.discard(scheduling_key(stale))
                pending_actions.pop(scheduling_key(stale), None)
                stale_trial = int(stale.get("candidate_pool_index", stale["trial_index"]))
                inflight_by_trial[stale_trial] = max(0, inflight_by_trial.get(stale_trial, 1) - 1)
            if result.termination_type == "performance_pruned" and deferred_queue:
                retained: deque[dict[str, Any]] = deque()
                while deferred_queue:
                    deferred_value = deferred_queue.popleft()
                    deferred_trial = int(
                        deferred_value.get("candidate_pool_index", deferred_value["trial_index"])
                    )
                    if deferred_trial != trial:
                        retained.append(deferred_value)
                        continue
                    if deferred_value.get("evidence_required"):
                        retained.append(deferred_value)
                        continue
                    if telemetry is not None:
                        telemetry.queued_action_cancelled(
                            deferred_value,
                            reason=(
                                "candidate received a candidate-level performance-prune decision"
                            ),
                        )
                    pending_actions.pop(scheduling_key(deferred_value), None)
                    record_decision(
                        "CANCEL_PLANNED_DISPATCH",
                        reason="candidate-level-performance-prune",
                        trial=int(deferred_value["trial_index"]),
                        seed=deferred_value.get("seed"),
                        started=False,
                        compute_seconds=0.0,
                    )
                deferred_queue.extend(retained)
            deferred_keys = {scheduling_key(value) for value in deferred_queue}
            for stale in stale_queue:
                stale_trial = int(stale.get("candidate_pool_index", stale["trial_index"]))
                key = scheduling_key(stale)
                if (
                    (not completed[stale_trial] or stale.get("evidence_required"))
                    and stale.get("hpo_phase", "search") == "search"
                    and key not in deferred_keys
                ):
                    deferred_queue.append(stale)
                    deferred_keys.add(key)
            # A completed identity can still be present in the local deferred queue when a
            # previously prepared dispatch frontier is invalidated at the same time as its
            # sibling finishes.  The scientific anchor remains represented by ``anchor_states``;
            # executing the same candidate/seed/fidelity again would be accidental replication.
            retained_deferred_identities = [
                value for value in deferred_queue if scheduling_key(value) not in scheduled_run_keys
            ]
            deferred_queue.clear()
            deferred_queue.extend(retained_deferred_identities)
            if not within_time():
                return ()
            # Start with the scientifically best action for each genuinely free slot.  When that
            # narrow frontier is resource-blocked, the dispatcher asks once for bounded additional
            # alternatives below.  This avoids materialising candidates that were never needed.
            free_slots = parallelism - pending_runs
            remaining_capacity = min(
                allowance() - pending_runs,
                free_slots,
            )
            if remaining_capacity <= 0:
                return ()
            action, specifications, evidence = next_dispatch_action(remaining_capacity)
            specifications = list(specifications[:remaining_capacity])
            if not specifications:
                for stale in stale_queue:
                    if stale.get("hpo_startup_anchor") or stale.get("evidence_required"):
                        key = scheduling_key(stale)
                        if key not in {scheduling_key(value) for value in deferred_queue}:
                            deferred_queue.append(stale)
                        record_decision(
                            "DEFER_REQUIRED_EVIDENCE",
                            reason="dispatch plan changed; scientific obligation remains reserved",
                            trial=int(stale["trial_index"]),
                            seed=stale.get("seed"),
                        )
                        continue
                    if telemetry is not None:
                        telemetry.queued_action_cancelled(
                            stale, reason="no longer useful after new HPO evidence"
                        )
                    record_decision(
                        "CANCEL_SCIENTIFIC_ACTION",
                        reason="superseded-by-new-evidence",
                        trial=int(stale["trial_index"]),
                        seed=stale.get("seed"),
                        phase=stale.get("hpo_phase", "search"),
                        started=False,
                        compute_seconds=0.0,
                        old_priority=stale.get("hpo_scheduler_priority"),
                        new_best_action="WAIT",
                        new_priority=None,
                        new_evidence={"termination_type": result.termination_type},
                    )
                return ()
            selected_keys = {scheduling_key(value) for value in specifications}
            retained_deferred: deque[dict[str, Any]] = deque()
            while deferred_queue:
                deferred_value = deferred_queue.popleft()
                if scheduling_key(deferred_value) not in selected_keys:
                    retained_deferred.append(deferred_value)
            deferred_queue.extend(retained_deferred)
            action_priority = evidence.get("score")
            for specification in specifications:
                # A deferred identity may have been provisionally labelled as minimum
                # replication before the initial-design controller classified it as a protected
                # anchor.  Persist the action that actually caused this dispatch.
                specification["hpo_scheduler_action"] = action
                if (
                    "hpo_scheduler_priority" not in specification
                    and isinstance(action_priority, int | float)
                    and not isinstance(action_priority, bool)
                ):
                    specification["hpo_scheduler_priority"] = float(action_priority)
            for stale in stale_queue:
                if scheduling_key(stale) in selected_keys:
                    continue
                if stale.get("hpo_startup_anchor") or stale.get("evidence_required"):
                    key = scheduling_key(stale)
                    if key not in {scheduling_key(value) for value in deferred_queue}:
                        deferred_queue.append(stale)
                    record_decision(
                        "CANCEL_PLANNED_DISPATCH",
                        reason="replanned before dispatch; protected anchor remains waiting",
                        trial=int(stale["trial_index"]),
                        seed=stale.get("seed"),
                        scientific_state="RESERVED",
                    )
                    continue
                cancellation = {
                    "reason": "superseded-by-new-evidence",
                    "trial": int(stale["trial_index"]),
                    "seed": stale.get("seed"),
                    "phase": stale.get("hpo_phase", "search"),
                    "target_fidelity": int((stale.get("hpo_fidelity") or {}).get("target", 0)),
                    "started": False,
                    "compute_seconds": 0.0,
                    "old_priority": stale.get("hpo_scheduler_priority"),
                    "new_best_action": action,
                    "new_priority": evidence.get("score"),
                    "new_evidence": {
                        "termination_type": result.termination_type,
                        "completed_trial": int((result.trial or {"index": 0})["index"]),
                        "completed_seed": result.seed,
                    },
                }
                if telemetry is not None:
                    telemetry.queued_action_cancelled(
                        stale, reason="superseded by new HPO evidence before dispatch"
                    )
                record_decision("CANCEL_SCIENTIFIC_ACTION", **cancellation)
            preemption = _request_scheduler_preemption(
                pending_specifications,
                alternatives=(
                    evidence.get("alternatives", ())
                    if isinstance(evidence.get("alternatives"), Sequence)
                    else ()
                ),
                selected_action=action,
                selected_trial=int(specifications[0]["trial_index"]),
                metric=metric,
                min_step=policy.early_stopping_min_step,
            )
            if preemption is not None:
                record_decision("PREEMPT", **preemption)
            elif pending_specifications:
                record_decision(
                    "CONTINUE",
                    running_runs=pending_runs,
                    reason="preemption benefit did not exceed checkpoint and hysteresis policy",
                    competing_action=action,
                    competing_priority=(
                        float(action_priority)
                        if isinstance(action_priority, int | float)
                        and not isinstance(action_priority, bool)
                        else None
                    ),
                )
            decision_evidence = {
                key: value
                for key, value in evidence.items()
                if key not in {"action", "trial", "seed"}
            }
            record_decision(
                action,
                **decision_evidence,
                trial=int(specifications[0]["trial_index"]),
                seed=specifications[0].get("seed"),
                completed_runs=len(outcomes),
                running_runs=pending_runs,
                queued_startup_runs=len(deferred_queue),
            )
            print(
                f"[hpo] {action} trial={specifications[0]['trial_index']} "
                f"seed={specifications[0].get('seed')} because {evidence.get('reason')}; "
                f"{pending_runs} Run(s) remain active",
                flush=True,
            )
            register(specifications)
            return specifications

        def resource_frontier(
            queued_specifications: Sequence[Mapping[str, Any]],
            pending_specifications: Sequence[Mapping[str, Any]],
        ) -> Sequence[dict[str, Any]]:
            """Refill from scientific debt as well as acquisition, without a terminal barrier."""
            capacity = min(
                8,
                _resource_frontier_room(
                    queued_specifications,
                    pending_specifications,
                    parallelism=parallelism,
                ),
                allowance() - len(queued_specifications) - len(pending_specifications),
            )
            if capacity <= 0 or not within_time():
                return ()
            action, specifications, evidence = next_dispatch_action(capacity)
            specifications = [
                value for value in specifications if scheduling_key(value) not in scheduled_run_keys
            ][:capacity]
            if not specifications:
                return ()
            for specification in specifications:
                specification["hpo_scheduler_action"] = action
                specification["hpo_resource_frontier_extension"] = True
            register(specifications)
            record_decision(
                "EXPAND_RESOURCE_FRONTIER",
                reason=(
                    "physical capacity requested another bounded scientific action "
                    "from initial coverage or adaptive acquisition"
                ),
                underlying_action=action,
                trials=[int(value["trial_index"]) for value in specifications],
                scientific_reason=evidence.get("reason"),
                queued_runs=len(queued_specifications),
                running_runs=len(pending_specifications),
            )
            return specifications

        def replace_infeasible_anchors(
            infeasible: Sequence[Mapping[str, Any]],
            reason: str,
        ) -> Sequence[dict[str, Any]]:
            replacements: list[dict[str, Any]] = []
            state_changed = False
            for old_specification in infeasible:
                old_trial = int(
                    old_specification.get("candidate_pool_index", old_specification["trial_index"])
                )
                if old_trial not in anchor_trials or not old_specification.get(
                    "hpo_startup_anchor"
                ):
                    continue
                anchor_states[old_trial] = "INFEASIBLE"
                state_changed = True
                pending_actions.pop(scheduling_key(old_specification), None)
                new_trial = initial_design.replacement(
                    old_trial,
                    candidates=candidate_parameters,
                    parameter_space=parameter_space,
                    unavailable=tuple(proposed),
                    obligation_keys=anchor_obligations.get(old_trial),
                )
                if new_trial is None:
                    continue
                old_public = proposal_numbers[old_trial]
                replacement_public = public_trial(new_trial)
                proposed[proposed.index(old_trial)] = new_trial
                scheduled_run_keys.discard(scheduling_key(old_specification))
                inflight_by_trial[old_trial] = max(0, inflight_by_trial.get(old_trial, 1) - 1)
                anchor_trials.remove(old_trial)
                anchor_trials.add(new_trial)
                anchor_states[old_trial] = "REPLACED"
                anchor_states[new_trial] = "RESERVED"
                obligations = anchor_obligations[old_trial]
                anchor_obligations[new_trial] = obligations
                value = prepared(new_trial, by_trial[new_trial][0])
                mark_startup_anchor(value)
                value["hpo_probe_purpose"] = "EXPLORE_COVERAGE"
                value["hpo_target_questions"] = [
                    "Preserve the initial design obligations of a physically infeasible anchor"
                ]
                value["hpo_replaces_pool_trial"] = old_trial
                replacement = {
                    "old_pool_trial": old_trial,
                    "replacement_pool_trial": new_trial,
                    "old_public_trial": old_public,
                    "replacement_public_trial": replacement_public,
                    "obligations_preserved": list(obligations),
                    "physical_reason": reason,
                }
                anchor_replacements.append(replacement)
                if telemetry is not None:
                    telemetry.startup_anchor_replaced(
                        old_specification,
                        replacement_trial=replacement_public,
                        reason=reason,
                    )
                record_decision("REPLACE_STARTUP_ANCHOR", **replacement)
                replacements.append(value)
            if replacements:
                register(replacements)
            if state_changed:
                persist_state()
            return replacements

        def queued_candidate_cancelled(value: Mapping[str, Any]) -> None:
            pending_actions.pop(scheduling_key(value), None)
            persist_pending_state()
            record_decision(
                "CANCEL_PLANNED_DISPATCH",
                reason="candidate-level-performance-prune",
                trial=int(value["trial_index"]),
                seed=value.get("seed"),
                started=False,
                compute_seconds=0.0,
            )

        (dispatcher or _execute_adaptive_dispatch)(
            limited,
            resources=resources,
            policy=policy,
            objective_metric=metric,
            objective_mode=mode,
            objective=objective,
            historical_results=outcomes,
            parallelism=parallelism,
            telemetry=telemetry,
            on_result=observed,
            on_resource_blocked=resource_frontier,
            on_resource_infeasible=replace_infeasible_anchors,
            on_queued_cancel=queued_candidate_cancelled,
        )
        # The dispatcher returns only after both its process set and its mutable queue are empty;
        # queued actions invalidated by candidate pruning have no WorkResult callback to decrement
        # this controller-side pending counter.
        for trial in inflight_by_trial:
            inflight_by_trial[trial] = 0
        if telemetry is not None and observed_trials:
            telemetry.candidates_observed(observed_trials)

    startup = initial_design.trials
    if restored_state:
        if recovering and telemetry is not None:
            # Rebuild compact references if an older worker never published a usable index.
            restored_records = []
            for pool_trial, results in completed.items():
                for result in results:
                    restored_specification = prepared(
                        pool_trial,
                        {**dict(by_trial[pool_trial][0]), "seed": result.seed},
                        phase=result.study_phase or "search",
                    )
                    restored_specification["hpo_fidelity"] = dict(result.fidelity or {})
                    restored_records.append((restored_specification, result))
            telemetry.schedule([item for item, _result in restored_records])
            for restored_specification, result in restored_records:
                token = study_run_key(restored_specification)
                retained_path = telemetry.root / "runs" / f"{token}.json"
                retained = read_owned_json(retained_path) if retained_path.exists() else {}
                expected_state = "pruned" if result.pruned else result.status
                if (
                    retained.get("run_dir") != str(result.run_dir)
                    or retained.get("state") != expected_state
                ):
                    telemetry.run_finished(restored_specification, result)
            telemetry.resume()
        for pool_trial, results in completed.items():
            for result in results:
                if recovering and not result.ok:
                    continue
                scheduled_run_keys.add(
                    (
                        pool_trial,
                        result.seed,
                        str(result.study_phase or "search"),
                        int((result.fidelity or {}).get("target", 0)),
                    )
                )

        def restore_action(raw_action: Mapping[str, Any]) -> dict[str, Any] | None:
            raw_pool = raw_action.get("candidate_pool_index")
            if (
                not isinstance(raw_pool, int)
                or isinstance(raw_pool, bool)
                or raw_pool not in by_trial
            ):
                return None
            seed = raw_action.get("seed")
            raw = next((value for value in by_trial[raw_pool] if value.get("seed") == seed), None)
            if raw is None:
                # A generated shared/confirmation seed is durable identity, not a new draw.
                raw = {
                    **dict(by_trial[raw_pool][0]),
                    "seed": seed,
                    "seed_metadata": raw_action.get("seed_metadata", {}),
                }
            value = prepared(raw_pool, raw, phase=str(raw_action.get("phase", "search")))
            fidelity = raw_action.get("fidelity")
            if isinstance(fidelity, Mapping) and fidelity:
                value["hpo_fidelity"] = dict(fidelity)
            for persisted, runtime in (
                ("startup_anchor", "hpo_startup_anchor"),
                ("opportunistic", "hpo_opportunistic"),
                ("scientific_continuation", "hpo_scientific_continuation"),
                ("resume_preempted", "hpo_resume_preempted"),
                ("probe_purpose", "hpo_probe_purpose"),
                ("target_questions", "hpo_target_questions"),
                ("scheduler_action", "hpo_scheduler_action"),
                ("scheduler_priority", "hpo_scheduler_priority"),
                ("original_prune", "hpo_original_prune"),
                ("evidence_required", "evidence_required"),
                ("evidence_requirement", "evidence_requirement"),
            ):
                if persisted in raw_action and raw_action[persisted] is not None:
                    value[runtime] = raw_action[persisted]
            value["hpo_controller_restart"] = True
            # Recover the exact interrupted child checkpoint even after a compatible code fix.
            token = (
                f"trial-{public_trial(raw_pool):05d}-seed-{seed if seed is not None else 'none'}"
            )
            manifest_path = control_root / f"{token}.checkpoint.json"
            if manifest_path.is_file() and not manifest_path.is_symlink():
                checkpoint_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if checkpoint_manifest.get("checkpoint_root"):
                    checkpoint_root = Path(str(checkpoint_manifest["checkpoint_root"]))
                    if recovering and (
                        checkpoint_root.resolve() != checkpoint_root
                        or not checkpoint_root.is_relative_to(
                            Path(str(specifications[0]["execution_dir"])) / "runs"
                        )
                    ):
                        raise ValueError("Interrupted checkpoint is outside the owned execution.")
                    value["recovery_checkpoint_root"] = str(checkpoint_root)
                result_path = Path(str(checkpoint_manifest.get("run_dir", ""))) / "result.json"
                if recovering and result_path.is_file():
                    owned = Path(str(specifications[0]["execution_dir"])) / "runs"
                    if result_path.resolve() != result_path or not result_path.is_relative_to(
                        owned
                    ):
                        raise ValueError("Interrupted Run result is outside the owned execution.")
                    result = _work_result_from_mapping(read_owned_json(result_path))
                    target = int((result.fidelity or {}).get("target", 0))
                    if (
                        result.execution_id != study_execution_id
                        or result.seed != seed
                        or (result.trial or {}).get("index") != public_trial(raw_pool)
                        or (result.study_phase or "search")
                        != str(raw_action.get("phase", "search"))
                        or target != scheduling_key(value)[3]
                    ):
                        raise ValueError(
                            "Interrupted Run result does not match its persisted action."
                        )
                    if not any(previous.run_dir == result.run_dir for previous in outcomes):
                        outcomes.append(result)
                        if result.ok:
                            completed[raw_pool].append(result)
                    if result.ok:
                        scheduled_run_keys.add(scheduling_key(value))
            return value

        recovered: list[dict[str, Any]] = []
        for pool_trial, result in recovery_runs:
            value = restore_action(
                {
                    "candidate_pool_index": pool_trial,
                    "seed": result.seed,
                    "seed_metadata": dict(result.seed_metadata or {}),
                    "phase": result.study_phase or "search",
                    "fidelity": dict(result.fidelity or {}),
                    "startup_anchor": pool_trial in anchor_trials,
                    "evidence_required": True,
                }
            )
            if value is not None:
                value["recovery_checkpoint_root"] = str(
                    result.termination.get(
                        "recovery_checkpoint_root",
                        value.get(
                            "recovery_checkpoint_root", result.run_dir.parent.parent / "checkpoints"
                        ),
                    )
                )
                value["hpo_scheduler_action"] = "RECOVER_FAILED_RUN"
                recovered.append(value)
                record_decision(
                    "RECOVER_FAILED_RUN",
                    pool_trial=pool_trial,
                    public_trial=public_trial(pool_trial),
                    seed=result.seed,
                    previous_attempt=result.attempt_id,
                    result_path=str(result.run_dir / "result.json"),
                    reason="explicit Study retry after terminal failure",
                )
        recovered.extend(
            specification
            for value in restored_state.get("pending_actions", ())
            if isinstance(value, Mapping)
            for specification in [restore_action(value)]
            if specification is not None and scheduling_key(specification) not in scheduled_run_keys
        )
        recovered = list({scheduling_key(value): value for value in recovered}.values())
        recovered_keys = {scheduling_key(value) for value in recovered}
        for anchor_trial in sorted(anchor_trials):
            if anchor_states.get(anchor_trial) in {"OBSERVED", "CENSORED"}:
                continue
            attempted = {result.seed for result in completed[anchor_trial]}
            raw = next(
                (value for value in by_trial[anchor_trial] if value.get("seed") not in attempted),
                None,
            )
            if raw is None:
                continue
            value = prepared(anchor_trial, raw)
            mark_startup_anchor(value)
            value["hpo_probe_purpose"] = "EXPLORE_COVERAGE"
            value["hpo_target_questions"] = ["Restore protected initial-design evidence debt"]
            value["hpo_controller_restart"] = True
            if scheduling_key(value) not in recovered_keys:
                recovered.append(value)
                recovered_keys.add(scheduling_key(value))
        if not recovered and within_time() and allowance() > 0:
            _action, recovered, _evidence = next_event_action(min(parallelism, allowance()))
            for value in recovered:
                value["hpo_controller_restart"] = True
        record_decision(
            "RESTORE_CONTROLLER",
            reason="reconstructed durable candidates, attempts, anchors and pending actions",
            completed_runs=len(outcomes),
            proposed_candidates=len(proposed),
            pending_actions=len(recovered),
        )
        # Preserve the whole recovered queue before publishing a new state snapshot. A second
        # controller interruption must not lose deferred shared seeds/fidelity identities.
        pending_actions.update(
            (scheduling_key(value), pending_record(value)) for value in recovered
        )
        persist_state()
        if recovered:
            recovered_width = min(parallelism, allowance(), len(recovered))
            execute(
                recovered[:recovered_width],
                proposed,
                deferred=recovered[recovered_width:],
                enter_confirmation_when_stable=True,
            )
    else:
        proposed.extend(startup)
        record_decision(
            "START_NEW",
            reason="geometry-derived-protected-initial-design",
            pool_trials=list(startup),
            public_trials=[public_trial(trial) for trial in startup],
            initial_design=initial_design.to_dict(),
        )
        # Fill the first wave with distinct space-filling candidates before scheduling a second
        # seed for any candidate. This gives broad evidence without idling parallel hardware.
        startup_by_trial = [initial_specifications(trial) for trial in startup]
        startup_specs = [
            values[seed_index]
            for seed_index in range(max((len(values) for values in startup_by_trial), default=0))
            for values in startup_by_trial
            if seed_index < len(values)
        ]
        first_anchor_trials: set[int] = set()
        for value in startup_specs:
            pool_trial = int(value["candidate_pool_index"])
            first_for_anchor = pool_trial not in first_anchor_trials
            if first_for_anchor:
                first_anchor_trials.add(pool_trial)
                mark_startup_anchor(value)
            value["hpo_probe_purpose"] = "EXPLORE_COVERAGE"
            value["hpo_target_questions"] = ["Establish broad initial search-space evidence"]
        first_anchor_specs = [value for value in startup_specs if value.get("hpo_startup_anchor")]
        additional_anchor_specs = [
            value for value in startup_specs if not value.get("hpo_startup_anchor")
        ]
        first_wave_capacity = max(1, min(parallelism, allowance(), candidate_budget))
        opportunistic_trials = InitialDesignPlanner.opportunistic(
            candidate_parameters,
            parameter_space,
            reference=startup,
            count=max(0, first_wave_capacity - len(first_anchor_specs)),
        )
        opportunistic_specs: list[dict[str, Any]] = []
        for trial in opportunistic_trials:
            value = initial_specifications(trial)[0]
            value["hpo_probe_purpose"] = "OPPORTUNISTIC_COVERAGE"
            value["hpo_target_questions"] = [
                "Use otherwise idle startup capacity for broad non-protected coverage"
            ]
            value["hpo_opportunistic"] = True
            opportunistic_specs.append(value)
        proposed.extend(trial for trial in opportunistic_trials if trial not in proposed)
        persist_state()
        startup_width = max(
            1,
            min(
                parallelism,
                allowance(),
                len(first_anchor_specs) + len(opportunistic_specs),
            ),
        )
        # Only protected anchors reserve public candidate budget while waiting.
        initial_queue = [*first_anchor_specs, *opportunistic_specs, *additional_anchor_specs]
        execute(
            initial_queue[:startup_width],
            startup,
            deferred=initial_queue[startup_width:],
            enter_confirmation_when_stable=True,
        )

    estimates = racer.estimates(values_by_trial())
    ranked = sorted(
        estimates,
        key=lambda trial: estimates[trial].mean,
        reverse=mode == "max",
    )
    if policy.confirmation_auto and ranked:
        incumbent = estimates[ranked[0]]
        sign = 1.0 if mode == "max" else -1.0
        active = [
            trial
            for trial in ranked
            if sign * (incumbent.mean - estimates[trial].mean)
            <= (
                (incumbent.standard_error if math.isfinite(incumbent.standard_error) else 0.0)
                + (
                    estimates[trial].standard_error
                    if math.isfinite(estimates[trial].standard_error)
                    else 0.0
                )
                + (policy.scientific_margin or 0.0)
            )
        ]
        if len(active) == 1 and len(ranked) > 1:
            active.append(ranked[1])
    else:
        active = ranked[: max(1, min(len(ranked), policy.confirmation_top_k))]
    if policy.confirmation_auto and confirmation_stream is not None and active:
        used_seeds = {
            int(value["seed"])
            for values in by_trial.values()
            for value in values
            if value.get("seed") is not None
        }
        confirmation_values: dict[int, dict[int | None, float]] = {
            trial: {
                result.seed: objective_value
                for result in completed[trial]
                if result.study_phase == "confirmation"
                and result.termination_type == "completed"
                and (objective_value := _result_objective(result, metric)) is not None
            }
            for trial in active
        }
        used_seeds.update(result.seed for result in outcomes if result.seed is not None)
        confirmation_racer = AdaptiveSeedRacer(
            mode=mode,
            margin=policy.scientific_margin or 0.0,
            probability_threshold=policy.seed_probability_threshold,
        )
        ordinal = 0
        blocks = len(set.intersection(*(set(values) for values in confirmation_values.values())))
        restored_decisions = confirmation_racer.decisions(confirmation_values, eligible=active)
        confirmation_complete = blocks >= 2 and (
            not restored_decisions
            or max(value.information_value for value in restored_decisions)
            <= 1.0 - policy.conclusion_stability
        )
        confirmation_reason = "Fresh confirmation evidence has not yet been calibrated."
        while not confirmation_complete and within_time() and allowance() >= len(active):
            identity = confirmation_stream.at(ordinal)
            ordinal += 1
            if identity.value in used_seeds:
                continue
            used_seeds.add(identity.value)
            confirmation: list[dict[str, Any]] = []
            for trial in active:
                raw = dict(by_trial[trial][0])
                raw["seed"] = identity.value
                raw["seed_metadata"] = identity.to_dict()
                value = prepared(trial, raw, phase="confirmation")
                if policy.fidelity is not None:
                    value["hpo_fidelity"] = {
                        "current": 0,
                        "target": policy.fidelity.maximum,
                        "maximum": policy.fidelity.maximum,
                    }
                confirmation.append(value)
            record_decision(
                "CONFIRM",
                pool_trials=list(active),
                public_trials=[public_trial(trial) for trial in active],
                seed=identity.value,
                seed_identity=identity.to_dict(),
                block=blocks + 1,
                contender_reason="posterior/practically competitive uncertainty set",
                full_fidelity=(policy.fidelity.maximum if policy.fidelity is not None else None),
            )
            before = len(outcomes)
            execute(confirmation, active)
            block_results = [
                result
                for result in outcomes[before:]
                if result.study_phase == "confirmation" and result.seed == identity.value
            ]
            completed_block = 0
            for result in block_results:
                pool_trial = pool_trial_for(result)
                observed = _result_objective(result, metric)
                if result.termination_type == "completed" and observed is not None:
                    confirmation_values[pool_trial][identity.value] = observed
                    completed_block += 1
            if completed_block != len(active):
                confirmation_reason = (
                    "A fresh shared-seed confirmation block remained incomplete after "
                    "configured recovery."
                )
                record_decision(
                    "STOP_CONFIRMATION",
                    reason=confirmation_reason,
                    conclusion="CONFIRMATION_INCOMPLETE",
                    complete_blocks=blocks,
                )
                break
            blocks += 1
            decisions = confirmation_racer.decisions(
                confirmation_values,
                eligible=active,
            )
            information = max((value.information_value for value in decisions), default=0.0)
            calibrated = blocks >= 2
            stable = calibrated and (
                not decisions or information <= 1.0 - policy.conclusion_stability
            )
            confirmation_reason = (
                "Fresh shared-seed contender comparisons are stable under the versioned "
                "seed-information policy."
                if stable
                else "Another complete fresh shared-seed block can materially reduce uncertainty."
            )
            record_decision(
                "EVALUATE_CONFIRMATION",
                complete_blocks=blocks,
                contenders=[public_trial(trial) for trial in active],
                maximum_information_value=information,
                stability_target=policy.conclusion_stability,
                stable=stable,
                reason=confirmation_reason,
            )
            if stable:
                confirmation_complete = True
                record_decision(
                    "STOP_CONFIRMATION",
                    reason=confirmation_reason,
                    conclusion="STABLE_FRESH_CONFIRMATION",
                    complete_blocks=blocks,
                )
                break
        if not confirmation_complete and (not within_time() or allowance() < len(active)):
            record_decision(
                "STOP_CONFIRMATION",
                reason=(
                    "A hard Run/time budget stopped fresh confirmation before another complete "
                    "shared-seed block could start."
                ),
                conclusion="CONFIRMATION_BUDGET_EXHAUSTED",
                complete_blocks=blocks,
            )
    elif policy.confirmation_seeds and active and within_time() and allowance() > 0:
        confirmation_seeds = policy.confirmation_seeds
        explicit_confirmation: list[dict[str, Any]] = []
        for trial in active:
            for seed in confirmation_seeds:
                raw = dict(by_trial[trial][0])
                raw["seed"] = seed
                value = prepared(trial, raw, phase="confirmation")
                if policy.fidelity is not None:
                    value["hpo_fidelity"] = {
                        "current": 0,
                        "target": policy.fidelity.maximum,
                        "maximum": policy.fidelity.maximum,
                    }
                if scheduling_key(value) not in scheduled_run_keys:
                    explicit_confirmation.append(value)
        print(
            f"[hpo] CONFIRM contenders={len(active)} with {len(confirmation_seeds)} fresh seed(s)",
            flush=True,
        )
        record_decision(
            "CONFIRM",
            pool_trials=list(active),
            public_trials=[public_trial(trial) for trial in active],
            seeds=list(confirmation_seeds),
            seed_stream=None,
            contender_reason="posterior/practically competitive uncertainty set",
            full_fidelity=(policy.fidelity.maximum if policy.fidelity is not None else None),
        )
        execute(explicit_confirmation, active)
        expected_confirmation_runs = len(active) * len(confirmation_seeds)
        completed_confirmation_runs = sum(
            result.study_phase == "confirmation" and result.termination_type == "completed"
            for result in latest_outcomes(outcomes)
        )
        confirmation_complete = (
            expected_confirmation_runs > 0
            and completed_confirmation_runs >= expected_confirmation_runs
        )

    if (
        policy.candidate_budget is None
        and policy.automatic_stop
        and confirmation_complete
        and within_time()
        and allowance() > 0
    ):
        action, scientific_backfill, evidence = next_event_action(min(parallelism, allowance()))
        if scientific_backfill:
            record_decision(
                "SCIENTIFIC_BACKFILL",
                scheduler_action=action,
                trials=[int(value["trial_index"]) for value in scientific_backfill],
                reason=(
                    "fresh confirmation completed; remaining useful evidence gets spare capacity"
                ),
                scientific_evidence=evidence,
            )
            execute(scientific_backfill, active)

    if policy.candidate_budget is None and policy.automatic_stop:
        final_convergence = evaluate_automatic_convergence()
        convergence_state = final_convergence.to_dict()
        persist_state()

    final_pruning_audit = (
        _pruner_calibration(
            outcomes,
            objective_evaluator,
            min_step=policy.early_stopping_min_step,
            confirmations=policy.early_stopping_confirmations,
            probability_threshold=policy.early_stopping_probability_threshold,
            margin=policy.early_stopping_equivalence_margin,
        )
        if policy.early_stopping
        else {"status": "disabled"}
    )
    budget_exhausted = allowance() <= 0
    time_exhausted = not within_time()
    candidate_budget_reached = len(proposed) >= candidate_budget
    candidate_pool_exhausted = len(proposed) >= len(all_trials)
    finish_code = (
        "RUN_BUDGET"
        if budget_exhausted
        else "TIME_BUDGET"
        if time_exhausted
        else f"CONVERGED_{policy.goal.upper()}"
        if bool(convergence_state.get("converged"))
        else "CONFIRMATION_INCOMPLETE"
        if not confirmation_complete and bool(policy.confirmation_auto or policy.confirmation_seeds)
        else "EXPLICIT_RECORD_CONVERGENCE"
        if search_converged and policy.convergence_patience > 0
        else "CANDIDATE_BUDGET"
        if policy.candidate_budget is not None and candidate_budget_reached
        else "SEARCH_SPACE_EXHAUSTED"
        if candidate_pool_exhausted and candidate_generator is None
        else "NO_POSITIVE_VALUE_ACTION"
    )
    finish_reason = {
        "RUN_BUDGET": "run-budget-exhausted",
        "TIME_BUDGET": "time-budget-exhausted",
        "CONFIRMATION_INCOMPLETE": "confirmation-incomplete",
        "EXPLICIT_RECORD_CONVERGENCE": "explicit-record-convergence",
        "CANDIDATE_BUDGET": "candidate-budget-reached",
        "SEARCH_SPACE_EXHAUSTED": "candidate-pool-exhausted",
        "NO_POSITIVE_VALUE_ACTION": "no-positive-value-action",
    }.get(finish_code, finish_code.lower().replace("_", "-"))
    # Persist FINISH before producing the terminal Study snapshot.  Consumers must be able to
    # distinguish budget exhaustion from an explicitly requested early convergence policy.
    record_decision(
        "FINISH",
        reason=finish_reason,
        stop_code=finish_code,
        completed_runs=len(outcomes),
        proposed_candidates=len(proposed),
        candidate_budget=candidate_budget,
        ranked_public_trials=[public_trial(trial) for trial in ranked],
        confirmed_public_trials=[public_trial(trial) for trial in active],
        candidate_budget_reached=candidate_budget_reached,
        candidate_pool_exhausted=candidate_pool_exhausted,
        budget_exhausted=budget_exhausted,
        time_exhausted=time_exhausted,
        confirmation_complete=confirmation_complete,
        convergence_enabled=policy.convergence_patience > 0,
        pruning_audit=final_pruning_audit,
    )
    if telemetry is not None:
        telemetry.candidate_states(
            active=tuple(proposal_numbers[trial] for trial in active),
            ranked=tuple(proposal_numbers[trial] for trial in ranked),
            finished=True,
            finish_reason=finish_reason,
        )
    return latest_outcomes(outcomes) if recovering else tuple(outcomes)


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
                "code": _code_identity(WorkRunner._project_root(source.parent)),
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
    from lambdaforge.training.orchestration.ProcessGuard import ProcessGuard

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
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    mode = os.environ.get("LAMBDAFORGE_GPU_ACCESS_MODE", "")
    if gpu_count <= 0:
        return ()
    inherited = tuple(value.strip() for value in (raw or "").split(",") if value.strip())
    disabled = {"-1", "none", "nodevfiles", "void"}
    if inherited and any(value.lower() in disabled for value in inherited):
        inherited = ()
    if raw is not None and not inherited:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES is explicitly empty/disabled; refusing to invent or "
            "broaden the allocation. Wait for an authorized GPU grant before retrying."
        )
    if inherited:
        if len(set(inherited)) != len(inherited):
            raise RuntimeError("CUDA_VISIBLE_DEVICES contains duplicate allocated GPU tokens.")
        if len(inherited) < gpu_count and mode != "command":
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES grants {len(inherited)} GPU(s), but the Work requests "
                f"{gpu_count}; refusing to invent or broaden the allocation."
            )
        return inherited[:gpu_count]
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


def _resolve_inputs(
    value: Mapping[str, Any], source_dir: Path, *, bindings: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, WorkInput], dict[str, Any]]:
    inputs: dict[str, WorkInput] = {}

    def resolve(item: Any, name: str) -> tuple[Any, Any]:
        if isinstance(item, Mapping):
            if set(item) == {"result"}:
                from lambdaforge.work.ResultInput import resolve_result_input, result_identity

                historical, manifest = resolve_result_input(item["result"], source_dir)
                inputs[name] = WorkInput(
                    name,
                    "result",
                    historical.execution_id,
                    manifest,
                    content_id=historical.evidence_id,
                )
                return historical, result_identity(historical)
            if set(item) == {"product"}:
                from lambdaforge.products.dependency import product_identity, resolve_product_input

                product, manifest = resolve_product_input(item["product"], source_dir)
                inputs[name] = WorkInput(
                    name, "product", product.content_id, manifest, content_id=product.content_id
                )
                return product, dict(product_identity(product))
            if set(item) == {"file"}:
                configured = str(item["file"])
                path = Path(configured)
                path = path.resolve() if path.is_absolute() else (source_dir / path).resolve()
                digest, size = _bound_path_fingerprint(path, (bindings or {}).get(name), name)
                record = WorkInput(name, "file", configured, path, digest, size_bytes=size)
                inputs[name] = record
                return path, {"file": {"sha256": digest, "size_bytes": size}}
            if set(item) == {"dataset"}:
                reference = dataset_reference(item["dataset"])
                cluster = os.environ.get("LAMBDAFORGE_CLUSTER", "local")
                resolution = DatasetResolver(
                    dataset_registry(source_dir),
                    environment=cluster,
                    managed_environment=cluster,
                    source_dir=source_dir,
                ).resolve(reference)
                path = Path(resolution.location.uri)
                content_id = (
                    str(
                        resolution.identity.get("content_id")
                        or resolution.identity.get("dataset_id")
                        or ""
                    )
                    or None
                )
                verify_dataset_pin(reference.selector, content_id)
                record = WorkInput(
                    name, "dataset", resolution.exact_reference, path, content_id=content_id
                )
                inputs[name] = record
                return path, {"dataset": resolution.exact_reference, "content_id": content_id}
            resolved: dict[str, Any] = {}
            identities: dict[str, Any] = {}
            for key, nested in item.items():
                resolved[str(key)], identities[str(key)] = resolve(nested, f"{name}.{key}")
            return resolved, identities
        if isinstance(item, list):
            pairs = [resolve(nested, f"{name}[{index}]") for index, nested in enumerate(item)]
            return [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        return item, item

    parameters: dict[str, Any] = {}
    identities: dict[str, Any] = {}
    for key, item in value.items():
        parameters[str(key)], identities[str(key)] = resolve(item, str(key))
    return parameters, inputs, identities


def _identity_values(
    value: Any,
    source_dir: Path,
    *,
    bindings: Mapping[str, Any] | None = None,
    role: str = "",
    dataset_lookup: DatasetLookup | None = None,
) -> Any:
    """Resolve typed input identity while retaining output references as logical values."""
    if isinstance(value, Mapping):
        if set(value) == {"result"}:
            from lambdaforge.work.ResultInput import resolve_result_input, result_identity

            historical, _manifest = resolve_result_input(value["result"], source_dir)
            return result_identity(historical)
        if set(value) == {"product"}:
            from lambdaforge.products.dependency import product_identity, resolve_product_input

            product, _manifest = resolve_product_input(value["product"], source_dir)
            return dict(product_identity(product))
        if set(value) == {"file"}:
            configured = str(value["file"])
            path = Path(configured)
            path = path.resolve() if path.is_absolute() else (source_dir / path).resolve()
            digest, size = _bound_path_fingerprint(path, (bindings or {}).get(role), role)
            return {"file": {"sha256": digest, "size_bytes": size}}
        if set(value) == {"dataset"}:
            selector = dataset_reference(value["dataset"]).selector
            content_id = (
                dataset_lookup(selector)
                if dataset_lookup is not None
                else registered_dataset_id(source_dir, selector)
            )
            return {"dataset": selector, "content_id": content_id}
        return {
            str(key): _identity_values(
                item,
                source_dir,
                bindings=bindings,
                role=f"{role}.{key}" if role else str(key),
                dataset_lookup=dataset_lookup,
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [
            _identity_values(
                item,
                source_dir,
                bindings=bindings,
                role=f"{role}[{index}]",
                dataset_lookup=dataset_lookup,
            )
            for index, item in enumerate(value)
        ]
    return value


def _bound_path_fingerprint(
    path: Path, binding: Mapping[str, Any] | None, role: str
) -> tuple[str, int]:
    if binding is None:
        return _path_fingerprint(path)
    from lambdaforge.work.staged_input_identity import bound_file_identity

    return bound_file_identity(path, binding, role)


def _path_fingerprint(path: Path) -> tuple[str, int]:
    if not path.exists() or path.is_symlink():
        raise FileNotFoundError(f"File input is missing or symbolic: {path}")
    digest, size = fingerprint(path)
    return f"sha256:{digest}", size


def _code_identity(project_root: Path) -> dict[str, Any]:
    """Use the submitting project's identity embedded in a remote bundle when present."""
    embedded = project_root / "code-identity.json"
    if (
        os.environ.get("LAMBDAFORGE_BUNDLE") == "1"
        and embedded.is_file()
        and not embedded.is_symlink()
    ):
        value = json.loads(embedded.read_text(encoding="utf-8"))
        if isinstance(value, dict) and {"provider", "revision"}.issubset(value):
            return value
        raise ValueError(f"Invalid embedded code identity: {embedded}")
    return CodeIdentity.capture(project_root).to_dict()


def _consumer_package(project_root: Path) -> dict[str, str | None]:
    """Capture the installable consumer name/version without storing its repository."""
    pyproject = project_root / "pyproject.toml"
    if not pyproject.is_file() or pyproject.is_symlink():
        return {"name": None, "version": None}
    try:
        value = tomli.loads(pyproject.read_text(encoding="utf-8"))
        project = value.get("project", {})
        name = str(project.get("name") or "").strip() or None
        declared = str(project.get("version") or "").strip() or None
        installed = metadata.version(name) if name is not None else None
        return {"name": name, "version": installed or declared}
    except metadata.PackageNotFoundError:
        return {"name": name, "version": declared}
    except (OSError, TypeError, ValueError):
        return {"name": None, "version": None}


def _work_resources(value: Mapping[str, Any]) -> WorkResources:
    return WorkResources(
        int(value["cpu_cores"]),
        int(value["ram_bytes"]),
        int(value["gpu_count"]),
        int(value["gpu_memory_bytes"]),
        float(value["runtime_seconds"]) if value["runtime_seconds"] is not None else None,
        int(value["storage_bytes"]),
        int(value["processes"]),
    )


def _seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _work_result_from_mapping(value: Mapping[str, Any]) -> WorkResult:
    from lambdaforge.work.models import WorkArtifact

    resources = value.get("resources", {}).get("requested", {})
    return WorkResult(
        str(value["name"]),
        str(value["work_class"]),
        str(value["execution_id"]),
        str(value["run_id"]),
        str(value["attempt_id"]),
        int(value["attempt_number"]),
        str(value["scientific_fingerprint"]),
        str(value["status"]),
        Path(str(value["run_dir"])),
        str(value["created_at_utc"]),
        str(value["started_at_utc"]),
        str(value["finished_at_utc"]),
        float(value["duration_seconds"]),
        int(value["seed"]) if value.get("seed") is not None else None,
        value.get("trial"),
        value.get("parameters", {}),
        tuple(
            WorkInput(**{**item, "path": Path(item["path"])}) for item in value.get("inputs", ())
        ),
        _work_resources(
            {
                "cpu_cores": resources.get("cpu", 1),
                "ram_bytes": resources.get("memory", 0),
                "gpu_count": resources.get("gpu", 0),
                "gpu_memory_bytes": resources.get("gpu_memory", 0),
                "runtime_seconds": resources.get("time"),
                "storage_bytes": resources.get("storage", 0),
                "processes": resources.get("processes", 1),
            }
        ),
        value.get("result"),
        value.get("outputs", {}),
        value.get("metrics", {}),
        int(value.get("metric_observations", 0)),
        tuple(WorkArtifact(**item) for item in value.get("artifacts", ())),
        value.get("datasets", {}),
        str(value.get("environment_manifest", "environment.json")),
        str(value.get("logs", "work.log")),
        value.get("failure"),
        bool(value.get("resumed_from_checkpoint", False)),
        str(value["job_id"]) if value.get("job_id") is not None else None,
        bool(value.get("pruned", False)),
        str(value["prune_reason"]) if value.get("prune_reason") is not None else None,
        int(value["gpu_index"]) if value.get("gpu_index") is not None else None,
        str(value["gpu_token"]) if value.get("gpu_token") is not None else None,
        str(value["study_phase"]) if value.get("study_phase") is not None else None,
        value.get("fidelity"),
        value.get("objective_observation"),
        str(
            value.get(
                "termination_type",
                "performance_pruned"
                if value.get("pruned")
                else "completed"
                if value.get("status") == "succeeded"
                else "scientific_failed",
            )
        ),
        value.get("termination", {}),
        value.get("seed_metadata", {}),
        tuple(Path(path) for path in value.get("scalar_mirror_paths", ())),
    )


class _Tee:
    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second

    def write(self, value: str) -> int:
        self.first.write(value)
        self.first.flush()
        self.second.write(value)
        self.second.flush()
        return len(value)

    def flush(self) -> None:
        self.first.flush()
        self.second.flush()
