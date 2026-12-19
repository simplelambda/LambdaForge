"""Fixed experimental design execution and sequential/fixed recovery validation."""


from __future__ import annotations

import statistics
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.hpo.AdaptiveSearch import AdaptiveSearchPolicy
from lambdaforge.hpo.SequentialSweep import PairedSweepSequentialAnalyzer
from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
from lambdaforge.reproducibility.SeedProvider import ProjectSeedStream
from lambdaforge.work.adaptive_study import _execute_adaptive_group
from lambdaforge.work.config import RunDefinition, WorkConfig
from lambdaforge.work.design import ExecutionPolicy
from lambdaforge.work.dispatcher import StudyDispatcher
from lambdaforge.work.input_serialization import (
    _config_source,
    _expanded_variants,
    _resolve_inputs,
    _resolve_references,
    _work_result_from_mapping,
)
from lambdaforge.work.managed import (
    fingerprint,
)
from lambdaforge.work.models import (
    WorkResult,
    atomic_json,
)
from lambdaforge.work.pruning_evidence import (
    _result_objective,
)
from lambdaforge.work.recovery import (
    fixed_inventory,
    read_owned_json,
    sequential_execution,
    sequential_inventory,
)
from lambdaforge.work.RecoveryAllocationGuard import original_guard_values
from lambdaforge.work.resource_scheduler import (
    _adaptive_parallelism,
    _execute_adaptive_dispatch,
)
from lambdaforge.work.run_executor import (
    _bounded_objective_range,
    _evidence_requirement_record,
    _execute_run,
)
from lambdaforge.work.study import StudyTelemetry


def _execute_group(
    specifications: Sequence[Mapping[str, Any]],
    *,
    dispatcher: StudyDispatcher | None = None,
    default_dispatcher: StudyDispatcher | None = None,
) -> tuple[WorkResult, ...]:
    """Execute one Work definition serially or through its adaptive controller."""
    if specifications:
        raw = specifications[0]["definition"].get("search_policy")
        if isinstance(raw, Mapping):
            effective = dispatcher if dispatcher is not None else default_dispatcher
            return (
                _execute_adaptive_group(
                    specifications, AdaptiveSearchPolicy.from_search(raw), dispatcher=effective
                )
                if effective is not None
                else _execute_adaptive_group(
                    specifications, AdaptiveSearchPolicy.from_search(raw)
                )
            )
        design = specifications[0]["definition"].get("study_design")
        if isinstance(design, Mapping) and design.get("type") in {"sweep", "repeated"}:
            effective = dispatcher if dispatcher is not None else default_dispatcher
            return (
                _execute_fixed_evidence_group(specifications, dispatcher=effective)
                if effective is not None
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
        parameters = _resolve_references(definition.parameters, outputs)
        source = _config_source(config)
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
    original_path: Path | None = None,
) -> None:
    """Validate per-cell identities before dry-run returns or recovery writes its audit."""
    inventory = fixed_inventory(execution_dir, manifest=manifest, original_path=original_path)
    if inventory["design"]["type"] == "single":
        from lambdaforge.work.recovery import checkpoint_collection_preview

        checkpoint_collection_preview(execution_dir, inventory["latest"][(1, None)]["run_id"])
    variants = {trial: variant for trial, variant, _seed in _expanded_variants(definition)}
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



__all__ = [
    "_execute_fixed_evidence_group",
    "_execute_group",
    "_validate_fixed_recovery",
    "_validate_sequential_recovery",
]
