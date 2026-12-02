"""Adaptive Study scientific controller, budget tracking, and state persistence.

Separates scientific planning (candidate acquisition, seed allocation, fidelity
promotion, scientific continuation, convergence, and confirmation) from
computational dispatch in ``resource_scheduler.py``.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.hpo.AdaptiveSampler import AdaptiveSampler, CandidateObservation
from lambdaforge.hpo.AdaptiveSearch import AdaptiveSearchPolicy
from lambdaforge.hpo.AdaptiveStatistics import AdaptiveSeedRacer
from lambdaforge.hpo.BayesianSampler import BayesianSampler
from lambdaforge.hpo.CandidateGenerator import DeterministicCandidateGenerator
from lambdaforge.hpo.InitialDesign import AnchorState, CoverageState, InitialDesignPlanner
from lambdaforge.hpo.ObjectiveUtility import (
    ObjectiveUtility,
)
from lambdaforge.hpo.ParameterSpace import ParameterSpace
from lambdaforge.hpo.ScientificDesign import (
    ExperimentalDesignPolicy,
    ScientificQuestionAnalyzer,
    SeedNoiseModel,
)
from lambdaforge.hpo.SurvivalModel import (
    SurvivalAcquisitionPolicy,
    SurvivalModel,
    SurvivalObservation,
)
from lambdaforge.reproducibility.SeedProvider import ProjectSeedStream
from lambdaforge.work.design import StudyConvergenceState
from lambdaforge.work.dispatcher import StudyDispatcher
from lambdaforge.work.input_serialization import (
    _work_result_from_mapping,
)
from lambdaforge.work.models import (
    WorkResult,
    atomic_json,
)
from lambdaforge.work.pruning_evidence import (
    _candidate_observations,
    _candidate_values_by_rung,
    _pruner_calibration,
    _request_scheduler_preemption,
    _result_checkpoint_available,
    _result_objective,
)
from lambdaforge.work.recovery import (
    latest_outcomes,
    read_owned_json,
)
from lambdaforge.work.resource_scheduler import (
    _adaptive_parallelism,
    _confirmation_backfill_room,
    _execute_adaptive_dispatch,
    _resource_frontier_room,
)
from lambdaforge.work.run_executor import (
    _evidence_requirement_record,
)
from lambdaforge.work.study import StudyTelemetry, study_run_key


@dataclass
class AdaptiveBudgetTracker:
    """Authoritative Run-count and wall-clock budget tracker for an adaptive Study."""

    max_runs: int | None
    max_time_seconds: float | None
    started_monotonic: float = field(default_factory=time.monotonic)
    clock: Callable[[], float] = time.monotonic

    def elapsed_seconds(self) -> float:
        """Return non-negative wall-clock seconds elapsed since Study start."""
        return max(0.0, self.clock() - self.started_monotonic)

    def within_time(self) -> bool:
        """Return whether the wall-clock budget still permits scheduling work."""
        return self.max_time_seconds is None or self.elapsed_seconds() < self.max_time_seconds

    def allowance(self, completed_runs: int) -> int:
        """Return remaining Run allowance given completed Run count."""
        if self.max_runs is None:
            return 2**31 - 1
        return max(0, self.max_runs - completed_runs)

    def remaining_time_seconds(self) -> float | None:
        """Return remaining wall-clock seconds, or ``None`` when unbounded."""
        if self.max_time_seconds is None:
            return None
        return max(0.0, self.max_time_seconds - self.elapsed_seconds())


class AdaptiveControllerStateStore:
    """Durable state and decision journal for an adaptive Study controller."""

    def __init__(
        self,
        control_root: Path,
        execution_id: str,
        *,
        telemetry: StudyTelemetry | None = None,
    ) -> None:
        self.control_root = control_root
        self.control_root.mkdir(parents=True, exist_ok=True)
        self.execution_id = execution_id
        self.decisions_path = self.control_root / "decisions.jsonl"
        self.state_path = self.control_root / "state.json"
        self.telemetry = telemetry
        self.decision_number = 0
        if self.decisions_path.is_file():
            with self.decisions_path.open(encoding="utf-8") as existing_decisions:
                self.decision_number = sum(1 for _ in existing_decisions)

    def load_restored_state(self, *, restart: bool) -> dict[str, Any]:
        """Load validated controller state for recovery, or empty dict when absent/restarting."""
        if restart or not self.state_path.is_file() or self.state_path.is_symlink():
            return {}
        try:
            decoded_state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {}
        if (
            isinstance(decoded_state, dict)
            and int(decoded_state.get("state_version", 0)) >= 4
            and decoded_state.get("execution_id") == self.execution_id
        ):
            return decoded_state
        return {}

    def record_decision(self, action: str, **evidence: Any) -> dict[str, Any]:
        """Append one fsynced controller decision event to ``decisions.jsonl``."""
        self.decision_number += 1
        event = {
            "event_version": 2,
            "decision": self.decision_number,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": action,
            **evidence,
        }
        with self.decisions_path.open("a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if self.telemetry is not None:
            self.telemetry.controller_decision(event)
        return event

    def write_state(self, payload: Mapping[str, Any]) -> None:
        """Atomically persist the adaptive controller state snapshot."""
        atomic_json(self.state_path, dict(payload))

    @staticmethod
    def build_pending_record(specification: Mapping[str, Any]) -> dict[str, Any]:
        """Persist only the identity and controller semantics needed to rebuild a dispatch."""
        return {
            "candidate_pool_index": int(
                specification.get("candidate_pool_index", specification["trial_index"])
            ),
            "trial_index": int(specification["trial_index"]),
            "seed": specification.get("seed"),
            "seed_metadata": dict(specification.get("seed_metadata") or {}),
            "hpo_phase": str(specification.get("hpo_phase", "search")),
            "hpo_fidelity": dict(specification.get("hpo_fidelity") or {}),
            "hpo_scientific_continuation": bool(
                specification.get("hpo_scientific_continuation", False)
            ),
            "hpo_startup_anchor": bool(specification.get("hpo_startup_anchor", False)),
            "hpo_probe_purpose": str(specification.get("hpo_probe_purpose", "")),
            "hpo_target_questions": list(specification.get("hpo_target_questions") or ()),
            "hpo_pruner_calibration": bool(specification.get("hpo_pruner_calibration", False)),
            "hpo_opportunistic": bool(specification.get("hpo_opportunistic", False)),
            "hpo_scheduler_action": str(specification.get("hpo_scheduler_action", "")),
        }


class AdaptiveStudyController:
    """Orchestrate an adaptive Study across planning, dispatch, confirmation, and recovery."""

    def __init__(
        self,
        specifications: Sequence[Mapping[str, Any]],
        policy: AdaptiveSearchPolicy,
        *,
        dispatcher: StudyDispatcher | None = None,
    ) -> None:
        self.specifications = specifications
        self.policy = policy
        self.dispatcher = dispatcher

    def run(self) -> tuple[WorkResult, ...]:
        """Execute the adaptive Study and return all observed Run results."""
        specifications = self.specifications
        policy = self.policy
        dispatcher = self.dispatcher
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
        state_store = AdaptiveControllerStateStore(control_root, study_execution_id)
        state_path = state_store.state_path
        restored_state = state_store.load_restored_state(restart=bool(specifications[0].get("restart")))

        def record_decision(action: str, **evidence: Any) -> None:
            state_store.record_decision(action, **evidence)
        seed_count = max(len(values) for values in by_trial.values())
        completed: dict[int, list[WorkResult]] = {trial: [] for trial in all_trials}
        outcomes: list[WorkResult] = []
        telemetry = StudyTelemetry.from_environment()
        state_store.telemetry = telemetry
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

        budget = AdaptiveBudgetTracker(
            max_runs=policy.max_runs,
            max_time_seconds=policy.max_time_seconds,
            started_monotonic=started,
        )

        def allowance() -> int:
            return budget.allowance(len(outcomes))

        def within_time() -> bool:
            return budget.within_time()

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
            return state_store.build_pending_record(specification)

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

        def _plan_min_seed_debt(
            capacity: int,
        ) -> tuple[str, list[dict[str, Any]], dict[str, Any]] | None:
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
            return None

        def _score_seed_replications(
            scientific_state: Mapping[str, Any] | None,
        ) -> dict[str, Any]:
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
            return {
                "options": options,
                "scientific": scientific,
                "default_cost": default_cost,
                "optimization_weight": optimization_weight,
                "information_weight": information_weight,
                "provisional_values": provisional_values,
                "comparable_rungs": comparable_rungs,
                "pending_fidelities": pending_fidelities,
                "frontier_records": [],
            }

        def _score_fidelity_promotions(
            ctx: dict[str, Any],
        ) -> dict[tuple[int, int | None], WorkResult]:
            options = ctx["options"]
            scientific = ctx["scientific"]
            default_cost = ctx["default_cost"]
            optimization_weight = ctx["optimization_weight"]
            information_weight = ctx["information_weight"]
            comparable_rungs = ctx["comparable_rungs"]
            pending_fidelities = ctx["pending_fidelities"]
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

            return latest_by_seed

        def _score_scientific_continuations(
            ctx: dict[str, Any],
            latest_by_seed: Mapping[tuple[int, int | None], WorkResult],
        ) -> None:
            options = ctx["options"]
            scientific = ctx["scientific"]
            default_cost = ctx["default_cost"]
            information_weight = ctx["information_weight"]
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


        def _score_candidate_acquisitions(
            ctx: dict[str, Any],
            screening_stable: bool,
            capacity: int,
        ) -> None:
            options = ctx["options"]
            scientific = ctx["scientific"]
            default_cost = ctx["default_cost"]
            provisional_values = ctx["provisional_values"]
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
                    decision_key=f"{study_execution_id}:{state_store.decision_number}",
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

        def _select_best_scheduler_option(
            ctx: dict[str, Any],
            capacity: int,
        ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
            options = ctx["options"]
            scientific = ctx["scientific"]
            optimization_weight = ctx["optimization_weight"]
            information_weight = ctx["information_weight"]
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
            debt_action = _plan_min_seed_debt(capacity)
            if debt_action is not None:
                return debt_action
            ctx = _score_seed_replications(scientific_state)
            latest_by_seed = _score_fidelity_promotions(ctx)
            _score_scientific_continuations(ctx, latest_by_seed)
            _score_candidate_acquisitions(ctx, screening_stable, capacity)
            return _select_best_scheduler_option(ctx, capacity)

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


def _execute_adaptive_group(
    specifications: Sequence[Mapping[str, Any]],
    policy: AdaptiveSearchPolicy,
    *,
    dispatcher: StudyDispatcher | None = None,
) -> tuple[WorkResult, ...]:
    """Interleave new candidates and probability-driven shared-seed evidence."""
    if not specifications:
        return ()
    return AdaptiveStudyController(
        specifications,
        policy,
        dispatcher=dispatcher,
    ).run()


__all__ = [
    "AdaptiveBudgetTracker",
    "AdaptiveControllerStateStore",
    "AdaptiveStudyController",
    "_execute_adaptive_group",
]
