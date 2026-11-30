"""Reviewed operational ceilings, separate from immutable historical Study fingerprints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lambdaforge.work.config import WorkConfig

CONCURRENCY_RECOVERY_CONTRACT = "study-concurrency-v1"
CONCURRENCY_FIELDS = ("max_parallel", "runs_per_gpu")


def study_origin_execution(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
    designs = manifest.get("study_designs", ())
    if len(designs) != 1 or designs[0].get("type") not in {"sweep", "repeated", "adaptive"}:
        return None
    levels = manifest.get("resolved_configuration", {}).get("levels", ())
    if (
        len(levels) != 1
        or len(levels[0]) != 1
        or not isinstance(levels[0][0].get("execution"), Mapping)
    ):
        raise ValueError(
            "Original resolved Study execution policy is missing/corrupt; recovery refused."
        )
    return levels[0][0]["execution"]


def inherit_concurrency(config: WorkConfig, manifest: Mapping[str, Any]) -> WorkConfig:
    """Omitted fields retain last approved ceilings; explicitly authored values win."""
    if study_origin_execution(manifest) is None:
        return config
    previous = manifest.get("operational_execution", {})
    if not previous:
        return config
    raw = config.raw.get("execution") or {}
    search = config.raw.get("search") or {}
    inherited: dict[str, Any] = {
        name: (None if previous[name] == "auto" else previous[name])
        for name in CONCURRENCY_FIELDS
        if name in previous and name not in raw and name not in search
    }
    if not inherited:
        return config
    level = config.levels[0]
    definition = level.runs[0]
    execution = replace(definition.execution_policy, **inherited)
    policy = replace(definition.search_policy, **inherited) if definition.search_policy else None
    return replace(
        config,
        levels=(
            replace(
                level, runs=(replace(definition, execution_policy=execution, search_policy=policy),)
            ),
        ),
    )


def recovery_control_plan(config: WorkConfig, manifest: Mapping[str, Any]) -> dict[str, Any]:
    from lambdaforge.work.RecoveryAllocationGuard import operational_recovery_plan

    origin = study_origin_execution(manifest)
    if origin is None:
        return operational_recovery_plan(config, manifest)
    definition = config.levels[0].runs[0]
    if len(config.levels) != 1 or len(config.levels[0].runs) != 1 or not definition.study_expected:
        raise ValueError("Study recovery requires its original single Study topology.")
    effective = definition.execution_policy.to_dict()
    for name in CONCURRENCY_FIELDS:
        if name not in origin:
            raise ValueError(f"Missing authoritative original execution.{name}.")
    for name, value in effective.items():
        if name not in CONCURRENCY_FIELDS and origin.get(name) != value:
            raise ValueError(
                f"Study recovery requires unchanged execution.{name}: "
                f"original={origin.get(name)!r}, selected={value!r}. "
                "Budgets/retry policy are not concurrency overrides."
            )
    previous = manifest.get("operational_execution", origin)
    changes = {
        "execution." + name: {
            "original": origin[name],
            "effective": effective[name],
            "previous_effective": previous.get(name, origin[name]),
            "inherited": name not in (config.raw.get("execution") or {})
            and name not in (config.raw.get("search") or {})
            and name in manifest.get("operational_execution", {}),
            "reason": "Concurrency ceiling only; resource admission and GPU grants still apply",
        }
        for name in CONCURRENCY_FIELDS
        if origin.get(name) != effective[name]
    }
    # A reviewed reversion to the origin is also a change of effective operational policy.
    for name in CONCURRENCY_FIELDS:
        if name not in origin:
            raise ValueError(f"Missing authoritative original execution.{name}.")
        if (
            previous.get(name, origin[name]) != effective[name]
            and "execution." + name not in changes
        ):
            changes["execution." + name] = {
                "original": origin[name],
                "effective": effective[name],
                "previous_effective": previous[name],
                "inherited": False,
                "reason": "Explicit reversion of the previously approved concurrency ceiling",
            }
    if not changes:
        return {}
    return {
        "contract": CONCURRENCY_RECOVERY_CONTRACT,
        "changes": changes,
        "approval_required": True,
        "original_execution": dict(origin),
        "effective_execution": effective,
        "packing": {
            "requested_gpus": definition.resources.gpu_count,
            "max_parallel": effective["max_parallel"],
            "runs_per_gpu": effective["runs_per_gpu"],
            "admission": "ceilings only; physical free memory/grants remain authoritative",
        },
    }


def identity_execution_policy(policy: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize ONLY the two approved fields; scientific search/budget policy stays exact."""
    values = dict(policy)
    if plan.get("contract") != CONCURRENCY_RECOVERY_CONTRACT:
        return values
    for path, change in plan.get("changes", {}).items():
        name = path.removeprefix("execution.")
        if name not in CONCURRENCY_FIELDS or values.get(name) != change["effective"]:
            raise ValueError(f"Reviewed execution policy changed before recovery: {path}")
        values[name] = change["original"]
    return values
