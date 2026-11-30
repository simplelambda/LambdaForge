"""Explicit, increase-only allocation guards for deliberate single-Work recovery."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lambdaforge.work.config import WorkConfig

OPERATIONAL_RECOVERY_CONTRACT = "single-allocation-guard-v1"


@dataclass(frozen=True, slots=True)
class RecoveryAllocationGuard:
    """Declare a positive integer allocation ceiling, never a scientific threshold.

    The author guarantees that the value only permits/rejects an identical allocation:
    no coarsening, equations, source selection, labels, output or checkpoint semantics
    may depend on it. Native and application checkpoint validators remain mandatory.
    Recovery only permits an increase, with a separate researcher acknowledgement.
    This is not an exclusion from identities of newly submitted executions.
    """

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 1000:
            raise ValueError(
                "An allocation guard needs a nonempty explanation (at most 1000 chars)."
            )


def operational_recovery_plan(config: WorkConfig, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Derive exact original/effective values; never infer operational meaning from names."""
    from lambdaforge.work.config import import_work_class
    from lambdaforge.work.recovery import single_execution

    if not single_execution(manifest):
        return {}
    definition = config.levels[0].runs[0]
    target = import_work_class(definition.work_class)
    declaration = target.recovery_allocation_guards
    if not isinstance(declaration, Mapping):
        raise TypeError("Work.recovery_allocation_guards must map explicit arguments to guards.")
    if not declaration:
        return {}
    original = manifest.get("recovery_parameters")
    if not isinstance(original, Mapping):
        raise ValueError("Original single Work argument snapshot is missing; cannot review guards.")
    signature = inspect.signature(target.run)
    changes: dict[str, Any] = {}
    for name, guard in declaration.items():
        if not isinstance(name, str) or not isinstance(guard, RecoveryAllocationGuard):
            raise TypeError("Declare allocation guards using RecoveryAllocationGuard(reason=...).")
        parameter = signature.parameters.get(name)
        if (
            parameter is None
            or parameter.kind in {parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL}
            or parameter.annotation not in {int, "int"}
        ):
            raise ValueError(f"Allocation guard {name!r} must name an explicit int run() argument.")
        if name not in original or name not in definition.parameters:
            raise ValueError(
                f"Allocation guard {name!r} requires explicit original/effective values."
            )
        before, after = original[name], definition.parameters[name]
        if type(before) is not int or type(after) is not int or min(before, after) <= 0:
            raise ValueError(
                f"Allocation guard {name!r} requires positive integers, not typed inputs."
            )
        floor = manifest.get("operational_guard_floor", {}).get(name, before)
        if after < floor:
            raise ValueError(f"Allocation guard {name!r} can only increase during recovery.")
        if after != before:
            changes[name] = {
                "original": before,
                "effective": after,
                "reason": guard.reason,
                "policy": "positive-integer-increase-only",
            }
    return (
        {
            "contract": OPERATIONAL_RECOVERY_CONTRACT,
            "work_class": definition.work_class,
            "changes": changes,
            "approval_required": True,
            "checkpoint_validation": "native integrity and consumer compatibility on access",
        }
        if changes
        else {}
    )


def original_guard_values(parameters: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    """Identity view of reviewed controls, not the effective arguments supplied to science."""
    values = dict(parameters)
    if plan.get("contract") == "study-concurrency-v1":
        return values  # No Work arguments are operational in this separate contract.
    for name, change in plan.get("changes", {}).items():
        if values.get(name) != change["effective"]:
            raise ValueError(f"Reviewed allocation guard {name!r} changed before execution.")
        values[name] = change["original"]
    return values
