"""Immutable small control bundle staged to an execution environment."""

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lambdaforge.ImmutableJson import FrozenJsonMapping


@dataclass(frozen=True, slots=True)
class ExecutionBundle:
    """Identify a cached materialized config and its small staged inputs."""

    bundle_id: str
    directory: Path
    config_path: Path
    manifest_path: Path
    size_bytes: int
    environment_id: str | None = None
    package_names: tuple[str, ...] = ()
    offline: bool = False
    environment_policy: Mapping[str, Any] | None = None
    shared_inputs: tuple[Mapping[str, Any], ...] = ()
    product_inputs: tuple[Mapping[str, Any], ...] = ()
    result_inputs: tuple[Mapping[str, Any], ...] = ()
    dataset_input_ids: Mapping[str, str] = field(default_factory=dict)
    result_plan: tuple[Mapping[str, Any], ...] = ()
    configuration_preview: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_input_ids", FrozenJsonMapping(self.dataset_input_ids))
        object.__setattr__(
            self, "result_plan", tuple(FrozenJsonMapping(row) for row in self.result_plan)
        )
        if self.environment_policy is not None:
            object.__setattr__(
                self,
                "environment_policy",
                FrozenJsonMapping(self.environment_policy),
            )
        object.__setattr__(
            self,
            "shared_inputs",
            tuple(FrozenJsonMapping(value) for value in self.shared_inputs),
        )
        object.__setattr__(
            self, "product_inputs", tuple(FrozenJsonMapping(value) for value in self.product_inputs)
        )
        object.__setattr__(
            self, "result_inputs", tuple(FrozenJsonMapping(value) for value in self.result_inputs)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a portable bundle description."""
        dataset_ids = dict(self.dataset_input_ids)
        return {
            "bundle_id": self.bundle_id,
            "directory": str(self.directory),
            "config_path": str(self.config_path),
            "manifest_path": str(self.manifest_path),
            "size_bytes": self.size_bytes,
            "environment_id": self.environment_id,
            "package_names": list(self.package_names),
            "offline": self.offline,
            "environment_policy": copy.deepcopy(self.environment_policy or {}),
            "shared_inputs": [copy.deepcopy(value) for value in self.shared_inputs],
            **(
                {"product_inputs": [dict(value) for value in self.product_inputs]}
                if self.product_inputs
                else {}
            ),
            **(
                {"result_inputs": [dict(value) for value in self.result_inputs]}
                if self.result_inputs
                else {}
            ),
            **({"dataset_input_ids": dataset_ids} if dataset_ids else {}),
            **(
                {"result_plan": [dict(row) for row in self.result_plan]} if self.result_plan else {}
            ),
        }
