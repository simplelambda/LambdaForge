"""Side-effect-free description of the only executable configuration: Work YAML."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lambdaforge.work import WorkConfig
from lambdaforge.work.dataset_inputs import DatasetLookup


@dataclass(frozen=True, slots=True)
class ConfigurationDescriptor:
    """Expose Work identity and scheduling metadata to the control plane."""

    source: Path
    name: str
    scientific_identity: str
    datasets: tuple[str, ...]
    planned_units: int
    materialized: Mapping[str, Any]
    study_expected: bool = False
    job_type: str = "work"
    unit: str = "runs"
    dataset_input_ids: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        input_bindings: Mapping[str, Any] | None = None,
        dataset_lookup: DatasetLookup | None = None,
    ) -> ConfigurationDescriptor:
        """Validate a Work document and derive metadata without executing it."""
        from lambdaforge.work.runner import WorkRunner

        source = Path(path).expanduser().resolve()
        dataset_ids: dict[str, str] = {}

        def observe(selector: str) -> str:
            assert dataset_lookup is not None
            if selector not in dataset_ids:
                dataset_ids[selector] = dataset_lookup(selector)
            return dataset_ids[selector]

        lookup = observe if dataset_lookup is not None else None
        config = WorkConfig.from_yaml(source, input_bindings=input_bindings, dataset_lookup=lookup)
        plan = WorkRunner().plan(config, dataset_lookup=lookup)
        return cls(
            source,
            config.name,
            plan.scientific_fingerprint,
            cls.dataset_references(config.raw),
            config.planned_runs,
            config.to_dict(),
            config.has_parameter_study,
            dataset_input_ids=dataset_ids,
        )

    @staticmethod
    def dataset_references(values: Mapping[str, Any]) -> tuple[str, ...]:
        """Return all explicit dataset markers in the current document."""
        found: set[str] = set()

        def visit(item: Any) -> None:
            if isinstance(item, Mapping):
                if set(item) == {"dataset"}:
                    reference = str(item["dataset"]).removeprefix("dataset:")
                    found.add(reference.split("/", 1)[0])
                else:
                    for nested in item.values():
                        visit(nested)
            elif isinstance(item, (list, tuple)):
                for nested in item:
                    visit(nested)

        visit(values)
        return tuple(sorted(found))

    @property
    def revision(self) -> str:
        """Return a concise human-facing scientific revision."""
        return self.scientific_identity.removeprefix("sha256:")[:12]

    def metadata(self) -> dict[str, Any]:
        """Return the stable Work fields persisted on the low-level Job."""
        dataset_ids = dict(self.dataset_input_ids)
        return {
            "name": self.name,
            "kind": "work",
            "scientific_identity": self.scientific_identity,
            "scientific_revision": self.revision,
            "source_config_path": str(self.source),
            "datasets": list(self.datasets),
            **({"dataset_input_ids": dataset_ids} if dataset_ids else {}),
            "planned_units": self.planned_units,
            "unit": self.unit,
            "study_expected": self.study_expected,
        }
