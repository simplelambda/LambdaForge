"""Portable, opt-in archive policy and placement for one cluster."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from string import Formatter
from typing import Any, Literal

ArchiveMode = Literal["copy", "move"]
ArchiveTrigger = Literal["manual", "on_success"]
_VARIABLES = ("project", "experiment", "study", "work", "job_id", "cluster", "date")


def _absolute_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or path.anchor != "/"
        or path == PurePosixPath("/")
        or ".." in path.parts
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or "\\" in value
    ):
        raise ValueError(
            "Archive paths require an absolute, non-root POSIX path without traversal."
        )
    return path


@dataclass(frozen=True, slots=True)
class ArchivePolicy:
    """Archive the complete owned Job tree to a mount or named cluster."""

    path: str
    destination_cluster: str | None = None
    mode: ArchiveMode = "copy"
    trigger: ArchiveTrigger = "manual"
    scope: Literal["job_complete"] = "job_complete"
    allow_relay: bool = False
    allow_failed: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"copy", "move"} or self.trigger not in {"manual", "on_success"}:
            raise ValueError("Archive mode must be copy/move and trigger manual/on_success.")
        if self.scope != "job_complete":
            raise ValueError("Archive scope must be job_complete.")
        if type(self.allow_relay) is not bool or type(self.allow_failed) is not bool:
            raise TypeError("Archive allow_relay and allow_failed must be booleans.")
        if self.allow_failed and self.mode != "copy":
            raise ValueError("Unsuccessful Jobs support copy only, to preserve recovery.")
        if self.destination_cluster is not None and (
            not isinstance(self.destination_cluster, str) or not self.destination_cluster.strip()
        ):
            raise ValueError("Archive destination_cluster must name a configured cluster.")
        _absolute_path(self.path)
        parts = tuple(Formatter().parse(self.path))
        if any(
            field is not None and (field not in _VARIABLES or spec or conversion is not None)
            for _, field, spec, conversion in parts
        ):
            raise ValueError("Archive path contains an unsupported template variable or format.")
        if PurePosixPath(self.path).name != "{job_id}":
            raise ValueError("Archive paths must end in the exact {job_id} component.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ArchivePolicy:
        if not isinstance(value, Mapping):
            raise TypeError("storage.archive must be a mapping.")
        return cls(**dict(value))

    def resolve(self, values: Mapping[str, str]) -> str:
        components = {
            field: re.sub(r"[^a-zA-Z0-9._-]+", "-", str(values[field])).strip(".-")[:120]
            or "unknown"
            for field in _VARIABLES
        }
        if components["job_id"] != values["job_id"]:
            raise ValueError("Archive requires a safe exact Job identity.")
        return str(_absolute_path(self.path.format_map(components)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def relocated_path(value: str, original: str, destination: str) -> str:
    """Project exact owned paths onto a verified archive without editing evidence."""
    path = PurePosixPath(value)
    root = PurePosixPath(original)
    if path.is_absolute() and ".." not in path.parts and path.is_relative_to(root):
        return str(PurePosixPath(destination) / path.relative_to(root))
    return value
