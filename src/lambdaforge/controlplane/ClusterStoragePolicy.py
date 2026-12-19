"""Per-cluster separation of state, cache, mutable runs and datasets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import PurePosixPath
from typing import Any

from lambdaforge.controlplane.ArchivePolicy import ArchivePolicy


@dataclass(frozen=True, slots=True)
class ClusterStoragePolicy:
    """Resolve operational roots without forcing scientific data into user home."""

    state_root: str
    cache_root: str
    run_root: str
    dataset_root: str | None = None
    cache_max_bytes: int | None = None
    cache_max_age_seconds: float | None = None
    lease_root: str | None = None
    safety_min_free_bytes: int = 0
    safety_min_free_percent: float = 5.0
    terminal_grace_seconds: float = 172800.0
    archive: ArchivePolicy | None = None

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None, *, workspace: str
    ) -> ClusterStoragePolicy:
        source = dict(value or {})
        safety = source.get("safety", {})
        terminal = source.get("terminal_jobs", {})
        if not isinstance(safety, Mapping) or not isinstance(terminal, Mapping):
            raise TypeError("storage.safety and storage.terminal_jobs must be mappings.")
        base = PurePosixPath(workspace) / ".lambdaforge"
        return cls(
            archive=(
                ArchivePolicy.from_mapping(source["archive"])
                if source.get("archive") is not None
                else None
            ),
            safety_min_free_bytes=cls._bytes(safety.get("min_free", 0)),
            safety_min_free_percent=float(safety.get("min_free_percent", 5.0)),
            terminal_grace_seconds=cls._duration(terminal.get("grace_period", 172800)),
            lease_root=str(source["lease_root"]) if source.get("lease_root") else None,
            state_root=str(source.get("state_root", base / "state")),
            cache_root=str(source.get("cache_root", base / "cache")),
            run_root=str(source.get("run_root", base / "jobs")),
            dataset_root=(
                str(source["dataset_root"]) if source.get("dataset_root") is not None else None
            ),
            cache_max_bytes=(
                cls._bytes(source["cache_max_size"])
                if source.get("cache_max_size") is not None
                else None
            ),
            cache_max_age_seconds=(
                cls._duration(source["cache_max_age"])
                if source.get("cache_max_age") is not None
                else None
            ),
        )

    def __post_init__(self) -> None:
        for name in ("state_root", "cache_root", "run_root"):
            if not getattr(self, name):
                raise ValueError(f"storage.{name} cannot be empty.")
        if self.cache_max_bytes is not None and self.cache_max_bytes <= 0:
            raise ValueError("storage.cache_max_size must be positive.")
        if self.cache_max_age_seconds is not None and (
            not isfinite(self.cache_max_age_seconds) or self.cache_max_age_seconds <= 0
        ):
            raise ValueError("storage.cache_max_age must be positive.")
        if self.safety_min_free_bytes < 0 or not 0 <= self.safety_min_free_percent < 100:
            raise ValueError("Storage safety must be non-negative with percent below 100.")
        if not isfinite(self.terminal_grace_seconds) or self.terminal_grace_seconds < 0:
            raise ValueError("Storage terminal grace period cannot be negative.")

    @property
    def bundle_root(self) -> str:
        return str(PurePosixPath(self.cache_root) / "bundles")

    @property
    def environment_root(self) -> str:
        return str(PurePosixPath(self.cache_root) / "environments")

    @property
    def runtime_root(self) -> str:
        return str(PurePosixPath(self.cache_root) / "runtimes")

    @property
    def product_root(self) -> str:
        """Independent durable project products, never inside disposable cache or Job roots."""
        selected = PurePosixPath(self.state_root) / "products"
        if any(
            selected.is_relative_to(PurePosixPath(root))
            for root in (
                self.cache_root,
                self.run_root,
            )
        ):
            raise ValueError(
                "Durable product storage cannot be inside cache/run storage; "
                "configure storage.state_root independently."
            )
        return str(selected)

    @property
    def job_root(self) -> str:
        return self.run_root

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"lease_root": self.lease_root} if self.lease_root else {}),
            "state_root": self.state_root,
            "cache_root": self.cache_root,
            "run_root": self.run_root,
            "dataset_root": self.dataset_root,
            "cache_max_size": self.cache_max_bytes,
            "cache_max_age": self.cache_max_age_seconds,
            "safety": {
                "min_free": self.safety_min_free_bytes,
                "min_free_percent": self.safety_min_free_percent,
            },
            "terminal_jobs": {"grace_period": self.terminal_grace_seconds},
            **({"archive": self.archive.to_dict()} if self.archive else {}),
        }

    def for_project(self, project_id: str, *, workspace: str) -> ClusterStoragePolicy:
        """Scope operational storage while retaining host-wide cooperative leases."""
        base = PurePosixPath(workspace) / ".lambdaforge"

        def scoped(path: str, default: str) -> str:
            if PurePosixPath(path) == base / default:
                return str(base / "projects" / project_id / default)
            return str(PurePosixPath(path) / "projects" / project_id)

        return replace(
            self,
            state_root=scoped(self.state_root, "state"),
            cache_root=scoped(self.cache_root, "cache"),
            run_root=scoped(self.run_root, "jobs"),
            dataset_root=(scoped(self.dataset_root, "datasets") if self.dataset_root else None),
            lease_root=self.lease_root or self.state_root,
        )

    @staticmethod
    def _bytes(value: object) -> int:
        if isinstance(value, bool):
            raise TypeError("Storage sizes cannot be boolean.")
        if isinstance(value, int):
            return value
        import re

        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?i?B)\s*", str(value), re.I)
        if match is None:
            raise ValueError(f"Invalid storage size: {value!r}.")
        unit = match.group(2).upper()
        binary = "I" in unit
        exponent = {
            "B": 0,
            "KB": 1,
            "KIB": 1,
            "MB": 2,
            "MIB": 2,
            "GB": 3,
            "GIB": 3,
            "TB": 4,
            "TIB": 4,
        }[unit]
        return int(float(match.group(1)) * ((1024 if binary else 1000) ** exponent))

    @staticmethod
    def _duration(value: object) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        import re

        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd])\s*", str(value), re.I)
        if match is None:
            raise ValueError(f"Invalid storage age: {value!r}.")
        return (
            float(match.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2).lower()]
        )
