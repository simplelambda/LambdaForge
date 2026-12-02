"""Immutable value objects for general LambdaForge artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from lambdaforge.ImmutableJson import FrozenJsonMapping


class ArtifactKind(str, Enum):
    """Domain-specific lifecycle categories sharing common artifact infrastructure."""

    OUTPUT = "output"
    CHECKPOINT = "checkpoint"
    PRODUCT = "product"
    DATASET = "dataset"
    MODEL = "model"
    ENVIRONMENT = "environment"
    CACHE = "cache"
    TEMPORARY = "temporary"


class RetentionPolicy(str, Enum):
    """Explicit retention policy governing garbage collection eligibility."""

    DURABLE = "durable"
    RESUMABLE = "resumable"
    RECONSTRUCTIBLE = "reconstructible"
    EPHEMERAL = "ephemeral"


@dataclass(frozen=True, slots=True)
class ArtifactLocation:
    """Physical availability of an immutable artifact at one storage endpoint."""

    endpoint: str
    path: str
    verified: bool = True
    available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "path": self.path,
            "verified": self.verified,
            "available": self.available,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactLocation:
        return cls(
            endpoint=str(data["endpoint"]),
            path=str(data["path"]),
            verified=bool(data.get("verified", True)),
            available=bool(data.get("available", True)),
        )


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Versioned content manifest with exact SHA-256 identity and provenance."""

    artifact_id: str
    kind: ArtifactKind
    content_hash: str
    size_bytes: int
    created_at_utc: str
    owner: str
    media_type: str = "application/octet-stream"
    files: tuple[Mapping[str, Any], ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=FrozenJsonMapping)
    schema_version: str = "lambdaforge-artifact-v1"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "files",
            tuple(FrozenJsonMapping(dict(item)) for item in self.files),
        )
        object.__setattr__(self, "provenance", FrozenJsonMapping(dict(self.provenance)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "kind": self.kind.value,
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
            "created_at_utc": self.created_at_utc,
            "owner": self.owner,
            "media_type": self.media_type,
            "files": [dict(item) for item in self.files],
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactManifest:
        return cls(
            artifact_id=str(data["artifact_id"]),
            kind=ArtifactKind(str(data["kind"])),
            content_hash=str(data["content_hash"]),
            size_bytes=int(data["size_bytes"]),
            created_at_utc=str(data["created_at_utc"]),
            owner=str(data["owner"]),
            media_type=str(data.get("media_type", "application/octet-stream")),
            files=tuple(dict(item) for item in data.get("files", ())),
            provenance=dict(data.get("provenance") or {}),
            schema_version=str(data.get("schema_version", "lambdaforge-artifact-v1")),
        )


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Registered artifact combining immutable manifest, locations, and dependencies."""

    manifest: ArtifactManifest
    locations: tuple[ArtifactLocation, ...] = ()
    retention: RetentionPolicy = RetentionPolicy.DURABLE
    dependencies: tuple[str, ...] = ()
    dependents: tuple[str, ...] = ()

    @property
    def gc_eligible(self) -> bool:
        """Artifacts with active dependents or durable retention are never GC-eligible."""
        if self.dependents:
            return False
        return self.retention in {RetentionPolicy.RECONSTRUCTIBLE, RetentionPolicy.EPHEMERAL}

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "locations": [loc.to_dict() for loc in self.locations],
            "retention": self.retention.value,
            "dependencies": list(self.dependencies),
            "dependents": list(self.dependents),
            "gc_eligible": self.gc_eligible,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactRecord:
        return cls(
            manifest=ArtifactManifest.from_dict(data["manifest"]),
            locations=tuple(ArtifactLocation.from_dict(item) for item in data.get("locations", ())),
            retention=RetentionPolicy(str(data.get("retention", RetentionPolicy.DURABLE.value))),
            dependencies=tuple(str(item) for item in data.get("dependencies", ())),
            dependents=tuple(str(item) for item in data.get("dependents", ())),
        )
