"""Content-addressed artifact registry with streaming SHA-256 verification and locking."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from lambdaforge.artifacts.models import (
    ArtifactKind,
    ArtifactLocation,
    ArtifactManifest,
    ArtifactRecord,
    RetentionPolicy,
)
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock

_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer


class ArtifactIntegrityError(ValueError):
    """Raised when an artifact's physical bytes do not match its manifest hash."""


def stream_file_sha256(path: Path) -> tuple[str, int]:
    """Compute SHA-256 and byte size without loading the file into memory."""
    if path.is_symlink():
        raise ArtifactIntegrityError(f"Symbolic link is not allowed as artifact content: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return "sha256:" + digest.hexdigest(), size


def canonical_path_manifest(root: Path) -> tuple[str, int, tuple[dict[str, Any], ...]]:
    """Compute deterministic content hash and file table for a file or directory.

    Rejects symbolic links (both root and nested) and non-regular filesystem entries.
    """
    raw = Path(root)
    if raw.is_symlink():
        raise ArtifactIntegrityError(f"Symbolic link is not allowed as artifact root: {raw}")
    resolved = raw.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Artifact source does not exist: {root}")
    if resolved.is_file():
        file_hash, size = stream_file_sha256(resolved)
        entry = {"relative_path": resolved.name, "sha256": file_hash, "size_bytes": size}
        return file_hash, size, (entry,)
    if not resolved.is_dir():
        raise ArtifactIntegrityError(f"Unsupported filesystem entry type: {resolved}")

    entries: list[dict[str, Any]] = []
    total_size = 0
    tree_digest = hashlib.sha256()
    all_nodes = sorted(
        resolved.rglob("*"),
        key=lambda p: p.relative_to(resolved).as_posix(),
    )
    for node in all_nodes:
        if node.is_symlink():
            raise ArtifactIntegrityError(
                f"Symbolic link inside artifact directory is forbidden: {node}"
            )
        if node.is_dir():
            continue
        if not node.is_file():
            raise ArtifactIntegrityError(
                f"Unsupported non-regular file inside artifact directory: {node}"
            )
        rel = node.relative_to(resolved).as_posix()
        file_hash, size = stream_file_sha256(node)
        total_size += size
        entries.append({"relative_path": rel, "sha256": file_hash, "size_bytes": size})
        tree_digest.update(f"{rel}\0{file_hash}\0{size}\n".encode())
    return "sha256:" + tree_digest.hexdigest(), total_size, tuple(entries)


class ArtifactService:
    """Manage immutable artifact metadata, integrity verification, and GC eligibility.

    Uses cross-process file locking for read-modify-write consistency.
    Metadata listings read only small JSON records and never open heavy artifact bytes.
    """

    def __init__(self, registry_root: str | Path) -> None:
        self.root = Path(registry_root).expanduser().resolve()
        self.records_dir = self.root / "records"
        self._lock_path = self.root / ".registry.lock"

    def publish(
        self,
        source: str | Path,
        *,
        kind: ArtifactKind,
        owner: str,
        endpoint: str = "local",
        artifact_id: str | None = None,
        media_type: str = "application/octet-stream",
        retention: RetentionPolicy = RetentionPolicy.DURABLE,
        provenance: Mapping[str, Any] | None = None,
        dependencies: Iterable[str] = (),
    ) -> ArtifactRecord:
        """Compute streaming content manifest, validate dependencies, and register atomically."""
        src_raw = Path(source).expanduser()
        if src_raw.is_symlink():
            raise ArtifactIntegrityError(f"Symbolic link cannot be published: {src_raw}")
        src_path = src_raw.resolve()
        content_hash, size_bytes, files = canonical_path_manifest(src_path)
        resolved_id = artifact_id or f"{kind.value}:{content_hash.removeprefix('sha256:')[:16]}"
        dep_ids = tuple(sorted(set(str(dep) for dep in dependencies)))

        self.root.mkdir(parents=True, exist_ok=True)
        with CrossProcessFileLock(
            self._lock_path,
            shared=False,
            timeout_seconds=30.0,
            poll_interval_seconds=0.05,
        ):
            # Validate all declared dependencies exist before publishing
            for dep_id in dep_ids:
                if dep_id == resolved_id:
                    raise ValueError(f"Artifact {resolved_id!r} cannot depend on itself.")
                if self.get(dep_id) is None:
                    raise KeyError(f"Declared dependency artifact does not exist: {dep_id!r}")

            existing = self.get(resolved_id)
            if existing is not None:
                if existing.manifest.content_hash != content_hash:
                    raise ArtifactIntegrityError(
                        f"Conflicting immutable content for artifact {resolved_id!r}: "
                        f"existing={existing.manifest.content_hash} vs new={content_hash}"
                    )
                return self._add_location_unlocked(
                    existing,
                    ArtifactLocation(endpoint=endpoint, path=str(src_path), verified=True),
                )

            manifest = ArtifactManifest(
                artifact_id=resolved_id,
                kind=kind,
                content_hash=content_hash,
                size_bytes=size_bytes,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                owner=owner,
                media_type=media_type,
                files=files,
                provenance=dict(provenance or {}),
            )
            record = ArtifactRecord(
                manifest=manifest,
                locations=(ArtifactLocation(endpoint=endpoint, path=str(src_path), verified=True),),
                retention=retention,
                dependencies=dep_ids,
                dependents=(),
            )
            self._write_record(record)
            for dep_id in record.dependencies:
                self._register_dependent_unlocked(dep_id, resolved_id)
            return record

    def get(self, artifact_id: str) -> ArtifactRecord | None:
        """Read one artifact metadata record without opening artifact bytes."""
        path = self._record_path(artifact_id)
        if not path.exists():
            return None
        return ArtifactRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(
        self,
        *,
        kind: ArtifactKind | None = None,
        owner: str | None = None,
        endpoint: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[ArtifactRecord], int]:
        """List bounded artifact metadata without reading heavy artifact bytes."""
        if not self.records_dir.exists():
            return [], 0
        matched: list[ArtifactRecord] = []
        for path in sorted(self.records_dir.glob("*.json")):
            record = ArtifactRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
            if kind is not None and record.manifest.kind != kind:
                continue
            if owner is not None and record.manifest.owner != owner:
                continue
            if endpoint is not None and not any(
                loc.endpoint == endpoint and loc.available for loc in record.locations
            ):
                continue
            matched.append(record)
        total = len(matched)
        return matched[max(0, offset) : max(0, offset) + max(1, limit)], total

    def add_location(self, artifact_id: str, location: ArtifactLocation) -> ArtifactRecord:
        """Record an additional verified physical location for an existing artifact."""
        self.root.mkdir(parents=True, exist_ok=True)
        with CrossProcessFileLock(
            self._lock_path,
            shared=False,
            timeout_seconds=30.0,
            poll_interval_seconds=0.05,
        ):
            existing = self.get(artifact_id)
            if existing is None:
                raise KeyError(f"Unknown artifact: {artifact_id!r}")
            return self._add_location_unlocked(existing, location)

    def _add_location_unlocked(
        self, existing: ArtifactRecord, location: ArtifactLocation
    ) -> ArtifactRecord:
        locations = [
            loc
            for loc in existing.locations
            if not (loc.endpoint == location.endpoint and loc.path == location.path)
        ]
        locations.append(location)
        updated = ArtifactRecord(
            manifest=existing.manifest,
            locations=tuple(locations),
            retention=existing.retention,
            dependencies=existing.dependencies,
            dependents=existing.dependents,
        )
        self._write_record(updated)
        return updated

    def verify(self, artifact_id: str, *, endpoint: str = "local") -> bool:
        """Stream-verify physical bytes at an endpoint against the immutable manifest hash."""
        record = self.get(artifact_id)
        if record is None:
            raise KeyError(f"Unknown artifact: {artifact_id!r}")
        location = next((loc for loc in record.locations if loc.endpoint == endpoint), None)
        if location is None:
            raise FileNotFoundError(
                f"Artifact {artifact_id!r} has no registered location on endpoint {endpoint!r}."
            )
        actual_hash, _size, _files = canonical_path_manifest(Path(location.path))
        if actual_hash != record.manifest.content_hash:
            raise ArtifactIntegrityError(
                f"Artifact {artifact_id!r} integrity mismatch at {location.path}: "
                f"expected={record.manifest.content_hash}, actual={actual_hash}"
            )
        return True

    def delete_preview(self, artifact_id: str) -> dict[str, Any]:
        """Preview whether an artifact may be safely removed (respects active dependents)."""
        record = self.get(artifact_id)
        if record is None:
            return {"artifact_id": artifact_id, "exists": False, "eligible": False}
        return {
            "artifact_id": artifact_id,
            "exists": True,
            "eligible": record.gc_eligible,
            "retention": record.retention.value,
            "dependents": list(record.dependents),
            "size_bytes": record.manifest.size_bytes,
        }

    def _register_dependent_unlocked(self, artifact_id: str, dependent_id: str) -> None:
        existing = self.get(artifact_id)
        if existing is None or dependent_id in existing.dependents:
            return
        updated = ArtifactRecord(
            manifest=existing.manifest,
            locations=existing.locations,
            retention=existing.retention,
            dependencies=existing.dependencies,
            dependents=tuple(sorted((*existing.dependents, dependent_id))),
        )
        self._write_record(updated)

    def _record_path(self, artifact_id: str) -> Path:
        safe = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()[:32]
        return self.records_dir / f"{safe}.json"

    def _write_record(self, record: ArtifactRecord) -> None:
        self.records_dir.mkdir(parents=True, exist_ok=True)
        path = self._record_path(record.manifest.artifact_id)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(record.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
