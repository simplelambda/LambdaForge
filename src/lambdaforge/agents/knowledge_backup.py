"""Project-only portable backup. Restore never installs keys or grants old approvals."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import yaml

from lambdaforge.agents.approvals import NOTE_ACTIONS, ApprovalService
from lambdaforge.agents.embeddings import EmbeddingConfig
from lambdaforge.agents.knowledge import KINDS, KnowledgeService
from lambdaforge.agents.knowledge_archive import _validate_event
from lambdaforge.agents.scope import ProjectScope
from lambdaforge.work.atomic import atomic_write_bytes

_AUDIT = ".lambdaforge/agents/knowledge-audit.jsonl"
_HISTORY = ".lambdaforge/knowledge-history"
_CONFIG = ".lambdaforge/knowledge-config"
_RECEIPTS = ".lambdaforge/knowledge-receipts"
_LIMIT = 128 * 1024 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class KnowledgeBackup:
    """Trusted local API. Keep backup files private and verify their out-of-band digest."""

    def __init__(self, scope: ProjectScope):
        self.scope = scope
        self.vaults = {s: KnowledgeService(scope, space=s) for s in ("knowledge", "memory")}

    def _inventory(self) -> dict[str, bytes]:
        files = {}
        total = 0
        for name in ("knowledge", "agent-memory", _HISTORY, _CONFIG, _RECEIPTS, _AUDIT):
            root = self.scope.path(name, internal=True)
            if not root.exists():
                continue
            for path in [root] if name == _AUDIT else root.rglob("*"):
                if path.is_symlink():
                    raise PermissionError("Symbolic backup entry.")
                if path.is_dir():
                    continue
                relative = path.relative_to(self.scope.root).as_posix()
                if name in {"knowledge", "agent-memory"}:
                    if ".obsidian" in path.parts or path.suffix != ".md":
                        continue
                raw = self.scope.file(
                    relative, internal=True, limit=_LIMIT if name == _AUDIT else 128 * 1024
                )
                total += len(raw)
                if total > _LIMIT:
                    raise ValueError("Backup exceeds 128 MiB.")
                files[relative] = raw
        for record in ApprovalService(self.scope)._records():
            if record["action"] in NOTE_ACTIONS:
                # Evidence of the prior decision, never a portable authority to apply.
                entry = f"{_RECEIPTS}/{record['request_id']}.json"
                files[entry] = json.dumps(record, sort_keys=True).encode()
        return files

    def _validate(self, files: dict[str, bytes]) -> list[str]:
        current: dict[tuple[str, str], str] = {}
        revisions = set()
        edges: list[tuple[str, str, str | None]] = []
        warnings = []
        if len(files) > 50000 or sum(map(len, files.values())) > _LIMIT:
            raise ValueError("Oversized knowledge backup.")
        for name, raw in files.items():
            path = Path(name)
            if name != path.as_posix() or "\\" in name:
                raise ValueError("Invalid archive member.")
            self.scope.path(name, internal=True)
            if name == _AUDIT:
                if raw and not raw.endswith(b"\n"):
                    raise ValueError("Incomplete audit.")
                for line in raw.splitlines():
                    if len(line) > 4096:
                        raise ValueError("Oversized audit entry.")
                    _validate_event(json.loads(line), self.scope)
                continue
            if re.fullmatch(_CONFIG.replace(".", "[.]") + r"/(knowledge|memory)\.json", name):
                settings = json.loads(raw)
                if (
                    settings["project_id"] != self.scope.project.project_id
                    or settings["space"] != path.stem
                ):
                    raise ValueError("Invalid configuration scope.")
                EmbeddingConfig(**settings["config"])
                continue
            if path.parent.as_posix() == _RECEIPTS and re.fullmatch(
                r"approval-[0-9a-f]{32}\.json", path.name
            ):
                receipt = json.loads(raw)
                if (
                    receipt["project_id"] != self.scope.project.project_id
                    or receipt["request_id"] != path.stem
                    or receipt["action"] not in NOTE_ACTIONS
                    or len(raw) > 128 * 1024
                ):
                    raise ValueError("Invalid historical approval.")
                continue
            if len(raw) > 65536 or path.suffix != ".md":
                raise ValueError("Invalid note member.")
            historical = name.startswith(_HISTORY + "/")
            if historical and len(path.parts) == 5:
                space = path.parts[2]
                identifier = path.parts[3]
                if digest(raw) != path.stem:
                    raise ValueError("Invalid historical revision hash.")
            elif path.parts[0] in ("knowledge", "agent-memory") and len(path.parts) in (2, 3):
                if len(path.parts) == 2 and path.name == "README.md":
                    continue
                if path.parent.name not in KINDS:
                    raise ValueError("Unknown note category.")
                space = "knowledge" if path.parts[0] == "knowledge" else "memory"
                identifier = path.stem
            else:
                raise ValueError("Unexpected backup path.")
            header, body = raw.decode("utf-8-sig").replace("\r\n", "\n").split("\n---\n", 1)
            if not header.startswith("---\n") or space not in self.vaults:
                raise ValueError("Invalid note.")
            meta = yaml.safe_load(header[4:])
            self.vaults[space]._validate(meta)
            if meta["id"] != identifier or (not historical and meta["kind"] != path.parent.name):
                raise ValueError("Wrong note identity.")
            key = (space, identifier)
            revisions.add((*key, digest(raw)))
            if not historical:
                if key in current:
                    raise ValueError("Duplicate note identity.")
                current[key] = digest(raw)
                edges.extend((space, target, None) for target in meta["references"])
                edges.extend(
                    (e["space"], e["id"], e["revision"]) for e in meta.get("relations", [])
                )
                edges.extend(
                    (space, t, None) for t in re.findall(r"\[\[([a-z][a-z0-9-]{0,79})\]\]", body)
                )
        for space, target, rev in edges:
            if (space, target) not in current or (rev and (space, target, rev) not in revisions):
                warnings.append(f"Unresolved link to {space}/{target}")
        if any((s, i) not in current for s, i, _ in revisions):
            raise ValueError("Orphan revision.")
        return warnings

    def create(self, destination: str) -> dict[str, Any]:
        path = self.scope.path(destination)
        if path.suffix != ".zip" or any(path.is_relative_to(v.root) for v in self.vaults.values()):
            raise ValueError("Choose a new ZIP outside both vaults.")
        with ApprovalService(self.scope)._lock(), self.vaults["knowledge"]._lock():
            files = self._inventory()
            warnings = self._validate(files)
            manifest = {
                "version": 1,
                "project": self.scope.project.project_id,
                "files": {name: digest(raw) for name, raw in files.items()},
            }
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                try:
                    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                        for name, raw in files.items():
                            archive.writestr(name, raw)
                        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    tmp.close()
                    checksum = digest(Path(tmp.name).read_bytes())
                    os.link(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        return {"sha256": checksum, "files": len(files), "warnings": warnings}

    def restore(self, source: str, *, sha256: str, apply: bool = False) -> dict[str, Any]:
        """Validate all members and preflight conflicts. Identical partial restores can resume."""
        raw = self.scope.file(source, limit=_LIMIT + 16 * 1024**2)
        if digest(raw) != sha256:
            raise ValueError("Backup digest mismatch.")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if (
                len(members) > 50001
                or len(set(archive.namelist())) != len(members)
                or sum(m.file_size for m in members) > _LIMIT + 16 * 1024**2
            ):
                raise ValueError("Invalid backup inventory.")
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["version"] != 1 or manifest["project"] != self.scope.project.project_id:
                raise PermissionError("Incompatible backup or project.")
            files = {m.filename: archive.read(m) for m in members if m.filename != "manifest.json"}
            if manifest["files"] != {k: digest(v) for k, v in files.items()}:
                raise ValueError("Backup content differs from manifest.")
        with ApprovalService(self.scope)._lock(), self.vaults["knowledge"]._lock():
            warnings = self._validate(files)
            existing = self._inventory()
            if any(files.get(k) != v for k, v in existing.items()):
                raise ValueError("Restore conflict. Use a clean project with the same project ID.")
            missing = sorted(files.keys() - existing.keys(), key=lambda k: (k == _AUDIT, k))
            if apply:
                for name in missing:
                    path = self.scope.path(name, internal=True)
                    if path.exists():
                        raise FileExistsError("Concurrent restore conflict.")
                    atomic_write_bytes(path, files[name])
                    if os.name != "nt":
                        path.chmod(0o600)
        if apply:
            for vault in self.vaults.values():
                if vault.root.exists():
                    vault.reindex(rebuild=True)
        return {
            "applied": apply,
            "missing": len(missing),
            "warnings": warnings,
            "files": len(files),
        }
