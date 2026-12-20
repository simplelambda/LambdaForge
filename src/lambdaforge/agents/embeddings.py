"""Versioned project preferences and process-local, operator-provisioned encoders."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import RLock
from typing import Any

from lambdaforge.agents.errors import AgentOperationError
from lambdaforge.agents.scope import ProjectScope
from lambdaforge.work.atomic import atomic_write_json

BatchEncoder = Callable[[list[str]], Sequence[Sequence[float]]]
_lock = RLock()
_local: dict[tuple[str, str], Path] = {}
_custom: dict[tuple[str, str, str], BatchEncoder] = {}


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "concepts"
    model: str = "research-en-es"
    revision: str = "1"
    dimension: int = 20
    device: str = "cpu"
    batch_size: int = 16
    chunk_chars: int = 1000
    format_version: int = 2
    query_prefix: str = ""
    passage_prefix: str = ""

    def __post_init__(self) -> None:
        if any(
            not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,200}", s)
            for s in (self.provider, self.model, self.revision, self.device)
        ):
            raise ValueError("Provide exact embedding provider, model, revision and device IDs.")
        if (
            type(self.dimension) is not int
            or not 1 <= self.dimension <= 8192
            or type(self.batch_size) is not int
            or not 1 <= self.batch_size <= 128
            or type(self.chunk_chars) is not int
            or not 256 <= self.chunk_chars <= 4096
            or self.format_version != 2
            or self.device != "cpu"
            or any(
                not isinstance(s, str) or len(s) > 256
                for s in (self.query_prefix, self.passage_prefix)
            )
        ):
            raise ValueError("Unsupported local CPU embedding configuration.")
        if self.provider == "concepts" and (self.model, self.revision, self.dimension) != (
            "research-en-es",
            "1",
            20,
        ):
            raise ValueError("Incompatible conceptual encoder configuration.")

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def register_local_model(config: EmbeddingConfig, snapshot: Path) -> None:
    """Bind a trusted, already installed snapshot. No project file can select a path."""
    path = snapshot.resolve(strict=True)
    if config.provider != "local" or not path.is_dir() or not (path / "modules.json").is_file():
        raise ValueError("Expected a complete local sentence-transformers snapshot.")
    with _lock:
        if _local.setdefault((config.model, config.revision), path) != path:
            raise ValueError("Assign a distinct revision to a different snapshot.")


def register_encoder(config: EmbeddingConfig, encode: BatchEncoder) -> None:
    """Register a trusted in-process offline encoder under an immutable versioned ID."""
    if config.provider in {"disabled", "concepts", "local"} or not callable(encode):
        raise ValueError("Use a distinct provider ID and a callable batch encoder.")
    with _lock:
        if (
            _custom.setdefault((config.provider, config.model, config.revision), encode)
            is not encode
        ):
            raise ValueError("Assign a distinct revision to a different encoder.")


@lru_cache(maxsize=2)
def _load(path: Path, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(path), device=device, local_files_only=True, trust_remote_code=False
    )


def availability(config: EmbeddingConfig) -> dict[str, Any]:
    provider = config.provider
    installed = available = False
    if provider == "local":
        installed = find_spec("sentence_transformers") is not None
        path = _local.get((config.model, config.revision))
        available = installed and path is not None and (path / "modules.json").is_file()
    elif provider != "disabled":
        installed = available = (
            provider == "concepts" or (provider, config.model, config.revision) in _custom
        )
    return {
        "configuration": asdict(config),
        "fingerprint": config.fingerprint,
        "installed": installed,
        "available": available,
        "enabled": provider != "disabled",
    }


def resolve(config: EmbeddingConfig) -> BatchEncoder:
    if not availability(config)["available"]:
        raise AgentOperationError("PROVIDER_UNREACHABLE", "Local embedding provider unavailable.")
    if config.provider == "concepts":
        from lambdaforge.agents.semantic import concepts

        return lambda texts: [concepts(t) for t in texts]
    if config.provider == "local":
        with _lock:
            model = _load(_local[(config.model, config.revision)], config.device)
        dimension = getattr(model, "get_embedding_dimension", None)
        if (
            dimension() if dimension else model.get_sentence_embedding_dimension()
        ) != config.dimension:
            raise ValueError("Model dimension differs from configuration.")

        def encode(texts: list[str]) -> Sequence[Sequence[float]]:
            with _lock:
                return model.encode(
                    texts,
                    batch_size=config.batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ).tolist()

        return encode
    return _custom[(config.provider, config.model, config.revision)]


def preferences(
    scope: ProjectScope, space: str, config: EmbeddingConfig | None = None
) -> EmbeddingConfig:
    scope.assert_current()
    if space not in {"memory", "knowledge"}:
        raise ValueError("Unknown note space.")
    relative = f".lambdaforge/knowledge-config/{space}.json"
    path = scope.path(relative, internal=True)
    if config is not None:
        atomic_write_json(
            path, {"project_id": scope.project.project_id, "space": space, "config": asdict(config)}
        )
        return config
    if not path.exists():
        return EmbeddingConfig()
    data = json.loads(scope.file(relative, limit=8192, internal=True))
    if data["project_id"] != scope.project.project_id or data["space"] != space:
        raise PermissionError("Retrieval settings belong to a different project or space.")
    return EmbeddingConfig(**data["config"])
