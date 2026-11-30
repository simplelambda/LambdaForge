"""Immutable v1/v2 manifest for published logical datasets."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lambdaforge.data.index import DatasetAsset, DatasetIndex
from lambdaforge.data.StoredArtifact import StoredArtifact
from lambdaforge.ImmutableJson import FrozenJsonMapping, JsonResult
from lambdaforge.LambdaForgeVersion import LambdaForgeVersion


class DatasetArtifact(JsonResult):
    """Represent dataset content independently from build provenance and placement."""

    CURRENT_VERSION = 2

    def __init__(
        self,
        *,
        dataset_id: str,
        name: str,
        version: str,
        sample_count: int,
        splits: Mapping[str, int],
        preprocessing_fingerprint: str,
        source: Mapping[str, Any],
        artifacts: Sequence[StoredArtifact | Mapping[str, Any]],
        created_at_utc: str,
        metadata: Mapping[str, Any] | None = None,
        dataset_artifact_version: int = 1,
        content_id: str | None = None,
        build_id: str | None = None,
        index: Mapping[str, Any] | None = None,
        partitions: Mapping[str, Mapping[str, int]] | None = None,
        target_schema: Mapping[str, Any] | None = None,
        global_assets: Mapping[str, DatasetAsset | Mapping[str, Any]] | None = None,
        producer: Mapping[str, Any] | None = None,
        lineage: Mapping[str, Any] | None = None,
        scientific_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self._validate_id(dataset_id, "Dataset ID")
        if content_id is not None and content_id != dataset_id:
            raise ValueError("DatasetArtifact v2 requires dataset_id == content_id.")
        if build_id is not None:
            self._validate_id(build_id, "Dataset build ID")
        if sample_count < 0:
            raise ValueError("Dataset sample_count must be non-negative.")
        normalized_splits = {str(key): int(value) for key, value in splits.items()}
        normalized_partitions = {
            str(key): {str(item): int(count) for item, count in values.items()}
            for key, values in (partitions or {}).items()
        }
        if any(value < 0 for value in normalized_splits.values()) or any(
            value < 0 for values in normalized_partitions.values() for value in values.values()
        ):
            raise ValueError("Dataset partition counts must be non-negative.")
        self.dataset_artifact_version = int(dataset_artifact_version)
        self.dataset_id = dataset_id
        self.content_id = content_id or dataset_id
        self.build_id = build_id
        self.name = str(name)
        self.version = str(version)
        self.sample_count = int(sample_count)
        self.splits = FrozenJsonMapping(normalized_splits)
        self.partitions = FrozenJsonMapping(normalized_partitions)
        self.preprocessing_fingerprint = str(preprocessing_fingerprint)
        self.source = FrozenJsonMapping(source)
        self.artifacts = tuple(
            value if isinstance(value, StoredArtifact) else StoredArtifact.from_mapping(value)
            for value in artifacts
        )
        self.index = FrozenJsonMapping(index or {})
        self.target_schema = FrozenJsonMapping(target_schema or {})
        self.global_assets = {
            str(key): value if isinstance(value, DatasetAsset) else DatasetAsset.from_mapping(value)
            for key, value in (global_assets or {}).items()
        }
        self.producer = FrozenJsonMapping(producer or {})
        self.lineage = FrozenJsonMapping(lineage or {})
        self.created_at_utc = str(created_at_utc)
        metadata_value = dict(metadata or {})
        if scientific_identity is not None:
            declaration = json.loads(json.dumps(dict(scientific_identity), allow_nan=False))
            required = {"sources", "selection", "labels", "configuration", "algorithm"}
            if not required.issubset(declaration):
                raise ValueError(f"Scientific identity requires {sorted(required)}.")
            if "lambdaforge_science" in metadata_value:
                raise ValueError(
                    "Use scientific_identity, not reserved lambdaforge_science metadata."
                )
            metadata_value["lambdaforge_science"] = declaration
        if "lambdaforge_science" in metadata_value:
            self.scientific_contract_id(metadata_value["lambdaforge_science"])
        self.metadata = FrozenJsonMapping(metadata_value)
        self._freeze_mapping(self.to_dict())

    @property
    def scientific_identity(self) -> Mapping[str, Any] | None:
        """Explicit project contract; never inferred from arbitrary asset formats."""
        value = self.metadata.get("lambdaforge_science")
        return value if isinstance(value, Mapping) else None

    @property
    def scientific_id(self) -> str | None:
        declaration = self.scientific_identity
        return self.scientific_contract_id(declaration) if declaration is not None else None

    @classmethod
    def scientific_contract_id(cls, declaration: Mapping[str, Any]) -> str:
        """Validate explicit science without modifying historical manifests."""
        if not isinstance(declaration, Mapping) or not {
            "sources",
            "selection",
            "labels",
            "configuration",
            "algorithm",
        }.issubset(declaration):
            raise ValueError("Invalid dataset scientific declaration.")
        normalized = json.loads(json.dumps(dict(declaration), allow_nan=False))
        return cls._digest({"scientific_identity_version": 1, "contract": normalized})

    @property
    def member_count(self) -> int:
        return self.sample_count

    @classmethod
    def create_v2(
        cls,
        *,
        name: str,
        version: str,
        index: DatasetIndex,
        index_path: str,
        build_provenance: Mapping[str, Any],
        artifacts: Sequence[StoredArtifact] = (),
        target_schema: Mapping[str, Any] | None = None,
        global_assets: Mapping[str, DatasetAsset | Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        lineage: Mapping[str, Any] | None = None,
        scientific_identity: Mapping[str, Any] | None = None,
    ) -> DatasetArtifact:
        summary = index.summary()
        globals_value = {
            str(key): value if isinstance(value, DatasetAsset) else DatasetAsset.from_mapping(value)
            for key, value in (global_assets or {}).items()
        }
        content_id = index.identity(
            {key: value.identity_dict() for key, value in sorted(globals_value.items())}
        )
        identity = build_provenance.get("identity", build_provenance)
        if not isinstance(identity, Mapping):
            raise TypeError("Dataset build provenance identity must be a mapping.")
        build_id = cls._digest({"build_identity_version": 1, "provenance": dict(identity)})
        partitions = summary["partitions"]
        splits = partitions.get("split", {}) if isinstance(partitions, Mapping) else {}
        return cls(
            dataset_artifact_version=2,
            dataset_id=content_id,
            content_id=content_id,
            build_id=build_id,
            name=name,
            version=version,
            sample_count=int(summary["member_count"]),
            splits=splits,
            partitions=partitions,
            preprocessing_fingerprint=str(build_provenance.get("task_fingerprint", build_id)),
            source=build_provenance.get("source", {}),
            artifacts=artifacts,
            index={
                "format": DatasetIndex.FORMAT,
                "schema_version": DatasetIndex.VERSION,
                "path": index_path,
                "sha256": index.file_sha256(),
                "content_id": content_id,
                "member_count": int(summary["member_count"]),
            },
            target_schema=target_schema,
            global_assets=globals_value,
            producer=build_provenance,
            lineage=lineage,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            metadata=metadata,
            scientific_identity=scientific_identity,
        )

    @classmethod
    def read_json(cls, path: str | Path) -> DatasetArtifact:
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> DatasetArtifact:
        """Validate an already-read manifest using the same contract as local files."""
        if not isinstance(value, Mapping):
            raise TypeError("Dataset artifact JSON must contain an object.")
        artifact_version = int(value.get("dataset_artifact_version", 1))
        if artifact_version not in {1, 2}:
            raise ValueError(f"Unsupported DatasetArtifact version {artifact_version}.")
        result = cls(
            dataset_artifact_version=artifact_version,
            dataset_id=str(value.get("content_id", value["dataset_id"])),
            content_id=str(value["content_id"]) if value.get("content_id") else None,
            build_id=str(value["build_id"]) if value.get("build_id") else None,
            name=str(value["name"]),
            version=str(value["version"]),
            sample_count=int(value.get("member_count", value.get("sample_count", 0))),
            splits=value.get("splits", {}),
            partitions=value.get("partitions", {}),
            preprocessing_fingerprint=str(value.get("preprocessing_fingerprint", "")),
            source=value.get("source", {}),
            artifacts=value.get("artifacts", ()),
            index=value.get("index", {}),
            target_schema=value.get("target_schema", {}),
            global_assets=value.get("global_assets", {}),
            producer=value.get("producer", {}),
            lineage=value.get("lineage", {}),
            created_at_utc=str(value["created_at_utc"]),
            metadata=value.get("metadata", {}),
        )
        if value.get("scientific_id") != result.scientific_id:
            raise ValueError("Dataset scientific declaration identity differs from its manifest.")
        if value.get("scientific_identity") != result.scientific_identity:
            raise ValueError("Dataset scientific declaration differs from its manifest metadata.")
        return result

    def to_dict(self) -> dict[str, Any]:
        common = {
            "dataset_artifact_version": self.dataset_artifact_version,
            "dataset_id": self.dataset_id,
            "name": self.name,
            "version": self.version,
            "sample_count": self.sample_count,
            "splits": copy.deepcopy(self.splits),
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "source": copy.deepcopy(self.source),
            "artifacts": [value.to_dict() for value in self.artifacts],
            "created_at_utc": self.created_at_utc,
            "lambdaforge_version": LambdaForgeVersion.CURRENT,
            "environment": "environment.json",
            "metadata": copy.deepcopy(self.metadata),
        }
        if self.dataset_artifact_version < 2:
            return common
        return {
            **common,
            "content_id": self.content_id,
            "build_id": self.build_id,
            "member_count": self.member_count,
            "partitions": copy.deepcopy(self.partitions),
            "index": copy.deepcopy(self.index),
            "target_schema": copy.deepcopy(self.target_schema),
            "global_assets": {
                name: asset.to_dict() for name, asset in sorted(self.global_assets.items())
            },
            "producer": copy.deepcopy(self.producer),
            "lineage": copy.deepcopy(self.lineage),
            "scientific_id": self.scientific_id,
            "scientific_identity": copy.deepcopy(self.scientific_identity),
        }

    @staticmethod
    def _digest(value: Mapping[str, Any]) -> str:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"

    @staticmethod
    def _validate_id(value: str, label: str) -> None:
        digest = value.removeprefix("sha256:")
        if (
            not value.startswith("sha256:")
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{label} must be a versioned SHA-256 value.")
