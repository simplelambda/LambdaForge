"""Bounded filesystem operations for one registered dataset root."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lambdaforge.data.DatasetArtifact import DatasetArtifact
from lambdaforge.data.index import DatasetAsset, DatasetIndex
from lambdaforge.data.StoredArtifact import StoredArtifact


class DatasetOperations:
    """Inspect/verify/delete an exact root without scanning unrelated filesystems."""

    @classmethod
    def inspect(cls, root: str | Path) -> dict[str, Any]:
        """Read only the bounded immutable manifest; do not checksum dataset assets."""
        source = Path(root)
        path = source.resolve(strict=False)
        if source.is_symlink():
            return {
                "exists": True,
                "manifest_valid": False,
                "root": str(path),
                "error": "Dataset root is a symlink.",
            }
        if not path.exists():
            return {"exists": False, "manifest_valid": False, "root": str(path)}
        if not path.is_dir():
            return {
                "exists": True,
                "manifest_valid": False,
                "root": str(path),
                "error": "Dataset root is not a directory.",
            }
        manifest = path / "dataset-artifact.json"
        if not manifest.is_file() or manifest.is_symlink():
            return {
                "exists": True,
                "manifest_valid": False,
                "root": str(path),
                "error": "dataset-artifact.json is missing or unsafe.",
            }
        try:
            artifact = DatasetArtifact.read_json(manifest)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            return {
                "exists": True,
                "manifest_valid": False,
                "root": str(path),
                "error": f"Invalid dataset-artifact.json: {error}",
            }
        return {
            "exists": True,
            "manifest_valid": True,
            "root": str(path),
            "name": artifact.name,
            "version": artifact.version,
            "dataset_id": artifact.dataset_id,
            "content_id": artifact.content_id,
            "created_at_utc": artifact.created_at_utc,
        }

    @classmethod
    def stats(cls, root: str | Path) -> dict[str, Any]:
        path = Path(root).resolve()
        manifest = path if path.name == "dataset-artifact.json" else path / "dataset-artifact.json"
        artifact = DatasetArtifact.read_json(manifest) if manifest.is_file() else None
        index_summary: dict[str, Any] = {}
        if artifact is not None and artifact.index.get("path"):
            lexical = path / str(artifact.index["path"])
            index_path = lexical.resolve(strict=False)
            if (
                index_path.is_relative_to(path)
                and index_path.is_file()
                and not any(item.is_symlink() for item in (lexical, *lexical.parents))
            ):
                index_summary = DatasetIndex(index_path).summary()
        files = tuple(item for item in path.rglob("*") if item.is_file() and not item.is_symlink())
        return {
            "root": str(path),
            "size_bytes": sum(item.stat().st_size for item in files),
            "file_count": len(files),
            "sample_count": artifact.sample_count if artifact else None,
            "member_count": artifact.member_count if artifact else None,
            "splits": dict(artifact.splits) if artifact else {},
            "partitions": dict(artifact.partitions) if artifact else {},
            "index_summary": index_summary,
            "format": cls._format(files),
            "dataset_id": artifact.dataset_id if artifact else None,
        }

    @classmethod
    def summary(cls, root: str | Path) -> dict[str, Any]:
        """Read exact logical distributions without traversing heavyweight assets."""
        path = Path(root).resolve()
        manifest = path if path.name == "dataset-artifact.json" else path / "dataset-artifact.json"
        artifact = DatasetArtifact.read_json(manifest)
        result: dict[str, Any] = {
            "dataset_id": artifact.dataset_id,
            "member_count": artifact.member_count,
            "splits": dict(artifact.splits),
            "partitions": dict(artifact.partitions),
            "targets": {},
            "partition_targets": {},
        }
        relative = artifact.index.get("path")
        if relative:
            index_path = (path / str(relative)).resolve(strict=False)
            if (
                not index_path.is_relative_to(path)
                or index_path.is_symlink()
                or not index_path.is_file()
            ):
                raise ValueError("DatasetIndex is missing or unsafe.")
            result.update(DatasetIndex(index_path).summary())
        return result

    @classmethod
    def verify(cls, root: str | Path, expected_id: str) -> dict[str, Any]:
        from lambdaforge.work.snapshot import validate_path

        validate_path(Path(root).expanduser().absolute())
        path = Path(root).resolve()
        if path.is_symlink() or not path.exists():
            return {"valid": False, "errors": ["Registered root is absent or a symlink."]}
        manifest = path if path.name == "dataset-artifact.json" else path / "dataset-artifact.json"
        if not manifest.is_file() or manifest.is_symlink():
            return {"valid": False, "errors": ["dataset-artifact.json is missing or unsafe."]}
        artifact = DatasetArtifact.read_json(manifest)
        errors = []
        if artifact.dataset_id != expected_id:
            errors.append("Dataset identity does not match the registry.")
        if artifact.index.get("path"):
            lexical_index = path / str(artifact.index["path"])
            index_path = lexical_index.resolve(strict=False)
            if (
                not index_path.is_relative_to(path)
                or any(item.is_symlink() for item in (lexical_index, *lexical_index.parents))
                or not index_path.is_file()
            ):
                errors.append("Dataset member index is missing or unsafe.")
            else:
                index = DatasetIndex(index_path)
                expected_sha = artifact.index.get("sha256")
                if expected_sha and index.file_sha256() != expected_sha:
                    errors.append("Dataset member index bytes differ.")
                validation = index.validate(
                    path,
                    target_schema=artifact.target_schema,
                    require_checksums=artifact.dataset_artifact_version >= 2,
                )
                errors.extend(str(item) for item in validation["errors"])
                global_identity = {
                    name: asset.identity_dict()
                    for name, asset in sorted(artifact.global_assets.items())
                }
                if index.identity(global_identity) != artifact.content_id:
                    errors.append("Dataset logical content identity differs from the manifest.")
        for expected in artifact.artifacts:
            lexical = path / expected.path
            candidate = lexical.resolve(strict=False)
            if (
                not candidate.is_relative_to(path)
                or any(item.is_symlink() for item in (lexical, *lexical.parents))
                or not candidate.exists()
            ):
                errors.append(f"Missing or unsafe artifact: {expected.path}")
                continue
            digest, size = StoredArtifact.fingerprint_path(candidate)
            if digest != expected.sha256 or size != expected.size_bytes:
                errors.append(f"Artifact bytes differ: {expected.path}")
        for name, asset in artifact.global_assets.items():
            if "://" in asset.path:
                continue
            lexical = path / asset.path
            candidate = lexical.resolve(strict=False)
            if (
                not candidate.is_relative_to(path)
                or any(item.is_symlink() for item in (lexical, *lexical.parents))
                or not candidate.exists()
            ):
                errors.append(f"Missing or unsafe global asset: {name}")
                continue
            if asset.sha256 is not None:
                digest, size = DatasetAsset.fingerprint_path(candidate)
                checksum_matches = f"sha256:{digest}" == asset.sha256
                if not checksum_matches and candidate.is_file():
                    legacy_digest, _ = StoredArtifact.fingerprint_path(candidate)
                    checksum_matches = f"sha256:{legacy_digest}" == asset.sha256
                if not checksum_matches or (
                    asset.size_bytes is not None and size != asset.size_bytes
                ):
                    errors.append(f"Global asset bytes differ: {name}")
        return {"valid": not errors, "errors": errors, **cls.stats(path)}

    @classmethod
    def members(
        cls,
        root: str | Path,
        *,
        partitions: dict[str, str] | None = None,
        query: str = "",
        filters: list[dict[str, Any]] | None = None,
        facets: bool = False,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return an exact filtered, bounded logical-member page from a v2 dataset."""
        return cls._index(root).page(partitions=partitions, query=query, filters=filters, facets=facets, offset=offset, limit=limit)

    @classmethod
    def member(cls, root: str | Path, member_id: str) -> dict[str, Any]:
        """Return one exact logical member without exposing index storage details."""
        return cls._index(root).get(member_id).to_dict()

    @classmethod
    def diff(cls, left: str | Path, right: str | Path) -> dict[str, Any]:
        """Compare two logical indices at one execution location."""
        return cls._index(left).diff(cls._index(right))

    @staticmethod
    def _index(root: str | Path) -> DatasetIndex:
        from lambdaforge.work.snapshot import validate_path

        validate_path(Path(root).expanduser().absolute() / "dataset-artifact.json")
        path = Path(root).resolve()
        manifest = DatasetArtifact.read_json(path / "dataset-artifact.json")
        relative = manifest.index.get("path")
        if not relative:
            raise ValueError("DatasetArtifact v1 has no logical DatasetIndex.")
        lexical = path / str(relative)
        validate_path(lexical)
        index = lexical.resolve(strict=False)
        if not index.is_relative_to(path) or index.is_symlink() or not index.is_file():
            raise ValueError("DatasetIndex is missing or unsafe.")
        return DatasetIndex(index)

    @classmethod
    def delete(
        cls,
        root: str | Path,
        expected_id: str,
        *,
        managed_root: str | Path,
        apply: bool,
    ) -> dict[str, Any]:
        source = Path(root)
        path = source.resolve(strict=False)
        allowed = Path(managed_root).resolve(strict=False)
        dangerous = {Path("/").resolve(), Path.home().resolve(), allowed}
        if (
            path in dangerous
            or len(path.parts) < 3
            or not path.is_relative_to(allowed)
            or source.is_symlink()
        ):
            raise ValueError(f"Refusing dataset root outside managed storage: {path}")
        observation = cls.inspect(path)
        if not observation.get("manifest_valid") or observation.get("dataset_id") != expected_id:
            raise ValueError("Dataset deletion requires an exact matching DatasetArtifact.")
        if apply:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        return {**observation, "valid": True, "applied": bool(apply), "root": str(path)}

    @staticmethod
    def _format(files: Sequence[Path]) -> str:
        suffixes = {item.suffix.lower().removeprefix(".") for item in files if item.suffix}
        return next(iter(suffixes)) if len(suffixes) == 1 else "mixed" if suffixes else "unknown"

    @classmethod
    def reconstruction_operation(
        cls,
        operation: str,
        root: str,
        arguments: Sequence[str],
    ) -> dict[str, Any]:
        """Common local/remote reconstruction CLI boundary; explicit trusted code only."""
        if operation == "publish-candidate":
            from lambdaforge.data.DatasetPublisher import DatasetPublisher
            from lambdaforge.data.DatasetRegistry import DatasetRegistry

            options = json.loads(arguments[0])
            return DatasetPublisher(DatasetRegistry(options["registry"])).publish_candidate(
                root,
                publication_root=options["publication_root"],
                cluster=options["cluster"],
                version=options.get("version"),
                apply=options["apply"],
            )
        from importlib import import_module

        from lambdaforge.data.DatasetComparison import DatasetComparison

        options = json.loads(arguments[1])
        verifier = None
        identifier = options.get("verifier")
        if identifier:
            module, separator, name = identifier.partition(":")
            if not separator or not module or not name or name.startswith("_"):
                raise ValueError("Verifier must be an explicit trusted module:function.")
            verifier = getattr(import_module(module), name)
            if not callable(verifier):
                raise TypeError("Dataset verifier must be callable.")
        return DatasetComparison.compare(
            root,
            arguments[0],
            verifier=verifier,
            verifier_id=identifier,
            policy=options.get("policy"),
            scientific_contracts=options.get("scientific_contracts"),
        )

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> int:
        values = tuple(argv if argv is not None else sys.argv[1:])
        if len(values) < 2:
            raise SystemExit(
                "Usage: DatasetOperations summary|stats|verify|delete|members|member ROOT [ARGS]"
            )
        operation, root, *rest = values
        if operation in {"compare", "publish-candidate"}:
            payload = cls.reconstruction_operation(operation, root, rest)
        elif operation == "inspect":
            payload = cls.inspect(root)
        elif operation == "summary":
            payload = cls.summary(root)
        elif operation == "stats":
            payload = cls.stats(root)
        elif operation == "verify" and rest:
            payload = cls.verify(root, rest[0])
        elif operation == "delete" and len(rest) >= 2:
            payload = cls.delete(
                root,
                rest[0],
                managed_root=rest[1],
                apply="--apply" in rest[2:],
            )
        elif operation == "members":
            options = json.loads(rest[0]) if rest else {}
            payload = cls.members(
                root,
                partitions=options.get("partitions"),
                query=options.get("query", ""),
                filters=options.get("filters"), facets=options.get("facets", False),
                offset=int(options.get("offset", 0)),
                limit=int(options.get("limit", 100)),
            )
        elif operation == "member" and rest:
            payload = cls.member(root, rest[0])
        elif operation == "diff" and rest:
            payload = cls.diff(root, rest[0])
        else:
            raise SystemExit("Invalid DatasetOperations command.")
        print(json.dumps(payload, sort_keys=True))
        return 0


if __name__ == "__main__":
    raise SystemExit(DatasetOperations.main())
