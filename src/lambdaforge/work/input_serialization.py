"""Input resolution, scientific identity canonicalization, and WorkResult serialization."""


from __future__ import annotations

import json
import os
import random
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import tomli

from lambdaforge.data.DatasetResolver import DatasetResolver
from lambdaforge.reproducibility.CodeIdentity import CodeIdentity
from lambdaforge.work.config import RunDefinition, WorkConfig
from lambdaforge.work.dataset_inputs import (
    DatasetLookup,
    dataset_reference,
    dataset_registry,
    registered_dataset_id,
    verify_dataset_pin,
)
from lambdaforge.work.managed import (
    fingerprint,
)
from lambdaforge.work.models import (
    WorkInput,
    WorkResources,
    WorkResult,
)


def _project_root(start: Path) -> Path:
    """Locate the nearest pyproject root for a Work source directory."""
    return next(
        (
            candidate
            for candidate in (start, *start.parents)
            if (candidate / "pyproject.toml").is_file()
        ),
        start,
    )


def _config_source(config: WorkConfig) -> Path:
    """Require an explicit YAML source path for executable Work configs."""
    if config.source is None:
        raise ValueError("Executing Work requires a source YAML path.")
    return config.source


def _resolve_references(value: Any, outputs: Mapping[str, Mapping[str, Any]]) -> Any:
    """Resolve step-output ``from`` references without touching typed inputs."""
    if isinstance(value, Mapping):
        if set(value) in ({"artifact"}, {"product"}, {"result"}, {"dataset"}, {"file"}):
            # A typed input owns its nested schema. Product provenance's ``from`` is
            # not a composed step-output reference and must reach its native resolver.
            return dict(value)
        if set(value) == {"from"}:
            producer, _, output = str(value["from"]).partition(".")
            selected = outputs[producer]
            if "__multiple_runs__" in selected:
                raise ValueError(
                    f"Output reference {value['from']!r} is ambiguous across "
                    f"{selected['__multiple_runs__']} Runs."
                )
            if output not in selected:
                raise KeyError(f"Work {producer!r} did not register output {output!r}.")
            return selected[output]
        return {str(key): _resolve_references(item, outputs) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_references(item, outputs) for item in value]
    return value


def _expanded_variants(
    definition: RunDefinition,
) -> Sequence[tuple[int, Mapping[str, Any], int | None]]:
    """Expand a RunDefinition's variants and seeds in canonical deterministic order."""
    if definition.study_design is None or definition.study_design.kind == "adaptive":
        return tuple(
            (trial_index, variant, seed)
            for trial_index, variant in enumerate(definition.variants, 1)
            for seed in definition.seeds
        )
    # Rotate treatments within deterministic seed blocks. ARI may still reorder for physical
    # feasibility, but the scientific priority no longer confounds one treatment with time.
    candidates = tuple(enumerate(definition.variants, 1))
    output: list[tuple[int, Mapping[str, Any], int | None]] = []
    for seed_index, seed in enumerate(definition.seeds):
        rotation = seed_index % max(1, len(candidates))
        ordered = candidates[rotation:] + candidates[:rotation]
        output.extend((trial, variant, seed) for trial, variant in ordered)
    return tuple(output)


def _resolve_inputs(
    value: Mapping[str, Any], source_dir: Path, *, bindings: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, WorkInput], dict[str, Any]]:
    inputs: dict[str, WorkInput] = {}

    def resolve(item: Any, name: str) -> tuple[Any, Any]:
        if isinstance(item, Mapping):
            if set(item) == {"result"}:
                from lambdaforge.work.ResultInput import resolve_result_input, result_identity

                historical, manifest = resolve_result_input(item["result"], source_dir)
                inputs[name] = WorkInput(
                    name,
                    "result",
                    historical.execution_id,
                    manifest,
                    content_id=historical.evidence_id,
                )
                return historical, result_identity(historical)
            if set(item) == {"product"}:
                from lambdaforge.products.dependency import product_identity, resolve_product_input

                product, manifest = resolve_product_input(item["product"], source_dir)
                inputs[name] = WorkInput(
                    name, "product", product.content_id, manifest, content_id=product.content_id
                )
                return product, dict(product_identity(product))
            if set(item) == {"artifact"}:
                from lambdaforge.artifacts.service import canonical_path_manifest

                artifact_id = str(item["artifact"]).strip()
                bindings_env = os.environ.get("LAMBDAFORGE_ARTIFACT_BINDINGS_PATH")
                if bindings_env:
                    # Prepared worker mode: consume frozen verified bindings without requiring
                    # the controller's private .lambdaforge/artifacts registry or cluster access.
                    bindings_file = Path(bindings_env)
                    if not bindings_file.is_file() or bindings_file.is_symlink():
                        raise FileNotFoundError(
                            f"Prepared artifact bindings file missing or symbolic: {bindings_file}"
                        )
                    raw_bindings = json.loads(bindings_file.read_text(encoding="utf-8"))
                    entry = (
                        raw_bindings.get(artifact_id) if isinstance(raw_bindings, Mapping) else None
                    )
                    if (
                        not isinstance(entry, Mapping)
                        or not entry.get("path")
                        or not entry.get("content_hash")
                    ):
                        raise KeyError(
                            f"Prepared artifact binding missing for {artifact_id!r}; "
                            "workers cannot perform ad-hoc transfer or substitute artifacts."
                        )
                    bound_path = Path(str(entry["path"]))
                    expected_hash = str(entry["content_hash"])
                    if bound_path.is_symlink() or not bound_path.exists():
                        raise FileNotFoundError(
                            f"Prepared artifact {artifact_id!r} missing or symbolic "
                            f"at {bound_path}."
                        )
                    actual_hash, _sz, _files = canonical_path_manifest(bound_path)
                    if actual_hash != expected_hash:
                        raise ValueError(
                            f"Prepared artifact {artifact_id!r} failed integrity check: "
                            f"expected={expected_hash}, actual={actual_hash}"
                        )
                    record = WorkInput(
                        name,
                        "artifact",
                        artifact_id,
                        bound_path,
                        sha256=expected_hash,
                        content_id=expected_hash,
                    )
                    inputs[name] = record
                    return bound_path, {"artifact": artifact_id, "content_id": expected_hash}

                from lambdaforge.artifacts.placement import DataPlacementService
                from lambdaforge.artifacts.service import ArtifactService
                from lambdaforge.artifacts.transfers import TransferService
                from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
                from lambdaforge.ProjectContext import ProjectContext

                project_root = _project_root(source_dir)
                artifacts = ArtifactService(project_root / ".lambdaforge" / "artifacts")
                art_record = artifacts.get(artifact_id)
                if art_record is None:
                    raise KeyError(f"Unknown artifact input: {artifact_id!r}")
                cluster = os.environ.get("LAMBDAFORGE_CLUSTER", "local")
                catalog = ClusterCatalog.load(project=ProjectContext.discover(project_root))
                transfers = TransferService.from_cluster_catalog(artifacts, catalog)
                placement = DataPlacementService(artifacts, transfers)
                placed = placement.ensure_placed(
                    [artifact_id],
                    target_endpoint=cluster,
                    target_root=project_root / ".lambdaforge" / "materialized-artifacts",
                )[0]
                bound_path = Path(placed.path)
                content_id = art_record.manifest.content_hash
                record = WorkInput(
                    name,
                    "artifact",
                    artifact_id,
                    bound_path,
                    sha256=content_id,
                    content_id=content_id,
                )
                inputs[name] = record
                return bound_path, {"artifact": artifact_id, "content_id": content_id}
            if set(item) == {"file"}:
                configured = str(item["file"])
                path = Path(configured)
                path = path.resolve() if path.is_absolute() else (source_dir / path).resolve()
                digest, size = _bound_path_fingerprint(path, (bindings or {}).get(name), name)
                record = WorkInput(name, "file", configured, path, digest, size_bytes=size)
                inputs[name] = record
                return path, {"file": {"sha256": digest, "size_bytes": size}}
            if set(item) == {"dataset"}:
                reference = dataset_reference(item["dataset"])
                cluster = os.environ.get("LAMBDAFORGE_CLUSTER", "local")
                resolution = DatasetResolver(
                    dataset_registry(source_dir),
                    environment=cluster,
                    managed_environment=cluster,
                    source_dir=source_dir,
                ).resolve(reference)
                path = Path(resolution.location.uri)
                dataset_id = (
                    str(
                        resolution.identity.get("content_id")
                        or resolution.identity.get("dataset_id")
                        or ""
                    )
                    or None
                )
                verify_dataset_pin(reference.selector, dataset_id)
                record = WorkInput(
                    name, "dataset", resolution.exact_reference, path, content_id=dataset_id
                )
                inputs[name] = record
                return path, {"dataset": resolution.exact_reference, "content_id": dataset_id}
            resolved: dict[str, Any] = {}
            identities: dict[str, Any] = {}
            for key, nested in item.items():
                resolved[str(key)], identities[str(key)] = resolve(nested, f"{name}.{key}")
            return resolved, identities
        if isinstance(item, list):
            pairs = [resolve(nested, f"{name}[{index}]") for index, nested in enumerate(item)]
            return [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        return item, item

    parameters: dict[str, Any] = {}
    identities: dict[str, Any] = {}
    for key, item in value.items():
        parameters[str(key)], identities[str(key)] = resolve(item, str(key))
    return parameters, inputs, identities


def _identity_values(
    value: Any,
    source_dir: Path,
    *,
    bindings: Mapping[str, Any] | None = None,
    role: str = "",
    dataset_lookup: DatasetLookup | None = None,
) -> Any:
    """Resolve typed input identity while retaining output references as logical values."""
    if isinstance(value, Mapping):
        if set(value) == {"result"}:
            from lambdaforge.work.ResultInput import resolve_result_input, result_identity

            historical, _manifest = resolve_result_input(value["result"], source_dir)
            return result_identity(historical)
        if set(value) == {"product"}:
            from lambdaforge.products.dependency import product_identity, resolve_product_input

            product, _manifest = resolve_product_input(value["product"], source_dir)
            return dict(product_identity(product))
        if set(value) == {"file"}:
            configured = str(value["file"])
            path = Path(configured)
            path = path.resolve() if path.is_absolute() else (source_dir / path).resolve()
            digest, size = _bound_path_fingerprint(path, (bindings or {}).get(role), role)
            return {"file": {"sha256": digest, "size_bytes": size}}
        if set(value) == {"dataset"}:
            selector = dataset_reference(value["dataset"]).selector
            content_id = (
                dataset_lookup(selector)
                if dataset_lookup is not None
                else registered_dataset_id(source_dir, selector)
            )
            return {"dataset": selector, "content_id": content_id}
        return {
            str(key): _identity_values(
                item,
                source_dir,
                bindings=bindings,
                role=f"{role}.{key}" if role else str(key),
                dataset_lookup=dataset_lookup,
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [
            _identity_values(
                item,
                source_dir,
                bindings=bindings,
                role=f"{role}[{index}]",
                dataset_lookup=dataset_lookup,
            )
            for index, item in enumerate(value)
        ]
    return value


def _bound_path_fingerprint(
    path: Path, binding: Mapping[str, Any] | None, role: str
) -> tuple[str, int]:
    if binding is None:
        return _path_fingerprint(path)
    from lambdaforge.work.staged_input_identity import bound_file_identity

    return bound_file_identity(path, binding, role)


def _path_fingerprint(path: Path) -> tuple[str, int]:
    if not path.exists() or path.is_symlink():
        raise FileNotFoundError(f"File input is missing or symbolic: {path}")
    digest, size = fingerprint(path)
    return f"sha256:{digest}", size


def _code_identity(project_root: Path) -> dict[str, Any]:
    """Use the submitting project's identity embedded in a remote bundle when present."""
    embedded = project_root / "code-identity.json"
    if (
        os.environ.get("LAMBDAFORGE_BUNDLE") == "1"
        and embedded.is_file()
        and not embedded.is_symlink()
    ):
        value = json.loads(embedded.read_text(encoding="utf-8"))
        if isinstance(value, dict) and {"provider", "revision"}.issubset(value):
            return value
        raise ValueError(f"Invalid embedded code identity: {embedded}")
    return CodeIdentity.capture(project_root).to_dict()


def _consumer_package(project_root: Path) -> dict[str, str | None]:
    """Capture the installable consumer name/version without storing its repository."""
    pyproject = project_root / "pyproject.toml"
    if not pyproject.is_file() or pyproject.is_symlink():
        return {"name": None, "version": None}
    try:
        value = tomli.loads(pyproject.read_text(encoding="utf-8"))
        project = value.get("project", {})
        name = str(project.get("name") or "").strip() or None
        declared = str(project.get("version") or "").strip() or None
        installed = metadata.version(name) if name is not None else None
        return {"name": name, "version": installed or declared}
    except metadata.PackageNotFoundError:
        return {"name": name, "version": declared}
    except (OSError, TypeError, ValueError):
        return {"name": None, "version": None}


def _work_resources(value: Mapping[str, Any]) -> WorkResources:
    return WorkResources(
        int(value["cpu_cores"]),
        int(value["ram_bytes"]),
        int(value["gpu_count"]),
        int(value["gpu_memory_bytes"]),
        float(value["runtime_seconds"]) if value["runtime_seconds"] is not None else None,
        int(value["storage_bytes"]),
        int(value["processes"]),
    )


def _seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _work_result_from_mapping(value: Mapping[str, Any]) -> WorkResult:
    from lambdaforge.work.models import WorkArtifact

    resources = value.get("resources", {}).get("requested", {})
    return WorkResult(
        str(value["name"]),
        str(value["work_class"]),
        str(value["execution_id"]),
        str(value["run_id"]),
        str(value["attempt_id"]),
        int(value["attempt_number"]),
        str(value["scientific_fingerprint"]),
        str(value["status"]),
        Path(str(value["run_dir"])),
        str(value["created_at_utc"]),
        str(value["started_at_utc"]),
        str(value["finished_at_utc"]),
        float(value["duration_seconds"]),
        int(value["seed"]) if value.get("seed") is not None else None,
        value.get("trial"),
        value.get("parameters", {}),
        tuple(
            WorkInput(**{**item, "path": Path(item["path"])}) for item in value.get("inputs", ())
        ),
        _work_resources(
            {
                "cpu_cores": resources.get("cpu", 1),
                "ram_bytes": resources.get("memory", 0),
                "gpu_count": resources.get("gpu", 0),
                "gpu_memory_bytes": resources.get("gpu_memory", 0),
                "runtime_seconds": resources.get("time"),
                "storage_bytes": resources.get("storage", 0),
                "processes": resources.get("processes", 1),
            }
        ),
        value.get("result"),
        value.get("outputs", {}),
        value.get("metrics", {}),
        int(value.get("metric_observations", 0)),
        tuple(WorkArtifact(**item) for item in value.get("artifacts", ())),
        value.get("datasets", {}),
        str(value.get("environment_manifest", "environment.json")),
        str(value.get("logs", "work.log")),
        value.get("failure"),
        bool(value.get("resumed_from_checkpoint", False)),
        str(value["job_id"]) if value.get("job_id") is not None else None,
        bool(value.get("pruned", False)),
        str(value["prune_reason"]) if value.get("prune_reason") is not None else None,
        int(value["gpu_index"]) if value.get("gpu_index") is not None else None,
        str(value["gpu_token"]) if value.get("gpu_token") is not None else None,
        str(value["study_phase"]) if value.get("study_phase") is not None else None,
        value.get("fidelity"),
        value.get("objective_observation"),
        str(
            value.get(
                "termination_type",
                "performance_pruned"
                if value.get("pruned")
                else "completed"
                if value.get("status") == "succeeded"
                else "scientific_failed",
            )
        ),
        value.get("termination", {}),
        value.get("seed_metadata", {}),
        tuple(Path(path) for path in value.get("scalar_mirror_paths", ())),
    )


class _Tee:
    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second

    def write(self, value: str) -> int:
        self.first.write(value)
        self.first.flush()
        self.second.write(value)
        self.second.flush()
        return len(value)

    def flush(self) -> None:
        self.first.flush()
        self.second.flush()


__all__ = [
    "_Tee",
    "_bound_path_fingerprint",
    "_code_identity",
    "_consumer_package",
    "_identity_values",
    "_path_fingerprint",
    "_resolve_inputs",
    "_seed",
    "_work_resources",
    "_work_result_from_mapping",
]
