"""First-class dataset discovery, profiling and lifecycle service."""

from __future__ import annotations

import builtins
import importlib
import json
import os
import shlex
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.data.ClassificationDatasetProfiler import ClassificationDatasetProfiler
from lambdaforge.data.DatasetDeletionPlan import DatasetDeletionPlan
from lambdaforge.data.DatasetMaterializationPlan import DatasetMaterializationPlan
from lambdaforge.data.DatasetOperations import DatasetOperations
from lambdaforge.data.DatasetPlacement import DatasetPlacement
from lambdaforge.data.DatasetRecord import DatasetRecord
from lambdaforge.data.DatasetRegistry import DatasetRegistry
from lambdaforge.data.DatasetResolution import (
    DatasetPlacementResolution,
    DatasetPlacementState,
)
from lambdaforge.data.errors import (
    AmbiguousDatasetVersionError,
    DatasetRegistryCorruptionError,
    DatasetResolutionError,
    InvalidDatasetPublicationError,
    MissingDatasetPlacementError,
    MissingManagedEnvironmentError,
    OfflineClusterError,
    UnknownDatasetError,
    UnsafeDatasetOperationError,
)
from lambdaforge.diagnostics import ErrorCategory, LambdaForgeError, diagnostic


class DatasetService:
    """Hide catalogs/manifests/paths behind a safe dataset entity API."""

    def __init__(
        self,
        registry: DatasetRegistry | None = None,
        clusters: ClusterCatalog | None = None,
        factory: ControlPlaneFactory | None = None,
        *,
        max_parallel: int = 4,
    ) -> None:
        self.registry = registry or DatasetRegistry()
        self.clusters = clusters or ClusterCatalog.load()
        self.factory = factory or ControlPlaneFactory()
        self.max_parallel = max(1, int(max_parallel))
        self.discovery_warnings: tuple[str, ...] = ()
        self.discovery_failures: tuple[str, ...] = ()

    def list(
        self, *, cluster: str | None = None, all_clusters: bool = False
    ) -> tuple[DatasetRecord, ...]:
        """Merge local and requested remote inventories by immutable identity."""
        records = list(self.registry.records())
        names = (
            tuple(name for name in self.clusters.names() if name != "local")
            if all_clusters
            else (cluster,)
            if cluster and cluster != "local"
            else ()
        )
        remote: list[DatasetRecord] = []
        warnings: list[str] = []
        with ThreadPoolExecutor(max_workers=min(self.max_parallel, len(names) or 1)) as executor:
            futures = {executor.submit(self._remote_records, name): name for name in names}
            for future in as_completed(futures):
                try:
                    discovered = future.result()
                    remote.extend(discovered)
                except Exception as error:
                    if not all_clusters:
                        raise
                    warnings.append(f"{futures[future]}: {error.__class__.__name__}: {error}")
        self.discovery_failures = tuple(sorted(warnings))
        self.discovery_warnings = self.discovery_failures
        by_identity: dict[tuple[str, str], DatasetRecord] = {}
        for record in (*records, *remote):
            key = (record.key, record.dataset_id)
            previous = by_identity.get(key)
            if previous is None:
                by_identity[key] = record
                continue
            placements = {item.cluster: item for item in previous.placements}
            placements.update({item.cluster: item for item in record.placements})
            by_identity[key] = DatasetRecord(
                previous.name,
                previous.version,
                previous.dataset_id,
                previous.sample_count,
                previous.splits,
                previous.created_at_utc,
                tuple(placements[name] for name in sorted(placements)),
                previous.producer or record.producer,
                previous.lineage or record.lineage,
                previous.metadata or record.metadata,
                previous.build_id or record.build_id,
                previous.index or record.index,
                previous.partitions or record.partitions,
                previous.target_schema or record.target_schema,
                previous.global_assets or record.global_assets,
                previous.lineage_graph or record.lineage_graph,
            )
        values = tuple(sorted(by_identity.values(), key=lambda value: (value.name, value.version)))
        identities: dict[str, set[str]] = {}
        for record in values:
            identities.setdefault(record.key, set()).add(record.dataset_id)
        warnings.extend(
            f"Immutable identity conflict for {key}: {', '.join(sorted(ids))}. "
            "No registry was changed; inspect/reconcile each --on target."
            for key, ids in sorted(identities.items())
            if len(ids) > 1
        )
        self.discovery_warnings = tuple(sorted(warnings))
        if cluster is not None:
            values = tuple(
                value
                for value in values
                if any(item.cluster == cluster for item in value.placements)
            )
        return values

    def publication_preflight(
        self,
        selector: str,
        *,
        cluster: str = "local",
        intent: str = "publish",
    ) -> dict[str, Any]:
        """Inspect all configured indexes without mutating them or computing members."""
        name, separator, version = selector.partition("@")
        if not separator or not name or not version:
            raise ValueError("Publication preflight requires NAME@VERSION.")
        self.clusters.get(cluster)
        from lambdaforge.data.DatasetPublisher import DatasetPublisher

        DatasetPublisher._publication_label(name, field="name")
        DatasetPublisher._publication_label(version, field="version")
        if intent not in {"publish", "reuse", "rebuild"}:
            raise ValueError("Dataset intent must be publish, reuse or rebuild.")
        records = [record for record in self.list(all_clusters=True) if record.key == selector]
        identities = sorted({record.dataset_id for record in records})
        unresolved = bool(self.discovery_failures) or len(identities) > 1
        allowed = not unresolved and (not records if intent == "publish" else len(identities) == 1)
        return {
            "dataset": selector,
            "cluster": cluster,
            "intent": intent,
            "allowed": allowed,
            "content_ids": identities,
            "locations": [
                placement.to_dict() | {"content_id": record.dataset_id}
                for record in records
                for placement in record.placements
            ],
            "warnings": list(self.discovery_warnings),
            "reason": "Registry discovery is incomplete or conflicting."
            if unresolved
            else (
                "Version exists; reuse exact bytes, rebuild for comparison, "
                "or choose a new version."
            )
            if not allowed and intent == "publish"
            else "An unambiguous published reference is required."
            if not allowed
            else "Preflight passed; final exact identity checks still apply.",
            "next": f"lf datasets materialize {selector} --on {cluster}" if records else None,
            "state_changed": False,
        }

    def publish_candidate(
        self,
        root: str | Path,
        *,
        cluster: str = "local",
        version: str | None = None,
        apply: bool = False,
    ) -> dict[str, Any]:
        """Publish saved bytes only; remote paths are interpreted on their owning host."""
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        publication_root = profile.storage.dataset_root
        if not publication_root and cluster == "local":
            publication_root = str(self.registry.path.parent / "datasets" / "published")
        if not publication_root:
            raise InvalidDatasetPublicationError(
                "Configure storage.dataset_root before publication."
            )
        options = json.dumps(
            {
                "publication_root": publication_root,
                "version": version,
                "apply": apply,
                "cluster": cluster,
                "registry": str(self.registry.path)
                if cluster == "local"
                else str(PurePosixPath(profile.storage.state_root) / "datasets.json"),
            }
        )
        return self._operation(cluster, "publish-candidate", str(root), options)

    def compare_reconstruction(
        self,
        left: str | Path,
        right: str | Path,
        *,
        cluster: str = "local",
        verifier: str | None = None,
        policy: Mapping[str, Any] | None = None,
        scientific_contracts: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compare two co-located roots without downloading assets or changing indexes."""
        return self._operation(
            cluster,
            "compare",
            str(left),
            str(right),
            json.dumps(
                {
                    "verifier": verifier,
                    "policy": dict(policy or {}),
                    "scientific_contracts": dict(scientific_contracts or {}),
                }
            ),
        )

    def show(self, selector: str, *, cluster: str | None = None) -> DatasetRecord:
        """Resolve a local or reconciled remote logical dataset version."""
        if cluster is not None:
            return self.resolve_placement(selector, cluster).record
        local = tuple(
            record
            for record in self.registry.records()
            if record.key == selector or ("@" not in selector and record.name == selector)
        )
        if len(local) == 1:
            return local[0]
        if len(local) > 1:
            raise AmbiguousDatasetVersionError(
                selector, tuple(sorted(record.version for record in local))
            )
        matches = tuple(
            record
            for record in self.list(all_clusters=True)
            if record.key == selector or ("@" not in selector and record.name == selector)
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            if "@" in selector:
                content_ids = ", ".join(sorted(record.dataset_id for record in matches))
                raise UnsafeDatasetOperationError(
                    f"Dataset {selector!r} has conflicting immutable identities: {content_ids}. "
                    "Inspect 'lf datasets list --all' and use '--on CLUSTER' to check a target."
                )
            raise AmbiguousDatasetVersionError(
                selector, tuple(sorted(record.version for record in matches))
            )
        if self.discovery_warnings:
            raise DatasetResolutionError(
                f"Dataset {selector!r} is not in the controller index, but remote discovery "
                "was incomplete. Its absence cannot be established.\n"
                "Retry with an explicit '--on CLUSTER' after restoring connectivity."
            )
        raise UnknownDatasetError(selector, tuple(record.key for record in self.registry.records()))

    @classmethod
    def work_input_lookup(
        cls,
        source: str | Path,
        *,
        cluster: str | None = None,
        clusters: ClusterCatalog | None = None,
        factory: ControlPlaneFactory | None = None,
        catalog_path: str | Path | None = None,
    ) -> Callable[[str], str]:
        """Resolve project input IDs read-only, with exact placement on a selected target."""
        from lambdaforge.ProjectContext import ProjectContext
        from lambdaforge.work.dataset_inputs import dataset_registry

        source_dir = Path(source).expanduser().resolve().parent

        @cache
        def service_for_source() -> DatasetService:
            return cls(
                dataset_registry(source_dir),
                clusters
                or ClusterCatalog.load(catalog_path, project=ProjectContext.discover(source_dir)),
                factory,
            )

        @cache
        def lookup(selector: str) -> str:
            service = service_for_source()
            if cluster is None:
                return service.show(selector).dataset_id
            try:
                resolution = service.resolve_placement(selector, cluster)
            except UnknownDatasetError as error:
                raise DatasetResolutionError(
                    f"Dataset {selector!r} is not registered on {cluster!r}. "
                    "If it was published on another cluster, replicate it to this target; "
                    "inspect with 'lf datasets list --all'."
                ) from error
            if resolution.state is not DatasetPlacementState.AVAILABLE:
                raise DatasetResolutionError(
                    f"Dataset {selector!r} on {cluster!r}: {resolution.state.value}. "
                    + resolution.reason
                )
            return resolution.record.dataset_id

        return lookup

    def describe(self, selector: str, *, cluster: str | None = None) -> dict[str, Any]:
        """Describe cached logical state or one freshly reconciled target placement."""
        if cluster is None:
            record = self.show(selector)
            payload = record.to_dict()
            payload["placement_consistency"] = {
                "scope": "controller-cache",
                "states": {placement.cluster: "cached" for placement in record.placements},
            }
            return payload
        resolution = self.resolve_placement(selector, cluster)
        payload = resolution.record.to_dict()
        payload["placement_consistency"] = resolution.to_dict()
        return payload

    def resolve_placement(
        self,
        selector: str,
        cluster: str,
        *,
        reference: DatasetRecord | None = None,
        content_id: str | None = None,
    ) -> DatasetPlacementResolution:
        """Reconcile controller, target index and bounded manifest identity in one path."""
        known = self._select_record(self.registry.records(), selector)
        if reference is not None and (
            self._select_record((reference,), selector) is None
            or (
                known is not None
                and (
                    known.dataset_id != reference.dataset_id
                    or known.metadata.get("lambdaforge_science")
                    != reference.metadata.get("lambdaforge_science")
                )
            )
        ):
            raise UnsafeDatasetOperationError(
                "Replication reference conflicts with the controller Dataset identity."
            )
        controller_record = reference or known
        target_records: tuple[DatasetRecord, ...] = ()
        if cluster != "local":
            try:
                target_records = self._remote_records(cluster)
            except DatasetRegistryCorruptionError:
                raise
            except OfflineClusterError as error:
                if controller_record is None:
                    raise
                return DatasetPlacementResolution(
                    controller_record,
                    cluster,
                    DatasetPlacementState.UNREACHABLE,
                    controller_placement=self._placement_for(controller_record, cluster),
                    reason=f"Target state could not be observed: {error}",
                )
            except Exception as error:
                if controller_record is None:
                    raise
                return DatasetPlacementResolution(
                    controller_record,
                    cluster,
                    DatasetPlacementState.UNREACHABLE,
                    controller_placement=self._placement_for(controller_record, cluster),
                    reason=f"Target state could not be observed: {error}",
                )
        target_record = self._select_record(target_records, selector)
        if content_id is not None:
            # Only an explicit exact identity may select the target's conflicting record.
            # Physical manifest/path validation below remains unchanged.
            exact_record = known if cluster == "local" else target_record
            if exact_record is None or exact_record.dataset_id != content_id:
                raise UnsafeDatasetOperationError(
                    "Selected target does not register the exact requested content ID; "
                    "refresh its inventory before acting."
                )
            controller_record = exact_record
        if controller_record is None and target_record is None:
            raise UnknownDatasetError(
                selector, tuple(record.key for record in self.registry.records())
            )
        record = controller_record or target_record
        assert record is not None
        if target_record is not None and target_record.dataset_id != record.dataset_id:
            target_placement = self._placement_for(target_record, cluster)
            if target_placement is not None:
                try:
                    target_observation = self._operation(cluster, "inspect", target_placement.root)
                except Exception as error:
                    return DatasetPlacementResolution(
                        record,
                        cluster,
                        DatasetPlacementState.UNREACHABLE,
                        controller_placement=self._placement_for(controller_record, cluster),
                        target_placement=target_placement,
                        reason=f"Conflicting target state could not be observed: {error}",
                    )
                if not target_observation.get("exists"):
                    return DatasetPlacementResolution(
                        record,
                        cluster,
                        DatasetPlacementState.CONFLICT,
                        controller_placement=self._placement_for(controller_record, cluster),
                        target_placement=target_placement,
                        physical=target_observation,
                        reason=(
                            "The target registry assigns a different immutable identity to "
                            f"{record.key}, but its registered directory no longer exists. "
                            "The stale target registration can be removed without deleting "
                            "dataset bytes."
                        ),
                        repair="remove_stale_conflicting_registration",
                    )
            return DatasetPlacementResolution(
                record,
                cluster,
                DatasetPlacementState.CONFLICT,
                controller_placement=self._placement_for(controller_record, cluster),
                target_placement=target_placement,
                reason=(
                    "Controller and target registries assign different immutable identities "
                    f"to {record.key}: {record.dataset_id} != {target_record.dataset_id}."
                ),
            )
        controller_placement = self._placement_for(controller_record, cluster)
        target_placement = (
            controller_placement
            if cluster == "local"
            else self._placement_for(target_record, cluster)
        )
        roots = self._candidate_roots(
            record,
            cluster,
            controller_placement=controller_placement,
            target_placement=target_placement,
        )
        observations: dict[str, dict[str, Any]] = {}
        try:
            for root in roots:
                observations[root] = self._operation(cluster, "inspect", root)
        except Exception as error:
            return DatasetPlacementResolution(
                record,
                cluster,
                DatasetPlacementState.UNREACHABLE,
                controller_placement=controller_placement,
                target_placement=target_placement,
                reason=f"Physical target state could not be observed: {error}",
            )
        exact = tuple(
            root
            for root, observation in observations.items()
            if self._matches_artifact(record, observation)
        )
        conflicts = tuple(
            (root, observation)
            for root, observation in observations.items()
            if observation.get("exists") and root not in exact
        )
        registered = target_placement
        indexed_roots = {
            placement.root
            for placement in (controller_placement, target_placement)
            if placement is not None
        }
        indexed_conflict = next(
            ((root, observation) for root, observation in conflicts if root in indexed_roots),
            None,
        )
        if indexed_conflict is not None or (conflicts and not exact):
            selected_conflict = indexed_conflict or conflicts[0]
            assert selected_conflict is not None
            root, observation = selected_conflict
            return DatasetPlacementResolution(
                record,
                cluster,
                DatasetPlacementState.CONFLICT,
                controller_placement=controller_placement,
                target_placement=target_placement,
                physical=observation,
                reason=(
                    f"{root} exists but its DatasetArtifact does not match "
                    f"{record.key} ({record.dataset_id})."
                ),
            )
        registered_exact = registered is not None and registered.root in exact
        controller_exact = controller_placement is not None and controller_placement.root in exact
        if (
            controller_placement is not None
            and target_placement is not None
            and controller_placement.root != target_placement.root
            and controller_exact
            and registered_exact
        ):
            return DatasetPlacementResolution(
                record,
                cluster,
                DatasetPlacementState.CONFLICT,
                controller_placement=controller_placement,
                target_placement=target_placement,
                reason=(
                    "Controller and target registries point to two different valid roots on "
                    f"{cluster!r}; LambdaForge will not choose one silently."
                ),
            )
        if exact:
            selected_root = (
                registered.root
                if registered_exact and registered is not None
                else controller_placement.root
                if controller_exact and controller_placement is not None
                else exact[0]
            )
            observation = observations[selected_root]
            placement = self._observed_placement(
                record,
                cluster,
                selected_root,
                registered or controller_placement,
            )
            combined = self._with_placement(record, placement)
            if registered_exact:
                repair = (
                    "update_controller_index"
                    if controller_placement is None or controller_placement.root != selected_root
                    else None
                )
                return DatasetPlacementResolution(
                    combined,
                    cluster,
                    DatasetPlacementState.AVAILABLE,
                    placement,
                    controller_placement,
                    target_placement,
                    observation,
                    "The target registry and immutable DatasetArtifact agree.",
                    repair,
                )
            return DatasetPlacementResolution(
                combined,
                cluster,
                DatasetPlacementState.DISCOVERED_UNREGISTERED,
                placement,
                controller_placement,
                target_placement,
                observation,
                "An exact managed DatasetArtifact exists but the target index lacks its placement.",
                "register_exact_placement",
            )
        if registered is not None or controller_placement is not None:
            missing = registered or controller_placement
            assert missing is not None
            return DatasetPlacementResolution(
                record,
                cluster,
                DatasetPlacementState.REGISTERED_BUT_MISSING,
                missing,
                controller_placement,
                target_placement,
                observations.get(missing.root, {}),
                "A placement is indexed, but no exact DatasetArtifact exists at its root.",
                "remove_stale_registration",
            )
        return DatasetPlacementResolution(
            record,
            cluster,
            DatasetPlacementState.ABSENT,
            physical=next(iter(observations.values()), {}),
            reason="No registered or bounded managed placement was found on the target.",
        )

    def add(
        self,
        manifest: str | Path,
        *,
        cluster: str = "local",
        root: str | Path | None = None,
    ) -> DatasetRecord:
        """Register an existing valid DatasetArtifact and publish its placement index."""
        record = self.registry.register_artifact(manifest, cluster=cluster, root=root)
        if cluster != "local":
            self._publish_remote(record, cluster)
        return record

    def locations(self, selector: str) -> tuple[DatasetPlacement, ...]:
        return self.show(selector).placements

    def stats(
        self,
        selector: str,
        *,
        cluster: str | None = None,
        schema: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        record, placement = self._physical_placement(selector, cluster)
        payload = self._operation(placement.cluster, "stats", placement.root)
        if schema:
            if placement.cluster != "local" and (
                schema.get("task") == "classification" or schema.get("profiler") is not None
            ):
                payload.update(self._remote_profile(placement, record, schema))
            elif schema.get("task") == "classification":
                payload.update(
                    ClassificationDatasetProfiler().profile(Path(placement.root), record, schema)
                )
            elif schema.get("profiler") is not None:
                path = str(schema["profiler"])
                module_name, separator, symbol_name = path.rpartition(".")
                if not separator:
                    raise ValueError("Dataset profiler must be a dotted class import path.")
                profiler_type = getattr(importlib.import_module(module_name), symbol_name)
                profiler = profiler_type()
                method = getattr(profiler, "profile", None)
                if not callable(method):
                    raise TypeError("Dataset profiler must expose profile(root, record, schema).")
                payload.update(method(Path(placement.root), record, schema))
        return payload

    def summary(self, selector: str, *, cluster: str | None = None) -> dict[str, Any]:
        """Return exact logical counts without hashing or walking dataset asset trees."""
        _, placement = self._physical_placement(selector, cluster)
        return self._operation(placement.cluster, "summary", placement.root)

    def members(
        self,
        selector: str,
        *,
        cluster: str | None = None,
        partitions: Mapping[str, str] | None = None,
        query: str = "",
        filters: builtins.list[dict[str, Any]] | None = None,
        facets: bool = False,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Inspect a bounded page of logical members on the selected placement."""
        _, placement = self._physical_placement(selector, cluster)
        options = json.dumps(
            {
                "partitions": dict(partitions or {}), "query": query,
                "filters": filters, "facets": facets,
                "offset": offset, "limit": limit,
            },
            separators=(",", ":"),
        )
        return self._operation(placement.cluster, "members", placement.root, options)

    def member(
        self, selector: str, member_id: str, *, cluster: str | None = None
    ) -> dict[str, Any]:
        """Inspect one exact logical member."""
        _, placement = self._physical_placement(selector, cluster)
        return self._operation(placement.cluster, "member", placement.root, member_id)

    def diff(self, left: str, right: str, *, cluster: str | None = None) -> dict[str, Any]:
        """Compare two immutable versions at one common placement."""
        if cluster is not None:
            _, left_placement = self._physical_placement(left, cluster)
            _, right_placement = self._physical_placement(right, cluster)
            return self._operation(cluster, "diff", left_placement.root, right_placement.root)
        left_record = self.show(left)
        right_record = self.show(right)
        common = sorted(
            {value.cluster for value in left_record.placements}
            & {value.cluster for value in right_record.placements},
            key=lambda value: (value != "local", value),
        )
        if not common:
            raise MissingDatasetPlacementError(
                f"{left_record.key} and {right_record.key}",
                "a shared cluster",
                tuple(sorted({value.cluster for value in left_record.placements})),
            )
        cluster = common[0]
        left_placement = self._placement(left_record, cluster)
        right_placement = self._placement(right_record, cluster)
        return self._operation(cluster, "diff", left_placement.root, right_placement.root)

    def verify(self, selector: str, *, cluster: str | None = None) -> dict[str, Any]:
        if cluster is None:
            record = self.show(selector)
            placement = self._placement(record, None)
            return self._operation(placement.cluster, "verify", placement.root, record.dataset_id)
        resolution = self.resolve_placement(selector, cluster)
        if resolution.state is DatasetPlacementState.UNREACHABLE:
            raise OfflineClusterError(cluster, resolution.reason)
        if not resolution.physically_available or resolution.placement is None:
            return {
                "valid": False,
                "dataset": resolution.record.key,
                "dataset_id": resolution.record.dataset_id,
                "cluster": cluster,
                "placement_state": resolution.state.value,
                "errors": [resolution.reason],
                "reconcile": (
                    f"lf datasets reconcile {resolution.record.key} --on {cluster}"
                    if resolution.repair
                    else None
                ),
            }
        payload = self._operation(
            cluster,
            "verify",
            resolution.placement.root,
            resolution.record.dataset_id,
        )
        verified_state = (
            resolution.state.value if payload.get("valid") else DatasetPlacementState.CONFLICT.value
        )
        payload.update(
            {
                "dataset": resolution.record.key,
                "cluster": cluster,
                "placement_state": verified_state,
                "reconcile": (
                    f"lf datasets reconcile {resolution.record.key} --on {cluster}"
                    if resolution.repair and payload.get("valid")
                    else None
                ),
            }
        )
        return payload

    def remove(self, selector: str, *, cluster: str | None = None) -> DatasetRecord | None:
        """Remove index state only; physical dataset bytes are never touched."""
        if cluster is not None and cluster != "local":
            resolution = self.resolve_placement(selector, cluster)
            if resolution.state in {
                DatasetPlacementState.CONFLICT,
                DatasetPlacementState.UNREACHABLE,
            }:
                raise UnsafeDatasetOperationError(
                    f"Registration removal refused: {resolution.reason}"
                )
            selector = resolution.record.key
            self._remove_remote(selector, cluster)
        return self.registry.discard(selector, cluster=cluster)

    def delete(
        self,
        selector: str,
        *,
        cluster: str,
        apply: bool = False,
        content_id: str | None = None,
        expected_root: str | None = None,
        expected_action: str | None = None,
    ) -> DatasetDeletionPlan:
        """Preview or converge deletion of one exact manifest-backed managed placement."""
        resolution = (
            self.resolve_placement(selector, cluster, content_id=content_id)
            if content_id is not None
            else self.resolve_placement(selector, cluster)
        )
        record = resolution.record
        placement = resolution.placement
        if expected_root is not None and (placement is None or placement.root != expected_root):
            raise UnsafeDatasetOperationError(
                "Target root changed; inspect a new deletion preview."
            )
        reasons: list[str] = []
        consumers = self._active_consumers(record, cluster)
        if consumers:
            reasons.append(
                "Active LambdaForge consumers use this exact DatasetVersion: "
                + ", ".join(consumers)
            )
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        managed_root = profile.storage.dataset_root
        action = "DELETE_PLACEMENT"
        size_bytes = placement.size_bytes if placement is not None else None
        file_count = placement.file_count if placement is not None else None
        if resolution.state is DatasetPlacementState.UNREACHABLE:
            reasons.append("The target is unreachable; absence cannot be proven.")
        elif resolution.state is DatasetPlacementState.CONFLICT:
            reasons.append(resolution.reason)
        elif resolution.state is DatasetPlacementState.DISCOVERED_UNREGISTERED:
            reasons.append(
                "The exact physical copy is not registered on the target; reconcile it before "
                "requesting deletion."
            )
        elif resolution.state is DatasetPlacementState.ABSENT:
            reasons.append("No exact managed placement was found; nothing can be deleted.")
        elif resolution.state is DatasetPlacementState.REGISTERED_BUT_MISSING:
            action = "CLEAN_STALE_REGISTRATION"
        elif managed_root is None:
            reasons.append("The target has no configured storage.dataset_root safety boundary.")
        elif placement is None or not self._inside_managed_root(placement.root, managed_root):
            reasons.append("The placement root is outside configured managed dataset storage.")
        else:
            try:
                current_stats = self._operation(cluster, "stats", placement.root)
                size_bytes = current_stats.get("size_bytes")
                file_count = current_stats.get("file_count")
            except Exception as error:
                reasons.append(f"Current placement size could not be inspected: {error}")
        safe = not reasons
        if expected_action is not None and action != expected_action:
            raise UnsafeDatasetOperationError("Placement changed; review the new deletion plan.")
        applied = False
        if apply:
            if not safe:
                raise UnsafeDatasetOperationError(
                    "Dataset deletion is unsafe: " + " ".join(reasons)
                )
            if content_id is not None:
                self._retire_exact_record(
                    selector,
                    cluster=cluster,
                    content_id=content_id,
                    delete_bytes=action == "DELETE_PLACEMENT",
                    expected_root=placement.root if placement else None,
                )
                applied = True
            elif action == "DELETE_PLACEMENT":
                assert placement is not None and managed_root is not None
                self._operation(
                    cluster,
                    "delete",
                    placement.root,
                    record.dataset_id,
                    managed_root,
                    "--apply",
                )
            if content_id is None:
                if cluster != "local":
                    self._remove_remote(record.key, cluster)
                self.registry.discard(record.key, cluster=cluster)
                applied = True
        return DatasetDeletionPlan(
            record.key,
            cluster,
            placement.root if placement is not None else "",
            size_bytes,
            file_count,
            safe,
            tuple(reasons),
            applied,
            action,
            record.dataset_id,
            resolution.state.value,
            consumers,
        )

    def delete_many(
        self,
        copies: Mapping[str, Mapping[str, str]],
        *,
        cluster: str,
        reviewed: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Apply or preview exact Dataset placements on a single explicitly chosen host."""
        self.clusters.get(cluster)
        if not copies or (reviewed is not None and set(reviewed) != set(copies)):
            raise ValueError("Select the exact Dataset copies reviewed for this deletion.")
        entries: list[dict[str, Any]] = []
        for key, copy in copies.items():
            try:
                selector, identity, root = (copy[field] for field in ("dataset", "id", "root"))
                if "@" not in selector or not identity or not root:
                    raise ValueError("This row does not identify a registered copy on the target.")
                scope = {"cluster": cluster, "dataset": selector, "id": identity, "root": root}
                action = None
                if reviewed is not None:
                    (approved,) = reviewed[key]
                    action = str(approved.get("action"))
                    if dict(approved) != {**scope, "action": action}:
                        raise UnsafeDatasetOperationError("Dataset deletion scope changed.")
                plan = self.delete(
                    selector,
                    cluster=cluster,
                    content_id=identity,
                    expected_root=root,
                    expected_action=action,
                    apply=reviewed is not None,
                )
                if not plan.safe:
                    raise UnsafeDatasetOperationError(" ".join(plan.reasons))
                entries.append(
                    {"key": key, "placements": [plan.to_dict()],
                     "deletion_scope": [{**scope, "action": plan.action}]}
                )
            except Exception as error:
                entries.append({"key": key, "error": SecretRedactor.redact(str(error))})
        return {"applied": reviewed is not None, "items": entries}

    def adopt(
        self,
        selector: str,
        *,
        cluster: str,
        content_id: str,
        apply: bool = False,
        expected_controller_id: str | None = None,
        expected_root: str | None = None,
    ) -> dict[str, Any]:
        """Choose one exact reference for future resolution, never merge divergent bytes."""
        resolution = self.resolve_placement(selector, cluster, content_id=content_id)
        if expected_root is not None and (
            resolution.placement is None or resolution.placement.root != expected_root
        ):
            raise UnsafeDatasetOperationError(
                "Source root changed; inspect a new adoption preview."
            )
        previous = self._select_record(self.registry.records(), selector)
        previous_id = previous.dataset_id if previous else None
        if expected_controller_id is not None and expected_controller_id != (previous_id or "-"):
            raise UnsafeDatasetOperationError("Reference changed; inspect a new adoption preview.")
        safe = resolution.physically_available and resolution.placement is not None
        payload = {
            "dataset": resolution.record.key,
            "cluster": cluster,
            "content_id": content_id,
            "previous_content_id": previous_id,
            "root": resolution.placement.root if resolution.placement else None,
            "action": "CHOOSE_REFERENCE",
            "reason": resolution.reason,
            "verification": "Full source checksum verification is required on apply.",
            "safe": safe,
            "applied": False,
            "notice": "Selects future controller resolution only. Other copies and past Runs "
            "are unchanged; retire unwanted copies separately by exact content ID.",
        }
        if apply:
            if not safe or resolution.placement is None:
                raise UnsafeDatasetOperationError(
                    f"Reference selection refused: {resolution.reason}"
                )
            if not self._operation(cluster, "verify", resolution.placement.root, content_id).get(
                "valid"
            ):
                raise UnsafeDatasetOperationError(
                    "Chosen reference failed exact byte verification."
                )
            latest = self.resolve_placement(selector, cluster, content_id=content_id)
            if latest.record.to_dict() != resolution.record.to_dict():
                raise UnsafeDatasetOperationError("Source changed during reference verification.")
            payload["history"] = self.registry.choose(
                resolution.record, expected_previous_id=previous_id
            )
            payload["applied"] = True
        return payload

    def retire(
        self,
        selector: str,
        *,
        cluster: str,
        content_id: str,
        apply: bool = False,
        expected_root: str | None = None,
    ) -> dict[str, Any]:
        """Explicit index-only retirement, even when another cluster has different bytes."""
        resolution = self.resolve_placement(selector, cluster, content_id=content_id)
        placement = (
            resolution.target_placement or resolution.controller_placement or resolution.placement
        )
        root = placement.root if placement else None
        if expected_root is not None and root != expected_root:
            raise UnsafeDatasetOperationError(
                "Target root changed; inspect a new retirement preview."
            )
        consumers = self._active_consumers(resolution.record, cluster)
        # Index-only retirement never follows or removes physical paths, even when
        # their manifest is corrupt. The target registry itself must be authoritative.
        safe = resolution.state is not DatasetPlacementState.UNREACHABLE and not consumers
        payload = {
            "dataset": resolution.record.key,
            "cluster": cluster,
            "content_id": content_id,
            "root": root,
            "reason": resolution.reason,
            "action": "RETIRE_EXACT_PLACEMENT",
            "safe": safe,
            "applied": False,
            "active_consumers": list(consumers),
            "notice": "Remove the selected registry placement only; retain physical bytes "
            "and immutable history. This does not free disk space.",
        }
        if apply:
            if not safe:
                raise UnsafeDatasetOperationError(
                    "Retirement refused: active consumers or unsafe "
                    f"target state ({resolution.reason})."
                )
            payload["history"] = self._retire_exact_record(
                selector,
                cluster=cluster,
                content_id=content_id,
                delete_bytes=False,
                expected_root=root,
            )
            payload["applied"] = True
        return payload

    def _retire_exact_record(
        self,
        selector: str,
        *,
        cluster: str,
        content_id: str,
        delete_bytes: bool,
        expected_root: str | None,
    ) -> str:
        # Re-observe target authority; retain controller state belonging to a different identity.
        record = self._select_record(
            self.registry.records()
            if cluster == "local"
            else self._remote_records(cluster, full=True),
            selector,
        )
        if record is None or record.dataset_id != content_id:
            raise UnsafeDatasetOperationError("Target changed before retirement.")
        selected = next((item for item in record.placements if item.cluster == cluster), None)
        if (selected.root if selected else None) != expected_root:
            raise UnsafeDatasetOperationError("Target root changed before retirement.")
        if self._active_consumers(record, cluster):
            raise UnsafeDatasetOperationError(
                "Dataset gained active consumers; retry after they stop."
            )
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        managed = profile.storage.dataset_root
        if cluster == "local":
            return self.registry.retire(
                record.to_dict(), cluster=cluster, delete_bytes=delete_bytes, managed_root=managed
            )
        # Ship the native registry implementation, as immutable worker environments may predate it.
        helper = Path(__file__).with_name("DatasetRegistry.py").read_text(encoding="utf-8")
        transport = self.factory.transport(profile)
        result = transport.run(
            (
                *profile.command_prefix,
                self._python(cluster, transport),
                "-c",
                helper,
                "retire-exact",
                str(PurePosixPath(profile.storage.state_root) / "datasets.json"),
                json.dumps(record.to_dict()),
                cluster,
                "1" if delete_bytes else "0",
                managed or "",
            ),
            timeout=3600,
        )
        if result.returncode:
            raise UnsafeDatasetOperationError("Target retirement failed: " + result.stderr[-2000:])
        known = self._select_record(self.registry.records(), selector)
        if known is not None and known.dataset_id == content_id:
            try:
                self.registry.retire(known.to_dict(), cluster=cluster)
            except Exception as error:
                raise UnsafeDatasetOperationError(
                    "Target retirement completed, but controller index cleanup failed. "
                    "Inspect both inventories before any further action; remote archive: "
                    f"{result.stdout.strip()}. Cause: {error}"
                ) from error
        return result.stdout.strip()

    def delete_version(self, selector: str, *, apply: bool = False) -> dict[str, Any]:
        """Preview or remove every placement and then forget one logical DatasetVersion.

        The operation deliberately converges when a registered placement directory was
        already removed outside LambdaForge.  Reachability, immutable identity and active
        consumers are still checked for every remaining placement before any mutation.
        """
        try:
            record = self.show(selector)
        except UnknownDatasetError:
            return {
                "dataset": selector,
                "safe": True,
                "applied": bool(apply),
                "already_deleted": True,
                "placements": [],
                "action": "NOOP",
            }
        plans = [
            self.delete(record.key, cluster=value.cluster, apply=False)
            for value in record.placements
        ]
        safe = all(plan.safe for plan in plans)
        if not record.placements:
            safe = True
        payload = {
            "dataset": record.key,
            "dataset_id": record.dataset_id,
            "safe": safe,
            "applied": False,
            "already_deleted": False,
            "action": "DELETE_DATASET_VERSION",
            "placements": [plan.to_dict() for plan in plans],
            "will_remove": [
                "every safe managed placement listed below",
                "controller and target registry entries for this exact DatasetVersion",
            ],
            "will_preserve": [
                "consumer project files",
                "other DatasetVersions and unrelated managed data",
            ],
        }
        if apply:
            if not safe:
                reasons = [reason for plan in plans for reason in plan.reasons]
                raise UnsafeDatasetOperationError(
                    "DatasetVersion deletion is unsafe: " + " ".join(reasons)
                )
            for plan in plans:
                self.delete(record.key, cluster=plan.cluster, apply=True)
                if plan.cluster != "local":
                    self._forget_remote(record.key, plan.cluster)
            self.registry.discard(record.key)
            payload["applied"] = True
        return payload

    def reconcile(self, selector: str, *, cluster: str, apply: bool = False) -> dict[str, Any]:
        """Preview or apply only identity-preserving placement-index repairs."""
        resolution = self.resolve_placement(selector, cluster)
        state = resolution.state
        action = "NOOP"
        safe = True
        if state is DatasetPlacementState.AVAILABLE and resolution.repair:
            action = "UPDATE_CONTROLLER_INDEX"
        elif state is DatasetPlacementState.DISCOVERED_UNREGISTERED:
            action = "REGISTER_EXACT_PLACEMENT"
        elif state is DatasetPlacementState.REGISTERED_BUT_MISSING:
            action = "REMOVE_STALE_REGISTRATION"
        elif (
            state is DatasetPlacementState.CONFLICT
            and resolution.repair == "remove_stale_conflicting_registration"
        ):
            action = "REMOVE_STALE_CONFLICTING_REGISTRATION"
        elif state in {DatasetPlacementState.CONFLICT, DatasetPlacementState.UNREACHABLE}:
            action = "REFUSE"
            safe = False
        elif state is DatasetPlacementState.ABSENT:
            action = "NOOP"
        if apply and not safe:
            raise UnsafeDatasetOperationError(
                f"Dataset reconciliation is unsafe: {resolution.reason}"
            )
        applied = False
        if apply and action in {"UPDATE_CONTROLLER_INDEX", "REGISTER_EXACT_PLACEMENT"}:
            if resolution.placement is None:
                raise UnsafeDatasetOperationError(
                    "Reconciliation has no exact manifest-backed placement to register."
                )
            if action == "REGISTER_EXACT_PLACEMENT" and cluster != "local":
                self._publish_remote(resolution.record, cluster)
            self.registry.register(resolution.record)
            applied = True
        elif apply and action == "REMOVE_STALE_REGISTRATION":
            if cluster != "local":
                self._remove_remote(resolution.record.key, cluster)
            self.registry.discard(resolution.record.key, cluster=cluster)
            applied = True
        elif apply and action == "REMOVE_STALE_CONFLICTING_REGISTRATION":
            if cluster == "local":
                raise UnsafeDatasetOperationError(
                    "A conflicting local registration cannot be repaired as remote stale state."
                )
            self._forget_remote(resolution.record.key, cluster)
            self.registry.discard(resolution.record.key, cluster=cluster)
            applied = True
        return {
            "dataset": resolution.record.key,
            "dataset_id": resolution.record.dataset_id,
            "cluster": cluster,
            "state": state.value,
            "safe": safe,
            "reason": resolution.reason,
            "action": action,
            "root": (
                resolution.placement.root
                if resolution.placement is not None
                else resolution.target_placement.root
                if resolution.target_placement is not None
                else None
            ),
            "applied": applied,
            "why_safe": (
                "The controller, target and physical manifest use the same immutable dataset_id."
                if safe
                and action
                not in {
                    "NOOP",
                    "REMOVE_STALE_REGISTRATION",
                    "REMOVE_STALE_CONFLICTING_REGISTRATION",
                }
                else "Only stale index metadata is removed; dataset bytes are not touched."
                if safe
                and action in {"REMOVE_STALE_REGISTRATION", "REMOVE_STALE_CONFLICTING_REGISTRATION"}
                else None
            ),
        }

    def lineage(self, selector: str) -> dict[str, Any]:
        record = self.show(selector)
        return {
            "dataset": record.key,
            "inputs": list(record.lineage),
            "producer": dict(record.producer),
            "graph": dict(record.lineage_graph),
            "build_id": record.build_id,
        }

    def materialize(
        self,
        selector: str,
        *,
        cluster: str,
        strategy: str = "auto",
        apply: bool = False,
    ) -> DatasetMaterializationPlan:
        """Plan NOOP/RECONCILE/REPLICATE for an existing immutable version."""
        if strategy not in {"auto", "replicate"}:
            raise ValueError("Dataset materialization strategy must be auto or replicate.")
        try:
            resolution = self.resolve_placement(selector, cluster)
        except (KeyError, UnknownDatasetError) as error:
            try:
                reference = self.show(selector)
            except UnknownDatasetError:
                raise UnknownDatasetError(
                    str(selector), tuple(record.key for record in self.list())
                ) from error
            resolution = self.resolve_placement(selector, cluster, reference=reference)
        record = resolution.record
        if resolution.state is DatasetPlacementState.UNREACHABLE:
            raise OfflineClusterError(cluster, resolution.reason)
        if resolution.state is DatasetPlacementState.CONFLICT:
            next_step = (
                f" Run 'lf datasets reconcile {resolution.record.key} --on {cluster} --apply' "
                "first."
                if resolution.repair == "remove_stale_conflicting_registration"
                else ""
            )
            raise UnsafeDatasetOperationError(
                "Dataset materialization refused because target state conflicts: "
                + resolution.reason
                + next_step
            )
        if resolution.state is DatasetPlacementState.AVAILABLE:
            return DatasetMaterializationPlan(
                record.key,
                cluster,
                "NOOP",
                reason="The target index and exact physical DatasetArtifact agree.",
                content_id=record.dataset_id,
                applied=apply,
            )
        if resolution.state is DatasetPlacementState.DISCOVERED_UNREGISTERED:
            plan = DatasetMaterializationPlan(
                record.key,
                cluster,
                "RECONCILE",
                reason=(
                    "The exact physical DatasetArtifact already exists; repair placement indexes "
                    "instead of copying or rebuilding bytes."
                ),
                content_id=record.dataset_id,
                applied=apply,
            )
            if apply:
                self.reconcile(record.key, cluster=cluster, apply=True)
            return plan
        source = next(
            iter(
                sorted(
                    (placement for placement in record.placements if placement.cluster != cluster),
                    key=lambda value: value.cluster,
                )
            ),
            None,
        )
        if strategy == "build":
            raise ValueError(
                "Dataset BUILD is performed by 'lf run WORK.yaml' and "
                "self.outputs.dataset(...); materialize only places an existing version."
            )
        if source is None:
            raise RuntimeError("Dataset has neither a placement nor a usable producer.")
        return self.replicate(record.key, source=source.cluster, destination=cluster, apply=apply)

    def replicate(
        self,
        selector: str,
        *,
        source: str,
        destination: str,
        apply: bool = False,
        route: str = "auto",
        progress: Callable[[Mapping[str, Any]], None] | None = None,
        expected_content_id: str | None = None,
        site_password: str | None = None,
    ) -> DatasetMaterializationPlan:
        if route not in {"auto", "direct", "relay"}:
            raise ValueError("Dataset transfer route must be auto, direct or relay.")
        if progress:
            progress(
                {"phase": "resolving", "message": "Inspecting source and destination indexes."}
            )
        resolution = self.resolve_placement(selector, source)
        if resolution.state is DatasetPlacementState.UNREACHABLE:
            raise OfflineClusterError(source, resolution.reason)
        if not resolution.physically_available or resolution.placement is None:
            raise UnsafeDatasetOperationError(
                f"Dataset source {source!r} is {resolution.state.value}: {resolution.reason}"
            )
        record = resolution.record
        if expected_content_id is not None and record.dataset_id != expected_content_id:
            raise UnsafeDatasetOperationError(
                "Selected Dataset content identity changed; replication refused."
            )
        placement = resolution.placement
        target_resolution = self.resolve_placement(record.key, destination, reference=record)
        if target_resolution.state is DatasetPlacementState.UNREACHABLE:
            raise OfflineClusterError(destination, target_resolution.reason)
        if target_resolution.state is DatasetPlacementState.CONFLICT:
            next_step = (
                f" Run 'lf datasets reconcile {record.key} --on {destination} --apply' first."
                if target_resolution.repair == "remove_stale_conflicting_registration"
                else ""
            )
            raise UnsafeDatasetOperationError(
                "Dataset replication refused because target state conflicts: "
                + target_resolution.reason
                + next_step
            )
        if target_resolution.state is DatasetPlacementState.AVAILABLE:
            if apply:
                assert target_resolution.placement is not None
                verification = self._operation(
                    destination, "verify", target_resolution.placement.root, record.dataset_id
                )
                if not verification.get("valid"):
                    raise UnsafeDatasetOperationError(
                        "Existing destination failed checksum verification."
                    )
                self.registry.register(target_resolution.record)
            return DatasetMaterializationPlan(
                record.key,
                destination,
                "NOOP",
                source,
                estimated_bytes=placement.size_bytes,
                reason="The destination already has the exact immutable DatasetArtifact.",
                content_id=record.dataset_id,
                applied=apply,
            )
        if target_resolution.state is DatasetPlacementState.DISCOVERED_UNREGISTERED:
            plan = DatasetMaterializationPlan(
                record.key,
                destination,
                "RECONCILE",
                source,
                reason="Exact bytes already exist; only the placement indexes need repair.",
                content_id=record.dataset_id,
                applied=apply,
            )
            if apply:
                assert target_resolution.placement is not None
                if not self._operation(
                    destination, "verify", target_resolution.placement.root, record.dataset_id
                ).get("valid"):
                    raise UnsafeDatasetOperationError(
                        "Existing unregistered destination failed checksum verification."
                    )
                if destination != "local":
                    self._publish_remote(target_resolution.record, destination)
                self.registry.register(target_resolution.record)
            return plan
        from lambdaforge.data.DatasetTransferRouting import select_route

        target = self.clusters.get(destination)
        assert target.storage is not None
        selected_route, route_diagnostics = select_route(
            self,
            source,
            destination,
            route,
            source_root=placement.root,
            target_options={"root": target.storage.dataset_root, "record": record.to_dict()},
            site_password=site_password,
        )
        needs_relay = selected_route == "controller-stream"
        if apply and needs_relay and route != "relay":
            raise UnsafeDatasetOperationError(
                "Controller relay requires explicit consent. Review the route diagnostics and "
                "keep your PC online; retry with --route relay only if accepted."
            )
        plan = DatasetMaterializationPlan(
            record.key,
            destination,
            "REPLICATE",
            source,
            estimated_bytes=placement.size_bytes,
            reason="Explicit placement replication.",
            requires_controller_online=selected_route not in {"direct-ssh", "direct-ssh-pull"},
            transfer_route=selected_route,
            compression="tar-gzip-3",
            content_id=record.dataset_id,
            applied=apply,
            route_diagnostics=route_diagnostics,
            data_path=(source, "controller", destination) if needs_relay else (source, destination),
            execution_host=destination
            if selected_route == "direct-ssh-pull"
            else source
            if selected_route == "direct-ssh"
            else "local",
            relay_consent_required=needs_relay and route != "relay",
            stages=tuple(
                {"phase": phase}
                for phase in ("verify-source", "transfer", "verify-destination", "register")
            ),
        )
        if apply:
            if site_password is not None:
                raise ValueError(
                    "Use enqueue_replication for password-authenticated direct transfers."
                )
            self._replicate(record, placement, destination, route=selected_route, progress=progress)
        return plan

    def replication_preview(self, selector: str, **options: Any) -> DatasetMaterializationPlan:
        """Preview durable replication, including whether its host is the controller PC."""
        from lambdaforge.data.DatasetReplicationService import DatasetReplicationService

        return DatasetReplicationService(self).preview(selector, **options)

    def replication_ssh_trust(
        self,
        initiator: str,
        peer: str,
        *,
        apply: bool = False,
        fingerprints: builtins.list[str] | None = None,
        expected_file: str | None = None,
    ) -> dict[str, Any]:
        """Preview first-use peer host keys; explicit approval adds only unchanged offered keys.

        Keyscan is not authentication. Verify fingerprints through a trusted channel first.
        This never replaces existing keys, grants login or launches a Dataset transfer.
        """
        from lambdaforge.controlplane.SiteSshTrustService import SiteSshTrustService

        return SiteSshTrustService(self).inspect(
            initiator, peer, apply=apply, fingerprints=fingerprints, expected_file=expected_file
        )

    def enqueue_replication(self, selector: str, **options: Any) -> DatasetMaterializationPlan:
        """Start a durable operational Job; closing the UI does not stop replication."""
        from lambdaforge.data.DatasetReplicationService import DatasetReplicationService

        return DatasetReplicationService(self).enqueue(selector, **options)

    def replications(self, selector: str | None = None) -> builtins.list[dict[str, Any]]:
        """Read the bounded native replication Job history for this project."""
        from lambdaforge.data.DatasetReplicationService import DatasetReplicationService

        return DatasetReplicationService(self).list(selector)

    def replication_status(self, job_id: str) -> dict[str, Any]:
        """Reconnect to an exact replication Job and reconcile verified placement metadata."""
        from lambdaforge.data.DatasetReplicationService import DatasetReplicationService

        return DatasetReplicationService(self).status(job_id)

    def _transfer_route(self, source: str, destination: str, route: str) -> str:
        """Probe site SSH without credentials forwarding or any dataset mutation."""
        from lambdaforge.data.DatasetTransferRouting import select_route

        return select_route(self, source, destination, route)[0]

    @staticmethod
    def _site_ssh(target: Any, command: tuple[str, ...]) -> tuple[str, ...]:
        return (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "IdentityAgent=none",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-p",
            str(target.port),
            f"{target.user}@{target.host}" if target.user else str(target.host),
            "--",
            shlex.join(command),
        )

    def _remote_profile(
        self,
        placement: DatasetPlacement,
        record: DatasetRecord,
        schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run an installed project profiler beside remote bytes in the managed environment."""
        profile = self.clusters.get(placement.cluster)
        transport = self.factory.transport(profile)
        python = self._python(placement.cluster, transport)
        code = (
            "import json,sys; "
            "from pathlib import Path; "
            "from lambdaforge.data import ClassificationDatasetProfiler,DatasetRecord; "
            "import importlib; "
            "schema=json.loads(sys.argv[2]); "
            "record=DatasetRecord.from_mapping(json.loads(sys.argv[3])); "
            "path=str(schema.get('profiler','')); "
            "module,name=path.rsplit('.',1) if path else ('',''); "
            "profiler=(ClassificationDatasetProfiler() if schema.get('task')=='classification' "
            "else getattr(importlib.import_module(module),name)()); "
            "print(json.dumps(profiler.profile(Path(sys.argv[1]),record,schema),default=str))"
        )
        result = transport.run(
            (
                *profile.command_prefix,
                python,
                "-c",
                code,
                placement.root,
                json.dumps(dict(schema), separators=(",", ":")),
                json.dumps(record.to_dict(), separators=(",", ":")),
            )
        )
        if result.returncode:
            raise RuntimeError(f"Remote dataset profiler failed: {result.stderr}")
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            raise TypeError("Remote dataset profiler must return a JSON object.")
        return payload

    def _replicate(
        self,
        record: DatasetRecord,
        source: DatasetPlacement,
        destination: str,
        *,
        route: str | None = None,
        progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        import time
        from dataclasses import replace

        target = self.clusters.get(destination)
        assert target.storage is not None
        if destination == "local" and target.storage.dataset_root is None:
            target = replace(
                target,
                storage=replace(
                    target.storage,
                    dataset_root=str(self.registry.path.parent / "datasets" / "published"),
                ),
            )
        assert target.storage is not None
        if target.transport == "local" and target.storage.dataset_root is not None:
            target = replace(
                target,
                storage=replace(
                    target.storage,
                    dataset_root=str(Path(target.storage.dataset_root).expanduser().absolute()),
                ),
            )
        assert target.storage is not None
        if target.storage.dataset_root is None:
            raise LambdaForgeError(
                diagnostic(
                    ErrorCategory.CONFIGURATION,
                    f"Cannot replicate {record.key!r} to {destination!r}.",
                    "The target cluster has no permanent dataset storage location.",
                    reason=(
                        "Dataset placements are immutable scientific data and cannot be "
                        "published into the reconstructible cache or transient job workspace."
                    ),
                    impact=("No dataset bytes were copied and no placement was registered.",),
                    fixes=(
                        "Configure storage.dataset_root as a persistent, writable cluster path.",
                    ),
                    commands=(
                        (
                            "Configure dataset storage",
                            "lf clusters set "
                            f"{shlex.quote(destination)} storage.dataset_root "
                            "/persistent/path/to/datasets",
                        ),
                        (
                            "Retry after configuring",
                            shlex.join(
                                (
                                    "lf",
                                    "datasets",
                                    "replicate",
                                    record.key,
                                    "--source",
                                    source.cluster,
                                    "--destination",
                                    destination,
                                    "--apply",
                                )
                            ),
                        ),
                    ),
                    context={
                        "dataset": record.key,
                        "source_cluster": source.cluster,
                        "target_cluster": destination,
                        "storage.dataset_root": "not configured",
                    },
                    operation="dataset replication preflight",
                )
            )
        target_root = str(
            PurePosixPath(target.storage.dataset_root)
            / record.name
            / record.version
            / record.dataset_id.removeprefix("sha256:")[:16]
        )
        selected_route = route or self._transfer_route(source.cluster, destination, "auto")
        origin = self.clusters.get(source.cluster)
        sender = self.factory.transport(origin)
        receiver = self.factory.transport(target)
        source_python = (
            origin.python if origin.transport == "local" else self._python(source.cluster, sender)
        )
        target_python = (
            target.python if target.transport == "local" else self._python(destination, receiver)
        )
        helper = Path(__file__).with_name("DatasetTransfer.py").read_text(encoding="utf-8")
        options = json.dumps(
            {
                "root": target.storage.dataset_root,
                "record": record.to_dict(),
                "cluster": destination,
                "registry": str(self.registry.path)
                if destination == "local"
                else str(PurePosixPath(target.storage.state_root) / "datasets.json"),
                "storage": target.storage.to_dict(),
            }
        )
        receive_command = (*target.command_prefix, target_python, "-c", helper, "receive", options)
        if progress:
            progress(
                {
                    "phase": "verify-source",
                    "route": selected_route,
                    "message": "Verifying source, then transferring compressed Dataset bytes.",
                }
            )
        if selected_route == "direct-ssh":
            result = sender.run(
                (
                    *origin.command_prefix,
                    source_python,
                    "-c",
                    helper,
                    "direct",
                    source.root,
                    record.dataset_id,
                    json.dumps(self._site_ssh(target, receive_command)),
                ),
                timeout=86400,
            )
            if result.returncode:
                raise RuntimeError("Direct Dataset replication failed: " + result.stderr[-3000:])
            response = json.loads(result.stdout)
        elif selected_route == "direct-ssh-pull":
            result = receiver.run(
                (
                    *target.command_prefix,
                    target_python,
                    "-c",
                    helper,
                    "pull",
                    options,
                    json.dumps(
                        self._site_ssh(
                            origin,
                            (
                                *origin.command_prefix,
                                source_python,
                                "-c",
                                helper,
                                "pack",
                                source.root,
                                record.dataset_id,
                            ),
                        )
                    ),
                ),
                timeout=86400,
            )
            if result.returncode:
                raise RuntimeError("Direct Dataset pull failed: " + result.stderr[-3000:])
            response = json.loads(result.stdout)
        else:
            transferred = 0
            last_update = 0.0
            with (
                receiver.stream(receive_command) as sink,
                sender.stream(
                    (
                        *origin.command_prefix,
                        source_python,
                        "-c",
                        helper,
                        "pack",
                        source.root,
                        record.dataset_id,
                    )
                ) as content,
            ):
                # pack publishes its bounded header only *after* source verification. Until
                # it arrives, zero transferred bytes is verification, not a fabricated stall.
                header = content.stdout.readline(65537)
                if not header or len(header) > 65536:
                    content.wait()
                    raise ValueError("Missing/oversized source transfer header.")
                try:
                    sink.stdin.write(header)
                except (EOFError, OSError) as error:
                    raise RuntimeError(
                        f"Transfer receiver {destination} failed during transfer: "
                        f"{type(error).__name__}: "
                        f"{error}; receiver={sink.diagnostics()}; sender={content.diagnostics()}. "
                        "SSH EOF alone cannot distinguish network loss from receiver exit."
                    ) from error
                while chunk := content.stdout.read(1024 * 1024):
                    try:
                        sink.stdin.write(chunk)
                    except (EOFError, OSError) as error:
                        raise RuntimeError(
                            f"Transfer receiver {destination} failed during transfer after "
                            f"{transferred} compressed bytes: {type(error).__name__}: {error}; "
                            f"receiver={sink.diagnostics()}; sender={content.diagnostics()}. "
                            "SSH EOF alone cannot distinguish network loss from receiver exit."
                        ) from error
                    transferred += len(chunk)
                    now = time.monotonic()
                    if progress and now - last_update >= 1.0:
                        progress(
                            {
                                "phase": "transfer",
                                "route": selected_route,
                                "compressed_bytes": transferred,
                                "message": "Streaming compressed Dataset bytes.",
                            }
                        )
                        last_update = now
                content.wait()
                sink.finish_input()
                if progress:
                    progress(
                        {
                            "phase": "verify-destination",
                            "compressed_bytes": transferred,
                            "message": "Verifying checksums and registering the destination.",
                        }
                    )
                acknowledgement = sink.stdout.read(65537)
                sink.wait()
                if len(acknowledgement) > 65536:
                    raise ValueError(
                        "Dataset replication acknowledgement exceeds its metadata bound."
                    )
                response = json.loads(acknowledgement)
        if response.get("root") != target_root or not response.get("verified"):
            raise ValueError("Dataset replication returned an invalid destination acknowledgement.")
        placement = DatasetPlacement.from_mapping(response["placement"])
        if (
            placement.cluster != destination
            or placement.root != target_root
            or not placement.verified
        ):
            raise ValueError("Dataset replication returned mismatched placement metadata.")
        updated = replace(record, placements=(*record.placements, placement))
        if progress:
            progress(
                {
                    "phase": "publication",
                    "route": selected_route,
                    "message": "Registering the exact verified destination placement.",
                }
            )
        self.registry.register(updated)
        if progress:
            progress(
                {
                    "phase": "completed",
                    "route": selected_route,
                    "message": "Dataset verified and registered; ready for typed Work inputs.",
                }
            )

    @staticmethod
    def _immutable_target_error(
        record: DatasetRecord, destination: str, target_root: str
    ) -> LambdaForgeError:
        return LambdaForgeError(
            diagnostic(
                ErrorCategory.OPERATION_REFUSED,
                f"Refusing to overwrite dataset {record.key!r}.",
                "The target path already contains different or invalid bytes.",
                reason=(
                    "A published dataset version is immutable; replacing its bytes would make "
                    "past experiments ambiguous and break its content identity."
                ),
                impact=("The existing target and the registered dataset were left unchanged.",),
                fixes=(
                    "Verify the existing placement and publish changed content as a new version.",
                ),
                commands=(
                    (
                        "Verify registered placement",
                        f"lf datasets verify {shlex.quote(record.key)} --on "
                        f"{shlex.quote(destination)}",
                    ),
                    ("Inspect version", f"lf datasets show {shlex.quote(record.key)}"),
                ),
                context={
                    "dataset": record.key,
                    "target_cluster": destination,
                    "target_path": target_root,
                    "expected_dataset_id": record.dataset_id,
                },
                operation="dataset replication publish",
            )
        )

    def _remote_records(self, cluster: str, *, full: bool = False) -> tuple[DatasetRecord, ...]:
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        transport = self.factory.transport(profile)
        python = profile.python
        registry_path = str(PurePosixPath(profile.storage.state_root) / "datasets.json")
        try:
            result = transport.run(
                (
                    *profile.command_prefix,
                    python,
                    "-I",
                    "-S",
                    "-c",
                    DatasetRegistry.inventory_read_script(),
                    registry_path,
                ),
                timeout=30.0,
            )
        except (OSError, TimeoutError) as error:
            raise OfflineClusterError(cluster, str(error)) from error
        if result.returncode:
            if "DatasetRegistryCorruptionError" in result.stderr:
                raise DatasetRegistryCorruptionError(
                    registry_path, result.stderr.strip(), cluster=cluster
                )
            raise DatasetResolutionError(
                f"Dataset inventory on {cluster!r} failed without proving absence.\n"
                f"Reason: {result.stderr.strip()}"
            )
        try:
            inventory = DatasetRegistry.decode_inventory(result.stdout, source=registry_path)
        except DatasetRegistryCorruptionError as error:
            raise DatasetRegistryCorruptionError(
                registry_path, str(error), cluster=cluster
            ) from error
        records = []
        for record in inventory:
            placements = tuple(
                placement for placement in record.placements if placement.cluster == cluster
            )
            records.append(record if full else self._with_placements(record, placements))
        return tuple(records)

    def _publish_remote(self, record: DatasetRecord, cluster: str) -> None:
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        transport = self.factory.transport(profile)
        remote_path = PurePosixPath(profile.storage.state_root) / "datasets.json"
        python = self._python(cluster, transport)
        placement = self._placement_for(record, cluster)
        if placement is None:
            raise ValueError(f"Dataset {record.key} has no placement for {cluster} to publish.")
        target_record = self._with_placements(record, (placement,))
        with tempfile.TemporaryDirectory(prefix="lambdaforge-dataset-record-") as temporary:
            record_path = Path(temporary) / "record.json"
            record_path.write_text(
                json.dumps(target_record.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            staged = (
                PurePosixPath(profile.storage.state_root)
                / f"dataset-{os.getpid()}-{uuid4().hex}.json"
            )
            transport.run(("mkdir", "-p", profile.storage.state_root))
            transport.put(record_path, str(staged))
            code = (
                "import json,sys; from lambdaforge.data import DatasetRecord,DatasetRegistry; "
                "value=json.load(open(sys.argv[1],encoding='utf-8')); "
                "DatasetRegistry(sys.argv[2]).register(DatasetRecord.from_mapping(value))"
            )
            result = transport.run(
                (*profile.command_prefix, python, "-c", code, str(staged), str(remote_path))
            )
            transport.run(("rm", "-f", str(staged)))
            if result.returncode:
                raise RuntimeError(f"Could not publish remote dataset placement: {result.stderr}")

    def _remove_remote(self, selector: str, cluster: str) -> None:
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        transport = self.factory.transport(profile)
        registry = str(PurePosixPath(profile.storage.state_root) / "datasets.json")
        code = (
            "import sys; from lambdaforge.data import DatasetRegistry; "
            "DatasetRegistry(sys.argv[1]).discard(sys.argv[2],cluster=sys.argv[3])"
        )
        result = transport.run(
            (
                *profile.command_prefix,
                self._python(cluster, transport),
                "-c",
                code,
                registry,
                selector,
                cluster,
            ),
            timeout=30.0,
        )
        if result.returncode:
            raise RuntimeError(f"Could not remove remote dataset registration: {result.stderr}")

    def _forget_remote(self, selector: str, cluster: str) -> None:
        """Idempotently remove the logical record after all target placements are gone."""
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        transport = self.factory.transport(profile)
        registry = str(PurePosixPath(profile.storage.state_root) / "datasets.json")
        code = (
            "import sys; from lambdaforge.data import DatasetRegistry; "
            "DatasetRegistry(sys.argv[1]).discard(sys.argv[2])"
        )
        result = transport.run(
            (
                *profile.command_prefix,
                self._python(cluster, transport),
                "-c",
                code,
                registry,
                selector,
            ),
            timeout=30.0,
        )
        if result.returncode:
            raise RuntimeError(f"Could not forget remote dataset registration: {result.stderr}")

    def _operation(
        self, cluster: str, operation: str, root: str, *arguments: str
    ) -> dict[str, Any]:
        if cluster == "local":
            if operation in {"compare", "publish-candidate"}:
                return DatasetOperations.reconstruction_operation(operation, root, arguments)
            if operation == "inspect":
                return DatasetOperations.inspect(root)
            if operation == "summary":
                return DatasetOperations.summary(root)
            if operation == "stats":
                return DatasetOperations.stats(root)
            if operation == "verify":
                return DatasetOperations.verify(root, arguments[0])
            if operation == "delete":
                return DatasetOperations.delete(
                    root,
                    arguments[0],
                    managed_root=arguments[1],
                    apply="--apply" in arguments[2:],
                )
            if operation == "members":
                options = json.loads(arguments[0]) if arguments else {}
                return DatasetOperations.members(
                    root,
                    partitions=options.get("partitions"),
                    query=options.get("query", ""),
                    filters=options.get("filters"), facets=options.get("facets", False),
                    offset=int(options.get("offset", 0)),
                    limit=int(options.get("limit", 100)),
                )
            if operation == "member":
                return DatasetOperations.member(root, arguments[0])
            if operation == "diff":
                return DatasetOperations.diff(root, arguments[0])
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        transport = self.factory.transport(profile)
        if operation in {"inspect", "member", "members", "summary"}:
            from lambdaforge.data.DatasetMetadataReader import DatasetMetadataReader

            return DatasetMetadataReader(profile, transport).read(operation, root, *arguments)
        try:
            result = transport.run(
                (
                    *profile.command_prefix,
                    self._python(cluster, transport),
                    "-m",
                    "lambdaforge.data.DatasetOperations",
                    operation,
                    root,
                    *arguments,
                )
            )
        except (OSError, TimeoutError) as error:
            raise OfflineClusterError(cluster, str(error)) from error
        if result.returncode:
            raise RuntimeError(f"Remote dataset {operation} failed: {result.stderr}")
        return json.loads(result.stdout)

    def _active_consumers(self, record: DatasetRecord, cluster: str) -> tuple[str, ...]:
        jobs = JobService(self.clusters, factory=self.factory).list(refresh=False)
        active = []
        for job in jobs:
            transfer = job.metadata.get("dataset_replication", {})
            if job.cluster != cluster and cluster not in (
                transfer.get("source"),
                transfer.get("destination"),
            ):
                continue
            if job.state.terminal:
                continue
            references = tuple(str(value) for value in job.metadata.get("datasets", ()))
            identities = tuple(str(value) for value in job.metadata.get("dataset_ids", ()))
            exact = record.key in references or record.dataset_id in identities
            legacy = record.name in references and not any("@" in value for value in references)
            if exact or legacy:
                active.append(job.job_id)
        return tuple(active)

    def _physical_placement(
        self, selector: str, cluster: str | None
    ) -> tuple[DatasetRecord, DatasetPlacement]:
        if cluster is None:
            record = self.show(selector)
            return record, self._placement(record, None)
        resolution = self.resolve_placement(selector, cluster)
        if resolution.state is DatasetPlacementState.UNREACHABLE:
            raise OfflineClusterError(cluster, resolution.reason)
        if not resolution.physically_available or resolution.placement is None:
            raise UnsafeDatasetOperationError(
                f"Dataset {resolution.record.key} on {cluster!r} is "
                f"{resolution.state.value}: {resolution.reason}"
            )
        return resolution.record, resolution.placement

    @staticmethod
    def _inside_managed_root(root: str, managed_root: str) -> bool:
        candidate = PurePosixPath(root)
        allowed = PurePosixPath(managed_root)
        return candidate != allowed and candidate.is_relative_to(allowed)

    @staticmethod
    def _select_record(records: tuple[DatasetRecord, ...], selector: str) -> DatasetRecord | None:
        matches = tuple(
            record
            for record in records
            if record.key == selector or ("@" not in selector and record.name == selector)
        )
        if len(matches) > 1:
            raise AmbiguousDatasetVersionError(
                selector, tuple(sorted(record.version for record in matches))
            )
        return matches[0] if matches else None

    @staticmethod
    def _placement_for(record: DatasetRecord | None, cluster: str) -> DatasetPlacement | None:
        if record is None:
            return None
        return next(
            (placement for placement in record.placements if placement.cluster == cluster),
            None,
        )

    def _candidate_roots(
        self,
        record: DatasetRecord,
        cluster: str,
        *,
        controller_placement: DatasetPlacement | None,
        target_placement: DatasetPlacement | None,
    ) -> tuple[str, ...]:
        roots: list[str] = []
        for placement in (target_placement, controller_placement):
            if placement is not None and placement.root not in roots:
                roots.append(placement.root)
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        if profile.storage.dataset_root is not None:
            expected = str(
                PurePosixPath(profile.storage.dataset_root)
                / record.name
                / record.version
                / record.dataset_id.removeprefix("sha256:")[:16]
            )
            if expected not in roots:
                roots.append(expected)
        return tuple(roots)

    @staticmethod
    def _matches_artifact(record: DatasetRecord, observation: Mapping[str, Any]) -> bool:
        return bool(
            observation.get("manifest_valid")
            and observation.get("name") == record.name
            and str(observation.get("version")) == record.version
            and observation.get("dataset_id") == record.dataset_id
            and observation.get("content_id", record.dataset_id) == record.dataset_id
        )

    @staticmethod
    def _observed_placement(
        record: DatasetRecord,
        cluster: str,
        root: str,
        previous: DatasetPlacement | None,
    ) -> DatasetPlacement:
        del record
        return DatasetPlacement(
            cluster,
            root,
            previous.registered_at_utc
            if previous is not None
            else datetime.now(timezone.utc).isoformat(),
            previous.size_bytes if previous is not None else None,
            previous.file_count if previous is not None else None,
            True,
        )

    @classmethod
    def _with_placement(cls, record: DatasetRecord, placement: DatasetPlacement) -> DatasetRecord:
        values = {
            item.cluster: item for item in record.placements if item.cluster != placement.cluster
        }
        values[placement.cluster] = placement
        return cls._with_placements(record, tuple(values[key] for key in sorted(values)))

    @staticmethod
    def _with_placements(
        record: DatasetRecord, placements: tuple[DatasetPlacement, ...]
    ) -> DatasetRecord:
        return DatasetRecord(
            record.name,
            record.version,
            record.dataset_id,
            record.sample_count,
            record.splits,
            record.created_at_utc,
            placements,
            record.producer,
            record.lineage,
            record.metadata,
            record.build_id,
            record.index,
            record.partitions,
            record.target_schema,
            record.global_assets,
            record.lineage_graph,
        )

    @staticmethod
    def _placement(record: DatasetRecord, cluster: str | None) -> DatasetPlacement:
        values = record.placements
        if cluster is not None:
            values = tuple(value for value in values if value.cluster == cluster)
        if not values:
            raise MissingDatasetPlacementError(
                record.key,
                cluster or "an explicitly selected cluster",
                tuple(sorted(value.cluster for value in record.placements)),
            )
        if cluster is None and len(values) > 1:
            local = tuple(value for value in values if value.cluster == "local")
            if local:
                return local[0]
            raise ValueError("Dataset has multiple placements; select one with --on.")
        return values[0]

    def _python(self, cluster: str, transport: Any) -> str:
        profile = self.clusters.get(cluster)
        assert profile.storage is not None
        if profile.environment != "managed":
            return profile.python
        pointer = PurePosixPath(profile.storage.state_root) / "active-environment"
        result = transport.run(("cat", str(pointer)), timeout=15.0)
        if result.returncode or not result.stdout.strip():
            legacy = PurePosixPath(profile.workspace) / ".lambdaforge" / "active-environment"
            result = transport.run(("cat", str(legacy)), timeout=15.0)
        if result.returncode or not result.stdout.strip():
            raise MissingManagedEnvironmentError(cluster)
        return result.stdout.strip()
