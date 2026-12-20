"""Authoritative public service facade for Python, CLI, agents, and LambdaForge Studio."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from lambdaforge.api.errors import (
    AuthorizationError,
    ConflictError,
    NotFoundError,
    UnsupportedOperationError,
    ValidationError,
)
from lambdaforge.api.models import (
    OperationStatus,
    PageResponse,
    StudyExtensionPlan,
    StudyExtensionReceipt,
    StudyQuery,
    compute_fingerprint,
)
from lambdaforge.artifacts.models import ArtifactKind, RetentionPolicy
from lambdaforge.artifacts.service import ArtifactIntegrityError, ArtifactService
from lambdaforge.artifacts.transfers import TransferService
from lambdaforge.controlplane.ArchivePolicy import ArchivePolicy
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.JobArchiveService import ArchivePlan, ArchiveStatus
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.MonitorService import MonitorService
from lambdaforge.controlplane.OperationalHealth import OperationalHealth
from lambdaforge.controlplane.OperationalIncidents import OperationalIncidents
from lambdaforge.controlplane.ResourceService import ResourceService
from lambdaforge.data.DatasetRegistry import DatasetRegistry
from lambdaforge.data.DatasetService import DatasetService
from lambdaforge.LambdaForgeVersion import LambdaForgeVersion
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work.config import WorkConfig, WorkYamlError
from lambdaforge.work.ResultStore import ResultStore
from lambdaforge.work.runner import WorkRunner


class LambdaForgeAPI:
    """Single authoritative public service facade for LambdaForge domain operations.

    Every project-owned service (ClusterCatalog, JobStore/JobService, DatasetRegistry/
    DatasetService, ResultStore, ArtifactService, TransferService, durable operations)
    is strictly bound to the active ``ProjectContext`` without mutating process CWD.
    Multiple independent ``LambdaForgeAPI`` instances may coexist concurrently.
    """

    API_VERSION = "v1"

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        catalog: ClusterCatalog | None = None,
        results_root: str | Path | None = None,
        artifact_root: str | Path | None = None,
    ) -> None:
        self._explicit_catalog = catalog
        self._explicit_results_root = (
            Path(results_root).expanduser().resolve() if results_root else None
        )
        self._explicit_artifact_root = (
            Path(artifact_root).expanduser().resolve() if artifact_root else None
        )
        self.factory = ControlPlaneFactory()
        self._project = ProjectContext.discover(project_root)
        self._bind_project(self._project)

    def _bind_project(self, project: ProjectContext) -> None:
        """Atomically rebuild all project-scoped services for ``project``."""
        self._project = project
        self.catalog = (
            self._explicit_catalog
            if self._explicit_catalog is not None
            else ClusterCatalog.load(project=project)
        )
        self.job_store = JobStore(project=project)
        self.jobs = JobService(self.catalog, store=self.job_store, factory=self.factory)
        self.resources = ResourceService(self.catalog, self.factory)
        self.dataset_registry = DatasetRegistry(DatasetRegistry.project_path(project.root))
        self.datasets = DatasetService(
            registry=self.dataset_registry,
            clusters=self.catalog,
            factory=self.factory,
        )
        self.results = ResultStore(
            self._explicit_results_root or (project.root / ".lambdaforge" / "runs")
        )
        self.artifacts = ArtifactService(
            self._explicit_artifact_root or (project.root / ".lambdaforge" / "artifacts")
        )
        self.transfers = TransferService.from_cluster_catalog(
            self.artifacts, self.catalog, factory=self.factory
        )

    def _require_project_path(self, raw_path: str | Path, *, label: str = "path") -> Path:
        """Enforce strict project root containment without following out-of-root symlinks."""
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self._project.root / candidate
        resolved = candidate.resolve(strict=False)
        root = self._project.root.resolve()
        if resolved != root and not resolved.is_relative_to(root):
            raise AuthorizationError(
                f"Requested {label} escapes active project root {root}: {resolved}"
            )
        return resolved

    # ------------------------------------------------------------------
    # Capabilities & Project Management
    # ------------------------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
        """Report installed optional capabilities without importing heavy backends."""
        from lambdaforge.integrations.lambdamodels import is_available as lm_available
        from lambdaforge.integrations.lambdatrain import is_available as lt_available

        return {
            "api_version": self.API_VERSION,
            "lambdaforge_version": LambdaForgeVersion.CURRENT,
            "integrations": {
                "lambdatrain": lt_available(),
                "lambdamodels": lm_available(),
            },
            "features": {
                "projects": True,
                "works": True,
                "studies": True,
                "study_extensions": True,
                "lineage_retirement": True,
                "agent_memory": True,
                "clusters": True,
                "datasets": True,
                "artifacts": True,
                "transfers": True,
                "results_query": True,
                "durable_operations": True,
                "job_archive_python": True,
                "http_api": True,
                "http_auth": True,
                "tui": False,
            },
        }

    @property
    def project_root(self) -> Path:
        """Return the resolved root directory of the pinned project."""
        return self._project.root

    def project_info(self) -> dict[str, Any]:
        """Return metadata for the currently selected project."""
        pyproject = self._project.root / "pyproject.toml"
        return {
            **self._project.to_dict(),
            "has_pyproject": pyproject.is_file(),
            "has_git": (self._project.root / ".git").exists(),
            "results_root": str(self.results.root),
            "dataset_registry_path": str(self.dataset_registry.path),
            "artifacts_root": str(self.artifacts.root),
        }

    def select_project(self, root: str | Path) -> dict[str, Any]:
        """Switch active project context and rebuild all project-scoped services."""
        target = Path(root).expanduser().resolve()
        if not target.exists():
            raise NotFoundError(f"Project directory does not exist: {target}")
        self._explicit_catalog = None
        self._explicit_results_root = None
        self._explicit_artifact_root = None
        self._bind_project(ProjectContext.discover(target))
        return self.project_info()

    # ------------------------------------------------------------------
    # Clusters, Resources & Environments
    # ------------------------------------------------------------------
    def list_clusters(self) -> list[dict[str, Any]]:
        """List configured clusters from the project-scoped ClusterCatalog."""
        entries = []
        for name in self.catalog.names():
            cluster = self.catalog.get(name)
            entries.append(
                {
                    "name": name,
                    "host": getattr(cluster, "host", None),
                    "scheduler": getattr(cluster, "scheduler", None),
                    "transport": getattr(cluster, "transport", None),
                }
            )
        return entries

    def inspect_resources(self, cluster: str | None = None) -> dict[str, Any]:
        """Inspect local or named cluster resources without mutating provider state."""
        import psutil

        if cluster is None or cluster == "local":
            mem = psutil.virtual_memory()
            return {
                "cluster": "local",
                "cpu_count": os.cpu_count() or 1,
                "memory_total_bytes": int(mem.total),
                "memory_available_bytes": int(mem.available),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
        if cluster not in set(self.catalog.names()):
            raise NotFoundError(f"Unknown cluster: {cluster!r}")
        snapshot = self.resources.get(cluster)
        return snapshot.to_dict() if hasattr(snapshot, "to_dict") else {"cluster": cluster}

    def inspect_environments(self, project_root: str | Path | None = None) -> dict[str, Any]:
        """Inspect current runtime environment provenance without importing Torch."""
        from lambdaforge.EnvironmentManifest import EnvironmentManifest

        root = (
            self._require_project_path(project_root, label="project_root")
            if project_root
            else self._project.root
        )
        manifest = EnvironmentManifest.capture(root)
        return manifest.to_dict()

    # ------------------------------------------------------------------
    # Datasets & Placement Planning
    # ------------------------------------------------------------------
    def list_datasets(self, *, offset: int = 0, limit: int = 50) -> PageResponse:
        """Return bounded dataset metadata from the project-scoped DatasetService."""
        records = self.datasets.list()
        rows: list[dict[str, Any]] = [
            record.to_dict() if hasattr(record, "to_dict") else {"record": str(record)}
            for record in records
        ]
        return self._paginate(rows, offset=offset, limit=limit)

    def plan_dataset_placement(
        self,
        dataset_ref: str,
        *,
        target_cluster: str,
    ) -> dict[str, Any]:
        """Plan dataset placement on target cluster without mutating remote state."""
        if not dataset_ref.strip():
            raise ValidationError("dataset_ref must be non-empty.")
        try:
            resolution = self.datasets.resolve_placement(dataset_ref, target_cluster)
            return resolution.to_dict() if hasattr(resolution, "to_dict") else {"status": "ok"}
        except Exception as error:
            raise ValidationError(f"Unable to plan dataset placement: {error}") from error

    # ------------------------------------------------------------------
    # General Artifacts & Unified Transfers
    # ------------------------------------------------------------------
    def publish_artifact(
        self,
        source: str | Path,
        *,
        kind: str = "output",
        owner: str = "user",
        endpoint: str = "local",
        artifact_id: str | None = None,
        retention: str = "durable",
        provenance: Mapping[str, Any] | None = None,
        dependencies: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Publish an immutable content-addressed artifact inside the project."""
        try:
            record = self.artifacts.publish(
                source,
                kind=ArtifactKind(kind),
                owner=owner,
                endpoint=endpoint,
                artifact_id=artifact_id,
                retention=RetentionPolicy(retention),
                provenance=provenance,
                dependencies=dependencies,
            )
            return record.to_dict()
        except ArtifactIntegrityError as error:
            raise ConflictError(str(error)) from error
        except (ValueError, KeyError, FileNotFoundError) as error:
            raise ValidationError(str(error)) from error

    def list_artifacts(
        self,
        *,
        kind: str | None = None,
        owner: str | None = None,
        endpoint: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> PageResponse:
        """List bounded artifact metadata without opening artifact bytes."""
        resolved_kind = ArtifactKind(kind) if kind else None
        records, total = self.artifacts.list(
            kind=resolved_kind,
            owner=owner,
            endpoint=endpoint,
            offset=offset,
            limit=limit,
        )
        rows = [record.to_dict() for record in records]
        fingerprint = compute_fingerprint({"total": total, "items": rows})
        next_cursor = str(offset + limit) if offset + limit < total else None
        return PageResponse(
            items=tuple(rows),
            total=total,
            offset=offset,
            limit=limit,
            fingerprint=fingerprint,
            next_cursor=next_cursor,
        )

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        """Retrieve metadata for one registered artifact."""
        record = self.artifacts.get(artifact_id)
        if record is None:
            raise NotFoundError(f"Unknown artifact: {artifact_id!r}")
        return record.to_dict()

    def plan_transfer(
        self,
        artifact_id: str,
        *,
        destination_endpoint: str,
        destination_path: str | Path,
        preferred_source_endpoint: str | None = None,
        allow_relay: bool = False,
    ) -> dict[str, Any]:
        """Plan an artifact transfer without moving bytes."""
        try:
            plan = self.transfers.plan(
                artifact_id,
                destination_endpoint=destination_endpoint,
                destination_path=destination_path,
                preferred_source_endpoint=preferred_source_endpoint,
                allow_relay=allow_relay,
            )
            return plan.to_dict()
        except KeyError as error:
            raise NotFoundError(str(error)) from error
        except ArtifactIntegrityError as error:
            raise ConflictError(str(error)) from error
        except (FileNotFoundError, ValueError) as error:
            raise ValidationError(str(error)) from error

    def ensure_data_placement(
        self,
        artifact_ids: Sequence[str],
        *,
        target_endpoint: str,
        target_root: str | Path,
        preferred_source_endpoint: str | None = None,
        allow_relay: bool = False,
    ) -> list[dict[str, Any]]:
        """Automatically resolve, transfer, verify, and bind required artifacts on a target."""
        from lambdaforge.artifacts.placement import DataPlacementService

        service = DataPlacementService(self.artifacts, self.transfers)
        try:
            bindings = service.ensure_placed(
                artifact_ids,
                target_endpoint=target_endpoint,
                target_root=target_root,
                preferred_source_endpoint=preferred_source_endpoint,
                allow_relay=allow_relay,
            )
            return [binding.to_dict() for binding in bindings]
        except ArtifactIntegrityError as error:
            raise ConflictError(str(error)) from error
        except KeyError as error:
            raise NotFoundError(str(error)) from error
        except (ValueError, FileNotFoundError) as error:
            raise ValidationError(str(error)) from error

    def execute_transfer(
        self,
        artifact_id: str,
        *,
        destination_endpoint: str,
        destination_path: str | Path,
        preferred_source_endpoint: str | None = None,
        allow_relay: bool = False,
    ) -> dict[str, Any]:
        """Plan and execute a verified streaming artifact transfer."""
        try:
            plan = self.transfers.plan(
                artifact_id,
                destination_endpoint=destination_endpoint,
                destination_path=destination_path,
                preferred_source_endpoint=preferred_source_endpoint,
                allow_relay=allow_relay,
            )
            receipt = self.transfers.execute(plan)
            return receipt.to_dict()
        except KeyError as error:
            raise NotFoundError(str(error)) from error
        except ArtifactIntegrityError as error:
            raise ConflictError(str(error)) from error
        except (FileNotFoundError, ValueError) as error:
            raise ValidationError(str(error)) from error

    # ------------------------------------------------------------------
    # Works: Discovery, Validation, Planning & Durable Local Execution
    # ------------------------------------------------------------------
    def discover_works(self, root: str | Path | None = None) -> list[dict[str, Any]]:
        """Statically discover ``Work`` subclasses inside the active project."""
        base = self._require_project_path(root, label="root") if root else self._project.root
        discovered: list[dict[str, Any]] = []
        if not base.exists():
            return discovered
        for py_file in sorted(base.rglob("*.py")):
            parts = py_file.relative_to(base).parts
            if any(
                part.startswith(".") or part in {"__pycache__", "build", "dist"} for part in parts
            ):
                continue
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except (OSError, SyntaxError, UnicodeDecodeError):
                continue
            for node in tree.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                base_names = {
                    base_node.id
                    if isinstance(base_node, ast.Name)
                    else base_node.attr
                    if isinstance(base_node, ast.Attribute)
                    else ""
                    for base_node in node.bases
                }
                if "Work" in base_names or "LambdaTrainWork" in base_names:
                    discovered.append(
                        {
                            "class_name": node.name,
                            "file": str(py_file.relative_to(base)),
                            "line": node.lineno,
                            "bases": sorted(name for name in base_names if name),
                            "doc": (ast.get_docstring(node) or "").splitlines()[0]
                            if ast.get_docstring(node)
                            else "",
                        }
                    )
        return discovered

    def validate_work_config(self, config_path: str | Path) -> dict[str, Any]:
        """Validate a project-contained Work YAML configuration without executing it."""
        path = self._require_project_path(config_path, label="config_path")
        if not path.is_file():
            raise NotFoundError(f"Work configuration file not found: {path}")
        try:
            config = WorkConfig.from_yaml(path)
            plan = WorkRunner().plan(config)
            return {
                "valid": True,
                "name": config.name,
                "execution_id": plan.execution_id,
                "scientific_fingerprint": plan.scientific_fingerprint,
                "level_count": len(plan.levels),
                "planned_runs": sum(len(level) for level in plan.levels),
            }
        except (WorkYamlError, ValueError, TypeError, ImportError) as error:
            raise ValidationError(f"Invalid Work configuration: {error}") from error

    def execute_local_work(
        self,
        config_path: str | Path,
        *,
        execution_root: str | Path | None = None,
        rerun: bool = False,
    ) -> OperationStatus:
        """Execute an authorized project-contained local Work YAML synchronously."""
        path = self._require_project_path(config_path, label="config_path")
        if not path.is_file():
            raise NotFoundError(f"Work configuration file not found: {path}")
        root = (
            self._require_project_path(execution_root, label="execution_root")
            if execution_root is not None
            else self.results.root
        )
        try:
            config = WorkConfig.from_yaml(path)
            runner = WorkRunner(execution_root=root)
            result = runner.run(config, rerun=rerun)
            return OperationStatus(
                operation_id=str(getattr(result, "execution_id", config.name)),
                kind="local_work_execution",
                state=str(getattr(result, "status", "succeeded")),
                progress=1.0,
                message=f"Executed {config.name}",
                result=result.to_dict() if hasattr(result, "to_dict") else {"name": config.name},
            )
        except (WorkYamlError, ValueError, TypeError) as error:
            raise ValidationError(f"Execution failed validation: {error}") from error

    def submit_local_work(
        self,
        config_path: str | Path,
        *,
        execution_root: str | Path | None = None,
        rerun: bool = False,
    ) -> OperationStatus:
        """Submit a durable local Work through authoritative ``ControlPlane.submit``.

        Uses the shared ``ControlPlane`` / ``ExecutionBundleBuilder`` /
        ``ConfigurationResourceResolver`` / ``JobService`` pipeline rather than
        constructing a separate CLI command inside API business logic. Preserves
        scientific identity checks, duplicate-submission protection, ``rerun``,
        project scope, detached execution, and cancellation ownership.
        """
        from lambdaforge.controlplane.ControlPlane import ControlPlane

        path = self._require_project_path(config_path, label="config_path")
        if not path.is_file():
            raise NotFoundError(f"Work configuration file not found: {path}")
        root = (
            self._require_project_path(execution_root, label="execution_root")
            if execution_root is not None
            else self.results.root
        )
        project_root = self._project.root
        added_to_path = False
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
            added_to_path = True
        try:
            control_plane = ControlPlane(self.catalog, self.jobs)
            handle, _bundle = control_plane.submit(
                path,
                cluster="local",
                run_arguments=("--rerun",) if rerun else (),
                allow_duplicate=bool(rerun),
                execution_root=root,
            )
        except (WorkYamlError, ValueError, TypeError, ImportError) as error:
            raise ValidationError(f"Invalid Work configuration: {error}") from error
        finally:
            if added_to_path:
                try:
                    sys.path.remove(str(project_root))
                except ValueError:
                    pass
        record = self.jobs.get(handle.job_id, refresh=False)
        return self._job_record_to_operation(record)

    def get_operation(self, operation_id: str) -> OperationStatus:
        """Read authoritative persistent status of a submitted Job via ``JobService``."""
        try:
            record = self.jobs.get(operation_id, refresh=True, archive_on_success=False)
        except (KeyError, FileNotFoundError) as error:
            raise NotFoundError(f"Unknown operation/job: {operation_id!r}") from error
        return self._job_record_to_operation(record)

    def cancel_operation(self, operation_id: str) -> OperationStatus:
        """Cancel an owned Job via ``JobService`` (verifies ``ProcessIdentity`` before signal)."""
        try:
            record = self.jobs.cancel(operation_id)
        except (KeyError, FileNotFoundError) as error:
            raise NotFoundError(f"Unknown operation/job: {operation_id!r}") from error
        return self._job_record_to_operation(record)

    @staticmethod
    def _job_record_to_operation(record: Any) -> OperationStatus:
        state_val = record.state.value if hasattr(record.state, "value") else str(record.state)
        terminal = state_val in {"succeeded", "failed", "cancelled", "timeout"}
        metadata = record.metadata if isinstance(getattr(record, "metadata", None), Mapping) else {}
        pid = metadata.get("pid")
        if pid is None and isinstance(metadata.get("process_identity"), Mapping):
            pid = metadata["process_identity"].get("pid")
        try:
            operational: dict[str, Any] = dict(OperationalHealth.describe(record))
        except Exception:
            operational = {}
        exit_code = metadata.get("exit_code", metadata.get("returncode"))
        stderr_raw = str(getattr(record, "stderr", "") or "").strip()
        stderr_tail = stderr_raw[-2000:] if stderr_raw else ""
        stdout_raw = str(getattr(record, "stdout", "") or "").strip()
        stdout_tail = stdout_raw[-1000:] if stdout_raw else ""
        failure_detail = (
            metadata.get("failure")
            or metadata.get("error")
            or metadata.get("reason")
            or operational.get("summary")
            or stderr_tail
        )

        error_payload: dict[str, Any] | None = None
        if state_val == "failed":
            msg = (
                str(failure_detail)
                if failure_detail
                else (
                    f"Job {record.job_id} failed with exit code {exit_code}."
                    if exit_code is not None
                    else f"Job {record.job_id} failed."
                )
            )
            error_payload = {
                "code": "JOB_FAILED",
                "message": msg,
                "exit_code": exit_code,
                "stderr_tail": stderr_tail,
                "operational": operational,
            }
        elif state_val == "timeout":
            error_payload = {
                "code": "JOB_TIMEOUT",
                "message": str(failure_detail or f"Job {record.job_id} timed out."),
                "exit_code": exit_code,
                "stderr_tail": stderr_tail,
                "operational": operational,
            }
        elif state_val == "unknown":
            error_payload = {
                "code": "JOB_STATE_UNKNOWN",
                "message": str(
                    failure_detail
                    or f"Job {record.job_id} state is unknown; refusing to treat as succeeded."
                ),
                "operational": operational,
            }
        elif state_val == "cancelled":
            error_payload = {
                "code": "JOB_CANCELLED",
                "message": str(failure_detail or f"Job {record.job_id} was cancelled."),
                "operational": operational,
            }

        return OperationStatus(
            operation_id=str(record.job_id),
            kind="local_work_execution",
            state=state_val,
            progress=1.0 if terminal else 0.0,
            message=f"Job {record.job_id} ({state_val})",
            result={
                "job_id": str(record.job_id),
                "cluster": str(record.cluster),
                "pid": pid,
                "exit_code": exit_code,
                "process_identity": metadata.get("process_identity"),
                "project_root": metadata.get("project_root"),
                "execution_root": metadata.get("execution_root"),
                "rerun": metadata.get("rerun", False),
                "interrupted": bool(metadata.get("interrupted", False)),
                "operational": operational,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
            error=error_payload,
        )

    # ------------------------------------------------------------------
    # Scalable Result & Study Queries
    # ------------------------------------------------------------------
    def extend_study(
        self,
        study: str,
        config_path: str | Path,
        *,
        dry_run: bool = True,
        plan_hash: str | None = None,
        target: str | None = None,
        code_policy: str = "revisioned",
        accept_code_change: bool = False,
        accept_operational_changes: bool = False,
    ) -> StudyExtensionPlan | StudyExtensionReceipt:
        """Preview an incremental Study delta, or apply an explicitly reviewed plan."""
        from lambdaforge.controlplane.StudyExtensionService import StudyExtensionService
        from lambdaforge.work.extension_design import StudyExtensionConflict

        if not isinstance(study, str) or not study or "/" in study or "\\" in study:
            raise ValidationError("Study extension requires a native ID or unambiguous name.")
        if any(type(flag) is not bool for flag in (
            dry_run, accept_code_change, accept_operational_changes
        )):
            raise ValidationError("Study extension requires explicit boolean flags.")
        if not dry_run and not plan_hash:
            raise ValidationError("Apply requires the plan_hash from an extension preview.")
        path = self._require_project_path(config_path, label="config_path")
        requested = Path(config_path).expanduser()
        if not requested.is_absolute():
            requested = self.project_root / requested
        if requested != path:
            raise ValidationError("Study extension configuration cannot traverse symlinks.")
        service = StudyExtensionService(
            project=self._project, results=self.results, catalog=self.catalog, jobs=self.jobs,
        )
        try:
            if dry_run:
                return cast(StudyExtensionPlan, service.preview(
                    study, path, target=target, code_policy=code_policy
                ))
            assert plan_hash is not None
            return cast(StudyExtensionReceipt, service.apply(
                study, path, plan_hash=plan_hash, target=target, code_policy=code_policy,
                accept_code_change=accept_code_change,
                accept_operational_changes=accept_operational_changes,
            ))
        except StudyExtensionConflict as error:
            raise ValidationError(
                str(error), code="STUDY_EXTENSION_CONFLICT",
                details={"conflicts": error.conflicts},
            ) from error
        except (KeyError, FileNotFoundError) as error:
            raise NotFoundError("Study origin or configuration was not found.") from error
        except (WorkYamlError, ValueError, TypeError, ImportError) as error:
            raise ValidationError(str(error), code="STUDY_EXTENSION_REJECTED") from error

    def get_study_series(self, series_id: str) -> dict[str, Any]:
        """Read a unified Study series, including verified imported collections."""
        from lambdaforge.controlplane.StudyExtensionService import StudyExtensionService

        service = StudyExtensionService(
            project=self._project, results=self.results, catalog=self.catalog, jobs=self.jobs,
        )
        try:
            return service.overview(series_id, include_live=True)
        except (KeyError, FileNotFoundError):
            try:
                return self.results.imported_series(series_id)
            except KeyError as error:
                raise NotFoundError(f"Unknown Study series {series_id!r}.") from error
            except ValueError as error:
                raise ValidationError(str(error)) from error
        except ValueError as error:
            raise ValidationError(str(error)) from error

    def refresh_study_series(self, series_id: str) -> dict[str, Any]:
        """Verify and seal native terminal delta outcomes in an owned series."""
        from lambdaforge.controlplane.StudyExtensionService import StudyExtensionService

        service = StudyExtensionService(
            project=self._project, results=self.results, catalog=self.catalog, jobs=self.jobs,
        )
        try:
            service.refresh(series_id)
        except (KeyError, FileNotFoundError) as error:
            raise NotFoundError(f"Unknown owned Study series {series_id!r}.") from error
        except ValueError as error:
            raise ValidationError(str(error)) from error
        return service.overview(series_id, include_live=True)

    def query_studies(
        self,
        *,
        offset: int = 0,
        limit: int = 50,
        if_none_match: str | None = None,
    ) -> PageResponse:
        """Return bounded Study/Execution summaries from project ResultStore."""
        catalog = list(self.results.catalog())
        return self._paginate(catalog, offset=offset, limit=limit, if_none_match=if_none_match)

    def query_study_runs(
        self,
        selector: str,
        query: StudyQuery | Mapping[str, Any] | None = None,
    ) -> PageResponse:
        """Filter, sort, paginate and field-select Runs of a Study with ETag support.

        Enforces project scope: filesystem selectors outside the active project root
        are rejected with ``AuthorizationError``.
        """
        q = (
            query
            if isinstance(query, StudyQuery)
            else StudyQuery.from_mapping(query)
            if isinstance(query, Mapping)
            else StudyQuery()
        )
        # Stream and filter close to the data source. When no sort_by is requested,
        # only materialize the requested page window instead of all rows.
        safe_offset = max(0, int(q.offset))
        safe_limit = max(1, min(500, int(q.limit)))
        if not q.sort_by:
            page_items: list[dict[str, Any]] = []
            matched_total = 0
            for row in self._iter_study_run_rows(selector):
                if not self._matches_study_query(row, q):
                    continue
                if safe_offset <= matched_total < safe_offset + safe_limit:
                    projected_row = (
                        {field: row.get(field) for field in q.fields} if q.fields else dict(row)
                    )
                    page_items.append(projected_row)
                matched_total += 1
            fingerprint = compute_fingerprint(
                {
                    "total": matched_total,
                    "offset": safe_offset,
                    "limit": safe_limit,
                    "items": page_items,
                }
            )
            next_cursor = (
                str(safe_offset + safe_limit) if safe_offset + safe_limit < matched_total else None
            )
            if q.if_none_match and q.if_none_match == fingerprint:
                return PageResponse(
                    items=(),
                    total=matched_total,
                    offset=safe_offset,
                    limit=safe_limit,
                    fingerprint=fingerprint,
                    unchanged=True,
                    next_cursor=next_cursor,
                )
            return PageResponse(
                items=tuple(page_items),
                total=matched_total,
                offset=safe_offset,
                limit=safe_limit,
                fingerprint=fingerprint,
                unchanged=False,
                next_cursor=next_cursor,
            )

        filtered = [
            row for row in self._iter_study_run_rows(selector) if self._matches_study_query(row, q)
        ]
        sort_key = q.sort_by

        def _extract_sort(item: Mapping[str, Any]) -> tuple[int, Any]:
            raw_metrics = item.get("metrics")
            metrics_map: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
            val = item.get(sort_key, metrics_map.get(sort_key))
            if val is None:
                return (1, "")
            return (0, val)

        filtered.sort(key=_extract_sort, reverse=q.descending)

        if q.fields:
            projected = [{field: row.get(field) for field in q.fields} for row in filtered]
        else:
            projected = filtered

        return self._paginate(
            projected,
            offset=safe_offset,
            limit=safe_limit,
            if_none_match=q.if_none_match,
        )

    @staticmethod
    def _matches_study_query(row: Mapping[str, Any], q: StudyQuery) -> bool:
        if q.status is not None and str(row.get("status", "")) != q.status:
            return False
        if q.metric is not None:
            raw_metrics = row.get("metrics")
            metrics_map: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
            val = metrics_map.get(q.metric, row.get(q.metric))
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                return False
            if q.min_metric is not None and float(val) < q.min_metric:
                return False
            if q.max_metric is not None and float(val) > q.max_metric:
                return False
        return True

    def _iter_study_run_rows(self, selector: str) -> Iterator[dict[str, Any]]:
        """Stream lightweight run metadata within project scope without loading heavy artifacts."""
        if re.fullmatch(r"series-[0-9a-f]{24}", selector):
            yield from self.get_study_series(selector)["runs"]
            return
        if "/" in selector or "\\" in selector or Path(selector).is_absolute():
            resolved = self._require_project_path(selector, label="selector")
            if not resolved.is_dir():
                raise NotFoundError(f"Study directory not found in project: {resolved}")
            jsonl_file = resolved / "runs_index.jsonl"
            if jsonl_file.is_file():
                with jsonl_file.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        stripped = line.strip()
                        if stripped:
                            item = json.loads(stripped)
                            if isinstance(item, Mapping):
                                yield dict(item)
                return
            index_file = resolved / "runs_index.json"
            if index_file.is_file():
                payload = json.loads(index_file.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    for item in payload:
                        if isinstance(item, Mapping):
                            yield dict(item)
                return
            manifests = sorted(resolved.glob("runs/*/manifest.json"))
            if manifests:
                for path in manifests:
                    yield json.loads(path.read_text(encoding="utf-8"))
                return
            raise NotFoundError(f"No study run metadata found in directory: {resolved}")

        try:
            selected = self.results.select(selector)
        except Exception as error:
            raise NotFoundError(
                f"Unknown study or execution selector {selector!r}: {error}"
            ) from error

        runs = selected.get("runs")
        if isinstance(runs, list):
            for item in runs:
                if isinstance(item, Mapping):
                    yield dict(item)
        else:
            yield dict(selected)

    def _load_study_run_rows(self, selector: str) -> list[dict[str, Any]]:
        return list(self._iter_study_run_rows(selector))

    # ------------------------------------------------------------------
    # Jobs, Cancellation, Recovery & Operational Health
    # ------------------------------------------------------------------
    def archive_policy(self, cluster: str) -> ArchivePolicy | None:
        """Inspect the validated policy without connecting to a provider."""
        return self.jobs.archive_policy(cluster)

    def configure_archive(self, cluster: str, policy: ArchivePolicy | None) -> Path:
        """Persist the archive policy in the selected project's catalog."""
        self._require_project_path(self.project_root / "lambdaforge.clusters.yaml")
        return self.catalog.set_archive_policy(
            cluster, policy, path=self.project_root / "lambdaforge.clusters.yaml"
        )

    def retire_lineage(self, key: str, *, plan_hash: str = "") -> dict[str, Any]:
        """Preview local history or Execution retirement and apply a reviewed scope."""
        from lambdaforge.api.retirement import retire

        return retire(self, key, plan_hash)

    def archive_job(
        self, job_id: str, *, dry_run: bool = True, plan_hash: str | None = None
    ) -> ArchivePlan | ArchiveStatus:
        """Preview or archive one terminal Job."""
        return self.jobs.archive_job(job_id, dry_run=dry_run, plan_hash=plan_hash)

    def archive_work(self, selector: str, *, dry_run: bool = True) -> ArchivePlan | ArchiveStatus:
        """Preview or archive the current native Job of a Work or Study."""
        return self.jobs.archive_work(selector, dry_run=dry_run)

    def archive_status(self, job_id: str) -> ArchiveStatus:
        """Read one Job's archive state and verified physical placement."""
        return self.jobs.archive_status(job_id)

    def download_job_artifact(
        self, job_id: str, name: str, destination: str | Path, *,
        run_id: str | None = None, attempt: int | None = None,
    ) -> Path:
        """Download a verified managed artifact inside the selected project."""
        path = Path(destination).expanduser()
        candidate = path if path.is_absolute() else self.project_root / path
        self._require_project_path(candidate, label="artifact destination")
        return self.jobs.download_job_artifact(
            job_id, name, candidate, run_id=run_id, attempt=attempt
        )

    def list_jobs(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """List tracked jobs via project-scoped JobService."""
        records = self.jobs.list(refresh=refresh, archive_on_success=False)
        return [
            {
                "job_id": record.job_id,
                "cluster": record.cluster,
                "state": record.state.value,
                "operational": OperationalHealth.describe(record),
            }
            for record in records
        ]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request cooperative cancellation of a tracked job."""
        try:
            record = self.jobs.cancel(job_id)
            return {
                "job_id": record.job_id,
                "state": record.state.value,
                "cancelled": True,
            }
        except KeyError as error:
            raise NotFoundError(f"Unknown job: {job_id!r}") from error
        except Exception as error:
            raise UnsupportedOperationError(f"Unable to cancel job {job_id!r}: {error}") from error

    def health_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return operational health snapshot without loading heavy scientific artifacts."""
        monitor = MonitorService(self.jobs)
        return {
            "monitor": monitor.status(),
            "settings": monitor.config(),
            "jobs": self.list_jobs(refresh=refresh),
            "incidents": list(OperationalIncidents(self.jobs.store).list()),
        }

    # ------------------------------------------------------------------
    # Internal Pagination Helper
    # ------------------------------------------------------------------
    @staticmethod
    def _paginate(
        rows: Sequence[Mapping[str, Any]],
        *,
        offset: int,
        limit: int,
        if_none_match: str | None = None,
    ) -> PageResponse:
        total = len(rows)
        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(500, int(limit)))
        sliced = [dict(item) for item in rows[safe_offset : safe_offset + safe_limit]]
        fingerprint = compute_fingerprint(
            {"total": total, "offset": safe_offset, "limit": safe_limit, "items": sliced}
        )
        next_cursor = str(safe_offset + safe_limit) if safe_offset + safe_limit < total else None
        if if_none_match and if_none_match == fingerprint:
            return PageResponse(
                items=(),
                total=total,
                offset=safe_offset,
                limit=safe_limit,
                fingerprint=fingerprint,
                unchanged=True,
                next_cursor=next_cursor,
            )
        return PageResponse(
            items=tuple(sliced),
            total=total,
            offset=safe_offset,
            limit=safe_limit,
            fingerprint=fingerprint,
            unchanged=False,
            next_cursor=next_cursor,
        )
