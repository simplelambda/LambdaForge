"""High-level read and safe deletion operations for semantic research work."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.ResearchWork import ResearchWork, aggregate_research_work
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.controlplane.StorageService import StorageService
from lambdaforge.diagnostics import LambdaForgeError


class WorkspaceDeletionError(RuntimeError):
    """Surface successful workspace removals before a later Attempt was blocked."""

    def __init__(self, message: str, completed: Sequence[Mapping[str, Any]]) -> None:
        super().__init__(message)
        self.completed = tuple(completed)


class JobDeletionScope(TypedDict):
    """Typed scope identifying one job and optional root targeted for deletion."""

    job_id: str
    cluster: str
    root: str | None
    history_only: bool


class WorkService:
    """Resolve human work names while retaining JobStore as the operational authority."""

    def __init__(
        self,
        catalog: ClusterCatalog | None = None,
        *,
        jobs: JobService | None = None,
        storage: StorageService | None = None,
    ) -> None:
        self.catalog = catalog or ClusterCatalog.load()
        self.jobs = jobs or JobService(self.catalog)
        self.storage = storage or StorageService(self.catalog, jobs=self.jobs)

    def show(self, selector: str) -> ResearchWork:
        """Resolve one Work by ID, exact name, revision or underlying job selector."""
        works = aggregate_research_work(self.jobs.list(refresh=False))
        matches = tuple(
            work
            for work in works
            if selector in {work.work_id, work.name, work.scientific_revision, work.primary_job_id}
            or selector in work.job_ids
        )
        if not matches:
            try:
                job_id = self.jobs.resolve_selector(selector)
            except Exception as error:
                raise KeyError(f"Unknown work {selector!r}.") from error
            matches = tuple(work for work in works if job_id in work.job_ids)
        if len(matches) != 1:
            raise ValueError(
                f"Work selector {selector!r} is ambiguous; use a work ID or scientific revision."
            )
        return matches[0]

    def cancel(self, selector: str) -> dict[str, Any]:
        """Cancel every active scheduler Job belonging to one semantic Work."""
        work = self.show(selector)
        cancelled: list[dict[str, Any]] = []
        reconciled: list[dict[str, Any]] = []
        terminal: list[dict[str, str]] = []
        failures: list[dict[str, str]] = []

        # Stop the coordinator FIRST, freezing new member creation before enumerating owners.
        def targets() -> Iterator[str]:
            yield from work.job_ids
            yield from (
                record.job_id
                for record in self.jobs.list(refresh=False)
                if record.metadata.get("fleet_role") == "member"
                and record.metadata.get("fleet_parent_job") in work.job_ids
            )

        for job_id in targets():
            try:
                record = self.jobs.get(job_id)
                reconcilable = (
                    record.state.value == "cancelled"
                    and record.scheduler == "local"
                    and record.scheduler_id is not None
                )
                if record.state.terminal and not reconcilable:
                    terminal.append({"job_id": job_id, "state": record.state.value})
                    continue
                stopped = self.jobs.cancel(job_id)
                selected = {"job_id": stopped.job_id, "state": stopped.state.value}
                (reconciled if reconcilable else cancelled).append(selected)
            except Exception as error:
                failures.append(
                    {
                        "job_id": job_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
        if failures:
            details = "; ".join(f"{failure['job_id']}: {failure['error']}" for failure in failures)
            raise RuntimeError(
                f"Work cancellation was incomplete after attempting every active Job: {details}"
            )
        return {
            "work_id": work.work_id,
            "name": work.name,
            "cancelled_jobs": cancelled,
            "reconciled_cancelled_jobs": reconciled,
            "already_terminal": terminal,
            "status": (
                "cancelled" if cancelled else "reconciled" if reconciled else "already-terminal"
            ),
        }

    def delete(
        self,
        selector: str,
        *,
        apply: bool = False,
        reviewed_scope: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Preview or delete only terminal attempts and their exact owned workspaces."""
        try:
            work = self.show(selector)
        except KeyError:
            receipt = self._deletion_receipt(selector)
            if receipt is None:
                raise
            return {
                **receipt,
                "workspaces": [],
                "applied": apply,
                "already_deleted": True,
            }
        members = tuple(
            record.job_id
            for record in self.jobs.list(refresh=False)
            if record.metadata.get("fleet_role") == "member"
            and record.metadata.get("fleet_parent_job") in work.job_ids
        )
        records = tuple(
            self.jobs.get(job_id, include_study=False, archive_on_success=False)
            for job_id in dict.fromkeys((*work.job_ids, *members))
        )
        unknown = tuple(record for record in records if record.state.value == "unknown")
        active = tuple(
            record.job_id
            for record in records
            if not record.state.terminal and record.state.value != "unknown"
        )
        if active:
            raise ValueError(f"Cannot delete active work; cancel it first: {active}.")
        deleting_jobs = tuple(record.job_id for record in records)
        for record in records:
            if self.jobs.archives.status(record).verified:
                raise ValueError("Job history is the placement index for a verified archive.")
            series = self.jobs.series_dependents(record.job_id)
            if series:
                raise ValueError(
                    f"{record.job_id} is retained by Study series: {', '.join(series)}."
                )
            recovery = set(self.jobs.recovery_dependents(record.job_id)) - set(deleting_jobs)
            if recovery:
                raise ValueError(
                    f"{record.job_id} is retained by recovery Jobs: {', '.join(sorted(recovery))}. "
                    "Delete the dependent history first if you no longer need it."
                )
        scope: list[JobDeletionScope] = [
            {
                "job_id": record.job_id,
                "cluster": record.cluster,
                "root": self.jobs.job_root(record) if record.state.terminal else None,
                "history_only": not record.state.terminal,
            }
            for record in records
        ]
        if reviewed_scope is not None and sorted(scope, key=lambda item: item["job_id"]) != sorted(
            reviewed_scope, key=lambda item: item["job_id"]
        ):
            raise ValueError("Job ownership or deletion scope changed. Preview this Work again.")
        workspace_plans: list[dict[str, Any]] = []
        for record, entry in zip(records, scope, strict=True):
            if not record.state.terminal:
                continue
            try:
                plan = self.storage.delete_job(
                    record.cluster,
                    record.job_id,
                    apply=apply,
                    deleting_jobs=deleting_jobs,
                    local_run_root=(
                        entry["root"]
                        if self.catalog.get(record.cluster).transport == "local"
                        else None
                    ),
                )
            except LambdaForgeError as error:
                if not apply or not workspace_plans:
                    raise
                raise LambdaForgeError(
                    replace(
                        error.diagnostic,
                        impact=(
                            *error.diagnostic.impact,
                            "Earlier workspace removals in this Work may already be complete.",
                        ),
                        context={
                            **error.diagnostic.context,
                            "partial_workspaces": workspace_plans,
                        },
                    )
                ) from error
            except Exception as error:
                raise WorkspaceDeletionError(
                    f"{record.cluster} / {record.job_id}: {SecretRedactor.redact(str(error))}",
                    workspace_plans if apply else (),
                ) from error
            workspace_plans.append(plan)
        if apply:
            try:
                self._write_deletion_receipt(work.to_dict(study_detail="overview"), deleting_jobs)
                for record in records:
                    self.jobs.delete(
                        record.job_id,
                        allow_unknown=record.state.value == "unknown",
                        deleting_jobs=deleting_jobs,
                    )
            except Exception as error:
                raise WorkspaceDeletionError(
                    "Local history removal stopped: " + SecretRedactor.redact(str(error)),
                    workspace_plans,
                ) from error
        unknown_ids = [record.job_id for record in unknown]
        return {
            "work": work.to_dict(study_detail="overview"),
            "job_records": [record.job_id for record in records],
            "deletion_scope": scope,
            "workspaces": workspace_plans,
            "unknown_history_only": unknown_ids,
            "applied": apply,
            "already_deleted": False,
            "preserved": [
                "published datasets",
                "shared caches and environments",
                "other Work and job records",
                *(
                    ["unverified remote processes and workspaces for UNKNOWN Jobs"]
                    if unknown_ids
                    else []
                ),
            ],
            "will_remove": [
                "local Work/Job history",
                *(["verified terminal Job workspaces"] if workspace_plans else []),
            ],
            "will_preserve": [
                "published datasets, shared caches and environments",
                *(
                    [
                        "UNKNOWN Job remote processes/workspaces because their terminal state "
                        "cannot be verified"
                    ]
                    if unknown_ids
                    else []
                ),
            ],
            "reasons": (
                [
                    "UNKNOWN is not treated as terminal. This operation only forgets its local "
                    "history; cancel it first if the provider becomes reachable and it is active."
                ]
                if unknown_ids
                else []
            ),
        }

    def delete_many(
        self,
        selectors: Sequence[str],
        *,
        reviewed: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Preview exact semantic IDs, or apply just the reviewed successful previews."""
        selected = tuple(dict.fromkeys(selectors))
        if not selected or any(not value.startswith("work-") for value in selected):
            raise ValueError("Select one or more exact Work or Study IDs.")
        if reviewed is not None and set(reviewed) != set(selected):
            raise ValueError("The deletion selection does not match the reviewed Work IDs.")
        entries: list[dict[str, Any]] = []
        for selector in selected:
            try:
                result = self.delete(
                    selector,
                    apply=reviewed is not None,
                    reviewed_scope=reviewed[selector] if reviewed is not None else None,
                )
            except Exception as error:
                entry: dict[str, Any] = {
                    "work_id": selector,
                    "error": SecretRedactor.redact(str(error)),
                }
                if isinstance(error, WorkspaceDeletionError) and error.completed:
                    entry["partial_workspaces"] = list(error.completed)
                if isinstance(error, LambdaForgeError):
                    entry["diagnostic"] = error.diagnostic.to_dict()
                    if partial := error.diagnostic.context.get("partial_workspaces"):
                        entry["partial_workspaces"] = partial
                entries.append(entry)
                continue
            entries.append({"work_id": selector, **result})
        return {"applied": reviewed is not None, "items": entries}

    def delete_job(self, selector: str, *, apply: bool = False) -> dict[str, Any]:
        """Delete one terminal Job's exact workspace and local history record."""
        job_id = self.jobs.resolve_selector(selector)
        record = self.jobs.get(job_id, archive_on_success=False)
        if self.jobs.archives.status(record).verified:
            raise ValueError("Job history is the placement index for a verified archive.")
        if self.jobs.recovery_dependents(job_id) or self.jobs.series_dependents(job_id):
            raise ValueError(
                "Another Study/Fleet owner references this Job; delete the semantic family "
                "instead. No workspace was removed."
            )
        unknown = record.state.value == "unknown"
        if not record.state.terminal and not unknown:
            raise ValueError(f"Cannot delete active job {job_id}; cancel it first.")
        workspace = None
        if not unknown:
            local_root = (
                self.jobs.job_root(record)
                if self.catalog.get(record.cluster).transport == "local"
                else None
            )
            workspace = self.storage.delete_job(
                record.cluster,
                record.job_id,
                apply=apply,
                local_run_root=local_root,
            )
        if apply:
            if unknown:
                self.jobs.delete(record.job_id, allow_unknown=True)
            else:
                self.jobs.delete(record.job_id)
        return {
            "job_id": record.job_id,
            "cluster": record.cluster,
            "state": record.state.value,
            "workspace": workspace,
            "unknown_history_only": unknown,
            "applied": apply,
            "preserved": [
                "published datasets",
                "shared caches and environments",
                "other Jobs",
                *(["unverified remote process and workspace"] if unknown else []),
            ],
        }

    def clear_history(self, *, apply: bool = False) -> dict[str, Any]:
        """Preview or remove every terminal Job while preserving all active work."""
        records = self.jobs.list(refresh=True)
        terminal = tuple(record for record in records if record.state.terminal)
        active = tuple(record.job_id for record in records if not record.state.terminal)
        deleted: list[str] = []
        failures: list[dict[str, str]] = []
        plans: list[dict[str, Any]] = []
        for record in terminal:
            try:
                result = self.delete_job(record.job_id, apply=apply)
            except Exception as error:
                failures.append(
                    {
                        "job_id": record.job_id,
                        "error": f"{error.__class__.__name__}: {error}",
                    }
                )
                continue
            plans.append(result)
            if apply:
                deleted.append(record.job_id)
        return {
            "applied": apply,
            "terminal_jobs": [record.job_id for record in terminal],
            "deleted_jobs": deleted,
            "active_jobs_preserved": list(active),
            "failures": failures,
            "jobs": plans,
        }

    @property
    def _deletion_root(self) -> Path:
        return self.jobs.store.root.parent / "work-deletions"

    def _write_deletion_receipt(self, work: dict[str, Any], job_ids: tuple[str, ...]) -> None:
        """Persist only enough terminal metadata to make deletion retries convergent."""
        root = self._deletion_root
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{work['work_id']}.json"
        payload = {
            "receipt_version": 1,
            "deleted_at_utc": datetime.now(timezone.utc).isoformat(),
            "work": work,
            "job_records": list(job_ids),
            "preserved": [
                "published datasets",
                "shared caches and environments",
                "other Work and job records",
            ],
        }
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _deletion_receipt(self, selector: str) -> dict[str, Any] | None:
        root = self._deletion_root
        if not root.is_dir() or root.is_symlink():
            return None
        matches: list[dict[str, Any]] = []
        for path in root.glob("work-*.json"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            work = value.get("work", {}) if isinstance(value, dict) else {}
            jobs = value.get("job_records", ()) if isinstance(value, dict) else ()
            if isinstance(work, dict) and (
                selector
                in {
                    work.get("work_id"),
                    work.get("name"),
                    work.get("scientific_revision"),
                    work.get("primary_job_id"),
                }
                or selector in jobs
            ):
                matches.append(value)
        if len(matches) > 1:
            raise ValueError(f"Deleted Work selector {selector!r} is ambiguous; use its Work ID.")
        return matches[0] if matches else None
