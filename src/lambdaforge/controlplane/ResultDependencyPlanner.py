"""Project-scoped placement of exact historical ResultInput dependencies."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from lambdaforge.controlplane.JobService import JobService
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work.result_projection import dependency_artifacts
from lambdaforge.work.ResultInput import (
    ResultInput,
    ResultRequirement,
    controller_result_resolver,
    resolve_result_input,
)


class ResultDependencyPlanner:
    """Freeze the authored selector before staging; no export, transfer or new product."""

    def __init__(
        self, jobs: JobService, target: str | None, *, frozen: Mapping[str, Any] | None = None
    ) -> None:
        self.jobs = jobs
        self.target = target
        self.frozen = frozen
        self.snapshot: dict[str, dict[str, Any]] = {}
        self._resolved: dict[str, tuple[ResultInput, Path]] = {}
        self._headers: dict[str, dict[str, Any] | None] = {}

    @contextmanager
    def activate(self) -> Iterator[ResultDependencyPlanner]:
        token = controller_result_resolver.set(self.resolve)
        try:
            yield self
        finally:
            controller_result_resolver.reset(token)

    def resolve(self, value: Any, source: Path) -> tuple[ResultInput, Path]:
        request = ResultRequirement.from_mapping(value)
        key = json.dumps(request.to_dict(), separators=(",", ":"), sort_keys=True)
        if key not in self._resolved:
            receipt = self.frozen.get(key) if self.frozen is not None else None
            if receipt is None and self.frozen is not None:
                raise ValueError("Historical dependency declaration changed after planning.")
            result, path, row = self._locate(request, source, receipt)
            self._resolved[key] = (result, path)
            self.snapshot[key] = row
        return self._resolved[key]

    @property
    def report(self) -> list[dict[str, Any]]:
        return list(self.snapshot.values())

    def require_placement(self) -> None:
        for row in self.report:
            if row["placement"] == "requires-transfer":
                raise ValueError(
                    f"Execution {row['execution']} is on {row['cluster']}, not {self.target}. "
                    "Choose a destination that already owns this exact evidence. "
                    "No transfer (including a controller relay) was started."
                )

    def _verify_materialized(self, requirement: ResultRequirement) -> None:
        from lambdaforge.controlplane.ControlPlane import ControlPlane

        assert self.target is not None
        target = self.jobs.catalog.get(self.target)
        ControlPlane._verify_result_inputs(
            self.jobs.factory.transport(target), target, (requirement.to_dict(),)
        )

    def _locate(
        self, request: ResultRequirement, source: Path, frozen: Mapping[str, Any] | None
    ) -> tuple[ResultInput, Path, dict[str, Any]]:
        project = ProjectContext.discover(source)
        if self.jobs.store.project is not None and project.root != self.jobs.store.project.root:
            raise ValueError("Historical dependencies must belong to the active project.")
        selector = str(frozen["execution"]) if frozen else request.execution
        pin = str(frozen["evidence_id"]) if frozen else request.evidence_id
        exact = bool(re.fullmatch(r"execution-[a-zA-Z0-9_-]+", selector))
        if frozen is not None and frozen["placement"] == "reuse-materialized":
            if self.target is None or self.target != frozen.get("target"):
                raise ValueError("Materialized result placement differs from the reviewed target.")
            pinned = replace(request, execution=selector, evidence_id=pin)
            self._verify_materialized(pinned)
            directory = Path(str(frozen["directory"]))
            return (
                ResultInput(pinned, {"execution_id": pinned.execution}, {}, directory),
                directory / "result.json",
                dict(frozen),
            )
        local_root = project.root / ".lambdaforge/runs"
        from lambdaforge.work.ResultStore import ResultStore

        candidates: list[dict[str, Any]] = []
        for item in ResultStore(local_root).catalog():
            if selector not in {
                item.get("execution_id"),
                item.get("name"),
                item.get("scientific_fingerprint"),
            }:
                continue
            if item.get("status") not in {
                "succeeded",
                "failed",
                "completed_with_failures",
                "cancelled",
                "interrupted",
                "pruned",
            }:
                continue
            result, path = resolve_result_input(
                {"execution": item["execution_id"]}, source, results_root=local_root
            )
            candidates.append(
                {
                    "execution_id": result.execution_id,
                    "evidence_id": result.evidence_id,
                    "cluster": "local",
                    "status": item.get("status"),
                    "created_at_utc": item.get("started_at_utc"),
                    "directory": str(path.parent),
                }
            )
        for job in self.jobs.store.records():
            if (
                job.job_type != "work"
                or job.state.value == "planned"
                or not job.scheduler_id
                or job.metadata.get("fleet_role") == "member"
            ):
                continue
            if frozen and frozen.get("job_id") and job.job_id != frozen["job_id"]:
                continue
            if not exact and selector not in {
                job.metadata.get("name"),
                job.metadata.get("scientific_identity"),
                job.job_id,
            }:
                continue
            if job.job_id not in self._headers:
                try:
                    self._headers[job.job_id] = self.jobs.work_result_view(
                        job.job_id, view="dependency"
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    # Other exact-id candidates may be unrelated. Never hide an unreadable
                    # named candidate or the reviewed producer on retry.
                    if not exact or (frozen and frozen.get("job_id") == job.job_id):
                        raise ValueError(
                            f"Cannot inspect producer {job.job_id} on {job.cluster}: {error}"
                        ) from error
                    self._headers[job.job_id] = None
            header = self._headers[job.job_id]
            if header and header.get("available") is not False and (
                not exact or header["execution_id"] == selector
            ):
                candidates.append(
                    {
                        **header,
                        "job_id": job.job_id,
                        "created_at_utc": header.get("created_at_utc") or job.created_at_utc,
                    }
                )
        if pin:
            candidates = [row for row in candidates if row["evidence_id"] == pin]
        if not candidates:
            raise ValueError(
                f"No finalized Execution {selector!r} with the requested evidence. "
                "Inspect the producing Job and restore its registered files if needed."
            )
        identities = {(row["execution_id"], row["evidence_id"]) for row in candidates}
        if len(identities) != 1:
            choices = "; ".join(
                f"{row['execution_id']} · {row.get('created_at_utc') or 'date unavailable'} · "
                f"{row['status']} · {row['cluster']} · {row['evidence_id']}"
                for row in candidates
            )
            hint = (
                "review divergent evidence and specify the verified evidence_id"
                if exact
                else "specify an exact ID"
            )
            raise ValueError(f"Ambiguous historical Execution {selector!r}; {hint}: {choices}.")
        chosen = min(
            candidates,
            key=lambda row: (
                row["cluster"] != self.target if self.target else False,
                not bool(row.get("job_id")),
                str(row.get("job_id") or ""),
            ),
        )
        pinned = replace(
            request, execution=chosen["execution_id"], evidence_id=chosen["evidence_id"]
        )
        directory = Path(chosen["directory"])
        owner = chosen.get("job_id")
        if owner is None:
            result, _ = resolve_result_input(pinned.to_dict(), source, results_root=local_root)
            artifacts = (
                dependency_artifacts(directory, result.runs, pinned.artifacts)
                if pinned.artifacts
                else []
            )
        else:
            checked = self.jobs.work_result_view(
                str(owner),
                view="dependency",
                dependency_names=pinned.artifacts,
                dependency_check=True,
                run_id=pinned.run,
                attempt=pinned.attempt,
            )
            if any(
                checked.get(key) != chosen[key]
                for key in ("execution_id", "evidence_id", "directory")
            ):
                raise ValueError("Producer evidence changed during dependency planning.")
            artifacts = checked["artifacts"]
            result = ResultInput(pinned, {"execution_id": pinned.execution}, {}, directory)
        placement = (
            "observed"
            if self.target is None
            else "reuse"
            if chosen["cluster"] == self.target
            else "requires-transfer"
        )
        if placement == "requires-transfer" and self.target != "local":
            # A previously materialized exact copy is reusable without transfer as well.
            try:
                self._verify_materialized(pinned)
            except (ValueError, OSError, RuntimeError):
                pass
            else:
                placement = "reuse-materialized"
        if frozen and frozen.get("placement") == "reuse" and placement != "reuse":
            raise ValueError("The reviewed native producer placement is no longer available.")
        return (
            result,
            directory / "result.json",
            {
                "execution": pinned.execution,
                "evidence_id": pinned.evidence_id,
                "run": pinned.run,
                "attempt": pinned.attempt,
                "artifacts": artifacts,
                "cluster": chosen["cluster"],
                "target": self.target,
                "directory": str(directory),
                "job_id": owner,
                "placement": placement,
            },
        )
