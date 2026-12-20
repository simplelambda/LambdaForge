"""Application service for persistent job operations."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, cast
from uuid import uuid4

from lambdaforge.controlplane.ArchivePolicy import ArchivePolicy, relocated_path
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterStoragePolicy import ClusterStoragePolicy
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.JobArchiveService import ArchivePlan, ArchiveStatus, JobArchiveService
from lambdaforge.controlplane.jobs import JobHandle, JobRecord, JobState
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.diagnostics import (
    DiagnosticClassifier,
    DiagnosticContext,
    ErrorCategory,
    LambdaForgeError,
    RetryDisposition,
    diagnostic,
)
from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.work.failure import render_scientific_failures, scientific_failures


class JobService:
    """Submit and reconnect to jobs without keeping a resident daemon."""

    def __init__(
        self,
        catalog: ClusterCatalog | None = None,
        store: JobStore | None = None,
        factory: ControlPlaneFactory | None = None,
    ) -> None:
        self.catalog = catalog or ClusterCatalog.load()
        self.store = store or JobStore(project=self.catalog.project)
        self.factory = factory or ControlPlaneFactory()
        self.archives = JobArchiveService(self)
        self._study_projection_cache: dict[str, tuple[str, dict[str, Any]]] = {}
        self._gpu_reservation_preview: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def archive_policy(self, cluster: str) -> ArchivePolicy | None:
        """Return the validated archive policy using the pinned cluster catalog."""
        return self.archives.policy(cluster)

    def configure_archive(self, cluster: str, policy: ArchivePolicy | None) -> Path:
        """Set or disable the archive policy in the current project catalog."""
        return self.catalog.set_archive_policy(cluster, policy)

    def archive_job(
        self, job_id: str, *, dry_run: bool = True, plan_hash: str | None = None
    ) -> ArchivePlan | ArchiveStatus:
        """Preview or apply the configured archive to an exact Job."""
        return self.archives.archive(self.store.get(job_id), dry_run=dry_run, plan_hash=plan_hash)

    def archive_status(self, job_id: str) -> ArchiveStatus:
        """Return the persisted archive placement without probing any provider."""
        return self.archives.status(self.store.get(job_id))

    def archive_work(self, selector: str, *, dry_run: bool = True) -> ArchivePlan | ArchiveStatus:
        """Resolve the current Job of a semantic Work or Study and archive that Job."""
        from lambdaforge.controlplane.WorkService import WorkService

        selected = WorkService(jobs=self, catalog=self.catalog).show(selector)
        if selected.primary_job_id is None:
            raise ValueError("The selected Work has no native Job to archive.")
        return self.archive_job(selected.primary_job_id, dry_run=dry_run)

    def download_job_artifact(
        self, job_id: str, name: str, destination: str | Path, *,
        run_id: str | None = None, attempt: int | None = None,
    ) -> Path:
        """Download one exact managed Run artifact via the current evidence endpoint."""
        import tempfile

        from lambdaforge.artifacts.transfers import (
            LocalEndpointTransport,
            ProviderEndpointTransport,
        )
        from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
        from lambdaforge.work.managed import fingerprint

        record = self.store.get(job_id)
        profile, transport, _ = self.archives.evidence(record)
        result = self.work_result_view(job_id, view="outputs", run_id=run_id, attempt=attempt)
        matches = [item for item in result["artifacts"] if item.get("name") == name]
        if len(matches) != 1 or matches[0]["availability"] != "retained":
            raise ValueError("Select exactly one retained managed artifact by name.")
        artifact = matches[0]
        target = LocalEndpointTransport("controller")
        path = Path(target.normalize_path(destination))
        source = ProviderEndpointTransport(
            profile.name, transport, python=self.evidence_python(record, profile),
            is_local=profile.transport == "local",
        )
        location = artifact["location"]
        basename = PurePosixPath(location).name
        expected = (artifact["sha256"], artifact["size_bytes"])
        with CrossProcessFileLock(
            path.with_name(f".{path.name}.download.lock"),
            shared=False, timeout_seconds=5, poll_interval_seconds=0.05,
        ):
            target.normalize_path(path)
            if path.exists():
                if fingerprint(path, file_name=basename) != expected:
                    raise ValueError("Download destination contains different content.")
                return path
            with tempfile.TemporaryDirectory(prefix=".lf-download-", dir=path.parent) as stage:
                payload = Path(stage) / basename
                digest = source.content_hash(location)
                source.transfer_to(location, target, str(payload), expected_hash=digest)
                if fingerprint(payload, file_name=basename) != expected:
                    raise ValueError("Downloaded bytes differ from the native artifact receipt.")
                target.normalize_path(path)
                if path.exists():
                    raise ValueError("Download destination appeared during transfer.")
                os.rename(payload, path)
        return path

    def evidence_python(self, record: JobRecord, profile: ClusterProfile) -> str:
        """Use the archive host interpreter when storage lives on a separate endpoint."""
        if profile.name != record.cluster:
            return sys.executable if profile.transport == "local" else profile.python
        return self._reader_python(record, profile)

    @staticmethod
    def _reader_python(record: JobRecord, profile: ClusterProfile) -> str:
        """Use the actual native entrypoint's interpreter, including extension preflights."""
        python = sys.executable if profile.transport == "local" else profile.python
        retained = record.metadata.get("study_extension", {}).get("retained_runtime") or {}
        if retained.get("python"):
            python = str(retained["python"])
        for index in range(1, len(record.command) - 1):
            module = record.command[index + 1]
            if record.command[index] == "-m" and (
                module.startswith("lambdaforge")
                or module in {"_lambdaforge_extension_guard", "_lambdaforge_current_extension"}
            ):
                return record.command[index - 1]
        return python

    def submit(
        self,
        command: Sequence[str],
        *,
        cluster: str,
        resources: ResourceRequest,
        work_dir: str | Path,
        dry_run: bool = False,
        bundle_id: str | None = None,
        config_path: str | None = None,
        retry_of: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        job_type: str = "command",
        group_id: str | None = None,
        job_id: str | None = None,
        stdin_data: bytes | None = None,
    ) -> JobHandle:
        """Submit one schedulable unit and persist its complete reconnection data."""
        profile = self._submission_profile(
            self.catalog.get(cluster),
            config_path=config_path,
            work_dir=work_dir,
        )
        transport = self.factory.transport(profile)
        scheduler = self.factory.scheduler(profile, transport)
        now = datetime.now(timezone.utc).isoformat()
        job_id = job_id or self.new_id()
        if not job_id.startswith("job-"):
            raise ValueError("LambdaForge job ids must start with 'job-'.")
        try:
            reserved = self.store.get(job_id)
        except FileNotFoundError:
            reserved = None
        if reserved is not None and reserved.state is JobState.CANCELLED:
            raise RuntimeError(
                f"Submission {job_id} was cancelled before scheduler acknowledgement."
            )
        record_metadata = {
            **(dict(reserved.metadata) if reserved is not None else {}),
            **dict(metadata or {}),
        }
        if stdin_data is not None:
            record_metadata["ephemeral_input_required"] = True
        elif record_metadata.get("ephemeral_input_required"):
            raise ValueError("This Job requires a fresh ephemeral input; none was supplied.")
        assert profile.storage is not None
        record_metadata["provider_storage"] = profile.storage.to_dict()
        if profile.transport == "local":
            assert profile.storage is not None
            record_metadata["local_workspace"] = profile.workspace
            record_metadata["local_storage"] = profile.storage.to_dict()
        record_metadata.setdefault("attempt", self._attempt_number(retry_of))
        record = JobRecord(
            job_id=job_id,
            cluster=cluster,
            scheduler=profile.scheduler,
            scheduler_id=None,
            state=JobState.CREATED,
            command=tuple(command),
            work_dir=str(work_dir),
            resources=resources.to_dict(),
            created_at_utc=reserved.created_at_utc if reserved is not None else now,
            updated_at_utc=now,
            bundle_id=bundle_id,
            config_path=config_path,
            retry_of=retry_of,
            metadata=record_metadata,
            job_type=job_type,
            group_id=group_id,
        )
        self.store.write(record)
        if reserved is None:
            self.store.append_event(
                job_id,
                state=record.state.value,
                phase="scheduler",
                message=f"Submission record created; contacting {profile.scheduler} scheduler.",
            )
        try:
            parameters = inspect.signature(scheduler.submit).parameters
            kwargs: dict[str, Any] = {
                "work_dir": work_dir,
                "dry_run": dry_run,
            }
            if "job_id" in parameters:
                kwargs["job_id"] = job_id
            if stdin_data is not None:
                if "stdin_data" not in parameters or profile.scheduler != "local":
                    raise ValueError(
                        "Provider cannot deliver ephemeral input; no credentials persisted."
                    )
                kwargs["stdin_data"] = stdin_data
            queue = record_metadata.get("execution_queue")
            if queue is not None:
                if "execution_queue" not in parameters or profile.scheduler != "local":
                    raise ValueError("Provider cannot honor sequential execution queue admission.")
                kwargs["execution_queue"] = queue
            submission = scheduler.submit(command, resources, **kwargs)
        except Exception as error:
            context = DiagnosticContext(
                (),
                "job submission",
                cluster,
            )
            base = DiagnosticClassifier().classify(error, context)
            failed = record.with_updates(
                state=JobState.FAILED,
                stderr=f"{error.__class__.__name__}: {error}",
                metadata={
                    **record_metadata,
                    "failure_phase": "submission",
                    "failure_category": base.category.value,
                },
                updated_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            self.store.write(failed)
            if record_metadata.get("execution_queue"):
                try:
                    self._abort_pending_queue(failed)
                except (OSError, RuntimeError, ValueError) as queue_error:
                    self.store.append_event(
                        job_id,
                        state=failed.state.value,
                        phase="execution-queue",
                        message=f"Queue cleanup blocked: {queue_error}",
                    )
            self.store.append_event(
                job_id,
                state=failed.state.value,
                phase="scheduler",
                message="Scheduler submission failed; inspect the diagnostic and controller log.",
            )
            commands = (
                ("Job details", f"lf jobs show {job_id} --json"),
                ("Submission record", f"lf jobs logs {job_id} --tail 300"),
                ("Diagnose cluster", f"lf doctor --on {cluster}"),
                ("Retry after fixing", f"lf jobs retry {job_id}"),
                ("Retry with internals", f"lf jobs retry {job_id} --debug"),
            )
            raise LambdaForgeError(
                replace(
                    base,
                    title=f"Job {job_id} could not be submitted: {base.title}",
                    impact=(
                        "A durable failed submission record was created for inspection.",
                        "The scheduler did not acknowledge a scientific job.",
                    ),
                    commands=commands,
                    context={**dict(base.context), "cluster": cluster, "job": job_id},
                    operation="job submission",
                    job_id=job_id,
                    details=(*base.details, "Failure occurred before scheduler acknowledgement."),
                )
            ) from error
        if dry_run:
            record_metadata["scheduler_preview"] = submission.to_dict()
        record = record.with_updates(
            scheduler_id=submission.scheduler_id,
            state=JobState.PLANNED if dry_run else submission.state,
            work_dir=submission.work_dir or str(work_dir),
            stdout=submission.stdout,
            stderr=submission.stderr,
            metadata=record_metadata,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.store.write(record)
        self.store.append_event(
            job_id,
            state=record.state.value,
            phase="scheduler",
            message=(
                "Read-only scheduler plan completed."
                if dry_run
                else f"Scheduler acknowledged the job as {record.state.value}."
            ),
        )
        return JobHandle(
            record.job_id,
            cluster,
            record.state,
            record.scheduler_id,
            submission.to_dict() if dry_run else None,
        )

    def reserve(
        self,
        *,
        cluster: str,
        resources: ResourceRequest,
        config_path: str | Path,
        metadata: Mapping[str, Any] | None = None,
        job_type: str = "command",
        group_id: str | None = None,
        retry_of: str | None = None,
        job_id: str | None = None,
    ) -> JobHandle:
        """Persist a controller-side submission before slow preparation begins."""
        profile = self.catalog.get(cluster)
        now = datetime.now(timezone.utc).isoformat()
        job_id = job_id or self.new_id()
        self.store._validate_id(job_id)
        if not job_id.startswith("job-"):
            raise ValueError("LambdaForge job ids must start with 'job-'.")
        if (self.store.root / (job_id + ".json")).exists():
            raise ValueError("An owned reservation cannot overwrite an existing Job.")
        record_metadata = dict(metadata or {})
        record_metadata.setdefault("attempt", self._attempt_number(retry_of))
        record = JobRecord(
            job_id=job_id,
            cluster=cluster,
            scheduler=profile.scheduler,
            scheduler_id=None,
            state=JobState.PREPARING,
            command=(),
            work_dir=str(Path(config_path).resolve().parent),
            resources=resources.to_dict(),
            created_at_utc=now,
            updated_at_utc=now,
            config_path=str(Path(config_path).resolve()),
            retry_of=retry_of,
            metadata=record_metadata,
            job_type=job_type,
            group_id=group_id,
        )
        self.store.write(record)
        self.store.append_event(
            job_id,
            state=record.state.value,
            phase="queued-locally",
            message="Submission accepted locally; background preparation started.",
        )
        return JobHandle(job_id, cluster, JobState.PREPARING)

    def active_execution(
        self,
        scientific_identity: str,
        cluster: str,
        *,
        exclude_job_id: str | None = None,
    ) -> tuple[JobRecord, ...]:
        """Return locally known active attempts for one scientific revision and target."""
        return tuple(
            record
            for record in self.store.records()
            if record.job_id != exclude_job_id
            and record.metadata.get("execution_target", record.cluster) == cluster
            and not record.state.terminal
            and scientific_identity
            in {
                record.metadata.get("scientific_identity"),
                record.metadata.get("recovery_work_identity"),
            }
        )

    def refuse_active_execution(
        self,
        scientific_identity: str,
        cluster: str,
        *,
        name: str,
        source: str | Path | None = None,
        exclude_job_id: str | None = None,
    ) -> None:
        """Reject an accidental duplicate while retaining an explicit escape hatch."""
        active = self.active_execution(scientific_identity, cluster, exclude_job_id=exclude_job_id)
        if not active:
            return
        selected = active[0]
        revision = scientific_identity.removeprefix("sha256:")[:12]
        target_option = "--on-fleet" if cluster.startswith("fleet:") else "--on"
        target = cluster.removeprefix("fleet:") if target_option == "--on-fleet" else cluster
        rerun = (
            shlex.join(("lf", "run", str(source), target_option, target, "--allow-duplicate"))
            if source is not None
            else "lf run CONFIG " + target_option + " " + shlex.quote(target) + " --allow-duplicate"
        )
        raise LambdaForgeError(
            diagnostic(
                ErrorCategory.OPERATION_REFUSED,
                f"Work {name!r} is already active on {cluster!r}.",
                "No duplicate execution was submitted.",
                reason=(
                    f"Scientific revision {revision} already has active job {selected.job_id} "
                    f"in state {selected.state.value}."
                ),
                impact=("Existing scientific work continues unchanged.",),
                fixes=(
                    "Watch or inspect the existing execution.",
                    "Use --allow-duplicate only when concurrent duplicate work is intentional.",
                ),
                commands=(
                    ("Work status", f"lf show {selected.job_id}"),
                    ("Existing job", f"lf jobs show {selected.job_id}"),
                    ("Existing logs", f"lf logs {selected.job_id}"),
                    ("Intentional duplicate", rerun),
                ),
                context={
                    "work": name,
                    "scientific_identity": scientific_identity,
                    "scientific_revision": revision,
                    "cluster": cluster,
                    "active_job_id": selected.job_id,
                },
                retryable=RetryDisposition.NO,
                operation="work submission",
                job_id=selected.job_id,
            )
        )

    def _attempt_number(self, retry_of: str | None) -> int:
        if retry_of is None:
            return 1
        try:
            previous = self.store.get(retry_of)
        except (FileNotFoundError, KeyError, ValueError):
            return 2
        try:
            return int(previous.metadata.get("attempt", 1)) + 1
        except (TypeError, ValueError):
            return 2

    def update_preparation(self, job_id: str, phase: str) -> JobRecord:
        """Advance one reserved submission without inventing scheduler acknowledgement."""
        record = self.store.get(job_id)
        if record.state is JobState.CANCELLED:
            raise RuntimeError(f"Submission {job_id} was cancelled.")
        metadata = {**dict(record.metadata), "submission_phase": phase}
        updated = record.with_updates(
            state=JobState.STAGING if phase == "staging" else JobState.PREPARING,
            metadata=metadata,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.store.write(updated)
        if record.metadata.get("submission_phase") != phase:
            self.store.append_event(
                job_id,
                state=updated.state.value,
                phase=phase,
                message=self._phase_message(phase),
            )
        return updated

    def fail_preparation(self, job_id: str, error: BaseException) -> JobRecord:
        """Persist an asynchronous pre-scheduler failure for ordinary job diagnostics."""
        record = self.store.get(job_id)
        if record.state is JobState.CANCELLED:
            return record
        if record.scheduler_id is None and self._execution_queue_related(record):
            try:
                self._abort_pending_queue(record)
            except (OSError, RuntimeError, ValueError) as queue_error:
                self.store.append_event(
                    job_id,
                    state=record.state.value,
                    phase="execution-queue",
                    message=f"Queue cleanup blocked: {queue_error}",
                )
        context = DiagnosticContext((), "asynchronous job preparation", record.cluster)
        classified = DiagnosticClassifier().classify(error, context)
        updated = record.with_updates(
            state=JobState.FAILED,
            stderr=f"{error.__class__.__name__}: {error}\n",
            metadata={
                **dict(record.metadata),
                "failure_phase": "preparation",
                "failure_category": classified.category.value,
            },
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.store.write(updated)
        self.store.append_event(
            job_id,
            state=updated.state.value,
            phase=str(updated.metadata.get("failure_phase", "preparation")),
            message=("Background preparation failed; inspect the diagnostic and controller log."),
        )
        return updated

    def _abort_pending_queue(self, record: JobRecord) -> None:
        from lambdaforge.controlplane.ExecutionQueueService import ExecutionQueueService

        ExecutionQueueService(
            self.catalog,
            self.factory,
            source_dir=Path(record.config_path).parent if record.config_path else None,
        ).abort(record.cluster, record.job_id)

    def _execution_queue_related(self, record: JobRecord) -> bool:
        """Only explicit queue dependencies add target I/O to pre-provider lifecycle calls."""
        return bool(
            record.metadata.get("execution_queue_requested")
            or record.metadata.get("execution_queue")
        ) or any(
            row.cluster == record.cluster
            and record.job_id
            in row.metadata.get("execution_queue", {}).get("ticket", {}).get("blockers", ())
            for row in self.store.records()
        )

    def resolve_selector(self, selector: str) -> str:
        """Resolve an exact ID, ``latest`` or one unambiguous job name."""
        try:
            return self.store.get(selector).job_id
        except (KeyError, FileNotFoundError):
            pass
        records = self.store.records()
        if selector == "latest":
            if not records:
                raise KeyError("No persistent jobs exist.")
            return max(records, key=lambda value: value.created_at_utc).job_id
        matches = tuple(
            value
            for value in records
            if value.metadata.get("name") == selector or value.job_id.startswith(selector)
        )
        if not matches:
            raise KeyError(f"Unknown job selector {selector!r}.")
        if len(matches) > 1:
            raise ValueError(
                f"Job selector {selector!r} is ambiguous: "
                f"{tuple(value.job_id for value in matches)}."
            )
        return matches[0].job_id

    @staticmethod
    def new_id() -> str:
        """Create a collision-resistant human-sortable job identifier."""
        return f"job-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid4().hex[:8]}"

    def get(
        self,
        job_id: str,
        *,
        refresh: bool = True,
        include_study: bool = True,
        archive_on_success: bool = True,
    ) -> JobRecord:
        """Load/refresh one native Job without overlapping inventory/provider probes."""
        from lambdaforge.controlplane.ObservationGate import ObservationGate

        record = self.store.get(job_id)
        if not refresh or record.scheduler_id is None:
            return record
        if record.state.terminal:
            return self.archives.observe(record) if archive_on_success else record
        gate_key = (
            f"{record.cluster}:slurm:{job_id}" if record.scheduler == "slurm" else record.cluster
        )
        with ObservationGate(self.store.root, gate_key, scope=job_id) as probe:
            if not probe:
                return self.store.get(job_id)
            record = self._get_observation(job_id, include_study=include_study)
        return self.archives.observe(record) if archive_on_success else record

    def _get_observation(self, job_id: str, *, include_study: bool) -> JobRecord:
        """Caller owns the short-lived per-project provider probe gate."""
        record = self.store.get(job_id)
        if record.scheduler_id is None or record.state.terminal:
            return record
        started = datetime.now(timezone.utc).isoformat()
        try:
            profile, transport, scheduler = self._provider(record)
            state = scheduler.state(record.scheduler_id)
            provider_details = scheduler.details(record.scheduler_id)
        except Exception as error:
            previous_state = record.state
            record = self.observation_failed(job_id, error, started=started)
            if previous_state is not JobState.UNKNOWN:
                self.store.append_event(
                    job_id,
                    state=record.state.value,
                    message=(
                        "The scheduler could not be reached; the last known state was preserved."
                    ),
                    source="scheduler",
                )
            return record
        details = dict(provider_details)
        observed_at = datetime.now(timezone.utc).isoformat()
        try:
            if profile.scheduler == "slurm" and state in {JobState.RUNNING, JobState.PAUSED}:
                progress_path = str(PurePosixPath(record.work_dir).parent / "progress.json")
                progress_result = transport.run(("cat", progress_path), timeout=5.0)
                if progress_result.returncode == 0:
                    try:
                        progress = json.loads(progress_result.stdout)
                    except (TypeError, ValueError):
                        progress = None
                    if isinstance(progress, Mapping):
                        details["progress"] = dict(progress)
            study = self._load_study_summary(record, transport) if include_study else None
            if study is not None:
                details["study"] = study
        except Exception as error:
            # The scheduler observation succeeded. A telemetry read error must not rewrite
            # its meaning as "host unreachable" or discard the last good scientific model.
            details["telemetry_error"] = {
                "type": type(error).__name__,
                "message": SecretRedactor.redact(error)[:1000],
            }
        previous_state = record.state
        record = self.store.record_observation(
            job_id,
            started=started,
            finished=observed_at,
            source=profile.scheduler,
            state=state,
            details=details,
        )
        if (
            record.metadata.get("operational_observation", {}).get("last_attempt_started_at_utc")
            != started
        ):
            return record
        if record.state is state:
            if state is not previous_state:
                self.store.append_event(
                    job_id,
                    state=state.value,
                    message=(
                        f"Scheduler state changed from {previous_state.value} to {state.value}."
                    ),
                    source="scheduler",
                )
                storage = self.catalog.definition(record.cluster).storage
                if state.terminal and state is not JobState.PLANNED and not (
                    state is JobState.SUCCEEDED and storage and storage.archive
                ):
                    metadata: dict[str, Any]
                    try:
                        from lambdaforge.controlplane.StorageService import StorageService

                        compacted = StorageService(
                            self.catalog, self.factory, jobs=self
                        ).compact_job(record.cluster, record.job_id, apply=True)
                        metadata = {
                            "workspace_compaction": {
                                "reclaimed_bytes": int(compacted["reclaimed_bytes"]),
                                "preserved": list(compacted["preserved"]),
                            },
                        }
                    except Exception as error:
                        metadata = {
                            "workspace_compaction_warning": f"{type(error).__name__}: {error}",
                        }
                    record = self.store.merge_metadata(job_id, metadata)
        return record

    def observation_failed(
        self, job_id: str, error: Exception, *, started: str | None = None, source: str = "provider"
    ) -> JobRecord:
        """Persist a failed probe without discarding the last confirmed scientific state."""
        now = datetime.now(timezone.utc).isoformat()
        return self.store.record_observation(
            job_id,
            started=started or now,
            finished=now,
            source=source,
            error=error,
        )

    def list(
        self,
        *,
        cluster: str | None = None,
        state: JobState | str | None = None,
        name: str | None = None,
        refresh: bool = True,
        archive_on_success: bool = True,
    ) -> tuple[JobRecord, ...]:
        """Return persistent jobs, reconnecting non-terminal scheduler records by default."""
        selected_state = JobState(state) if state is not None else None
        stored = self.store.records()
        if refresh:
            refreshable = tuple(
                record for record in stored
                if not record.state.terminal
                or (archive_on_success and self.archives.should_observe(record))
            )
            refreshed: dict[str, JobRecord] = {}
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(refreshable)))) as executor:
                futures = {}
                for record in refreshable:
                    dispatched_at = datetime.now(timezone.utc).isoformat()
                    future = executor.submit(
                        self.get, record.job_id, archive_on_success=archive_on_success
                    )
                    futures[future] = (record, dispatched_at)
                for future in as_completed(futures):
                    original, dispatched_at = futures[future]
                    try:
                        refreshed[original.job_id] = future.result()
                    except Exception as error:
                        refreshed[original.job_id] = self.observation_failed(
                            original.job_id, error, started=dispatched_at
                        )
            records = tuple(refreshed.get(record.job_id, record) for record in stored)
        else:
            records = stored
        return tuple(
            record
            for record in records
            if (cluster is None or record.cluster == cluster)
            and (selected_state is None or record.state is selected_state)
            and (
                name is None
                or name.lower()
                in str(record.metadata.get("name", record.config_path or "")).lower()
            )
        )

    def events(self, job_id: str) -> tuple[dict[str, Any], ...]:
        """Return the append-only framework/scheduler lifecycle facts for one job."""
        return self.store.events(job_id)

    def scientific_logs(self, job_id: str, *, tail: int | None = None) -> str:
        """Return only consumer/scientific output, without lifecycle annotations."""
        record = self.get(job_id, refresh=False)
        if record.scheduler_id is None:
            value = record.stdout + record.stderr
            return "\n".join(value.splitlines()[-tail:]) if tail else value
        if self.archives.placement(record) is not None:
            _, transport, root = self.archives.evidence(record)
            names: tuple[str, ...]
            if record.scheduler == "slurm":
                root = str(PurePosixPath(root) / "work")
                names = (f"lambdaforge-{record.scheduler_id}.out",)
            else:
                names = ("stdout.log", "stderr.log")
            parts = []
            for name in names:
                path = str(PurePosixPath(root) / name)
                command = ("tail", "-n", str(tail), path) if tail else ("cat", path)
                result = transport.run(command, timeout=30)
                if result.returncode == 0:
                    parts.append(result.stdout)
            return "\n".join(parts)
        _profile, _transport, scheduler = self._provider(record)
        return scheduler.logs(record.scheduler_id, tail=tail)

    def scientific_result(self, job_id: str) -> dict[str, Any] | None:
        """Read the bounded structured Work result owned by one provider Job, if present."""
        return self._scientific_result(self.get(job_id, refresh=False))

    def study(self, job_id: str) -> dict[str, Any] | None:
        """Return one bounded live/terminal study snapshot for machine clients and the TUI."""
        # Root screens are hidden while this workspace is open. Refresh only this provider Job
        # state, without having get() fetch its Study table a second time.
        record = self.get(job_id, include_study=False)
        _profile, transport, _ = self.archives.evidence(record)
        value = self._load_study_summary(record, transport)
        if value is not None and record.state is JobState.RUNNING:
            value = self._with_legacy_gpu_reservations(record, value)
        return (
            {
                **value,
                "job_state": record.state.value,
                "operational": record.to_dict()["operational"],
                "recovery": record.to_dict()["recovery"],
            }
            if value is not None
            else None
        )

    def _with_legacy_gpu_reservations(
        self, record: JobRecord, value: dict[str, Any]
    ) -> dict[str, Any]:
        """Read older waiting runtimes' ledgers without modifying the provider or guessing a GPU."""
        admission = value.get("admission") or {}
        current = admission.get("current") or {}
        waits = current.get("launch_waits") or ()
        if not any(
            isinstance(row, Mapping) and "peer-startup" in str(row.get("reason"))
            for row in waits
        ) or any(isinstance(row, Mapping) and row.get("reservations") for row in waits):
            return value
        import time

        now = time.monotonic()
        cached = self._gpu_reservation_preview.get(record.cluster)
        if cached is None or now - cached[0] >= 30:
            from lambdaforge.controlplane.StorageService import StorageService

            try:
                service = StorageService(self.catalog, factory=self.factory, jobs=self)
                report = service.reconcile_gpu(record.cluster)
                rows = report["reservations"]
            except (OSError, ValueError, RuntimeError, KeyError, TypeError):
                rows = []  # Optional operational evidence must not hide Study data.
            self._gpu_reservation_preview[record.cluster] = (now, rows)
        else:
            rows = cached[1]
        return {
            **value,
            "admission": {
                **admission,
                "current": {
                    **current,
                    "provider_reservations": [
                        row for row in rows if row["job"] != record.job_id
                    ][:12],
                },
            },
        }

    def study_workspace(self, job_id: str, *, latest_job_id: str) -> dict[str, Any] | None:
        """Keep prior owned telemetry while observing the latest recovery Job's lifecycle."""
        current = self.study(latest_job_id)
        if current is not None:
            return {**current, "telemetry_job_id": latest_job_id}
        if latest_job_id == job_id:
            return None
        latest = self.get(latest_job_id, refresh=False)
        if job_id not in latest.metadata.get("recovery_dependencies", ()):
            raise ValueError("Study telemetry fallback is not owned by this recovery Job.")
        prior = self.get(job_id, refresh=False)
        _profile, transport, _ = self.archives.evidence(prior)
        value = self._load_study_summary(prior, transport)
        return (
            {
                **value,
                "job_state": latest.state.value,
                "telemetry_job_id": job_id,
                "operational": latest.to_dict()["operational"],
                "recovery": latest.to_dict()["recovery"],
            }
            if value is not None
            else None
        )

    def study_actions(self, job_id: str) -> tuple[dict[str, Any], ...]:
        """Read the complete append-only HPO decision history on explicit demand."""
        record = self.get(job_id, refresh=False)
        _profile, transport, root = self.archives.evidence(record)
        path = PurePosixPath(root) / "study" / "controller-history.jsonl"
        actions: list[dict[str, Any]] = []
        page_size = 250
        byte_offset = 0
        line_offset = 0
        while True:
            page, next_offset, eof = self._read_jsonl_page(
                transport, path, offset=byte_offset, limit=page_size
            )
            for line_number, raw_value in enumerate(page, line_offset + 1):
                value: Any = raw_value
                if not isinstance(value, dict):
                    raise RuntimeError(
                        f"Invalid controller history for {job_id} at line {line_number}."
                    )
                actions.append(value)
            if eof:
                break
            if next_offset <= byte_offset:
                raise RuntimeError("Controller-history pagination made no forward progress.")
            byte_offset = next_offset
            line_offset += len(page)
        return tuple(actions)

    def study_trial(self, job_id: str, trial: int) -> dict[str, Any]:
        """Read only one Trial's parameters and seed table, never epoch history."""
        record = self.get(job_id, refresh=False)
        _profile, transport, _ = self.archives.evidence(record)
        value = self._load_study_summary(record, transport, view="trial", trial=trial)
        if value is None:
            raise KeyError(f"Trial {trial} has no telemetry in Job {job_id}.")
        return value

    def study_trials(self, job_id: str, *, query: str) -> dict[str, Any]:
        """Filter a Trial table on the execution host, including candidate parameters."""
        record = self.get(job_id, refresh=False)
        _profile, transport, _ = self.archives.evidence(record)
        value = self._load_study_summary(record, transport, query=query)
        if value is None:
            raise KeyError(f"Job {job_id} has no Study telemetry.")
        return value

    def study_panel(self, job_id: str, view: str) -> dict[str, Any]:
        """Fetch persisted HPO/resources, or host-owned post-hoc analysis, explicitly."""
        if view not in {"hpo", "resources", "analysis", "analysis-report", "report-sections"}:
            raise ValueError("Unknown Study panel.")
        record = self.get(job_id, refresh=False)
        _profile, transport, _ = self.archives.evidence(record)
        value = self._load_study_summary(record, transport, view=view)
        if value is None:
            raise KeyError(f"Job {job_id} has no {view} telemetry.")
        return value

    @staticmethod
    def _read_jsonl_page(
        transport: Any, path: PurePosixPath, *, offset: int, limit: int
    ) -> tuple[Sequence[Any], int, bool]:
        """Read one byte-bounded JSONL page without rescanning earlier remote records."""
        script = r"""
import json,os,sys
p,start,count,max_bytes=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
rows=[]; used=0
with open(p,"rb") as f:
 f.seek(start)
 while len(rows)<count:
  before=f.tell(); raw=f.readline(max_bytes+1)
  if not raw: break
  if len(raw)>max_bytes: raise SystemExit("one controller-history record exceeds page limit")
  if rows and used+len(raw)>max_bytes:
   f.seek(before); break
  if not raw.strip():
   used+=len(raw); continue
  try: rows.append(json.loads(raw.decode("utf-8")))
  except (UnicodeDecodeError,json.JSONDecodeError) as e:
   raise SystemExit(f"corrupt JSONL near byte {before}: {e}")
  used+=len(raw)
 next_offset=f.tell()
 eof=next_offset>=os.fstat(f.fileno()).st_size
json.dump({"rows":rows,"next_offset":next_offset,"eof":eof},sys.stdout,separators=(",",":"))
"""
        result = transport.run(
            (
                "python3",
                "-c",
                script,
                str(path),
                str(offset),
                str(limit),
                str(512 * 1024),
            ),
            timeout=30.0,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            if "No such file" in detail:
                return (), offset, True
            raise RuntimeError(f"Could not read controller history page: {detail[-800:]}")
        try:
            value = json.loads(result.stdout or "[]")
        except json.JSONDecodeError as error:
            raise RuntimeError("Corrupt paged controller-history response.") from error
        if not isinstance(value, Mapping):
            raise RuntimeError("Invalid paged controller-history response.")
        rows = value.get("rows")
        next_offset = value.get("next_offset")
        eof = value.get("eof")
        if (
            not isinstance(rows, list)
            or not isinstance(next_offset, int)
            or isinstance(next_offset, bool)
            or not isinstance(eof, bool)
        ):
            raise RuntimeError("Invalid paged controller-history response.")
        return rows, next_offset, eof

    def study_run(
        self,
        job_id: str,
        run_key: str,
        *,
        tail: int | None = None,
        curve_points: int = 80,
    ) -> dict[str, Any]:
        """Read one internal Run's isolated log and bounded scalar learning curves."""
        if re.fullmatch(r"trial-\d{5}-seed-(?:none|n?\d+)", run_key) is None:
            raise ValueError("Invalid study Run key.")
        if tail is not None and tail < 1:
            raise ValueError("Run log tail must be positive or null.")
        if not 10 <= curve_points <= 500:
            raise ValueError("curve_points must be between 10 and 500.")
        record = self.get(job_id, refresh=False)
        _profile, transport, _ = self.archives.evidence(record)
        detail = self._load_study_summary(
            record, transport, view="run", trial=int(run_key.split("-")[1]), run=run_key
        )
        if detail is None:
            raise KeyError(f"Job {job_id} has no study telemetry.")
        selected = detail.get("run")
        if not isinstance(selected, dict) or selected.get("key") != run_key:
            raise KeyError(f"Unknown study Run {run_key!r} in Job {job_id}.")
        # The selected-Run route has already read its native record on the execution host.
        # Do not transfer it twice or fetch the surrounding Study/Trial catalogue.
        placement = selected.get("placement")
        if isinstance(placement, Mapping):
            owner = self.get(str(placement.get("job_id", "")), refresh=False)
            if (
                owner.metadata.get("fleet_role") != "member"
                or owner.metadata.get("fleet_parent_job") != record.job_id
                or owner.cluster != placement.get("cluster")
            ):
                raise ValueError("Study Run placement belongs to another provider owner.")
            record = owner
            _profile, transport, _ = self.archives.evidence(owner)
        log_path = self._owned_study_path(record, selected.get("log_path"))
        run_dir = self._owned_study_path(record, selected.get("run_dir"))
        metric_paths = tuple(
            path
            for path in (
                self._owned_study_path(record, selected.get("metrics_path")),
                self._owned_study_path(record, selected.get("training_metrics_path")),
            )
            if path is not None
        )
        return self._study_run_dashboard(
            detail,
            transport,
            job_id=job_id,
            cluster=_profile.name,
            run_key=run_key,
            log_path=log_path,
            run_dir=run_dir,
            metric_paths=metric_paths,
            tail=tail,
            curve_points=curve_points,
        )

    def work_result_view(self, job_id: str, **options: Any) -> dict[str, Any]:
        """Query only one ordinary Work/Attempt on its execution host, using byte pages.

        The reader travels with the controller and never imports historical consumer code.
        Provider ownership and exact Run paths are checked before any evidence is read.
        """
        import base64

        from lambdaforge.work import result_projection
        from lambdaforge.work.checkpoint_policy import checkpoint_payloads

        record = self.get(job_id, refresh=False)
        profile, transport, owner_root = self.archives.evidence(record)
        allowed = [str(PurePosixPath(owner_root) / "work")]
        archive = self.archives.placement(record)
        if profile.transport == "local" and archive is None:
            from lambdaforge.work.runner import WorkRunner

            source = Path(str(record.metadata.get("source_config_path") or record.config_path))
            allowed.append(str(WorkRunner._project_root(source.parent) / ".lambdaforge/runs"))
        recovery = record.metadata.get("recovery_execution_dir")
        if isinstance(recovery, str):
            # The native helper authorizes Run-tree descendants. Validate that exact
            # descendant rather than incorrectly rejecting the owned Execution root itself.
            if self._owned_study_path(record, str(PurePosixPath(recovery) / "runs")) is None:
                raise ValueError("Unowned Work recovery result.")
            allowed.append(recovery)
        from lambdaforge.analysis.report_assets import reader_prelude

        script = (
            "from __future__ import annotations\n"
            + (reader_prelude(include_sections=True) if options.get("view") == "html" else "")
            + (
                Path(result_projection.__file__)
                .read_text(encoding="utf-8")
                .replace("from __future__ import annotations\n", "")
                .replace(
                    "from lambdaforge.work.checkpoint_policy import checkpoint_payloads",
                    inspect.getsource(checkpoint_payloads),
                )
                + "\nfrom pathlib import PurePosixPath\n" + inspect.getsource(relocated_path)
                + """
import sys
owner = Path(sys.argv[1])
request = json.loads(sys.argv[2])
path = owned(owner, "result.json")
allowed = request.pop("allowed")
job_id = request.pop("job_id")
status = request.pop("job_state")
operational = request.pop("operational")
origin = request.pop("archive_source")
if path.exists():
    result = read_mapping(path, aggregate=True)
    root = Path(relocated_path(result["execution_dir"], origin, str(owner))
                if origin else result["execution_dir"])
elif request.get("view") == "dependency" and status not in (
    "succeeded", "failed", "cancelled", "timeout"
):
    # A live Job without a committed aggregate is not evidence. Don't walk its Attempts.
    print(json.dumps(page({"available": False}, request["offset"]), separators=(",", ":")))
    sys.exit(0)
else:
    roots = [Path(p) if Path(p).name == 'runs' else Path(p) / '.lambdaforge/runs'
             for p in allowed]
    root, result = live_result(roots, job_id, status=status)
if root.resolve() != root or not any(root.is_relative_to(Path(p)) for p in allowed):
    raise ValueError("Work Execution is outside the recorded provider ownership.")
if request.get("view") == "dependency":
    origin = read_mapping(owned(root, "execution.json"))
    owner_ids = request.pop("dependency_owners", [job_id])
    if origin.get("ownership", {}).get("execution_dir") != "owned" or (
        origin.get("job_id") not in owner_ids
        and (origin.get("job_id") is not None or not root.is_relative_to(owner / "work"))
    ):
        raise ValueError("Historical Execution doesn't belong to the registered producer Job.")
    persisted = read_mapping(owned(root, "result.json"), aggregate=True)
    if result.get("execution_id") != persisted.get("execution_id"):
        raise ValueError("Job and Execution result identities differ.")
    if persisted.get("status") not in (
        "succeeded", "failed", "cancelled", "interrupted", "completed_with_failures", "pruned"
    ):
        print(json.dumps(page({"available": False}, request["offset"]), separators=(",", ":")))
        sys.exit(0)
    result = persisted
offset = request.pop("offset")
preview_name = request.pop("artifact_preview", None)
value = projection(root, result, **request)
if preview_name is not None:
    value = preview_artifact(value, preview_name)
value["operational"] = operational
progress_path = owned(owner, "progress.json")
if request.get("view", "overview") == "overview" and progress_path.exists():
    value["operational"]["progress"] = read_mapping(progress_path)
print(json.dumps(page(value, offset), separators=(",", ":")))
"""
            )
        )
        python = self.evidence_python(record, profile)
        for _generation in range(3):
            chunks: list[bytes] = []
            offset, fingerprint = 0, ""
            while True:
                request = {
                    **options,
                    **(
                        {"dependency_owners": [
                            job_id, *record.metadata.get("recovery_dependencies", ())
                        ]}
                        if options.get("view") == "dependency" else {}
                    ),
                    "allowed": allowed,
                    "archive_source": archive.source_path if archive else None,
                    "offset": offset,
                    "job_id": job_id,
                    "job_state": record.state.value,
                    "operational": {
                        "cluster": record.cluster,
                        "job_id": record.job_id,
                        "state": record.state.value,
                        "created_at_utc": record.created_at_utc,
                    },
                }
                response = transport.run(
                    (
                        *ControlPlaneFactory.reader_command(profile, preferred=python),
                        "-c",
                        script,
                        owner_root,
                        json.dumps(request),
                    ),
                    timeout=30,
                )
                if response.returncode:
                    raise RuntimeError(f"Could not read Work result: {response.stderr[-1500:]}")
                if len(response.stdout.encode()) > 1024 * 1024:
                    raise ValueError("Work result page exceeds the wire safety bound.")
                envelope = json.loads(response.stdout)
                current = envelope.get("fingerprint")
                if offset and fingerprint != current:
                    break
                fingerprint = current
                chunk = base64.b64decode(envelope["data"], validate=True)
                if (
                    len(chunk) > 512 * 1024
                    or envelope.get("offset") != offset
                    or type(envelope.get("next_offset")) is not int
                    or envelope["next_offset"] != offset + len(chunk)
                    or type(envelope.get("eof")) is not bool
                ):
                    raise ValueError("Invalid Work result page cursor.")
                chunks.append(chunk)
                if envelope["eof"]:
                    raw = b"".join(chunks)
                    if hashlib.sha256(raw).hexdigest() != fingerprint:
                        raise ValueError("Work result pages differ from their exact generation.")
                    value = json.loads(raw)
                    value["cluster"] = (
                        profile.name if options.get("view") == "dependency" else record.cluster
                    )
                    if options.get("view") == "html":
                        for section in value.get("sections", ()):
                            if isinstance(section.get("bundle"), Mapping):
                                section["bundle"]["source"]["job_id"] = record.job_id
                                section["bundle"]["source"]["remote"] = profile.transport != "local"
                    return cast(dict[str, Any], value)
                if not chunk:
                    raise ValueError("Work result pagination made no progress.")
                offset = envelope["next_offset"]
        raise RuntimeError("Work result changed while paging; retry the read.")

    @classmethod
    def _study_run_dashboard(
        cls,
        detail: Mapping[str, Any],
        transport: Any,
        *,
        job_id: str,
        cluster: str,
        run_key: str,
        log_path: PurePosixPath | None,
        run_dir: PurePosixPath | None,
        metric_paths: Sequence[PurePosixPath],
        tail: int | None,
        curve_points: int,
    ) -> dict[str, Any]:
        """Render one selected Run after its caller has resolved owned evidence paths.

        Shared by provider observation and local portable evidence; no Job or execution is
        fabricated for an import, and this renderer never schedules or mutates anything.
        """
        selected = detail["run"]
        candidate_parameters = dict(detail.get("parameters", {}))
        placement = selected.get("placement")
        result_path = run_dir / "result.json" if run_dir is not None else None
        log_text, log_truncated = cls._read_study_log(transport, log_path, tail=tail)
        failure = selected.get("failure")
        failure = dict(failure) if isinstance(failure, Mapping) else None
        persisted: Mapping[str, Any] | None = None
        result_ready = str(selected.get("state", "")) in {
            "succeeded",
            "failed",
            "pruned",
            "cancelled",
        }
        if result_path is not None and (result_ready or failure is not None):
            result_text, _result_truncated = cls._read_bounded_file(
                transport, result_path, limit=8 * 1024 * 1024
            )
            if result_text:
                try:
                    loaded_result = json.loads(result_text)
                except (json.JSONDecodeError, TypeError):
                    loaded_result = None
                if isinstance(loaded_result, Mapping):
                    persisted = loaded_result
                if persisted is not None and isinstance(persisted.get("failure"), Mapping):
                    failure = dict(persisted["failure"])
        if failure is not None:
            diagnostic = failure.get("diagnostic")
            diagnostic = diagnostic if isinstance(diagnostic, Mapping) else {}
            failure.setdefault("phase", diagnostic.get("operation") or "Work.run")
            failure["result_path"] = str(result_path) if result_path is not None else None
        observations: list[dict[str, Any]] = []
        chart_filter: dict[str, Any] = {}
        metrics_truncated = False
        for path in metric_paths:
            text, truncated = cls._read_bounded_file(transport, path, limit=16 * 1024 * 1024)
            metrics_truncated = metrics_truncated or truncated
            for line in text.splitlines():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(value, Mapping):
                    continue
                if value.get("kind") == "chart-filter":
                    chart_filter = {
                        field: [str(item) for item in value.get(field, ())]
                        for field in ("include", "exclude")
                        if isinstance(value.get(field), list)
                    }
                    if isinstance(value.get("display_names"), Mapping):
                        chart_filter["display_names"] = {
                            str(name): str(label) for name, label in value["display_names"].items()
                        }
                    continue
                metric = value.get("value")
                step = value.get("step")
                if (
                    isinstance(metric, int | float)
                    and not isinstance(metric, bool)
                    and isinstance(step, int)
                ):
                    name = str(value.get("name", ""))
                    key = f"{value['split']}_{name}" if value.get("split") else name
                    observations.append({"name": key, "step": step, "value": float(metric)})
        series: dict[str, list[dict[str, float | int]]] = {}
        for observation in observations:
            series.setdefault(str(observation["name"]), []).append(
                {"step": int(observation["step"]), "value": float(observation["value"])}
            )
        objective = detail.get("objective", {})
        objective = objective if isinstance(objective, Mapping) else {}
        objective_metric = str(objective.get("metric", ""))
        objective_mode = str(objective.get("mode", "max"))
        objective_values = series.get(objective_metric, ())
        best_observation = (
            (min if objective_mode == "min" else max)(
                objective_values, key=lambda value: float(value["value"])
            )
            if objective_values
            else None
        )
        best_step = (
            int(best_observation["step"])
            if isinstance(best_observation, Mapping)
            else selected.get("best_step")
        )
        best_objective = (
            float(best_observation["value"])
            if isinstance(best_observation, Mapping)
            else selected.get("best_objective")
        )
        normalized_series: dict[str, Sequence[dict[str, float | int]]] = {
            name: cls._downsample_curve(values, curve_points, preserve_step=best_step)
            for name, values in sorted(series.items())
        }
        latest = {name: values[-1]["value"] for name, values in normalized_series.items() if values}
        return {
            "study_run_version": 1,
            "job_id": job_id,
            "cluster": cluster,
            "key": run_key,
            "placement": dict(placement) if isinstance(placement, Mapping) else None,
            "trial": selected.get("trial"),
            "seed": selected.get("seed"),
            "state": selected.get("state"),
            "gpu_index": selected.get("gpu_index"),
            "gpu_token": selected.get("gpu_token"),
            "parameters": candidate_parameters or dict(selected.get("parameters", {})),
            "objective": dict(objective),
            "current_observed_objective": selected.get("current_observed_objective"),
            "best_observed_objective": selected.get("best_observed_objective", best_objective),
            "final_objective": selected.get("final_objective"),
            "objective_status": dict(selected.get("objective_status", {}))
            if isinstance(selected.get("objective_status"), Mapping)
            else {},
            "current_step": selected.get("latest_step"),
            "best_step": best_step,
            "best_objective": best_objective,
            "chart_filter": chart_filter,
            "started_at_utc": selected.get("started_at_utc"),
            "finished_at_utc": selected.get("finished_at_utc"),
            "duration_seconds": selected.get("duration_seconds"),
            "resources": dict(selected.get("resources", {}))
            if isinstance(selected.get("resources"), Mapping)
            else {},
            "failure": failure,
            "prune_reason": selected.get("prune_reason"),
            "latest_metrics": {**dict(selected.get("latest_metrics", {})), **latest},
            "curves": normalized_series,
            "log": log_text,
            "log_truncated": log_truncated,
            "metrics_truncated": metrics_truncated,
            "artifacts": cls._study_artifacts(persisted, run_dir),
            "paths": {
                "run_dir": str(run_dir) if run_dir is not None else selected.get("run_dir"),
                "log": str(log_path) if log_path is not None else None,
                "metrics": [str(value) for value in metric_paths],
                "result": str(result_path) if result_path is not None else None,
            },
        }

    @staticmethod
    def _study_artifacts(
        result: Mapping[str, Any] | None,
        run_dir: PurePosixPath | None,
    ) -> Sequence[dict[str, Any]]:
        """Build safe, useful artifact locations from one persisted Run result."""
        if result is None or run_dir is None:
            return []
        raw_artifacts = result.get("artifacts", ())
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, str | bytes):
            return []
        artifacts: list[dict[str, Any]] = []
        for raw in raw_artifacts:
            if not isinstance(raw, Mapping):
                continue
            relative_value = raw.get("path")
            if not isinstance(relative_value, str) or not relative_value:
                continue
            relative = PurePosixPath(relative_value)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("Persisted Run contains an unsafe managed artifact path.")
            managed_path = run_dir / relative
            try:
                managed_path.relative_to(run_dir)
            except ValueError as error:
                raise RuntimeError(
                    "Persisted Run contains an artifact outside its owned directory."
                ) from error
            metadata = raw.get("metadata", {})
            metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
            published = metadata.get("published_to")
            published_path = str(published) if isinstance(published, str) and published else None
            retention = str(metadata.get("retention", "managed-internal"))
            retained_managed_path = None if retention == "published-only" else str(managed_path)
            available_path = (
                published_path
                if retention == "published-only" and published_path is not None
                else str(managed_path)
            )
            artifacts.append(
                {
                    "name": str(raw.get("name", relative.name)),
                    "role": str(raw.get("role", "artifact")),
                    "media_type": raw.get("media_type"),
                    "size_bytes": raw.get("size_bytes"),
                    "sha256": raw.get("sha256"),
                    "path": available_path,
                    "managed_path": retained_managed_path,
                    "published_path": published_path,
                    "retention": retention,
                    "metadata": metadata,
                }
            )
        return artifacts

    def _load_study_summary(
        self,
        record: JobRecord,
        transport: Any,
        *,
        view: str = "interactive",
        trial: int = 0,
        run: str = "",
        query: str = "",
    ) -> dict[str, Any] | None:
        """Transfer only the requested host-side projection in bounded verified pages."""
        import base64

        from lambdaforge import study_projection

        archive = self.archives.placement(record)
        if archive is not None:
            profile, transport, owner_root = self.archives.evidence(record)
        else:
            profile = self.catalog.get(record.cluster)
            owner_root = str(PurePosixPath(record.work_dir).parent)
        root = str(PurePosixPath(owner_root) / "study")
        cache_key = f"{record.job_id}:{view}:{trial}:{run}:{query}"
        cached = self._study_projection_cache.get(cache_key)
        # The stdlib reader travels with the controller: old installed workers receive the same
        # current projection, never a legacy full payload. Prefer the recorded compatible Python;
        # a cluster's system python3 can be older than the supported managed runtime.
        from lambdaforge.analysis.report_assets import reader_prelude

        script = (
            "from __future__ import annotations\n"
            + (reader_prelude() if view == "report-sections" else "")
            + Path(study_projection.__file__)
            .read_text(encoding="utf-8")
            .replace("from __future__ import annotations\n", "")
            + (
                "\nimport sys\n"
                "json.dump(projection_page(sys.argv[1],json.loads(sys.argv[2])),sys.stdout,"
                "separators=(',',':'))\n"
            )
        )
        python = self.evidence_python(record, profile)
        prefix: tuple[str, ...] = (python,)
        if profile.transport == "local":
            if os.path.isabs(python) and not Path(python).is_file():
                prefix = (sys.executable,)
        else:
            assert profile.storage is not None
            storage = (
                (record.metadata.get("provider_storage") or {})
                if profile.name == record.cluster else {}
            )
            state_root = storage.get("state_root", profile.storage.state_root)
            # Read-only argv dispatch: no site GPU wrapper/claim, no shell interpolation of data.
            # A collected historical environment may use the active managed interpreter instead.
            choose = """
preferred=$1; fallback=$2; first_pointer=$3; second_pointer=$4; shift 4
if command -v "$preferred" >/dev/null 2>&1; then exec "$preferred" "$@"; fi
for pointer in "$first_pointer" "$second_pointer"; do
 if [ -r "$pointer" ]; then
  IFS= read -r active < "$pointer"
  if [ -x "$active" ]; then exec "$active" "$@"; fi
 fi
done
exec "$fallback" "$@"
"""
            prefix = (
                "sh",
                "-c",
                choose,
                "study-reader",
                python,
                profile.python,
                str(PurePosixPath(state_root) / "active-environment"),
                str(PurePosixPath(profile.workspace) / ".lambdaforge" / "active-environment"),
            )
        for _attempt in range(3):
            offset = 0
            fingerprint = cached[0] if cached is not None else ""
            chunks: list[bytes] = []
            while True:
                request = {
                    "view": view,
                    "archive_source": archive.source_path if archive else None,
                    "trial": trial,
                    "run": run,
                    "query": query,
                    "offset": offset,
                    "fingerprint": fingerprint,
                }
                result = transport.run(
                    (*prefix, "-c", script, root, json.dumps(request)),
                    timeout=120.0 if view.startswith("analysis") else 30.0,
                )
                if result.returncode != 0:
                    detail = result.stderr.strip() or result.stdout.strip()
                    if len(detail) > 1800:
                        detail = detail[:400] + "\n…\n" + detail[-1400:]
                    raise RuntimeError(f"Could not read Study {view}: {detail}")
                if len(result.stdout.encode("utf-8")) > 1024 * 1024:
                    raise RuntimeError("Study read response exceeded its per-page safety limit.")
                try:
                    envelope = json.loads(result.stdout)
                except json.JSONDecodeError as error:
                    raise RuntimeError("Corrupt Study page response.") from error
                if not isinstance(envelope, dict):
                    raise RuntimeError("Invalid Study page response.")
                if envelope.get("missing"):
                    return None
                if envelope.get("unchanged"):
                    if offset or cached is None or envelope.get("fingerprint") != cached[0]:
                        raise RuntimeError("Invalid unchanged Study generation.")
                    return dict(cached[1])
                if envelope.get("restart"):
                    cached = None
                    break
                current = str(envelope.get("fingerprint", ""))
                if offset and fingerprint != current:
                    raise RuntimeError("Study page changed generation without a restart.")
                fingerprint = current
                try:
                    chunk = base64.b64decode(envelope["data"], validate=True)
                except (ValueError, TypeError, KeyError) as error:
                    raise RuntimeError("Corrupt Study page encoding.") from error
                next_offset = envelope.get("next_offset")
                if (
                    len(chunk) > 512 * 1024
                    or not isinstance(next_offset, int)
                    or isinstance(next_offset, bool)
                    or not isinstance(envelope.get("eof"), bool)
                    or envelope.get("offset") != offset
                    or next_offset != offset + len(chunk)
                ):
                    raise RuntimeError("Invalid Study page cursor.")
                chunks.append(chunk)
                if envelope.get("eof"):
                    try:
                        value = json.loads(b"".join(chunks))
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise RuntimeError("Corrupt Study projection.") from error
                    if not isinstance(value, dict):
                        raise RuntimeError("Invalid Study projection.")
                    if view == "interactive" and value.get("study_telemetry_version") != 1:
                        raise RuntimeError("Unsupported Study telemetry.")
                    if view == "report-sections":
                        for section in value.get("sections", ()):
                            if isinstance(section.get("bundle"), Mapping):
                                section["bundle"]["source"]["job_id"] = record.job_id
                                section["bundle"]["source"]["remote"] = profile.transport != "local"
                    self._study_projection_cache[cache_key] = (fingerprint, value)
                    if len(self._study_projection_cache) > 32:
                        self._study_projection_cache.pop(next(iter(self._study_projection_cache)))
                    return value
                if next_offset <= offset:
                    raise RuntimeError("Study pagination made no forward progress.")
                offset = next_offset
        raise RuntimeError("Study changed during reading; retry on the next refresh.")

    def _owned_study_path(self, record: JobRecord, value: Any) -> PurePosixPath | None:
        if not isinstance(value, str) or not value:
            return None
        root = PurePosixPath(self.archives.relocate(record, record.work_dir))
        path = PurePosixPath(self.archives.relocate(record, value))
        if not path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"Unsafe study evidence path for {record.job_id}.")
        try:
            path.relative_to(root)
        except ValueError as error:
            if self._owned_local_study_path(record, path):
                return path
            recovery = record.metadata.get("recovery_execution_dir")
            owner_id = record.metadata.get("recovery_owner_job")
            if isinstance(recovery, str) and isinstance(owner_id, str):
                owner = self.get(owner_id, refresh=False)
                if owner.cluster != record.cluster:
                    raise RuntimeError("Recovery evidence belongs to another cluster.") from error
                owner_root = PurePosixPath(owner.work_dir)
                if (
                    owner.cluster == "local"
                    and self.catalog.get(owner.cluster).transport == "local"
                ):
                    from lambdaforge.work.runner import WorkRunner

                    source = Path(
                        str(owner.metadata.get("source_config_path") or owner.config_path)
                    )
                    owner_root = PurePosixPath(
                        str(WorkRunner._project_root(source.parent) / ".lambdaforge" / "runs")
                    )
                recovery_root = PurePosixPath(recovery)
                if (
                    owner_id in record.metadata.get("recovery_dependencies", ())
                    and recovery_root.is_absolute()
                    and ".." not in recovery_root.parts
                    and recovery_root.is_relative_to(owner_root)
                    and path.is_relative_to(recovery_root / "runs")
                ):
                    return path
            raise RuntimeError(
                f"Study evidence escaped the Job work root for {record.job_id}."
            ) from error
        return path

    def _owned_local_study_path(self, record: JobRecord, path: PurePosixPath) -> bool:
        """Accept only the sealed local Execution belonging to this project's Work.

        Local Runs live in the scientific project, independently of the provider
        allocation directory. Never whitelist the whole project or trust a
        telemetry-supplied root.
        """
        if self.catalog.get(record.cluster).transport != "local":
            return False
        source = record.metadata.get("source_config_path") or record.config_path
        fingerprint = record.metadata.get("scientific_identity")
        name = record.metadata.get("name")
        if (
            not isinstance(source, str)
            or not Path(source).is_absolute()
            or ".." in Path(source).parts
            or not isinstance(fingerprint, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", fingerprint) is None
            or not isinstance(name, str)
        ):
            return False
        from lambdaforge.ProjectContext import ProjectContext
        from lambdaforge.work.recovery import read_owned_json

        context = ProjectContext.discover(Path(source).parent)
        if str(context.root) != record.metadata.get(
            "project_root"
        ) or context.project_id != record.metadata.get("project_id"):
            return False
        slug = "".join(c if c.isalnum() or c in "-_." else "-" for c in name).strip(".-")
        root = context.root / ".lambdaforge" / "runs" / (slug or "work")
        try:
            relative = path.relative_to(PurePosixPath(str(root)))
            execution_id = relative.parts[0]
            if (
                len(relative.parts) < 3
                or relative.parts[1] != "runs"
                or re.fullmatch(
                    "execution-" + fingerprint[7:23] + r"(?:-[0-9a-f]{8})?",
                    execution_id,
                )
                is None
            ):
                return False
            execution = root / execution_id
            if Path(str(path)).resolve() != Path(str(path)):
                return False
            origin = read_owned_json(execution / "execution.json")
        except (OSError, ValueError, IndexError):
            return False
        return (
            origin.get("execution_manifest_version") == 1
            and (
                origin.get("job_id") == record.job_id
                # Historical direct local executions have no provider Job stamp.
                # Only their exact canonical scientific Execution is admissible;
                # unstamped deliberate reruns remain outside this Job's scope.
                or origin.get("job_id") is None
                and execution_id == "execution-" + fingerprint[7:23]
            )
            and origin.get("execution_id") == execution_id
            and origin.get("scientific_fingerprint") == fingerprint
            and origin.get("name") == name
            and origin.get("source") == source
        )

    @staticmethod
    def _read_study_log(
        transport: Any, path: PurePosixPath | None, *, tail: int | None
    ) -> tuple[str, bool]:
        if path is None:
            return "", False
        if tail is not None:
            result = transport.run(("tail", "-n", str(tail), str(path)), timeout=30.0)
            return (result.stdout if result.returncode == 0 else ""), False
        return JobService._read_bounded_file(transport, path, limit=8 * 1024 * 1024)

    @staticmethod
    def _read_bounded_file(transport: Any, path: PurePosixPath, *, limit: int) -> tuple[str, bool]:
        linked = transport.run(("test", "-L", str(path)), timeout=10.0)
        if linked.returncode == 0:
            return "", False
        size_result = transport.run(("wc", "-c", str(path)), timeout=10.0)
        if size_result.returncode != 0:
            return "", False
        try:
            size = int(size_result.stdout.strip().split()[0])
        except (ValueError, IndexError):
            return "", False
        command = ("cat", str(path)) if size <= limit else ("tail", "-c", str(limit), str(path))
        result = transport.run(command, timeout=30.0)
        return (result.stdout if result.returncode == 0 else ""), size > limit

    @staticmethod
    def _downsample_curve(
        values: Sequence[Mapping[str, Any]],
        maximum: int,
        *,
        preserve_step: int | None = None,
    ) -> Sequence[dict[str, float | int]]:
        ordered = sorted(
            ({"step": int(value["step"]), "value": float(value["value"])} for value in values),
            key=lambda value: value["step"],
        )
        # Last writer wins for duplicate metric/step observations (for example final adoption).
        unique = {int(value["step"]): value for value in ordered}
        compact = [unique[key] for key in sorted(unique)]
        if len(compact) <= maximum:
            return compact
        indices = {round(index * (len(compact) - 1) / (maximum - 1)) for index in range(maximum)}
        preserved = next(
            (
                index
                for index, value in enumerate(compact)
                if preserve_step is not None and int(value["step"]) == preserve_step
            ),
            None,
        )
        if preserved is not None and preserved not in indices:
            indices.add(preserved)
            removable = sorted(
                indices - {0, len(compact) - 1, preserved},
                key=lambda index: (abs(index - preserved), index),
            )
            if removable:
                indices.remove(removable[0])
        return [compact[index] for index in sorted(indices)]

    def _scientific_result(self, record: JobRecord) -> dict[str, Any] | None:
        _profile, transport, root = self.archives.evidence(record)
        exact = str(PurePosixPath(root) / "result.json")

        def load(path: str, *, require_job_match: bool) -> dict[str, Any] | None:
            linked = transport.run(("test", "-L", path), timeout=15.0)
            if linked.returncode == 0:
                return None
            loaded = transport.run(("cat", path), timeout=30.0)
            if loaded.returncode != 0 or not loaded.stdout.strip():
                return None
            if len(loaded.stdout.encode("utf-8")) > 32 * 1024 * 1024:
                raise RuntimeError(f"Scientific result exceeds the 32 MiB diagnostic limit: {path}")
            try:
                value = json.loads(loaded.stdout)
            except (ValueError, TypeError) as error:
                raise RuntimeError(
                    f"Corrupt scientific result for {record.job_id}: {path}"
                ) from error
            if not isinstance(value, Mapping) or value.get("execution_result_version") != 1:
                raise RuntimeError(f"Unsupported scientific result for {record.job_id}: {path}")
            if require_job_match:
                runs = value.get("runs", ())
                if not isinstance(runs, Sequence) or not any(
                    isinstance(run, Mapping) and run.get("job_id") == record.job_id for run in runs
                ):
                    return None
            failures = scientific_failures(value, result_path=path)
            return {
                "path": path,
                "status": value.get("status"),
                "failure": failures[0] if failures else None,
                "failures": list(failures),
                "result": dict(value),
            }

        current = load(exact, require_job_match=False)
        if current is not None:
            return current
        if not record.state.terminal:
            # Legacy discovery is only needed once an old Work has finished. Avoid a remote
            # directory scan on every live-log refresh while no aggregate result can exist yet.
            return None

        legacy_root = str(PurePosixPath(root) / "work" / ".lambdaforge" / "runs")
        discovered = transport.run(
            (
                "find",
                legacy_root,
                "-mindepth",
                "3",
                "-maxdepth",
                "3",
                "-type",
                "f",
                "-name",
                "result.json",
                "-print",
            ),
            timeout=15.0,
        )
        if discovered.returncode != 0:
            return None
        for path in discovered.stdout.splitlines()[:64]:
            selected = path.strip()
            if selected and selected != exact:
                legacy = load(selected, require_job_match=True)
                if legacy is not None:
                    return legacy
        return None

    def log_report(
        self,
        job_id: str,
        *,
        tail: int | None = None,
        include_traceback: bool = False,
    ) -> dict[str, Any]:
        """Return human log text plus its structured terminal scientific failure."""
        record = self.get(job_id)
        lifecycle = [self._format_event(value) for value in self.events(job_id)]
        remote = record.metadata.get("remote_state", {})
        remote = remote if isinstance(remote, Mapping) else {}
        heartbeat = remote.get("heartbeat_at_utc")
        if heartbeat:
            lifecycle.append(
                f"[{heartbeat}] [runtime] {record.state.value}: supervisor heartbeat observed."
            )
        provider_message = remote.get("message")
        if provider_message:
            lifecycle.append(
                f"[{remote.get('updated_at_utc', record.updated_at_utc)}] [runtime] "
                f"{remote.get('state', record.state.value)}: {provider_message}"
            )
        observed = datetime.now(timezone.utc).isoformat()
        lifecycle.append(
            f"[{observed}] [observation] {record.state.value}: "
            + (
                "current provider observation completed; scientific progress requires "
                "application output or artifacts."
                if record.scheduler_id is not None
                else "local controller record is available; the scheduler has not acknowledged "
                "this job yet."
            )
        )
        parts = ["== LambdaForge lifecycle ==", *(lifecycle or ["No lifecycle events recorded."])]
        controller_log = self.store.root / "submissions" / job_id / "controller.log"
        controller = ""
        if controller_log.is_file() and not controller_log.is_symlink():
            try:
                controller = controller_log.read_text(encoding="utf-8", errors="replace")
            except OSError:
                controller = ""
        if controller.strip():
            controller_lines = controller.splitlines()
            parts.extend(
                (
                    "",
                    "== LambdaForge submission worker ==",
                    *(controller_lines[-tail:] if tail else controller_lines),
                )
            )
        scientific = self.scientific_logs(job_id, tail=tail)
        parts.extend(
            (
                "",
                "== Scientific output (consumer code) ==",
                scientific.rstrip() or "No scientific output has been emitted yet.",
            )
        )
        result = (
            self._scientific_result(record)
            if record.scheduler_id is not None
            and (record.state.terminal or record.state is JobState.UNKNOWN)
            else None
        )
        failures = result.get("failures", ()) if result is not None else ()
        if isinstance(failures, Sequence):
            failure_section = render_scientific_failures(
                tuple(value for value in failures if isinstance(value, Mapping)),
                existing_output=scientific,
                include_traceback=include_traceback,
            )
            if failure_section:
                parts.extend(("", failure_section))
        text = "\n".join(parts).rstrip() + "\n"
        return {
            "job_id": record.job_id,
            "cluster": record.cluster,
            "state": record.state.value,
            "text": text,
            "failure": result.get("failure") if result is not None else None,
            "failures": list(failures) if isinstance(failures, Sequence) else [],
            "result_path": result.get("path") if result is not None else None,
        }

    def logs(
        self,
        job_id: str,
        *,
        tail: int | None = None,
        include_traceback: bool = False,
    ) -> str:
        """Return labelled lifecycle/science streams and any persisted terminal failure."""
        return str(
            self.log_report(
                job_id,
                tail=tail,
                include_traceback=include_traceback,
            )["text"]
        )

    def cancel(self, job_id: str) -> JobRecord:
        """Cancel through the provider and persist the transition."""
        record = self.get(job_id)
        reconciling_cancelled = (
            record.state is JobState.CANCELLED
            and record.scheduler == "local"
            and record.scheduler_id is not None
        )
        if record.state.terminal and not reconciling_cancelled:
            return record
        if record.scheduler_id is None:
            if self._execution_queue_related(record):
                self._abort_pending_queue(record)
            record = record.with_updates(
                state=JobState.CANCELLED,
                metadata={**dict(record.metadata), "cancelled_before_scheduler": True},
                updated_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            self.store.write(record)
            self.store.append_event(
                job_id,
                state=record.state.value,
                phase=str(record.metadata.get("submission_phase", "preparation")),
                message="Job cancelled before scheduler acknowledgement.",
            )
            return record
        _profile, _transport, scheduler = self._provider(record)
        scheduler.cancel(record.scheduler_id)
        record = record.with_updates(
            state=JobState.CANCELLED,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.store.write(record)
        self.store.append_event(
            job_id,
            state=record.state.value,
            message="Scheduler cancellation requested.",
            source="scheduler",
        )
        return record

    def pause(self, job_id: str) -> JobRecord:
        """Pause only when the authoritative scheduler advertises support."""
        return self._lifecycle(job_id, "pause", JobState.PAUSED)

    def resume(self, job_id: str) -> JobRecord:
        """Resume only when the authoritative scheduler advertises support."""
        return self._lifecycle(job_id, "resume", JobState.RUNNING)

    def delete(
        self, job_id: str, *, allow_unknown: bool = False, deleting_jobs: Sequence[str] = ()
    ) -> None:
        """Delete local metadata, optionally forgetting an unverifiable UNKNOWN record.

        ``allow_unknown`` never touches a scheduler or remote workspace.  It exists
        for the explicit preview/apply history operation in :class:`WorkService`.
        """
        record = self.get(job_id, refresh=False)
        if self.archives.status(record).verified:
            raise ValueError("Job history is the placement index for a verified archive.")
        if self.series_dependents(job_id):
            raise ValueError("Job state is retained by a Study series.")
        if set(self.result_dependents(job_id)) - set(deleting_jobs):
            raise ValueError(
                "Job evidence is retained by a planned, active or recoverable consumer."
            )
        if set(self.recovery_dependents(job_id)) - set(deleting_jobs):
            raise ValueError(
                "Job state is retained by a recovered Study; delete its latest history first."
            )
        if not record.state.terminal and not (allow_unknown and record.state is JobState.UNKNOWN):
            raise ValueError("Only terminal job metadata can be deleted.")
        self.store.delete(job_id)

    def reconcile(
        self, *, cluster: str | None = None, all_clusters: bool = False
    ) -> tuple[JobRecord, ...]:
        """Coalesce monitor/Console observations while retaining cross-cluster parallelism."""
        from lambdaforge.controlplane.ObservationGate import ObservationGate

        names = self.catalog.names() if all_clusters else (cluster or "local",)

        def probe_cluster(name: str) -> tuple[JobRecord, ...]:
            with ObservationGate(self.store.root, name) as probe:
                if not probe:
                    return tuple(
                        record for record in self.store.records() if record.cluster == name
                    )
                records = self._reconcile(cluster=name)
            return tuple(self.archives.observe(record) for record in records)

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(names)))) as executor:
            results = executor.map(probe_cluster, names)
            return tuple(record for group in results for record in group)

    def _reconcile(
        self, *, cluster: str | None = None, all_clusters: bool = False
    ) -> tuple[JobRecord, ...]:
        """Merge exact provider facts while the cluster's observation gate is held."""
        names = self.catalog.names() if all_clusters else (cluster or "local",)
        discovered: list[JobRecord] = []
        inventories: dict[str, tuple[Mapping[str, object], ...]] = {}
        attempts = {name: datetime.now(timezone.utc).isoformat() for name in names}
        failures: dict[str, Exception] = {}
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(names)))) as executor:
            futures = {executor.submit(self._inventory, name): name for name in names}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    inventories[name] = future.result()
                except Exception as error:
                    failures[name] = error
        known = self.store.records()
        for record in known:
            if record.cluster in failures and not record.state.terminal:
                self.observation_failed(
                    record.job_id,
                    failures[record.cluster],
                    started=attempts[record.cluster],
                    source="inventory",
                )
        for name in names:
            if name in failures:
                continue
            profile = self.catalog.get(name)
            seen: set[str] = set()
            for item in inventories.get(name, ()):
                request = item.get("request")
                state_value = item.get("state")
                if not isinstance(request, Mapping) or not isinstance(state_value, Mapping):
                    continue
                job_id = str(request.get("job_id", ""))
                if not job_id.startswith("job-"):
                    continue
                seen.add(job_id)
                try:
                    previous = self.store.get(job_id)
                except FileNotFoundError:
                    previous = None
                if previous is not None and previous.cluster != name:
                    raise ValueError("Provider inventory Job identity belongs to another cluster.")
                item_error = item.get("observation_error")
                if isinstance(item_error, Mapping):
                    # The directory name is a routing key, not scientific/ownership
                    # evidence. Never adopt a failed probe as a new native Job.
                    if previous is not None:
                        discovered.append(
                            self.observation_failed(
                                job_id,
                                ValueError(
                                    f"Could not observe {job_id}: "
                                    f"{item_error['type']}: {item_error['message']}"
                                ),
                                started=attempts[name],
                                source="inventory",
                            )
                        )
                    continue
                now = datetime.now(timezone.utc).isoformat()
                state = JobState(str(state_value.get("state", JobState.UNKNOWN.value)))
                previous_remote = (
                    previous.metadata.get("remote_state", {}) if previous is not None else {}
                )
                previous_remote = (
                    dict(previous_remote) if isinstance(previous_remote, Mapping) else {}
                )
                # Provider state files contain the current scheduler/supervisor facts,
                # not every piece of scientific telemetry observed earlier.  Merging
                # preserves durable Study evidence when a terminal inventory is terser
                # than the preceding live refresh.
                reconciled_remote = {**previous_remote, **dict(state_value)}
                if isinstance(previous_remote.get("study"), Mapping) and not isinstance(
                    state_value.get("study"), Mapping
                ):
                    reconciled_remote["study"] = dict(previous_remote["study"])
                record = (
                    previous.with_updates(
                        state=state,
                        metadata={
                            **dict(previous.metadata),
                            "remote_state": reconciled_remote,
                            "last_refresh_at_utc": now,
                        },
                        updated_at_utc=now,
                    )
                    if previous is not None
                    else JobRecord(
                        job_id=job_id,
                        cluster=name,
                        scheduler=profile.scheduler,
                        scheduler_id=job_id,
                        state=state,
                        command=tuple(str(value) for value in request.get("command", ())),
                        work_dir=str(request.get("work_dir", "")),
                        resources=request.get("resources", {}),
                        created_at_utc=str(request.get("created_at_utc", now)),
                        updated_at_utc=now,
                        metadata={
                            "reconciled": True,
                            "remote_state": reconciled_remote,
                            **(
                                {"study_expected": request["study_expected"]}
                                if isinstance(request.get("study_expected"), bool)
                                else {}
                            ),
                        },
                        job_type="command",
                    )
                )
                if previous is None:
                    self.store.write(record)
                record = self.store.record_observation(
                    job_id,
                    started=attempts[name],
                    finished=now,
                    source="inventory",
                    state=state,
                    details=reconciled_remote,
                )
                if previous is None or previous.state is not state:
                    self.store.append_event(
                        job_id,
                        state=state.value,
                        message=(
                            "Durable supervisor state discovered during reconciliation."
                            if previous is None
                            else (
                                "Provider state changed from "
                                f"{previous.state.value} to {state.value}."
                            )
                        ),
                        source="provider",
                    )
                discovered.append(record)
            # A successful but empty/partial inventory is not an outage, nor proof of death.
            # SLURM's base inventory is intentionally absent; its queue/accounting is queried
            # by get(), so never manufacture a new SLURM observation here.
            if profile.scheduler != "slurm":
                for previous in known:
                    if (
                        previous.cluster == name
                        and not previous.state.terminal
                        and previous.scheduler_id
                        and previous.job_id not in seen
                    ):
                        self.store.record_observation(
                            previous.job_id,
                            started=attempts[name],
                            finished=datetime.now(timezone.utc).isoformat(),
                            source="inventory",
                            state=JobState.UNKNOWN,
                            details={
                                "provider_observation": "unknown",
                                "observation_reason": "NOT_IN_PROVIDER_INVENTORY",
                            },
                        )
        return tuple(discovered)

    def _inventory(self, cluster: str) -> tuple[Mapping[str, object], ...]:
        profile = self.catalog.get(cluster)
        scheduler = self.factory.scheduler(profile, self.factory.transport(profile))
        values = tuple(scheduler.inventory())
        if any(
            not isinstance(value, Mapping)
            or not isinstance(value.get("request"), Mapping)
            or not isinstance(value.get("state"), Mapping)
            for value in values
        ):
            raise ValueError("Provider inventory contains corrupt or partial Job records.")
        for value in values:
            if "observation_error" not in value:
                continue
            error = value["observation_error"]
            request, state = value["request"], value["state"]
            assert isinstance(request, Mapping) and isinstance(state, Mapping)
            job_id = request.get("job_id")
            if (
                not isinstance(error, Mapping)
                or not isinstance(error.get("type"), str)
                or not isinstance(error.get("message"), str)
                or not isinstance(job_id, str)
                or state.get("job_id") != job_id
                or state.get("state") != JobState.UNKNOWN.value
            ):
                raise ValueError("Provider inventory contains a malformed per-Job error.")
            self.store._validate_id(job_id)
        return values

    def _lifecycle(self, job_id: str, operation: str, target: JobState) -> JobRecord:
        record = self.get(job_id)
        if record.scheduler_id is None:
            raise ValueError("The job has no scheduler identity.")
        profile, _transport, scheduler = self._provider(record)
        capability = getattr(scheduler.capabilities, f"supports_{operation}")
        if not capability:
            raise LambdaForgeError(
                DiagnosticClassifier().classify(
                    RuntimeError(f"{operation.title()} is not supported by this scheduler."),
                    DiagnosticContext(
                        ("jobs", operation, job_id),
                        f"job {operation}",
                        record.cluster,
                    ),
                )
            )
        getattr(scheduler, operation)(record.scheduler_id)
        metadata = dict(record.metadata)
        if target is JobState.PAUSED:
            metadata["pause_warning"] = "RAM/VRAM and GPU leases may remain allocated."
        record = record.with_updates(
            state=target,
            metadata=metadata,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.store.write(record)
        self.store.append_event(
            job_id,
            state=record.state.value,
            message=f"Job {operation} requested through the scheduler.",
            source="scheduler",
        )
        return record

    def job_root(self, record: JobRecord) -> str:
        """Return the exact provider Job root recorded for one durable local Job.

        Current records contain an absolute local storage descriptor.  The source-relative
        fallback intentionally supports Jobs submitted before that descriptor existed, when the
        detached submission worker resolved the built-in local workspace from the YAML directory.
        """
        profile = self.catalog.get(record.cluster)
        if profile.transport != "local":
            recorded = record.metadata.get("provider_storage")
            if isinstance(recorded, Mapping) and recorded.get("run_root"):
                return str(recorded["run_root"])
            remote_work = PurePosixPath(record.work_dir)
            if remote_work.name == "work" and remote_work.parent.name == record.job_id:
                return str(remote_work.parent.parent)
            assert profile.storage is not None
            return profile.storage.job_root
        storage = record.metadata.get("local_storage")
        if isinstance(storage, Mapping) and storage.get("run_root"):
            root = Path(str(storage["run_root"])).expanduser()
            if root.is_absolute():
                return str(root.resolve())
        work = Path(record.work_dir).expanduser()
        candidates: list[Path] = []
        if work.is_absolute():
            candidates.append(work)
        else:
            source = record.metadata.get("source_config_path") or record.config_path
            if source:
                candidates.append(Path(str(source)).expanduser().resolve().parent / work)
            candidates.append(Path.cwd().resolve() / work)
        valid: list[Path] = []
        for candidate in candidates:
            selected = candidate.resolve(strict=False)
            if selected.name == "work" and selected.parent.name == record.job_id:
                valid.append(selected.parent.parent)
        if not valid:
            raise RuntimeError(
                f"Persisted local work directory is not owned by {record.job_id}: {record.work_dir}"
            )
        for root in valid:
            if (root / record.job_id / "state.json").is_file():
                return str(root)
        return str(valid[0])

    def _provider(self, record: JobRecord) -> tuple[Any, Any, Any]:
        """Resolve a provider using per-Job local roots and current remote credentials."""
        profile = self.catalog.get(record.cluster)
        if profile.transport != "local":
            recorded = record.metadata.get("provider_storage")
            assert profile.storage is not None
            authored_storage = self.catalog.definition(record.cluster).storage
            assert authored_storage is not None
            remote_storage = (
                ClusterStoragePolicy.from_mapping(recorded, workspace=profile.workspace)
                if isinstance(recorded, Mapping)
                else replace(authored_storage, run_root=self.job_root(record))
            )
            profile = replace(profile, storage=remote_storage)
        if profile.transport == "local":
            storage = record.metadata.get("local_storage")
            workspace = str(record.metadata.get("local_workspace") or profile.workspace)
            if isinstance(storage, Mapping):
                local_storage = ClusterStoragePolicy.from_mapping(storage, workspace=workspace)
            else:
                assert profile.storage is not None
                local_storage = replace(profile.storage, run_root=self.job_root(record))
            profile = replace(profile, workspace=workspace, storage=local_storage)
        transport = self.factory.transport(profile)
        return profile, transport, self.factory.scheduler(profile, transport)

    @classmethod
    def _submission_profile(
        cls,
        profile: Any,
        *,
        config_path: str | None,
        work_dir: str | Path,
    ) -> Any:
        """Anchor built-in local storage to the consumer project before detaching."""
        if profile.transport != "local":
            return profile
        start = (
            Path(config_path).expanduser().resolve().parent
            if config_path is not None
            else Path(work_dir).expanduser().resolve()
        )
        base = next(
            (
                candidate
                for candidate in (start, *start.parents)
                if (candidate / "pyproject.toml").is_file()
            ),
            start,
        )

        def anchored(value: str | None) -> str | None:
            if value is None:
                return None
            selected = Path(value).expanduser()
            resolved = selected.resolve() if selected.is_absolute() else (base / selected).resolve()
            return str(resolved)

        assert profile.storage is not None
        shared_state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        storage = replace(
            profile.storage,
            state_root=str(anchored(profile.storage.state_root)),
            cache_root=str(anchored(profile.storage.cache_root)),
            run_root=str(anchored(profile.storage.run_root)),
            dataset_root=anchored(profile.storage.dataset_root),
            lease_root=(
                str(anchored(profile.storage.lease_root))
                if profile.storage.lease_root is not None
                else str((shared_state / "lambdaforge" / "leases").resolve())
            ),
        )
        return replace(profile, workspace=str(anchored(profile.workspace)), storage=storage)

    @staticmethod
    def _phase_message(phase: str) -> str:
        return {
            "validation": "Configuration validated; resolving the execution context.",
            "runtime": "Resolving a compatible remote Python and PyTorch/CUDA plan.",
            "bundle": "Building or reusing the content-addressed execution bundle.",
            "staging": "Staging the execution bundle and declared bounded inputs.",
            "environment": "Preparing or verifying the immutable remote environment.",
            "scheduler": "Environment ready; handing the job to the scheduler.",
        }.get(phase, f"Preparation entered phase {phase}.")

    @staticmethod
    def _format_event(value: Mapping[str, Any]) -> str:
        timestamp = str(value.get("timestamp_utc", "-"))
        phase = str(value.get("phase") or value.get("source") or "lifecycle")
        state = str(value.get("state", "unknown"))
        return f"[{timestamp}] [{phase}] {state}: {value.get('message', '')}"

    def extension_evidence(self, job_id: str, *, allow_partial: bool = False) -> dict[str, Any]:
        """Inspect fixed evidence on the recorded host, in bounded metadata-only pages.

        The reader is supplied by this controller; an old immutable scientific environment
        need not install the new extension UI. Native Work/recovery identity checks still run
        on the host where typed inputs and dataset identities can actually be resolved.
        """
        import base64

        from lambdaforge.work.extension_evidence import (
            _approved_recovery_codes,
            inspect_extension_execution,
            read_extension_configuration,
            recovery_code_cohort,
        )
        from lambdaforge.work.result_projection import page

        record = self.get(job_id, refresh=False)
        partial = allow_partial and record.state.value in {"failed", "cancelled", "timeout"}
        if (record.state.value != "succeeded" and not partial) or record.metadata.get("fleet"):
            raise ValueError(
                "Extension requires a successful non-Fleet native Job; use retry first."
            )
        if partial:
            self._verify_recovery_provider(record)
        profile, transport, owner_root = self.archives.evidence(record)
        archive = self.archives.placement(record)
        python = self.evidence_python(record, profile)
        owner, recovery = self._extension_execution_owner(record)
        allowed = [self.archives.relocate(record, owner.work_dir)]
        if archive is None and profile.transport == "local" and self.store.project is not None:
            allowed.append(str(self.store.project.root / ".lambdaforge/runs"))
        pointer = PurePosixPath(owner_root) / "result.json"
        if owner.job_id != record.job_id and (
            not pointer.is_absolute() or ".." in pointer.parts
            or pointer.parent.name != record.job_id
            or PurePosixPath(record.work_dir).name != "work"
        ):
            raise ValueError("Unsafe extension recovery Job result location.")
        script = (
            "from __future__ import annotations\n"
            "import sys,json,hashlib\nfrom typing import Any,Mapping\nfrom pathlib import Path\n"
            + "from pathlib import PurePosixPath\n"
            + inspect.getsource(relocated_path)
            + "\n"
            + inspect.getsource(read_extension_configuration)
            + "\n"
            + inspect.getsource(recovery_code_cohort)
            + "\n"
            + inspect.getsource(_approved_recovery_codes)
            + "\n"
            + inspect.getsource(inspect_extension_execution)
            + "\n"
            + inspect.getsource(page)
            + "\nrequest=json.loads(sys.argv[1])\n"
            "from lambdaforge.work.recovery import read_owned_json\n"
            "path=Path(request['result_path'])\n"
            "if path.resolve()!=path:\n"
            " raise ValueError('Unsafe extension Job result path')\n"
            "if path.exists() or path.is_symlink() or not request['recovery']:\n"
            " result=read_owned_json(path)\n"
            " root=Path(result['execution_dir'])\n"
            " if request['recovery'] and (result.get('execution_id')!=root.name"
            " or request['status']=='succeeded' and result.get('status')!='succeeded'):\n"
            "  raise ValueError('Retry result does not attest its completed Execution')\n"
            "else:\n"
            " root=Path(request['recovery'])\n"
            "original=None\n"
            "if request['archive_source'] is not None:\n"
            " original=str(root)\n"
            " root=Path(relocated_path(original,request['archive_source'],str(path.parent)))\n"
            " if str(root)==original: raise ValueError('Unowned archived Execution')\n"
            "if (request['recovery'] and root!=Path(request['recovery'])) or"
            " not root.is_absolute() or root.resolve()!=root or not any(\n"
            " root.is_relative_to(Path(p)) for p in request['allowed']):\n"
            " raise ValueError('Extension evidence escaped native provider ownership')\n"
            "value=inspect_extension_execution(str(root), request['execution_job'],"
            "allow_partial=request['allow_partial'],original_directory=original)\n"
            "print(json.dumps(page(value,request['offset']),separators=(',',':')))\n"
        )
        chunks: list[bytes] = []
        offset, digest = 0, None
        while True:
            request = {
                "result_path": str(pointer),
                "archive_source": archive.source_path if archive else None,
                "recovery": recovery,
                "status": record.state.value,
                "allowed": allowed,
                "execution_job": owner.job_id,
                "allow_partial": partial,
                "offset": offset,
            }
            assert profile.storage is not None
            environment = (
                "env",
                f"LAMBDAFORGE_CLUSTER={profile.name}",
                "LAMBDAFORGE_DATASET_REGISTRY="
                + str(PurePosixPath(profile.storage.state_root) / "datasets.json"),
                f"LAMBDAFORGE_DATASET_ROOT={profile.storage.dataset_root or ''}",
                f"LAMBDAFORGE_PRODUCT_ROOT={profile.storage.product_root}",
                f"LAMBDAFORGE_STORAGE_POLICY={json.dumps(profile.storage.to_dict())}",
            )
            response = transport.run(
                (
                    *environment,
                    *ControlPlaneFactory.reader_command(profile, preferred=python),
                    "-c",
                    script,
                    json.dumps(request),
                ),
                timeout=60,
            )
            if response.returncode:
                raise ValueError("Cannot inspect extension evidence: " + response.stderr[-2000:])
            if len(response.stdout.encode()) > 1024**2:
                raise ValueError("Extension evidence page exceeds its wire bound.")
            envelope = json.loads(response.stdout)
            chunk = base64.b64decode(envelope["data"], validate=True)
            if (
                len(chunk) > 512 * 1024
                or envelope.get("offset") != offset
                or envelope.get("next_offset") != offset + len(chunk)
                or type(envelope.get("eof")) is not bool
                or digest is not None
                and digest != envelope.get("fingerprint")
            ):
                raise ValueError("Extension evidence changed during inspection; retry preview.")
            digest = envelope["fingerprint"]
            chunks.append(chunk)
            offset += len(chunk)
            if offset > 64 * 1024**2 or not chunk and not envelope["eof"]:
                raise ValueError("Extension metadata exceeds its bounded inventory contract.")
            if envelope["eof"]:
                raw = b"".join(chunks)
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("Extension evidence page checksum differs.")
                return cast(dict[str, Any], json.loads(raw))

    def _extension_execution_owner(self, record: JobRecord) -> tuple[JobRecord, str | None]:
        """Resolve the recorded recovery reference without searching sibling workspaces."""
        owner_id = record.metadata.get("recovery_owner_job")
        if owner_id is None or owner_id == record.job_id:
            return record, None
        dependencies = record.metadata.get("recovery_dependencies")
        if (
            not isinstance(owner_id, str)
            or not isinstance(dependencies, (list, tuple))
            or owner_id not in dependencies
        ):
            raise ValueError("Extension recovery is missing its exact native Job dependency.")
        recovery = record.metadata.get("recovery_execution_dir")
        if not isinstance(recovery, str) or not recovery:
            raise ValueError("Extension recovery is missing its exact native Execution path.")
        owner = self.get(owner_id, refresh=False)
        if owner.cluster != record.cluster:
            raise ValueError("Extension recovery Execution belongs to another cluster.")
        return owner, recovery

    def retry_preview(self, job_id: str, *, config: str | Path | None = None) -> dict[str, Any]:
        """Read a bounded recovery plan on its execution host; never copy scientific bytes."""
        from lambdaforge.work.sweep_blocks import sweep_block_inventory

        previous = self.get(job_id)
        if previous.metadata.get("fleet") or previous.metadata.get("fleet_role") == "member":
            raise ValueError(
                "Fleet recovery is not integrated yet. Inspect the coordinator and exact member "
                "Jobs with lf jobs show/logs; native leases and checkpoint transfer must be "
                "reconciled before recovery. Refusing a single-host recovery preview or replay."
            )
        if not self._recovery_eligible(previous):
            raise ValueError("Retry requires a failed, cancelled or timed-out Job.")
        operational_verification = self._verify_recovery_provider(previous)
        owner_id = str(previous.metadata.get("recovery_owner_job") or previous.job_id)
        owner = self.get(owner_id, refresh=False)
        _profile, transport, _scheduler = self._provider(previous)
        owned_root = owner.work_dir
        if owner.cluster == "local" and _profile.transport == "local":
            from lambdaforge.work.runner import WorkRunner

            source = Path(str(owner.metadata.get("source_config_path") or owner.config_path))
            owned_root = str(WorkRunner._project_root(source.parent) / ".lambdaforge" / "runs")
        script = r"""
import json,sys
from pathlib import Path
lock_source=sys.argv.pop()
seed_source=sys.argv.pop()
exec(lock_source)
exec(sys.argv.pop())
exec(sys.argv.pop().replace("    from lambdaforge.work.recovery import read_owned_json", ""))
work,known,result,controller=map(Path,sys.argv[1:])
def read(p):
 if not p.is_file() or p.is_symlink(): return {}
 return json.loads(p.read_text())
paths=[]
if str(known)!=".": paths=[known]
else:
 value=read(result)
 if value.get("execution_dir"): paths=[Path(value["execution_dir"])]
 if not paths:
  value=read(controller).get("initialization",{})
  if value.get("control_state_path"): paths=[Path(value["control_state_path"]).parent.parent]
 if not paths:
  root=work/".lambdaforge"/"runs"
  if work.name=="runs" and work.parent.name==".lambdaforge": root=work
  # A local project can contain other completed Studies. Their Execution is not
  # recovery evidence for a Job whose preparation never reached science.
  paths=[p.parent for p in list(root.glob("*/execution-*/execution.json"))[:65]
         if read(p).get("job_id")==result.parent.name]
if len(paths)>1: raise SystemExit("Ambiguous persisted Study execution; refusing guessed recovery")
out={"resumable":False}
if paths:
 p=paths[0]
 if not p.is_absolute() or p.resolve()!=p or not p.is_relative_to(work):
  raise SystemExit("Recovery state is outside the recorded owner Job workspace")
 manifest=read(p/"execution.json")
 manifest["recovery_file_bindings"]=original_file_bindings(p)
 if single_execution(manifest) or len(manifest.get("study_designs",[]))==1:
  manifest["recovery_parameters"]=read(p/"configuration.json").get("with",{})
 designs=manifest.get("study_designs",[])
 fixed=len(designs)==1 and designs[0].get("type") in {"sweep","repeated"}
 if single_execution(manifest) or sequential_execution(manifest) or fixed:
  stream=None
  if designs and designs[0].get("replication")=="auto-blocks":
   # Inspection may use an older system Python, not the managed scientific runtime.
   exec(seed_source.replace(", slots=True", ""))
   stream=ProjectSeedStream
  out=(sequential_recovery_preview(p,controller_lock=CrossProcessFileLock)
       if sequential_execution(manifest) else
       fixed_recovery_preview(p,seed_stream=stream,controller_lock=CrossProcessFileLock))
  manifest["operational_guard_floor"]=out.get("operational_guard_floor",{})
  manifest["operational_execution"]=out.get("operational_execution",{})
  keys=("execution_id","scientific_fingerprint","code_identity","operational_guard_floor",
        "study_designs","expected_products","source","name","planned_runs","resolved_configuration","resources","recovery_file_bindings","recovery_parameters","operational_execution")
  out["origin_manifest"]={k:manifest[k] for k in keys if k in manifest}
  out["previous_code_identity"]=read(p/"current-code.json").get("code_identity",manifest.get("code_identity"))
  json.dump(out,sys.stdout); sys.exit(0)
 if not designs and not (p/"hpo-control"/"state.json").is_file():
  if len(manifest.get("resolved_configuration",{}).get("levels",[]))>1:
   raise SystemExit("Unsupported composition recovery topology: sequential single-Run steps only")
  raise SystemExit("Authoritative single Work recovery state is missing or corrupt; "
                   "inspect execution.json and resolved-configuration.json. "
                   "Refusing a silent restart")
 if not (p/"hpo-control"/"state.json").is_file():
  raise SystemExit("Persisted adaptive Study recovery state is missing; refusing a silent restart")
 state=read(p/"hpo-control"/"state.json")
 manifest["operational_execution"]=recovery_concurrency_history(p,manifest)
 if manifest.get("execution_id")!=p.name or state.get("execution_id")!=p.name:
  raise SystemExit("Recovery execution identity mismatch")
 out={"resumable":True,"execution_dir":str(p),"execution_id":p.name,
      "completed_attempts":sum(r.get("status")=="succeeded" for r in state.get("runs",[])),
      "failed_attempts":sum(r.get("status")=="failed" for r in state.get("runs",[])),
      "pending_actions":len(state.get("pending_actions",[])),
      "proposed_candidates":len(state.get("proposed_pool_trials",[]))}
 latest={}
 for r in state.get("runs",[]):
  key=r.get("run_id")
  if key and r.get("attempt_number",0)>=latest.get(key,{}).get("attempt_number",0): latest[key]=r
 out["preserved_completed_runs"]=sum(r.get("status")=="succeeded" for r in latest.values())
 out["checkpoints"]=[{"run_id":key,"checkpoint":checkpoint_recovery_preview(p,key)}
                     for key in latest]
 out["previous_code_identity"]=read(p/"current-code.json").get("code_identity",manifest.get("code_identity"))
 keys=("execution_id","scientific_fingerprint","code_identity","name","planned_runs",
       "resolved_configuration","resources","operational_execution","recovery_parameters",
       "study_designs","expected_products","source","recovery_file_bindings")
 out["origin_manifest"]={k:manifest[k] for k in keys if k in manifest}
json.dump(out,sys.stdout)
"""
        observed = transport.run(
            (
                "python3",
                "-c",
                script,
                owned_root,
                str(previous.metadata.get("recovery_execution_dir") or "."),
                str(PurePosixPath(previous.work_dir).parent / "result.json"),
                str(PurePosixPath(previous.work_dir).parent / "study" / "controller.json"),
                (
                    Path(__file__).resolve().parents[1] / "work" / "staged_input_identity.py"
                ).read_text(),
                (Path(__file__).resolve().parents[1] / "work" / "recovery.py")
                .read_text(encoding="utf-8")
                .replace(
                    "        from lambdaforge.work.sweep_blocks import sweep_block_inventory\n", ""
                )
                .replace(
                    "    from lambdaforge.work.staged_input_identity "
                    "import original_file_bindings\n",
                    "",
                )
                + "\n"
                + inspect.getsource(sweep_block_inventory),
                (
                    Path(__file__).resolve().parents[1] / "reproducibility" / "SeedProvider.py"
                ).read_text(encoding="utf-8"),
                (
                    Path(__file__).resolve().parents[1] / "runtime" / "CrossProcessFileLock.py"
                ).read_text(encoding="utf-8"),
            ),
            timeout=30.0,
        )
        if observed.returncode:
            raise ValueError(f"Cannot inspect Study recovery: {observed.stderr.strip()[-1000:]}")
        plan = json.loads(observed.stdout)
        if plan.get("resumable"):
            from lambdaforge.work.staged_input_identity import RECOVERY_BINDING_CONTRACT

            plan["recovery_binding_contract"] = RECOVERY_BINDING_CONTRACT
            plan["worker_runtime_requirement"] = (
                "Current managed LF is checked before scientific handoff; preview helper "
                "does not upgrade or certify an older installed worker."
            )
        previous_code = plan.get("previous_code_identity")
        historical_config = self._retry_source_config(previous)
        source_config = self._retry_source_config(previous, config=config)
        exists = source_config is not None and Path(source_config).is_file()
        plan["configuration"] = {
            "historical_path": historical_config,
            "selected_path": source_config,
            "selected_exists": exists,
            "scientific_compatibility": "verified-by-worker",
        }
        if config is not None or (
            exists
            and plan.get("resumable")
            and source_config is not None
            and plan.get("origin_manifest", {}).get("resolved_configuration")
        ):
            from lambdaforge.work.config import WorkConfig
            from lambdaforge.work.recovery import (
                restore_seed_context,
                validate_recovery_configuration,
            )

            if not exists or source_config is None:
                raise ValueError(
                    "Selected recovery YAML does not exist; "
                    "choose an existing project configuration."
                )
            selected = Path(source_config)
            if selected.is_symlink():
                raise ValueError("Recovery YAML must be a regular project-owned file.")
            origin = plan.get("origin_manifest")
            if not isinstance(origin, Mapping):
                raise ValueError(
                    "Original configuration snapshot is missing; recovery cannot be verified."
                )
            from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner

            planner = ResultDependencyPlanner(
                self, previous.cluster, frozen=previous.metadata.get("result_dependency_pins")
            )
            try:
                with planner.activate():
                    restored = restore_seed_context(WorkConfig.from_yaml(selected), origin)
                    scientific = validate_recovery_configuration(restored, origin)
            except ValueError as error:
                if config is not None:
                    raise
                # Metadata inspection remains useful if the authored recipe drifted.
                # This is not an executable plan; apply below refuses it explicitly.
                plan["configuration"].update(
                    scientific_compatibility="incompatible", compatibility_error=str(error)
                )
            else:
                if planner.report:
                    plan["result_inputs"] = planner.report
                plan["operational_recovery"] = dict(restored.operational_recovery)
                plan["configuration"]["bounded_input_identity"] = {
                    "contract": "bounded-role-v1",
                    "roles": restored.recovery_file_bindings,
                    "verification": "exact raw bytes; original historical identity reconstructed",
                }
                plan["configuration"].update(
                    scientific_compatibility="verified",
                    scientific_identity=scientific,
                    sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),
                )
        if plan.get("strategy") == "single":
            from lambdaforge.work.config import WorkConfig
            from lambdaforge.work.recovery import (
                restore_seed_context,
                validate_recovery_configuration,
            )

            origin = plan.get("origin_manifest")
            if not isinstance(origin, Mapping):
                raise ValueError("Original single Work configuration is missing.")
            if exists and source_config:
                from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner

                planner = ResultDependencyPlanner(
                    self, previous.cluster, frozen=previous.metadata.get("result_dependency_pins")
                )
                with planner.activate():
                    selected_config = restore_seed_context(
                        WorkConfig.from_yaml(source_config), origin
                    )
                    scientific = validate_recovery_configuration(selected_config, origin)
                plan["operational_recovery"] = dict(selected_config.operational_recovery)
                plan["configuration"]["bounded_input_identity"] = {
                    "contract": "bounded-role-v1",
                    "roles": selected_config.recovery_file_bindings,
                    "verification": "exact raw bytes; original historical identity reconstructed",
                }
                plan["configuration"].update(
                    scientific_compatibility="verified",
                    scientific_identity=scientific,
                    sha256=hashlib.sha256(Path(source_config).read_bytes()).hexdigest(),
                )
                effective = selected_config.resources.to_dict()
            else:
                effective = dict(previous.resources)
            before_resources = dict(previous.resources)
            changed = {
                key: {"previous": before_resources.get(key), "effective": value}
                for key, value in effective.items()
                if before_resources.get(key) != value
            }
            if set(changed) - {"cpu_cores", "ram_bytes", "runtime_seconds"}:
                raise ValueError(
                    "Single Work recovery only supports CPU/RAM/wall-time resource changes."
                )
            plan["effective_resources"] = effective
            plan["resource_changes"] = changed
            plan["resource_change_policy"] = (
                "explicit recovery apply of reviewed YAML; CPU/RAM/wall-time only"
            )
        plan.pop("origin_manifest", None)
        if (
            plan.get("resumable")
            and isinstance(previous_code, Mapping)
            and exists
            and source_config
        ):
            from lambdaforge.ProjectContext import ProjectContext
            from lambdaforge.reproducibility.CodeIdentity import CodeIdentity

            current_code = CodeIdentity.capture(
                ProjectContext.discover(source_config).root
            ).to_dict()
            plan["code_change_detected"] = current_code != previous_code
            plan["current_code_identity"] = current_code
        plan.update(
            {
                "job_id": job_id,
                "operational_verification": operational_verification,
                "cluster": previous.cluster,
                "owner_job_id": owner_id,
                "will_preserve": (
                    "original Execution/Run, durable file checkpoints and complete Attempt history"
                    if plan.get("strategy") == "single"
                    else "valid evidence, assigned seeds, original fixed design and spent budgets"
                    if plan.get("strategy") in {"sweep", "repeated"}
                    else "valid evidence, assigned seeds, HPO decisions and spent budgets"
                ),
                "will_retry": "failed and interrupted Runs; checkpoints when available",
                "code_change_policy": "explicit compatibility acknowledgement required",
            }
        )
        if not plan.get("resumable") and previous.metadata.get("study_extension"):
            plan["will_preserve"] = (
                "original Study revisions, completed Runs, reviewed delta and scientific identities"
            )
            plan["will_retry"] = (
                "preparation of the reviewed extension delta only; no training Execution to resume"
            )
        return cast(dict[str, Any], plan)

    def recovery_dependencies(
        self, job_id: str, *, apply: bool = False, limit: int = 100
    ) -> dict[str, Any]:
        """Explicit bounded legacy dependency inventory/bytes-only repair; never network replay."""
        if not 1 <= limit <= 1000:
            raise ValueError("Recovery dependency page limit must be between 1 and 1000.")
        previous = self.store.get(job_id)
        plan = self.retry_preview(job_id)
        if not plan.get("resumable"):
            raise ValueError("No owned Execution is available for dependency recovery.")
        if apply and any(
            not self.store.get(dependent).state.terminal
            for dependent in self.recovery_dependents(job_id)
        ):
            raise ValueError("A recovery Job is active; do not repair inputs under a live Attempt.")
        profile = self.catalog.get(previous.cluster)
        assert profile.storage is not None
        from lambdaforge.work import recovery_dependencies as dependencies

        source = Path(dependencies.__file__).read_text()
        script = (
            "import sys,json\nexec(sys.argv[1])\n"
            "plan=repair_recovery_dependencies(Path(sys.argv[2]),Path(sys.argv[3]),apply=sys.argv[4]=='yes')\n"
            "plan['entry_count']=len(plan['entries'])\n"
            "plan['entries']=plan['entries'][:int(sys.argv[5])]\n"
            "json.dump(plan,sys.stdout)\n"
        )
        observed = self.factory.transport(profile).run(
            (
                *self.factory.reader_command(profile),
                "-c",
                script,
                source,
                plan["execution_dir"],
                profile.storage.cache_root,
                "yes" if apply else "no",
                str(limit),
            ),
            timeout=120,
        )
        if observed.returncode:
            raise ValueError(
                f"Cannot inspect/repair recovery dependencies: {observed.stderr[-1500:]}"
            )
        return json.loads(observed.stdout)

    def recovery_dependents(self, job_id: str) -> tuple[str, ...]:
        """History owners cannot be cleaned while recovery/Fleet evidence references them."""
        records = self.store.records()
        # Storage may inspect an owned provider directory absent from this controller index.
        # Search known references without requiring that directory's own local Job record.
        parent = next(
            (
                record.metadata.get("fleet_parent_job")
                for record in records
                if record.job_id == job_id
            ),
            None,
        )
        return tuple(
            record.job_id
            for record in records
            if job_id in record.metadata.get("recovery_dependencies", ())
            or record.metadata.get("fleet_parent_job") == job_id
            or record.job_id == parent
        )

    def series_dependents(self, job_id: str) -> tuple[str, ...]:
        """Return exact Series references separately; Series IDs are never Job identities."""
        from lambdaforge.work.StudySeriesStore import StudySeriesStore

        return (
            StudySeriesStore(self.store.project).job_references().get(job_id, ())
            if self.store.project is not None
            else ()
        )

    def result_dependents(self, job_id: str) -> tuple[str, ...]:
        """Live and recoverable consumers hold the producing Job's evidence."""
        return self._consumers_of_result("job_id", job_id)

    def result_path_dependents(self, directory: Path) -> tuple[str, ...]:
        return self._consumers_of_result("directory", str(directory), local=True)

    def _consumers_of_result(
        self, key: str, target: str, *, local: bool = False
    ) -> tuple[str, ...]:
        return tuple(
            row.job_id
            for row in self.store.records()
            if row.job_id != target
            and row.state.value not in {"succeeded", "planned"}
            and any(
                pin.get(key) == target and (not local or pin.get("cluster") == "local")
                for pin in row.metadata.get("result_dependency_pins", {}).values()
            )
        )

    def recovery_history(self, job_id: str, *, offset: int = 0, limit: int = 100) -> dict[str, Any]:
        """Read native audit evidence even when the execution provider is unreachable."""
        from lambdaforge.controlplane.RecoveryAudit import recovery_history

        return recovery_history(self.store, job_id, offset=offset, limit=limit)

    def inspect_recovery(self, job_id: str, *, config: str | Path | None = None) -> dict[str, Any]:
        """Explicit Console inspection with operational audit, not a mutating dry-run.

        ``retry_preview`` and ``retry(dry_run=True)`` remain read-only. This user action
        records success or rejection in native events, never execution/scientific state.
        """
        previous = self.store.get(job_id)
        request_id = "recovery-preview-" + uuid4().hex
        self.store.append_event(
            job_id,
            state=previous.state.value,
            source="study-recovery",
            phase="RECOVERY_INSPECTING",
            recovery_request_id=request_id,
            message="Explicit recovery inspection requested; no computation will be admitted.",
            details={
                "selected_config": SecretRedactor.redact(config) if config is not None else None
            },
        )
        try:
            preview = self.retry_preview(job_id, config=config)
        except Exception as error:
            self._audit_recovery_failure(job_id, request_id, error)
            raise
        self.store.append_event(
            job_id,
            state=self.store.get(job_id).state.value,
            source="study-recovery",
            phase="RECOVERY_PREVIEW_READY",
            recovery_request_id=request_id,
            message="Inspection complete; plan only, not a recovered execution.",
            details={key: preview.get(key) for key in ("reuse_runs", "retry_runs", "pending_runs")},
        )
        return {**preview, "preview_request_id": request_id}

    def _audit_recovery_failure(self, job_id: str, request_id: str, error: Exception) -> None:
        """Retain native exception semantics, including an explicit audit-I/O failure."""
        try:
            self.store.append_event(
                job_id,
                state=self.store.get(job_id).state.value,
                source="study-recovery",
                phase=(
                    "RECOVERY_BLOCKED"
                    if isinstance(error, (ValueError, TypeError))
                    else "RECOVERY_REQUEST_FAILED"
                ),
                recovery_request_id=request_id,
                message=f"{type(error).__name__}: {SecretRedactor.redact(error)[:1000]}",
                details={
                    "exception_type": type(error).__name__,
                    "new_job_admission": "not_confirmed",
                },
            )
        except Exception as audit_error:
            error.recovery_audit_error = SecretRedactor.redact(audit_error)[:500]  # type: ignore[attr-defined]
        error.recovery_request_id = request_id  # type: ignore[attr-defined]
        error.recovery_job_id = job_id  # type: ignore[attr-defined]

    def retry(
        self,
        job_id: str,
        *,
        dry_run: bool = False,
        accept_code_change: bool = False,
        accept_operational_changes: bool = False,
        config: str | Path | None = None,
        config_sha256: str | None = None,
    ) -> JobHandle:
        """Apply native recovery with an audit identity even when validation blocks it.

        Read-only preview deliberately never appends events. This wrapper records only
        operational user actions; scientific state and the original exception type remain
        unchanged. The existing locked enqueue path is still the execution authority.
        """
        previous = self.store.get(job_id)
        if previous.metadata.get("ephemeral_input_required"):
            raise ValueError(
                "This Job used a non-persisted credential/input. For Dataset transfers, "
                "repeat datasets replicate with --ask-password (preview before apply). "
                "No credential can be recovered from its Job history."
            )
        request_id = (
            "recovery-" + uuid4().hex
            if not dry_run
            and (
                previous.job_type == "work"
                or previous.metadata.get("study_expected")
                or previous.metadata.get("fleet")
            )
            else None
        )
        if request_id is not None:
            self.store.append_event(
                job_id,
                state=previous.state.value,
                source="study-recovery",
                phase="RECOVERY_INSPECTING",
                recovery_request_id=request_id,
                message=(
                    "Recovery requested; validating ownership, configuration and evidence. "
                    "No Job admitted."
                ),
                details={
                    "historical_config": self._retry_source_config(previous),
                    "selected_config": SecretRedactor.redact(str(config))
                    if config is not None
                    else None,
                    "config_sha256": config_sha256,
                    "accept_code_change": accept_code_change,
                    "accept_operational_changes": accept_operational_changes,
                },
            )
        try:
            return self._retry(
                job_id,
                dry_run=dry_run,
                accept_code_change=accept_code_change,
                accept_operational_changes=accept_operational_changes,
                config=config,
                config_sha256=config_sha256,
                request_id=request_id,
            )
        except Exception as error:
            if request_id is not None:
                self._audit_recovery_failure(job_id, request_id, error)
            raise

    def _retry(
        self,
        job_id: str,
        *,
        dry_run: bool = False,
        accept_code_change: bool = False,
        accept_operational_changes: bool = False,
        config: str | Path | None = None,
        config_sha256: str | None = None,
        request_id: str | None = None,
    ) -> JobHandle:
        """Existing native recovery/submit path; the wrapper owns request auditing."""
        previous = self.get(job_id)
        if previous.metadata.get("fleet") or previous.metadata.get("fleet_role") == "member":
            raise ValueError(
                "Fleet recovery is not integrated yet. Refusing to restart the Study as a "
                "single-cluster execution or replay a member as an independent Work."
            )
        if not self._recovery_eligible(previous):
            raise ValueError(
                "Retry applies only to failed, cancelled or timed-out attempts. "
                "Use 'lf run CONFIG --rerun' for deliberate repetition after success."
            )
        retry_metadata = dict(previous.metadata)
        # Admission tickets belong to one Job lifetime, never to its scientific recovery.
        retry_metadata.pop("execution_queue", None)
        retry_metadata.pop("execution_queue_requested", None)
        retry_metadata.pop("failure_phase", None)
        retry_metadata.pop("failure_category", None)
        retry_metadata["attempt"] = self._attempt_number(previous.job_id)
        if previous.metadata.get("submission_mode") == "asynchronous" or (
            (previous.job_type == "work" or previous.metadata.get("study_expected"))
            and (config is not None or self._retry_source_config(previous))
        ):
            source_config = self._retry_source_config(previous, config=config)
            if source_config is None:
                raise ValueError("The asynchronous submission has no source configuration path.")
            arguments = previous.metadata.get("run_arguments", ())
            if not isinstance(arguments, Sequence) or isinstance(
                arguments, (str, bytes, bytearray)
            ):
                raise TypeError("Persisted asynchronous run_arguments are invalid.")
            request = ResourceRequest.from_mapping(previous.resources)
            run_arguments = tuple(str(item) for item in arguments)
            # Never replay stale recovery arguments when retrying a retry.
            cleaned: list[str] = []
            skip = False
            for argument in run_arguments:
                if skip:
                    skip = False
                    continue
                if argument in {"--resume-execution", "--resume-study-path"}:
                    skip = True
                elif argument not in {"--accept-code-change", "--accept-operational-changes"}:
                    cleaned.append(argument)
            preview = (
                (
                    self.retry_preview(job_id, config=config)
                    if config is not None
                    else self.retry_preview(job_id)
                )
                if previous.job_type == "work" or previous.metadata.get("study_expected")
                else {}
            )
            if preview.get("effective_resources"):
                request = ResourceRequest.from_mapping(preview["effective_resources"])
            if (
                not dry_run
                and preview.get("configuration", {}).get("scientific_compatibility")
                == "incompatible"
            ):
                raise ValueError(
                    "Recovery configuration is incompatible: "
                    + preview["configuration"]["compatibility_error"]
                    + ". Select the exact compatible YAML with --config; no Job submitted."
                )
            if (
                preview.get("operational_recovery")
                and not accept_operational_changes
                and not dry_run
            ):
                raise ValueError(
                    "Operational recovery changes require --accept-operational-changes. Review "
                    "the exact original/effective values. No recovery Job was submitted."
                )
            if (
                config_sha256 is not None
                and preview.get("configuration", {}).get("sha256") != config_sha256
            ):
                raise ValueError(
                    "Selected YAML changed after recovery preview; "
                    "inspect a new plan before applying."
                )
            if not Path(source_config).is_file():
                raise ValueError(
                    "Historical recovery YAML is missing. Use lf retry SELECTOR "
                    "--config PATH --dry-run to choose and verify its new location."
                )
            if preview.get("code_change_detected") and not accept_code_change and not dry_run:
                raise ValueError(
                    "Consumer code changed. Review the recovery plan and use --accept-code-change "
                    "only if previous metrics and checkpoints remain scientifically compatible. "
                    "No recovery Job was submitted."
                )
            # A preparation failure may precede any Execution. Retrying its exact delta
            # still belongs to the reviewed extension, not an unrelated fresh Study.
            recovery_metadata: dict[str, Any] = {
                **(
                    {"result_dependency_pins": previous.metadata["result_dependency_pins"]}
                    if previous.metadata.get("result_dependency_pins") else {}
                ),
                **(
                    {"study_extension": dict(previous.metadata["study_extension"])}
                    if previous.metadata.get("study_extension")
                    else {}
                ),
                **(
                    {"pinned_scientific_identity": previous.metadata["pinned_scientific_identity"]}
                    if previous.metadata.get("study_extension")
                    and previous.metadata.get("pinned_scientific_identity")
                    and not accept_code_change
                    else {}
                ),
            }
            if preview.get("resumable"):
                cleaned = [
                    argument for argument in cleaned if argument not in {"--rerun", "--restart"}
                ]
                cleaned.extend(("--resume-execution", str(preview["execution_dir"])))
                if preview.get("strategy") != "single":
                    cleaned.extend(
                        (
                            "--resume-study-path",
                            str(PurePosixPath(previous.work_dir).parent / "study"),
                        )
                    )
                if accept_code_change:
                    cleaned.append("--accept-code-change")
                if preview.get("operational_recovery") and accept_operational_changes:
                    cleaned.append("--accept-operational-changes")
                recovery_identity = str(
                    previous.metadata.get("recovery_work_identity")
                    or previous.metadata.get("scientific_identity")
                    or job_id
                )
                self.refuse_active_execution(
                    recovery_identity,
                    previous.cluster,
                    name=str(previous.metadata.get("name", job_id)),
                    # Eligibility/preview require fresh confirmed ownership loss for UNKNOWN.
                    # The exact origin must not block its own recovery as an active Job.
                    # Every other active identity remains protected, and apply rechecks below.
                    exclude_job_id=previous.job_id,
                )
                recovery_metadata = {
                    **recovery_metadata,
                    **(
                        {
                            "prepared_extension_attestation": dict(
                                previous.metadata["prepared_extension_attestation"]
                            )
                        }
                        if previous.metadata.get("prepared_extension_attestation")
                        else {}
                    ),
                    "recovery_configuration": preview.get("configuration"),
                    "operational_recovery": preview.get("operational_recovery", {}),
                    "recovery_execution_dir": preview["execution_dir"],
                    "recovery_owner_job": preview["owner_job_id"],
                    "recovery_work_identity": recovery_identity,
                    "recovery_dependencies": sorted(
                        {
                            previous.job_id,
                            str(preview["owner_job_id"]),
                            *previous.metadata.get("recovery_dependencies", ()),
                        }
                    ),
                }
            run_arguments = tuple(cleaned)
            if dry_run:
                if preview.get("resumable"):
                    # Recovery inspection is metadata-only: do not build a bundle, reserve
                    # a new local Job or touch scheduler/environment state just to show it.
                    return JobHandle(
                        previous.job_id,
                        previous.cluster,
                        JobState.PLANNED,
                        preview={
                            "operation": "work-recovery"
                            if preview.get("strategy") == "single"
                            else "study-recovery",
                            "source_config": str(source_config),
                            "run_arguments": list(run_arguments),
                            "will_submit_new_job": True,
                        },
                        recovery_plan=preview,
                    )
                from lambdaforge.controlplane.ControlPlane import ControlPlane

                handle, _ = ControlPlane(self.catalog, jobs=self).submit(
                    str(source_config),
                    cluster=previous.cluster,
                    resources=request,
                    dry_run=True,
                    run_arguments=run_arguments,
                    group_id=previous.group_id,
                    result_dependency_pins=previous.metadata.get("result_dependency_pins"),
                )
                return replace(handle, recovery_plan=preview or None)
            from lambdaforge.controlplane.SubmissionService import SubmissionService

            if recovery_metadata.get("recovery_execution_dir"):
                from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock

                token = hashlib.sha256(
                    f"{previous.cluster}\0{recovery_metadata['recovery_execution_dir']}".encode()
                ).hexdigest()
                with CrossProcessFileLock(
                    self.store.root / "recovery-locks" / f"{token}.lock",
                    shared=False,
                    timeout_seconds=30.0,
                    poll_interval_seconds=0.05,
                ):
                    self._verify_recovery_provider(self.get(previous.job_id, refresh=False))
                    self.refuse_active_execution(
                        str(recovery_metadata["recovery_work_identity"]),
                        previous.cluster,
                        name=str(previous.metadata.get("name", job_id)),
                        exclude_job_id=previous.job_id,
                    )
                    request_id = request_id or "recovery-" + uuid4().hex
                    recovery_metadata["recovery_request"] = {
                        "request_id": request_id,
                        "origin_job_id": previous.job_id,
                        "owner_job_id": preview["owner_job_id"],
                        "execution_dir": preview["execution_dir"],
                        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                        "accept_code_change": accept_code_change,
                        "accept_operational_changes": accept_operational_changes,
                        "operational_recovery": preview.get("operational_recovery", {}),
                        "effective_resources": request.to_dict(),
                        "current_code_identity": preview.get("current_code_identity"),
                        "plan": {
                            key: preview.get(key)
                            for key in (
                                "reuse_runs",
                                "retry_runs",
                                "pending_runs",
                                "preserved_completed_runs",
                            )
                        },
                    }
                    self.store.append_event(
                        previous.job_id,
                        state=previous.state.value,
                        source="study-recovery",
                        phase="RECOVERY_REQUESTED",
                        recovery_request_id=request_id,
                        message=f"{request_id}: validated recovery requested; no progress claimed.",
                    )
                    try:
                        handle = SubmissionService(self.catalog, self).enqueue(
                            str(source_config),
                            cluster=previous.cluster,
                            resources=request,
                            run_arguments=run_arguments,
                            group_id=previous.group_id,
                            retry_of=previous.job_id,
                            metadata=recovery_metadata,
                        )
                    except Exception as error:
                        self.store.append_event(
                            previous.job_id,
                            state=previous.state.value,
                            source="study-recovery",
                            phase="RECOVERY_REQUEST_FAILED",
                            recovery_request_id=request_id,
                            message=f"{request_id}: {SecretRedactor.redact(error)[:1000]}",
                        )
                        raise
                    self.store.append_event(
                        previous.job_id,
                        state=previous.state.value,
                        source="study-recovery",
                        phase="RECOVERY_ACCEPTED",
                        recovery_request_id=request_id,
                        message=f"{request_id}: accepted as {handle.job_id}; awaiting preparation.",
                    )
                    return replace(handle, recovery_request_id=request_id)
            return SubmissionService(self.catalog, self).enqueue(
                str(source_config),
                cluster=previous.cluster,
                resources=request,
                run_arguments=run_arguments,
                group_id=previous.group_id,
                retry_of=previous.job_id,
                metadata=recovery_metadata,
            )
        return self.submit(
            previous.command,
            cluster=previous.cluster,
            resources=ResourceRequest.from_mapping(previous.resources),
            work_dir=previous.work_dir,
            dry_run=dry_run,
            bundle_id=previous.bundle_id,
            config_path=previous.config_path,
            retry_of=previous.job_id,
            metadata=retry_metadata,
            job_type=previous.job_type,
            group_id=previous.group_id,
        )

    @staticmethod
    def _recovery_eligible(record: JobRecord) -> bool:
        from lambdaforge.controlplane.OperationalHealth import OperationalHealth
        from lambdaforge.controlplane.RecoveryObservation import RecoveryObservation

        return RecoveryObservation.eligible(record.state.value, OperationalHealth.describe(record))

    def _verify_recovery_provider(self, record: JobRecord) -> dict[str, Any]:
        """Recheck exact execution ownership; cached UNKNOWN is never permission to duplicate."""
        if record.scheduler_id is None:
            return {
                "source": "controller",
                "state": record.state.value,
                "reason": "No provider execution was admitted.",
            }
        _profile, _transport, scheduler = self._provider(record)
        try:
            state = scheduler.state(record.scheduler_id)
            details = dict(scheduler.details(record.scheduler_id))
        except Exception as error:
            raise ValueError(
                "Recovery blocked: provider ownership could not be verified. "
                + SecretRedactor.redact(error)[:500]
            ) from error
        proven_loss = details.get("provider_observation") == "lost_confirmed"
        if details.get("provider_observation") in {"degraded", "unknown"} or (
            not state.terminal and not proven_loss
        ):
            raise ValueError(
                "Recovery blocked: execution may still own live processes or provider state "
                "is unresolved. "
                + SecretRedactor.redact(details.get("observation_reason", ""))[:200]
                + f" Inspect lf health {record.job_id} --refresh --json before retrying."
            )
        return {
            "source": details.get("source", record.scheduler),
            "state": state.value,
            "ownership": "lost_confirmed" if proven_loss else "terminal_confirmed",
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider_evidence": details,
        }

    def _retry_source_config(
        self, previous: JobRecord, *, config: str | Path | None = None
    ) -> str | None:
        """Recover the controller-side Work config recorded for asynchronous retry."""
        if config is not None:
            selected = Path(config).expanduser().absolute()
            if selected.is_symlink() or selected.resolve() != selected:
                raise ValueError("Recovery YAML path must not traverse symlinks.")
            if self.catalog.project is not None and not self.catalog.project.owns_source(
                str(selected)
            ):
                raise ValueError("Recovery YAML must belong to the current project.")
            return str(selected)
        configured = previous.metadata.get("source_config_path")
        if configured:
            return str(configured)
        request = self.store.root / "submissions" / previous.job_id / "request.json"
        if request.is_file() and not request.is_symlink():
            try:
                payload = json.loads(request.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, Mapping) and payload.get("config"):
                return str(payload["config"])
        return previous.config_path
