"""Verified archive placement and release of an exact terminal Job workspace."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from lambdaforge.artifacts.service import ArtifactService
from lambdaforge.artifacts.transfers import (
    _PATH_SAFETY_SCRIPT,
    TransferService,
)
from lambdaforge.controlplane.ArchivePolicy import ArchiveMode, ArchivePolicy, relocated_path
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
from lambdaforge.work.managed import CANONICAL_FINGERPRINT_ALGORITHM

if TYPE_CHECKING:
    from lambdaforge.controlplane.JobService import JobService


@dataclass(frozen=True, slots=True)
class ArchivePlan:
    job_id: str
    source_cluster: str
    source_path: str
    destination_cluster: str
    destination_path: str
    endpoint: str
    mode: ArchiveMode
    scope: Literal["job_complete"]
    size_bytes: int
    reclaimable_bytes: int
    allow_relay: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def plan_hash(self) -> str:
        """Stable approval digest of the complete preview, excluding the digest itself."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ArchiveStatus:
    job_id: str
    state: Literal["active", "archived", "failed"]
    current_cluster: str
    current_path: str
    plan: ArchivePlan | None = None
    content_hash: str | None = None
    verified_at_utc: str | None = None
    released_bytes: int = 0
    source_removed: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        if self.verified_at_utc is not None and (
            self.plan is None
            or self.plan.job_id != self.job_id
            or self.content_hash is None
            or re.fullmatch(
                CANONICAL_FINGERPRINT_ALGORITHM + r":[0-9a-f]{64}", self.content_hash
            ) is None
        ):
            raise ValueError("Invalid verified Job archive receipt.")

    @property
    def verified(self) -> bool:
        return self.verified_at_utc is not None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "verified": self.verified}


# Inventory preview uses stat only. The canonical file-content hash is computed separately
# by the existing transfer engine when applying the plan.
_INVENTORY = (
    _PATH_SAFETY_SCRIPT
    + """
import json, sys

def read_document(path, limit):
    validate_path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"Unsafe or oversized Job metadata: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError(f"Job metadata changed while opening: {path}")
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Job metadata exceeds its size bound: {path}")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid Job metadata: {path}")
    return value

root = Path(sys.argv[1])
state = sys.argv[2]
validate_path(root)
work = root / "work"
validate_path(work)
if not work.is_dir():
    raise ValueError("The exact Job workspace is unavailable.")
request = root / "request.json"
if request.exists() or request.is_symlink() or sys.argv[3] == "local":
    owner = read_document(request, 1024**2)
    if owner.get("job_id") != root.name or owner.get("work_dir") != str(work):
        raise ValueError("Provider request does not own this Job workspace.")
if sys.argv[3] == "local":
    provider = root / "state.json"
    observed = read_document(provider, 1024**2)
    if observed.get("job_id", root.name) != root.name or observed.get("state") != state:
        raise ValueError("Provider state does not confirm the terminal Job.")
pointer = root / "result.json"
if pointer.exists() or pointer.is_symlink():
    execution = Path(read_document(pointer, 32 * 1024**2)["execution_dir"])
    if not execution.is_absolute() or ".." in execution.parts or not execution.is_relative_to(work):
        raise ValueError("The Job references an Execution outside its archive scope.")
size = 0
root_device = root.stat().st_dev
for child in root.rglob("*"):
    info = child.lstat()
    if info.st_dev != root_device or child.is_mount():
        raise ValueError(f"Archive workspace contains a mount boundary: {child}")
    if stat.S_ISDIR(info.st_mode):
        continue
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Unsafe linked or special archive member: {child}")
    size += info.st_size
print(size)
"""
)


_DESTINATION_PROBE = (
    _PATH_SAFETY_SCRIPT
    + """
import sys
target = Path(sys.argv[1])
validate_path(target)
if target.exists() and not target.is_dir():
    raise ValueError("Archive destination is already occupied by a non-directory.")
ancestor = target.parent
while not ancestor.exists():
    ancestor = ancestor.parent
if not os.access(ancestor, os.W_OK | os.X_OK):
    raise PermissionError("Archive destination has no writable parent.")
"""
)


def _endpoint(profile: ClusterProfile) -> str:
    return json.dumps([profile.transport, profile.host, profile.user, profile.port])


class JobArchiveService:
    """Own archive transactions and resolve evidence separately from scheduler placement."""

    def __init__(self, jobs: JobService) -> None:
        self.jobs = jobs

    def policy(self, cluster: str) -> ArchivePolicy | None:
        storage = self.jobs.catalog.definition(cluster).storage
        assert storage is not None
        policy = storage.archive
        if policy is not None and policy.destination_cluster is not None:
            self.jobs.catalog.get(policy.destination_cluster)
        return policy

    @staticmethod
    def status(record: JobRecord) -> ArchiveStatus:
        raw = record.metadata.get("archive")
        if raw is None:
            return ArchiveStatus(
                record.job_id, "active", record.cluster, str(PurePosixPath(record.work_dir).parent)
            )
        values = {key: value for key, value in raw.items() if key != "verified"}
        plan = values.pop("plan")
        return ArchiveStatus(**values, plan=ArchivePlan(**dict(plan)) if plan else None)

    def _destination(self, plan: ArchivePlan) -> ClusterProfile:
        profile = self.jobs.catalog.get(plan.destination_cluster)
        if _endpoint(profile) != plan.endpoint:
            raise ValueError("The configured archive endpoint differs from the verified placement.")
        return profile

    @classmethod
    def placement(cls, record: JobRecord) -> ArchivePlan | None:
        status = cls.status(record)
        if status.verified and status.plan is not None and status.plan.mode == "move":
            return status.plan
        return None

    def evidence(self, record: JobRecord) -> tuple[ClusterProfile, Transport, str]:
        plan = self.placement(record)
        if plan is not None:
            profile = self._destination(plan)
            if profile.name == record.cluster:
                profile, transport, _ = self.jobs._provider(record)
            else:
                transport = self.jobs.factory.transport(profile)
            script = _PATH_SAFETY_SCRIPT + (
                "\nimport sys\nroot = Path(sys.argv[1])\n"
                "validate_path(root / 'work')\n"
                "if not (root / 'work').is_dir():\n"
                " raise ValueError('Archive workspace unavailable')\n"
            )
            result = transport.run(
                (
                    *self.jobs.factory.reader_command(
                        profile, preferred=self.jobs.evidence_python(record, profile)
                    ),
                    "-c",
                    script,
                    plan.destination_path,
                ),
                timeout=15,
            )
            if result.returncode:
                raise ValueError(SecretRedactor.redact(result.stderr[-2000:]))
            return profile, transport, plan.destination_path
        profile, transport, _ = self.jobs._provider(record)
        return profile, transport, str(PurePosixPath(record.work_dir).parent)

    def relocate(self, record: JobRecord, value: str) -> str:
        plan = self.placement(record)
        if plan is None:
            return value
        return relocated_path(value, plan.source_path, plan.destination_path)

    def archive(
        self, record: JobRecord, *, dry_run: bool = True, plan_hash: str | None = None
    ) -> ArchivePlan | ArchiveStatus:
        if type(dry_run) is not bool:
            raise TypeError("Archive dry_run must be an explicit boolean.")
        if dry_run:
            status = self.status(record)
            return status.plan or self._plan(record)
        with CrossProcessFileLock(
            self.jobs.store.root / ".archive" / f"{record.job_id}.lock",
            shared=False,
            timeout_seconds=0.1,
            poll_interval_seconds=0.025,
        ):
            current = self.jobs.store.get(record.job_id)
            if plan_hash is None:
                return self._apply(current)
            plan = self.status(current).plan or self._plan(current)
            if plan.job_id != record.job_id or plan.plan_hash != plan_hash:
                raise ValueError("Archive plan changed. Review the current preview.")
            return self._apply(current, reviewed=plan)

    def _plan(self, record: JobRecord) -> ArchivePlan:
        policy = self.policy(record.cluster)
        if policy is None:
            raise ValueError(f"No storage.archive policy configured for {record.cluster!r}.")
        failed = record.state in {JobState.FAILED, JobState.CANCELLED, JobState.TIMEOUT}
        if (
            record.scheduler_id is None
            or not (record.state is JobState.SUCCEEDED or failed and policy.allow_failed)
            or record.metadata.get("fleet")
            or record.metadata.get("fleet_role")
            or record.metadata.get("recovery_execution_dir")
        ):
            raise ValueError("Archive requires a completed, standalone provider Job it owns.")
        source = PurePosixPath(self.jobs.job_root(record)) / record.job_id
        if (
            not re.fullmatch(r"job-[a-z0-9-]+", record.job_id)
            or not source.is_absolute()
            or ".." in source.parts
            or str(source / "work") != record.work_dir
        ):
            raise ValueError("Archive requires the exact owned Job work directory.")
        name = str(record.metadata.get("name") or record.job_id)
        project = self.jobs.store.project or self.jobs.catalog.project
        destination = self.jobs.catalog.get(policy.destination_cluster or record.cluster)
        target = PurePosixPath(
            policy.resolve(
                {
                    "project": project.project_id
                    if project
                    else str(record.metadata.get("project_id") or "project"),
                    "cluster": record.cluster,
                    "experiment": name,
                    "study": name,
                    "work": name,
                    "job_id": record.job_id,
                    "date": record.created_at_utc[:10],
                }
            )
        )
        assert destination.storage is not None
        source_profile, transport, scheduler = self.jobs._provider(record)
        assert source_profile.storage is not None
        checked_profiles = [destination]
        if (
            _endpoint(source_profile) == _endpoint(destination)
            or source_profile.transport == destination.transport == "local"
            or source_profile.host == destination.host
            and source_profile.port == destination.port
        ):
            checked_profiles.append(source_profile)
        for profile in checked_profiles:
            assert profile.storage is not None
            roots = profile.storage
            for raw in (roots.state_root, roots.cache_root, roots.run_root, roots.dataset_root):
                if raw:
                    root = PurePosixPath(raw)
                    if profile.transport == "local" and not root.is_absolute() and project:
                        root = PurePosixPath(project.root) / root
                    if target.is_relative_to(root) or root.is_relative_to(target):
                        raise ValueError("Archive destination overlaps managed cluster storage.")
        probe = self.jobs.factory.transport(destination).run(
            (*self.jobs.factory.reader_command(destination), "-c", _DESTINATION_PROBE, str(target)),
            timeout=15,
        )
        if probe.returncode:
            raise ValueError(SecretRedactor.redact(probe.stderr[-2000:]))
        if record.scheduler == "slurm" and scheduler.state(record.scheduler_id) is not record.state:
            raise ValueError("SLURM accounting does not confirm the terminal Job state.")
        result = transport.run(
            (
                *self.jobs.factory.reader_command(
                    source_profile, preferred=self.jobs._reader_python(record, source_profile)
                ),
                "-c",
                _INVENTORY,
                str(source),
                record.state.value,
                record.scheduler,
            ),
            timeout=60,
        )
        if result.returncode:
            raise ValueError(SecretRedactor.redact(result.stderr[-2000:]))
        size = int(result.stdout.strip())
        if policy.mode == "move":
            self._release(record, apply=False)
        return ArchivePlan(
            record.job_id,
            record.cluster,
            str(source),
            destination.name,
            str(target),
            _endpoint(destination),
            policy.mode,
            policy.scope,
            size,
            size if policy.mode == "move" else 0,
            policy.allow_relay,
        )

    def _release(
        self, record: JobRecord, *, apply: bool, digest: str | None = None
    ) -> dict[str, Any]:
        from lambdaforge.controlplane.StorageService import StorageService

        if apply and record.scheduler == "slurm":
            _, _, scheduler = self.jobs._provider(record)
            if scheduler.state(record.scheduler_id) is not JobState.SUCCEEDED:
                raise ValueError("SLURM no longer confirms successful completion.")
        return StorageService(self.jobs.catalog, self.jobs.factory, jobs=self.jobs).delete_job(
            record.cluster,
            record.job_id,
            apply=apply,
            local_run_root=self.jobs.job_root(record)
            if self.jobs.catalog.get(record.cluster).transport == "local"
            else None,
            archive_digest=digest,
        )

    def _save(self, status: ArchiveStatus) -> ArchiveStatus:
        self.jobs.store.merge_metadata(status.job_id, {"archive": status.to_dict()}, durable=True)
        return status

    def _apply(self, record: JobRecord, *, reviewed: ArchivePlan | None = None) -> ArchiveStatus:
        from dataclasses import replace

        status = self.status(record)
        if status.state == "archived":
            return status
        try:
            plan = reviewed or status.plan or self._plan(record)
            if plan.job_id != record.job_id or status.job_id != record.job_id:
                raise ValueError("Archive identity differs from the original Job.")
            status = replace(status, plan=plan)
            destination = self._destination(plan)
            project = self.jobs.store.project or self.jobs.catalog.project
            root = project.root / ".lambdaforge" if project else self.jobs.store.root
            transfers = TransferService.from_cluster_catalog(
                ArtifactService(root / "artifacts"),
                self.jobs.catalog,
                factory=self.jobs.factory,
            )
            if not status.verified:
                digest = transfers.owned_tree_fingerprint(plan.source_cluster, plan.source_path)
                status = self._save(
                    replace(status, state="active", content_hash=digest, error=None)
                )
                transfers.copy_owned_path(
                    source_endpoint=plan.source_cluster,
                    source_path=plan.source_path,
                    destination_endpoint=plan.destination_cluster,
                    destination_path=plan.destination_path,
                    expected_hash=digest,
                    allow_relay=plan.allow_relay,
                )
                status = self._save(
                    replace(
                        status,
                        content_hash=digest,
                        verified_at_utc=datetime.now(timezone.utc).isoformat(),
                        current_cluster=plan.destination_cluster
                        if plan.mode == "move"
                        else record.cluster,
                        current_path=plan.destination_path
                        if plan.mode == "move"
                        else plan.source_path,
                        error=None,
                    )
                )
            elif (
                transfers.owned_tree_fingerprint(destination.name, plan.destination_path)
                != status.content_hash
            ):
                raise ValueError("Archive verification changed before releasing the source.")
            if plan.mode == "move":
                released = self._release(record, apply=True, digest=status.content_hash)
                status = replace(
                    status,
                    source_removed=True,
                    released_bytes=int(released["reclaimed_bytes"]) or plan.reclaimable_bytes,
                )
            return self._save(replace(status, state="archived", error=None))
        except Exception as error:
            return self._save(
                replace(status, state="failed", error=SecretRedactor.redact(error)[-2000:])
            )

    def should_observe(self, record: JobRecord) -> bool:
        if (
            record.state is not JobState.SUCCEEDED
            or self.status(record).state != "active"
            or record.cluster not in self.jobs.catalog.names()
        ):
            return False
        storage = self.jobs.catalog.definition(record.cluster).storage
        return bool(storage and storage.archive and storage.archive.trigger == "on_success")

    def observe(self, record: JobRecord) -> JobRecord:
        """Apply an opted-in archive once a controller observes success."""
        if self.should_observe(record):
            try:
                self.archive(record, dry_run=False)
            except TimeoutError:
                pass
            return self.jobs.store.get(record.job_id)
        return record
