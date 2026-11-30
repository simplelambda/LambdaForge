"""High-level Work deletion remains preview-first and exact-root bounded."""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import pytest

from lambdaforge.cli.CommandLineInterface import CommandLineInterface
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.python_runtime import PythonRuntime
from lambdaforge.controlplane.ResearchWork import aggregate_research_work
from lambdaforge.controlplane.StorageOperations import StorageOperations
from lambdaforge.controlplane.StorageService import StorageService
from lambdaforge.controlplane.Transport import CommandResult, Transport
from lambdaforge.controlplane.WorkService import WorkService
from lambdaforge.diagnostics import LambdaForgeError
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock


class FakeRemoteTransport(Transport):
    """Execute no commands while exposing the exact remote cleanup request."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        del cwd, timeout
        self.commands.append(tuple(command))
        if command[-1] == "probe-delete-reader":
            return CommandResult(
                0, json.dumps({"contract": StorageOperations.DELETE_READER_CONTRACT})
            )
        return CommandResult(
            0,
            json.dumps(
                {
                    "candidates": [{"name": "job-remote", "bytes": 4}],
                    "reclaimable_bytes": 4,
                    "applied": command[-1] == "true",
                    "preserved": ["datasets"],
                }
            ),
        )

    def put(self, source: str | Path, destination: str | Path) -> None:
        raise AssertionError(f"Cleanup must not transfer data: {source} -> {destination}")


class FakeFactory:
    """Return one in-memory remote transport."""

    def __init__(self) -> None:
        self.transport_instance = FakeRemoteTransport()

    def transport(self, profile: ClusterProfile) -> Transport:
        del profile
        return self.transport_instance


def test_research_work_exposes_numbered_attempt_history_for_machine_clients() -> None:
    records = tuple(
        JobRecord(
            f"job-{number}",
            "local",
            "local",
            f"provider-{number}",
            state,
            ("python", "work.py"),
            "/tmp/work",
            {},
            f"2026-01-0{number}T00:00:00+00:00",
            f"2026-01-0{number}T00:01:00+00:00",
            retry_of="job-1" if number == 2 else None,
            metadata={"name": "study", "scientific_identity": "sha256:same"},
            job_type="work",
        )
        for number, state in ((1, JobState.FAILED), (2, JobState.RUNNING))
    )

    work = aggregate_research_work(records)[0].to_dict()

    assert work["attempts"] == 2
    assert [item["label"] for item in work["attempt_history"]] == [
        "Attempt 1",
        "Attempt 2",
    ]
    assert work["attempt_history"][1]["job_id"] == "job-2"


def test_research_work_overview_omits_candidate_and_run_detail() -> None:
    now = datetime.now(timezone.utc).isoformat()
    record = JobRecord(
        "job-study-summary",
        "local",
        "local",
        "job-study-summary",
        JobState.RUNNING,
        ("python", "work.py"),
        "/tmp/work",
        {},
        now,
        now,
        metadata={
            "name": "study",
            "scientific_identity": "sha256:summary",
            "study_expected": True,
            "remote_state": {
                "study": {
                    "study_telemetry_version": 1,
                    "strategy": "adaptive",
                    "objective": {"metric": "score", "mode": "max"},
                    "counts": {"candidates": 2, "active_runs": 1},
                    "candidates": [
                        {"trial": 1, "selection_objective": 0.7, "runs": [{"seed": 1}]},
                        {"trial": 2, "selection_objective": 0.8, "runs": [{"seed": 2}]},
                    ],
                }
            },
        },
        job_type="work",
    )

    study = aggregate_research_work((record,))[0].to_dict(study_detail="overview")["study"]

    assert study["detail_level"] == "overview"
    assert study["leader"] == {"trial": 2, "value": 0.8, "field": "selection_objective"}
    assert "candidates" not in study


def test_unknown_work_delete_forgets_history_without_touching_unverified_workspace(
    tmp_path: Path,
) -> None:
    profile = ClusterProfile(
        "local",
        workspace=str(tmp_path),
        storage={
            "state_root": str(tmp_path / "state"),
            "cache_root": str(tmp_path / "cache"),
            "run_root": str(tmp_path / "jobs"),
            "dataset_root": str(tmp_path / "datasets"),
        },
    )
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "job-records")
    now = datetime.now(timezone.utc).isoformat()
    owned = tmp_path / "jobs" / "job-unknown"
    owned.mkdir(parents=True)
    (owned / "evidence.txt").write_text("preserve", encoding="utf-8")
    store.write(
        JobRecord(
            "job-unknown",
            "local",
            "local",
            "job-unknown",
            JobState.UNKNOWN,
            ("python", "work.py"),
            str(owned / "work"),
            {},
            now,
            now,
            metadata={"name": "unknown-study", "scientific_identity": "sha256:unknown"},
            job_type="work",
        )
    )
    jobs = JobService(catalog, store)
    service = WorkService(catalog, jobs=jobs, storage=StorageService(catalog))

    preview = service.delete("unknown-study")
    assert preview["unknown_history_only"] == ["job-unknown"]
    assert preview["workspaces"] == []
    assert owned.is_dir()

    applied = service.delete("unknown-study", apply=True)
    assert applied["applied"] is True
    assert owned.is_dir()
    assert (owned / "evidence.txt").read_text(encoding="utf-8") == "preserve"
    assert not (store.root / "job-unknown.json").exists()


def test_research_work_ignores_legacy_single_run_telemetry_for_normal_work() -> None:
    now = datetime.now(timezone.utc).isoformat()
    normal = JobRecord(
        "job-normal",
        "local",
        "local",
        "provider-normal",
        JobState.RUNNING,
        ("python", "work.py"),
        "/tmp/work",
        {},
        now,
        now,
        metadata={
            "name": "preprocessing",
            "scientific_identity": "sha256:normal",
            "study_expected": False,
            "remote_state": {
                "study": {
                    "study_telemetry_version": 1,
                    "planned_runs": 1,
                    "candidates": [{"trial": 1, "runs": [{"seed": None}]}],
                }
            },
        },
        job_type="work",
    )
    legacy_study = normal.with_updates(
        job_id="job-study",
        scheduler_id="provider-study",
        metadata={
            "name": "training",
            "scientific_identity": "sha256:study",
            "remote_state": {
                "study": {
                    "study_telemetry_version": 1,
                    "planned_runs": 2,
                    "candidates": [{"trial": 1, "runs": [{"seed": 4}, {"seed": 7}]}],
                }
            },
        },
    )

    works = {work.name: work.to_dict() for work in aggregate_research_work((normal, legacy_study))}

    assert works["preprocessing"]["study_expected"] is False
    assert works["preprocessing"]["study"] is None
    assert works["training"]["study_expected"] is True
    assert works["training"]["study"] is not None


def test_failed_latest_attempt_preserves_study_identity_and_last_telemetry() -> None:
    now = datetime.now(timezone.utc).isoformat()
    study = {
        "study_telemetry_version": 1,
        "planned_runs": 4,
        "candidates": [{"trial": 1, "runs": [{"seed": 4}, {"seed": 7}]}],
    }
    live = JobRecord(
        "job-study-live",
        "local",
        "local",
        "provider-live",
        JobState.FAILED,
        ("python", "work.py"),
        "/tmp/work",
        {},
        now,
        now,
        metadata={
            "name": "training",
            "scientific_identity": "sha256:study-history",
            "study_expected": True,
            "remote_state": {"study": study},
        },
        job_type="work",
    )
    terminal_retry = live.with_updates(
        job_id="job-study-terminal",
        scheduler_id="provider-terminal",
        retry_of=live.job_id,
        metadata={
            "name": "training",
            "scientific_identity": "sha256:study-history",
            "study_expected": True,
            "remote_state": {"state": "failed"},
        },
    )

    work = aggregate_research_work((live, terminal_retry))[0].to_dict()

    assert work["state"] == "failed"
    assert work["study_expected"] is True
    assert work["study"] == study
    assert work["study_job_id"] == live.job_id


def test_terminal_reconciliation_merges_provider_state_without_erasing_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = ClusterProfile("local", workspace=str(tmp_path))
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "jobs")
    service = JobService(catalog, store)
    now = datetime.now(timezone.utc).isoformat()
    study = {
        "study_telemetry_version": 1,
        "planned_runs": 2,
        "candidates": [{"trial": 1, "runs": [{"seed": 4}, {"seed": 7}]}],
    }
    store.write(
        JobRecord(
            "job-study",
            "local",
            "local",
            "job-study",
            JobState.RUNNING,
            ("python", "work.py"),
            str(tmp_path / "work"),
            {},
            now,
            now,
            metadata={
                "name": "training",
                "study_expected": True,
                "remote_state": {"state": "running", "study": study},
            },
            job_type="work",
        )
    )
    monkeypatch.setattr(
        service,
        "_inventory",
        lambda _name: (
            {
                "request": {
                    "job_id": "job-study",
                    "command": ["python", "work.py"],
                    "work_dir": str(tmp_path / "work"),
                    "resources": {},
                    "created_at_utc": now,
                },
                "state": {"state": "failed", "exit_code": 1},
            },
        ),
    )

    reconciled = service.reconcile(all_clusters=True)[0]

    remote = reconciled.metadata["remote_state"]
    assert remote["state"] == "failed"
    assert remote["study"] == study


def test_work_delete_previews_then_removes_only_exact_owned_job(tmp_path: Path) -> None:
    profile = ClusterProfile(
        "local",
        workspace=str(tmp_path),
        storage={
            "state_root": str(tmp_path / "state"),
            "cache_root": str(tmp_path / "cache"),
            "run_root": str(tmp_path / "jobs"),
            "dataset_root": str(tmp_path / "datasets"),
        },
    )
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "job-records")
    jobs = JobService(catalog, store)
    now = datetime.now(timezone.utc).isoformat()
    record = JobRecord(
        "job-owned",
        "local",
        "local",
        "job-owned",
        JobState.SUCCEEDED,
        ("python", "work.py"),
        str(tmp_path / "jobs" / "job-owned" / "work"),
        {},
        now,
        now,
        metadata={
            "name": "named-work",
            "scientific_identity": "sha256:" + "1" * 64,
            "scientific_revision": "1" * 12,
        },
        job_type="work",
    )
    store.write(record)
    owned = tmp_path / "jobs" / "job-owned"
    owned.mkdir(parents=True)
    (owned / "result.json").write_text("{}", encoding="utf-8")
    dataset = tmp_path / "datasets" / "keep"
    dataset.mkdir(parents=True)
    (dataset / "data").write_text("keep", encoding="utf-8")
    service = WorkService(
        catalog,
        jobs=jobs,
        storage=StorageService(catalog),
    )

    preview = service.delete("named-work")
    assert not preview["applied"]
    assert owned.is_dir()
    assert store.get("job-owned").job_id == "job-owned"

    applied = service.delete("named-work", apply=True)
    assert applied["applied"]
    assert not owned.exists()
    assert (dataset / "data").read_text(encoding="utf-8") == "keep"
    assert not (store.root / "job-owned.json").exists()
    repeated = service.delete("named-work", apply=True)
    assert repeated["applied"]
    assert repeated["already_deleted"]
    assert repeated["workspaces"] == []


def test_remote_work_delete_uses_the_bounded_storage_operation(tmp_path: Path) -> None:
    profile = ClusterProfile(
        "remote",
        transport="ssh",
        host="remote.invalid",
        workspace="/scratch/research",
    )
    catalog = ClusterCatalog({"remote": profile})
    store = JobStore(tmp_path / "job-records")
    jobs = JobService(catalog, store)
    now = datetime.now(timezone.utc).isoformat()
    store.write(
        JobRecord(
            "job-remote",
            "remote",
            "local",
            "job-remote",
            JobState.FAILED,
            ("python", "work.py"),
            "/scratch/research/.lambdaforge/jobs/job-remote/work",
            {},
            now,
            now,
            metadata={
                "name": "remote-work",
                "scientific_identity": "sha256:" + "2" * 64,
            },
            job_type="work",
        )
    )
    factory = FakeFactory()
    service = WorkService(
        catalog,
        jobs=jobs,
        storage=StorageService(catalog, factory=factory),  # type: ignore[arg-type]
    )

    preview = service.delete("remote-work")
    assert preview["applied"] is False
    assert "delete-job" in factory.transport_instance.commands[-1]
    assert factory.transport_instance.commands[-1][-1] == "false"
    assert store.get("job-remote").job_id == "job-remote"

    applied = service.delete("remote-work", apply=True)
    assert applied["applied"] is True
    assert factory.transport_instance.commands[-1][-1] == "true"
    assert not (store.root / "job-remote.json").exists()
    repeated = service.delete("remote-work", apply=True)
    assert repeated["already_deleted"]
    assert [args[-1] for args in factory.transport_instance.commands] == [
        "probe-delete-reader", "false", "probe-delete-reader", "true"
    ]


class LoopbackStorageTransport(LocalTransport):
    """Exercise real subprocess startup with an isolated remote-shaped workspace."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.results: list[CommandResult] = []

    def run(
        self, command: Sequence[str], *, cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        args = tuple(command)
        assert args[0] == "cat" or args[1:3] == ("-B", "-c")
        self.commands.append(args)
        result = super().run(args, cwd=cwd, timeout=timeout)
        self.results.append(result)
        return result

    def put(self, source: str | Path, destination: str | Path) -> None:
        raise AssertionError("Selecting a storage reader must not stage anything.")


@pytest.fixture
def broken_reader_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONHOME", raising=False)
    monkeypatch.setenv("LAMBDAFORGE_HOST_COORDINATION_ROOT", str(tmp_path / "coordination"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "controller-state"))
    old_prefix = tmp_path / ".environment.tmp-removed"
    broken = tmp_path / "managed" / "bin" / "python"
    broken.parent.mkdir(parents=True)
    broken.write_text(
        "#!/bin/sh\n"
        f"export PYTHONHOME={shlex.quote(str(old_prefix))}\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    broken.chmod(0o700)
    # This candidate can import its standard library, but not the deletion dependencies.
    bare = tmp_path / "stdlib-only"
    bare.write_text(
        "#!/bin/sh\nunset PYTHONPATH\n"
        f'exec {shlex.quote(sys.executable)} -S "$@"\n'
    )
    bare.chmod(0o700)

    def setup(fallback: str = "configured"):
        profile = ClusterProfile(
            "remote", transport="ssh", host="remote.invalid", environment="managed",
            workspace=str(tmp_path / "remote"), command_prefix=("must-not-use-job-wrapper",),
            python=sys.executable if fallback == "configured" else str(bare),
        )
        assert profile.storage is not None
        catalog = ClusterCatalog({"remote": profile})
        jobs = JobService(catalog, JobStore(tmp_path / "history"))
        state_root = Path(profile.storage.state_root)
        state_root.mkdir(parents=True)
        pointer = state_root / "active-environment"
        pointer.write_text(str(broken) + "\n")
        if fallback == "provisioned":
            runtime = PythonRuntime(
                "provisioned", sys.executable, sys.version.split()[0], "CPython", "Linux", "x86_64",
                "existing", None, False, True, "reuse",
            )
            (state_root / "active-python-runtime.json").write_text(json.dumps(runtime.to_dict()))
        job = Path(profile.storage.job_root) / "job-visual"
        (job / "work").mkdir(parents=True)
        (job / "work" / "artifact").write_bytes(b"payload")
        (job / "state.json").write_text(
            json.dumps({"job_id": job.name, "state": "succeeded"})
        )
        now = datetime.now(timezone.utc).isoformat()
        jobs.store.write(
            JobRecord(
                job.name, profile.name, "local", job.name, JobState.SUCCEEDED, (str(broken),),
                str(job / "work"), {}, now, now, metadata={"name": "visual"}, job_type="work",
            )
        )
        transport = LoopbackStorageTransport()
        factory = FakeFactory()
        monkeypatch.setattr(factory, "transport", lambda _: transport)
        service = WorkService(
            catalog, jobs=jobs,
            storage=StorageService(catalog, factory=factory, jobs=jobs),  # type: ignore[arg-type]
        )
        return service, transport, job, pointer

    return setup


@pytest.mark.parametrize("fallback", ["configured", "provisioned"])
def test_remote_delete_probes_real_collector_after_broken_prefix(broken_reader_work, fallback):
    service, transport, job, pointer = broken_reader_work(fallback)
    original_pointer = pointer.read_bytes()
    preview = service.delete("visual")
    assert preview["workspaces"][0]["reclaimable_bytes"] > 0
    assert job.is_dir() and service.jobs.store.get(job.name).state is JobState.SUCCEEDED
    assert "encodings" in transport.results[1].stderr
    assert "No module named" in transport.results[1].stderr

    result = service.delete("visual", apply=True, reviewed_scope=preview["deletion_scope"])

    assert result["workspaces"][0]["applied"] and not job.exists()
    assert not service.jobs.store.records()
    collectors = [args for args in transport.commands if args[0] != "cat"]
    assert [args[-1] for args in collectors if "delete-job" in args] == ["false", "true"]
    assert all(args[0] == sys.executable for args in collectors if "delete-job" in args)
    assert pointer.read_bytes() == original_pointer


def test_remote_delete_without_compatible_reader_keeps_workspace_and_history(
    broken_reader_work, monkeypatch, capsys
):
    service, transport, job, pointer = broken_reader_work("none")
    original_pointer = pointer.read_bytes()
    with pytest.raises(LambdaForgeError) as raised:
        service.delete("visual")
    details = raised.value.diagnostic.to_dict()
    assert details["context"]["reason_code"] == "STORAGE_DELETE_READER_UNAVAILABLE"
    assert details["context"]["phase"] == "preview"
    assert details["context"]["workspace"] == "unverified"
    attempts = details["context"]["reader_attempts"]
    assert [attempt["source"] for attempt in attempts] == [
        "active-environment", "configured-python"
    ]
    assert "encodings" in attempts[0]["diagnostic"]
    assert "No module named" in attempts[1]["diagnostic"]

    # The actual public entry point must not flatten the structured failure.
    monkeypatch.setattr(ClusterCatalog, "load", lambda *args: service.catalog)
    monkeypatch.setattr(
        import_module(CommandLineInterface.__module__), "WorkService", lambda *args: service
    )
    assert CommandLineInterface.main(["delete", "visual", "--apply", "--json"]) != 0
    out = capsys.readouterr()
    envelope = json.loads(out.out or out.err)
    assert envelope["context"]["phase"] == "apply"
    assert envelope["job_id"] == job.name
    assert "lf delete job-visual --json" in {c["command"] for c in envelope["commands"]}
    assert not any("delete-job" in args for args in transport.commands)
    assert (job / "work" / "artifact").read_bytes() == b"payload"
    assert service.jobs.store.get(job.name).state is JobState.SUCCEEDED
    assert pointer.read_bytes() == original_pointer


@pytest.mark.parametrize(
    ("blocker", "reason"),
    [
        ("active", "Provider state is active"),
        ("foreign", "not owned by this Job"),
        ("consumer", "retained by a historical input consumer"),
    ],
)
def test_remote_delete_fallback_preserves_native_safety(
    broken_reader_work, blocker, reason
):
    service, transport, job, _ = broken_reader_work()
    preview = service.delete("visual")
    if blocker in {"active", "foreign"}:
        state = (
            {"job_id": job.name, "state": "running"} if blocker == "active"
            else {"job_id": "job-another", "state": "succeeded"}
        )
        (job / "state.json").write_text(json.dumps(state))
    else:
        consumer = job.parent / "job-consumer"
        consumer.mkdir()
        (consumer / "request.json").write_text(json.dumps({
            "command": ["LAMBDAFORGE_RESULT_LOCATIONS=" + json.dumps({"input": str(job / "work")})]
        }))

    with pytest.raises(RuntimeError, match=reason):
        service.delete("visual", apply=True, reviewed_scope=preview["deletion_scope"])

    assert (job / "work" / "artifact").read_bytes() == b"payload"
    assert service.jobs.store.get(job.name).state is JobState.SUCCEEDED
    assert sum(args[-1] == "true" for args in transport.commands) == 1


def test_remote_delete_fallback_does_not_bypass_execution_lock(broken_reader_work):
    service, transport, job, _ = broken_reader_work()
    execution = job / "work/.lambdaforge/runs/visual/execution-active"
    execution.mkdir(parents=True)
    preview = service.delete("visual")
    with CrossProcessFileLock(
        execution / ".controller.lock", shared=False, timeout_seconds=1, poll_interval_seconds=0.01
    ):
        with pytest.raises(RuntimeError, match="live writer"):
            service.delete("visual", apply=True, reviewed_scope=preview["deletion_scope"])
    assert (job / "work" / "artifact").read_bytes() == b"payload"
    assert service.jobs.store.get(job.name).state is JobState.SUCCEEDED
    assert sum(args[-1] == "true" for args in transport.commands) == 1


def test_local_legacy_relative_job_root_recovers_real_terminal_state(tmp_path: Path) -> None:
    project = tmp_path / "consumer"
    experiments = project / "experiments"
    experiments.mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='consumer'\nversion='1'\n")
    config = experiments / "dna_design.yaml"
    config.write_text("name: dna-design\nrun: consumer.Design\n", encoding="utf-8")
    profile = ClusterProfile("local")
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "history")
    now = datetime.now(timezone.utc).isoformat()
    job_id = "job-legacy-relative"
    relative_work = Path(".lambdaforge/remote/.lambdaforge/jobs") / job_id / "work"
    job_dir = experiments / relative_work.parent
    job_dir.mkdir(parents=True)
    (job_dir / "state.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "state": "failed",
                "message": "Requested 36 CPU cores but only 16 are available.",
            }
        ),
        encoding="utf-8",
    )
    store.write(
        JobRecord(
            job_id,
            "local",
            "local",
            job_id,
            JobState.UNKNOWN,
            ("python", "-m", "lambdaforge"),
            str(relative_work),
            {},
            now,
            now,
            config_path=str(config),
            metadata={"source_config_path": str(config), "unreachable_error": "old path"},
            job_type="work",
        )
    )

    recovered = JobService(catalog, store).get(job_id)

    assert recovered.state is JobState.FAILED
    assert recovered.metadata["remote_state"]["message"].startswith("Requested 36 CPU")
    assert "unreachable_error" not in recovered.metadata


def test_local_submission_storage_is_anchored_to_consumer_project(tmp_path: Path) -> None:
    project = tmp_path / "consumer"
    experiments = project / "experiments"
    experiments.mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname='consumer'\nversion='1'\n")
    config = experiments / "work.yaml"
    config.write_text("name: work\nrun: consumer.Work\n", encoding="utf-8")

    resolved = JobService._submission_profile(
        ClusterProfile("local"),
        config_path=str(config),
        work_dir=experiments,
    )

    assert Path(resolved.workspace) == project / ".lambdaforge/remote"
    assert Path(resolved.storage.run_root) == (project / ".lambdaforge/remote/.lambdaforge/jobs")


def test_clear_history_removes_terminal_jobs_and_preserves_active(tmp_path: Path) -> None:
    profile = ClusterProfile(
        "local",
        workspace=str(tmp_path),
        storage={
            "state_root": str(tmp_path / "state"),
            "cache_root": str(tmp_path / "cache"),
            "run_root": str(tmp_path / "jobs"),
        },
    )
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "history")
    jobs = JobService(catalog, store)
    now = datetime.now(timezone.utc).isoformat()
    for job_id, state in (
        ("job-succeeded", JobState.SUCCEEDED),
        ("job-failed", JobState.FAILED),
        ("job-running", JobState.RUNNING),
    ):
        work = tmp_path / "jobs" / job_id / "work"
        work.mkdir(parents=True)
        store.write(
            JobRecord(
                job_id,
                "local",
                "local",
                None if state is JobState.RUNNING else job_id,
                state,
                ("python", "work.py"),
                str(work),
                {},
                now,
                now,
                metadata={"name": job_id},
            )
        )
        submission = store.root / "submissions" / job_id
        submission.mkdir(parents=True)
        (submission / "request.json").write_text("{}", encoding="utf-8")
    service = WorkService(catalog, jobs=jobs, storage=StorageService(catalog))

    preview = service.clear_history()
    assert set(preview["terminal_jobs"]) == {"job-succeeded", "job-failed"}
    assert preview["active_jobs_preserved"] == ["job-running"]
    assert (tmp_path / "jobs/job-succeeded").is_dir()

    applied = service.clear_history(apply=True)

    assert set(applied["deleted_jobs"]) == {"job-succeeded", "job-failed"}
    assert (
        store.get(
            "job-running",
        ).state
        is JobState.RUNNING
    )
    assert (tmp_path / "jobs/job-running").is_dir()
    assert not (tmp_path / "jobs/job-succeeded").exists()
    assert not (store.root / "submissions/job-succeeded").exists()


def test_batch_preview_apply_and_blockers_are_independent(tmp_path: Path) -> None:
    profile = ClusterProfile("local", workspace=str(tmp_path))
    assert profile.storage is not None
    catalog = ClusterCatalog({"local": profile})
    store = JobStore(tmp_path / "history")
    service = WorkService(catalog, jobs=JobService(catalog, store))
    now = datetime.now(timezone.utc).isoformat()
    root = Path(profile.storage.job_root)
    for name, state in (
        ("done", JobState.SUCCEEDED),
        ("study", JobState.FAILED),
        ("active", JobState.RUNNING),
        ("unknown", JobState.UNKNOWN),
        ("new-owner", JobState.FAILED),
    ):
        job_id = f"job-{name}"
        workspace = root / job_id / "work"
        workspace.mkdir(parents=True)
        (workspace / "artifact").write_bytes(b"payload")
        store.write(
            JobRecord(
                job_id,
                "local",
                "local",
                None,
                state,
                ("python",),
                str(workspace),
                {},
                now,
                now,
                metadata={"name": name, "study_expected": name == "study"},
                job_type="work",
            )
        )
    ids = {item.name: item.work_id for item in aggregate_research_work(store.records())}
    report = service.delete_many(tuple(ids.values()))
    assert not report["applied"]
    by_id = {item["work_id"]: item for item in report["items"]}
    assert "cancel it first" in by_id[ids["active"]]["error"]
    assert by_id[ids["unknown"]]["unknown_history_only"] == ["job-unknown"]
    assert by_id[ids["study"]]["workspaces"][0]["reclaimable_bytes"] == 7
    assert (root / "job-done").exists()
    reviewed = {key: item["deletion_scope"] for key, item in by_id.items() if "error" not in item}
    reviewed[ids["new-owner"]][0]["root"] = str(tmp_path / "other")
    applied = service.delete_many(tuple(reviewed), reviewed=reviewed)
    blocked = [item for item in applied["items"] if "error" in item]
    assert len(blocked) == 1 and "scope changed" in blocked[0]["error"]
    assert not (root / "job-done").exists()
    assert not (root / "job-study").exists()
    assert (root / "job-new-owner").exists()
    assert (root / "job-unknown").exists()
    assert (root / "job-active").exists()


def test_workspace_delete_defers_active_or_recovering_provider(tmp_path: Path) -> None:
    descriptor = {
        "state_root": str(tmp_path / "state"),
        "cache_root": str(tmp_path / "cache"),
        "run_root": str(tmp_path / "jobs"),
    }
    job = tmp_path / "jobs/job-example"
    execution = job / "work/.lambdaforge/runs/model/execution-pinned"
    execution.mkdir(parents=True)
    state = job / "state.json"
    state.write_text(json.dumps({"state": "running", "job_id": job.name}))
    with pytest.raises(ValueError, match="Provider state is active"):
        StorageOperations.delete_job(descriptor, job.name, apply=True)
    state.write_text(json.dumps({"state": "failed", "job_id": job.name}))
    with CrossProcessFileLock(
        execution / ".controller.lock", shared=False, timeout_seconds=1, poll_interval_seconds=0.01
    ):
        with pytest.raises(ValueError, match="live writer"):
            StorageOperations.delete_job(descriptor, job.name, apply=True)
    assert job.is_dir()
    assert StorageOperations.delete_job(descriptor, job.name, apply=True)["reclaimed_bytes"] > 0
    assert not job.exists()
