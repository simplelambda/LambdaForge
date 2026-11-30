"""Competing scientific owners share startup capacity, not scientific decisions or GPU grants."""

import json
import os

import pytest

from lambdaforge.controlplane.ProcessIdentity import ProcessIdentity
from lambdaforge.runtime.SharedGPUAdmission import (
    _fairness_peer,
    _job_absence_proven,
    reconcile_gpu_commitments,
    shared_gpu_launch,
)


def launch(root, study, free, *, worker=None, observed=None, device="GPU-one"):
    return shared_gpu_launch(
        root,
        device,
        lambda: study,
        stagger_seconds=0,
        startup_bytes=60,
        metadata={"study": study, "worker_identity_path": str(worker) if worker else None},
        observed_pid_bytes=observed or {},
        capacity_check=lambda extra: free - extra >= 60,
    )


def test_delayed_startup_consumption_blocks_peer_then_reconciles_without_double_count(tmp_path):
    worker = tmp_path / "worker.json"
    worker.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "create_time": __import__("psutil").Process().create_time(),
                "controller_pid": os.getpid(),
            }
        )
    )
    root = tmp_path / "coord"
    assert launch(root, "study-a", 100, worker=worker) == "study-a"
    # Physical bytes still look free while the first Run starts.
    assert launch(root, "study-b", 100) is None
    # Only the unobserved deficit remains; observed 40 already occupies physical VRAM.
    assert launch(root, "study-b", 80, observed={os.getpid(): 40}) == "study-b"


def test_own_native_envelope_not_reserved_again(tmp_path):
    root = tmp_path / "coord"
    assert launch(root, "study-a", 100) == "study-a"
    assert launch(root, "study-a", 100) == "study-a"


def test_fairness_yields_to_older_feasible_peer_without_forced_alternation():
    waiters = {
        "own": {"waiting_since": 95, "launches": 10, "priority": 1, "required_bytes": 20},
        "peer": {"waiting_since": 60, "launches": 0, "priority": 1, "required_bytes": 30},
    }
    assert _fairness_peer(waiters, "own", 40, now=100, minimum_wait=30)
    # Heavy peer cannot use the opportunity; light work must not stall behind it.
    assert not _fairness_peer(waiters, "own", 25, now=100, minimum_wait=30)
    assert not _fairness_peer(waiters, "own", 40, now=70, minimum_wait=30)
    waiters["own"]["waiting_since"] = 0
    waiters["own"]["priority"] = 10
    assert not _fairness_peer(waiters, "own", 40, now=100, minimum_wait=30)


def test_independent_gpu_and_mig_namespaces_are_not_serialized(tmp_path):
    root = tmp_path / "coord"
    assert launch(root, "a", 100) == "a"
    assert launch(root, "b", 100, device="GPU-two") == "b"
    assert launch(root, "c", 100, device="MIG-instance") == "c"


def test_missing_worker_identity_is_pending_not_failure(tmp_path):
    root = tmp_path / "coord"
    assert launch(root, "a", 100, worker=tmp_path / "not-yet-created") == "a"
    assert launch(root, "b", 100) is None


def test_confirmed_worker_death_releases_capacity(tmp_path, monkeypatch):
    worker = tmp_path / "worker.json"
    worker.write_text(json.dumps({"pid": 123456, "create_time": 1, "controller_pid": os.getpid()}))
    root = tmp_path / "coord"
    assert launch(root, "a", 100, worker=worker) == "a"
    monkeypatch.setattr(ProcessIdentity, "storage_status", lambda self: "dead")
    assert launch(root, "b", 100) == "b"


def test_unresolved_worker_owner_never_reclaims_commitment(tmp_path, monkeypatch):
    root = tmp_path / "coord"
    assert launch(root, "a", 100) == "a"
    monkeypatch.setattr(ProcessIdentity, "storage_status", lambda self: "unresolved")
    assert launch(root, "b", 100) is None


def test_raw_ordinals_and_unsafe_roots_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="UUID"):
        launch(tmp_path / "coord", "a", 100, device="0")


@pytest.mark.parametrize("status", ["dead", "reused"])
def test_deleted_job_reconciles_startup_and_admits_a_new_study(tmp_path, monkeypatch, status):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    old_job = tmp_path / "jobs" / "job-old"
    old_job.parent.mkdir()
    root = tmp_path / "coord"
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", old_job.name)
    assert (
        shared_gpu_launch(
            root,
            "GPU-one",
            lambda: "old",
            stagger_seconds=0,
            startup_bytes=100,
            metadata={
                "study": "old",
                "job_state_path": str(old_job / "state.json"),
                "worker_identity_path": str(old_job / "worker.json"),
            },
        )
        == "old"
    )
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", "job-new")
    monkeypatch.setattr(
        ProcessIdentity,
        "storage_status",
        lambda self: status if self.job_id == "job-old" else "alive",
    )
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: ({"job-new": [123]}, []))
    assert launch(root, "new", 100) == "new"
    records = json.loads(next(root.glob("*.json")).read_text())["commitments"]
    assert len(records) == 1
    assert records[0]["metadata"]["study"] == "new"
    assert not old_job.exists()  # No fabricated state or persisted scientific edits.


@pytest.mark.parametrize("status", ["alive", "unresolved", "dead"])
@pytest.mark.parametrize("evidence", ["clear", "orphan", "unknown"])
def test_deleted_job_requires_native_absence_not_just_missing_files(
    tmp_path, monkeypatch, status, evidence
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    owner = ProcessIdentity(100, 100, 100.0, "digest", "job-old")
    monkeypatch.setattr(ProcessIdentity, "storage_status", lambda self: status)
    monkeypatch.setattr(ProcessSupervisor, "_host_boot_time", lambda: None)
    monkeypatch.setattr(
        ProcessSupervisor,
        "_process_markers",
        lambda: (
            {"job-old": [101]} if evidence == "orphan" else {},
            [{"pid": 102}] if evidence == "unknown" else [],
        ),
    )
    metadata = {"job_state_path": str(tmp_path / "job-old" / "state.json")}
    assert _job_absence_proven(metadata, owner) == (status == "dead" and evidence == "clear")


def test_existing_corrupt_or_unsafe_job_does_not_use_detached_absence(tmp_path, monkeypatch):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    owner = ProcessIdentity(100, 100, 100.0, "digest", "job-old")
    job = tmp_path / owner.job_id
    job.mkdir()
    (job / "state.json").write_text("not-json")
    (job / "request.json").write_text("{}")
    monkeypatch.setattr(ProcessIdentity, "storage_status", lambda self: "dead")
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: ({}, []))
    assert not _job_absence_proven({"job_state_path": str(job / "state.json")}, owner)
    assert not _job_absence_proven(
        {"job_state_path": str(tmp_path / "job-other" / "state.json")}, owner
    )
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert not _job_absence_proven(
        {"job_state_path": str(alias / owner.job_id / "state.json")}, owner
    )


@pytest.fixture
def old_reservation(tmp_path, monkeypatch):
    from lambdaforge.runtime.HostCoordination import coordination_root

    monkeypatch.setenv("LAMBDAFORGE_HOST_COORDINATION_ROOT", str(tmp_path / "hosts"))
    root = coordination_root("gpu-admission")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    job = jobs / "job-deleted"
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", job.name)
    assert shared_gpu_launch(
        root,
        "GPU-one",
        lambda: "queued-worker",
        stagger_seconds=0,
        metadata={
            "study": "old",
            "job_state_path": str(job / "state.json"),
            "worker_identity_path": str(job / "worker.json"),
        },
        startup_bytes=95,
    )
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", "job-waiting")
    monkeypatch.setattr(
        ProcessIdentity,
        "storage_status",
        lambda self: "dead" if self.job_id == job.name else "alive",
    )
    descriptor = {
        "run_root": str(jobs),
        "state_root": str(tmp_path / "state"),
        "cache_root": str(tmp_path / "cache"),
    }
    return root, job, descriptor


def test_native_delete_reconciles_before_workspace_evidence_is_removed(
    old_reservation, monkeypatch
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor
    from lambdaforge.controlplane.StorageOperations import StorageOperations

    root, job, descriptor = old_reservation
    job.mkdir()
    ledger = next(root.glob("*.json"))
    initial = ledger.read_bytes()
    owner = json.loads(initial)["commitments"][0]["controller"]
    (job / "state.json").write_text(
        json.dumps(
            {
                "job_id": job.name,
                "state": "failed",
                "process_identity": owner,
            }
        )
    )
    (job / "request.json").write_text(json.dumps({"job_id": job.name}))
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: ({}, []))
    preview = StorageOperations.delete_job(descriptor, job.name)
    assert preview["gpu_admission"]["reservations"][0]["action"] == "release"
    assert ledger.read_bytes() == initial and job.is_dir()
    applied = StorageOperations.delete_job(descriptor, job.name, apply=True)
    assert applied["gpu_admission"]["removed"] == 1 and not job.exists()
    # New unreadable processes after deletion must not resurrect old startup bytes.
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: ({}, [{"pid": 999}]))
    assert launch(root, "waiting", 100) == "waiting"


def test_existing_workspace_is_not_deleted_if_its_exact_worker_survives(
    old_reservation, monkeypatch
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor
    from lambdaforge.controlplane.StorageOperations import StorageOperations

    root, job, descriptor = old_reservation
    job.mkdir()
    stamp = next(root.glob("*.json"))
    ledger = json.loads(stamp.read_text())
    owner = ledger["commitments"][0]["controller"]
    (job / "state.json").write_text(
        json.dumps(
            {
                "job_id": job.name,
                "state": "failed",
                "process_identity": owner,
            }
        )
    )
    (job / "request.json").write_text(json.dumps({"job_id": job.name}))
    (job / "worker.json").write_text(
        json.dumps(
            {
                "controller_pid": owner["pid"],
                "controller_create_time": owner["create_time"],
                "pid": 456,
                "create_time": owner["create_time"],
            }
        )
    )
    monkeypatch.setattr(
        ProcessIdentity, "storage_status", lambda self: "alive" if self.pid == 456 else "dead"
    )
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: ({}, []))
    before = stamp.read_bytes()
    with pytest.raises(ValueError, match="WORKER_ALIVE"):
        StorageOperations.delete_job(descriptor, job.name, apply=True)
    assert job.is_dir() and stamp.read_bytes() == before


def test_reconciliation_stays_in_project_and_respects_native_lock(old_reservation, tmp_path):
    from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock

    root, job, _ = old_reservation
    assert not reconcile_gpu_commitments(tmp_path / "other-project", apply=True, root=root)[
        "reservations"
    ]
    stamp = next(root.glob("*.json"))
    with CrossProcessFileLock(
        stamp.with_suffix(".lock"),
        shared=False,
        create=False,
        timeout_seconds=0.1,
        poll_interval_seconds=0.01,
    ):
        before = stamp.read_bytes()
        report = reconcile_gpu_commitments(job.parent, apply=True, root=root)
        assert report["busy"] == [stamp.stem] and report["removed"] == 0
        assert stamp.read_bytes() == before


def test_one_dead_controller_scan_cannot_release_another_owners_new_worker(
    old_reservation, monkeypatch
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    root, job, _ = old_reservation
    stamp = next(root.glob("*.json"))
    ledger = json.loads(stamp.read_text())
    first = ledger["commitments"][0]
    second_job = job.parent / "job-second"
    second = {
        **first,
        "id": "second-reservation",
        "controller": {**first["controller"], "job_id": second_job.name},
        "metadata": {
            **first["metadata"],
            "job_state_path": str(second_job / "state.json"),
            "worker_identity_path": str(second_job / "worker.json"),
        },
    }
    ledger["commitments"].append(second)
    stamp.write_text(json.dumps(ledger))
    scans = iter([({}, []), ({second_job.name: [456]}, [])])
    monkeypatch.setattr(ProcessIdentity, "storage_status", lambda self: "dead")
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: next(scans))
    report = reconcile_gpu_commitments(job.parent, apply=True, root=root)
    assert report["removed"] == 1 and report["reservations"][1]["action"] == "retain"
    assert json.loads(stamp.read_text())["commitments"] == [second]


@pytest.mark.parametrize(
    "evidence,reason",
    [
        (({"job-deleted": [234]}, []), "OWNED_PROCESSES_SURVIVE"),
        (({}, [{"pid": 234}]), "PROCESS_OWNERSHIP_UNRESOLVED"),
    ],
)
def test_expired_deleted_job_remains_protected_with_live_or_unresolved_worker(
    old_reservation, monkeypatch, evidence, reason
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    root, job, _ = old_reservation
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: evidence)
    stamp = next(root.glob("*.json"))
    ledger = json.loads(stamp.read_text())
    ledger["commitments"][0]["expires_at"] = 0
    stamp.write_text(json.dumps(ledger))
    blocked = []
    assert (
        shared_gpu_launch(
            root,
            "GPU-one",
            lambda: pytest.fail("unsafe launch"),
            stagger_seconds=0,
            metadata={"study": "pending"},
            startup_bytes=60,
            capacity_check=lambda x: x == 0,
            on_blockers=blocked.extend,
        )
        is None
    )
    report = reconcile_gpu_commitments(job.parent, apply=True, root=root)
    assert report["removed"] == 0
    row = report["reservations"][0]
    assert row["expired"] and row["reason"] == reason and row["action"] == "retain"
    assert blocked[0]["reservation"] == row["reservation"]


def test_waiting_coordinator_can_start_without_restart_after_proof_arrives(
    old_reservation, monkeypatch
):
    from lambdaforge.controlplane.ProcessSupervisor import ProcessSupervisor

    root, job, _ = old_reservation
    scans = [({}, [{"pid": 234}])]
    monkeypatch.setattr(ProcessSupervisor, "_process_markers", lambda: scans[0])
    queued = ["first run"]
    launches = []

    def schedule():
        def start():
            launches.append(queued.pop())
            return launches[-1]

        return shared_gpu_launch(
            root,
            "GPU-one",
            start,
            stagger_seconds=0,
            metadata={"study": "same-execution"},
            startup_bytes=60,
            capacity_check=lambda extra: 100 - extra >= 60,
        )

    assert schedule() is None and not launches
    scans[0] = ({}, [])
    preview = reconcile_gpu_commitments(job.parent, job_id=job.name, root=root)
    assert preview["reservations"][0]["action"] == "release"
    assert preview["removed"] == 0 and queued
    applied = reconcile_gpu_commitments(job.parent, job_id=job.name, apply=True, root=root)
    assert applied["removed"] == 1
    scans[0] = ({}, [{"pid": 999}])
    assert schedule() == "first run" and launches == ["first run"]


def test_human_status_distinguishes_coordinator_and_blocking_job():
    from lambdaforge.runtime.AdmissionDiagnostics import study_admission_lines

    lines = study_admission_lines(
        {
            "job_state": "running",
            "counts": {"active_runs": 0, "queued_runs": 8},
            "admission": {
                "current": {
                    "launch_waits": [
                        {
                            "reason": "peer-startup-future-envelope-headroom",
                            "reservations": [
                                {
                                    "job": "job-deleted",
                                    "reservation": "commitment-1",
                                    "startup_bytes": 95,
                                    "reason": "PROCESS_OWNERSHIP_UNRESOLVED",
                                    "unresolved_process_count": 4,
                                }
                            ],
                        }
                    ]
                }
            },
        }
    )
    assert "0 active Runs · 8 waiting" in lines[0]
    assert "commitment-1 · job-deleted" in lines[1]
    assert "4 unresolved processes" in lines[1]


def test_provider_reconciliation_script_reads_same_ledger_in_subprocess(old_reservation, tmp_path):
    import sys
    from types import SimpleNamespace

    from lambdaforge.controlplane.ClusterProfile import ClusterProfile
    from lambdaforge.controlplane.LocalTransport import LocalTransport
    from lambdaforge.controlplane.StorageService import StorageService

    root, job, descriptor = old_reservation
    profile = ClusterProfile(
        "fixture",
        workspace=str(tmp_path),
        transport="ssh",
        host="unused.invalid",
        python=sys.executable,
    )
    # Exercise the production provider payload without contacting a real host.
    catalog = SimpleNamespace(get=lambda _: profile)
    service = StorageService(
        catalog, factory=SimpleNamespace(transport=lambda _: LocalTransport()), jobs=object()
    )
    ledger = next(root.glob("*.json"))
    before = ledger.read_bytes()
    report = service._invoke(
        "fixture", "reconcile-gpu", descriptor, references={"job_id": job.name}
    )
    assert report["applied"] is False
    assert report["reservations"][0]["job"] == job.name
    # The old fixture owner is the actual still-alive pytest controller in this subprocess.
    assert report["reservations"][0]["reason"] == "CONTROLLER_ALIVE"
    assert ledger.read_bytes() == before
