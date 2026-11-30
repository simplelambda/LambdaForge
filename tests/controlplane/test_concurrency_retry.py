"""Native public preview/apply with fixture metadata and intercepted submission only."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import yaml

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.work import WorkRunner
from tests.work.test_fixed_study_recovery import config_at
from tests.work.test_fixed_study_recovery import inline_dispatch as inline_dispatch
from tests.work.test_single_work_recovery import snapshot


@pytest.fixture
def study_job(tmp_path, monkeypatch, inline_dispatch):
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", "job-policy-owner")
    root = tmp_path / "job-policy-owner/work"
    root.mkdir(parents=True)
    original = config_at(root)
    original.source.write_text(yaml.safe_dump(original.to_dict()))
    result = WorkRunner().run(original)
    selected = root / "safer.yaml"
    selected.write_text(
        yaml.safe_dump(
            {**original.to_dict(), "execution": {"failure_retries": 0, "max_parallel": 2}}
        )
    )
    profile = ClusterProfile(
        "fixture", transport="ssh", host="not-connected.invalid", workspace=str(tmp_path / "remote")
    )
    factory = SimpleNamespace(
        transport=lambda _: LocalTransport(), scheduler=lambda *_: SimpleNamespace()
    )
    jobs = JobService(ClusterCatalog({"fixture": profile}), JobStore(tmp_path / "index"), factory)
    now = datetime.now(timezone.utc).isoformat()
    record = JobRecord(
        "job-policy-owner",
        "fixture",
        "local",
        None,
        JobState.FAILED,
        (),
        str(root),
        original.resources.to_dict(),
        now,
        now,
        config_path=str(original.source),
        job_type="work",
        metadata={
            "study_expected": True,
            "submission_mode": "asynchronous",
            "source_config_path": str(original.source),
            "run_arguments": [],
            "name": "fixed",
            "scientific_identity": result.scientific_fingerprint,
        },
    )
    jobs.store.write(record)
    return jobs, record, result, selected


def test_native_preview_is_read_only_and_apply_requires_both_reviewed_consent_and_owner(
    study_job, monkeypatch
):
    jobs, record, result, selected = study_job
    before, index = snapshot(result.execution_dir), snapshot(jobs.store.root)
    plan = jobs.retry(record.job_id, config=selected, dry_run=True).recovery_plan
    assert plan["reuse_runs"] == 9 and plan["retry_runs"] == 1
    assert plan["operational_recovery"]["contract"] == "study-concurrency-v1"
    assert plan["operational_recovery"]["packing"]["max_parallel"] == 2
    assert before == snapshot(result.execution_dir) and index == snapshot(jobs.store.root)
    launches = []
    popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if "lambdaforge.controlplane.SubmissionWorker" in command:
            launches.append(command)
            return SimpleNamespace(pid=1234)
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(ValueError, match="accept-operational-changes"):
        jobs.retry(record.job_id, config=selected, accept_code_change=True)
    assert not launches
    handle = jobs.retry(
        record.job_id,
        config=selected,
        accept_operational_changes=True,
        config_sha256=plan["configuration"]["sha256"],
    )
    new = jobs.get(handle.job_id, refresh=False)
    assert len(launches) == 1
    assert new.metadata["recovery_execution_dir"] == str(result.execution_dir)
    assert new.metadata["recovery_owner_job"] == record.job_id
    assert new.metadata["recovery_request"]["operational_recovery"] == plan["operational_recovery"]
    assert new.metadata["recovery_request"]["accept_operational_changes"] is True
    assert "--accept-operational-changes" in new.metadata["run_arguments"]
    assert before == snapshot(result.execution_dir)


def test_active_study_still_cannot_be_recovered(study_job):
    jobs, record, result, selected = study_job
    jobs.store.write(record.with_updates(state=JobState.RUNNING))
    with pytest.raises(ValueError, match="Retry applies only"):
        jobs.retry(record.job_id, config=selected, dry_run=True)


def test_current_worker_must_support_concurrency_contract():
    import sys

    from lambdaforge.controlplane.CommandResult import CommandResult
    from lambdaforge.controlplane.ControlPlane import ControlPlane

    old = SimpleNamespace(
        run=lambda *a, **k: CommandResult(0, "single-allocation-guard-v1\nbounded-role-chain-v2")
    )
    with pytest.raises(ValueError, match="study-concurrency-v1"):
        ControlPlane._verify_recovery_binding_runtime(old, "python", operational_changes=True)
    ControlPlane._verify_recovery_binding_runtime(
        LocalTransport(), sys.executable, operational_changes=True
    )
