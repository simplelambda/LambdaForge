"""Public retry reviews guards without a real submission or scientific computation."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.work import WorkRunner
from tests.work.test_operational_guard_recovery import guarded_config
from tests.work.test_single_work_recovery import snapshot


@pytest.fixture
def guard_job(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMBDAFORGE_JOB_ID", "job-operational-owner")
    root = tmp_path / "job-operational-owner/work"
    original = guarded_config(root)
    failed = WorkRunner().run(original)
    profile = ClusterProfile(
        "fixture", transport="ssh", host="not-connected.invalid", workspace=str(tmp_path / "remote")
    )
    jobs = JobService(
        ClusterCatalog({profile.name: profile}),
        JobStore(tmp_path / "index"),
        SimpleNamespace(
            transport=lambda _: LocalTransport(), scheduler=lambda *_: SimpleNamespace()
        ),
    )
    now = datetime.now(timezone.utc).isoformat()
    record = JobRecord(
        "job-operational-owner",
        profile.name,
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
            "source_config_path": str(original.source),
            "study_expected": False,
            "submission_mode": "asynchronous",
            "run_arguments": [],
            "name": "guard",
            "scientific_identity": failed.scientific_fingerprint,
        },
    )
    jobs.store.write(record)
    return jobs, record, failed, root


def test_preview_preserves_168_files_and_exposes_original_effective_values(guard_job):
    jobs, record, failed, root = guard_job
    baseline = jobs.retry_preview(record.job_id, config=guarded_config(root).source)
    assert baseline["strategy"] == "single" and baseline["operational_recovery"] == {}
    selected = guarded_config(root, 8_000_000)
    before, index = snapshot(failed.execution_dir), snapshot(jobs.store.root)
    handle = jobs.retry(record.job_id, dry_run=True, config=selected.source)
    plan = handle.recovery_plan
    files = plan["runs"][0]["checkpoint_collection"]
    assert files["registered_files"] == 168 and files["missing_or_size_invalid"] == 0
    change = plan["operational_recovery"]["changes"]["allocation_limit"]
    assert change["original"] == 4_000_000 and change["effective"] == 8_000_000
    assert plan["operational_recovery"]["approval_required"] is True
    assert plan["runs"][0]["next_attempt"] == 2
    assert before == snapshot(failed.execution_dir)
    assert index == snapshot(jobs.store.root)


def test_apply_requires_approval_and_audits_exact_plan_without_a_real_submission(
    guard_job, monkeypatch
):
    jobs, record, failed, root = guard_job
    selected = guarded_config(root, 8_000_000)
    launches = []
    actual_popen = subprocess.Popen

    def popen(command, *args, **kwargs):
        if "lambdaforge.controlplane.SubmissionWorker" in command:
            launches.append(command)
            return SimpleNamespace(pid=1234)
        return actual_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(ValueError, match="accept-operational-changes"):
        jobs.retry(record.job_id, config=selected.source, accept_code_change=True)
    assert not launches
    preview = jobs.retry_preview(record.job_id, config=selected.source)
    handle = jobs.retry(
        record.job_id,
        config=selected.source,
        accept_code_change=True,
        accept_operational_changes=True,
        config_sha256=preview["configuration"]["sha256"],
    )
    new = jobs.get(handle.job_id, refresh=False)
    assert len(launches) == 1
    assert new.metadata["recovery_execution_dir"] == str(failed.execution_dir)
    assert new.metadata["recovery_owner_job"] == record.job_id
    assert new.metadata["operational_recovery"] == preview["operational_recovery"]
    audit = new.metadata["recovery_request"]
    assert audit["accept_operational_changes"] is True and audit["accept_code_change"] is True
    assert audit["operational_recovery"] == preview["operational_recovery"]
    assert "--accept-operational-changes" in new.metadata["run_arguments"]
    assert "--accept-code-change" in new.metadata["run_arguments"]
    assert new.resources == preview["effective_resources"]
    with pytest.raises(ValueError, match="retained"):
        jobs.delete(record.job_id)


def test_worker_requires_guard_contract_before_handoff():
    from lambdaforge.controlplane.CommandResult import CommandResult
    from lambdaforge.controlplane.ControlPlane import ControlPlane

    with pytest.raises(ValueError, match="single-allocation-guard-v1"):
        ControlPlane._verify_recovery_binding_runtime(
            SimpleNamespace(
                run=lambda *_args, **_kwargs: CommandResult(0, "bounded-role-chain-v2")
            ),
            "python",
            operational_changes=True,
        )


def test_cli_preview_uses_native_plan_and_exposes_operational_flag(guard_job, monkeypatch, capsys):
    from lambdaforge.cli import jobs as commands
    from lambdaforge.cli.parser import build_parser

    service, record, _, root = guard_job
    selected = guarded_config(root, 8_000_000)
    monkeypatch.setattr(commands.ClusterCatalog, "load", lambda *_args: service.catalog)
    monkeypatch.setattr(commands, "JobService", lambda *_args: service)
    arguments = build_parser().parse_args(
        [
            "jobs",
            "retry",
            record.job_id,
            "--config",
            str(selected.source),
            "--accept-code-change",
            "--accept-operational-changes",
            "--dry-run",
        ]
    )
    assert commands.run_job_command(arguments) == 0
    payload = json.loads(capsys.readouterr().out)
    change = payload["recovery_plan"]["operational_recovery"]["changes"]["allocation_limit"]
    assert change["original"] == 4_000_000 and change["effective"] == 8_000_000
    worker = build_parser().parse_args(
        [
            "run",
            str(selected.source),
            "--resume-execution",
            "/owned/execution-test",
            "--accept-operational-changes",
        ]
    )
    assert worker.accept_operational_changes is True
    public = build_parser().parse_args(
        [
            "retry",
            record.job_id,
            "--accept-operational-changes",
            "--dry-run",
            "--json",
        ]
    )
    assert public.accept_operational_changes is True
    import importlib

    cli = importlib.import_module("lambdaforge.cli.CommandLineInterface")
    results = importlib.import_module("lambdaforge.work.ResultStore")

    def no_local(*_args, **_kwargs):
        raise KeyError("Fixture is an asynchronous owned Job, not a local ResultStore record")

    monkeypatch.setattr(results.ResultStore, "select", no_local)
    monkeypatch.setattr(
        cli,
        "WorkService",
        lambda *_: SimpleNamespace(show=lambda _: SimpleNamespace(primary_job_id=record.job_id)),
    )
    monkeypatch.setattr(cli, "JobService", lambda *_: service)
    public.config = selected.source
    public.accept_code_change = True
    assert cli.CommandLineInterface._work_operation(public) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["recovery_plan"]["operational_recovery"]["changes"]["allocation_limit"] == change
