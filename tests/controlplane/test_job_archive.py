"""Archive transactions through disposable native Job and loopback provider fixtures."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from lambdaforge.artifacts.transfers import TransferService
from lambdaforge.controlplane.ArchivePolicy import ArchivePolicy
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterStoragePolicy import ClusterStoragePolicy
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.StudyExportService import StudyExportService
from tests.controlplane.test_study_extension_remote import fixture, remote_fixture  # noqa: F401


def test_archive_policy_template_and_catalog_roundtrip(tmp_path):
    catalog_path = tmp_path / "lambdaforge.clusters.yaml"
    catalog_path.write_text("clusters:\n  compute:\n    python: python3\n")
    catalog = ClusterCatalog.load(catalog_path)
    policy = ArchivePolicy(str(tmp_path / "bulk/{project}/{study}/{date}/{job_id}"), mode="move")
    catalog.set_archive_policy("compute", policy, path=catalog_path)
    assert ClusterCatalog.load(catalog_path).definition("compute").storage.archive == policy
    assert yaml.safe_load(catalog_path.read_text())["clusters"]["compute"]["python"] == "python3"
    values = dict.fromkeys(
        ("project", "work", "study", "experiment", "job_id", "cluster", "date"), ""
    )
    values.update(project="../../consumer $", study="one/two", date="2026-12-17", job_id="job-1")
    assert policy.resolve(values) == str(tmp_path / "bulk/consumer/one-two/2026-12-17/job-1")
    for bad in (
        "/mnt/{work!r}/{job_id}",
        "/mnt/../{job_id}",
        "/mnt/{missing}/{job_id}",
        "relative/{job_id}",
    ):
        with pytest.raises(ValueError):
            ArchivePolicy(bad)
    catalog.set_archive_policy("compute", None, path=catalog_path)
    assert ClusterCatalog.load(catalog_path).definition("compute").storage.archive is None


def local_job(tmp_path, *, policy, state=JobState.SUCCEEDED):
    storage = ClusterStoragePolicy.from_mapping(
        {"archive": policy.to_dict()} if policy else None, workspace=str(tmp_path / "provider")
    )
    profile = ClusterProfile("local", python=sys.executable, storage=storage)
    jobs = JobService(ClusterCatalog({"local": profile}), JobStore(tmp_path / "records"))
    job = "job-abc"
    root = Path(storage.job_root) / job
    work = root / "work"
    work.mkdir(parents=True)
    (work / "payload.txt").write_text("exact result")
    (root / "stdout.log").write_text("scientific log\n")
    (root / "request.json").write_text(json.dumps({"job_id": job, "work_dir": str(work)}))
    (root / "state.json").write_text(json.dumps({"job_id": job, "state": state.value}))
    jobs.store.write(
        JobRecord(
            job,
            "local",
            "local",
            job,
            state,
            (),
            str(work),
            {},
            "2026-12-17T00:00:00+00:00",
            "2026-12-17T00:00:00+00:00",
        )
    )
    return jobs, job, root


@pytest.mark.parametrize("mode", ["copy", "move"])
def test_archive_preview_then_verified_copy_or_move(tmp_path, mode):
    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode=mode)
    jobs, job, root = local_job(tmp_path, policy=policy)
    preview = jobs.archive_job(job)
    target = Path(preview.destination_path)
    assert preview.size_bytes > 0
    assert preview.reclaimable_bytes == (preview.size_bytes if mode == "move" else 0)
    assert not target.parent.exists()
    assert jobs.archive_status(job).state == "active"

    result = jobs.archive_job(job, dry_run=False)
    assert result.error is None, result
    assert result.state == "archived" and result.verified
    assert root.exists() == (mode == "copy")
    assert result.current_path == str(target if mode == "move" else root)
    assert result.source_removed == (mode == "move")
    assert (target / "work/payload.txt").read_text() == "exact result"
    assert jobs.scientific_logs(job) == "scientific log\n"
    assert jobs.archive_job(job, dry_run=False) == result


def test_failed_transfer_preserves_source_and_manual_retry_is_safe(tmp_path, monkeypatch):
    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move", trigger="on_success")
    jobs, job, root = local_job(tmp_path, policy=policy)

    def interrupted(*args, **kwargs):
        raise RuntimeError("transport interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(TransferService, "copy_owned_path", interrupted)
        assert jobs.get(job).state is JobState.SUCCEEDED
    status = jobs.archive_status(job)
    assert status.state == "failed" and not status.verified
    assert status.error == "transport interrupted"
    assert (root / "work/payload.txt").read_text() == "exact result"
    jobs.get(job)
    assert jobs.archive_status(job) == status
    result = jobs.archive_job(job, dry_run=False)
    assert result.state == "archived", result.error


def test_interrupted_release_resumes_from_durable_verified_location(tmp_path, monkeypatch):
    from lambdaforge.controlplane.JobArchiveService import JobArchiveService

    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move", trigger="on_success")
    jobs, job, origin = local_job(tmp_path, policy=policy)
    release = JobArchiveService._release

    def stop_after_publication(service, record, *, apply, digest=None):
        if apply:
            raise KeyboardInterrupt
        return release(service, record, apply=apply, digest=digest)

    with monkeypatch.context() as patch:
        patch.setattr(JobArchiveService, "_release", stop_after_publication)
        assert not jobs.get(job, archive_on_success=False).metadata.get("archive")
        with pytest.raises(KeyboardInterrupt):
            jobs.get(job)
    pending = jobs.archive_status(job)
    assert pending.verified and pending.state == "active" and origin.exists()
    assert jobs.scientific_logs(job) == "scientific log\n"

    from lambdaforge.agents import AgentServices

    (tmp_path / "pyproject.toml").write_text('[tool.lambdaforge]\nproject_id="archive"\n')
    reader = AgentServices(tmp_path)
    monkeypatch.setattr(reader, "_job_service", lambda: jobs)
    reader.knowledge.initialize()
    note = reader.knowledge.create("finding", "Receipt", evidence_refs=[{"kind": "job", "id": job}])
    note_id = note["metadata"]["id"]
    before = reader.knowledge_verify_references(note_id).data["references"][0]
    assert before["status"] == "registered" and before["archive_state"] == "active"
    jobs.get(job)
    assert not origin.exists() and jobs.archive_status(job).state == "archived"
    after = reader.knowledge_verify_references(note_id).data["references"][0]
    assert after["status"] == "archived" and not after["bytes_verified"]


def test_changed_source_is_never_released(tmp_path, monkeypatch):
    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move")
    jobs, job, root = local_job(tmp_path, policy=policy)
    native = TransferService.copy_owned_path

    def change_after_copy(service, **kwargs):
        native(service, **kwargs)
        (root / "work/payload.txt").write_text("changed after copy")

    monkeypatch.setattr(TransferService, "copy_owned_path", change_after_copy)
    status = jobs.archive_job(job, dry_run=False)
    assert status.state == "failed" and status.verified and not status.source_removed
    assert "Source changed" in status.error
    assert (root / "work/payload.txt").read_text() == "changed after copy"


def test_archive_rejects_an_existing_tree_missing_an_empty_directory(tmp_path):
    import shutil

    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move")
    jobs, job, origin = local_job(tmp_path, policy=policy)
    (origin / "work/empty").mkdir()
    shutil.copytree(origin, tmp_path / "bulk" / job, ignore=shutil.ignore_patterns("empty"))
    result = jobs.archive_job(job, dry_run=False)
    assert result.state == "failed" and not result.verified
    assert "conflicting content" in result.error
    assert (origin / "work/empty").is_dir()


def test_old_and_unsuccessful_jobs_keep_provider_behavior(tmp_path):
    jobs, job, root = local_job(tmp_path, policy=None, state=JobState.FAILED)
    assert jobs.archive_status(job).state == "active"
    assert jobs.scientific_logs(job) == "scientific log\n"
    with pytest.raises(ValueError, match="No storage.archive"):
        jobs.archive_job(job)
    jobs.catalog.set_archive_policy(
        "local",
        ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move", trigger="on_success"),
        path=tmp_path / "lambdaforge.clusters.yaml",
    )
    assert jobs.get(job).state is JobState.FAILED
    assert root.exists() and jobs.archive_status(job).state == "active"
    with pytest.raises(ValueError, match="completed"):
        jobs.archive_job(job)


@pytest.mark.parametrize("separate", [False, True])
def test_archived_native_study_reads_download_exports_and_extends(
    project,
    monkeypatch,
    capsys,
    separate,
):
    from importlib import import_module

    from lambdaforge.cli.CommandLineInterface import CommandLineInterface
    from lambdaforge.work.ResultStore import ResultStore

    service, job, prefix, work = remote_fixture(project, monkeypatch, staged=True)
    jobs = service.jobs
    origin = jobs.store.get(job)
    result = jobs.scientific_result(job)["result"]
    jobs.store.write(origin.with_updates(scheduler_id=job))
    root = work.parent
    (root / "request.json").write_text(json.dumps({"job_id": job, "work_dir": str(work)}))
    (root / "state.json").write_text(json.dumps({"job_id": job, "state": "succeeded"}))
    study = root / "study"
    study.mkdir()
    run = result["runs"][0]
    key = "trial-00001-seed-11"
    (study / "summary.json").write_text(
        json.dumps(
            {
                "study_telemetry_version": 1,
                "candidates": [{"trial": 1, "runs": [{**run, "key": key, "state": "succeeded"}]}],
            }
        )
    )
    project["raw"]["sweep"]["space"]["strength"].append(0.2)
    project["path"].write_text(yaml.safe_dump(project["raw"]))
    destination = "vault" if separate else None
    profiles = {"loopback": jobs.catalog.definition("loopback")}
    if separate:
        monkeypatch.setattr(TransferService, "_configured_route", lambda *args: (None, "loopback"))
        profiles["vault"] = ClusterProfile(
            "vault",
            transport="ssh",
            host="vault.invalid",
            workspace=str(project["root"] / "vault-workspace"),
            python=str(prefix / "bin/python"),
        )
    catalog = ClusterCatalog(profiles, project=jobs.store.project)
    jobs.catalog = service.catalog = catalog
    jobs.configure_archive(
        "loopback",
        ArchivePolicy(
            str(project["root"] / "bulk/{job_id}"),
            destination_cluster=destination,
            mode="move",
            allow_relay=separate,
        ),
    )
    before = service.preview(job, project["path"])
    status = jobs.archive_work(job, dry_run=False)
    assert status.state == "archived", status.error
    assert status.current_cluster == (destination or "loopback") and not root.exists()
    assert jobs.scientific_result(job)["result"] == result
    assert jobs.study(job)["study_telemetry_version"] == 1
    assert jobs.study_run(job, key)["artifacts"][0]["path"].startswith(status.current_path)
    output = jobs.work_result_view(job, view="outputs", run_id=run["run_id"])
    assert output["artifacts"][0]["location"].startswith(status.current_path)
    cli = import_module("lambdaforge.cli.CommandLineInterface")
    monkeypatch.setattr(cli, "JobService", lambda catalog: jobs)
    capsys.readouterr()
    assert (
        CommandLineInterface.main(
            ["results", "show", job, "--view", "outputs", "--run", run["run_id"], "--json"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["artifacts"] == output["artifacts"]
    copied = jobs.download_job_artifact(
        job,
        "toy",
        project["root"] / "download.json",
        run_id=run["run_id"],
    )
    assert json.loads(copied.read_text())["score"] == run["metrics"]["score"]
    after = service.preview(job, project["path"])
    assert after["plan_hash"] == before["plan_hash"], [k for k in after if after[k] != before[k]]
    assert after["comparison"]["counts"] == {"reused": 4, "new": 2, "total": 6}
    export = StudyExportService(catalog, jobs=jobs, factory=jobs.factory).export(
        job, project["root"] / "export"
    )
    assert export["execution_id"] == result["execution_id"]
    offline = ResultStore(project["root"] / "offline-runs")
    imported = offline.import_export(
        export["path"], product_root=project["root"] / "offline-products", apply=True
    )
    assert imported["execution_id"] == result["execution_id"]
    assert (
        offline.view(imported["execution_id"], view="outputs", run_id=run["run_id"])["artifacts"][
            0
        ]["availability"]
        == "retained"
    )


def test_apply_checks_exact_reviewed_plan_under_lock(tmp_path):
    policy = ArchivePolicy(str(tmp_path / "bulk/{job_id}"), mode="move")
    jobs, job, origin = local_job(tmp_path, policy=policy)
    preview = jobs.archive_job(job)
    (origin / "work/payload.txt").write_text("different size after review")
    with pytest.raises(ValueError, match="plan changed"):
        jobs.archive_job(job, dry_run=False, plan_hash=preview.plan_hash)
    assert origin.is_dir()
    current = jobs.archive_job(job)
    assert jobs.archive_job(job, dry_run=False, plan_hash=current.plan_hash).verified
    assert jobs.archive_job(job, dry_run=False, plan_hash=current.plan_hash).state == "archived"
