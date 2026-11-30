"""Native historical dependencies use finalized provider evidence in place."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from lambdaforge import Work
from lambdaforge.cli.CommandLineInterface import CommandLineInterface
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlane import ControlPlane
from lambdaforge.controlplane.ExecutionBundleBuilder import ExecutionBundleBuilder
from lambdaforge.controlplane.jobs import JobRecord, JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner
from lambdaforge.controlplane.StorageOperations import StorageOperations
from lambdaforge.controlplane.SubmissionService import SubmissionService
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work import ResultInput, ResultStore, WorkConfig, WorkRunner
from lambdaforge.work.ResultInput import RESULT_LOCATIONS, resolve_result_input

MODULE = "tests.controlplane.test_native_result_dependencies"


class Producer(Work):
    def run(self, offset: int = 0):
        self.outputs.file("sample", filename="value.txt").write_text(str(self.seed + offset))
        self.outputs.file("other", filename="never-used.txt").write_text("unused")


class Consumer(Work):
    def run(self, reference: ResultInput, variant: int):
        if os.environ.get("LF_TEST_FAIL_VARIANT") == "1" and self.seed == 3 and variant == 2:
            raise RuntimeError("synthetic consumer failure")
        run = reference.select_run(seed=self.seed)
        with reference.open_artifact("sample", run_id=run["run_id"]) as stream:
            assert not stream.writable()
            return {"observed": int(stream.read()), "variant": variant}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / "controller"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="fixture"\nversion="1"\n')
    project = ProjectContext.discover(root)
    hosts = {
        name: ClusterProfile(name, workspace=str(tmp_path / name), python=sys.executable)
        for name in ("host", "other")
    }
    catalog = ClusterCatalog({"local": ClusterProfile("local"), **hosts})
    store = JobStore(tmp_path / "controller-jobs", project=project)
    jobs = JobService(catalog, store)
    monkeypatch.setattr(ClusterCatalog, "load", lambda *args, **kwargs: catalog)

    def produce(index, offset=0):
        job_id = f"job-producer-{index}"
        path = Path(hosts["host"].storage.job_root) / job_id
        work = path / "work"
        work.mkdir(parents=True)
        recipe = work / "producer.yaml"
        config = WorkConfig.from_mapping(
            {
                "name": "reference",
                "run": f"{MODULE}.Producer",
                "with": {"offset": offset},
                "seeds": [2, 3, 5, 7],
                "resources": {"cpu": 1},
            },
            source=recipe,
        )
        with monkeypatch.context() as context:
            context.setenv("LAMBDAFORGE_JOB_ID", job_id)
            context.setenv("LAMBDAFORGE_JOB_RESULT_PATH", str(path / "result.json"))
            outcome = WorkRunner().run(config)
        assert outcome.status == "succeeded"
        now = datetime.now(timezone.utc).isoformat()
        store.write(
            JobRecord(
                job_id,
                "host",
                "local",
                job_id,
                JobState.SUCCEEDED,
                (sys.executable,),
                str(work),
                {},
                now,
                now,
                config_path=str(recipe),
                metadata={"name": "reference", "source_config_path": str(root / "producer.yaml")},
                job_type="work",
            )
        )
        return outcome, path

    source = root / "consumer.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "name": "consumer",
                "run": f"{MODULE}.Consumer",
                "with": {
                    "reference": {"result": {"execution": "reference", "artifacts": ["sample"]}}
                },
                "sweep": {"space": {"variant": {"values": [1, 2]}}},
                "seeds": [2, 3, 5, 7],
                "resources": {"cpu": 1},
            }
        )
    )
    return source, jobs, produce


def test_same_host_plans_and_executes_four_seeds_twice_without_copy(setup, tmp_path, monkeypatch):
    source, jobs, produce = setup
    producer, _ = produce(1)
    original_get = jobs.factory.transport

    class NoCopies(LocalTransport):
        def put(self, *args, **kwargs):
            pytest.fail("dry-run tried to transfer bytes")

    jobs.factory.transport = lambda profile: NoCopies()
    plane = ControlPlane(
        jobs.catalog, jobs, ExecutionBundleBuilder(tmp_path / "bundles"), jobs.factory
    )
    _, bundle = plane.submit(source, cluster="host", dry_run=True)
    assert bundle.result_plan[0]["placement"] == "reuse"
    assert len(bundle.result_plan[0]["artifacts"]) == 4
    assert not (source.parent / ".lambdaforge/runs").exists()
    assert all(not path.name.endswith((".txt", ".zip")) for path in bundle.directory.rglob("*"))
    assert all(item["name"] == "sample" for item in bundle.result_plan[0]["artifacts"])
    pin = bundle.result_inputs[0]
    assert pin["execution"] == producer.execution_id and "evidence_id" in pin
    jobs.factory.transport = original_get
    row = bundle.result_plan[0]
    monkeypatch.setenv(RESULT_LOCATIONS, json.dumps({row["evidence_id"]: row["directory"]}))
    monkeypatch.setenv("LAMBDAFORGE_EXECUTION_MODE", "worker")
    config = WorkConfig.from_yaml(bundle.config_path)
    execution = WorkRunner(execution_root=tmp_path / "consumer-runs").run(config)
    assert execution.status == "succeeded"
    assert len(execution.runs) == 8
    assert {(run.seed, run.primary_result["variant"]) for run in execution.runs} == {
        (seed, variant) for seed in (2, 3, 5, 7) for variant in (1, 2)
    }
    assert all(run.seed == run.primary_result["observed"] for run in execution.runs)
    assert {item.content_id for run in execution.runs for item in run.inputs} == {
        pin["evidence_id"]
    }
    result, _ = resolve_result_input(pin, source.parent)
    assert len(result.runs) == 4
    with pytest.raises(KeyError, match="no persisted"):
        result.select_run(seed=4)
    with pytest.raises(ValueError, match="positive integer"):
        result.select_run(seed=2, attempt=0)
    with pytest.raises(ValueError, match="multiple"):
        result.select_run()
    duplicates = replace(
        result,
        metadata={
            **result.metadata,
            "runs": [*result.runs, {**result.runs[0], "run_id": "run-another-with-the-same-seed"}],
        },
    )
    with pytest.raises(ValueError, match="multiple"):
        duplicates.select_run(seed=result.runs[0]["seed"])
    with pytest.raises(KeyError, match="not declared"):
        result.open_artifact("other", run_id=result.runs[0]["run_id"])
    path = result.artifact("sample", run_id=result.runs[0]["run_id"])
    path.write_text("changed")
    with pytest.raises(ValueError, match="content differs"):
        result.open_artifact("sample", run_id=result.runs[0]["run_id"])


def test_cli_preview_ambiguity_and_frozen_alias(setup, monkeypatch, capsys):
    cli_module = importlib.import_module("lambdaforge.cli.CommandLineInterface")

    source, jobs, produce = setup
    first, _ = produce(1)
    monkeypatch.setattr(cli_module, "JobService", lambda *_: jobs)
    assert CommandLineInterface.main(["validate", str(source), "--on", "host", "--json"]) == 0
    dependency = json.loads(capsys.readouterr().out)["result_inputs"][0]
    assert dependency["execution"] == first.execution_id
    assert dependency["placement"] == "reuse"
    assert CommandLineInterface.main(["explain", str(source), "--on", "host", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result_inputs"] == [dependency]
    with ResultDependencyPlanner(jobs, "host").activate() as before:
        WorkConfig.from_yaml(source)
    second, _ = produce(2, offset=1)
    assert second.execution_id != first.execution_id
    assert CommandLineInterface.main(["validate", str(source), "--on", "host", "--json"]) == 2
    errors = " ".join(json.loads(capsys.readouterr().out)["errors"])
    assert first.execution_id in errors and second.execution_id in errors
    assert "succeeded" in errors and "host" in errors and "202" in errors
    with ResultDependencyPlanner(jobs, "host", frozen=before.snapshot).activate() as retry:
        WorkConfig.from_yaml(source)
    assert retry.report[0]["execution"] == first.execution_id


def _submit(source, jobs, monkeypatch, capsys):
    module = importlib.import_module("lambdaforge.cli.CommandLineInterface")
    monkeypatch.setattr(
        module, "SubmissionService", lambda *args: SubmissionService(jobs.catalog, jobs)
    )
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    assert CommandLineInterface.main(["run", str(source), "--on", "host", "--json"]) == 0
    return json.loads(capsys.readouterr().out)["job_id"]


def _await_terminal(jobs, job_id):
    until = time.monotonic() + 45
    observed = jobs.get(job_id, refresh=True)
    while not observed.state.terminal and time.monotonic() < until:
        time.sleep(0.1)
        observed = jobs.get(job_id, refresh=True)
    return observed


def test_one_cli_run_launches_native_worker(setup, monkeypatch, capsys):
    source, jobs, produce = setup
    producer, owner = produce(1)
    # A closed Console may leave a stale cached provider observation.
    jobs.store.write(jobs.store.get(owner.name).with_updates(state=JobState.RUNNING))
    observed = _await_terminal(jobs, _submit(source, jobs, monkeypatch, capsys))
    log = Path(observed.work_dir).parent / "stderr.log"
    assert observed.state == JobState.SUCCEEDED, log.read_text() if log.is_file() else observed
    record = json.loads((Path(observed.work_dir).parent / "result.json").read_text())
    assert len(record["runs"]) == 8
    assert all(row["seed"] == row["result"]["observed"] for row in record["runs"])
    pins = observed.metadata["result_dependency_pins"]
    assert {row["execution"] for row in pins.values()} == {producer.execution_id}
    assert all(row["placement"] == "reuse" for row in pins.values())


def test_completed_consumer_keeps_exact_producer_until_failed_run_is_recovered(
    setup, monkeypatch, capsys
):
    source, jobs, produce = setup
    producer, owner = produce(1)
    monkeypatch.setenv("LF_TEST_FAIL_VARIANT", "1")
    failed = _await_terminal(jobs, _submit(source, jobs, monkeypatch, capsys))
    monkeypatch.delenv("LF_TEST_FAIL_VARIANT")
    assert failed.state == JobState.FAILED
    assert jobs.result_dependents(owner.name) == (failed.job_id,)
    _, _ = produce(2, offset=50)
    retry = jobs.retry(failed.job_id, dry_run=True)
    assert retry.recovery_plan and retry.recovery_plan["resumable"]
    resumed = _await_terminal(jobs, jobs.retry(failed.job_id).job_id)
    log = Path(resumed.work_dir).parent / "stderr.log"
    assert resumed.state == JobState.SUCCEEDED, log.read_text() if log.is_file() else resumed
    pins = resumed.metadata["result_dependency_pins"]
    assert {row["execution"] for row in pins.values()} == {producer.execution_id}
    outcome = json.loads((Path(resumed.work_dir).parent / "result.json").read_text())
    assert all(row["seed"] == row["result"]["observed"] for row in outcome["runs"])
    assert sorted(row["attempt_number"] for row in outcome["runs"]) == [1] * 7 + [2]


def test_missing_artifact_blocks_plan_and_cross_host_is_classified(setup):
    source, jobs, produce = setup
    producer, _ = produce(1)
    with ResultDependencyPlanner(jobs, "other").activate() as planner:
        WorkConfig.from_yaml(source)
    assert planner.report[0]["placement"] == "requires-transfer"
    artifact = producer.runs[0].artifacts[0]
    path = producer.runs[0].run_dir / artifact.path
    if os.geteuid() != 0:
        path.chmod(0)
        with pytest.raises(ValueError, match="Cannot read registered artifact"):
            with ResultDependencyPlanner(jobs, "host").activate():
                WorkConfig.from_yaml(source)
        path.chmod(0o600)
    path.write_text("tampered-length")
    with pytest.raises(ValueError, match="size differs"):
        with ResultDependencyPlanner(jobs, "host").activate():
            WorkConfig.from_yaml(source)
    path.unlink()
    with pytest.raises(ValueError, match="missing from its Attempt"):
        with ResultDependencyPlanner(jobs, "host").activate():
            WorkConfig.from_yaml(source)


def test_host_retention_reads_provider_requests(setup):
    source, jobs, produce = setup
    _, owner = produce(1)
    with ResultDependencyPlanner(jobs, "host").activate() as planner:
        WorkConfig.from_yaml(source)
    selected = planner.report[0]
    root = owner.parent
    request = root / "job-consumer" / "request.json"
    request.parent.mkdir()
    request.write_text(
        json.dumps(
            {
                "command": [
                    "env",
                    f"{RESULT_LOCATIONS}="
                    + json.dumps({selected["evidence_id"]: selected["directory"]}),
                ]
            }
        )
    )
    assert StorageOperations.result_source_jobs(root) == {owner.name}
    request.with_name("state.json").write_text('{"state":"succeeded"}')
    assert StorageOperations.result_source_jobs(root) == set()


def test_existing_exact_placement_is_not_ambiguous_and_survives_detachment(setup, tmp_path):
    source, jobs, produce = setup
    producer, _ = produce(1)
    origin = ResultStore(producer.execution_dir.parent.parent)
    package = origin.export(producer.execution_id, tmp_path / "exports")["path"]
    other = jobs.catalog.get("other")
    destination = Path(other.storage.state_root) / "results"
    ResultStore(source.parent / ".lambdaforge/runs").import_export(package, apply=True)
    ResultStore(destination).import_export(package, apply=True)

    with ResultDependencyPlanner(jobs, "host").activate() as same_site:
        WorkConfig.from_yaml(source)
    assert same_site.report[0]["placement"] == "reuse"
    with ResultDependencyPlanner(jobs, "other").activate() as reviewed:
        WorkConfig.from_yaml(source)
    assert reviewed.report[0]["placement"] == "reuse-materialized"
    assert reviewed.report[0]["execution"] == producer.execution_id

    detached = JobService(ClusterCatalog({"other": other}), jobs.store)
    with ResultDependencyPlanner(detached, "other", frozen=reviewed.snapshot).activate() as pinned:
        WorkConfig.from_yaml(source)
    assert pinned.report == reviewed.report
