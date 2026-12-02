"""Native publication is usable immediately from the controller, without adoption."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from lambdaforge.cli.CommandLineInterface import CommandLineInterface
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterStoragePolicy import ClusterStoragePolicy
from lambdaforge.controlplane.ControlPlane import ControlPlane
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.ExecutionBundleBuilder import ExecutionBundleBuilder
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.SubmissionService import SubmissionService
from lambdaforge.data.DatasetPublisher import DatasetPublisher
from lambdaforge.data.DatasetRegistry import DatasetRegistry
from lambdaforge.data.DatasetService import DatasetService
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work.config import WorkConfig
from lambdaforge.work.runner import WorkRunner
from lambdaforge.work import WorkConfig, WorkRunner
from lambdaforge.work.dataset_inputs import SNAPSHOT_VARIABLE


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.delenv("LAMBDAFORGE_DATASET_REGISTRY", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname="project"\nversion="1"\n')
    context = ProjectContext.discover(project)
    profiles = {"local": ClusterProfile("local")}
    for name in ("producer", "other"):
        workspace = tmp_path / name
        profiles[name] = ClusterProfile(
            name,
            transport="ssh",
            host="fixture.invalid",
            python=sys.executable,
            workspace=str(workspace),
            storage=ClusterStoragePolicy.from_mapping(
                {"dataset_root": str(workspace / "datasets")}, workspace=str(workspace)
            ),
        )
    catalog = ClusterCatalog(profiles, project=context)
    profile = catalog.get("producer")
    registry = DatasetRegistry(Path(profile.storage.state_root) / "datasets.json")
    with monkeypatch.context() as worker:
        worker.setenv("LAMBDAFORGE_CLUSTER", profile.name)
        worker.setenv("LAMBDAFORGE_DATASET_REGISTRY", str(registry.path))
        worker.setenv("LAMBDAFORGE_DATASET_ROOT", profile.storage.dataset_root)
        config = WorkConfig.from_mapping(
            {"run": "tests.work_cases.PublishDataset"}, source=project / "build.yaml"
        )
        assert WorkRunner(execution_root=tmp_path / "runs").run(config).status == "succeeded"
    record = registry.get("test-work-dataset@1")
    controller_registry = DatasetRegistry(DatasetRegistry.project_path(project))
    assert not controller_registry.path.exists()
    source = project / "consume.yaml"
    source.write_text(
        'run: tests.work_cases.InputWork\nwith: {source: {dataset: "test-work-dataset@1"}}\n'
    )
    monkeypatch.setattr(ClusterCatalog, "load", lambda *args, **kwargs: catalog)
    transport = LocalTransport()
    monkeypatch.setattr(ControlPlaneFactory, "transport", lambda *_: transport)
    return source, catalog, registry, record, controller_registry


def test_cli_and_console_resolve_a_published_dataset_without_reconcile(published, capsys):
    source, catalog, _, record, controller_registry = published
    assert CommandLineInterface.main(["validate", str(source), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    assert CommandLineInterface.main(["validate", str(source), "--on", "producer"]) == 0
    assert CommandLineInterface.main(["explain", str(source), "--on", "producer"]) == 0
    datasets = DatasetService(clusters=catalog)
    lookup_producer = datasets.work_input_lookup(source, cluster="producer")
    plan_producer = WorkRunner().plan(
        WorkConfig.from_yaml(source, dataset_lookup=lookup_producer),
        dataset_lookup=lookup_producer,
    )
    assert plan_producer.name == "consume"
    with pytest.raises(Exception) as missing_exc:
        WorkConfig.from_yaml(
            source, dataset_lookup=datasets.work_input_lookup(source, cluster="other")
        )
    assert record.key in str(missing_exc.value) and "replicate" in str(missing_exc.value)
    assert not controller_registry.path.exists()


def test_enqueue_and_prepare_pin_remote_identity_without_copying_data(
    published, tmp_path, monkeypatch
):
    source, catalog, registry, record, controller_registry = published
    jobs = JobService(catalog, JobStore(tmp_path / "jobs", project=catalog.project))
    service = SubmissionService(catalog, jobs)
    pins = {record.key: record.dataset_id}
    with monkeypatch.context() as detached:
        module = importlib.import_module("lambdaforge.controlplane.SubmissionService")
        detached.setattr(module.subprocess, "Popen", _ignore_controller_process(module))
        handle = service.enqueue(source, cluster="producer")
    assert jobs.get(handle.job_id, refresh=False).metadata["dataset_input_ids"] == pins
    plane = ControlPlane(catalog, jobs=jobs, bundles=ExecutionBundleBuilder(tmp_path / "cache"))
    with patch.object(jobs, "submit", wraps=jobs.submit) as submit:
        _, bundle = plane.submit(source, cluster="producer", dry_run=True)
    command = submit.call_args.args[0]
    assert bundle.dataset_input_ids == pins
    assert json.loads(bundle.manifest_path.read_text())["dataset_input_ids"] == pins
    assert str(Path(record.placements[0].root)) not in bundle.config_path.read_text()
    assert f"{SNAPSHOT_VARIABLE}={json.dumps(pins)}" in command
    assert not controller_registry.path.exists()
    monkeypatch.setenv("LAMBDAFORGE_DATASET_REGISTRY", str(registry.path))
    monkeypatch.setenv("LAMBDAFORGE_CLUSTER", "producer")
    monkeypatch.setenv(SNAPSHOT_VARIABLE, json.dumps(pins))
    worker_config = WorkConfig.from_yaml(bundle.config_path)
    worker = WorkRunner(execution_root=tmp_path / "consumer-runs").run(worker_config)
    assert worker.status == "succeeded"
    assert worker.runs[0].primary_result == record.placements[0].root
    monkeypatch.setenv(SNAPSHOT_VARIABLE, json.dumps({record.key: "sha256:" + "0" * 64}))
    with pytest.raises(ValueError, match="exact content reviewed for submission"):
        WorkConfig.from_yaml(bundle.config_path)
    monkeypatch.setenv(SNAPSHOT_VARIABLE, json.dumps(pins))
    manifest = Path(record.placements[0].root) / "dataset-artifact.json"
    manifest.rename(manifest.with_suffix(".unmounted.json"))
    with pytest.raises(ValueError, match="no longer has a matching published manifest"):
        WorkConfig.from_yaml(bundle.config_path)


def _ignore_controller_process(module):
    real = module.subprocess.Popen

    def launch(args, *options, **kwargs):
        if isinstance(args, tuple | list) and "lambdaforge.controlplane.SubmissionWorker" in args:
            return None
        return real(args, *options, **kwargs)

    return launch


def test_explicit_target_does_not_adopt_a_conflicting_publication(published, tmp_path):
    source, catalog, _, record, controller_registry = published
    original = tmp_path / "local.txt"
    original.write_text("different content")
    local = DatasetPublisher(controller_registry).publish_members(
        record.name,
        record.version,
        [{"id": "a", "assets": {"file": original.name}}],
        source_root=tmp_path,
        publication_root=tmp_path / "local-datasets",
        cluster="local",
        build_provenance={"work": "local-test"},
    )
    lookup = DatasetService.work_input_lookup(source, clusters=catalog, cluster="producer")
    with pytest.raises(ValueError, match="different immutable identities"):
        WorkConfig.from_yaml(source, dataset_lookup=lookup)
    assert controller_registry.get(record.key).dataset_id == local.dataset_id
