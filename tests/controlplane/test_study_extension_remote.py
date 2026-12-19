"""Loopback provider acceptance: real native metadata reads and retained-interpreter guard."""

import hashlib
import json
import os
import site
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.jobs import JobState
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.JobStore import JobStore
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.StudyExtensionDispatch import prepared_entrypoint, retained_profile
from lambdaforge.controlplane.StudyExtensionService import StudyExtensionService
from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work.extension_runtime import check_worker_runtime, runtime_contract
from lambdaforge.work.ResultStore import ResultStore
from tests.controlplane.test_study_extension_apply import capture_preparation


@pytest.fixture(name="project")
def fixture(tmp_path, monkeypatch):
    from tests.controlplane.test_study_extension_preview import project

    value = project.__wrapped__(tmp_path, monkeypatch)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".lambdaforge/fixture-state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".lambdaforge/fixture-config"))
    monkeypatch.delenv("LAMBDAFORGE_CLUSTERS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # Small CPU-only, disposable scientific fixture. No SSH, GPUs or dependency install.
    value["raw"]["seeds"] = [11, 23]
    value["raw"]["sweep"]["space"]["strength"] = [0.0, 0.1]
    value["path"].write_text(yaml.safe_dump(value["raw"]))
    return value


def remote_fixture(project, monkeypatch, *, dataset=False, staged=False):
    context = ProjectContext.discover(project["root"])
    remote = ClusterProfile(
        "loopback",
        transport="ssh",
        host="not-a-real-cluster.invalid",
        workspace=str(project["root"] / "provider"),
        environment="managed",
    )
    catalog = ClusterCatalog({"loopback": remote}, project=context)
    profile = catalog.get("loopback")
    dataset_env = {}
    if dataset:
        from lambdaforge.data.DatasetPublisher import DatasetPublisher
        from lambdaforge.data.DatasetRegistry import DatasetRegistry

        assert profile.storage is not None
        registry = DatasetRegistry(Path(profile.storage.state_root) / "datasets.json")
        asset = project["root"] / "numbers.txt"
        asset.write_text("1 2 3\n")
        record = DatasetPublisher(registry).publish_members(
            "fixture", "1", [{"id": "sample", "assets": {"value": asset.name}}],
            source_root=asset.parent, publication_root=Path(profile.workspace) / "datasets",
            cluster=profile.name, build_provenance={"work": "fixture"},
        )
        project["raw"]["with"] = {"source": {"dataset": record.key}}
        project["path"].write_text(yaml.safe_dump(project["raw"]))
        dataset_env = {"LAMBDAFORGE_DATASET_REGISTRY": str(registry.path)}
    environment_id = "env-" + "a" * 24
    prefix = Path(profile.storage.environment_root) / environment_id
    venv.EnvBuilder(with_pip=False, symlinks=True).create(prefix)
    marker = prefix / ".lambdaforge-environment.json"
    marker.write_text(json.dumps({"environment_id": environment_id, "packages": ["fixture.whl"]}))
    # Reuse already installed test dependencies via PYTHONPATH; install nothing.
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [
                str(project["root"] / "src"),
                str(Path(__file__).resolve().parents[2] / "src"),
                *site.getsitepackages(),
            ]
        ),
    )

    class Loopback(ControlPlaneFactory):
        def transport(self, profile):
            return LocalTransport()

    jobs = JobService(
        catalog,
        factory=Loopback(),
        store=JobStore(project["root"] / ".lambdaforge/controller/jobs", project=context),
    )
    svc = StudyExtensionService(
        project=context,
        catalog=catalog,
        jobs=jobs,
        results=ResultStore(project["root"] / ".lambdaforge/runs"),
    )
    handle = jobs.reserve(
        cluster="loopback",
        resources=ResourceRequest(cpu_cores=1),
        config_path=project["path"],
        metadata={"environment_id": environment_id},
    )
    work = Path(profile.storage.run_root) / handle.job_id / "work"
    work.mkdir(parents=True)
    fixture_project = project
    if staged:
        source = work / "config.yaml"
        source.write_bytes(project["path"].read_bytes())
        fixture_project = {**project, "path": source}
    result = run_native_fixture(fixture_project, prefix, work, handle.job_id, env=dataset_env)
    assert result.returncode == 0, result.stderr
    record = jobs.get(handle.job_id, refresh=False)
    pointer = json.loads((work.parent / "result.json").read_text())
    jobs.store.write(
        record.with_updates(
            state=JobState(pointer["status"]),
            work_dir=str(work),
            command=(str(prefix / "bin/python"), "-m", "lambdaforge", "run", str(project["path"])),
            metadata={
                **record.metadata,
                "provider_storage": profile.storage.to_dict(),
                "source_config_path": str(project["path"]),
                "scientific_identity": pointer["scientific_fingerprint"],
            },
        )
    )
    return svc, handle.job_id, prefix, work


def run_native_fixture(project, prefix, work, job_id, *, env=None, resume=None):
    variables = {
        **(env or {}),
        "LAMBDAFORGE_JOB_ID": job_id,
        "LAMBDAFORGE_CLUSTER": "loopback",
        "LAMBDAFORGE_RUN_ROOT": str(work / ".lambdaforge/runs"),
        "LAMBDAFORGE_JOB_RESULT_PATH": str(work.parent / "result.json"),
    }
    script = (
        "from lambdaforge.work import WorkConfig,WorkRunner\n"
        "import lambdaforge.work.runner as runner\n"
        "def inline(prepared,*,results,on_result=None,**kwargs):\n"
        " for item in prepared:\n"
        "  result=runner._execute_run(item); results.append(result)\n"
        "runner._execute_cpu_isolated_runs=inline\n"
        "import sys\n"
        "resume={'resume_execution':sys.argv[2], 'accept_code_change':True} "
        "if len(sys.argv)>2 else {}\n"
        "WorkRunner().run(WorkConfig.from_yaml(sys.argv[1]), **resume)\n"
    )
    return LocalTransport().run(
        (
            "env",
            *(f"{key}={value}" for key, value in variables.items()),
            str(prefix / "bin/python"),
            "-c",
            script,
            str(project["path"]),
            *([str(resume)] if resume is not None else []),
        ),
        timeout=90,
    )


def test_remote_extension_pins_the_target_dataset_without_requiring_local_registration(
    project, monkeypatch
):
    svc, job_id, _, _ = remote_fixture(project, monkeypatch, dataset=True)
    project["raw"]["sweep"]["space"]["strength"].append(0.2)
    project["path"].write_text(yaml.safe_dump(project["raw"]))
    plan = svc.preview(job_id, project["path"])
    pinned = plan["fixed_input_identities"]["source"]
    assert pinned["dataset"] == "fixture@1" and pinned["content_id"].startswith("sha256:")
    assert plan["delta_contract"]["parameters"]["source"] == pinned
    assert plan["comparison"]["counts"] == {"reused": 4, "new": 2, "total": 6}


@pytest.mark.parametrize("origin_state", [JobState.CANCELLED, JobState.FAILED])
def test_extension_evidence_follows_successful_retry_without_original_job_result(
    project, monkeypatch, origin_state
):
    svc, owner_id, _, work = remote_fixture(project, monkeypatch)
    owner = svc.jobs.get(owner_id, refresh=False)
    svc.jobs.store.write(owner.with_updates(state=origin_state))
    owner_pointer = work.parent / "result.json"
    result = json.loads(owner_pointer.read_text())
    retry = svc.jobs.reserve(
        cluster=owner.cluster, resources=ResourceRequest(cpu_cores=1),
        config_path=project["path"], retry_of=owner_id,
        metadata={
            **owner.metadata,
            "recovery_owner_job": owner_id,
            "recovery_dependencies": [owner_id],
            "recovery_execution_dir": result["execution_dir"],
        },
    )
    retry_work = work.parent.parent / retry.job_id / "work"
    retry_work.mkdir(parents=True)
    retry_pointer = retry_work.parent / "result.json"
    owner_pointer.rename(retry_pointer)
    record = svc.jobs.get(retry.job_id, refresh=False)
    record = record.with_updates(
        state=JobState.SUCCEEDED, work_dir=str(retry_work), command=owner.command,
    )
    svc.jobs.store.write(record)

    snapshot = svc.jobs.extension_evidence(retry.job_id)
    assert snapshot["manifest"]["job_id"] == owner_id
    assert snapshot["execution_dir"] == result["execution_dir"]
    assert len(snapshot["evidence"]) == 4 and not owner_pointer.exists()
    project["raw"]["sweep"]["space"]["strength"].append(0.2)
    project["path"].write_text(yaml.safe_dump(project["raw"]))
    plan = svc.preview(retry.job_id, project["path"])
    assert plan["origin_job_id"] == retry.job_id
    assert plan["origin_execution_job_id"] == owner_id
    assert plan["comparison"]["counts"] == {"reused": 4, "new": 2, "total": 6}

    # A present contradictory pointer must not silently fall back to another source.
    retry_pointer.write_text(json.dumps({**result, "execution_dir": str(retry_work / "fake")}))
    with pytest.raises(ValueError, match="does not attest|escaped"):
        svc.jobs.extension_evidence(retry.job_id)
    retry_pointer.unlink()
    assert svc.jobs.extension_evidence(retry.job_id) == snapshot  # exact recovery pin fallback

    svc.jobs.store.write(record.with_updates(
        metadata={**record.metadata, "recovery_dependencies": f"{owner_id}-foreign"},
    ))
    with pytest.raises(ValueError, match="exact native Job dependency"):
        svc.jobs.extension_evidence(retry.job_id)
    svc.jobs.store.write(record)

    capture_preparation(monkeypatch)
    accepted = svc.apply(retry.job_id, project["path"], plan_hash=plan["plan_hash"])
    origin = svc.show(accepted["study_series_id"])["revisions"][0]
    assert origin["job_id"] == retry.job_id and origin["execution_owner_job_id"] == owner_id
    assert svc.jobs.series_dependents(owner_id) == (accepted["study_series_id"],)


def test_extension_preserves_distinct_code_cohorts_from_native_retry(project, monkeypatch):
    source = project["code"].read_text()
    project["code"].write_text(source.replace(
        "        if fail:",
        "        if self.seed == 11 and strength == 0: fail = True\n        if fail:",
    ))
    svc, owner_id, prefix, work = remote_fixture(project, monkeypatch)
    owner = svc.jobs.get(owner_id, refresh=False)
    assert owner.state == JobState.FAILED
    pointer = json.loads((work.parent / "result.json").read_text())
    execution = Path(pointer["execution_dir"])
    owner_result = json.loads((execution / "result.json").read_text())
    assert sum(row["status"] == "succeeded" for row in owner_result["runs"]) == 3

    retry = svc.jobs.reserve(
        cluster=owner.cluster, resources=ResourceRequest(cpu_cores=1),
        config_path=project["path"], retry_of=owner_id,
        metadata={
            **owner.metadata,
            "recovery_owner_job": owner_id,
            "recovery_dependencies": [owner_id],
            "recovery_execution_dir": str(execution),
        },
    )
    retry_work = work.parent.parent / retry.job_id / "work"
    retry_work.mkdir(parents=True)
    project["code"].write_text(source + "\n# approved correction\n")
    command = run_native_fixture(project, prefix, retry_work, retry.job_id, resume=execution)
    assert command.returncode == 0, command.stderr
    result = json.loads((retry_work.parent / "result.json").read_text())
    assert result["status"] == "succeeded"
    record = svc.jobs.get(retry.job_id, refresh=False)
    svc.jobs.store.write(record.with_updates(
        state=JobState.SUCCEEDED, work_dir=str(retry_work), command=owner.command,
    ))
    preserved = {path: path.read_bytes() for path in execution.rglob("*.json")}
    snapshot = svc.jobs.extension_evidence(retry.job_id)
    recovered, = [row for row in snapshot["evidence"] if row.get("recovery_code_cohort")]
    assert recovered["attempt_id"] == "attempt-0002" and recovered["attempt_job_id"] == retry.job_id
    assert recovered["code_identity"] != snapshot["manifest"]["code_identity"]
    assert all(
        row["code_identity"] == snapshot["manifest"]["code_identity"]
        for row in snapshot["evidence"] if row is not recovered
    )
    project["raw"]["sweep"]["space"]["strength"].append(0.2)
    project["path"].write_text(yaml.safe_dump(project["raw"]))
    plan = svc.preview(retry.job_id, project["path"])
    assert plan["comparison"]["counts"] == {"reused": 4, "new": 2, "total": 6}
    assert plan["budget"]["historical_attempts"] == 5
    capture_preparation(monkeypatch)
    accepted = svc.apply(
        retry.job_id, project["path"], plan_hash=plan["plan_hash"], accept_code_change=True,
    )
    series = accepted["study_series_id"]
    view = svc.overview(series, include_live=False)
    mixed = next(row for row in view["candidates"] if row["parameters"]["strength"] == 0)
    assert mixed["comparison_status"] == "separate-code-cohorts"
    assert mixed["selection_objective"] is None
    analysis = svc.analysis(series)
    assert analysis["pooled_inference"] is False
    cohorts = analysis["code_cohort_analyses"]
    assert len(cohorts["revision-0"]["study_series"]["provenance"]) == 3
    cohort = cohorts[f"revision-0-{recovered['recovery_code_cohort']}"]
    assert [row["code_identity"] for row in cohort["study_series"]["provenance"]] == [
        recovered["code_identity"],
    ]
    assert preserved == {path: path.read_bytes() for path in execution.rglob("*.json")}

    # Newer envelopes can also record the code explicitly on the authoritative Attempt.
    attempt = Path(recovered["result_path"])
    explicit = {**json.loads(attempt.read_text()), "code_identity": recovered["code_identity"]}
    attempt.write_text(json.dumps(explicit))
    assert any(
        row.get("recovery_code_cohort") == recovered["recovery_code_cohort"]
        for row in svc.jobs.extension_evidence(retry.job_id)["evidence"]
    )
    attempt.write_text(json.dumps({
        **explicit, "code_identity": snapshot["manifest"]["code_identity"],
    }))
    with pytest.raises(ValueError, match="fingerprint differs from its cell"):
        svc.jobs.extension_evidence(retry.job_id)
    attempt.write_text(json.dumps(explicit))

    # The right fingerprint and declared code cannot use another Job's recovery approval.
    history = execution / "recovery-history.jsonl"
    audit = json.loads(history.read_text())
    history.write_text(json.dumps({**audit, "job_id": owner_id}) + "\n")
    with pytest.raises(ValueError, match="lacks an approved native recovery"):
        svc.jobs.extension_evidence(retry.job_id)


@pytest.mark.parametrize("mode", ["rectangular", "conditional", "structured"])
def test_remote_preview_apply_and_actual_native_guard_reuse_exact_prefix(
    project, monkeypatch, mode
):
    conditional = mode == "conditional"
    structured = mode == "structured"
    if conditional:
        project["raw"]["sweep"]["space"]["fail"] = {
            "values": [False],
            "when": {"strength": 0.0},
        }
    if structured:
        code = project["code"]
        code.write_text(
            code.read_text().replace("fail: bool = False)", "fail=False, settings=None)")
        )
        project["raw"]["sweep"]["space"]["settings"] = [{"levels": [1, 2]}]
    if conditional or structured:
        project["path"].write_text(yaml.safe_dump(project["raw"]))
    svc, job_id, prefix, work = remote_fixture(project, monkeypatch)
    raw = yaml.safe_load(project["path"].read_text())
    if conditional:
        raw["sweep"]["include"] = [{"strength": 0.2}]
    elif structured:
        raw["sweep"]["include"] = [{"strength": 0.2, "settings": {"levels": [3, 4]}}]
    else:
        raw["sweep"]["space"]["strength"].append(0.2)
    project["path"].write_text(yaml.safe_dump(raw))
    before = {path: path.read_bytes() for path in work.rglob("*") if path.is_file()}
    plan = svc.preview(job_id, project["path"], target="loopback")
    assert plan["placement"] == "remote" and plan["apply_supported"]
    assert plan["comparison"]["counts"] == {"reused": 4, "new": 2, "total": 6}
    assert plan["runtime_compatibility"]["retained_runtime"]["python"] == str(prefix / "bin/python")
    assert (
        bool(plan["runtime_compatibility"]["retained_runtime"].get("sparse_sweeps"))
        == (conditional or structured)
    )
    assert before == {path: path.read_bytes() for path in work.rglob("*") if path.is_file()}
    capture_preparation(monkeypatch)
    accepted = svc.apply(
        job_id,
        project["path"],
        target="loopback",
        plan_hash=plan["plan_hash"],
        accept_code_change=True,
    )
    proof = plan["runtime_compatibility"]["retained_runtime"]
    assert bool(proof.get("structured_sweep_points")) == structured
    narrowed = retained_profile(svc.catalog.get("loopback"), proof)
    assert (
        narrowed.environment == "existing"
        and narrowed.gpu_access == svc.catalog.get("loopback").gpu_access
    )
    delta_work = Path(svc.catalog.get("loopback").storage.run_root) / accepted["job_id"] / "work"
    delta_work.mkdir(parents=True)
    # Mirror the native bundle: its own project namespace and embedded submitting code.
    from lambdaforge.reproducibility.CodeIdentity import CodeIdentity

    (delta_work / "pyproject.toml").write_bytes((project["root"] / "pyproject.toml").read_bytes())
    (delta_work / "code-identity.json").write_text(
        json.dumps(CodeIdentity.capture(project["root"]).to_dict())
    )
    config = delta_work / "config.yaml"
    config.write_bytes(Path(accepted["snapshot"]).read_bytes())
    prepared = SimpleNamespace(
        profile=svc.catalog.get("loopback"),
        python=str(prefix / "bin/python"),
        work_dir=str(delta_work),
        transport=LocalTransport(),
        config=str(config),
        dry_run=False,
    )
    # Exercise the actual durable worker's retained-profile hook. Only provider preparation
    # is intercepted here; the generated guard below runs native science in a subprocess.
    import importlib

    worker = importlib.import_module("lambdaforge.controlplane.SubmissionWorker")
    dispatched = []

    class ControlPlaneProbe:
        def __init__(self, catalog, **kwargs):
            self.catalog = catalog

        def submit(self, config, **kwargs):
            actual_profile = self.catalog.get("loopback")
            assert actual_profile.python == proof["python"]
            assert actual_profile.environment == "existing"
            assert actual_profile.gpu_access == svc.catalog.get("loopback").gpu_access
            assert kwargs["run_arguments"] == ()
            dispatched.append(kwargs["entrypoint_builder"](prepared))

    monkeypatch.setattr(worker, "ControlPlane", ControlPlaneProbe)
    request = svc.jobs.store.root / "submissions" / accepted["job_id"] / "request.json"
    assert worker.serve(request) == 0 and len(dispatched) == 1
    attestation = svc.jobs.get(accepted["job_id"], refresh=False).metadata[
        "prepared_extension_attestation"
    ]
    entry = prepared_entrypoint(prepared, proof, attestation=attestation)
    assert tuple(dispatched[0]) == tuple(entry)
    marker = prefix / ".lambdaforge-environment.json"
    assert hashlib.sha256(marker.read_bytes()).hexdigest() == proof["marker_sha256"]
    result = LocalTransport().run(
        (
            "env",
            "LAMBDAFORGE_EXECUTION_MODE=worker",
            "LAMBDAFORGE_BUNDLE=1",
            f"LAMBDAFORGE_JOB_ID={accepted['job_id']}",
            "LAMBDAFORGE_CLUSTER=loopback",
            f"LAMBDAFORGE_RUN_ROOT={delta_work / '.lambdaforge/runs'}",
            f"LAMBDAFORGE_JOB_RESULT_PATH={delta_work.parent / 'result.json'}",
            str(prefix / "bin/python"),
            "-m",
            *entry,
        ),
        cwd=delta_work,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    record = svc.jobs.get(accepted["job_id"], refresh=False)
    svc.jobs.store.write(
        record.with_updates(
            state=JobState.SUCCEEDED,
            work_dir=str(delta_work),
            metadata={
                **record.metadata,
                "environment_id": proof["environment_id"],
                "provider_storage": svc.catalog.get("loopback").storage.to_dict(),
            },
        )
    )
    final = svc.refresh(accepted["study_series_id"])
    assert final["operations"][0]["state"] == "succeeded"
    assert svc.overview(accepted["study_series_id"])["counts"]["completed"] == 6
    assert before == {path: path.read_bytes() for path in work.rglob("*") if path.is_file()}


def test_worker_hardware_check_ignores_gpu_ordinal_but_not_numerics(monkeypatch):
    import importlib

    from lambdaforge.EnvironmentManifest import EnvironmentManifest

    env = {
        "lambdaforge_version": "test",
        "python": {"version": "test"},
        "platform": {},
        "packages": {"torch": "x"},
        "torch": {
            "version": "x",
            "devices": [
                {"index": 0, "name": "H200", "capability": [9, 0], "total_memory_bytes": 140000},
            ],
        },
    }
    expected = runtime_contract(env)
    imported = []
    monkeypatch.setattr(importlib, "import_module", imported.append)
    env["torch"]["devices"][0]["index"] = 3
    monkeypatch.setattr(
        EnvironmentManifest,
        "capture",
        classmethod(lambda cls: SimpleNamespace(to_dict=lambda: env)),
    )
    check_worker_runtime(expected)
    assert imported == ["torch"]
    env["torch"]["devices"][0]["name"] = "H100"
    with pytest.raises(ValueError, match="hardware differs"):
        check_worker_runtime(expected)

    # Metadata-only evidence must not require loading an optional package.
    env["torch"]["devices"] = []
    imported.clear()
    check_worker_runtime(runtime_contract(env))
    assert imported == []


def test_old_retained_parser_fails_before_sparse_submission(tmp_path, monkeypatch):
    import platform
    import sys
    from importlib.metadata import version

    from lambdaforge.work import config
    from lambdaforge.work.extension_runtime import inspect_retained_runtime

    (tmp_path / ".lambdaforge-environment.json").write_text(
        json.dumps(
            {
                "environment_id": "env-fixture",
                "packages": ["fixture"],
            }
        )
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    contract = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": {"lambdaforge": version("lambdaforge")},
        "framework": version("lambdaforge"),
    }
    monkeypatch.setattr(config, "FIXED_SWEEP_POINTS_VERSION", 0)
    with pytest.raises(ValueError, match="lacks native sparse sweep support"):
        inspect_retained_runtime(str(tmp_path), "env-fixture", [contract], require_sparse=True)
    assert "sparse_sweeps" not in inspect_retained_runtime(str(tmp_path), "env-fixture", [contract])
    monkeypatch.setattr(config, "FIXED_SWEEP_POINTS_VERSION", 1)
    monkeypatch.delattr(config, "FIXED_SWEEP_STRUCTURED_POINTS")
    with pytest.raises(ValueError, match="lacks structured sparse sweep support"):
        inspect_retained_runtime(
            str(tmp_path), "env-fixture", [contract], require_sparse=True, require_structured=True,
        )
