"""Public extension contract over ordinary synthetic Works and exact native packages."""

import importlib
import json
from pathlib import Path

import pytest
import yaml

from lambdaforge.api.client import LambdaForgeAPI
from lambdaforge.api.errors import ValidationError
from lambdaforge.work.ResultStore import ResultStore
from tests.controlplane.test_study_extension_apply import capture_preparation
from tests.controlplane.test_study_extension_preview import execute, service
from tests.controlplane.test_study_extension_series import complete


@pytest.fixture(name="project")
def fixture(tmp_path, monkeypatch):
    from tests.controlplane.test_study_extension_preview import project

    return project.__wrapped__(tmp_path, monkeypatch)


def factorial(project, *, partial=False):
    code = project["code"]
    code.write_text(
        "from lambdaforge import Work\n"
        "class Sweep(Work):\n"
        "    def run(self, arm: str, toggle: bool, fixed: int = 0):\n"
        f"        if {partial} and arm == 'a' and toggle: raise RuntimeError('fixture')\n"
        "        score = 1.0 + toggle + fixed\n"
        "        self.metrics.log('score', score, step=1)\n"
        "        self.outputs.file('sample', filename='sample.json').write_json(score)\n"
        "        return {'score': score}\n"
        "class Other(Sweep):\n"
        "    pass\n"
    )
    raw = project["raw"]
    raw.update(seeds=[11, 23], **{"with": {"fixed": 0}})
    raw["sweep"] = {"space": {"arm": ["a", "b"], "toggle": [False, True]}}
    project["path"].write_text(yaml.safe_dump(raw, sort_keys=False))
    origin = execute(project)
    raw["sweep"]["space"]["arm"] = ["c", "b", "a"]
    project["path"].write_text(yaml.safe_dump(raw, sort_keys=False))
    svc = service(project)
    api = LambdaForgeAPI(project_root=project["root"], catalog=svc.catalog)
    api.jobs = svc.jobs  # Disposable provider, same exact local placement.
    return origin, svc, api


@pytest.mark.parametrize("partial", [False, True])
def test_factorial_runs_only_exact_delta_and_round_trips_native_evidence(
    project, monkeypatch, partial
):
    origin, svc, api = factorial(project, partial=partial)
    launches = capture_preparation(monkeypatch)
    before = {p: p.read_bytes() for p in origin.execution_dir.rglob("*") if p.is_file()}
    plan = api.extend_study(origin.execution_id, project["path"])
    assert plan["comparison"]["counts"] == (
        {"reused": 6, "new": 4, "total": 12, "incomplete": 2}
        if partial
        else {"reused": 8, "new": 4, "total": 12}
    )
    assert not launches
    assert not any(plan["required_approvals"].values())
    accepted = api.extend_study(
        origin.execution_id,
        project["path"],
        dry_run=False,
        plan_hash=plan["plan_hash"],
        accept_code_change=True,
    )
    series = accepted["study_series_id"]
    pending = api.get_study_series(series)
    from lambdaforge.agents import AgentServices

    reader = AgentServices(project["root"])
    reader.knowledge.initialize()
    pinned = {
        "kind": "revision",
        "series_id": series,
        "id": pending["revisions"][0]["revision_hash"],
    }
    note = reader.knowledge.create(
        "finding",
        "Series provenance",
        evidence_refs=[
            {"kind": "series", "id": series},
            pinned,
            {**pinned, "id": "sha256:" + "0" * 64},
        ],
    )
    refs = reader.knowledge_verify_references(note["metadata"]["id"]).data["references"]
    assert refs[0]["revision"] == 1
    assert refs[1]["revision"] == 0
    assert refs[2]["status"] == "unavailable"
    assert pending["counts"]["completed"] == (6 if partial else 8)
    assert pending["counts"]["required"] == 12
    with monkeypatch.context() as observed:
        observed.setattr(svc.jobs, "work_result_view", lambda *args, **kwargs: {
            "execution_id": "execution-observed",
            "attempts": [{
                "status": "succeeded", "seed": 11,
                "trial": {"parameters": {"arm": "c", "toggle": False}},
            }],
        })
        live = api.get_study_series(series)
    assert live["counts"]["observed_completed"] == pending["counts"]["completed"] + 1
    assert live["counts"]["completed"] == pending["counts"]["completed"]
    delta = complete(svc, accepted, monkeypatch)
    assert {
        (run.trial["parameters"]["arm"], run.trial["parameters"]["toggle"], run.seed)
        for run in delta.runs
    } == {("c", flag, seed) for flag in (True, False) for seed in (11, 23)}
    view = api.get_study_series(series)
    assert view["state"] == ("incomplete" if partial else "succeeded")
    assert view["counts"]["completed"] == (10 if partial else 12)
    assert view["counts"]["candidates"] == 6 and len(launches) == 1
    exported = svc.export(series, project["root"] / "exports")
    consumer = ResultStore(project["root"] / "portable-runs")
    preview = consumer.import_export(exported["path"])
    assert preview["study"]["counts"]["completed"] == (10 if partial else 12)
    assert not consumer.root.exists()
    view_file = Path(exported["path"]) / "series-view.json"
    original_view = view_file.read_bytes()
    view_file.write_bytes(original_view + b"\n")
    with pytest.raises(ValueError, match="view hash"):
        consumer.import_export(exported["path"], apply=True)
    assert not consumer.root.exists()
    view_file.write_bytes(original_view)
    consumer.import_export(exported["path"], apply=True)
    imported = consumer.imported_series(series)
    assert len(imported["runs"]) == 12 and len(imported["packages"]) == 2
    for package in imported["packages"]:
        native = consumer.execution_directory(package["execution_id"])
        assert list(native.glob("runs/*/attempts/*/artifacts/**/sample.json"))
        assert list(native.glob("runs/*/attempts/*/metrics.jsonl"))
    assert before == {p: p.read_bytes() for p in origin.execution_dir.rglob("*") if p.is_file()}


@pytest.mark.parametrize("field", ["run", "objective", "with.fixed"])
def test_extension_reports_exact_conflict_via_python_and_cli(project, monkeypatch, capsys, field):
    origin, svc, api = factorial(project)
    raw = project["raw"]
    if field == "run":
        raw["run"] = raw["run"].replace(".Sweep", ".Other")
    elif field == "objective":
        raw["objective"]["mode"] = "min"
    else:
        raw["with"]["fixed"] = 1
    project["path"].write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError) as raised:
        api.extend_study(origin.execution_id, project["path"])
    assert raised.value.details["conflicts"][0]["field"] == field
    cli_module = importlib.import_module("lambdaforge.cli.study_extensions")
    monkeypatch.setattr(cli_module, "StudyExtensionService", lambda **_: svc)
    from lambdaforge.cli.CommandLineInterface import CommandLineInterface

    assert (
        CommandLineInterface.main(
            ["studies", "extend", origin.execution_id, "--config", str(project["path"]), "--json"]
        )
        != 0
    )
    assert json.loads(capsys.readouterr().out)["context"]["conflicts"][0]["field"] == field


def test_operational_authorization_is_separate_from_code_approval(project, monkeypatch):
    origin, svc, api = factorial(project)
    project["code"].write_text(project["code"].read_text() + "\n# Revised source.\n")
    project["raw"]["resources"]["cpu"] = 2
    project["path"].write_text(yaml.safe_dump(project["raw"]))
    launches = capture_preparation(monkeypatch)
    plan = api.extend_study(origin.execution_id, project["path"])
    assert plan["required_approvals"] == {
        "accept_operational_changes": True,
        "accept_code_change": True,
    }
    kwargs = {"dry_run": False, "plan_hash": plan["plan_hash"], "accept_code_change": True}
    with pytest.raises(ValidationError, match="accept_code_change"):
        api.extend_study(
            origin.execution_id, project["path"], dry_run=False, plan_hash=plan["plan_hash"],
            accept_operational_changes=True,
        )
    with pytest.raises(ValidationError, match="accept_operational_changes"):
        api.extend_study(origin.execution_id, project["path"], **kwargs)
    assert not launches
    accepted = api.extend_study(
        origin.execution_id,
        project["path"],
        **kwargs,
        accept_operational_changes=True,
    )
    assert svc.show(accepted["study_series_id"])["revisions"][1]["approvals"] == {
        "accept_operational_changes": True,
        "accept_code_change": True,
    }
    assert len(launches) == 1


def test_extension_rejects_different_registered_dataset_content(project, monkeypatch):
    from lambdaforge.data.DatasetPublisher import DatasetPublisher
    from lambdaforge.data.DatasetRegistry import DatasetRegistry

    registry = DatasetRegistry(DatasetRegistry.project_path(project["root"]))
    monkeypatch.setenv("LAMBDAFORGE_DATASET_REGISTRY", str(registry.path))
    for version, contents in (("1", "one"), ("2", "two")):
        asset = project["root"] / "sample.txt"
        asset.write_text(contents)
        DatasetPublisher(registry).publish_members(
            "fixture", version, [{"id": "sample", "assets": {"value": asset.name}}],
            source_root=asset.parent, publication_root=asset.parent / "published",
            cluster="local", build_provenance={"work": "fixture"},
        )
    raw = project["raw"]
    raw["seeds"] = [11]
    raw["with"] = {"source": {"dataset": "fixture@1"}}
    project["path"].write_text(yaml.safe_dump(raw))
    origin = execute(project)
    assert origin.status == "succeeded"
    raw["with"]["source"]["dataset"] = "fixture@2"
    raw["sweep"]["space"]["strength"].append(0.9)
    project["path"].write_text(yaml.safe_dump(raw))
    svc = service(project)
    api = LambdaForgeAPI(project_root=project["root"], catalog=svc.catalog)
    with pytest.raises(ValidationError) as raised:
        api.extend_study(origin.execution_id, project["path"])
    assert raised.value.details["conflicts"][0]["field"] == "with.source.dataset"
    assert "content_id" in str(raised.value)


def test_http_extension_requires_operate_scope_and_project_containment(project, tmp_path):
    from lambdaforge.api.errors import ForgeAPIError
    from lambdaforge.api.http import APITokenPolicy, LambdaForgeHTTPServer
    from lambdaforge.api.reference_client import LambdaForgeHTTPClient

    api = LambdaForgeAPI(project_root=project["root"])
    policy = APITokenPolicy(
        {"reader-test": {"READ", "PLAN"}, "operator-test": {"OPERATE", "READ"}},
        allowed_projects={"operator-test": {project["root"]}},
    )
    with LambdaForgeHTTPServer(api, token_policy=policy) as server:
        reader = LambdaForgeHTTPClient(server.base_url, token="reader-test")
        operator = LambdaForgeHTTPClient(server.base_url, token="operator-test")
        with pytest.raises(ForgeAPIError) as denied:
            reader.extend_study("execution-missing", "experiments/sweep.yaml")
        assert denied.value.status_code == 403
        with pytest.raises(ForgeAPIError) as escaped:
            operator.extend_study("execution-missing", str(tmp_path.parent / "outside.yaml"))
        assert escaped.value.status_code == 403
        with pytest.raises(ForgeAPIError) as validation:
            operator.extend_study("execution-missing", "experiments/sweep.yaml", dry_run=False)
        assert validation.value.status_code == 400
        assert "plan_hash" in str(validation.value)
