"""A reviewed allocation ceiling cannot waive another single-Work identity check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from lambdaforge.work import RecoveryAllocationGuard, WorkConfig, WorkRunner
from lambdaforge.work.recovery import fixed_recovery_preview
from tests.work.operational_guard_cases import GuardedProducer
from tests.work.test_single_work_recovery import snapshot


def guarded_config(root: Path, limit=4_000_000, **changes) -> WorkConfig:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname="guard-fixture"\nversion="0.0.0"\n')
    source = root / "source.txt"
    if not source.exists():
        source.write_text("immutable scientific fixture bytes")
    raw = {
        "run": "tests.work.operational_guard_cases.GuardedProducer",
        "with": {"source": {"file": str(source)}, "allocation_limit": limit, "spacing": 0.5},
        "resources": {"cpu": 1, "memory": "96MiB"},
        **changes,
    }
    path = root / "guard.yaml"
    path.write_text(yaml.safe_dump(json.loads(json.dumps(raw))))
    return WorkConfig.from_yaml(path)


@pytest.fixture
def guarded(tmp_path):
    failed = WorkRunner().run(guarded_config(tmp_path))
    assert failed.status == "failed"
    return tmp_path, failed


def test_168_files_preserved_preview_is_read_only_and_approved_guard_reaches_work(guarded):
    root, failed = guarded
    original_id = failed.runs[0].run_id
    before = snapshot(failed.execution_dir)
    inventory = fixed_recovery_preview(failed.execution_dir)
    assert inventory["runs"][0]["checkpoint_collection"]["registered_files"] == 168
    origin = (failed.execution_dir / "execution.json").read_bytes()
    baseline = WorkRunner().run(
        guarded_config(root), dry_run=True, resume_execution=failed.execution_dir
    )
    assert baseline.operational_recovery == {}
    selected = guarded_config(root, 8_000_000)
    plan = WorkRunner().run(selected, dry_run=True, resume_execution=failed.execution_dir)
    change = plan.to_dict()["operational_recovery"]["changes"]["allocation_limit"]
    assert change["original"] == 4_000_000 and change["effective"] == 8_000_000
    assert before == snapshot(failed.execution_dir)
    with pytest.raises(ValueError, match="accept-operational-changes"):
        WorkRunner().run(selected, resume_execution=failed.execution_dir, accept_code_change=True)
    assert before == snapshot(failed.execution_dir)
    done = WorkRunner().run(
        selected, resume_execution=failed.execution_dir, accept_operational_changes=True
    )
    assert done.status == "succeeded"
    assert done.execution_id == failed.execution_id
    assert done.runs[-1].run_id == original_id and done.runs[-1].attempt_number == 2
    assert done.runs[-1].primary_result["effective_guard"] == 8_000_000
    assert done.runs[-1].parameters["allocation_limit"] == 4_000_000
    request = json.loads((done.runs[-1].run_dir / "request.json").read_text())
    assert request["effective_parameters"]["allocation_limit"] == 8_000_000
    assert request["operational_recovery"]["changes"]["allocation_limit"] == change
    history = json.loads((failed.execution_dir / "recovery-history.jsonl").read_text())
    assert history["operational_changes_approved"] is True
    assert history["operational_recovery"]["changes"]["allocation_limit"] == change
    assert history["effective_resources"]["ram_bytes"] == 96 * 1024**2
    assert (failed.execution_dir / "execution.json").read_bytes() == origin
    for path, content in before.items():
        if "/checkpoints/" in path:
            assert Path(path).read_bytes() == content


@pytest.mark.parametrize(
    "change", ["spacing", "source", "seed", "objective", "products", "undeclared"]
)
def test_guard_approval_cannot_change_science(guarded, monkeypatch, change):
    root, failed = guarded
    kwargs = {}
    if change in {"spacing", "source"}:
        params = dict(guarded_config(root, 8_000_000).raw["with"])
        if change == "spacing":
            params["spacing"] = 0.6
        else:
            (root / "source.txt").write_text("different dataset/source content")
        kwargs["with"] = params
    elif change == "seed":
        kwargs["seeds"] = [3]
    elif change == "objective":
        kwargs["objective"] = {"metric": "score", "mode": "max"}
    elif change == "products":
        from tests.products.test_product_publication import document

        kwargs["products"] = document()["products"]
    else:
        monkeypatch.setattr(GuardedProducer, "recovery_allocation_guards", {})
    before = snapshot(failed.execution_dir)
    with pytest.raises(ValueError):
        WorkRunner().run(
            guarded_config(root, 8_000_000, **kwargs),
            resume_execution=failed.execution_dir,
            accept_code_change=True,
            accept_operational_changes=True,
        )
    assert before == snapshot(failed.execution_dir)


@pytest.mark.parametrize("limit", [2_000_000, True, 8.5, 0])
def test_guard_is_positive_integer_increase_only(guarded, limit):
    root, failed = guarded
    with pytest.raises((ValueError, TypeError)):
        WorkRunner().run(
            guarded_config(root, limit), dry_run=True, resume_execution=failed.execution_dir
        )


def test_fresh_identity_still_includes_guard_and_recovery_has_no_guessing(tmp_path):
    first = guarded_config(tmp_path, 4_000_000)
    one = WorkRunner().plan(first)
    two = WorkRunner().plan(guarded_config(tmp_path, 8_000_000))
    assert one.scientific_fingerprint != two.scientific_fingerprint
    with pytest.raises(ValueError, match="Recovery options"):
        WorkRunner().run(first, accept_operational_changes=True)


def test_code_and_guard_changes_need_independent_acknowledgements(guarded, monkeypatch):
    root, failed = guarded
    from lambdaforge.work import runner

    original = runner._code_identity
    monkeypatch.setattr(
        runner, "_code_identity", lambda path: {**original(path), "revision": "new"}
    )
    selected = guarded_config(root, 8_000_000)
    with pytest.raises(ValueError, match="code changed"):
        WorkRunner().run(
            selected, resume_execution=failed.execution_dir, accept_operational_changes=True
        )
    done = WorkRunner().run(
        selected,
        resume_execution=failed.execution_dir,
        accept_code_change=True,
        accept_operational_changes=True,
    )
    assert done.status == "succeeded"


def test_invalid_declaration_fails_closed(guarded, monkeypatch):
    root, failed = guarded
    monkeypatch.setattr(
        GuardedProducer,
        "recovery_allocation_guards",
        {"source": RecoveryAllocationGuard(reason="not an integer guard")},
    )
    with pytest.raises(ValueError, match="explicit int"):
        WorkRunner().run(
            guarded_config(root, 8_000_000), dry_run=True, resume_execution=failed.execution_dir
        )


def test_chained_guard_recovery_preserves_origin_and_rejects_later_decrease(guarded):
    root, failed = guarded
    original = (failed.execution_dir / "configuration.json").read_bytes()
    selected = guarded_config(root, 9_000_000)
    second = WorkRunner().run(
        selected, resume_execution=failed.execution_dir, accept_operational_changes=True
    )
    assert second.status == "failed"
    with pytest.raises(ValueError, match="only increase"):
        WorkRunner().run(
            guarded_config(root, 8_000_000), dry_run=True, resume_execution=failed.execution_dir
        )
    selected = guarded_config(root, 9_000_000)
    plan = WorkRunner().run(selected, dry_run=True, resume_execution=failed.execution_dir)
    assert plan.operational_recovery["changes"]["allocation_limit"]["original"] == 4_000_000
    third = WorkRunner().run(
        selected, resume_execution=failed.execution_dir, accept_operational_changes=True
    )
    assert third.status == "succeeded" and third.runs[-1].attempt_number == 3
    assert third.runs[-1].run_id == failed.runs[0].run_id
    assert (failed.execution_dir / "configuration.json").read_bytes() == original
    assert len((failed.execution_dir / "recovery-history.jsonl").read_text().splitlines()) == 2


def test_guard_exemption_cannot_change_dataset_identity(tmp_path, monkeypatch):
    from lambdaforge.data import DatasetPublisher, DatasetRegistry

    registry = DatasetRegistry(tmp_path / "datasets.json")
    monkeypatch.setenv("LAMBDAFORGE_DATASET_REGISTRY", str(registry.path))
    monkeypatch.setenv("LAMBDAFORGE_CLUSTER", "local")
    for version in ("1", "2"):
        source = tmp_path / f"source-{version}"
        source.mkdir()
        (source / "payload.bin").write_bytes(f"scientific bytes {version}".encode())
        DatasetPublisher(registry).publish_members(
            "fixture",
            version,
            [{"id": "sample", "assets": {"data": "payload.bin"}}],
            source_root=source,
            publication_root=tmp_path / "published",
            cluster="local",
            build_provenance={"work": "synthetic-guard-fixture"},
        )

    def recipe(selector, limit):
        return guarded_config(
            tmp_path,
            limit,
            **{
                "with": {"source": {"dataset": selector}, "allocation_limit": limit, "spacing": 0.5}
            },
        )

    failed = WorkRunner().run(recipe("fixture@1", 4_000_000))
    assert (
        fixed_recovery_preview(failed.execution_dir)["runs"][0]["checkpoint_collection"][
            "registered_files"
        ]
        == 168
    )
    before = snapshot(failed.execution_dir)
    with pytest.raises(ValueError, match="identity|parameters|arguments"):
        WorkRunner().run(
            recipe("fixture@2", 8_000_000),
            resume_execution=failed.execution_dir,
            accept_code_change=True,
            accept_operational_changes=True,
        )
    assert snapshot(failed.execution_dir) == before


def test_guard_approval_never_skips_checkpoint_validation(guarded):
    root, failed = guarded
    checkpoint = next(
        (failed.execution_dir / "runs" / failed.runs[0].run_id / "checkpoints/reference").glob(
            "*.bin"
        )
    )
    checkpoint.write_bytes(b"x" * checkpoint.stat().st_size)
    plan = fixed_recovery_preview(failed.execution_dir)
    assert plan["runs"][0]["checkpoint_collection"]["payload_hashes"] == "not_checked"
    recovered = WorkRunner().run(
        guarded_config(root, 8_000_000),
        resume_execution=failed.execution_dir,
        accept_operational_changes=True,
    )
    # Native access detected corruption and requested a rebuild; this fixture forbids it.
    assert recovered.status == "failed"
    assert "rebuilt" in recovered.runs[-1].failure["message"]
