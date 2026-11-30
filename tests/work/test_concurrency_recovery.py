"""Historical native fingerprints, effective dispatch ceilings and immutable evidence."""

from __future__ import annotations

import importlib
import json

import pytest

from lambdaforge.work import WorkConfig, WorkRunner
from lambdaforge.work.recovery import (
    fixed_recovery_preview,
    restore_seed_context,
    validate_execution,
    validate_recovery_configuration,
)
from tests.work.test_fixed_study_recovery import config_at as fixed_config
from tests.work.test_fixed_study_recovery import inline_dispatch as inline_dispatch
from tests.work.test_study_recovery import config_at as adaptive_config


def test_implicit_study_label_survives_yaml_filename_change(tmp_path, inline_dispatch):
    raw = fixed_config(tmp_path).to_dict()
    raw.pop("name")
    first = WorkRunner().run(WorkConfig.from_mapping(raw, source=tmp_path / "original.yaml"))
    selected = WorkConfig.from_mapping(
        {**raw, "execution": {"failure_retries": 0, "max_parallel": 2}},
        source=tmp_path / "config.yaml",
    )
    plan = WorkRunner().run(selected, resume_execution=first.execution_dir, dry_run=True)
    assert plan.scientific_fingerprint == first.scientific_fingerprint
    recovered = WorkRunner().run(
        selected, resume_execution=first.execution_dir, accept_operational_changes=True
    )
    assert recovered.execution_id == first.execution_id and recovered.status == "succeeded"


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("original", ["auto", 4])
def test_historical_fixed_and_adaptive_identity_compares_origin_but_dispatches_reviewed_policy(
    tmp_path, monkeypatch, adaptive, original, inline_dispatch
):
    runner = importlib.import_module("lambdaforge.work.runner")
    base = adaptive_config(tmp_path) if adaptive else fixed_config(tmp_path)
    raw = dict(base.raw)
    if adaptive:
        raw["search"] = {k: v for k, v in raw["search"].items() if k != "max_parallel"}
    raw["execution"] = {"failure_retries": 0, "max_parallel": original}
    config = WorkConfig.from_mapping(raw, source=base.source)
    first = WorkRunner().run(config)
    manifest = validate_execution(first.execution_dir)
    changed = WorkConfig.from_mapping(
        {**raw, "execution": {"failure_retries": 0, "max_parallel": 2, "runs_per_gpu": 1}},
        source=base.source,
    )
    before = (first.execution_dir / "execution.json").read_bytes()
    original_state = (
        json.loads((first.execution_dir / "hpo-control/state.json").read_text())
        if adaptive
        else None
    )
    restored = restore_seed_context(changed, manifest)
    assert validate_recovery_configuration(restored, manifest) == first.scientific_fingerprint
    plan = WorkRunner().run(changed, resume_execution=first.execution_dir, dry_run=True)
    assert plan.scientific_fingerprint == first.scientific_fingerprint
    assert plan.operational_recovery["changes"]["execution.max_parallel"]["original"] == original
    with pytest.raises(ValueError, match="accept-operational-changes"):
        WorkRunner().run(changed, resume_execution=first.execution_dir, accept_code_change=True)
    observed = []
    dispatch = runner._execute_adaptive_dispatch

    def measured(specifications, **kwargs):
        observed.append(kwargs["policy"])
        return dispatch(specifications, **kwargs)

    monkeypatch.setattr(runner, "_execute_adaptive_dispatch", measured)
    recovered = WorkRunner().run(
        changed, resume_execution=first.execution_dir, accept_operational_changes=True
    )
    assert recovered.execution_id == first.execution_id and recovered.status == "succeeded"
    assert observed and all(p.max_parallel == 2 and p.runs_per_gpu == 1 for p in observed)
    assert before == (first.execution_dir / "execution.json").read_bytes()
    history = json.loads((first.execution_dir / "recovery-history.jsonl").read_text())
    assert history["operational_changes_approved"] is True
    assert history["effective_execution"]["max_parallel"] == 2
    if adaptive:
        state = json.loads((first.execution_dir / "hpo-control/state.json").read_text())
        assert state["public_trial_map"] == original_state["public_trial_map"]
        assert len(state["runs"]) > len(original_state["runs"])


def test_8x4_partial_study_native_dispatch_obeys_two_and_preserves_successful_bytes(
    tmp_path, monkeypatch
):
    (tmp_path / "markers").mkdir()
    monkeypatch.setenv("LAMBDAFORGE_STUDY_PATH", str(tmp_path / "telemetry"))
    raw = {
        "name": "historical-fixed",
        "run": "tests.work.concurrency_cases.ConcurrentRecoveryWork",
        "with": {"markers": str(tmp_path / "markers")},
        "seeds": [1801, 3802, 5803, 7804],
        "sweep": {"space": {"choice": list(range(8))}},
        "resources": {"cpu": 4},
        "execution": {"failure_retries": 0},
        "objective": {"metric": "score", "mode": "max"},
    }
    config = WorkConfig.from_mapping(raw, source=tmp_path / "original.yaml")
    runner = importlib.import_module("lambdaforge.work.runner")
    dispatch = runner._execute_adaptive_dispatch

    def partial(specifications, **kwargs):
        values = list(specifications)
        failed = next(v for v in values if v["seed"] == 1801 and v["parameters"]["choice"] == 0)
        selected = [failed, *[v for v in values if v is not failed][:11]]
        results = []
        for spec in selected:
            result = runner._execute_run(spec)
            results.append(result)
            kwargs["on_result"](result, [], ())
        return tuple(results)

    monkeypatch.setattr(runner, "_execute_adaptive_dispatch", partial)
    first = WorkRunner().run(config)
    preview = fixed_recovery_preview(first.execution_dir)
    assert (preview["reuse_runs"], preview["retry_runs"], preview["pending_runs"]) == (11, 1, 20)
    good = {
        p: p.read_bytes()
        for r in first.runs
        if r.ok
        for p in r.run_dir.parent.parent.rglob("*")
        if p.is_file()
    }
    original = (first.execution_dir / "execution.json").read_bytes()
    prior_markers = set((tmp_path / "markers").iterdir())
    monkeypatch.setattr(runner, "_execute_adaptive_dispatch", dispatch)
    changed = WorkConfig.from_mapping(
        {**raw, "execution": {"failure_retries": 0, "max_parallel": 2}},
        source=tmp_path / "renamed.yaml",
    )
    second = WorkRunner().run(
        changed, resume_execution=first.execution_dir, accept_operational_changes=True
    )
    assert second.status == "succeeded" and second.execution_id == first.execution_id
    assert len(second.runs) == 32
    assert all(p.read_bytes() == data for p, data in good.items())
    assert (first.execution_dir / "execution.json").read_bytes() == original
    intervals = [
        json.loads(p.read_text()) for p in set((tmp_path / "markers").iterdir()) - prior_markers
    ]
    events = sorted(
        [(start, 1) for start, end in intervals] + [(end, -1) for start, end in intervals]
    )
    active = maximum = 0
    for _, delta in events:
        active += delta
        maximum = max(maximum, active)
    assert len(intervals) == 21 and maximum == 2
    telemetry = json.loads((tmp_path / "telemetry/controller.json").read_text())
    assert telemetry["effective_execution"]["max_parallel"] == 2
    assert fixed_recovery_preview(first.execution_dir)["spent_attempts"] == 33


@pytest.mark.parametrize(
    "field,value", [("max_runs", 100), ("max_time", "1h"), ("failure_retries", 2)]
)
def test_concurrency_does_not_exempt_budgets_or_retry_policy(
    tmp_path, inline_dispatch, field, value
):
    base = fixed_config(tmp_path)
    first = WorkRunner().run(base)
    raw = {**base.raw, "execution": {"failure_retries": 0, "max_parallel": 2, field: value}}
    changed = WorkConfig.from_mapping(raw, source=base.source)
    with pytest.raises(ValueError, match="execution\\." + field):
        WorkRunner().run(
            changed,
            resume_execution=first.execution_dir,
            accept_code_change=True,
            accept_operational_changes=True,
        )


def test_retry_of_retry_inherits_missing_cap_but_explicit_auto_reversion_requires_review(
    tmp_path, inline_dispatch
):
    base = fixed_config(tmp_path, **{"with": {"failures": 2}})
    first = WorkRunner().run(base)
    capped = WorkConfig.from_mapping(
        {**base.raw, "execution": {"failure_retries": 0, "max_parallel": 2}}, source=base.source
    )
    second = WorkRunner().run(
        capped, resume_execution=first.execution_dir, accept_operational_changes=True
    )
    assert second.status == "failed"
    manifest = validate_execution(first.execution_dir)
    inherited = restore_seed_context(base, manifest)
    assert inherited.levels[0].runs[0].execution_policy.max_parallel == 2
    assert inherited.operational_recovery["changes"]["execution.max_parallel"]["inherited"]
    reverted = WorkConfig.from_mapping(
        {**base.raw, "execution": {"failure_retries": 0, "max_parallel": "auto"}},
        source=base.source,
    )
    plan = WorkRunner().run(reverted, resume_execution=first.execution_dir, dry_run=True)
    assert plan.operational_recovery["changes"]["execution.max_parallel"]["previous_effective"] == 2
    third = WorkRunner().run(
        base, resume_execution=first.execution_dir, accept_operational_changes=True
    )
    assert third.status == "succeeded"


@pytest.mark.parametrize(
    "mutation", ["parameters", "seeds", "objective", "grid", "input", "products"]
)
def test_approved_concurrency_never_waives_scientific_differences(
    tmp_path, inline_dispatch, mutation
):
    source = tmp_path / "source.bin"
    source.write_bytes(b"original source")
    base = fixed_config(tmp_path, **{"with": {"source": {"file": str(source)}}})
    first = WorkRunner().run(base)
    raw = {**base.raw, "execution": {"failure_retries": 0, "max_parallel": 2}}
    if mutation == "parameters":
        raw["with"] = {**raw["with"], "failures": 3}
    if mutation == "seeds":
        raw["seeds"] = [54, 4]
    if mutation == "objective":
        raw["objective"] = {"metric": "score", "mode": "min"}
    if mutation == "grid":
        raw["sweep"] = {"space": {"choice": [0, 1]}}
    if mutation == "input":
        source.write_bytes(b"changed source")
    if mutation == "products":
        raw["products"] = {"model": {"contract": "model", "artifacts": ["report"]}}
    with pytest.raises(
        (ValueError, TypeError), match="unchanged|differ|identity|original|contract|product"
    ):
        changed = WorkConfig.from_mapping(raw, source=base.source)
        WorkRunner().run(
            changed,
            resume_execution=first.execution_dir,
            accept_operational_changes=True,
            accept_code_change=True,
        )


def test_code_acknowledgement_is_still_independent_of_concurrency_approval(
    tmp_path, inline_dispatch, monkeypatch
):
    base = fixed_config(tmp_path)
    first = WorkRunner().run(base)
    changed = WorkConfig.from_mapping(
        {**base.raw, "execution": {"failure_retries": 0, "max_parallel": 2}}, source=base.source
    )
    runner = importlib.import_module("lambdaforge.work.runner")
    monkeypatch.setattr(runner, "_code_identity", lambda _: {"source": "explicitly-corrected-code"})
    with pytest.raises(ValueError, match="Consumer code changed"):
        WorkRunner().run(
            changed, resume_execution=first.execution_dir, accept_operational_changes=True
        )


def test_concurrency_history_tampering_is_rejected_without_reset(tmp_path, inline_dispatch):
    base = fixed_config(tmp_path, **{"with": {"failures": 2}})
    first = WorkRunner().run(base)
    changed = WorkConfig.from_mapping(
        {**base.raw, "execution": {"failure_retries": 0, "max_parallel": 2}}, source=base.source
    )
    WorkRunner().run(changed, resume_execution=first.execution_dir, accept_operational_changes=True)
    path = first.execution_dir / "recovery-history.jsonl"
    record = json.loads(path.read_text())
    record["operational_changes_approved"] = False
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="unapproved"):
        WorkRunner().run(base, resume_execution=first.execution_dir, dry_run=True)


def test_concurrency_cannot_substitute_native_dataset_identity(
    tmp_path, monkeypatch, inline_dispatch
):
    from lambdaforge.data import DatasetPublisher, DatasetRegistry

    registry = DatasetRegistry(tmp_path / "datasets.json")
    monkeypatch.setenv("LAMBDAFORGE_DATASET_REGISTRY", str(registry.path))
    monkeypatch.setenv("LAMBDAFORGE_CLUSTER", "local")
    for version in ("1", "2"):
        source = tmp_path / ("source-" + version)
        source.mkdir()
        (source / "data.bin").write_bytes(version.encode())
        DatasetPublisher(registry).publish_members(
            "fixture",
            version,
            [{"id": "sample", "assets": {"data": "data.bin"}}],
            source_root=source,
            publication_root=tmp_path / "published",
            cluster="local",
            build_provenance={"work": "synthetic-concurrency-fixture"},
        )
    raw = {
        "name": "dataset-study",
        "run": "tests.work.operational_guard_cases.GuardedProducer",
        "seeds": [1, 2],
        "resources": {"cpu": 1},
        "execution": {"failure_retries": 0},
        "with": {"source": {"dataset": "fixture@1"}, "allocation_limit": 4_000_000},
    }
    original = WorkConfig.from_mapping(raw, source=tmp_path / "dataset.yaml")
    first = WorkRunner().run(original)
    changed = WorkConfig.from_mapping(
        {
            **raw,
            "execution": {"failure_retries": 0, "max_parallel": 2},
            "with": {**raw["with"], "source": {"dataset": "fixture@2"}},
        },
        source=original.source,
    )
    with pytest.raises(ValueError, match="identity|parameters|original"):
        WorkRunner().run(
            changed,
            resume_execution=first.execution_dir,
            accept_code_change=True,
            accept_operational_changes=True,
        )
