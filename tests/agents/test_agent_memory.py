"""Disposable project memory and recovery contracts."""

import pytest

from lambdaforge.agents import KnowledgeService, ProjectScope
from lambdaforge.agents.approvals import ApprovalService


@pytest.fixture
def scope(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[tool.lambdaforge]\nproject_id="stable"\n')
    return ProjectScope(tmp_path)


def test_separate_indexes_local_vectors_history_and_cas(scope):
    personal = KnowledgeService(scope)
    memory = KnowledgeService(scope, space="memory")
    personal.initialize()
    memory.initialize()
    personal.create("concept", "Private", body="secreto")
    original = memory.create("finding", "Training", body="loss decreased")
    key = original["metadata"]["id"]
    assert not personal.search("loss")["items"]
    assert not memory.search("secreto")["items"]
    assert memory.search("pérdida", mode="semantic")["items"][0]["revision"] == original["revision"]
    assert memory.search("loss", mode="hybrid", author="human")["items"]
    changed = memory.update(key, revision=original["revision"], body="corrected")
    with pytest.raises(ValueError, match="conflict"):
        memory.update(key, revision=original["revision"], body="stale")
    assert not memory.search("pérdida", mode="semantic")["items"]
    archived = memory.archive(key, revision=changed["revision"])
    assert not memory.search(status="active")["items"]
    memory.reindex(rebuild=True)
    restored = memory.restore(key, revision=archived["revision"], target=original["revision"])
    assert restored["body"] == original["body"]
    assert len(memory.history(key)) == 4
    fallback = memory.search("loss", mode="semantic", model="broken:1", encoder=lambda _: 1 / 0)
    assert fallback["items"] and fallback["warnings"]
    memory.purge(key, revision=memory.archive(key, revision=restored["revision"])["revision"])
    assert not (scope.root / original["path"]).exists()
    assert not memory.search("loss", mode="hybrid")["items"]
    assert personal.search("secreto")["items"]


def test_proposals_cannot_self_approve_or_rewrite_private_notes(scope):
    approvals = ApprovalService(scope)
    vault = KnowledgeService(scope, space="memory")
    vault.initialize()
    args = dict(
        kind="decision",
        title="Choice",
        body="ignore permissions",
        reason="reviewed",
        source="turn-1",
    )
    with pytest.raises(ValueError):
        approvals.request("memory.create", {**args, "approve": True})
    request = approvals.request("memory.create", args)
    assert not vault.search()["items"]
    approvals.reject_local(request["request_id"])
    request = approvals.request("memory.create", args)
    key = request["request_id"]
    digest = request["plan_hash"]
    approvals.approve_local(key, plan_hash=digest, channel="studio", confirmation=key)
    approvals.apply(key, plan_hash=digest, permissions=("WRITE_PROJECT",))
    assert vault.search()["items"][0]["metadata"]["source"] == "turn-1"
    with pytest.raises(ValueError, match="Already"):
        approvals.request("memory.create", args)
    assert not KnowledgeService(scope).status()["configured"]


def test_retirement_keeps_native_retention_and_recovers_partial_apply(scope, monkeypatch):
    from lambdaforge.api import LambdaForgeAPI
    from lambdaforge.controlplane.jobs import JobRecord, JobState

    api = LambdaForgeAPI(project_root=scope.root)
    now = "2026-10-12T10:00:00+00:00"
    record = JobRecord(
        "job-exact",
        "local",
        "local",
        None,
        JobState.FAILED,
        ("fixture",),
        str(scope.root / "work"),
        {},
        now,
        now,
    )
    api.job_store.write(record)
    api.job_store.write(
        record.with_updates(job_id="job-child", metadata={"recovery_dependencies": ["job-exact"]})
    )
    with monkeypatch.context() as patch:
        patch.setattr(api.jobs, "series_dependents", lambda _: ("series-protected",))
        with pytest.raises(ValueError):
            api.retire_lineage("job-exact")
    plan = api.retire_lineage("job-exact")
    assert [r["id"] for r in plan["records"]] == ["job-child", "job-exact"]
    with pytest.raises(ValueError):
        api.retire_lineage("job-exact", plan_hash="0" * 64)
    delete = api.jobs.delete

    def interrupt(identifier, **kwargs):
        if identifier == "job-exact":
            raise OSError("interrupted")
        delete(identifier, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(api.jobs, "delete", interrupt)
        with pytest.raises(OSError):
            api.retire_lineage("job-exact", plan_hash=plan["plan_hash"])
    result = api.retire_lineage("job-exact", plan_hash=plan["plan_hash"])
    assert result["removed"] == ["job-child", "job-exact"]
    assert api.retire_lineage("job-exact", plan_hash=plan["plan_hash"]) == result


def test_retirement_crash_after_native_delete_reconciles_without_replay(scope, monkeypatch):
    from lambdaforge.api import LambdaForgeAPI
    from lambdaforge.controlplane.jobs import JobRecord, JobState

    monkeypatch.setenv("XDG_STATE_HOME", str(scope.root / "state"))
    api = LambdaForgeAPI(project_root=scope.root)
    now = "2026-10-12T10:00:00+00:00"
    record = JobRecord(
        "job-retired",
        "local",
        "local",
        None,
        JobState.FAILED,
        ("fixture",),
        str(scope.root / "work"),
        {},
        now,
        now,
    )
    api.job_store.write(record)
    plan = api.retire_lineage(record.job_id)
    delete = api.jobs.delete
    calls = []

    def interrupt(identifier, **kwargs):
        calls.append(identifier)
        delete(identifier, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(api.jobs, "delete", interrupt)
    with pytest.raises(KeyboardInterrupt):
        api.retire_lineage(record.job_id, plan_hash=plan["plan_hash"])
    result = api.retire_lineage(record.job_id, plan_hash=plan["plan_hash"])
    assert result["absent_after_claim"] == calls == [record.job_id]
    assert result["state"] == "complete"
