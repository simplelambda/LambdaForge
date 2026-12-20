"""Exercise the public AIStudio integration on a new, disposable project, offline."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from lambdaforge.agents import (
    AgentServices,
    ApprovalService,
    EmbeddingConfig,
    KnowledgeBackup,
    KnowledgeService,
    ProjectScope,
)


def demonstrate(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        '[tool.lambdaforge]\nproject_id="example-retrieval"\n', encoding="utf-8"
    )
    scope = ProjectScope(root)
    personal = KnowledgeService(scope)
    memory = KnowledgeService(scope, space="memory")
    personal.initialize()
    memory.initialize()
    observation = personal.create(
        "finding",
        "Training",
        body="Loss decreased on the training partition.",
        evidence_refs=[{"kind": "job", "id": "job-example"}],
        epistemic="observed",
    )
    memo = memory.create("decision", "Validation", body="Check loss on held-out data.")
    key = memo["metadata"]["id"]
    linked = memory.relate(
        key,
        revision=memo["revision"],
        target_space="knowledge",
        target_id=observation["metadata"]["id"],
        target_revision=observation["revision"],
        relation="supported_by",
        reason="Record which observation motivated the check.",
    )
    assert memory.revision(key, memo["revision"])["body"] == memo["body"]
    assert memory.history(key)[0]["revision"] == linked["revision"]
    assert memory.relations(key, "knowledge")["items"]
    memory.configure(EmbeddingConfig())
    memory.index_embeddings()
    assert memory.index_status()["up_to_date"]
    session = AgentServices(
        root,
        permissions=("READ", "PLAN", "WRITE_PROJECT"),
        writable_spaces=("memory",),
    )
    assert session.knowledge_spaces().status == "ok"
    found = session.knowledge_search("pérdida", space="memory", mode="hybrid", auto_index=False)
    assert found.status == "ok" and found.data["items"]
    arguments = dict(
        note_id=key,
        revision=linked["revision"],
        body="Check validation loss on held-out data.",
        reason="Clarify the partition",
        source="conversation-demo/turn-2",
    )
    preview = session.preview_agent_action("memory.update", arguments)
    assert preview.status == "ok"
    request = session.request_agent_action("memory.update", arguments)
    assert request.status == "ok"
    ticket = request.data["request_id"]
    reviewer = ApprovalService(scope)
    assert reviewer.inspect(ticket, include_arguments=True)["state"] == "pending"
    # The demo leaves the proposal pending. Human authorization belongs in a separate UI.
    assert memory.read(key)["revision"] == linked["revision"]
    fresh = AgentServices(root, spaces=("memory",), writable_spaces=())
    context = fresh.knowledge_context("loss", budget=300, limit=3)
    assert context.status == "ok" and context.data["items"][0]["id"] == key
    print(context.data["methods"], context.data["used"])
    backup = KnowledgeBackup(scope)
    saved = backup.create("private.zip")
    assert backup.restore("private.zip", sha256=saved["sha256"])["missing"] == 0


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        demonstrate(Path(temporary))
