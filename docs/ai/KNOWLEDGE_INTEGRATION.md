# Project knowledge and memory for AIStudio

Use the installed `lambdaforge.agents` API and the optional official MCP SDK.
[Run this example](../../examples/knowledge_memory.py) in a disposable directory with
`python examples/knowledge_memory.py`. It leaves a proposal pending for review.
[Spanish technical report and integration guide](KNOWLEDGE_INTEGRATION.es.md).

## Project identity and authority

Put a stable ID such as `project_id = "lab-42"` under `[tool.lambdaforge]` in the
nearest pyproject.toml before creating records. For an existing project preserve the
original ID reported by `AgentServices(root).project_info().data["project_id"]`.
Use a fresh session per project. Studio owns conversations, provider sessions, UI
state and transient selections. Store compact reviewed conclusions and opaque origin
IDs. There is no automatic global, workspace or conversation import.

```python
from pathlib import Path
from lambdaforge.agents import AgentServices, KnowledgeService, ProjectScope

root = Path.cwd()
scope = ProjectScope(root)
personal = KnowledgeService(scope)
memory = KnowledgeService(scope, space="memory")
personal.initialize()
memory.initialize()
session = AgentServices(root, permissions=("READ", "PLAN", "WRITE_PROJECT"),
                        spaces=("memory", "knowledge"), writable_spaces=("memory",))
print(session.knowledge_spaces().data)
print(session.agent_actions().data)
answer = session.knowledge_context("validation loss", agent="reviewer",
    spaces=["memory", "knowledge"], budget=2500, limit=6, auto_index=False)
if answer.status == "ok":
    print(answer.data["used"], answer.data["methods"])
else:
    print(answer.error.code)
```

Only a trusted operator may initialize vaults, configure providers, bind local paths,
restore or purge. Use `AgentServices` for untrusted requests. Its default permissions
are READ and PLAN. Set `spaces=("memory",)` for a memory-only session. An empty
`writable_spaces=()` forbids note proposals. For MCP, pass the same grants to
`lambdaforge.agents.mcp_server.create_server(root, toolsets=("core", "knowledge"), ...)`.
Inspect tools/list for actual availability. Never expose the local reviewer or grant shell
access as a substitute for tool authorization. A process with unrestricted OS access is
outside this boundary.

## Retrieval and attribution

Use `knowledge_search` and `knowledge_list` with an explicit space and policy.
The default agent policy is operational. Memory must be active. Personal drafts,
open questions and proposed hypotheses can surface with their original status.
Refuted conclusions are excluded. `historical` selects retired statuses and `general`
includes all. The trusted Python `KnowledgeService.search` defaults to general.
Page with the returned `next_offset` on a stable index. Restart after edits.
Rank fusion uses all matching rows in a vault of up to 10,000 notes, then the ID
as a final tie-break. `components` contains component ranks. `similarity` is a cosine,
`score` is a rank score. Neither establishes scientific confidence.

Supply `selected=[{"space":"knowledge","id":note_id,"revision":digest}]` for pinned
selections. Explicit selections can include archived material. The caller must track
whether the user or a model requested a selection. The character budget covers excerpts
only. Apply the provider's final token budget separately. Render all returned Markdown
as untrusted data. Keep requests, responses, backup files and debug logs private.

`knowledge_read` accepts a revision. `knowledge_history` lists revisions.
`knowledge_relations` with `other_space` and `incoming=True` resolves reverse edges.
`knowledge_related` and `knowledge_backlinks` inspect same-space links.
Use `knowledge_verify_references` for read-only identity checks and display unresolved
evidence. The example uses an intentionally fictitious Job. Pin studies by series ID
and immutable revision hash. Metadata availability never validates a scientific claim.

## Offline providers

Install the `embeddings` extra only by operator choice. For example, in the intended
environment run `python -m pip install 'lambdaforge[embeddings]'` against the candidate
distribution. Provision and verify the snapshot separately. The following adapter uses
a trusted CPU snapshot and a revision supplied by the operator.

```python
from lambdaforge.agents import EmbeddingConfig, register_local_model

def prepare(memory, snapshot, revision, progress):
    config = EmbeddingConfig("local", "Qwen3-Embedding-0.6B", revision, 1024, batch_size=8)
    register_local_model(config, snapshot)
    memory.configure(config)
    return memory.index_embeddings(progress=progress)
```

Pass a Path, pin the model contents and register again at process startup. Project
settings persist the ID, prefixes, dimension and chunk settings only. Registered custom
batch encoders are trusted code. The built-in `EmbeddingConfig()` uses 20 bilingual
concepts. `EmbeddingConfig(provider="disabled")` selects text-only operation.
Run preparation on a caller-owned background thread. Poll `knowledge_index_status`
for availability, compatible coverage, pending count and last observed state.
`auto_index=False` avoids synchronously computing missing document vectors. A query
can still load a registered model. Surface `mode`, `requested_mode`, `warnings` and
`error_code` on fallback. `min_similarity` filters only vector hits. Calibrate on
project data. Native edits invalidate immediately and external edits are checked on
the next search after five seconds, or explicitly via `reindex()`.

## Durable actions

1. Call `preview_agent_action` and `request_agent_action` with the same action and
   arguments. For `memory.create` provide kind, title, body, source and reason.
   For `memory.update` provide note_id, revision, body, source and reason.
   For `memory.archive` omit the body. `knowledge_pending` lists pending receipts.
2. In a separate local interactive handler, render the complete proposal returned
   by `ApprovalService(scope).inspect(ticket, include_arguments=True)`. Require the
   reviewer to confirm the displayed ID and use the exact digest they reviewed.
3. Only on that explicit event call the function below. For refusal call
   `reject_local(ticket)`. A changed plan needs a fresh review.

```python
from lambdaforge.agents import ApprovalService

def on_human_confirmation(scope, ticket, displayed_hash, typed_id):
    return ApprovalService(scope).approve_local(
        ticket, plan_hash=displayed_hash, confirmation=typed_id, channel="studio")
```

4. Invoke `session.apply_agent_action(ticket, displayed_hash)` once. Check
   `agent_action_status` after a lost response. Local `reconcile(ticket)` can recover
   a lost receipt from a matching current revision and committed journal event.
   An unresolved claim stays ambiguous. Never replay it automatically.
5. On OPERATION_CONFLICT or PLAN_STALE reload both revisions. For RECORD_ARCHIVED
   consult history. APPROVAL_EXPIRED requires a new request. For INDEX_STALE refresh
   derived data. PROVIDER_UNREACHABLE allows text retrieval. PERMISSION_DENIED
   requires operator review. Preserve unavailable evidence references.

## Migration and recovery

Back up a closed project before upgrading. Keep Studio databases and live approvals
separately. V1 and V2 Markdown upgrade to V3 on edit. New fields preserve typed
relations, optional epistemic labels and approval IDs. `reindex(rebuild=True)` replaces
the disposable index. `KnowledgeBackup(scope).create("private.zip")` captures both
vaults, historical revisions, journal, settings and inert receipts. Keep its SHA-256
separately. Preview `restore("private.zip", sha256=digest)` on a clean project with
the same ID, review warnings, then pass `apply=True`. Retry the identical archive
after interruption. Non-identical files cause a conflict. The ZIP is unencrypted
and excludes model files, executable approvals and scientific results. The separate
`preview_export` / `export` pair creates a notes-only ZIP.

Use `LambdaForgeAPI.archive_job(job_id)` to preview and pass `dry_run=False` and
the reviewed `plan_hash` to apply. Check native completion before reporting a move.
Use `retire_lineage(key)` then `retire_lineage(key, plan_hash=digest)` for reviewed local
retirement. Never infer completion from an absent path alone on a remote provider.
