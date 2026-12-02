---
name: public-api-security
description: Use when modifying LambdaForgeAPI, LambdaForgeHTTPServer, LambdaForgeHTTPClient, project isolation, or API authorization.
---

# Public Service API, Project Isolation & Security

## Source Ownership
- `src/lambdaforge/api/client.py`
- `src/lambdaforge/api/http.py`
- `src/lambdaforge/api/reference_client.py`
- `src/lambdaforge/api/errors.py`
- `src/lambdaforge/api/models.py`

## Invariants
1. **Strict project isolation**: `LambdaForgeAPI(project_root=...)` and `select_project(...)` must atomically bind `ClusterCatalog`, `JobStore`/`JobService`, `DatasetRegistry`/`DatasetService`, `ResultStore`, `ArtifactService`, and durable operations to the resolved `ProjectContext` without calling `os.chdir`.
2. **Path containment**: Reject any path or filesystem selector escaping the active project root with `AuthorizationError`.
3. **HTTP authentication, scopes & fail-closed project authorization**: Every HTTP endpoint requires `Authorization: Bearer <token>`. Enforce `READ` (GET), `PLAN` (non-code-executing planning POST), and `OPERATE` (mutation/execution/validation/project-select POST). Authorize effective project context against `allowed_projects` on EVERY GET and POST request (never expose default project A to a token restricted to project B; empty `allowed_projects` always returns 403). Missing/invalid token -> 401; insufficient scope or unauthorized project -> 403.
4. **Loopback default**: Reject non-loopback bind hosts unless `allow_non_loopback=True`.
5. **Authoritative async Work submission & Job diagnostics**: `submit_local_work` delegates directly to `ControlPlane.submit(..., cluster="local")` (sharing `ConfigurationDescriptor`, `ConfigurationResourceResolver`, `ExecutionBundleBuilder`, duplicate refusal, and `JobService` + `ProcessSupervisor` ownership). `_job_record_to_operation` uses authoritative `JobRecord` fields and `OperationalHealth.describe(record)` (never nonexistent `record.exit_code`) to return structured diagnostics for `succeeded`, `failed`, `cancelled`, `timeout`, and `unknown` states.

## Required Regression Tests
- Concurrent multi-project sessions from unrelated CWD, 401/403 enforcement across READ/PLAN/OPERATE tokens, cross-project path escape rejection, non-loopback bind rejection, and durable async submission polling.
