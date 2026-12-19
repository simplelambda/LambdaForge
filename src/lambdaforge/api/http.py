"""Authenticated, session-isolated loopback HTTP JSON transport over LambdaForgeAPI.

Enforces:
- Mandatory bearer-token authentication (401 on missing/invalid token).
- Per-session immutable project isolation: each authenticated session owns its own
  ``LambdaForgeAPI`` context so one client switching projects never mutates another
  client's active project.
- Operation-level capability authorization: READ, PLAN, OPERATE (403 on insufficient scope).
  Work validation imports consumer Python and therefore requires OPERATE scope.
- Strictly loopback-only binding (127.0.0.1, ::1, localhost).
- Request size limits (2 MiB) and structured JSON error envelopes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from lambdaforge.api.client import LambdaForgeAPI
from lambdaforge.api.errors import (
    AuthenticationError,
    AuthorizationError,
    ForgeAPIError,
    NotFoundError,
    ValidationError,
)
from lambdaforge.api.models import StudyQuery

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
VALID_SCOPES = frozenset({"READ", "PLAN", "OPERATE"})


class APITokenPolicy:
    """Explicit bearer-token, capability-scope, and project-authority registry for HTTP sessions.

    ``allowed_projects`` maps a token to a set of permitted project root paths, or
    ``None`` for an administratively authorized global local session.
    """

    def __init__(
        self,
        tokens: Mapping[str, frozenset[str] | set[str]],
        *,
        allowed_projects: Mapping[str, frozenset[str | Path] | set[str | Path] | None]
        | None = None,
    ) -> None:
        self._tokens: dict[str, tuple[str, frozenset[str], frozenset[Path] | None]] = {}
        proj_map = allowed_projects or {}
        for token, scopes in tokens.items():
            if not token or len(token) < 8:
                raise ValueError("API tokens must be non-empty strings of at least 8 characters.")
            normalized = frozenset(str(s).upper() for s in scopes)
            invalid = normalized - VALID_SCOPES
            if invalid:
                raise ValueError(f"Unknown API capability scopes: {sorted(invalid)}")
            session_id = "sess-" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            raw_allowed = proj_map.get(token)
            resolved_allowed = (
                frozenset(Path(p).expanduser().resolve() for p in raw_allowed)
                if raw_allowed is not None
                else None
            )
            self._tokens[token] = (session_id, normalized, resolved_allowed)

    def authorize(
        self, authorization_header: str | None, required_scope: str
    ) -> tuple[str, frozenset[str], frozenset[Path] | None]:
        """Validate token, enforce ``required_scope``, return ``(session_id, scopes, projects)``."""
        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise AuthenticationError("Missing or malformed Authorization: Bearer <token> header.")
        presented = authorization_header.removeprefix("Bearer ").strip()
        matched: tuple[str, frozenset[str], frozenset[Path] | None] | None = None
        for registered, entry in self._tokens.items():
            if hmac.compare_digest(presented, registered):
                matched = entry
                break
        if matched is None:
            raise AuthenticationError("Invalid API session token.")
        session_id, scopes, allowed_projects = matched
        if required_scope not in scopes:
            raise AuthorizationError(
                f"Operation requires capability scope {required_scope!r}; "
                f"session grants {sorted(scopes)}."
            )
        return session_id, scopes, allowed_projects


class _SessionContextStore:
    """Thread-safe per-session project context store preventing cross-client mutation."""

    def __init__(self, default_project_root: Path) -> None:
        self._default_root = default_project_root.expanduser().resolve()
        self._lock = threading.Lock()
        self._sessions: dict[str, LambdaForgeAPI] = {}

    def get(
        self,
        session_id: str,
        *,
        allowed_projects: frozenset[Path] | None = None,
    ) -> LambdaForgeAPI:
        with self._lock:
            api = self._sessions.get(session_id)
            if api is not None:
                if allowed_projects is not None and api.project_root not in allowed_projects:
                    raise AuthorizationError(
                        f"Session project root {api.project_root} is outside allowed_projects."
                    )
                return api
            if allowed_projects is not None and self._default_root not in allowed_projects:
                raise AuthorizationError(
                    "Session default project is outside allowed_projects; "
                    "select an authorized project via POST /api/v1/project/select."
                )
            api = LambdaForgeAPI(project_root=self._default_root)
            self._sessions[session_id] = api
            return api

    def select_project(self, session_id: str, root: str | Path) -> dict[str, Any]:
        target = Path(root).expanduser().resolve()
        if not target.exists():
            raise NotFoundError(f"Project directory does not exist: {target}")
        new_api = LambdaForgeAPI(project_root=target)
        with self._lock:
            self._sessions[session_id] = new_api
        return new_api.project_info()


class _ForgeRequestHandler(BaseHTTPRequestHandler):
    sessions: _SessionContextStore
    token_policy: APITokenPolicy

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length == 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValidationError("Request body exceeds 2 MiB API limit.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValidationError(f"Malformed JSON request body: {error}") from error
        if not isinstance(data, dict):
            raise ValidationError("JSON request body must be an object.")
        return data

    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = {k: v[0] for k, v in parse_qs(parsed.query).items() if v}
        if_none_match = self.headers.get("If-None-Match") or qs.get("if_none_match")

        try:
            if method == "GET":
                session_id, _, allowed_projects = self.token_policy.authorize(
                    self.headers.get("Authorization"), "READ"
                )
                api = self.sessions.get(session_id, allowed_projects=allowed_projects)
                self._handle_get(api, allowed_projects, path, qs, if_none_match)
            elif method == "POST":
                required = self._post_scope(path)
                session_id, _, allowed_projects = self.token_policy.authorize(
                    self.headers.get("Authorization"), required
                )
                body = self._read_json_body()
                self._handle_post(session_id, allowed_projects, path, body)
            else:
                self._send_json(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    {"error": {"code": "METHOD_NOT_ALLOWED", "message": f"Unsupported {method}"}},
                )
        except ForgeAPIError as error:
            self._send_json(error.status_code, error.to_dict())
        except Exception as error:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": {"code": "INTERNAL_ERROR", "message": str(error), "details": {}}},
            )

    @staticmethod
    def _post_scope(path: str) -> str:
        # Only non-code-executing static planning endpoints accept PLAN scope.
        # works/validate imports consumer Python and therefore requires OPERATE.
        if path in {
            "/api/v1/datasets/plan-placement",
            "/api/v1/transfers/plan",
        }:
            return "PLAN"
        return "OPERATE"

    def _handle_get(
        self,
        api: LambdaForgeAPI,
        allowed_projects: frozenset[Path] | None,
        path: str,
        qs: dict[str, str],
        if_none_match: str | None,
    ) -> None:
        if path == "/api/v1/capabilities":
            self._send_json(HTTPStatus.OK, api.capabilities())
        elif path == "/api/v1/project":
            self._send_json(HTTPStatus.OK, api.project_info())
        elif path.startswith("/api/v1/studies/series/"):
            self._send_json(
                HTTPStatus.OK, api.get_study_series(unquote(path.rsplit("/", 1)[-1]))
            )
        elif path == "/api/v1/clusters":
            self._send_json(HTTPStatus.OK, {"clusters": api.list_clusters()})
        elif path == "/api/v1/resources":
            self._send_json(HTTPStatus.OK, api.inspect_resources(qs.get("cluster")))
        elif path == "/api/v1/environments":
            requested_root = qs.get("project_root")
            if requested_root is not None and allowed_projects is not None:
                resolved_req = Path(requested_root).expanduser().resolve()
                if resolved_req not in allowed_projects:
                    raise AuthorizationError(
                        f"Session is not authorized to inspect environments for {resolved_req}."
                    )
            self._send_json(HTTPStatus.OK, api.inspect_environments(requested_root))
        elif path == "/api/v1/datasets":
            page = api.list_datasets(
                offset=int(qs.get("offset", "0")),
                limit=int(qs.get("limit", "50")),
            )
            self._send_json(HTTPStatus.OK, page.to_dict(), headers={"ETag": page.fingerprint})
        elif path == "/api/v1/artifacts":
            page = api.list_artifacts(
                kind=qs.get("kind"),
                owner=qs.get("owner"),
                endpoint=qs.get("endpoint"),
                offset=int(qs.get("offset", "0")),
                limit=int(qs.get("limit", "50")),
            )
            self._send_json(HTTPStatus.OK, page.to_dict(), headers={"ETag": page.fingerprint})
        elif path.startswith("/api/v1/artifacts/"):
            artifact_id = unquote(path.removeprefix("/api/v1/artifacts/"))
            self._send_json(HTTPStatus.OK, api.get_artifact(artifact_id))
        elif path.startswith("/api/v1/operations/"):
            op_id = unquote(path.removeprefix("/api/v1/operations/"))
            self._send_json(HTTPStatus.OK, api.get_operation(op_id).to_dict())
        elif path == "/api/v1/works":
            self._send_json(HTTPStatus.OK, {"works": api.discover_works(qs.get("root"))})
        elif path == "/api/v1/studies":
            page = api.query_studies(
                offset=int(qs.get("offset", "0")),
                limit=int(qs.get("limit", "50")),
                if_none_match=if_none_match,
            )
            self._send_json(HTTPStatus.OK, page.to_dict(), headers={"ETag": page.fingerprint})
        elif path == "/api/v1/studies/runs":
            selector = qs.get("selector", "")
            if not selector:
                raise ValidationError("Query parameter 'selector' is required.")
            query_dict: dict[str, Any] = dict(qs)
            if "descending" in qs:
                query_dict["descending"] = self._parse_strict_bool(
                    qs["descending"], field="descending"
                )
            if if_none_match:
                query_dict["if_none_match"] = if_none_match
            page = api.query_study_runs(selector, StudyQuery.from_mapping(query_dict))
            self._send_json(HTTPStatus.OK, page.to_dict(), headers={"ETag": page.fingerprint})
        elif path == "/api/v1/jobs":
            refresh = self._parse_strict_bool(qs.get("refresh", "false"), field="refresh")
            self._send_json(HTTPStatus.OK, {"jobs": api.list_jobs(refresh=refresh)})
        elif path == "/api/v1/health":
            refresh = self._parse_strict_bool(qs.get("refresh", "false"), field="refresh")
            self._send_json(HTTPStatus.OK, api.health_snapshot(refresh=refresh))
        else:
            raise NotFoundError(f"Unknown API endpoint: {path}")

    def _handle_post(
        self,
        session_id: str,
        allowed_projects: frozenset[Path] | None,
        path: str,
        body: dict[str, Any],
    ) -> None:
        if path == "/api/v1/project/select":
            root = body.get("root")
            if not root:
                raise ValidationError("Field 'root' is required.")
            resolved_target = Path(str(root)).expanduser().resolve()
            if allowed_projects is not None and resolved_target not in allowed_projects:
                raise AuthorizationError(
                    f"Session is not authorized to select project root {resolved_target}."
                )
            self._send_json(
                HTTPStatus.OK, self.sessions.select_project(session_id, resolved_target)
            )
            return

        api = self.sessions.get(session_id, allowed_projects=allowed_projects)
        if path == "/api/v1/works/validate":
            config_path = body.get("config_path")
            if not config_path:
                raise ValidationError("Field 'config_path' is required.")
            self._send_json(HTTPStatus.OK, api.validate_work_config(str(config_path)))
        elif path == "/api/v1/studies/extend":
            for key in ("study", "config_path"):
                if not isinstance(body.get(key), str) or not body[key]:
                    raise ValidationError(f"Field {key!r} is required and must be a string.")
            for key in ("plan_hash", "target", "code_policy"):
                if body.get(key) is not None and not isinstance(body[key], str):
                    raise ValidationError(f"Field {key!r} must be a string.")
            dry_run = body.get("dry_run", True)
            response = api.extend_study(
                body["study"], body["config_path"],
                dry_run=dry_run, plan_hash=body.get("plan_hash"), target=body.get("target"),
                code_policy=body.get("code_policy", "revisioned"),
                accept_code_change=body.get("accept_code_change", False),
                accept_operational_changes=body.get("accept_operational_changes", False),
            )
            self._send_json(
                HTTPStatus.ACCEPTED if not dry_run and response.get("created") else HTTPStatus.OK,
                response,
            )
        elif path == "/api/v1/studies/series/refresh":
            series_id = body.get("series_id")
            if not isinstance(series_id, str) or not series_id:
                raise ValidationError("Field 'series_id' is required and must be a string.")
            self._send_json(HTTPStatus.OK, api.refresh_study_series(series_id))
        elif path == "/api/v1/works/execute":
            config_path = body.get("config_path")
            if not config_path:
                raise ValidationError("Field 'config_path' is required.")
            status = api.execute_local_work(
                str(config_path),
                execution_root=body.get("execution_root"),
                rerun=bool(body.get("rerun", False)),
            )
            self._send_json(HTTPStatus.OK, status.to_dict())
        elif path == "/api/v1/works/submit":
            config_path = body.get("config_path")
            if not config_path:
                raise ValidationError("Field 'config_path' is required.")
            status = api.submit_local_work(
                str(config_path),
                execution_root=body.get("execution_root"),
                rerun=bool(body.get("rerun", False)),
            )
            self._send_json(HTTPStatus.ACCEPTED, status.to_dict())
        elif path.startswith("/api/v1/operations/") and path.endswith("/cancel"):
            op_id = unquote(
                path.removeprefix("/api/v1/operations/").removesuffix("/cancel").rstrip("/")
            )
            self._send_json(HTTPStatus.OK, api.cancel_operation(op_id).to_dict())
        elif path == "/api/v1/datasets/plan-placement":
            self._send_json(
                HTTPStatus.OK,
                api.plan_dataset_placement(
                    str(body.get("dataset_ref", "")),
                    target_cluster=str(body.get("target_cluster", "local")),
                ),
            )
        elif path == "/api/v1/artifacts/publish":
            self._send_json(
                HTTPStatus.CREATED,
                api.publish_artifact(
                    str(body.get("source", "")),
                    kind=str(body.get("kind", "output")),
                    owner=str(body.get("owner", "user")),
                    endpoint=str(body.get("endpoint", "local")),
                    artifact_id=body.get("artifact_id"),
                    retention=str(body.get("retention", "durable")),
                    provenance=body.get("provenance"),
                    dependencies=tuple(body.get("dependencies", ())),
                ),
            )
        elif path == "/api/v1/transfers/plan":
            self._send_json(
                HTTPStatus.OK,
                api.plan_transfer(
                    str(body.get("artifact_id", "")),
                    destination_endpoint=str(body.get("destination_endpoint", "")),
                    destination_path=str(body.get("destination_path", "")),
                    preferred_source_endpoint=body.get("preferred_source_endpoint"),
                    allow_relay=bool(body.get("allow_relay", False)),
                ),
            )
        elif path == "/api/v1/transfers/execute":
            self._send_json(
                HTTPStatus.OK,
                api.execute_transfer(
                    str(body.get("artifact_id", "")),
                    destination_endpoint=str(body.get("destination_endpoint", "")),
                    destination_path=str(body.get("destination_path", "")),
                    preferred_source_endpoint=body.get("preferred_source_endpoint"),
                    allow_relay=bool(body.get("allow_relay", False)),
                ),
            )
        elif path == "/api/v1/jobs/cancel":
            job_id = str(body.get("job_id", ""))
            if not job_id:
                raise ValidationError("Field 'job_id' is required.")
            self._send_json(HTTPStatus.OK, api.cancel_job(job_id))
        else:
            raise NotFoundError(f"Unknown API endpoint: {path}")

    @staticmethod
    def _parse_strict_bool(raw: str, *, field: str) -> bool:
        lowered = raw.strip().lower()
        if lowered in {"true", "1"}:
            return True
        if lowered in {"false", "0"}:
            return False
        raise ValidationError(f"Invalid boolean for {field!r}: {raw!r}. Use 'true' or 'false'.")

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")


class LambdaForgeHTTPServer:
    """Managed authenticated, session-isolated loopback HTTP server."""

    def __init__(
        self,
        api: LambdaForgeAPI,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token_policy: APITokenPolicy | None = None,
    ) -> None:
        if host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing to bind LambdaForgeHTTPServer to non-loopback host {host!r}. "
                "Only loopback addresses (127.0.0.1, ::1, localhost) are supported."
            )
        self.api = api
        self._sessions = _SessionContextStore(api._project.root)
        if token_policy is None:
            self.default_token: str | None = secrets.token_urlsafe(32)
            self.token_policy = APITokenPolicy({self.default_token: VALID_SCOPES})
        else:
            self.default_token = None
            self.token_policy = token_policy

        handler_cls = type(
            "BoundForgeRequestHandler",
            (_ForgeRequestHandler,),
            {"sessions": self._sessions, "token_policy": self.token_policy},
        )
        self._server = ThreadingHTTPServer((host, port), handler_cls)
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="lambdaforge-http-api",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> LambdaForgeHTTPServer:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
