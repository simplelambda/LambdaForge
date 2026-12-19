"""Minimal reference HTTP client consuming only public LambdaForge /api/v1 endpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from lambdaforge.api.errors import ForgeAPIError


class LambdaForgeHTTPClient:
    """Reference external client for LambdaForge Studio and third-party tools.

    Never reads private framework directories and never invokes CLI subprocesses.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = float(timeout)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if params:
            filtered = {k: str(v) for k, v in params.items() if v is not None}
            if filtered:
                url = f"{url}?{urlencode(filtered)}"
        req_headers = {"Accept": "application/json"}
        if self.token:
            req_headers["Authorization"] = f"Bearer {self.token}"
        req_headers.update(headers or {})
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, sort_keys=True).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=req_headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return dict(json.loads(response.read().decode("utf-8")))
        except HTTPError as error:
            raw = error.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                err = parsed.get("error", {})
                raise ForgeAPIError(
                    str(err.get("message", raw)),
                    code=str(err.get("code", "HTTP_ERROR")),
                    status_code=int(error.code),
                    details=err.get("details") if isinstance(err.get("details"), Mapping) else {},
                ) from error
            except json.JSONDecodeError:
                raise ForgeAPIError(raw, code="HTTP_ERROR", status_code=int(error.code)) from error

    def capabilities(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/capabilities")

    def project_info(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/project")

    def select_project(self, root: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/project/select", body={"root": root})

    def list_clusters(self) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/v1/clusters").get("clusters", []))

    def inspect_resources(self, cluster: str | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/resources", params={"cluster": cluster})

    def inspect_environments(self, project_root: str | None = None) -> dict[str, Any]:
        return self._request("GET", "/api/v1/environments", params={"project_root": project_root})

    def list_datasets(self, *, offset: int = 0, limit: int = 50) -> dict[str, Any]:
        return self._request("GET", "/api/v1/datasets", params={"offset": offset, "limit": limit})

    def discover_works(self, root: str | None = None) -> list[dict[str, Any]]:
        return list(self._request("GET", "/api/v1/works", params={"root": root}).get("works", []))

    def validate_work_config(self, config_path: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/works/validate", body={"config_path": config_path})

    def extend_study(
        self,
        study: str,
        config_path: str,
        *,
        dry_run: bool = True,
        plan_hash: str | None = None,
        target: str | None = None,
        code_policy: str = "revisioned",
        accept_code_change: bool = False,
        accept_operational_changes: bool = False,
    ) -> dict[str, Any]:
        """Preview or submit an explicitly approved Study extension."""
        return self._request(
            "POST", "/api/v1/studies/extend",
            body={
                "study": study, "config_path": config_path, "dry_run": dry_run,
                "plan_hash": plan_hash, "target": target, "code_policy": code_policy,
                "accept_code_change": accept_code_change,
                "accept_operational_changes": accept_operational_changes,
            },
        )

    def get_study_series(self, series_id: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/studies/series/" + quote(series_id, safe=""))

    def refresh_study_series(self, series_id: str) -> dict[str, Any]:
        return self._request(
            "POST", "/api/v1/studies/series/refresh", body={"series_id": series_id}
        )

    def execute_local_work(
        self,
        config_path: str,
        *,
        execution_root: str | None = None,
        rerun: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/works/execute",
            body={"config_path": config_path, "execution_root": execution_root, "rerun": rerun},
        )

    def submit_local_work(
        self,
        config_path: str,
        *,
        execution_root: str | None = None,
        rerun: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/works/submit",
            body={"config_path": config_path, "execution_root": execution_root, "rerun": rerun},
        )

    def get_operation(self, operation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/operations/{quote(operation_id, safe='')}")

    def list_artifacts(self, *, offset: int = 0, limit: int = 50) -> dict[str, Any]:
        return self._request("GET", "/api/v1/artifacts", params={"offset": offset, "limit": limit})

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/artifacts/{quote(artifact_id, safe='')}")

    def query_studies(
        self,
        *,
        offset: int = 0,
        limit: int = 50,
        if_none_match: str | None = None,
    ) -> dict[str, Any]:
        headers = {"If-None-Match": if_none_match} if if_none_match else None
        return self._request(
            "GET",
            "/api/v1/studies",
            params={"offset": offset, "limit": limit},
            headers=headers,
        )

    def query_study_runs(
        self,
        selector: str,
        *,
        status: str | None = None,
        metric: str | None = None,
        min_metric: float | None = None,
        max_metric: float | None = None,
        sort_by: str | None = None,
        descending: bool = False,
        offset: int = 0,
        limit: int = 50,
        fields: Sequence[str] = (),
        if_none_match: str | None = None,
    ) -> dict[str, Any]:
        headers = {"If-None-Match": if_none_match} if if_none_match else None
        return self._request(
            "GET",
            "/api/v1/studies/runs",
            params={
                "selector": selector,
                "status": status,
                "metric": metric,
                "min_metric": min_metric,
                "max_metric": max_metric,
                "sort_by": sort_by,
                "descending": str(descending).lower(),
                "offset": offset,
                "limit": limit,
                "fields": ",".join(fields) if fields else None,
            },
            headers=headers,
        )

    def list_jobs(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        return list(
            self._request("GET", "/api/v1/jobs", params={"refresh": str(refresh).lower()}).get(
                "jobs", []
            )
        )

    def health_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health", params={"refresh": str(refresh).lower()})
