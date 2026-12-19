"""Typed immutable request and response contracts for LambdaForge public APIs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict


class StudyExtensionPlan(TypedDict):
    """Public preview fields; additive native evidence fields may also be present."""

    study_extension_plan_version: int
    study_series_id: str
    origin_execution_id: str
    target: str
    plan_hash: str
    comparison: dict[str, Any]
    required_approvals: dict[str, bool]
    code_compatibility: dict[str, Any]
    budget: dict[str, Any]
    apply_supported: bool


class _StudyExtensionOutcome(TypedDict):
    study_series_id: str
    state: str
    created: bool


class StudyExtensionReceipt(_StudyExtensionOutcome, total=False):
    """Native submission receipt. No-op receipts deliberately have no Job."""

    request_id: str
    revision: int
    job_id: str
    job: dict[str, Any]


def compute_fingerprint(payload: Any) -> str:
    """Compute a stable SHA-256 fingerprint for unchanged/ETag responses."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class PageResponse:
    """Bounded, paginated API response with stable cursor and unchanged-state fingerprint."""

    items: tuple[dict[str, Any], ...]
    total: int
    offset: int
    limit: int
    fingerprint: str
    unchanged: bool = False
    next_cursor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [] if self.unchanged else [dict(item) for item in self.items],
            "total": self.total,
            "offset": self.offset,
            "limit": self.limit,
            "next_cursor": self.next_cursor,
            "fingerprint": self.fingerprint,
            "unchanged": self.unchanged,
        }


@dataclass(frozen=True, slots=True)
class StudyQuery:
    """Typed query for bounded filtering, sorting, pagination and field selection."""

    status: str | None = None
    metric: str | None = None
    min_metric: float | None = None
    max_metric: float | None = None
    sort_by: str | None = None
    descending: bool = False
    offset: int = 0
    limit: int = 50
    fields: tuple[str, ...] = ()
    if_none_match: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> StudyQuery:
        raw_fields = data.get("fields", ())
        if isinstance(raw_fields, str):
            fields = tuple(part.strip() for part in raw_fields.split(",") if part.strip())
        elif isinstance(raw_fields, Sequence):
            fields = tuple(str(part).strip() for part in raw_fields if str(part).strip())
        else:
            fields = ()
        return cls(
            status=str(data["status"]) if data.get("status") else None,
            metric=str(data["metric"]) if data.get("metric") else None,
            min_metric=float(data["min_metric"]) if data.get("min_metric") is not None else None,
            max_metric=float(data["max_metric"]) if data.get("max_metric") is not None else None,
            sort_by=str(data["sort_by"]) if data.get("sort_by") else None,
            descending=bool(data.get("descending", False)),
            offset=max(0, int(data.get("offset", 0))),
            limit=max(1, min(500, int(data.get("limit", 50)))),
            fields=fields,
            if_none_match=str(data["if_none_match"]) if data.get("if_none_match") else None,
        )


@dataclass(frozen=True, slots=True)
class OperationStatus:
    """Typed status of a synchronous or long-running domain operation."""

    operation_id: str
    kind: str
    state: str
    progress: float | None = None
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": self.kind,
            "state": self.state,
            "progress": self.progress,
            "message": self.message,
            "result": dict(self.result),
            "error": dict(self.error) if self.error is not None else None,
        }
