"""Bounded metadata-only predicates and facets for logical dataset members."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from operator import ge, gt, le, lt
from typing import Any

from lambdaforge.controlplane.SecretRedactor import SecretRedactor

_MISSING = object()
SCOPES = frozenset({"partitions", "targets", "metadata", "display"})
OPERATORS = frozenset(
    {"eq", "ne", "in", "not_in", "contains", "gt", "gte", "lt", "lte", "exists", "missing"}
)


def scalar(value: Any) -> bool:
    """Only finite JSON scalar values belong in bounded facet menus."""
    return (
        value is None
        or (type(value) is str and len(value) <= 512)
        or type(value) in (bool, int)
        or type(value) is float
        and math.isfinite(value)
    )


def equal(left: Any, right: Any) -> bool:
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    return left == right


class MemberFilters:
    """Validate conjunctive predicates once; missing labels never become negatives."""

    def __init__(self, filters: Sequence[Mapping[str, Any]] | None = None):
        if filters is None:
            filters = []
        if not isinstance(filters, (list, tuple)) or len(filters) > 16:
            raise ValueError("Dataset member filters require at most 16 predicates.")
        self.predicates: list[tuple[str, str, str, Any]] = []
        for item in filters:
            if not isinstance(item, Mapping) or set(item) - {"field", "operator", "value"}:
                raise ValueError("Invalid dataset member predicate.")
            field = item.get("field", "")
            if not isinstance(field, str) or len(field) > 256 or "." not in field:
                raise ValueError("Member filters require a scope.field name.")
            scope, key = field.split(".", 1)
            operator = item.get("operator", "eq")
            if (
                scope not in SCOPES
                or not key
                or not isinstance(operator, str)
                or operator not in OPERATORS
                or SecretRedactor.is_secret_key(key)
            ):
                raise ValueError("Unsupported member filter field or operator.")
            value = item.get("value")
            if operator in {"in", "not_in"}:
                if (
                    not isinstance(value, (list, tuple))
                    or not 1 <= len(value) <= 100
                    or not all(scalar(v) for v in value)
                ):
                    raise ValueError("Membership filters require 1 to 100 JSON scalar values.")
            elif operator not in {"exists", "missing"} and not scalar(value):
                raise ValueError("Dataset member filters require finite JSON scalar values.")
            if operator in {"gt", "gte", "lt", "lte"} and (
                type(value) not in (int, float) or type(value) is float and not math.isfinite(value)
            ):
                raise ValueError("Ordered member filters require finite numbers.")
            if isinstance(value, str) and len(value) > 512:
                raise ValueError("Dataset member filter text exceeds 512 characters.")
            self.predicates.append((scope, key, operator, value))

    def matches(self, member: Any) -> bool:
        for scope, key, operator, expected in self.predicates:
            actual = getattr(member, scope).get(key, _MISSING)
            if operator == "exists":
                match = actual is not _MISSING
            elif operator == "missing":
                match = actual is _MISSING
            elif actual is _MISSING:
                match = False
            elif actual is None and operator in {"ne", "not_in"}:
                match = False
            elif operator == "eq":
                match = equal(actual, expected)
            elif operator == "ne":
                match = not equal(actual, expected)
            elif operator == "in":
                match = any(equal(actual, value) for value in expected)
            elif operator == "not_in":
                match = not any(equal(actual, value) for value in expected)
            elif operator == "contains":
                match = (
                    isinstance(actual, str)
                    and isinstance(expected, str)
                    and expected.casefold() in actual.casefold()
                )
            elif (
                type(actual) not in (int, float)
                or type(actual) is float
                and not math.isfinite(actual)
            ):
                match = False
            else:
                match = {"gt": gt, "gte": ge, "lt": lt, "lte": le}[operator](actual, expected)
            if not match:
                return False
        return True


class MemberFacets:
    """Bounded scalar domains across the full index, independent of the selected page."""

    def __init__(self):
        self.fields: dict[str, dict[str, Any]] = {}
        self.truncated = False
        self.member_count = 0

    def add(self, member: Any) -> None:
        self.member_count += 1
        for scope in ("partitions", "targets", "metadata"):
            for key, value in getattr(member, scope).items():
                if not scalar(value) or SecretRedactor.is_secret_key(key):
                    continue
                field = scope + "." + key
                if len(field) > 256 or isinstance(value, str) and len(value) > 256:
                    continue
                if field not in self.fields and len(self.fields) >= 64:
                    self.truncated = True
                    continue
                item = self.fields.setdefault(
                    field, {"field": field, "values": {}, "truncated": False}
                )
                encoded = json.dumps(
                    int(value) if type(value) is float and value.is_integer() else value,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                if encoded not in item["values"] and len(item["values"]) >= 64:
                    item["truncated"] = True
                    continue
                bucket = item["values"].setdefault(encoded, {"value": value, "count": 0})
                bucket["count"] += 1

    def view(self) -> dict[str, Any]:
        return {
            "fields": [
                {**item, "values": [item["values"][key] for key in sorted(item["values"])]}
                for _, item in sorted(self.fields.items())
            ],
            "truncated": self.truncated,
            "member_count": self.member_count,
        }
