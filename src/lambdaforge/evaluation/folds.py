"""Frozen, group-disjoint cross-validation plans over exact member IDs."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Any

from lambdaforge.data.index import DatasetMember
from lambdaforge.ImmutableJson import FrozenJsonMapping

Category = str | int | bool | None


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(data.encode()).hexdigest()


def _ids(values: Iterable[str]) -> tuple[str, ...]:
    ids = tuple(values)
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("CV requires nonempty string member IDs.")
    if len(ids) != len(set(ids)):
        raise ValueError("CV requires unique member IDs.")
    return tuple(sorted(ids))


def _partition_number(value: Any) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        number = int(value)
        if str(number) == value:
            return number
    raise ValueError("Index fold values must be integers or canonical zero-based decimal strings.")


@dataclass(frozen=True, slots=True)
class Fold:
    number: int
    train: tuple[str, ...]
    evaluation: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FoldPlan:
    """Portable membership. Groups store canonical connected-component IDs."""

    assignment: Mapping[str, int]
    groups: Mapping[str, str]
    n_splits: int
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        ids = _ids(self.assignment)
        if type(self.n_splits) is not int or not 2 <= self.n_splits <= len(ids):
            raise ValueError("CV requires at least two nonempty folds.")
        if self.groups.keys() != self.assignment.keys():
            raise ValueError("CV group membership must describe exactly the planned members.")
        owners: dict[str, int] = {}
        for key in ids:
            fold = self.assignment[key]
            group = self.groups[key]
            if type(fold) is not int or not 0 <= fold < self.n_splits:
                raise ValueError("Fold IDs must be zero-based integers.")
            if not isinstance(group, str) or not group.strip():
                raise ValueError("Group IDs must be nonempty strings.")
            if owners.setdefault(group, fold) != fold:
                raise ValueError(f"Group {group!r} spans evaluation folds.")
        if len(set(self.assignment.values())) != self.n_splits:
            raise ValueError("CV requires at least two nonempty folds and no empty fold.")
        for name in ("assignment", "groups", "provenance"):
            object.__setattr__(self, name, FrozenJsonMapping(getattr(self, name)))
        _ = self.identity  # Reject non-portable provenance.

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "lambdaforge-cv-folds:1",
            "n_splits": self.n_splits,
            "assignment": dict(self.assignment),
            "groups": dict(self.groups),
            "provenance": dict(self.provenance),
        }

    @property
    def identity(self) -> str:
        return _digest(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        return {**payload, "identity": _digest(payload)}

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, expected_members: Iterable[str] | None = None
    ) -> FoldPlan:
        fields = {"schema", "assignment", "groups", "n_splits", "provenance", "identity"}
        if not isinstance(value, Mapping) or set(value) != fields:
            raise ValueError("Invalid CV plan fields.")
        if value["schema"] != "lambdaforge-cv-folds:1" or not all(
            isinstance(value[field], Mapping) for field in ("assignment", "groups", "provenance")
        ):
            raise ValueError("Invalid CV plan schema.")
        result = cls(value["assignment"], value["groups"], value["n_splits"], value["provenance"])
        if result.identity != value["identity"]:
            raise ValueError("CV plan identity differs from its membership or provenance.")
        if expected_members is not None and _ids(expected_members) != tuple(
            sorted(result.assignment)
        ):
            raise ValueError("CV plan does not match the current dataset members.")
        return result

    @classmethod
    def read(cls, path: str | Path, *, expected_members: Iterable[str] | None = None) -> FoldPlan:
        return cls.from_dict(
            json.loads(Path(path).read_text("utf-8")), expected_members=expected_members
        )

    @classmethod
    def from_members(
        cls,
        members: Iterable[DatasetMember],
        *,
        fold_key: str = "fold",
        group_key: str | None = None,
    ) -> FoldPlan:
        """Read frozen partitions, optionally checking groups in the same partition map."""
        rows = tuple(members)
        ids = _ids(row.member_id for row in rows)
        for row in rows:
            for field in (fold_key, group_key):
                if field is not None and field not in row.partitions:
                    raise ValueError(f"CV member {row.member_id!r} lacks partition {field!r}.")
        assignment = {row.member_id: _partition_number(row.partitions[fold_key]) for row in rows}
        groups = (
            {row.member_id: row.partitions[group_key] for row in rows}
            if group_key is not None
            else {key: key for key in ids}
        )
        folds = set(assignment.values())
        return cls(
            assignment, groups, len(folds), {"source": "dataset-index", "fold_key": fold_key}
        )

    def annotate(
        self,
        members: Iterable[DatasetMember],
        *,
        fold_key: str = "fold",
        group_key: str = "cv_group",
    ) -> tuple[DatasetMember, ...]:
        """Return new index records, without rewriting a published dataset in place."""
        rows = tuple(members)
        if fold_key == group_key or not fold_key.strip() or not group_key.strip():
            raise ValueError("CV needs distinct nonempty fold and group partition keys.")
        if _ids(row.member_id for row in rows) != tuple(sorted(self.assignment)):
            raise ValueError("CV plan does not match the dataset members.")
        annotated = []
        for row in rows:
            values = {
                fold_key: self.assignment[row.member_id],
                group_key: self.groups[row.member_id],
            }
            if (
                fold_key in row.partitions
                and _partition_number(row.partitions[fold_key]) != self.assignment[row.member_id]
            ) or (group_key in row.partitions and row.partitions[group_key] != values[group_key]):
                raise ValueError(f"Conflicting existing CV partition for {row.member_id!r}.")
            annotated.append(replace(row, partitions={**values, **row.partitions}))
        return tuple(annotated)

    def fold(self, number: int) -> Fold:
        if type(number) is not int or not 0 <= number < self.n_splits:
            raise ValueError("Select a valid zero-based fold.")
        ids = sorted(self.assignment)
        return Fold(
            number,
            tuple(key for key in ids if self.assignment[key] != number),
            tuple(key for key in ids if self.assignment[key] == number),
        )


def plan_folds(
    members: Iterable[str],
    *,
    n_splits: int = 5,
    seed: int = 0,
    groups: Mapping[str, str] | None = None,
    must_link: Iterable[tuple[str, str]] = (),
    strata: Mapping[str, Mapping[str, Category]] | None = None,
    balance: Mapping[str, Mapping[str, Category]] | None = None,
    size_slack: int | None = None,
    require_coverage: bool = False,
    time_limit: float = 30.0,
    node_limit: int | None = None,
) -> FoldPlan:
    """Assign whole components. Balance named categories without assuming task semantics.

    `strata[member][channel]` is categorical or null (unobserved). Multiple binary columns
    are independent labels; one categorical column is multiclass. `balance` columns are soft
    only (e.g. sites, label combinations or explicitly chosen regression bins).
    """
    ids = _ids(members)
    if (
        type(n_splits) is not int
        or not 2 <= n_splits <= len(ids)
        or type(seed) is not int
        or seed < 0
        or (size_slack is not None and (type(size_slack) is not int or size_slack < 0))
        or not math.isfinite(time_limit)
        or time_limit <= 0
        or (node_limit is not None and (type(node_limit) is not int or node_limit < 1))
        or type(require_coverage) is not bool
    ):
        raise ValueError("Invalid CV fold count, seed, size tolerance, or solver budget.")
    if require_coverage and not strata:
        raise ValueError("Coverage requires explicit strata.")
    parent = dict(zip(ids, ids, strict=True))

    def root(key: str) -> str:
        if key not in parent:
            raise ValueError(f"Unknown CV member {key!r}.")
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def merge(left: str, right: str) -> None:
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    known: dict[str, str] = {}
    for key, group in (groups or {}).items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Group IDs must be nonempty strings.")
        merge(key, known.setdefault(group, key))
    for left, right in must_link:
        merge(left, right)
    component_ids = {key: root(key) for key in ids}
    components: dict[str, list[str]] = {}
    for key, component in component_ids.items():
        components.setdefault(component, []).append(key)
    if len(components) < n_splits:
        raise ValueError("Too few independent groups for the requested number of folds.")

    def columns(table: Mapping[str, Mapping[str, Category]] | None) -> dict[str, list[str]]:
        if table is None:
            return {}
        if set(table) != set(ids):
            raise ValueError("Each balancing table must describe exactly the planned members.")
        result: dict[str, list[str]] = {}
        fields = set(table[ids[0]])
        for key in ids:
            if set(table[key]) != fields:
                raise ValueError(
                    "Each sample must declare the same channels; use null for missing."
                )
            for name, value in table[key].items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("CV channel names must be nonempty strings.")
                if value is not None:
                    if type(value) not in {str, bool, int}:
                        raise ValueError(
                            "Strata must be categorical; bin continuous values explicitly."
                        )
                    token = json.dumps([name, value], separators=(",", ":"))
                    result.setdefault(token, []).append(key)
        return result

    hard, soft = columns(strata), columns(balance)
    components_list = list(components.values())
    low = max(1, len(ids) // n_splits - size_slack) if size_slack is not None else 1
    high = math.ceil(len(ids) / n_splits) + size_slack if size_slack is not None else len(ids)
    provenance: dict[str, Any] = {
        "seed": seed,
        "size_slack": size_slack,
        "require_coverage": require_coverage,
        "source_identity": _digest(
            {"ids": ids, "components": component_ids, "strata": strata, "balance": balance}
        ),
    }
    if hard or soft or size_slack is not None:
        from lambdaforge.evaluation.group_assignment import solve_assignment

        tallies = [
            Counter(component_ids[key] for key in table[token])
            for table in (hard, soft)
            for token in sorted(table)
        ]
        vectors = [
            [len(rows), *(tally.get(rows[0], 0) for tally in tallies)] for rows in components_list
        ]
        assigned, diagnostic = solve_assignment(
            vectors,
            n_splits,
            len(hard),
            low,
            high,
            seed,
            require_coverage,
            time_limit=time_limit,
            node_limit=node_limit,
        )
        provenance.update(diagnostic)
    else:
        # No extra dependency or combinatorial solve for ordinary group K-fold.
        order = list(range(len(components_list)))
        Random(seed).shuffle(order)
        order.sort(key=lambda index: -len(components_list[index]))
        sizes = [0] * n_splits
        assigned = [0] * len(order)
        for index in order:
            fold = min(range(n_splits), key=sizes.__getitem__)
            assigned[index] = fold
            sizes[fold] += len(components_list[index])
        provenance["method"] = "greedy-group-size"
    assignment = {
        key: fold for rows, fold in zip(components_list, assigned, strict=True) for key in rows
    }
    provenance["support"] = [
        [
            {
                "channel": json.loads(token)[0],
                "class": json.loads(token)[1],
                "evaluation": sum(assignment[key] == fold for key in hard[token]),
                "total": len(hard[token]),
            }
            for token in sorted(hard)
        ]
        for fold in range(n_splits)
    ]
    return FoldPlan(assignment, component_ids, n_splits, provenance)
