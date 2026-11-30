"""Validate serialized event forests before constructing their query index."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .Branch import Branch
from .MergeEvent import MergeEvent


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Tree levels, weights and masses must be finite numbers.")
    return float(value)


def _index(value: Any, limit: int) -> int:
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("Tree index outside the persisted hierarchy.")
    return value


def _indices(values: Any, limit: int) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("Tree indices must be a sequence.")
    result = tuple(_index(value, limit) for value in values)
    if len(set(result)) != len(result):
        raise ValueError("Repeated indices in the tree.")
    return result


def decode_tree(
    document: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[Branch, ...],
    tuple[MergeEvent, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
]:
    keys = {"schema", "values", "vertex_weights", "branches", "events", "roots"}
    if (
        not isinstance(document, Mapping)
        or set(document) != keys
        or document["schema"] != "lambdaforge-superlevel-merge-tree:1"
        or not all(isinstance(document[key], (tuple, list)) for key in keys - {"schema"})
    ):
        raise ValueError("Unknown or malformed portable merge tree format.")
    values = np.array([_number(value) for value in document["values"]], dtype=float)
    weights = np.array([_number(value) for value in document["vertex_weights"]], dtype=float)
    if (
        not values.size
        or values.shape != weights.shape
        or (weights < 0).any()
        or not math.isfinite(float(weights.sum()))
        or not weights.sum() > 0
    ):
        raise ValueError("Invalid merge tree vertex weights.")
    events: list[MergeEvent] = []
    branches: list[Branch] = []
    parent_events: set[int] = set()
    seen_vertices: set[int] = set()
    histories: list[list[int]] = [[] for _ in document["branches"]]
    deaths: dict[int, int] = {}
    for index, row in enumerate(document["events"]):
        if not isinstance(row, Mapping) or set(row) != {
            "level",
            "added_vertices",
            "children",
            "branch",
            "mass",
        }:
            raise ValueError("Malformed merge tree event.")
        children = _indices(row["children"], index)
        vertices = _indices(row["added_vertices"], len(values))
        branch = _index(row["branch"], len(histories))
        level, mass = _number(row["level"]), _number(row["mass"])
        if (
            not vertices
            or seen_vertices.intersection(vertices)
            or parent_events.intersection(children)
            or any(events[child].level <= level for child in children)
            or any(values[key] != level for key in vertices)
            or (events and events[-1].level < level)
        ):
            raise ValueError("Invalid merge tree event ordering or ownership.")
        expected_mass = float(weights[list(vertices)].sum()) + sum(
            events[child].mass for child in children
        )
        if not math.isclose(mass, expected_mass, rel_tol=1e-12):
            raise ValueError("Invalid merge tree event mass.")
        incoming = tuple(events[child].branch for child in children)
        if (
            len(incoming) != len(set(incoming))
            or any(dead in deaths for dead in incoming)
            or (children and branch not in incoming)
            or (not children and histories[branch])
        ):
            raise ValueError("Invalid merge tree branch lifetime.")
        deaths.update({child: index for child in incoming if child != branch})
        histories[branch].append(index)
        seen_vertices.update(vertices)
        parent_events.update(children)
        events.append(MergeEvent(level, vertices, children, branch, mass))
    roots = _indices(document["roots"], len(events))
    if len(seen_vertices) != len(values) or set(roots) != set(range(len(events))) - parent_events:
        raise ValueError("Incomplete merge forest vertex or root coverage.")

    descendants: list[set[int]] = [set() for _ in histories]
    for loser, death in deaths.items():
        descendants[events[death].branch].add(loser)
    for index, row in enumerate(document["branches"]):
        if (
            not histories[index]
            or not isinstance(row, Mapping)
            or set(row)
            != {"id", "birth_vertices", "birth", "death", "parent", "children", "merge_event"}
            or _index(row["id"], len(histories)) != index
        ):
            raise ValueError("Malformed merge tree branch.")
        birth = events[histories[index][0]]
        death_index = deaths.get(index)
        death_level = None if death_index is None else events[death_index].level
        parent = None if death_index is None else events[death_index].branch
        children = _indices(row["children"], len(histories))
        if (
            _indices(row["birth_vertices"], len(values)) != birth.added_vertices
            or _number(row["birth"]) != birth.level
            or row["death"] != death_level
            or row["merge_event"] != death_index
            or row["parent"] != parent
            or set(children) != descendants[index]
        ):
            raise ValueError("Merge tree branch metadata disagrees with its events.")
        branches.append(
            Branch(
                index, birth.added_vertices, birth.level, death_level, parent, children, death_index
            )
        )
    return values, weights, tuple(branches), tuple(events), roots, tuple(map(tuple, histories))
