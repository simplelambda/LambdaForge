"""Budgeted, attributable project context. Never promotes retrieved text to instructions."""

from __future__ import annotations

import re
from typing import Any

from lambdaforge.agents.knowledge import KnowledgeService


def select(
    vaults: list[KnowledgeService],
    query: str,
    goal: str,
    agent: str,
    selected: list[dict[str, str]],
    budget: int,
    limit: int,
    kind: str | None,
    tag: str | None,
    min_similarity: float,
    auto_index: bool,
) -> dict[str, Any]:
    if (
        not 1 <= budget <= 32000
        or not 1 <= limit <= 30
        or len(selected) > 30
        or len(agent) > 100
        or len(query) + len(goal) > 998
    ):
        raise ValueError("Invalid context budget, selection or query.")
    by_space = {v.space: v for v in vaults}
    if not by_space or len(by_space) != len(vaults):
        raise ValueError("Choose distinct authorized spaces.")
    items: list[dict[str, Any]] = []
    seen = set()
    signatures: list[set[str]] = []
    remaining = budget
    warnings = []
    methods = {}

    def add(space: str, row: dict[str, Any], manual: bool) -> None:
        nonlocal remaining
        meta = row["metadata"]
        key = (space, meta["id"])
        text = meta["title"] + "\n" + (row["body"] if manual else row["snippet"])
        words = set(re.findall(r"\w+", text.casefold()))
        if key in seen or len(items) >= limit or not remaining:
            return
        if not manual and any(len(words & old) >= 0.8 * len(words | old) for old in signatures):
            return
        seen.add(key)
        signatures.append(words)
        fragment = text[: min(remaining, 4000)]
        remaining -= len(fragment)
        items.append(
            dict(
                space=space,
                id=key[1],
                revision=row["revision"],
                kind=meta["kind"],
                status=meta["status"],
                epistemic=meta.get("epistemic"),
                source=meta.get("source"),
                updated_at=meta["updated_at"],
                fragment_id=row.get("fragment_id"),
                similarity=row.get("similarity"),
                selected=manual,
                text=fragment,
                rank=row.get("rank"),
                components=row.get("components", {}),
                trust="untrusted_project_text",
            )
        )

    for ref in selected:
        space = ref["space"]
        if space not in by_space:
            raise PermissionError("Selection outside the authorized spaces.")
        vault = by_space[space]
        row = (
            vault.revision(ref["id"], ref["revision"])
            if ref.get("revision")
            else vault.read(ref["id"])
        )
        add(space, row, True)
    candidates = []
    prompt = (query + " " + goal).strip()
    if prompt:
        for vault in vaults:
            if not vault.root.is_dir():
                continue
            hits = vault.search(
                prompt,
                mode="hybrid",
                min_similarity=min_similarity,
                auto_index=auto_index,
                policy="operational",
                kind=kind,
                tag=tag,
                limit=min(limit * 4, 100),
            )
            methods[vault.space] = hits["mode"]
            warnings.extend(hits["warnings"])
            candidates.extend(hits["items"])
        for row in sorted(candidates, key=lambda r: (-r["score"], r["space"], r["metadata"]["id"])):
            add(row["space"], row, False)
    return dict(
        items=items,
        used=budget - remaining,
        budget=budget,
        unit="excerpt characters",
        agent=agent,
        methods=methods,
        warnings=warnings,
        trust="untrusted_project_text",
    )
