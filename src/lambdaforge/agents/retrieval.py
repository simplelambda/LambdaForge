"""Stable global reciprocal rank fusion over bounded project vaults."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from lambdaforge.agents import semantic
from lambdaforge.agents.embeddings import BatchEncoder, EmbeddingConfig, resolve


def retrieve(
    db: sqlite3.Connection,
    *,
    query: str,
    match: str,
    mode: str,
    config: EmbeddingConfig,
    encoder: semantic.Encoder | None,
    model: str,
    where: str,
    args: list[Any],
    offset: int,
    limit: int,
    warnings: list[str],
    space: str,
    auto_index: bool,
    min_similarity: float,
) -> dict[str, Any]:
    requested = mode
    key = config.fingerprint
    scores = {}
    error = None
    if match and mode != "text":
        try:
            encode: BatchEncoder
            if encoder is not None:
                key = "custom:v2:" + config.fingerprint + ":" + model

                def batch(texts: list[str]) -> list[Any]:
                    assert encoder is not None
                    return [encoder(t) for t in texts]

                encode = batch
            else:
                encode = resolve(config)
            if auto_index:
                semantic.build(db, config, encode, key, legacy=bool(encoder))
            missing = db.execute(
                """SELECT 1 FROM notes n WHERE NOT EXISTS (SELECT 1 FROM
               vector_docs d WHERE d.id=n.id AND d.revision=n.revision AND model=?) LIMIT 1""",
                (key,),
            ).fetchone()
            if missing:
                error = "INDEX_STALE"
                raise ValueError("Reindex before searching.")
            ranked = semantic.rank(db, query, where, args, encode, config, key, bool(encoder))
            scores = {k: v for k, v in ranked.items() if v[0] >= min_similarity}
        except Exception:
            warnings.append("Local embeddings unavailable. Showing text matches.")
            error = error or "PROVIDER_UNREACHABLE"
            mode = "text"
    components: dict[str, dict[str, int]] = {}
    excerpts: dict[str, str] = {}
    if match and mode != "semantic":
        clause = where + (" AND " if where else " WHERE ") + "search MATCH ?"
        rows = db.execute(
            """SELECT n.id,snippet(search,2,'','','…',40) AS excerpt
              FROM notes n JOIN search ON search.id=n.id"""
            + clause
            + " ORDER BY bm25(search,0,4,1),n.id",
            (*args, match),
        )
        for pos, row in enumerate(rows, 1):
            components[row[0]] = {"lexical": pos}
            excerpts[row[0]] = row[1]
        if mode == "hybrid":
            clause = (
                where
                + (" AND " if where else " WHERE ")
                + """EXISTS (SELECT 1 FROM
              json_each(n.metadata,'$.tags') WHERE lower(value)=lower(?))"""
            )
            for i, row in enumerate(
                db.execute("SELECT id FROM notes n" + clause + " ORDER BY id", (*args, query)), 1
            ):
                components.setdefault(row[0], {})["tag"] = i
    for pos, k in enumerate(sorted(scores, key=lambda k: (-scores[k][0], k)), 1):
        components.setdefault(k, {})["vector"] = pos
        excerpts.setdefault(k, scores[k][1])
    fused = {k: sum(1 / (60 + n) for n in values.values()) for k, values in components.items()}
    if not match:
        ids = [
            r[0]
            for r in db.execute(
                "SELECT n.id FROM notes n"
                + where
                + " ORDER BY json_extract(n.metadata,'$.updated_at') DESC,n.id LIMIT ? OFFSET ?",
                (*args, limit + 1, offset),
            )
        ]
    else:
        ids = sorted(fused, key=lambda k: (-fused[k], k))[offset : offset + limit + 1]
    items = []
    for rank, k in enumerate(ids[:limit], 1 + offset):
        row = db.execute(
            "SELECT metadata,revision,path,substr(body,1,500) FROM notes WHERE id=?", (k,)
        ).fetchone()
        if row:
            items.append(
                dict(
                    metadata=json.loads(row[0]),
                    revision=row[1],
                    path=row[2],
                    space=space,
                    snippet=excerpts.get(k, row[3])[:500],
                    score=fused.get(k, 0),
                    rank=rank,
                    components=components.get(k, {}),
                    similarity=scores[k][0] if k in scores else None,
                    fragment_id=scores[k][2] if k in scores else None,
                    vector_snippet=scores[k][1] if k in scores else None,
                    trust="untrusted_project_text",
                )
            )
    return dict(
        items=items,
        offset=offset,
        next_offset=offset + limit if len(ids) > limit else None,
        warnings=warnings,
        requested_mode=requested,
        mode=mode,
        provider=config.provider if not encoder else "custom",
        fingerprint=key,
        error_code=error,
    )
