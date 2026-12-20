"""Local chunk embeddings. A deployment can inject its own offline encoder."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from lambdaforge.agents.embeddings import BatchEncoder, EmbeddingConfig

Encoder = Callable[[str], Sequence[float]]
MODEL = "research-en-es-v1:1000:100"
_CONCEPTS = (
    "training train entrenamiento entrenar",
    "loss pérdida error",
    "memory memoria ram",
    "hypothesis hipótesis conjecture",
    "dataset datasets datos data",
    "experiment experimentos ensayo experimento",
    "decision decisión acuerdo",
    "failure fallo failed fallido falla",
    "accuracy precisión exactitud",
    "learning aprendizaje",
    "speed latency tiempo latencia rendimiento performance",
    "model modelo modelos models",
    "seed seeds semilla semillas",
    "results resultados evidencia evidence",
    "task tasks tareas tarea pendiente pending",
    "gpu cuda graphics gráfica",
    "archive storage almacenamiento archivo archivado",
    "validation validación validar",
    "checkpoint recovery recuperación reanudar resume",
    "limitation limitación límites limits",
)


def concepts(text: str) -> Sequence[float]:
    """Small bilingual concept space for offline use without model weights."""
    terms = Counter(re.findall(r"\w+", text.casefold()))
    return [sum(terms[t] for t in group.split()) for group in _CONCEPTS]


def normalized(values: Sequence[float]) -> list[float]:
    norm = math.hypot(*values)
    if not math.isfinite(norm) or len(values) > 8192:
        raise ValueError("Invalid local embedding.")
    return [value / (norm or 1) for value in values]


def fragments(body: str, size: int) -> list[str]:
    """Pack Markdown paragraphs with heading context and repeat table and fence headers."""
    sections: list[str] = []
    headings: list[str] = []
    lines = body.splitlines()
    current = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)", line)
        if heading:
            if current:
                sections.append(current)
            current = ""
            depth = len(heading[1])
            headings = (
                headings[: depth - 1] + [""] * max(0, depth - 1 - len(headings)) + [heading[2]]
            )
            continue
        prefix = " > ".join(h for h in headings if h)[-size // 4 :]
        prefix = prefix + "\n" if prefix else ""
        block = [line]
        repeat = ""
        if line.lstrip().startswith(("\x60\x60\x60", "~~~")):
            repeat = line + "\n"
            while i < len(lines):
                block.append(lines[i])
                i += 1
                if block[-1].lstrip().startswith(line.lstrip()[:3]):
                    break
        elif (
            "|" in line
            and i < len(lines)
            and re.fullmatch(r"[\s|:-]+", lines[i])
            and "-" in lines[i]
        ):
            repeat = line + "\n" + lines[i] + "\n"
            while i < len(lines) and "|" in lines[i]:
                block.append(lines[i])
                i += 1
        else:
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^\s*(#{1,6} |\x60{3}|~~~|[-*+] |\d+\. |\|)", lines[i])
            ):
                block.append(lines[i])
                i += 1
        text = "\n".join(block)
        if current and len(current) + 2 + len(text) <= size:
            current += "\n\n" + text
            continue
        if current:
            sections.append(current)
        current = prefix
        while len(current) + len(text) > size:
            width = size - len(current)
            end = text.rfind("\n", width // 2, width)
            if end < 0:
                end = text.rfind(" ", width // 2, width)
            if end < 0:
                end = width
            sections.append(current + text[:end])
            text = text[end:].lstrip()
            current = prefix + repeat[: size // 3]
        current += text
    if current or headings:
        sections.append(current or " > ".join(headings)[:size])
    return sections or [""]


def build(
    db: sqlite3.Connection,
    config: EmbeddingConfig,
    encode: BatchEncoder,
    key: str,
    progress: Callable[[dict[str, Any]], None] | None = None,
    legacy: bool = False,
) -> int:
    """Materialize missing chunks. No cursor, writer lock or transaction spans inference."""
    rows = db.execute(
        """SELECT id,revision FROM notes n WHERE NOT EXISTS (
       SELECT 1 FROM vector_docs d WHERE d.id=n.id AND d.revision=n.revision AND model=?)
       ORDER BY id""",
        (key,),
    ).fetchall()
    total = len(rows)

    def report(count: int, state: str) -> None:
        value = {
            "processed": count,
            "pending": total - count,
            "state": state,
            "updated": time.time(),
        }
        with db:
            db.execute("INSERT OR REPLACE INTO vector_state VALUES(?,?)", (key, json.dumps(value)))
        if progress:
            progress(value)

    if not total:
        return 0
    count = 0
    report(0, "indexing")
    try:
        for start in range(0, total, config.batch_size):
            requested = rows[start : start + config.batch_size]
            parts: list[tuple[str, str, str, int, str, str]] = []
            docs = []
            for row in requested:
                note = db.execute(
                    "SELECT metadata,body FROM notes WHERE id=? AND revision=?", tuple(row)
                ).fetchone()
                if not note:
                    continue
                meta = json.loads(note[0])
                header = meta["title"] + "\n" + " ".join(meta["tags"]) + "\n"
                for index, text in enumerate(fragments(note[1], config.chunk_chars)):
                    parts.append(
                        (row[0], row[1], key, index, text, config.passage_prefix + header + text)
                    )
                docs.append((*tuple(row), key))
            vectors = []
            for pos in range(0, len(parts), config.batch_size):
                batch = parts[pos : pos + config.batch_size]
                for part, values in zip(batch, encode([part[-1] for part in batch]), strict=True):
                    if not legacy and len(values) != config.dimension:
                        raise ValueError("Incompatible embedding dimension.")
                    vectors.append((*part[:-1], json.dumps(normalized(values))))
            with db:
                db.executemany(
                    """INSERT OR REPLACE INTO vector_chunks
                    SELECT ?,?,?,?,?,? WHERE EXISTS(
                    SELECT 1 FROM notes WHERE id=? AND revision=?)""",
                    [(*v, v[0], v[1]) for v in vectors],
                )
                db.executemany(
                    """INSERT OR REPLACE INTO vector_docs SELECT ?,?,?
                  WHERE EXISTS(SELECT 1 FROM notes WHERE id=? AND revision=?)""",
                    [(*v, v[0], v[1]) for v in docs],
                )
            count += len(docs)
            report(count, "indexing" if count < total else "ready")
        return count
    except Exception:
        report(count, "interrupted")
        raise


def rank(
    db: sqlite3.Connection,
    query: str,
    where: str,
    args: list[Any],
    encode: BatchEncoder,
    config: EmbeddingConfig,
    key: str,
    legacy: bool,
) -> dict[str, tuple[float, str, str]]:
    vector = normalized(encode([config.query_prefix + query])[0])
    if not legacy and len(vector) != config.dimension:
        raise ValueError("Query dimension mismatch.")
    scores: dict[str, tuple[float, str, str]] = {}
    sql = (
        """SELECT n.id,n.revision,c.part,c.fragment,c.vector FROM notes n JOIN vector_chunks c
           ON c.id=n.id AND c.revision=n.revision AND c.model=?"""
        + where
        + " ORDER BY n.id,c.part"
    )
    for row in db.execute(sql, (key, *args)):
        values = json.loads(row["vector"])
        score = math.fsum(x * y for x, y in zip(vector, values, strict=True))
        if score > scores.get(row["id"], (0.0, "", ""))[0]:
            part_id = hashlib.sha256(f"{key}:{row['revision']}:{row['part']}".encode()).hexdigest()
            scores[row["id"]] = (score, row["fragment"][:500], part_id)
    return scores
