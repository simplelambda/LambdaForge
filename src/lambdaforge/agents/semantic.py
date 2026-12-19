"""Local chunk embeddings. A deployment can inject its own offline encoder."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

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


def rank(
    db: sqlite3.Connection, query: str, where: str, args: list[Any], encoder: Encoder, model: str
) -> dict[str, tuple[float, str]]:
    vector = normalized(encoder(query))
    scores: dict[str, tuple[float, str]] = {}
    for row in db.execute("SELECT n.* FROM notes n" + where, args):
        title = json.loads(row["metadata"])["title"]
        body = row["body"]
        for pos in range(0, max(1, len(body)), 900):
            key = (row["id"], row["revision"], model, pos)
            chunk = body[pos : pos + 1000]
            cached = db.execute(
                "SELECT vector FROM embeddings WHERE id=? AND revision=? AND model=? AND part=?",
                key,
            ).fetchone()
            if cached:
                embedding = json.loads(cached[0])
            else:
                embedding = normalized(encoder(title + "\n" + chunk))
                db.execute(
                    "INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?,?)",
                    (*key, json.dumps(embedding)),
                )
            score = sum(x * y for x, y in zip(vector, embedding, strict=True))
            if score > scores.get(row["id"], (0, ""))[0]:
                scores[row["id"]] = score, chunk[:500]
    return scores
