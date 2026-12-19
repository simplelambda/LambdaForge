"""Offline retrieval check on disposable bilingual fixtures and optional local weights."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

from lambdaforge.agents import KnowledgeService, ProjectScope

EXAMPLES = (
    ("Reduce false positives", "Calibrate the decision threshold.", "falsas alarmas"),
    ("Holdout", "Exclude duplicate patients across partitions.", "evitar pacientes repetidos"),
    ("Resume", "Recover training from a saved checkpoint.", "reanudar entrenamiento"),
    (
        "Error analysis",
        "Distinguish acquisition noise from annotation mistakes.",
        "ruido de medición",
    ),
    ("Latencia", "Reducir el tiempo de respuesta del modelo.", "model latency"),
    ("Sesgo de muestreo", "La cohorte incluye pocos adultos mayores.", "underrepresented elderly"),
    ("Memoria", "Agotar la memoria de la GPU.", "GPU memory"),
    ("Validación", "Comprobar todas las semillas.", "validation seeds"),
)


def benchmark(snapshot: Path | None, count: int) -> dict:
    from lambdaforge.agents.semantic import MODEL

    results = {}
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        (path / "pyproject.toml").write_text('[tool.lambdaforge]\nproject_id="offline-check"\n')
        notes = KnowledgeService(ProjectScope(path), space="memory")
        notes.initialize()
        for title, body, _ in EXAMPLES:
            notes.create("finding", title, body=body)

        def evaluate(model, encoder=None):
            started = perf_counter()
            correct = 0
            for title, _, query in EXAMPLES:
                page = notes.search(query, mode="semantic", model=model, encoder=encoder, limit=1)
                assert not page["warnings"], page["warnings"]
                if page["items"] and page["items"][0]["metadata"]["title"] == title:
                    correct += 1
            results[model] = {
                "top1": correct,
                "queries": len(EXAMPLES),
                "seconds": round(perf_counter() - started, 3),
            }

        evaluate(MODEL)
        if snapshot:
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
            from sentence_transformers import SentenceTransformer

            sentence_model = SentenceTransformer(
                str(snapshot.resolve(strict=True)),
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
            )
            sentence_model.max_seq_length = 256
            evaluate(
                snapshot.name + ":max256:normalized:v1",
                lambda text: sentence_model.encode(
                    text, normalize_embeddings=True, show_progress_bar=False
                ).tolist(),
            )
        for i in range(count):
            notes.create("finding", f"Report {i}", body=f"Offline inference GPU time batch {i}.")
        if count:
            for name in ("cold", "warm"):
                started = perf_counter()
                hits = notes.search("GPU", mode="hybrid")["items"]
                assert hits
                results[name] = {
                    "notes": count + len(EXAMPLES),
                    "seconds": round(perf_counter() - started, 3),
                }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--extra-notes", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.snapshot, args.extra_notes), ensure_ascii=False))
