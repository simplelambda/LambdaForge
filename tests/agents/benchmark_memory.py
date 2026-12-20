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
    (
        "Early stopping",
        "Use validation loss to terminate training after patience epochs.",
        "parada temprana del entrenamiento",
    ),
    (
        "Attention",
        "Multi-head self attention uses a causal mask to hide future tokens.",
        "causal mask",
    ),
    (
        "Artifact storage",
        "Verify the checksum before moving an artifact to cold storage.",
        "integridad del archivo transferido",
    ),
    ("Interrupción", "El Job se interrumpió por falta de espacio en disco.", "out of disk space"),
    ("Semilla", "Preservar la semilla al reintentar un Run.", "retry random seed"),
    ("GPU reservation", "The scheduler assigns a GPU lease per worker.", "GPU lease"),
    (
        "Optimización",
        "Descenso de gradiente con acumulación de lotes pequeños.",
        "gradient accumulation",
    ),
    ("Resultado", "La métrica AUROC cayó al excluir el centro norte.", "AUROC"),
    ("Provenance", "Pin the dataset version when comparing model revisions.", "dataset version"),
    (
        "Batch norm",
        "Freeze batch normalization statistics at inference.",
        "normalización en inferencia",
    ),
    ("Control de acceso", "Rechazar rutas simbólicas al abrir el cuaderno.", "symlink protection"),
    ("Memory leak", "Unreleased Python objects increased resident RAM.", "memory leak"),
)
NEGATIVES = (
    "reglas del ajedrez",
    "ocean salinity",
    "GPU mineral extraction",
    "validación de pasaportes",
)


def benchmark(snapshot: Path | None, count: int) -> dict:
    import resource

    from lambdaforge.agents.embeddings import EmbeddingConfig, register_local_model

    results = {}
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        (path / "pyproject.toml").write_text('[tool.lambdaforge]\nproject_id="offline-check"\n')
        notes = KnowledgeService(ProjectScope(path), space="memory")
        notes.initialize()
        for title, body, _ in EXAMPLES:
            notes.create("finding", title, body=body)
        started = perf_counter()
        notes.reindex()
        results["lexical_index_s"] = round(perf_counter() - started, 4)

        def evaluate(name, mode, threshold=0.0):
            ranks = []
            latencies = []
            for title, _, query in EXAMPLES:
                started = perf_counter()
                page = notes.search(query, mode=mode, limit=3, min_similarity=threshold)
                assert not page["warnings"], page["warnings"]
                latencies.append(perf_counter() - started)
                matches = [row["metadata"]["title"] for row in page["items"]]
                ranks.append(matches.index(title) + 1 if title in matches else 0)
            hits = sum(bool(n) for n in ranks)
            results[name] = {
                "recall@3": hits / len(ranks),
                "precision@3": round(hits / (3 * len(ranks)), 3),
                "mrr@3": round(sum(1 / n for n in ranks if n) / len(ranks), 3),
                "unanswered_with_hits": sum(
                    bool(notes.search(q, mode=mode, min_similarity=threshold)["items"])
                    for q in NEGATIVES
                ),
                "mean_ms": round(1000 * sum(latencies) / len(ranks), 2),
                "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            }

        evaluate("lexical", "text")
        started = perf_counter()
        notes.index_embeddings()
        results["concept_index_s"] = round(perf_counter() - started, 4)
        evaluate("concepts", "semantic")
        evaluate("concept_hybrid", "hybrid")
        if snapshot:
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
            config = EmbeddingConfig(
                "local", "Qwen3-Embedding-0.6B", snapshot.name, 1024, batch_size=8
            )
            register_local_model(config, snapshot)
            notes.configure(config)
            started = perf_counter()
            notes.index_embeddings()
            results["neural_index_with_load_s"] = round(perf_counter() - started, 4)
            evaluate("neural", "semantic")
            evaluate("neural_hybrid", "hybrid")
            evaluate("neural_hybrid_0.5", "hybrid", 0.5)
            notes.configure(EmbeddingConfig())
        total = len(EXAMPLES)
        for size in sorted({100, 1000, 10000, count}):
            if size > count or size <= total:
                continue
            for i in range(total, size):
                notes.create(
                    "finding", f"Report {i}", body=f"Offline GPU inference latency batch {i}."
                )
            total = size
            for name in ("cold", "warm"):
                started = perf_counter()
                assert notes.search("GPU", mode="hybrid")["items"]
                results[f"{size}_{name}"] = round(perf_counter() - started, 4)
            print(json.dumps(results), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--extra-notes", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.snapshot, args.extra_notes), ensure_ascii=False))
