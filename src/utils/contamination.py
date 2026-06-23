"""Detección de contaminación por similitud semántica (spec sección 5.1, Control 2).

Usa embeddings multilingües para detectar chistes muy similares entre sí
o a un corpus de referencia.

Uso (integrado en validate.py o standalone):
    uv run python -m src.utils.contamination --corpus data/corpus/anonymized_corpus.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.utils.audit import setup_logging

CONTAMINATION_REPORT = Path("data/validation/contamination_scores.csv")
LOG_FILE = Path("data/validation/contamination.log")

# Threshold: > 0.85 means likely contaminated or near-duplicate
SIMILARITY_THRESHOLD = 0.85

# Model for multilingual embeddings
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


def load_jokes(corpus_path: str) -> list[dict]:
    jokes = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                jokes.append(json.loads(line.strip()))
    return jokes


def detect_contamination(
    jokes: list[dict],
    model: SentenceTransformer,
    reference_texts: list[str] | None = None,
) -> list[dict]:
    """Compute pairwise similarity and check against reference corpus."""
    texts = [j["joke_text"] for j in jokes]
    ids = [j["joke_id"] for j in jokes]

    # Encode all jokes
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    results = []

    # Pairwise similarity within corpus
    sim_matrix = cosine_similarity(embeddings)

    for i in range(len(jokes)):
        max_sim_internal = 0.0
        most_similar_id = ""

        for j in range(len(jokes)):
            if i == j:
                continue
            if sim_matrix[i][j] > max_sim_internal:
                max_sim_internal = sim_matrix[i][j]
                most_similar_id = ids[j]

        # Check against reference corpus if provided
        max_sim_reference = 0.0
        if reference_texts:
            ref_embeddings = model.encode(reference_texts, normalize_embeddings=True)
            ref_sims = cosine_similarity([embeddings[i]], ref_embeddings)[0]
            max_sim_reference = float(np.max(ref_sims)) if len(ref_sims) > 0 else 0.0

        max_sim = max(max_sim_internal, max_sim_reference)
        status = "revision_manual" if max_sim > SIMILARITY_THRESHOLD else "ok"

        results.append({
            "joke_id": ids[i],
            "max_similarity_internal": round(float(max_sim_internal), 4),
            "most_similar_id": most_similar_id,
            "max_similarity_reference": round(float(max_sim_reference), 4),
            "max_similarity_overall": round(float(max_sim), 4),
            "status": status,
        })

    return results


def main():
    parser = argparse.ArgumentParser(description="Detect contamination in joke corpus")
    parser.add_argument("--corpus", default="data/corpus/anonymized_corpus.jsonl")
    parser.add_argument("--reference", default=None, help="Optional reference corpus (one text per line)")
    args = parser.parse_args()

    logger = setup_logging(LOG_FILE, "contamination")

    jokes = load_jokes(args.corpus)
    logger.info("Loaded %d jokes", len(jokes))

    # Load reference corpus if provided
    reference_texts = None
    if args.reference:
        ref_path = Path(args.reference)
        if ref_path.exists():
            with open(ref_path, encoding="utf-8") as f:
                reference_texts = [line.strip() for line in f if line.strip()]
            logger.info("Loaded %d reference texts", len(reference_texts))

    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)

    logger.info("Computing similarities...")
    results = detect_contamination(jokes, model, reference_texts)

    # Write report
    CONTAMINATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(CONTAMINATION_REPORT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "joke_id", "max_similarity_internal", "most_similar_id",
            "max_similarity_reference", "max_similarity_overall", "status",
        ])
        writer.writeheader()
        writer.writerows(results)

    flagged = sum(1 for r in results if r["status"] == "revision_manual")
    logger.info(
        "Contamination check complete. %d/%d flagged for manual review (threshold: %.2f)",
        flagged, len(results), SIMILARITY_THRESHOLD,
    )


if __name__ == "__main__":
    main()
