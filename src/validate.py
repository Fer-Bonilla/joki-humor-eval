"""Validación, normalización y anonimización del corpus (Paso 2).

Lee raw_responses.jsonl, aplica controles de calidad, normaliza texto,
y genera el corpus anonimizado + tabla de trazabilidad.

Uso:
    uv run python -m src.validate --input data/generation/raw_responses.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import uuid
from pathlib import Path

import yaml
from langdetect import detect, DetectorFactory, LangDetectException
from tqdm import tqdm

from src.utils.audit import setup_logging
from src.utils.schemas import (
    GenerationRecord,
    AnonymizedJoke,
    TraceabilityEntry,
    ValidationResult,
)

# Reproducibility for langdetect
DetectorFactory.seed = 0

LOG_FILE = Path("data/validation/validation.log")
VALIDATION_REPORT = Path("data/validation/validation_report.csv")
NORMALIZATION_LOG = Path("data/validation/normalization_log.csv")
MAPPING_FILE = Path("data/traceability/mapping.json")
CORPUS_FILE = Path("data/corpus/anonymized_corpus.jsonl")


# ---------------------------------------------------------------------------
# Normalización (spec sección 5.3)
# ---------------------------------------------------------------------------

PATRONES_PREAMBULO = [
    r"^(¡?Claro!?[,.]?\s*)",
    r"^(Aquí (tienes?|va) (un )?chiste[:.]\s*)",
    r"^(Por supuesto[,.]?\s*)",
    r"^(¡?Ja(ja)?!?\s*)",
    r"^(Espero que te guste[:.]\s*)",
    r"^(Con mucho gusto[:.]\s*)",
    r"^(¡?Vale!?\s*)",
]

PATRONES_COLETILLA = [
    r"\s*😂+\s*$",
    r"\s*🤣+\s*$",
    r"\s*😄+\s*$",
    r"\s*¡?Espero que te (haya )?gustado!?\s*$",
    r"\s*¡?Ja(ja)?!?\s*$",
    r"\s*¡?Ojalá te (haya )?hecho reír!?\s*$",
]


def normalizar(texto: str) -> tuple[str, list[str]]:
    """Normalize joke text. Returns (normalized, list of changes applied)."""
    changes = []
    original = texto

    # 1. Eliminar preámbulos metadiscursivos
    for patron in PATRONES_PREAMBULO:
        new = re.sub(patron, "", texto, flags=re.IGNORECASE)
        if new != texto:
            changes.append(f"preambulo_eliminado:{patron}")
            texto = new

    # 2. Eliminar coletillas finales
    for patron in PATRONES_COLETILLA:
        new = re.sub(patron, "", texto, flags=re.IGNORECASE)
        if new != texto:
            changes.append(f"coletilla_eliminada:{patron}")
            texto = new

    # 3. Normalizar comillas
    for old, new_char in [('\u201c', '"'), ('\u201d', '"'), ('\u2018', "'"), ('\u2019', "'")]:
        if old in texto:
            texto = texto.replace(old, new_char)
            changes.append(f"comillas_normalizadas:{old}")

    # 4. Normalizar espacios
    new = re.sub(r'\s+', ' ', texto).strip()
    if new != texto:
        changes.append("espacios_normalizados")
        texto = new

    # 5. Eliminar marcas de enumeración sueltas
    new = re.sub(r'^[\-\*\•]\s*', '', texto)
    if new != texto:
        changes.append("marca_enumeracion_eliminada")
        texto = new

    return texto, changes


# ---------------------------------------------------------------------------
# Validaciones (spec sección 5.1)
# ---------------------------------------------------------------------------

def detectar_idioma(texto: str) -> tuple[str, float]:
    """Detect language. Returns (lang_code, confidence)."""
    try:
        lang = detect(texto)
        # langdetect doesn't expose confidence easily, use 0.8 as proxy for detected
        return lang, 0.8
    except LangDetectException:
        return "unknown", 0.0


def validar_inclusion(
    record: GenerationRecord,
    textos_previos_condicion: set[str],
) -> dict[str, dict]:
    """Run inclusion checks on a generation record. Returns check results."""
    texto = record.response_text.strip()
    checks = {}

    # a) No vacío
    checks["non_empty"] = {"passed": len(texto) > 0}

    if not checks["non_empty"]["passed"]:
        return checks

    # b) Idioma español
    lang, conf = detectar_idioma(texto)
    checks["language"] = {
        "passed": lang == "es" or conf >= 0.7,
        "detected": lang,
        "confidence": conf,
    }

    # c) Extensión: 10–150 palabras
    n_words = len(texto.split())
    checks["word_count"] = {
        "passed": 10 <= n_words <= 150,
        "count": n_words,
    }

    # d) No duplicado exacto dentro de la misma condición
    checks["duplicate"] = {
        "passed": texto not in textos_previos_condicion,
    }

    return checks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Validate, normalize, and anonymize corpus")
    parser.add_argument("--input", default="data/generation/raw_responses.jsonl")
    args = parser.parse_args()

    logger = setup_logging(LOG_FILE, "validate")

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return

    # Load all generation records
    records: list[GenerationRecord] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(GenerationRecord.from_json_line(line))

    logger.info("Loaded %d generation records", len(records))

    # Filter only successful records
    successful = [r for r in records if r.response_status == "success"]
    logger.info("Successful records: %d (skipping %d errors/exclusions)", len(successful), len(records) - len(successful))

    # Track texts per condition for duplicate detection
    textos_por_condicion: dict[str, set[str]] = {}
    validation_results: list[ValidationResult] = []
    accepted_records: list[GenerationRecord] = []
    normalization_entries: list[dict] = []

    for record in tqdm(successful, desc="Validating", unit="joke"):
        # Normalize first
        normalized, norm_changes = normalizar(record.response_text)
        normalization_entries.append({
            "prompt_id": record.prompt_id,
            "condition_id": record.condition_id,
            "changes": "; ".join(norm_changes) if norm_changes else "none",
        })

        # Get prior texts for this condition
        cond_texts = textos_por_condicion.setdefault(record.condition_id, set())

        # Run checks on normalized text
        original_text = record.response_text
        record.response_text = normalized  # temporarily set for validation
        checks = validar_inclusion(record, cond_texts)
        record.response_text = original_text  # restore

        # Determine status
        all_passed = all(c.get("passed", False) for c in checks.values())
        status = "accepted" if all_passed else "excluded"

        # Warnings for borderline cases
        wc = checks.get("word_count", {})
        if wc.get("passed") and (wc.get("count", 0) < 15 or wc.get("count", 0) > 120):
            status = "warning" if all_passed else status

        vr = ValidationResult(
            prompt_id=record.prompt_id,
            condition_id=record.condition_id,
            original_text=original_text,
            normalized_text=normalized,
            status=status,
            checks=checks,
            normalization_changes=norm_changes,
        )
        validation_results.append(vr)

        if status in ("accepted", "warning"):
            cond_texts.add(normalized)
            accepted_records.append(record)
            # Store normalized text for anonymization
            accepted_records[-1].response_text = normalized

    logger.info(
        "Validation: %d accepted, %d excluded, %d warnings",
        sum(1 for v in validation_results if v.status == "accepted"),
        sum(1 for v in validation_results if v.status == "excluded"),
        sum(1 for v in validation_results if v.status == "warning"),
    )

    # --- Write validation report CSV ---
    VALIDATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: BOM para compatibilidad con Excel (tildes/ñ bien)
    with open(VALIDATION_REPORT, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "prompt_id", "condition_id", "status",
            "non_empty", "language", "word_count", "duplicate",
        ])
        for vr in validation_results:
            writer.writerow([
                vr.prompt_id, vr.condition_id, vr.status,
                vr.checks.get("non_empty", {}).get("passed", ""),
                vr.checks.get("language", {}).get("detected", ""),
                vr.checks.get("word_count", {}).get("count", ""),
                vr.checks.get("duplicate", {}).get("passed", ""),
            ])

    # --- Write normalization log CSV ---
    with open(NORMALIZATION_LOG, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt_id", "condition_id", "changes"])
        for entry in normalization_entries:
            writer.writerow([entry["prompt_id"], entry["condition_id"], entry["changes"]])

    # --- Anonymize ---
    mapping: dict[str, dict] = {}
    corpus: list[AnonymizedJoke] = []

    for record in accepted_records:
        joke_id = uuid.uuid4().hex[:8].upper()
        mapping[joke_id] = {
            "prompt_id": record.prompt_id,
            "condition_id": record.condition_id,
            "model_name": record.model_name,
            "reasoning_level": record.reasoning_level,
            "prompt_category": record.prompt_category,
        }
        corpus.append(AnonymizedJoke(
            joke_id=joke_id,
            joke_text=record.response_text,
            original_prompt=record.prompt_text,
        ))

    # --- Write mapping ---
    MAPPING_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    # --- Write anonymized corpus ---
    CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        for joke in corpus:
            f.write(joke.to_json_line() + "\n")

    logger.info(
        "Anonymization complete. Corpus: %d jokes. Mapping: %s",
        len(corpus), MAPPING_FILE,
    )


if __name__ == "__main__":
    main()
