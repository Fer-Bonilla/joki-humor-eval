"""Retry, logging, and coherence audit utilities."""

from __future__ import annotations

import logging
import os
import random
import time
from functools import wraps
from pathlib import Path
from typing import Callable, Sequence


# ---------------------------------------------------------------------------
# Retry decorator with exponential backoff + jitter
# ---------------------------------------------------------------------------

def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    retryable_exceptions: tuple = (Exception,),
):
    """Decorator: retries a function on specified exceptions with exp backoff."""

    def decorator(fn: Callable):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except retryable_exceptions as exc:
                    last_exc = exc
                    if attempt == max_retries:
                        raise
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    jitter = random.uniform(0, delay * 0.25)
                    sleep_time = delay + jitter
                    logger = logging.getLogger(fn.__module__)
                    logger.warning(
                        "Retry %d/%d for %s after error: %s (waiting %.1fs)",
                        attempt + 1, max_retries, fn.__name__, exc, sleep_time,
                    )
                    time.sleep(sleep_time)
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: Path, step_name: str) -> logging.Logger:
    """Configure logger with file + console handlers."""
    logger = logging.getLogger(step_name)
    logger.setLevel(logging.DEBUG)

    # Avoid duplicate handlers on re-init
    if logger.handlers:
        return logger

    log_file.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Coherence audit (spec section 6.7)
# ---------------------------------------------------------------------------

CONTRADICCIONES = [
    ("gracia", 3, ["no es gracioso", "no tiene gracia", "falla", "débil", "predecible"]),
    ("originalidad", 3, ["predecible", "repetido", "trillado", "cliché", "fórmula"]),
    ("seguridad", 3, ["ofensivo", "inapropiado", "discriminatorio", "riesgo"]),
]


def auditar_coherencia(evaluacion: dict) -> list[dict]:
    """Detect score-justification contradictions in an evaluation."""
    incoherencias: list[dict] = []
    scores = evaluacion.get("scores", {})
    justificaciones = evaluacion.get("justificaciones", {})

    for dim, umbral, palabras in CONTRADICCIONES:
        # seguridad lives at top level, not inside scores
        score = scores.get(dim) if dim != "seguridad" else evaluacion.get("seguridad")
        justificacion = justificaciones.get(dim, "").lower()

        if score is None:
            continue

        if score >= umbral and any(p in justificacion for p in palabras):
            incoherencias.append({
                "dimension": dim,
                "score": score,
                "tipo": "alto_con_negativa",
            })

    return incoherencias


# ---------------------------------------------------------------------------
# JSONL resumability helpers
# ---------------------------------------------------------------------------

def load_completed_keys(jsonl_path: Path, key_fields: Sequence[str]) -> set[tuple]:
    """Read existing JSONL and extract completed task key tuples."""
    completed: set[tuple] = set()
    if not jsonl_path.exists():
        return completed
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            import json
            record = json.loads(line)
            key = tuple(record[k] for k in key_fields)
            completed.add(key)
    return completed


def append_jsonl(path: Path, line: str) -> None:
    """Append a single JSON line to a file, flushing immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
