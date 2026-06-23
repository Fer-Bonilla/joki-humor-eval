"""Shared dataclasses and utilities for batch processing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


SEPARATOR = "__"

# Politica de polling resiliente — se aplica a los 3 batch clients
# (OpenAI, Anthropic, Google).
MAX_CONSECUTIVE_ERRORS = 10     # tope antes de abandonar el polling
MAX_POLL_HOURS = 25             # margen sobre SLA de 24h de los batch APIs
_BASE_BACKOFF = 60              # 1 min base
_MAX_BACKOFF = 600              # 10 min cap

_poll_logger = logging.getLogger(__name__)


@dataclass
class BatchRequest:
    """Normalized batch request, provider-agnostic.

    params dict carries provider-specific API parameters:
        OpenAI: reasoning_effort, temperature?, top_p?, seed?
        Anthropic: thinking?, temperature?, top_p?
        Google: thinking_level, temperature, top_p, seed
    """

    custom_id: str
    system_prompt: str
    user_prompt: str
    max_tokens: int
    params: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    # Backwards compatibility shims
    @property
    def reasoning_level(self) -> str:
        if "reasoning_effort" in self.params:
            return self.params["reasoning_effort"]
        if "thinking_level" in self.params:
            return self.params["thinking_level"]
        if self.params.get("thinking"):
            return "high"
        return "none"

    @property
    def seed(self) -> Optional[int]:
        return self.params.get("seed")


@dataclass
class BatchResult:
    """Normalized batch result, provider-agnostic."""

    custom_id: str
    status: str  # "success" | "empty" | "error"
    text: str
    model_exact: str
    tokens: dict = field(default_factory=dict)
    # tokens keys: input, output, reasoning, cache_read, cache_creation
    costs: dict = field(default_factory=dict)
    # costs keys: cost_input_usd, cost_output_usd, cost_reasoning_usd, cost_total_usd
    error: Optional[str] = None


def build_custom_id(task_type: str, *key_parts: str) -> str:
    """Build deterministic custom_id from task type and key parts.

    Examples:
        build_custom_id("gen", "P01", "C1")        -> "gen__P01__C1"
        build_custom_id("eval", "A3F2", "openai", "juez_unico")
            -> "eval__A3F2__openai__juez_unico"
    """
    return SEPARATOR.join([task_type] + list(key_parts))


def parse_custom_id(custom_id: str) -> dict:
    """Parse a custom_id back into its components.

    Returns dict with 'task_type' and numbered 'part_0', 'part_1', etc.
    For generation: {task_type: "gen", part_0: prompt_id, part_1: condition_id}
    For evaluation: {task_type: "eval", part_0: joke_id, part_1: provider, part_2: role}
    """
    parts = custom_id.split(SEPARATOR)
    result = {"task_type": parts[0]}
    for i, part in enumerate(parts[1:]):
        result[f"part_{i}"] = part
    return result


def poll_with_retry(
    status_fetcher: Callable[[], str],
    batch_id: str,
    provider: str,
    poll_interval: int = 60,
    max_hours: int = MAX_POLL_HOURS,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
) -> str:
    """Poll batch status resilientemente frente a errores de red transitorios.

    ``status_fetcher()`` debe devolver uno de:
      - ``"running"``   : sigue en curso, continuar polling
      - ``"completed"`` : termino exitoso, salir del loop
      - ``"failed"``    : termino con error o fue cancelado, salir del loop

    Comportamiento de resiliencia:
      - Si ``status_fetcher()`` lanza excepcion (ConnectionError, timeout,
        WinError 10053, 5xx, etc.), se reintenta con backoff exponencial
        (60s, 120s, 240s, ..., max 600s).
      - Tras ``max_consecutive_errors`` errores consecutivos sin recuperacion,
        devuelve ``"failed"`` dejando el batch intacto en el proveedor.
        El usuario puede verificar su estado real con los scripts de diagnostico
        y re-correr evaluate.py para cosechar resultados si el batch completo.
      - Safety net: si el tiempo total de polling excede ``max_hours`` (default
        25h, un poco mas que el SLA de 24h de los batch APIs), devuelve
        ``"failed"`` igualmente.

    El contador de errores se resetea al primer fetch exitoso.
    """
    start_time = time.monotonic()
    max_seconds = max_hours * 3600
    consecutive_errors = 0

    while True:
        try:
            status = status_fetcher()
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            backoff = min(_BASE_BACKOFF * (2 ** min(consecutive_errors, 5)), _MAX_BACKOFF)
            _poll_logger.warning(
                "%s batch %s: poll error %d/%d, retry in %ds — %s: %s",
                provider, batch_id,
                consecutive_errors, max_consecutive_errors,
                backoff, type(exc).__name__, str(exc)[:120],
            )
            if consecutive_errors >= max_consecutive_errors:
                _poll_logger.error(
                    "%s batch %s: %d errores consecutivos, aborto polling. "
                    "El batch puede seguir activo en el proveedor; re-corre "
                    "evaluate.py mas tarde para cosechar resultados.",
                    provider, batch_id, consecutive_errors,
                )
                return "failed"
            if time.monotonic() - start_time > max_seconds:
                _poll_logger.error(
                    "%s batch %s: excedido tiempo maximo de polling (%dh)",
                    provider, batch_id, max_hours,
                )
                return "failed"
            time.sleep(backoff)
            continue

        if status in ("completed", "failed"):
            return status

        if time.monotonic() - start_time > max_seconds:
            _poll_logger.error(
                "%s batch %s: excedido %dh (ultimo estado=%s), cortando",
                provider, batch_id, max_hours, status,
            )
            return "failed"

        time.sleep(poll_interval)
