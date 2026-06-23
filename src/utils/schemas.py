"""Data models for the TFM humor pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


@dataclass
class GenerationRecord:
    """A single joke generation API call result (spec section 4.2)."""

    prompt_id: str
    prompt_category: str
    prompt_text: str
    condition_id: str
    model_name: str
    provider: str
    reasoning_level: str  # "none" | "low" | "high" (per condition)
    modo_generacion: str  # "estandar" | "razonamiento_extendido"
    api_endpoint: str
    model_string_exact: str
    timestamp_utc: str
    response_time_ms: int
    tokens_input: int
    tokens_output: int
    tokens_reasoning: int  # OpenAI reasoning_tokens / Anthropic thinking / Gemini thoughts
    tokens_cache_read: int  # Anthropic cache_read_input_tokens / Gemini cached_content
    tokens_cache_creation: int  # Anthropic cache_creation_input_tokens
    cost_input_usd: float  # Cost of input tokens in USD
    cost_output_usd: float  # Cost of output tokens in USD
    cost_reasoning_usd: float  # Cost of reasoning/thinking tokens in USD
    cost_total_usd: float  # Total cost of this call in USD
    seed_used: Optional[int]
    temperature_used: Optional[float]  # None when not sent to API
    top_p_used: Optional[float]  # None when not sent to API
    response_text: str
    response_status: str  # "success" | "empty" | "refusal" | "error"
    retries: int = 0
    error_log: Optional[str] = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json_line(cls, line: str) -> GenerationRecord:
        return cls(**json.loads(line))

    @property
    def task_key(self) -> tuple[str, str]:
        return (self.prompt_id, self.condition_id)


@dataclass
class ValidationResult:
    """Validation outcome for a single joke."""

    prompt_id: str
    condition_id: str
    original_text: str
    normalized_text: str
    status: str  # "accepted" | "excluded" | "warning"
    checks: dict = field(default_factory=dict)
    # checks keys: non_empty, language, word_count, duplicate
    normalization_changes: list[str] = field(default_factory=list)

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json_line(cls, line: str) -> ValidationResult:
        return cls(**json.loads(line))


@dataclass
class AnonymizedJoke:
    """A joke stripped of provenance info (spec section 5.2)."""

    joke_id: str
    joke_text: str
    original_prompt: str

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json_line(cls, line: str) -> AnonymizedJoke:
        return cls(**json.loads(line))


@dataclass
class TraceabilityEntry:
    """Maps anonymous joke_id back to its origin (spec section 5.2)."""

    joke_id: str
    prompt_id: str
    condition_id: str
    model_name: str
    reasoning_level: str
    prompt_category: str


@dataclass
class EvaluationRecord:
    """A single evaluation of a joke (spec section 6.8).

    Diseno vigente (ver docs/spec): los 3 modelos evaluan cada chiste,
    incluyendo al generador. La distincion entre autoevaluacion y
    evaluacion de otro modelo se registra via ``is_self_evaluation``.
    """

    evaluation_id: str
    joke_id: str
    evaluator_model: str
    evaluator_provider: str
    evaluator_role: str  # juez_unico | analista_estructural | usuario_empatico | receptor_cultural | moderador_etico
    reasoning_level: str
    timestamp_utc: str
    response_time_ms: int
    tokens_input: int
    tokens_output: int
    tokens_reasoning: int
    tokens_cache_read: int
    tokens_cache_creation: int
    cost_input_usd: float
    cost_output_usd: float
    cost_reasoning_usd: float
    cost_total_usd: float
    valid: bool
    retries: int
    # --- Metadata del generador (para analisis post-hoc de autoevaluacion) ---
    # Default vacios para retrocompatibilidad con records legacy (si los hubiera).
    generator_model: str = ""
    generator_condition: str = ""
    generator_provider: str = ""
    is_self_evaluation: bool = False
    # --- Resultado parseado ---
    scores: Optional[dict] = None  # {gracia, empatia, originalidad, ...}
    seguridad: Optional[int] = None
    justificaciones: Optional[dict] = None
    coherence_flags: list[dict] = field(default_factory=list)
    raw_response: Optional[str] = None
    error_log: Optional[str] = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json_line(cls, line: str) -> EvaluationRecord:
        data = json.loads(line)
        return cls(**data)

    @property
    def task_key(self) -> tuple[str, str, str]:
        return (self.joke_id, self.evaluator_provider, self.evaluator_role)


EVALUATION_DIMENSIONS = [
    "gracia",
    "empatia",
    "originalidad",
    "incongruencia_resolucion",
    "relevancia_contextual",
    "coherencia_linguistica",
]

PJPD_ROLES = [
    "analista_estructural",
    "usuario_empatico",
    "receptor_cultural",
    "moderador_etico",
]

EVALUATOR_ROLES = ["juez_unico"] + PJPD_ROLES

# Los 3 modelos frontera. Cada chiste se evalua por los 3 (incluyendo su
# propio generador, marcado con is_self_evaluation=True). Las agregaciones
# post-hoc filtran via ese campo para obtener:
#   - solo_cruzados    : is_self_evaluation = False
#   - tres_evaluadores : sin filtro
#   - solo_generador   : is_self_evaluation = True
ALL_EVALUATORS = ["openai", "anthropic", "google"]

# Mapeo inverso model_name -> provider (util para detectar autoevaluacion)
PROVIDER_BY_MODEL = {
    "gpt-5.4": "openai",
    "claude-opus-4-6": "anthropic",
    "gemini-3.1-pro-preview": "google",
}

# DEPRECATED: se mantiene temporalmente para no romper imports legacy.
# La implementacion vigente usa ALL_EVALUATORS (no excluye al generador).
CROSS_EVALUATION_MAP = {
    "openai": ["anthropic", "google"],
    "anthropic": ["openai", "google"],
    "google": ["openai", "anthropic"],
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
