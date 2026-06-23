"""OpenAI GPT-5.4 client using the Responses API.

Maneja dos condiciones:
- C1 (estandar): reasoning.effort="none", temperature=0.7, top_p=0.95, seed=42
- C2 (extendido): reasoning.effort="high", NO temperature ni top_p, seed=42
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from langsmith import traceable
from openai import OpenAI
from openai import RateLimitError, APITimeoutError, InternalServerError

from src.utils.audit import retry_with_backoff
from src.utils.pricing import calculate_cost_from_usage
from src.utils.schemas import GenerationRecord, utc_now_iso

logger = logging.getLogger(__name__)

RETRYABLE = (RateLimitError, APITimeoutError, InternalServerError)

API_ENDPOINT = "https://api.openai.com/v1/responses"


def _extract_usage(response) -> dict:
    """Extract full token usage including reasoning tokens."""
    usage = response.usage
    if not usage:
        return {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_creation": 0}

    reasoning = 0
    cache_read = 0
    if hasattr(usage, "output_tokens_details") and usage.output_tokens_details:
        reasoning = getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0
    if hasattr(usage, "input_tokens_details") and usage.input_tokens_details:
        cache_read = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0

    return {
        "input": usage.input_tokens or 0,
        "output": usage.output_tokens or 0,
        "reasoning": reasoning,
        "cache_read": cache_read,
        "cache_creation": 0,
    }


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="openai_generate", run_type="llm")
    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str,
        max_tokens: int = 300,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> dict:
        start = time.perf_counter()

        # Build API call params conditionally.
        # NOTA: The Responses API (client.responses.create) NO accepts `seed`
        # even though the spec lists seed=42. The openai Python SDK rejects it
        # with TypeError. Determinism in Responses API is best-effort without
        # an explicit seed parameter.
        call_params: dict = {
            "model": "gpt-5.4",
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "reasoning": {"effort": reasoning_effort},
            "max_output_tokens": max_tokens,
        }
        # Only send temperature/top_p when reasoning effort is "none"
        # (API rejects them with effort="high")
        if temperature is not None:
            call_params["temperature"] = temperature
        if top_p is not None:
            call_params["top_p"] = top_p

        response = self.client.responses.create(**call_params)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        text = response.output_text or ""
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("openai", tokens)

        return {
            "text": text,
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": response.model or "gpt-5.4",
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        condition: dict,
        prompt_id: str,
        prompt_category: str,
        condition_id: str,
    ) -> GenerationRecord:
        """Generate a joke according to the condition config.

        Args:
            condition: dict with 'modo_generacion' and 'params' subdict containing
                       reasoning_effort, max_tokens, seed, and optionally
                       temperature, top_p.
        """
        params = condition.get("params", {})
        reasoning_effort = params.get("reasoning_effort", "none")
        temperature = params.get("temperature")  # None if not set
        top_p = params.get("top_p")  # None if not set
        # seed from config is NOT sent to API (Responses API rejects it),
        # but recorded in metadata for experimental reproducibility intent.
        seed_in_config = params.get("seed")
        max_tokens = params.get("max_tokens", 300)
        modo = condition.get("modo_generacion", "estandar")

        empty_result = {
            "text": "", "elapsed_ms": 0, "input": 0, "output": 0,
            "reasoning": 0, "cache_read": 0, "cache_creation": 0,
            "cost_input_usd": 0, "cost_output_usd": 0,
            "cost_reasoning_usd": 0, "cost_total_usd": 0,
            "model_exact": "gpt-5.4",
        }
        try:
            result = self._call_api(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            status = "success" if result["text"].strip() else "empty"
            error = None
        except Exception as exc:
            result = empty_result
            status = "error"
            error = str(exc)

        return GenerationRecord(
            prompt_id=prompt_id,
            prompt_category=prompt_category,
            prompt_text=user_prompt,
            condition_id=condition_id,
            model_name="gpt-5.4",
            provider="openai",
            reasoning_level=reasoning_effort,
            modo_generacion=modo,
            api_endpoint=API_ENDPOINT,
            model_string_exact=result["model_exact"],
            timestamp_utc=utc_now_iso(),
            response_time_ms=result["elapsed_ms"],
            tokens_input=result["input"],
            tokens_output=result["output"],
            tokens_reasoning=result["reasoning"],
            tokens_cache_read=result["cache_read"],
            tokens_cache_creation=result["cache_creation"],
            cost_input_usd=result["cost_input_usd"],
            cost_output_usd=result["cost_output_usd"],
            cost_reasoning_usd=result["cost_reasoning_usd"],
            cost_total_usd=result["cost_total_usd"],
            seed_used=seed_in_config,  # recorded for intent; NOT sent to API
            temperature_used=temperature,
            top_p_used=top_p,
            response_text=result["text"],
            response_status=status,
            error_log=error,
        )

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="openai_evaluate", run_type="llm")
    def evaluate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """Call API for evaluation.

        Parametros deterministicos para evaluacion:
        - reasoning_effort="medium" (ajustado desde "high" por presupuesto;
          ver config/models.yaml::evaluation_params)
        - NO seed: Responses API no lo soporta
        """
        start = time.perf_counter()
        response = self.client.responses.create(
            model="gpt-5.4",
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            reasoning={"effort": "medium"},
            max_output_tokens=2000,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("openai", tokens)
        return {
            "text": response.output_text or "",
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": response.model or "gpt-5.4",
        }
