"""Anthropic Claude Opus 4.6 client.

Maneja dos condiciones:
- C3 (estandar): SIN bloque thinking, temperature=0.7, top_p=0.95
- C4 (extendido): thinking={type:enabled, budget_tokens:10000}, NO temperature ni top_p
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import anthropic
from anthropic import RateLimitError, APITimeoutError, InternalServerError
from langsmith import traceable

from src.utils.audit import retry_with_backoff
from src.utils.pricing import calculate_cost_from_usage
from src.utils.schemas import GenerationRecord, utc_now_iso

logger = logging.getLogger(__name__)

RETRYABLE = (RateLimitError, APITimeoutError, InternalServerError)

API_ENDPOINT = "https://api.anthropic.com/v1/messages"


def _extract_usage(response) -> dict:
    """Extract full token usage including cache tokens."""
    usage = response.usage
    if not usage:
        return {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_creation": 0}

    # Anthropic: thinking tokens are included in output_tokens (no separate field)
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0

    return {
        "input": usage.input_tokens or 0,
        "output": usage.output_tokens or 0,
        "reasoning": 0,  # included in output_tokens for Anthropic
        "cache_read": cache_read,
        "cache_creation": cache_creation,
    }


class AnthropicClient:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def _extract_text(self, response) -> str:
        """Extract text content, skipping thinking blocks."""
        return "".join(
            b.text for b in response.content if b.type == "text"
        )

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="anthropic_generate", run_type="llm")
    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        thinking: Optional[dict] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: int = 300,
    ) -> dict:
        start = time.perf_counter()

        call_params: dict = {
            "model": "claude-opus-4-6",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if thinking is not None:
            call_params["thinking"] = thinking
        # temperature and top_p only sent when thinking is NOT enabled
        if temperature is not None:
            call_params["temperature"] = temperature
        if top_p is not None:
            call_params["top_p"] = top_p

        response = self.client.messages.create(**call_params)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        text = self._extract_text(response)
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("anthropic", tokens)

        return {
            "text": text,
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": response.model or "claude-opus-4-6",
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
        """Generate joke using condition config.

        - C3 (estandar): params has temperature, top_p, max_tokens (no thinking)
        - C4 (extendido): params has thinking dict, max_tokens (no temp/top_p)
        """
        params = condition.get("params", {})
        thinking = params.get("thinking")  # dict or None
        temperature = params.get("temperature")
        top_p = params.get("top_p")
        max_tokens = params.get("max_tokens", 300)
        modo = condition.get("modo_generacion", "estandar")

        # Derive reasoning_level for logging: "high" if thinking enabled, else "none"
        reasoning_level = "high" if thinking else "none"

        empty_result = {
            "text": "", "elapsed_ms": 0, "input": 0, "output": 0,
            "reasoning": 0, "cache_read": 0, "cache_creation": 0,
            "cost_input_usd": 0, "cost_output_usd": 0,
            "cost_reasoning_usd": 0, "cost_total_usd": 0,
            "model_exact": "claude-opus-4-6",
        }
        try:
            result = self._call_api(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                thinking=thinking,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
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
            model_name="claude-opus-4-6",
            provider="anthropic",
            reasoning_level=reasoning_level,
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
            seed_used=None,  # Anthropic has no seed param
            temperature_used=temperature,
            top_p_used=top_p,
            response_text=result["text"],
            response_status=status,
            error_log=error,
        )

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="anthropic_evaluate", run_type="llm")
    def evaluate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """Call API for evaluation.

        Parametros deterministicos: thinking enabled con budget_tokens=8000
        (ajustado desde 15000 por presupuesto; ver config/models.yaml).
        NO envia temperature/top_p (incompatibles con thinking).
        """
        start = time.perf_counter()
        response = self.client.messages.create(
            model="claude-opus-4-6",
            max_tokens=10000,  # debe ser > budget_tokens=8000
            system=system_prompt,
            thinking={"type": "enabled", "budget_tokens": 8000},
            messages=[{"role": "user", "content": user_prompt}],
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("anthropic", tokens)
        return {
            "text": self._extract_text(response),
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": response.model or "claude-opus-4-6",
        }
