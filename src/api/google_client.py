"""Google Gemini 3.1 Pro client using google-genai SDK.

Maneja dos condiciones:
- C5 (estandar): thinking_level="low" (minimo permitido), temperature=0.7, top_p=0.95
- C6 (extendido): thinking_level="high", temperature=0.7, top_p=0.95
Ambos incluyen seed=42.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from google import genai
from google.genai import types
from langsmith import traceable

from src.utils.audit import retry_with_backoff
from src.utils.pricing import calculate_cost_from_usage
from src.utils.schemas import GenerationRecord, utc_now_iso

logger = logging.getLogger(__name__)

API_ENDPOINT = "https://generativelanguage.googleapis.com/v1"

try:
    from google.genai.errors import ClientError, ServerError
    RETRYABLE = (ClientError, ServerError, TimeoutError, ConnectionError)
except ImportError:
    RETRYABLE = (TimeoutError, ConnectionError, Exception)


def _extract_usage(response) -> dict:
    """Extract full token usage including thoughts tokens."""
    usage = response.usage_metadata
    if not usage:
        return {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_creation": 0}

    thoughts = getattr(usage, "thoughts_token_count", 0) or 0
    cached = getattr(usage, "cached_content_token_count", 0) or 0

    return {
        "input": usage.prompt_token_count or 0,
        "output": usage.candidates_token_count or 0,
        "reasoning": thoughts,
        "cache_read": cached,
        "cache_creation": 0,
    }


class GoogleClient:
    def __init__(self):
        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="google_generate", run_type="llm")
    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        thinking_level: str,
        temperature: Optional[float] = 0.7,
        top_p: Optional[float] = 0.95,
        max_tokens: int = 300,
        seed: Optional[int] = 42,
    ) -> dict:
        start = time.perf_counter()

        config_kwargs: dict = {
            "system_instruction": system_prompt,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
            "max_output_tokens": max_tokens,
        }
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if top_p is not None:
            config_kwargs["top_p"] = top_p
        if seed is not None:
            config_kwargs["seed"] = seed

        response = self.client.models.generate_content(
            model="gemini-3.1-pro-preview",
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        text = response.text or ""
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("google", tokens)

        return {
            "text": text,
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": "gemini-3.1-pro-preview",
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

        Both C5 and C6 use thinking_level + temperature + top_p.
        Only thinking_level differs: 'low' (C5) vs 'high' (C6).
        """
        params = condition.get("params", {})
        thinking_level = params.get("thinking_level", "low")
        temperature = params.get("temperature", 0.7)
        top_p = params.get("top_p", 0.95)
        max_tokens = params.get("max_tokens", 300)
        seed = params.get("seed", 42)
        modo = condition.get("modo_generacion", "estandar")

        empty_result = {
            "text": "", "elapsed_ms": 0, "input": 0, "output": 0,
            "reasoning": 0, "cache_read": 0, "cache_creation": 0,
            "cost_input_usd": 0, "cost_output_usd": 0,
            "cost_reasoning_usd": 0, "cost_total_usd": 0,
            "model_exact": "gemini-3.1-pro-preview",
        }
        try:
            result = self._call_api(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                thinking_level=thinking_level,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed,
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
            model_name="gemini-3.1-pro-preview",
            provider="google",
            reasoning_level=thinking_level,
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
            seed_used=seed,
            temperature_used=temperature,
            top_p_used=top_p,
            response_text=result["text"],
            response_status=status,
            error_log=error,
        )

    @retry_with_backoff(max_retries=3, retryable_exceptions=RETRYABLE)
    @traceable(name="google_evaluate", run_type="llm")
    def evaluate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """Call API for evaluation.

        Parametros deterministicos: thinking_level=medium (ajustado desde
        "high" por presupuesto; ver config/models.yaml), temperature=0,
        seed=42 (NO top_p: dejar solo temperature para evitar conflictos).
        """
        start = time.perf_counter()
        response = self.client.models.generate_content(
            model="gemini-3.1-pro-preview",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                thinking_config=types.ThinkingConfig(thinking_level="medium"),
                temperature=0.0,
                # NO top_p (mantener solo temperature para evitar conflictos)
                max_output_tokens=2000,
                seed=42,
            ),
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        tokens = _extract_usage(response)
        costs = calculate_cost_from_usage("google", tokens)
        return {
            "text": response.text or "",
            "elapsed_ms": elapsed_ms,
            **tokens,
            **costs,
            "model_exact": "gemini-3.1-pro-preview",
        }
