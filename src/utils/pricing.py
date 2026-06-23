"""Pricing calculator for API calls (per million tokens, April 2026)."""

from __future__ import annotations

# Prices per million tokens (USD)
PRICING = {
    "openai": {
        "model": "gpt-5.4",
        "input_per_m": 2.50,
        "input_cached_per_m": 1.25,
        "output_per_m": 15.00,
        # Reasoning tokens billed as output tokens
        "reasoning_per_m": 15.00,
    },
    "anthropic": {
        "model": "claude-opus-4-6",
        "input_per_m": 5.00,
        "output_per_m": 25.00,
        # Thinking tokens billed as output tokens
        "reasoning_per_m": 25.00,
        "cache_write_5m_per_m": 6.25,
        "cache_write_1h_per_m": 10.00,
        "cache_read_per_m": 0.50,
    },
    "google": {
        "model": "gemini-3.1-pro-preview",
        "input_per_m": 2.00,
        "output_per_m": 12.00,
        # Thinking tokens billed as output tokens
        "reasoning_per_m": 12.00,
        "cache_read_per_m": 0.50,
    },
}


BATCH_DISCOUNT = 0.5  # 50% off for all providers


def calculate_cost(
    provider: str,
    tokens_input: int = 0,
    tokens_output: int = 0,
    tokens_reasoning: int = 0,
    tokens_cache_read: int = 0,
    tokens_cache_creation: int = 0,
    batch_mode: bool = False,
) -> dict[str, float]:
    """Calculate cost breakdown for an API call.

    Args:
        batch_mode: When True, applies 50% batch discount to all rates.

    Returns dict with cost_input_usd, cost_output_usd, cost_reasoning_usd, cost_total_usd.
    """
    prices = PRICING.get(provider, PRICING["openai"])
    discount = BATCH_DISCOUNT if batch_mode else 1.0

    cost_input = (tokens_input / 1_000_000) * prices["input_per_m"] * discount
    cost_output = (tokens_output / 1_000_000) * prices["output_per_m"] * discount
    cost_reasoning = (tokens_reasoning / 1_000_000) * prices["reasoning_per_m"] * discount

    # Cache costs (minor, but tracked)
    cost_cache_read = (tokens_cache_read / 1_000_000) * prices.get("cache_read_per_m", 0) * discount
    cost_cache_write = (tokens_cache_creation / 1_000_000) * prices.get("cache_write_5m_per_m", 0) * discount

    cost_total = cost_input + cost_output + cost_reasoning + cost_cache_read + cost_cache_write

    return {
        "cost_input_usd": round(cost_input, 6),
        "cost_output_usd": round(cost_output, 6),
        "cost_reasoning_usd": round(cost_reasoning, 6),
        "cost_total_usd": round(cost_total, 6),
    }


def calculate_cost_from_usage(
    provider: str,
    usage: dict[str, int],
    *,
    batch_mode: bool = False,
) -> dict[str, float]:
    """Map token dict from API extractors (input/data/...) to calculate_cost."""
    return calculate_cost(
        provider,
        tokens_input=int(usage.get("input", 0)),
        tokens_output=int(usage.get("output", 0)),
        tokens_reasoning=int(usage.get("reasoning", 0)),
        tokens_cache_read=int(usage.get("cache_read", 0)),
        tokens_cache_creation=int(usage.get("cache_creation", 0)),
        batch_mode=batch_mode,
    )
