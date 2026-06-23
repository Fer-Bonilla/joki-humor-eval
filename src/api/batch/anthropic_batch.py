"""Anthropic Message Batches API client."""

from __future__ import annotations

import logging
import os
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from src.api.batch.common import BatchRequest, BatchResult, poll_with_retry
from src.utils.pricing import calculate_cost

logger = logging.getLogger(__name__)


class AnthropicBatchClient:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def prepare_requests(self, tasks: list[BatchRequest]) -> list[Request]:
        """Convert BatchRequests to Anthropic batch format.

        Honors per-condition params:
        - C3: no thinking, temperature, top_p
        - C4: thinking dict, NO temperature/top_p
        """
        requests = []
        for req in tasks:
            p = req.params
            kwargs: dict = {
                "model": "claude-opus-4-6",
                "max_tokens": req.max_tokens,
                "system": req.system_prompt,
                "messages": [{"role": "user", "content": req.user_prompt}],
            }
            if p.get("thinking"):
                kwargs["thinking"] = p["thinking"]
            if p.get("temperature") is not None:
                kwargs["temperature"] = p["temperature"]
            if p.get("top_p") is not None:
                kwargs["top_p"] = p["top_p"]

            params = MessageCreateParamsNonStreaming(**kwargs)
            requests.append(Request(custom_id=req.custom_id, params=params))
        return requests

    def submit(self, requests: list[Request]) -> str:
        """Create batch. Returns batch_id."""
        batch = self.client.messages.batches.create(requests=requests)
        logger.info("Anthropic batch created: %s (%d requests)", batch.id, len(requests))
        return batch.id

    def poll(self, batch_id: str, poll_interval: int = 30) -> str:
        """Poll batch until completion. Returns "completed" cuando termine.

        Resiliente a errores de red transitorios via ``poll_with_retry``.
        Anthropic Batches API tiene un solo estado terminal ("ended"); errores
        por request se reflejan en request_counts.errored pero el batch mismo
        llega a "ended" igualmente.
        """
        def fetch_status() -> str:
            batch = self.client.messages.batches.retrieve(batch_id)
            status = batch.processing_status
            counts = batch.request_counts
            logger.info(
                "Anthropic batch %s: status=%s, succeeded=%s, errored=%s, processing=%s",
                batch_id, status,
                counts.succeeded if counts else "?",
                counts.errored if counts else "?",
                counts.processing if counts else "?",
            )
            if status == "ended":
                return "completed"
            return "running"

        return poll_with_retry(fetch_status, batch_id, "Anthropic", poll_interval)

    def retrieve_results(self, batch_id: str) -> list[BatchResult]:
        """Stream and parse batch results."""
        results = []

        for entry in self.client.messages.batches.results(batch_id):
            custom_id = entry.custom_id
            result_obj = entry.result

            if result_obj.type == "errored":
                results.append(BatchResult(
                    custom_id=custom_id,
                    status="error",
                    text="",
                    model_exact="claude-opus-4-6",
                    error=str(result_obj.error),
                ))
                continue

            if result_obj.type == "canceled" or result_obj.type == "expired":
                results.append(BatchResult(
                    custom_id=custom_id,
                    status="error",
                    text="",
                    model_exact="claude-opus-4-6",
                    error=f"batch_result_{result_obj.type}",
                ))
                continue

            # result_obj.type == "succeeded"
            message = result_obj.message

            # Extract text (skip thinking blocks)
            text = "".join(
                b.text for b in message.content if b.type == "text"
            )

            # Token usage
            usage = message.usage
            input_tok = usage.input_tokens if usage else 0
            output_tok = usage.output_tokens if usage else 0
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0

            costs = calculate_cost(
                "anthropic",
                tokens_input=input_tok,
                tokens_output=output_tok,
                tokens_reasoning=0,  # included in output for Anthropic
                tokens_cache_read=cache_read,
                tokens_cache_creation=cache_creation,
                batch_mode=True,
            )

            status = "success" if text.strip() else "empty"
            results.append(BatchResult(
                custom_id=custom_id,
                status=status,
                text=text,
                model_exact=message.model or "claude-opus-4-6",
                tokens={
                    "input": input_tok,
                    "output": output_tok,
                    "reasoning": 0,
                    "cache_read": cache_read,
                    "cache_creation": cache_creation,
                },
                costs=costs,
            ))

        logger.info("Anthropic batch %s: %d results retrieved", batch_id, len(results))
        return results
