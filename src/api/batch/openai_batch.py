"""OpenAI Batch API client using the Responses endpoint."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time

from openai import OpenAI

from src.api.batch.common import BatchRequest, BatchResult, poll_with_retry
from src.utils.pricing import calculate_cost

logger = logging.getLogger(__name__)

BATCH_ENDPOINT = "/v1/responses"

# OpenAI organization-level limit: tokens reserved in the batch queue.
# Excederlo produce error: "token_limit_exceeded: Enqueued token limit reached..."
# OpenAI cuenta max_tokens como reservado (no consumo real) para cada request.
MAX_ENQUEUED_TOKENS = 900_000
ENQUEUED_SAFETY_FACTOR = 0.8         # usar 80% del limite, deja margen
INPUT_TOKENS_ESTIMATE_PER_REQ = 800  # conservador para evaluaciones cortas


class OpenAIBatchClient:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    @staticmethod
    def split_by_enqueued_limit(
        tasks: list[BatchRequest],
        max_enqueued_tokens: int = MAX_ENQUEUED_TOKENS,
        safety_factor: float = ENQUEUED_SAFETY_FACTOR,
    ) -> list[list[BatchRequest]]:
        """Divide tasks en chunks que respeten el limite de tokens encolados.

        OpenAI rechaza batches cuya suma de ``max_tokens + input tokens``
        supere el limite de la organizacion (900k por defecto). Este metodo
        agrupa tasks en chunks donde la suma estimada cabe con margen.

        Estimacion por request::

            tokens_request = max_tokens + INPUT_TOKENS_ESTIMATE_PER_REQ

        El limite efectivo usado es ``max_enqueued_tokens * safety_factor``
        (por default 720k = 900k * 0.8).

        Returns:
            Lista de sublistas; cada sublista es un batch que se puede submitir.
        """
        target = int(max_enqueued_tokens * safety_factor)
        chunks: list[list[BatchRequest]] = []
        current: list[BatchRequest] = []
        current_tokens = 0

        for task in tasks:
            est = task.max_tokens + INPUT_TOKENS_ESTIMATE_PER_REQ
            if current and current_tokens + est > target:
                chunks.append(current)
                current = []
                current_tokens = 0
            current.append(task)
            current_tokens += est

        if current:
            chunks.append(current)
        return chunks

    def prepare_requests(self, tasks: list[BatchRequest]) -> list[dict]:
        """Convert BatchRequests to OpenAI batch JSONL format.

        Honors per-condition params:
        - reasoning_effort (required)
        - temperature, top_p (only sent if present, e.g. C1)
        - NO seed: Responses API does not accept it
        """
        requests = []
        for req in tasks:
            p = req.params
            body: dict = {
                "model": "gpt-5.4",
                "input": [
                    {"role": "system", "content": req.system_prompt},
                    {"role": "user", "content": req.user_prompt},
                ],
                "reasoning": {"effort": p.get("reasoning_effort", "none")},
                "max_output_tokens": req.max_tokens,
            }
            if p.get("temperature") is not None:
                body["temperature"] = p["temperature"]
            if p.get("top_p") is not None:
                body["top_p"] = p["top_p"]

            requests.append({
                "custom_id": req.custom_id,
                "method": "POST",
                "url": BATCH_ENDPOINT,
                "body": body,
            })
        return requests

    def submit(self, requests: list[dict]) -> str:
        """Upload JSONL file and create batch. Returns batch_id."""
        # Write to temp JSONL file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as f:
            for req in requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")
            tmp_path = f.name

        try:
            # Upload file
            with open(tmp_path, "rb") as f:
                file_obj = self.client.files.create(file=f, purpose="batch")
            logger.info("OpenAI batch file uploaded: %s (%d requests)", file_obj.id, len(requests))

            # Create batch
            batch = self.client.batches.create(
                input_file_id=file_obj.id,
                endpoint=BATCH_ENDPOINT,
                completion_window="24h",
            )
            logger.info("OpenAI batch created: %s", batch.id)
            return batch.id
        finally:
            os.unlink(tmp_path)

    def poll(self, batch_id: str, poll_interval: int = 60) -> str:
        """Poll batch until completion. Returns "completed" | "failed".

        Resiliente a errores de red transitorios via ``poll_with_retry``.
        """
        def fetch_status() -> str:
            batch = self.client.batches.retrieve(batch_id)
            status = batch.status
            counts = batch.request_counts
            logger.info(
                "OpenAI batch %s: status=%s, completed=%s/%s, failed=%s",
                batch_id, status,
                counts.completed if counts else "?",
                counts.total if counts else "?",
                counts.failed if counts else "?",
            )
            if status == "completed":
                return "completed"
            if status in ("failed", "cancelled", "expired"):
                return "failed"
            return "running"

        return poll_with_retry(fetch_status, batch_id, "OpenAI", poll_interval)

    def retrieve_results(self, batch_id: str) -> list[BatchResult]:
        """Download and parse batch results."""
        batch = self.client.batches.retrieve(batch_id)

        if not batch.output_file_id:
            logger.error("OpenAI batch %s has no output file", batch_id)
            return []

        content = self.client.files.content(batch.output_file_id)
        results = []

        for line in content.text.splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            custom_id = entry["custom_id"]
            response = entry.get("response", {})
            error_entry = entry.get("error")

            if error_entry or response.get("status_code", 200) >= 400:
                results.append(BatchResult(
                    custom_id=custom_id,
                    status="error",
                    text="",
                    model_exact="gpt-5.4",
                    error=str(error_entry or response.get("body", "")),
                ))
                continue

            body = response.get("body", {})
            # The batch body is raw API JSON (not SDK object), so `output_text`
            # does NOT exist. Text is inside body.output[].content[].text.
            text_parts = []
            for item in body.get("output", []) or []:
                if item.get("type") != "message":
                    continue
                for content in item.get("content", []) or []:
                    if content.get("type") == "output_text":
                        text_parts.append(content.get("text", ""))
            text = "".join(text_parts)

            # Extract tokens
            usage = body.get("usage", {})
            input_tok = usage.get("input_tokens", 0)
            output_tok = usage.get("output_tokens", 0)
            reasoning_tok = 0
            cache_read = 0

            output_details = usage.get("output_tokens_details", {})
            if output_details:
                reasoning_tok = output_details.get("reasoning_tokens", 0) or 0

            input_details = usage.get("input_tokens_details", {})
            if input_details:
                cache_read = input_details.get("cached_tokens", 0) or 0

            costs = calculate_cost(
                "openai",
                tokens_input=input_tok,
                tokens_output=output_tok,
                tokens_reasoning=reasoning_tok,
                tokens_cache_read=cache_read,
                batch_mode=True,
            )

            status = "success" if text.strip() else "empty"
            results.append(BatchResult(
                custom_id=custom_id,
                status=status,
                text=text,
                model_exact=body.get("model", "gpt-5.4"),
                tokens={
                    "input": input_tok,
                    "output": output_tok,
                    "reasoning": reasoning_tok,
                    "cache_read": cache_read,
                    "cache_creation": 0,
                },
                costs=costs,
            ))

        # Also process error file if present
        if batch.error_file_id:
            try:
                error_content = self.client.files.content(batch.error_file_id)
                for line in error_content.text.splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    results.append(BatchResult(
                        custom_id=entry.get("custom_id", "unknown"),
                        status="error",
                        text="",
                        model_exact="gpt-5.4",
                        error=str(entry.get("error", "")),
                    ))
            except Exception as exc:
                logger.warning("Could not read OpenAI error file: %s", exc)

        logger.info("OpenAI batch %s: %d results retrieved", batch_id, len(results))
        return results
