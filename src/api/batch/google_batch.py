"""Google Gemini Batch API client with thinking_config fallback."""

from __future__ import annotations

import logging
import os
import time

from google import genai
from google.genai import types

from src.api.batch.common import BatchRequest, BatchResult, poll_with_retry
from src.utils.pricing import calculate_cost

logger = logging.getLogger(__name__)


class GoogleBatchClient:
    def __init__(self):
        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        self.thinking_fallback = False

    def prepare_requests(
        self, tasks: list[BatchRequest], use_thinking: bool = True,
    ) -> list[dict]:
        """Convert BatchRequests to Google inline batch format.

        Per google-genai SDK, InlinedRequest only accepts:
        - model (optional)
        - contents (required)
        - metadata (optional)
        - config (GenerateContentConfig)

        system_instruction goes INSIDE config, not as a top-level field.
        The config key must be 'config' (not 'generation_config').
        """
        requests = []
        for req in tasks:
            p = req.params
            config: dict = {
                "system_instruction": req.system_prompt,  # plain string
                "max_output_tokens": req.max_tokens,
            }
            if p.get("seed") is not None:
                config["seed"] = p["seed"]
            if p.get("temperature") is not None:
                config["temperature"] = p["temperature"]
            if p.get("top_p") is not None:
                config["top_p"] = p["top_p"]
            if use_thinking:
                thinking_level = p.get("thinking_level", "low")
                config["thinking_config"] = {"thinking_level": thinking_level}

            # IMPORTANT: include custom_id in metadata so we can correlate
            # responses back to requests. Otherwise Google's inlined_responses
            # may not match the request order, leading to swapped results.
            request_obj = {
                "contents": [{"parts": [{"text": req.user_prompt}]}],
                "config": config,
                "metadata": {"custom_id": req.custom_id},
            }
            requests.append(request_obj)
        return requests

    def submit(self, requests: list[dict], use_thinking: bool = True) -> str:
        """Create batch from inline requests. Returns batch job name.

        Implements fallback: tries with thinking_config first, retries without
        if the API rejects it.
        """
        try:
            batch_job = self.client.batches.create(
                model="gemini-3.1-pro-preview",
                src=requests,
                config={"display_name": "tfm-humor-batch"},
            )
            logger.info("Google batch created: %s (%d requests)", batch_job.name, len(requests))
            return batch_job.name

        except Exception as exc:
            error_msg = str(exc).lower()
            if use_thinking and ("thinking" in error_msg or "unknown" in error_msg):
                logger.warning(
                    "Google batch failed with thinking_config, retrying without: %s", exc
                )
                self.thinking_fallback = True
                # Resubmit without thinking
                stripped_requests = []
                for req in requests:
                    req_copy = {**req}
                    cfg = {**req_copy.get("config", {})}
                    cfg.pop("thinking_config", None)
                    req_copy["config"] = cfg
                    stripped_requests.append(req_copy)

                batch_job = self.client.batches.create(
                    model="gemini-3.1-pro-preview",
                    src=stripped_requests,
                    config={"display_name": "tfm-humor-batch-no-thinking"},
                )
                logger.info(
                    "Google batch created (no thinking): %s (%d requests)",
                    batch_job.name, len(stripped_requests),
                )
                return batch_job.name
            raise

    def poll(self, batch_id: str, poll_interval: int = 60) -> str:
        """Poll batch until completion. Returns "completed" | "failed".

        Resiliente a errores de red transitorios (WinError 10053, timeouts,
        5xx) via ``poll_with_retry``. Ver src/api/batch/common.py.
        """
        def fetch_status() -> str:
            batch_job = self.client.batches.get(name=batch_id)
            state = batch_job.state.name if batch_job.state else "UNKNOWN"
            logger.info("Google batch %s: state=%s", batch_id, state)
            if state in ("JOB_STATE_SUCCEEDED", "SUCCEEDED"):
                return "completed"
            if state in ("JOB_STATE_FAILED", "FAILED", "JOB_STATE_CANCELLED",
                         "CANCELLED", "JOB_STATE_EXPIRED", "EXPIRED"):
                return "failed"
            return "running"

        return poll_with_retry(fetch_status, batch_id, "Google", poll_interval)

    def retrieve_results(self, batch_id: str) -> list[BatchResult]:
        """Parse batch results from inline responses or file."""
        batch_job = self.client.batches.get(name=batch_id)
        results = []

        # Try inline responses first
        responses = None
        if hasattr(batch_job, "dest") and batch_job.dest:
            responses = getattr(batch_job.dest, "inlined_responses", None)

        if not responses:
            # Try file-based results
            if hasattr(batch_job.dest, "file_name") and batch_job.dest.file_name:
                try:
                    content = self.client.files.download(file=batch_job.dest.file_name)
                    import json
                    for line in content.decode("utf-8").splitlines():
                        if line.strip():
                            results.append(self._parse_file_result(json.loads(line)))
                    return results
                except Exception as exc:
                    logger.error("Failed to download Google batch results file: %s", exc)
                    return results

            logger.warning("Google batch %s has no results", batch_id)
            return results

        for i, response_wrapper in enumerate(responses):
            # Read echoed metadata to recover the request's custom_id.
            # InlinedResponse exposes: response, metadata, error
            meta = getattr(response_wrapper, "metadata", None) or {}
            custom_id = meta.get("custom_id") if isinstance(meta, dict) else None
            # Fallback to positional index if metadata is missing (old batches)
            if not custom_id:
                custom_id = f"inline_{i}"

            try:
                # response_wrapper may be a GenerateContentResponse or a dict
                resp = response_wrapper
                if hasattr(resp, "response"):
                    resp = resp.response

                text = ""
                if hasattr(resp, "text"):
                    text = resp.text or ""
                elif hasattr(resp, "candidates") and resp.candidates:
                    parts = resp.candidates[0].content.parts if resp.candidates[0].content else []
                    text = "".join(p.text for p in parts if hasattr(p, "text"))

                # Token usage
                usage = getattr(resp, "usage_metadata", None)
                input_tok = getattr(usage, "prompt_token_count", 0) or 0 if usage else 0
                output_tok = getattr(usage, "candidates_token_count", 0) or 0 if usage else 0
                thoughts_tok = getattr(usage, "thoughts_token_count", 0) or 0 if usage else 0
                cached_tok = getattr(usage, "cached_content_token_count", 0) or 0 if usage else 0

                costs = calculate_cost(
                    "google",
                    tokens_input=input_tok,
                    tokens_output=output_tok,
                    tokens_reasoning=thoughts_tok,
                    tokens_cache_read=cached_tok,
                    batch_mode=True,
                )

                status = "success" if text.strip() else "empty"
                results.append(BatchResult(
                    custom_id=custom_id,
                    status=status,
                    text=text,
                    model_exact="gemini-3.1-pro-preview",
                    tokens={
                        "input": input_tok,
                        "output": output_tok,
                        "reasoning": thoughts_tok,
                        "cache_read": cached_tok,
                        "cache_creation": 0,
                    },
                    costs=costs,
                ))
            except Exception as exc:
                results.append(BatchResult(
                    custom_id=custom_id,
                    status="error",
                    text="",
                    model_exact="gemini-3.1-pro-preview",
                    error=str(exc),
                ))

        logger.info("Google batch %s: %d results retrieved", batch_id, len(results))
        return results

    def _parse_file_result(self, entry: dict) -> BatchResult:
        """Parse a single file-based result entry."""
        import json
        response = entry.get("response", {})
        text = ""
        candidates = response.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)

        usage = response.get("usageMetadata", {})
        input_tok = usage.get("promptTokenCount", 0)
        output_tok = usage.get("candidatesTokenCount", 0)
        thoughts_tok = usage.get("thoughtsTokenCount", 0)

        costs = calculate_cost(
            "google",
            tokens_input=input_tok,
            tokens_output=output_tok,
            tokens_reasoning=thoughts_tok,
            batch_mode=True,
        )

        return BatchResult(
            custom_id=entry.get("key", "unknown"),
            status="success" if text.strip() else "empty",
            text=text,
            model_exact="gemini-3.1-pro-preview",
            tokens={
                "input": input_tok, "output": output_tok,
                "reasoning": thoughts_tok, "cache_read": 0, "cache_creation": 0,
            },
            costs=costs,
        )
