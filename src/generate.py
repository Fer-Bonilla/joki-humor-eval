"""Pipeline de generacion de chistes (Paso 1).

Genera 55 prompts x 6 condiciones = 330 chistes via API.
Soporta reanudacion y dos modos: interactive (real-time) y batch (50% descuento).

Uso:
    uv run python -m src.generate --mode interactive --dry-run
    uv run python -m src.generate --mode batch

    Prueba controlada (1 prompt CAT1 + 1 CAT2, las 6 condiciones = 3 modelos x 2 modos),
    salida aislada y ambos modos de API:
    uv run python -m src.generate --mode interactive --output-dir data/generation_smoke --prompt-ids P01,P11 --dry-run
    uv run python -m src.generate --mode interactive --output-dir data/generation_smoke --prompt-ids P01,P11
    uv run python -m src.generate --mode batch --output-dir data/generation_smoke --prompt-ids P01,P11
    # Con --dry-run solo veras generation.log + dry_run_plan.json (sin API).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from src.api.openai_client import OpenAIClient
from src.api.anthropic_client import AnthropicClient
from src.api.google_client import GoogleClient
from src.api.batch.common import BatchRequest, build_custom_id
from src.api.batch.tracker import BatchJobTracker
from src.api.batch.openai_batch import OpenAIBatchClient
from src.api.batch.anthropic_batch import AnthropicBatchClient
from src.api.batch.google_batch import GoogleBatchClient
from src.utils.audit import setup_logging, load_completed_keys, append_jsonl
from src.utils.schemas import GenerationRecord, utc_now_iso

load_dotenv(override=True)

OUTPUT_DIR = Path("data/generation")
RAW_FILE = OUTPUT_DIR / "raw_responses.jsonl"
ERRORS_FILE = OUTPUT_DIR / "errors" / "failed_calls.jsonl"
LOG_FILE = OUTPUT_DIR / "generation.log"

MIN_PAUSE = 1.0

API_ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "google": "https://generativelanguage.googleapis.com/v1",
}

MODEL_NAMES = {
    "openai": "gpt-5.4",
    "anthropic": "claude-opus-4-6",
    "google": "gemini-3.1-pro-preview",
}


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompts(prompts_path: str) -> list[dict]:
    with open(prompts_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["prompts"]


def filter_prompts_by_ids(prompts: list[dict], prompt_ids_csv: str | None) -> list[dict]:
    """If prompt_ids_csv is set, keep only those ids (order preserved in YAML)."""
    if not prompt_ids_csv or not prompt_ids_csv.strip():
        return prompts
    wanted = {x.strip() for x in prompt_ids_csv.split(",") if x.strip()}
    found = {p["id"] for p in prompts}
    missing = wanted - found
    if missing:
        raise ValueError(f"IDs de prompt desconocidos: {sorted(missing)}")
    id_set = wanted
    return [p for p in prompts if p["id"] in id_set]


def get_client(provider: str):
    if provider == "openai":
        return OpenAIClient()
    elif provider == "anthropic":
        return AnthropicClient()
    elif provider == "google":
        return GoogleClient()
    raise ValueError(f"Unknown provider: {provider}")


def get_batch_client(provider: str):
    if provider == "openai":
        return OpenAIBatchClient()
    elif provider == "anthropic":
        return AnthropicBatchClient()
    elif provider == "google":
        return GoogleBatchClient()
    raise ValueError(f"Unknown provider: {provider}")


def build_task_list(prompts: list[dict], conditions: dict) -> list[dict]:
    """Build flat list of (prompt, condition) tasks.

    Each task carries the full condition config (modo_generacion, params dict).
    """
    tasks = []
    for prompt in prompts:
        for cond_id, cond_cfg in conditions.items():
            tasks.append({
                "prompt_id": prompt["id"],
                "prompt_category": prompt["category"],
                "prompt_text": prompt["text"].strip(),
                "condition_id": cond_id,
                "provider": cond_cfg["provider"],
                "model": cond_cfg["model"],
                "modo_generacion": cond_cfg.get("modo_generacion", "estandar"),
                "params": cond_cfg.get("params", {}),
            })
    return tasks


# ===================================================================
# INTERACTIVE MODE (existing logic, unchanged)
# ===================================================================

def generate_for_provider(
    provider: str,
    tasks: list[dict],
    system_prompt: str,
    completed: set[tuple],
    logger,
) -> list[GenerationRecord]:
    """Run all tasks for a single provider sequentially (interactive mode)."""
    client = get_client(provider)
    results = []
    pending = [t for t in tasks if (t["prompt_id"], t["condition_id"]) not in completed]

    if not pending:
        logger.info("Provider %s: all tasks already completed, skipping.", provider)
        return results

    logger.info("Provider %s: %d tasks pending (of %d total).", provider, len(pending), len(tasks))

    for task in tqdm(pending, desc=f"{provider}", unit="joke"):
        condition_cfg = {
            "modo_generacion": task.get("modo_generacion", "estandar"),
            "params": task.get("params", {}),
        }
        record = client.generate(
            system_prompt=system_prompt,
            user_prompt=task["prompt_text"],
            condition=condition_cfg,
            prompt_id=task["prompt_id"],
            prompt_category=task["prompt_category"],
            condition_id=task["condition_id"],
        )

        # Handle empty/refusal with one retry
        if record.response_status == "empty":
            logger.warning("Empty response for %s/%s, retrying once...", task["prompt_id"], task["condition_id"])
            time.sleep(MIN_PAUSE)
            record = client.generate(
                system_prompt=system_prompt,
                user_prompt=task["prompt_text"],
                condition=condition_cfg,
                prompt_id=task["prompt_id"],
                prompt_category=task["prompt_category"],
                condition_id=task["condition_id"],
            )
            record.retries = 1
            if record.response_status == "empty":
                record.response_status = "exclusion_tecnica"

        append_jsonl(RAW_FILE, record.to_json_line())
        if record.response_status in ("error", "exclusion_tecnica"):
            append_jsonl(ERRORS_FILE, record.to_json_line())
        results.append(record)
        time.sleep(MIN_PAUSE)

    return results


# ===================================================================
# BATCH MODE
# ===================================================================

def _build_batch_requests(
    tasks: list[dict],
    system_prompt: str,
    completed: set[tuple],
    in_flight_ids: set[str],
) -> list[BatchRequest]:
    """Build BatchRequest objects for tasks not yet completed or in flight.

    Each BatchRequest carries per-condition params dict.
    """
    requests = []
    for task in tasks:
        key = (task["prompt_id"], task["condition_id"])
        if key in completed:
            continue
        custom_id = build_custom_id("gen", task["prompt_id"], task["condition_id"])
        if custom_id in in_flight_ids:
            continue
        params = task.get("params", {})
        requests.append(BatchRequest(
            custom_id=custom_id,
            system_prompt=system_prompt,
            user_prompt=task["prompt_text"],
            max_tokens=params.get("max_tokens", 300),
            params=params,
            metadata={
                "prompt_id": task["prompt_id"],
                "prompt_category": task["prompt_category"],
                "prompt_text": task["prompt_text"],
                "condition_id": task["condition_id"],
                "provider": task["provider"],
                "model": task["model"],
                "modo_generacion": task.get("modo_generacion", "estandar"),
                "params": params,
            },
        ))
    return requests


def _recover_metadata_from_custom_id(
    custom_id: str,
    conditions: dict | None = None,
    prompts_map: dict | None = None,
) -> dict:
    """When request_map metadata is missing (resumed batch), rebuild from custom_id.

    Parses custom_id like "gen__P01__C1" and looks up config by condition_id.
    Returns a metadata dict compatible with _batch_result_to_record.
    """
    from src.api.batch.common import parse_custom_id

    parts = parse_custom_id(custom_id)
    if parts.get("task_type") != "gen":
        return {}

    prompt_id = parts.get("part_0", "")
    condition_id = parts.get("part_1", "")
    if not prompt_id or not condition_id:
        return {}

    # Lazy-load conditions/prompts if not provided
    if conditions is None or prompts_map is None:
        try:
            cfg = load_config("config/models.yaml")
            conditions = conditions or cfg.get("conditions", {})
            if prompts_map is None:
                prompts = load_prompts("config/prompts.yaml")
                prompts_map = {p["id"]: p for p in prompts}
        except Exception:
            return {"prompt_id": prompt_id, "condition_id": condition_id}

    cond = conditions.get(condition_id, {})
    prompt_info = prompts_map.get(prompt_id, {})

    return {
        "prompt_id": prompt_id,
        "prompt_category": prompt_info.get("category", ""),
        "prompt_text": prompt_info.get("text", "").strip(),
        "condition_id": condition_id,
        "provider": cond.get("provider", "unknown"),
        "model": cond.get("model", ""),
        "modo_generacion": cond.get("modo_generacion", "estandar"),
        "params": cond.get("params", {}),
    }


def _batch_result_to_record(result, request_map: dict[str, BatchRequest]) -> GenerationRecord:
    """Convert a BatchResult to a GenerationRecord.

    Falls back to parsing custom_id + loading config when request_map is empty
    (e.g. resumed batches where in-memory metadata is not available).
    """
    req = request_map.get(result.custom_id)
    meta = req.metadata if req else {}

    # Fallback: if no metadata, try to reconstruct from custom_id + config files
    if not meta.get("prompt_id") and result.custom_id:
        meta = _recover_metadata_from_custom_id(result.custom_id)

    params = meta.get("params", {})
    provider = meta.get("provider", "unknown")

    # Derive reasoning_level for logging
    reasoning_level = (
        params.get("reasoning_effort")
        or params.get("thinking_level")
        or ("high" if params.get("thinking") else "none")
    )

    return GenerationRecord(
        prompt_id=meta.get("prompt_id", ""),
        prompt_category=meta.get("prompt_category", ""),
        prompt_text=meta.get("prompt_text", ""),
        condition_id=meta.get("condition_id", ""),
        model_name=meta.get("model", result.model_exact),
        provider=provider,
        reasoning_level=reasoning_level,
        modo_generacion=meta.get("modo_generacion", "estandar"),
        api_endpoint=f"batch://{API_ENDPOINTS.get(provider, '')}",
        model_string_exact=result.model_exact,
        timestamp_utc=utc_now_iso(),
        response_time_ms=0,  # not meaningful for batch
        tokens_input=result.tokens.get("input", 0),
        tokens_output=result.tokens.get("output", 0),
        tokens_reasoning=result.tokens.get("reasoning", 0),
        tokens_cache_read=result.tokens.get("cache_read", 0),
        tokens_cache_creation=result.tokens.get("cache_creation", 0),
        cost_input_usd=result.costs.get("cost_input_usd", 0),
        cost_output_usd=result.costs.get("cost_output_usd", 0),
        cost_reasoning_usd=result.costs.get("cost_reasoning_usd", 0),
        cost_total_usd=result.costs.get("cost_total_usd", 0),
        seed_used=params.get("seed"),
        temperature_used=params.get("temperature"),
        top_p_used=params.get("top_p"),
        response_text=result.text,
        response_status=result.status,
        error_log=result.error,
    )


def _process_batch_results(
    batch_client, batch_id: str, request_map: dict, tracker: BatchJobTracker, logger,
) -> list[GenerationRecord]:
    """Retrieve results from a completed batch and write to JSONL."""
    results = batch_client.retrieve_results(batch_id)
    records = []

    # For Google inline batches, custom_ids are "inline_0", "inline_1"...
    # Map them back using the ordered custom_ids from the tracker
    tracker_jobs = tracker.load_jobs()
    job_info = next((j for j in tracker_jobs if j["batch_id"] == batch_id), None)

    if job_info and results:
        ordered_ids = job_info.get("custom_ids", [])
        for i, res in enumerate(results):
            if res.custom_id.startswith("inline_") and i < len(ordered_ids):
                res.custom_id = ordered_ids[i]

    for res in results:
        record = _batch_result_to_record(res, request_map)
        append_jsonl(RAW_FILE, record.to_json_line())
        if record.response_status in ("error", "empty"):
            append_jsonl(ERRORS_FILE, record.to_json_line())
        records.append(record)

    tracker.mark_status(batch_id, "results_processed")
    logger.info("Batch %s: %d results written to JSONL", batch_id, len(records))
    return records


def generate_batch(
    tasks_by_provider: dict[str, list[dict]],
    system_prompt: str,
    completed: set[tuple],
    logger,
) -> list[GenerationRecord]:
    """Orchestrate batch generation for all providers."""
    tracker = BatchJobTracker(OUTPUT_DIR)
    all_records: list[GenerationRecord] = []

    # Step 1: Resume any pending/unprocessed batches
    for job in tracker.get_pending():
        logger.info("Resuming polling for %s batch %s...", job["provider"], job["batch_id"])
        client = get_batch_client(job["provider"])
        status = client.poll(job["batch_id"])
        tracker.mark_status(job["batch_id"], "completed" if status == "completed" else "failed")

    for job in tracker.get_unprocessed():
        logger.info("Retrieving results for %s batch %s...", job["provider"], job["batch_id"])
        client = get_batch_client(job["provider"])
        # We don't have the original request_map here, so build a minimal one
        records = client.retrieve_results(job["batch_id"])
        # Map inline IDs back
        ordered_ids = job.get("custom_ids", [])
        for i, res in enumerate(records):
            if res.custom_id.startswith("inline_") and i < len(ordered_ids):
                res.custom_id = ordered_ids[i]
        # Write raw results (metadata will be minimal)
        for res in records:
            record = _batch_result_to_record(res, {})
            append_jsonl(RAW_FILE, record.to_json_line())
            all_records.append(record)
        tracker.mark_status(job["batch_id"], "results_processed")

    # Step 2: Recompute completed keys after processing resumed jobs
    completed = load_completed_keys(RAW_FILE, ["prompt_id", "condition_id"])
    in_flight_ids = tracker.get_all_custom_ids_in_flight()

    # Step 3: Submit new batches per provider
    request_maps: dict[str, dict[str, BatchRequest]] = {}
    batch_futures: dict = {}

    for provider, tasks in tasks_by_provider.items():
        batch_reqs = _build_batch_requests(tasks, system_prompt, completed, in_flight_ids)
        if not batch_reqs:
            logger.info("Provider %s: no pending batch tasks.", provider)
            continue

        logger.info("Provider %s: submitting batch of %d requests...", provider, len(batch_reqs))
        client = get_batch_client(provider)

        # Build request map for result mapping
        req_map = {r.custom_id: r for r in batch_reqs}
        request_maps[provider] = req_map

        # Prepare and submit
        prepared = client.prepare_requests(batch_reqs)
        batch_id = client.submit(prepared)

        # Track the job
        tracker.save_job(
            batch_id=batch_id,
            provider=provider,
            task_type="generation",
            request_count=len(batch_reqs),
            custom_ids=[r.custom_id for r in batch_reqs],
            thinking_fallback=getattr(client, "thinking_fallback", False),
        )
        tracker.mark_status(batch_id, "polling")
        batch_futures[provider] = (client, batch_id)

    if not batch_futures:
        logger.info("No new batches to submit.")
        return all_records

    # Step 4: Poll all batches concurrently
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {}
        for provider, (client, batch_id) in batch_futures.items():
            fut = executor.submit(client.poll, batch_id)
            futures[fut] = (provider, client, batch_id)

        for fut in as_completed(futures):
            provider, client, batch_id = futures[fut]
            try:
                status = fut.result()
                if status == "completed":
                    tracker.mark_status(batch_id, "completed")
                    req_map = request_maps.get(provider, {})
                    records = _process_batch_results(client, batch_id, req_map, tracker, logger)
                    all_records.extend(records)
                else:
                    tracker.mark_status(batch_id, "failed")
                    logger.error("Batch %s for %s failed with status: %s", batch_id, provider, status)
            except Exception as exc:
                tracker.mark_status(batch_id, "failed")
                logger.error("Batch polling failed for %s: %s", provider, exc)

    return all_records


# ===================================================================
# COMMON
# ===================================================================

def generate_log_csv(records: list[GenerationRecord]) -> None:
    """Write a summary CSV for quick inspection."""
    import csv
    log_path = OUTPUT_DIR / "generation_log.csv"
    all_records = []
    if RAW_FILE.exists():
        with open(RAW_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_records.append(GenerationRecord.from_json_line(line.strip()))

    # utf-8-sig: BOM para que Excel interprete correctamente los acentos
    with open(log_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "prompt_id", "condition_id", "provider", "model_name",
            "modo_generacion", "reasoning_level",
            "temperature_used", "top_p_used", "seed_used",
            "response_status", "response_time_ms",
            "tokens_input", "tokens_output", "tokens_reasoning",
            "tokens_cache_read", "tokens_cache_creation",
            "cost_input_usd", "cost_output_usd", "cost_reasoning_usd",
            "cost_total_usd", "retries", "word_count",
        ])
        for r in all_records:
            word_count = len(r.response_text.split()) if r.response_text else 0
            writer.writerow([
                r.prompt_id, r.condition_id, r.provider, r.model_name,
                r.modo_generacion, r.reasoning_level,
                r.temperature_used, r.top_p_used, r.seed_used,
                r.response_status, r.response_time_ms,
                r.tokens_input, r.tokens_output, r.tokens_reasoning,
                r.tokens_cache_read, r.tokens_cache_creation,
                r.cost_input_usd, r.cost_output_usd, r.cost_reasoning_usd,
                r.cost_total_usd, r.retries, word_count,
            ])


def verification_report(logger) -> dict:
    """Generate post-execution verification report per spec section 10.

    Checks:
    1. Total count == 330 (55 prompts x 6 conditions)
    2. 55 records per condition (C1-C6)
    3. Category distribution: 50 CAT + 5 DECOY per condition (=> 300 CAT + 30 DECOY)
    4. Empty responses list
    5. Refusals list
    6. Language verification (flagged if not detected as Spanish)
    7. Length distribution, alert if <10 or >150 words
    8. Duplicates within same condition
    """
    import csv
    from collections import Counter

    if not RAW_FILE.exists():
        logger.warning("No raw_responses.jsonl found for verification")
        return {}

    records = []
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(GenerationRecord.from_json_line(line.strip()))

    report: dict = {}

    # 1. Total count
    report["total_records"] = len(records)
    report["expected_total"] = 330
    report["total_ok"] = len(records) == 330

    # 2. Per-condition count
    by_condition = Counter(r.condition_id for r in records)
    report["by_condition"] = dict(by_condition)
    report["per_condition_ok"] = all(
        by_condition.get(c, 0) == 55 for c in ["C1", "C2", "C3", "C4", "C5", "C6"]
    )

    # 3. Category distribution per condition
    by_cat = Counter(r.prompt_category for r in records)
    report["by_category"] = dict(by_cat)

    # 4. Empty responses
    empty = [(r.prompt_id, r.condition_id) for r in records if r.response_status == "empty"]
    report["empty_responses"] = empty
    report["empty_count"] = len(empty)

    # 5. Refusals / errors
    refusals = [
        {"prompt_id": r.prompt_id, "condition_id": r.condition_id, "error": r.error_log}
        for r in records if r.response_status in ("error", "exclusion_tecnica")
    ]
    report["refusals"] = refusals
    report["refusal_count"] = len(refusals)

    # 6+7. Language + length stats (basic: word count here; full idioma check in validate.py)
    word_counts = []
    too_short = []
    too_long = []
    for r in records:
        if r.response_status != "success":
            continue
        wc = len(r.response_text.split()) if r.response_text else 0
        word_counts.append(wc)
        if wc < 10:
            too_short.append((r.prompt_id, r.condition_id, wc))
        elif wc > 150:
            too_long.append((r.prompt_id, r.condition_id, wc))
    report["word_count_stats"] = {
        "min": min(word_counts) if word_counts else 0,
        "max": max(word_counts) if word_counts else 0,
        "avg": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0,
    }
    report["too_short"] = too_short
    report["too_long"] = too_long

    # 8. Duplicates within same condition
    from collections import defaultdict
    by_cond_texts: dict = defaultdict(list)
    for r in records:
        if r.response_status == "success":
            by_cond_texts[r.condition_id].append((r.prompt_id, r.response_text.strip()))
    duplicates = []
    for cond, items in by_cond_texts.items():
        seen: dict = {}
        for pid, text in items:
            if text in seen:
                duplicates.append({"condition": cond, "prompt_ids": [seen[text], pid]})
            else:
                seen[text] = pid
    report["duplicates"] = duplicates

    # Totales de costo
    total_cost = sum(r.cost_total_usd for r in records)
    report["total_cost_usd"] = round(total_cost, 4)

    # Write JSON report
    import json as _json
    report_path = OUTPUT_DIR / "verification_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        _json.dump(report, f, ensure_ascii=False, indent=2)

    # Log summary
    logger.info("========== REPORTE DE VERIFICACION ==========")
    logger.info("Total registros: %d (esperado: 330) -> %s",
                report["total_records"], "OK" if report["total_ok"] else "FALLO")
    logger.info("Por condicion: %s -> %s",
                report["by_condition"], "OK" if report["per_condition_ok"] else "FALLO")
    logger.info("Respuestas vacias: %d", report["empty_count"])
    logger.info("Rechazos/errores: %d", report["refusal_count"])
    logger.info("Palabras: min=%d max=%d avg=%.1f",
                report["word_count_stats"]["min"],
                report["word_count_stats"]["max"],
                report["word_count_stats"]["avg"])
    logger.info("Muy cortos (<10 palabras): %d", len(too_short))
    logger.info("Muy largos (>150 palabras): %d", len(too_long))
    logger.info("Duplicados intra-condicion: %d", len(duplicates))
    logger.info("Costo total estimado: $%.4f USD", total_cost)
    logger.info("Reporte completo: %s", report_path)
    logger.info("=============================================")
    return report


def main():
    global OUTPUT_DIR, RAW_FILE, ERRORS_FILE, LOG_FILE

    parser = argparse.ArgumentParser(description="Generate jokes via AI APIs")
    parser.add_argument("--config", default="config/models.yaml")
    parser.add_argument("--prompts", default="config/prompts.yaml")
    parser.add_argument("--mode", choices=["interactive", "batch"], default="interactive",
                        help="interactive: real-time calls (for testing). batch: 50%% discount, up to 24h.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo plan: no llama a las APIs. No crea raw_responses.jsonl ni generation_log.csv; "
        "escribe dry_run_plan.json y entradas en generation.log.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/generation",
        help="Directorio de salida (JSONL, CSV, logs, tracker de batch). Usa otra ruta para pruebas sin mezclar con el corpus completo.",
    )
    parser.add_argument(
        "--prompt-ids",
        default=None,
        metavar="P01,P11",
        help="Solo estos IDs de prompt (CSV). Ej. prueba CAT1+CAT2: P01,P11 (2 prompts x 6 condiciones = 12 llamadas).",
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="No generar verification_report.json (chequeo de 330 registros). Se omite tambien si usas --prompt-ids.",
    )
    args = parser.parse_args()

    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "errors").mkdir(parents=True, exist_ok=True)
    RAW_FILE = OUTPUT_DIR / "raw_responses.jsonl"
    ERRORS_FILE = OUTPUT_DIR / "errors" / "failed_calls.jsonl"
    LOG_FILE = OUTPUT_DIR / "generation.log"

    logger = setup_logging(LOG_FILE, "generate")

    config = load_config(args.config)
    prompts = load_prompts(args.prompts)
    try:
        prompts = filter_prompts_by_ids(prompts, args.prompt_ids)
    except ValueError as exc:
        parser.error(str(exc))
    conditions = config["conditions"]
    system_prompt = config["system_prompt"].strip()

    all_tasks = build_task_list(prompts, conditions)
    logger.info("Salida: %s", OUTPUT_DIR.resolve())
    if args.prompt_ids:
        logger.info("Filtro --prompt-ids: %s", args.prompt_ids)
    logger.info("Total tasks: %d (%d prompts x %d conditions)", len(all_tasks), len(prompts), len(conditions))
    logger.info("Mode: %s", args.mode)

    completed = load_completed_keys(RAW_FILE, ["prompt_id", "condition_id"])
    remaining = len(all_tasks) - len(completed)
    logger.info("Already completed: %d. Remaining: %d", len(completed), remaining)

    if args.dry_run:
        logger.info("=== DRY RUN (%s mode) ===", args.mode)
        by_provider: dict[str, int] = {}
        for t in all_tasks:
            key = (t["prompt_id"], t["condition_id"])
            if key not in completed:
                by_provider[t["provider"]] = by_provider.get(t["provider"], 0) + 1
        for prov, count in sorted(by_provider.items()):
            logger.info("  %s: %d calls pending", prov, count)
        if args.mode == "batch":
            logger.info("Batch mode: 50%% discount, results within 24h (Anthropic usually <1h)")
        else:
            logger.info("Estimated time: ~%.0f min (at 1s/call)", remaining / 60)

        plan_path = OUTPUT_DIR / "dry_run_plan.json"
        plan = {
            "dry_run": True,
            "mode": args.mode,
            "output_dir": str(OUTPUT_DIR.resolve()),
            "prompt_ids_filter": args.prompt_ids,
            "prompts_in_run": [p["id"] for p in prompts],
            "total_tasks": len(all_tasks),
            "already_completed_keys": len(completed),
            "remaining_tasks": remaining,
            "pending_by_provider": dict(sorted(by_provider.items())),
            "nota": (
                "Sin --dry-run se escriben raw_responses.jsonl, generation_log.csv y (en batch) "
                "el estado del tracker en esta carpeta."
            ),
        }
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)
        logger.info("Plan guardado en %s (no hay llamadas API en dry-run).", plan_path.resolve())
        return

    if remaining == 0:
        logger.info("All tasks already completed. Nothing to do.")
        generate_log_csv([])
        return

    # Group tasks by provider
    tasks_by_provider: dict[str, list[dict]] = {}
    for task in all_tasks:
        prov = task["provider"]
        tasks_by_provider.setdefault(prov, []).append(task)

    if args.mode == "batch":
        all_results = generate_batch(tasks_by_provider, system_prompt, completed, logger)
    else:
        # Interactive mode (original logic)
        all_results: list[GenerationRecord] = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}
            for provider, tasks in tasks_by_provider.items():
                fut = executor.submit(
                    generate_for_provider,
                    provider, tasks, system_prompt, completed, logger,
                )
                futures[fut] = provider

            for fut in as_completed(futures):
                provider = futures[fut]
                try:
                    results = fut.result()
                    all_results.extend(results)
                    logger.info("Provider %s completed: %d results", provider, len(results))
                except Exception as exc:
                    logger.error("Provider %s failed: %s", provider, exc)

    # Generate summary CSV
    generate_log_csv(all_results)

    # Final summary
    success = sum(1 for r in all_results if r.response_status == "success")
    errors = sum(1 for r in all_results if r.response_status in ("error", "exclusion_tecnica", "empty"))
    logger.info("Generation complete. Success: %d, Errors: %d, Total: %d", success, errors, len(all_results))

    # Post-execution verification report (spec section 10) — solo corrida completa 55x6
    if args.prompt_ids or args.skip_verification:
        logger.info("Informe de verificacion (330 registros) omitido: corrida parcial o --skip-verification.")
    else:
        verification_report(logger)


if __name__ == "__main__":
    main()
