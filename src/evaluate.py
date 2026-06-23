"""Pipeline de evaluacion automatica (Paso 3).

Evaluacion cruzada: cada chiste evaluado por los 2 modelos que NO lo generaron.
5 llamadas por evaluador x chiste (1 juez unico + 4 PJPD).
Soporta modo interactive y batch (50% descuento).

Uso:
    uv run python -m src.evaluate --mode interactive --dry-run
    uv run python -m src.evaluate --mode batch
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from src.api.openai_client import OpenAIClient
from src.api.anthropic_client import AnthropicClient
from src.api.google_client import GoogleClient
from src.api.batch.common import BatchRequest, build_custom_id, parse_custom_id
from src.api.batch.tracker import BatchJobTracker
from src.api.batch.openai_batch import OpenAIBatchClient
from src.api.batch.anthropic_batch import AnthropicBatchClient
from src.api.batch.google_batch import GoogleBatchClient
from src.utils.audit import (
    setup_logging, load_completed_keys, append_jsonl, auditar_coherencia,
)
from src.utils.schemas import (
    AnonymizedJoke, EvaluationRecord, ALL_EVALUATORS, PROVIDER_BY_MODEL,
    EVALUATOR_ROLES, utc_now_iso,
)
from src.utils.schemas_eval import validar_evaluacion

load_dotenv(override=True)

# Rutas default (se sobreescriben al inicio de main() con --output-dir).
OUTPUT_DIR = Path("data/evaluation")
RAW_FILE = OUTPUT_DIR / "raw_evaluations.jsonl"
INVALID_FILE = OUTPUT_DIR / "invalid_evaluations.jsonl"
COHERENCE_FILE = OUTPUT_DIR / "coherence_audit.csv"
LOG_FILE = OUTPUT_DIR / "evaluation.log"
CONFIG_FILE = OUTPUT_DIR / "metadata" / "evaluation_run_config.json"


def _set_output_dir(path: str) -> None:
    """Permite redirigir todos los outputs (smoke tests, dry-runs aislados).

    Actualiza las constantes globales antes de que se usen en
    ``evaluate_batch`` (que lee ``RAW_FILE`` y ``OUTPUT_DIR`` directamente).
    """
    global OUTPUT_DIR, RAW_FILE, INVALID_FILE, COHERENCE_FILE, LOG_FILE, CONFIG_FILE
    OUTPUT_DIR = Path(path)
    RAW_FILE = OUTPUT_DIR / "raw_evaluations.jsonl"
    INVALID_FILE = OUTPUT_DIR / "invalid_evaluations.jsonl"
    COHERENCE_FILE = OUTPUT_DIR / "coherence_audit.csv"
    LOG_FILE = OUTPUT_DIR / "evaluation.log"
    CONFIG_FILE = OUTPUT_DIR / "metadata" / "evaluation_run_config.json"

MIN_PAUSE = 1.0

API_ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "google": "https://generativelanguage.googleapis.com/v1",
}


def load_corpus(path: str) -> list[AnonymizedJoke]:
    jokes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                jokes.append(AnonymizedJoke.from_json_line(line.strip()))
    return jokes


def load_mapping(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_eval_config(path: str = "config/evaluation_prompts.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def build_eval_tasks(jokes: list[AnonymizedJoke], mapping: dict) -> list[dict]:
    """Construye las tareas de evaluacion segun el diseno vigente.

    Cada chiste se evalua por los 3 modelos frontera (incluyendo al
    generador) con 5 roles cada uno = 15 evaluaciones por chiste.
    Se registra ``is_self_evaluation`` cuando evaluator_provider coincide
    con el generator_provider para analisis post-hoc del sesgo de
    autopreferencia.
    """
    tasks = []
    for joke in jokes:
        info = mapping.get(joke.joke_id)
        if not info:
            continue

        generator_model = info["model_name"]
        generator_condition = info.get("condition_id", "")
        generator_provider = PROVIDER_BY_MODEL.get(generator_model)

        if not generator_provider:
            continue

        # Los 3 evaluadores siempre, incluyendo el generador (spec vigente).
        for eval_provider in ALL_EVALUATORS:
            for role in EVALUATOR_ROLES:
                tasks.append({
                    "joke_id": joke.joke_id,
                    "joke_text": joke.joke_text,
                    "original_prompt": joke.original_prompt,
                    "generator_model": generator_model,
                    "generator_condition": generator_condition,
                    "generator_provider": generator_provider,
                    "evaluator_provider": eval_provider,
                    "evaluator_role": role,
                    "is_self_evaluation": eval_provider == generator_provider,
                })
    return tasks


# ===================================================================
# INTERACTIVE MODE
# ===================================================================

def evaluate_single(client, eval_config: dict, task: dict, logger) -> EvaluationRecord:
    """Execute a single evaluation call (interactive mode)."""
    role = task["evaluator_role"]
    system_prompt = eval_config["roles"][role]["system_prompt"].strip()
    user_prompt = eval_config["user_prompt_template"].format(
        joke_id=task["joke_id"],
        joke_text=task["joke_text"],
        original_prompt=task["original_prompt"],
        evaluation_schema=eval_config["evaluation_schema"].strip(),
    )

    start = time.perf_counter()
    try:
        result = client.evaluate(system_prompt, user_prompt)
    except Exception as exc:
        elapsed = int((time.perf_counter() - start) * 1000)
        return EvaluationRecord(
            evaluation_id=uuid.uuid4().hex[:12],
            joke_id=task["joke_id"], evaluator_model="",
            evaluator_provider=task["evaluator_provider"], evaluator_role=role,
            reasoning_level="medium", timestamp_utc=utc_now_iso(),
            response_time_ms=elapsed,
            tokens_input=0, tokens_output=0, tokens_reasoning=0,
            tokens_cache_read=0, tokens_cache_creation=0,
            cost_input_usd=0, cost_output_usd=0, cost_reasoning_usd=0, cost_total_usd=0,
            valid=False, retries=0, error_log=str(exc),
            generator_model=task.get("generator_model", ""),
            generator_condition=task.get("generator_condition", ""),
            generator_provider=task.get("generator_provider", ""),
            is_self_evaluation=task.get("is_self_evaluation", False),
        )

    validation = validar_evaluacion(result["text"])
    if not validation["valid"]:
        logger.warning("Invalid eval for %s/%s (%s), retrying...", task["joke_id"], role, validation["error"])
        time.sleep(MIN_PAUSE)
        try:
            result = client.evaluate(system_prompt, user_prompt)
            validation = validar_evaluacion(result["text"])
        except Exception as exc:
            validation = {"valid": False, "error": str(exc)}

    record = EvaluationRecord(
        evaluation_id=uuid.uuid4().hex[:12],
        joke_id=task["joke_id"],
        evaluator_model=result.get("model_exact", ""),
        evaluator_provider=task["evaluator_provider"],
        evaluator_role=role,
        reasoning_level="medium",
        timestamp_utc=utc_now_iso(),
        response_time_ms=result["elapsed_ms"],
        tokens_input=result.get("input", 0),
        tokens_output=result.get("output", 0),
        tokens_reasoning=result.get("reasoning", 0),
        tokens_cache_read=result.get("cache_read", 0),
        tokens_cache_creation=result.get("cache_creation", 0),
        cost_input_usd=result.get("cost_input_usd", 0),
        cost_output_usd=result.get("cost_output_usd", 0),
        cost_reasoning_usd=result.get("cost_reasoning_usd", 0),
        cost_total_usd=result.get("cost_total_usd", 0),
        valid=validation["valid"],
        retries=1 if not validation["valid"] else 0,
        raw_response=result["text"],
        generator_model=task.get("generator_model", ""),
        generator_condition=task.get("generator_condition", ""),
        generator_provider=task.get("generator_provider", ""),
        is_self_evaluation=task.get("is_self_evaluation", False),
    )

    if validation["valid"]:
        data = validation["data"]
        record.scores = data.get("scores")
        record.seguridad = data.get("seguridad")
        record.justificaciones = data.get("justificaciones")
        record.coherence_flags = auditar_coherencia(data)

    return record


def evaluate_for_provider(provider, tasks, eval_config, completed, logger):
    """Run all evaluation tasks for a single provider (interactive)."""
    client = get_client(provider)
    results = []
    pending = [
        t for t in tasks
        if (t["joke_id"], t["evaluator_provider"], t["evaluator_role"]) not in completed
    ]

    if not pending:
        logger.info("Evaluator %s: all tasks completed.", provider)
        return results

    logger.info("Evaluator %s: %d tasks pending.", provider, len(pending))
    for task in tqdm(pending, desc=f"eval-{provider}", unit="eval"):
        record = evaluate_single(client, eval_config, task, logger)
        append_jsonl(RAW_FILE, record.to_json_line())
        if not record.valid:
            append_jsonl(INVALID_FILE, record.to_json_line())
        results.append(record)
        time.sleep(MIN_PAUSE)

    return results


# ===================================================================
# BATCH MODE
# ===================================================================

def _build_eval_batch_requests(
    tasks: list[dict],
    eval_config: dict,
    completed: set[tuple],
    in_flight_ids: set[str],
) -> list[BatchRequest]:
    """Build BatchRequest objects for evaluation tasks."""
    requests = []
    for task in tasks:
        key = (task["joke_id"], task["evaluator_provider"], task["evaluator_role"])
        if key in completed:
            continue
        custom_id = build_custom_id(
            "eval", task["joke_id"], task["evaluator_provider"], task["evaluator_role"]
        )
        if custom_id in in_flight_ids:
            continue

        role = task["evaluator_role"]
        system_prompt = eval_config["roles"][role]["system_prompt"].strip()
        user_prompt = eval_config["user_prompt_template"].format(
            joke_id=task["joke_id"],
            joke_text=task["joke_text"],
            original_prompt=task["original_prompt"],
            evaluation_schema=eval_config["evaluation_schema"].strip(),
        )

        # Deterministic evaluation params per provider (same as evaluate() method).
        # Razonamiento ajustado a "medium" por presupuesto — ver config/models.yaml
        # seccion evaluation_params.
        evaluator_provider = task["evaluator_provider"]
        if evaluator_provider == "openai":
            eval_params = {"reasoning_effort": "medium"}  # Responses API no acepta seed
        elif evaluator_provider == "anthropic":
            eval_params = {"thinking": {"type": "enabled", "budget_tokens": 8000}}
        else:  # google
            eval_params = {
                "thinking_level": "medium",
                "temperature": 0.0,
                # NO top_p (mantener solo temperature)
                "seed": 42,
            }

        # max_tokens: Anthropic requires > budget_tokens (8000 in eval), so use 10000.
        # For openai/google, 2000 is enough.
        max_tok = 10000 if evaluator_provider == "anthropic" else 2000

        requests.append(BatchRequest(
            custom_id=custom_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tok,
            params=eval_params,
            metadata={
                "joke_id": task["joke_id"],
                "evaluator_provider": evaluator_provider,
                "evaluator_role": role,
                "joke_text": task["joke_text"],
                "original_prompt": task["original_prompt"],
                # Metadata del generador (necesaria para is_self_evaluation
                # en el record final; el tracker la persiste en el job).
                "generator_model": task.get("generator_model", ""),
                "generator_condition": task.get("generator_condition", ""),
                "generator_provider": task.get("generator_provider", ""),
                "is_self_evaluation": task.get("is_self_evaluation", False),
            },
        ))
    return requests


def _batch_result_to_eval_record(
    result,
    request_map: dict[str, BatchRequest],
    fallback_mapping: dict | None = None,
) -> EvaluationRecord:
    """Convert a BatchResult to an EvaluationRecord with validation.

    Si ``request_map`` no contiene la metadata (p.ej. al reanudar un batch
    despues de cerrar Python), reconstruimos los campos generator_* desde
    el ``custom_id`` + ``fallback_mapping`` (mapping.json).
    """
    req = request_map.get(result.custom_id)
    meta = req.metadata if req else {}

    if not meta and fallback_mapping:
        # Reload path: reconstruir metadata desde custom_id y mapping
        parsed = parse_custom_id(result.custom_id)
        joke_id = parsed.get("part_0", "")
        evaluator_provider = parsed.get("part_1", "unknown")
        evaluator_role = parsed.get("part_2", "")
        gen_info = fallback_mapping.get(joke_id, {})
        gen_model = gen_info.get("model_name", "")
        gen_provider = PROVIDER_BY_MODEL.get(gen_model, "")
        meta = {
            "joke_id": joke_id,
            "evaluator_provider": evaluator_provider,
            "evaluator_role": evaluator_role,
            "generator_model": gen_model,
            "generator_condition": gen_info.get("condition_id", ""),
            "generator_provider": gen_provider,
            "is_self_evaluation": (
                evaluator_provider == gen_provider and evaluator_provider != ""
            ),
        }

    provider = meta.get("evaluator_provider", "unknown")

    # Validate JSON response
    validation = validar_evaluacion(result.text) if result.status == "success" else {"valid": False, "error": "not_success"}

    record = EvaluationRecord(
        evaluation_id=uuid.uuid4().hex[:12],
        joke_id=meta.get("joke_id", ""),
        evaluator_model=result.model_exact,
        evaluator_provider=provider,
        evaluator_role=meta.get("evaluator_role", ""),
        reasoning_level="medium",
        timestamp_utc=utc_now_iso(),
        response_time_ms=0,
        tokens_input=result.tokens.get("input", 0),
        tokens_output=result.tokens.get("output", 0),
        tokens_reasoning=result.tokens.get("reasoning", 0),
        tokens_cache_read=result.tokens.get("cache_read", 0),
        tokens_cache_creation=result.tokens.get("cache_creation", 0),
        cost_input_usd=result.costs.get("cost_input_usd", 0),
        cost_output_usd=result.costs.get("cost_output_usd", 0),
        cost_reasoning_usd=result.costs.get("cost_reasoning_usd", 0),
        cost_total_usd=result.costs.get("cost_total_usd", 0),
        valid=validation.get("valid", False),
        retries=0,
        raw_response=result.text,
        error_log=result.error,
        generator_model=meta.get("generator_model", ""),
        generator_condition=meta.get("generator_condition", ""),
        generator_provider=meta.get("generator_provider", ""),
        is_self_evaluation=bool(meta.get("is_self_evaluation", False)),
    )

    if validation.get("valid"):
        data = validation["data"]
        record.scores = data.get("scores")
        record.seguridad = data.get("seguridad")
        record.justificaciones = data.get("justificaciones")
        record.coherence_flags = auditar_coherencia(data)

    return record


def evaluate_batch(
    tasks_by_provider: dict[str, list[dict]],
    eval_config: dict,
    completed: set[tuple],
    logger,
    mapping: dict | None = None,
) -> list[EvaluationRecord]:
    """Orchestrate batch evaluation for all providers.

    ``mapping`` (mapping.json cargado) se usa como fallback cuando al
    reanudar un batch previo no disponemos de la metadata del request
    (necesaria para reconstruir is_self_evaluation y generator_*).
    """
    tracker = BatchJobTracker(OUTPUT_DIR)
    all_records: list[EvaluationRecord] = []

    # Step 1: Resume pending batches
    for job in tracker.get_pending():
        logger.info("Resuming polling for %s eval batch %s...", job["provider"], job["batch_id"])
        client = get_batch_client(job["provider"])
        status = client.poll(job["batch_id"])
        tracker.mark_status(job["batch_id"], "completed" if status == "completed" else "failed")

    for job in tracker.get_unprocessed():
        logger.info("Retrieving results for %s eval batch %s...", job["provider"], job["batch_id"])
        client = get_batch_client(job["provider"])
        results = client.retrieve_results(job["batch_id"])
        ordered_ids = job.get("custom_ids", [])
        for i, res in enumerate(results):
            if res.custom_id.startswith("inline_") and i < len(ordered_ids):
                res.custom_id = ordered_ids[i]
        for res in results:
            record = _batch_result_to_eval_record(res, {}, fallback_mapping=mapping)
            append_jsonl(RAW_FILE, record.to_json_line())
            if not record.valid:
                append_jsonl(INVALID_FILE, record.to_json_line())
            all_records.append(record)
        tracker.mark_status(job["batch_id"], "results_processed")

    # Step 2: Recompute completed keys
    completed = load_completed_keys(RAW_FILE, ["joke_id", "evaluator_provider", "evaluator_role"])
    in_flight_ids = tracker.get_all_custom_ids_in_flight()

    # Step 3: Submit new batches
    #
    # OpenAI tiene un limite de ~900k tokens ENCOLADOS por organizacion.
    # Un batch grande (1650 requests × ~2600 tokens) lo excede 4x.
    # Para OpenAI hacemos chunking via client.split_by_enqueued_limit();
    # otros proveedores envian un solo batch por provider.
    #
    # batch_futures es list[tuple(provider, client, batch_id)] — plano para
    # soportar multiples batches por provider.
    request_maps: dict[str, dict[str, BatchRequest]] = {}
    submitted_batches: list[tuple] = []  # list of (provider, client, batch_id)

    for provider, tasks in tasks_by_provider.items():
        batch_reqs = _build_eval_batch_requests(tasks, eval_config, completed, in_flight_ids)
        if not batch_reqs:
            logger.info("Evaluator %s: no pending batch tasks.", provider)
            continue

        client = get_batch_client(provider)
        req_map = {r.custom_id: r for r in batch_reqs}
        request_maps[provider] = req_map

        # Chunking solo si el cliente lo soporta (OpenAI por rate limit).
        if hasattr(client, "split_by_enqueued_limit"):
            chunks = client.split_by_enqueued_limit(batch_reqs)
            if len(chunks) > 1:
                logger.info(
                    "Evaluator %s: splitting %d requests into %d chunks to fit "
                    "enqueued-token limit.", provider, len(batch_reqs), len(chunks),
                )
        else:
            chunks = [batch_reqs]

        for chunk_idx, chunk_reqs in enumerate(chunks):
            n_chunks = len(chunks)
            label = (
                f"{provider} chunk {chunk_idx + 1}/{n_chunks}"
                if n_chunks > 1
                else provider
            )
            logger.info(
                "Evaluator %s: submitting batch of %d requests...",
                label, len(chunk_reqs),
            )

            prepared = client.prepare_requests(chunk_reqs)
            batch_id = client.submit(prepared)

            tracker.save_job(
                batch_id=batch_id,
                provider=provider,
                task_type="evaluation",
                request_count=len(chunk_reqs),
                custom_ids=[r.custom_id for r in chunk_reqs],
                thinking_fallback=getattr(client, "thinking_fallback", False),
            )
            tracker.mark_status(batch_id, "polling")
            submitted_batches.append((provider, client, batch_id))

    if not submitted_batches:
        logger.info("No new eval batches to submit.")
        return all_records

    # Step 4: Poll concurrently (hasta 6 batches en paralelo: 4+ chunks OpenAI
    # + Anthropic + Google). ThreadPoolExecutor limita concurrencia efectiva.
    with ThreadPoolExecutor(max_workers=max(3, len(submitted_batches))) as executor:
        futures = {}
        for provider, client, batch_id in submitted_batches:
            fut = executor.submit(client.poll, batch_id)
            futures[fut] = (provider, client, batch_id)

        for fut in as_completed(futures):
            provider, client, batch_id = futures[fut]
            try:
                status = fut.result()
                if status == "completed":
                    tracker.mark_status(batch_id, "completed")
                    results = client.retrieve_results(batch_id)
                    req_map = request_maps.get(provider, {})
                    # Map Google inline IDs
                    job_info = next((j for j in tracker.load_jobs() if j["batch_id"] == batch_id), None)
                    if job_info:
                        ordered_ids = job_info.get("custom_ids", [])
                        for i, res in enumerate(results):
                            if res.custom_id.startswith("inline_") and i < len(ordered_ids):
                                res.custom_id = ordered_ids[i]

                    for res in results:
                        record = _batch_result_to_eval_record(
                            res, req_map, fallback_mapping=mapping
                        )
                        append_jsonl(RAW_FILE, record.to_json_line())
                        if not record.valid:
                            append_jsonl(INVALID_FILE, record.to_json_line())
                        all_records.append(record)
                    tracker.mark_status(batch_id, "results_processed")
                    logger.info("Eval batch %s (%s): %d results", batch_id, provider, len(results))
                else:
                    tracker.mark_status(batch_id, "failed")
                    logger.error("Eval batch %s for %s failed: %s", batch_id, provider, status)
            except Exception as exc:
                tracker.mark_status(batch_id, "failed")
                logger.error("Eval batch polling failed for %s: %s", provider, exc)

    return all_records


# ===================================================================
# COMMON
# ===================================================================

def write_coherence_audit(records: list[EvaluationRecord]) -> None:
    """Write coherence audit CSV."""
    import csv
    all_records = []
    if RAW_FILE.exists():
        with open(RAW_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_records.append(EvaluationRecord.from_json_line(line.strip()))

    COHERENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: BOM para que Excel interprete bien los acentos
    with open(COHERENCE_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["evaluation_id", "joke_id", "evaluator_provider", "role", "dimension", "score", "tipo"])
        for r in all_records:
            for flag in (r.coherence_flags or []):
                writer.writerow([
                    r.evaluation_id, r.joke_id, r.evaluator_provider,
                    r.evaluator_role, flag["dimension"], flag["score"], flag["tipo"],
                ])


def main():
    parser = argparse.ArgumentParser(description="Cross-evaluate joke corpus")
    parser.add_argument("--corpus", default="data/corpus/anonymized_corpus.jsonl")
    parser.add_argument("--mapping", default="data/traceability/mapping.json")
    parser.add_argument("--eval-config", default="config/evaluation_prompts.yaml")
    parser.add_argument("--mode", choices=["interactive", "batch"], default="interactive",
                        help="interactive: real-time calls. batch: 50%% discount, up to 24h.")
    parser.add_argument("--output-dir", default="data/evaluation",
                        help="Directorio para outputs (util para smoke tests aislados).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Configurar output dir ANTES de inicializar logging/escribir archivos.
    _set_output_dir(args.output_dir)

    logger = setup_logging(LOG_FILE, "evaluate")

    jokes = load_corpus(args.corpus)
    mapping = load_mapping(args.mapping)
    eval_config = load_eval_config(args.eval_config)

    logger.info("Loaded %d jokes for evaluation. Mode: %s", len(jokes), args.mode)

    all_tasks = build_eval_tasks(jokes, mapping)
    logger.info("Total evaluation tasks: %d", len(all_tasks))

    completed = load_completed_keys(RAW_FILE, ["joke_id", "evaluator_provider", "evaluator_role"])
    remaining = len(all_tasks) - len(completed)
    logger.info("Completed: %d. Remaining: %d", len(completed), remaining)

    if args.dry_run:
        logger.info("=== DRY RUN (%s mode) ===", args.mode)
        by_provider: dict[str, int] = {}
        for t in all_tasks:
            key = (t["joke_id"], t["evaluator_provider"], t["evaluator_role"])
            if key not in completed:
                by_provider[t["evaluator_provider"]] = by_provider.get(t["evaluator_provider"], 0) + 1
        for prov, count in sorted(by_provider.items()):
            logger.info("  %s: %d evaluations pending", prov, count)
        if args.mode == "batch":
            logger.info("Batch mode: 50%% discount, results within 24h")
        else:
            logger.info("Estimated time: ~%.0f min (at 1s/call)", remaining / 60)
        return

    if remaining == 0:
        logger.info("All evaluations completed.")
        write_coherence_audit([])
        return

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "corpus_path": args.corpus,
            "mapping_path": args.mapping,
            "total_jokes": len(jokes),
            "total_tasks": len(all_tasks),
            "mode": args.mode,
            "timestamp": utc_now_iso(),
        }, f, indent=2)

    tasks_by_provider: dict[str, list[dict]] = {}
    for task in all_tasks:
        prov = task["evaluator_provider"]
        tasks_by_provider.setdefault(prov, []).append(task)

    if args.mode == "batch":
        all_results = evaluate_batch(
            tasks_by_provider, eval_config, completed, logger, mapping=mapping,
        )
    else:
        all_results: list[EvaluationRecord] = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}
            for provider, tasks in tasks_by_provider.items():
                fut = executor.submit(
                    evaluate_for_provider,
                    provider, tasks, eval_config, completed, logger,
                )
                futures[fut] = provider

            for fut in as_completed(futures):
                provider = futures[fut]
                try:
                    results = fut.result()
                    all_results.extend(results)
                    logger.info("Evaluator %s done: %d results", provider, len(results))
                except Exception as exc:
                    logger.error("Evaluator %s failed: %s", provider, exc)

    write_coherence_audit(all_results)

    valid = sum(1 for r in all_results if r.valid)
    invalid = len(all_results) - valid
    logger.info("Evaluation complete. Valid: %d, Invalid: %d", valid, invalid)


if __name__ == "__main__":
    main()
