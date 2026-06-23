"""Punto 6 (reproducibilidad) via BATCH — 50% mas barato e inmune al cuelgue.

Reejecuta la evaluacion (rol juez_unico) sobre >=50 chistes, 3 corridas
independientes, usando la infraestructura de batch de los 3 proveedores.
A diferencia del modo interactivo, el batch es "enviar y consultar" (no hay
conexion larga que se cuelgue) y aplica el descuento del 50%.

Disenado para ser RESUMIBLE: guarda los batch_id en un archivo de estado.
Si se interrumpe durante el polling, basta re-ejecutar y cosechara los
resultados de los batches ya enviados.

Metricas (identicas al script interactivo, calculadas por reproducibility_rerun.analyze):
  - ICC(2,1) de dos vias aleatorio, acuerdo absoluto, con IC.
  - W de Kendall entre las 3 corridas (estabilidad del orden).
  - Dispersion por item (rango, CV).

Uso:
    uv run python -m src.reproducibility_batch --dry-run     # plan, sin enviar
    uv run python -m src.reproducibility_batch               # enviar + cosechar
    uv run python -m src.reproducibility_batch --harvest     # solo cosechar (resume)
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from src.evaluate import (load_corpus, load_mapping, load_eval_config,
                          build_eval_tasks, get_batch_client)
from src.api.batch.common import BatchRequest, build_custom_id
from src.utils.schemas_eval import validar_evaluacion
from src.utils.audit import setup_logging

OUTPUT_DIR = Path("data/analysis")
RAW_RERUN = OUTPUT_DIR / "reproducibility_raw.jsonl"
STATE = OUTPUT_DIR / "reproducibility_batch_state.json"
RESULT = OUTPUT_DIR / "reproducibility_result.json"
SEED_SUBSET = 20260524
N_DEFAULT = 50
RUNS_DEFAULT = 3
DIM = "gracia"

PROVIDERS = ["openai", "anthropic", "google"]


def _eval_params(provider: str) -> tuple[dict, int]:
    """Params de evaluacion por proveedor (identicos a evaluate._build_eval_batch_requests)."""
    if provider == "openai":
        return {"reasoning_effort": "medium"}, 2000
    if provider == "anthropic":
        return {"thinking": {"type": "enabled", "budget_tokens": 8000}}, 10000
    return {"thinking_level": "medium", "temperature": 0.0, "seed": 42}, 2000


def build_requests(n: int, runs: int) -> dict[str, list[BatchRequest]]:
    """Construye BatchRequests juez_unico para n chistes x runs corridas, por proveedor.

    custom_id = repro__{joke}__{provider}__run{r}
    """
    corpus = load_corpus("data/corpus/anonymized_corpus.jsonl")
    mapping = load_mapping("data/traceability/mapping.json")
    eval_config = load_eval_config()

    rng = np.random.default_rng(SEED_SUBSET)
    idx = sorted(rng.choice(len(corpus), size=min(n, len(corpus)), replace=False))
    subset = [corpus[i] for i in idx]

    tasks = [t for t in build_eval_tasks(subset, mapping)
             if t["evaluator_role"] == "juez_unico"]

    by_provider: dict[str, list[BatchRequest]] = {p: [] for p in PROVIDERS}
    for r in range(1, runs + 1):
        for t in tasks:
            prov = t["evaluator_provider"]
            params, max_tok = _eval_params(prov)
            system_prompt = eval_config["roles"]["juez_unico"]["system_prompt"].strip()
            user_prompt = eval_config["user_prompt_template"].format(
                joke_id=t["joke_id"], joke_text=t["joke_text"],
                original_prompt=t["original_prompt"],
                evaluation_schema=eval_config["evaluation_schema"].strip(),
            )
            cid = build_custom_id("repro", t["joke_id"], prov, f"run{r}")
            by_provider[prov].append(BatchRequest(
                custom_id=cid, system_prompt=system_prompt, user_prompt=user_prompt,
                max_tokens=max_tok, params=params,
                metadata={"joke_id": t["joke_id"], "provider": prov, "run": r},
            ))
    return by_provider


def submit_all(by_provider: dict[str, list[BatchRequest]], logger) -> dict:
    """Envia un batch por proveedor; guarda estado (batch_id + custom_ids ordenados)."""
    state = {"batches": []}
    for prov in PROVIDERS:
        reqs = by_provider[prov]
        if not reqs:
            continue
        client = get_batch_client(prov)
        # Chunking solo si el cliente lo soporta (OpenAI por limite de tokens encolados)
        if hasattr(client, "split_by_enqueued_limit"):
            chunks = client.split_by_enqueued_limit(reqs)
        else:
            chunks = [reqs]
        for ci, chunk in enumerate(chunks):
            prepared = client.prepare_requests(chunk)
            batch_id = client.submit(prepared)
            logger.info("Enviado batch %s (%s chunk %d): %d requests",
                        batch_id, prov, ci + 1, len(chunk))
            state["batches"].append({
                "provider": prov,
                "batch_id": batch_id,
                "custom_ids": [r.custom_id for r in chunk],
            })
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def harvest(state: dict, logger) -> int:
    """Cosecha resultados de los batches; escribe reproducibility_raw.jsonl."""
    rows = []
    for job in state["batches"]:
        prov = job["provider"]
        client = get_batch_client(prov)
        logger.info("Cosechando %s batch %s ...", prov, job["batch_id"])
        results = client.retrieve_results(job["batch_id"])
        ordered = job.get("custom_ids", [])
        # Algunos proveedores devuelven custom_ids "inline_N": remapear por orden
        for i, res in enumerate(results):
            if res.custom_id.startswith("inline_") and i < len(ordered):
                res.custom_id = ordered[i]
        for res in results:
            parts = res.custom_id.split("__")
            # repro__{joke}__{provider}__run{r}
            joke_id = parts[1] if len(parts) > 1 else ""
            run = int(parts[3].replace("run", "")) if len(parts) > 3 else 0
            score = None
            if res.status == "success":
                val = validar_evaluacion(res.text)
                if val.get("valid"):
                    score = (val["data"].get("scores") or {}).get(DIM)
            rows.append({"run": run, "joke_id": joke_id,
                         "evaluator_provider": prov, "score": score})

    with open(RAW_RERUN, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = sum(1 for r in rows if r["score"] is not None)
    logger.info("Cosechados %d resultados (%d con score valido)", len(rows), n_ok)
    return n_ok


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--runs", type=int, default=RUNS_DEFAULT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--harvest", action="store_true", help="solo cosechar batches ya enviados")
    args = ap.parse_args()

    logger = setup_logging(OUTPUT_DIR / "reproducibility_batch.log", "repro_batch")

    if args.harvest:
        if not STATE.exists():
            print("[ERROR] No hay estado de batch previo.")
            return
        state = json.loads(STATE.read_text(encoding="utf-8"))
        n_ok = harvest(state, logger)
        if n_ok:
            from src.reproducibility_rerun import analyze
            res = analyze(RAW_RERUN)
            RESULT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({k: v for k, v in res.items()
                              if k != "dispersion_por_item"}, indent=2, ensure_ascii=False))
            print(f"[OK] {RESULT}")
        return

    by_provider = build_requests(args.n, args.runs)
    total = sum(len(v) for v in by_provider.values())
    print(f"Submuestra: {args.n} chistes x {args.runs} corridas = {total} requests")
    for p in PROVIDERS:
        print(f"  {p}: {len(by_provider[p])} requests")

    if args.dry_run:
        print("\n[DRY-RUN] No se envia nada. Plan listo.")
        return

    state = submit_all(by_provider, logger)
    print(f"\n[OK] {len(state['batches'])} batches enviados. Estado: {STATE}")
    print("Polling concurrente (puede tardar minutos a horas)...")

    # Poll concurrente
    def poll_one(job):
        client = get_batch_client(job["provider"])
        return job["provider"], job["batch_id"], client.poll(job["batch_id"])

    with ThreadPoolExecutor(max_workers=max(3, len(state["batches"]))) as ex:
        futs = {ex.submit(poll_one, j): j for j in state["batches"]}
        for fut in as_completed(futs):
            prov, bid, status = fut.result()
            print(f"  {prov} batch {bid}: {status}")

    # Cosechar
    n_ok = harvest(state, logger)
    if n_ok:
        from src.reproducibility_rerun import analyze
        res = analyze(RAW_RERUN)
        RESULT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== RESULTADO REPRODUCIBILIDAD ===")
        print(json.dumps({k: v for k, v in res.items()
                          if k != "dispersion_por_item"}, indent=2, ensure_ascii=False))
        print(f"[OK] {RESULT}")


if __name__ == "__main__":
    main()
