"""Punto 6 del encargo: reproducibilidad por reejecucion (endpoints moviles).

Reejecuta el pipeline de evaluacion (rol juez_unico) sobre una submuestra de
>=50 chistes, 3 veces de forma independiente, y mide:

  - Estabilidad de la PUNTUACION: ICC(2,1) — modelo de dos vias aleatorio,
    acuerdo absoluto, item unico — con IC. Tambien ICC(2,k) para el agregado.
  - Estabilidad del ORDEN: W de Kendall entre los 3 rankings + rho de Spearman
    pareado promedio.
  - Por item: media +/- rango (y coeficiente de variacion) a traves de las 3 corridas.

REQUISITOS:
  - Claves de API validas en el entorno (.env) para los 3 proveedores.
  - Tiene COSTE monetario real (50 chistes x 3 modelos x 3 corridas = 450 llamadas).

Reglas:
  - Semilla fija para la SELECCION de la submuestra (no para la API, que es
    estocastica por diseno: justamente medimos esa variabilidad).
  - Reporta version de modelo y parametros; los no fijables se declaran como
    fuente de variabilidad.

Uso:
    uv run python -m src.reproducibility_rerun --dry-run        # plan sin llamar API
    uv run python -m src.reproducibility_rerun --n 50 --runs 3  # ejecucion real
    uv run python -m src.reproducibility_rerun --analyze-only   # solo recomputa
                                                                # metricas de un JSON previo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = Path("data/analysis")
RAW_RERUN = OUTPUT_DIR / "reproducibility_raw.jsonl"
RESULT = OUTPUT_DIR / "reproducibility_result.json"
SEED_SUBSET = 20260524
DIM = "gracia"  # dimension de estabilidad principal


# ─────────────────────────────────────────────────────────────────
# ICC(2,1) y ICC(2,k) — dos vias aleatorio, acuerdo absoluto
# ─────────────────────────────────────────────────────────────────
def icc_2(data: np.ndarray) -> dict:
    """ICC(2,1) e ICC(2,k) con IC al 95%.

    data: matriz n_items x k_raters (aqui k = numero de corridas).
    Modelo de dos vias aleatorio (Shrout & Fleiss 1979), acuerdo absoluto.
    """
    n, k = data.shape
    grand = data.mean()
    # Medias por fila (item) y columna (corrida)
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)
    # Sumas de cuadrados
    SST = ((data - grand) ** 2).sum()
    SSR = k * ((row_means - grand) ** 2).sum()      # entre items
    SSC = n * ((col_means - grand) ** 2).sum()      # entre corridas
    SSE = SST - SSR - SSC                            # residual
    # Medias cuadraticas
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    # ICC(2,1) acuerdo absoluto
    denom1 = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    icc1 = (MSR - MSE) / denom1 if denom1 != 0 else float("nan")
    # ICC(2,k) acuerdo absoluto
    denomk = MSR + (MSC - MSE) / n
    icck = (MSR - MSE) / denomk if denomk != 0 else float("nan")

    # IC aproximado para ICC(2,1) (McGraw & Wong 1996)
    # Usamos la aproximacion F clasica
    try:
        a = (k * icc1) / (n * (1 - icc1))
        b = 1 + (k * icc1 * (n - 1)) / (n * (1 - icc1))
        v = (a * MSC + b * MSE) ** 2 / (
            (a * MSC) ** 2 / (k - 1) + (b * MSE) ** 2 / ((n - 1) * (k - 1))
        )
        F_lo = stats.f.ppf(1 - 0.025, n - 1, v)
        F_hi = stats.f.ppf(1 - 0.025, v, n - 1)
        Fobs = MSR / MSE
        lo = (Fobs / F_lo - 1) / (k + (Fobs / F_lo - 1))
        hi = (Fobs * F_hi - 1) / (k + (Fobs * F_hi - 1))
    except Exception:
        lo, hi = float("nan"), float("nan")

    return {
        "icc_2_1": round(float(icc1), 4),
        "icc_2_1_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "icc_2_k": round(float(icck), 4),
        "k_corridas": int(k),
        "n_items": int(n),
        "interpretacion": _icc_label(icc1),
    }


def _icc_label(v: float) -> str:
    if np.isnan(v):
        return "indeterminado"
    if v < 0.5:
        return "pobre"
    if v < 0.75:
        return "moderada"
    if v < 0.9:
        return "buena"
    return "excelente"


def kendall_w(rankings: np.ndarray) -> float:
    """W de Kendall sobre k rankings (k filas x n items, valores = puntuaciones)."""
    # rankings: matriz n_items x k_corridas de PUNTUACIONES; rankeamos por columna
    k = rankings.shape[1]
    n = rankings.shape[0]
    ranks = np.apply_along_axis(stats.rankdata, 0, rankings)  # rank dentro de cada corrida
    rank_sums = ranks.sum(axis=1)
    S = ((rank_sums - rank_sums.mean()) ** 2).sum()
    W = 12 * S / (k ** 2 * (n ** 3 - n))
    return float(W)


def analyze(raw_path: Path) -> dict:
    """Recomputa metricas de reproducibilidad desde el JSONL de corridas."""
    rows = []
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    # Promediar sobre modelos evaluadores para tener 1 score por (chiste, corrida)
    piv = df.pivot_table(index="joke_id", columns="run", values="score", aggfunc="mean")
    piv = piv.dropna()
    data = piv.values  # n_items x k_corridas

    icc = icc_2(data)
    W = kendall_w(data)

    # rho Spearman pareado promedio entre corridas
    k = data.shape[1]
    rhos = []
    for i in range(k):
        for j in range(i + 1, k):
            rho = stats.spearmanr(data[:, i], data[:, j]).statistic
            rhos.append(rho)
    rho_medio = float(np.mean(rhos)) if rhos else float("nan")

    # Dispersion por item
    item_disp = []
    for joke_id, vals in zip(piv.index, data):
        media = float(vals.mean())
        rango = float(vals.max() - vals.min())
        cv = float(vals.std() / media) if media else 0.0
        item_disp.append({"joke_id": joke_id, "media": round(media, 3),
                          "rango": round(rango, 3), "cv": round(cv, 3)})

    return {
        "n_items": int(data.shape[0]),
        "k_corridas": int(data.shape[1]),
        "icc": icc,
        "kendall_w_orden": round(W, 4),
        "rho_spearman_pareado_medio": round(rho_medio, 4),
        "dispersion_por_item": item_disp,
        "cv_medio": round(float(np.mean([d["cv"] for d in item_disp])), 4),
        "rango_medio": round(float(np.mean([d["rango"] for d in item_disp])), 4),
    }


def run_reevaluation(n: int, runs: int, dry_run: bool) -> None:
    """Ejecuta las reejecuciones llamando al pipeline de evaluacion."""
    from src.evaluate import (load_corpus, load_mapping, load_eval_config,
                              get_client, build_eval_tasks, evaluate_single)
    from src.utils.audit import setup_logging

    logger = setup_logging(OUTPUT_DIR / "reproducibility.log", "repro")
    corpus = load_corpus("data/corpus/anonymized_corpus.jsonl")
    mapping = load_mapping("data/traceability/mapping.json")
    eval_config = load_eval_config()

    rng = np.random.default_rng(SEED_SUBSET)
    idx = rng.choice(len(corpus), size=min(n, len(corpus)), replace=False)
    subset = [corpus[i] for i in sorted(idx)]
    print(f"Submuestra: {len(subset)} chistes (semilla {SEED_SUBSET})")

    tasks = build_eval_tasks(subset, mapping)
    tasks = [t for t in tasks if t["evaluator_role"] == "juez_unico"]
    print(f"Tareas juez_unico por corrida: {len(tasks)} "
          f"({len(subset)} chistes x 3 modelos evaluadores)")
    print(f"Total llamadas planificadas: {len(tasks) * runs} ({runs} corridas)")

    if dry_run:
        print("\n[DRY-RUN] No se llama a la API. Plan listo.")
        return

    clients = {p: get_client(p) for p in ["openai", "anthropic", "google"]}
    with open(RAW_RERUN, "w", encoding="utf-8") as f:
        for run_id in range(1, runs + 1):
            print(f"\n=== CORRIDA {run_id}/{runs} ===")
            for t in tasks:
                client = clients[t["evaluator_provider"]]
                rec = evaluate_single(client, eval_config, t, logger)
                score = (rec.scores or {}).get(DIM) if rec.scores else None
                f.write(json.dumps({
                    "run": run_id,
                    "joke_id": t["joke_id"],
                    "evaluator_provider": t["evaluator_provider"],
                    "score": score,
                }, ensure_ascii=False) + "\n")
    print(f"\n[OK] Crudo guardado: {RAW_RERUN}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.analyze_only:
        if not RAW_RERUN.exists():
            print(f"[ERROR] No existe {RAW_RERUN}. Ejecuta primero las corridas.")
            return
        res = analyze(RAW_RERUN)
        RESULT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items()
                          if k != "dispersion_por_item"}, indent=2, ensure_ascii=False))
        print(f"\n[OK] {RESULT}")
        return

    run_reevaluation(args.n, args.runs, args.dry_run)
    if not args.dry_run and RAW_RERUN.exists():
        res = analyze(RAW_RERUN)
        RESULT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {RESULT}")


if __name__ == "__main__":
    main()
