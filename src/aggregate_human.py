"""Agregacion de evaluaciones humanas (joki-eval/joki-api).

Procesa las respuestas humanas almacenadas en la BD de ``joki-api`` y produce
un ranking por chiste con:

  - **Win rate** clasico: (wins + 0.5 * ties) / games
  - **ELO rating** con shuffle multiple para estabilidad (default 100 iters, K=32)
  - Conteos basicos: games, wins, losses, ties
  - Estrellas medias cuando el chiste fue ganador
  - Cruce con metadata del corpus (model, prompt, modo, categoria)

Filtrado de calidad
-------------------
Replica los criterios de ``joki-api/scripts/quality_report_strict.py`` para
incluir solo sesiones de calidad (default: GOLD + SILVER + BRONZE,
excluyendo FLAG/REJECT/ABANDON).

Uso
---
::

    # Default: niveles GOLD, SILVER, BRONZE (alta calidad)
    uv run python -m src.aggregate_human

    # Solo GOLD (analisis riguroso)
    uv run python -m src.aggregate_human --niveles GOLD

    # Personalizar iteraciones de ELO y K
    uv run python -m src.aggregate_human --elo-iters 500 --elo-k 16

Salidas en ``data/analysis/``:

  - ``human_jokes_ranking.csv`` — 1 fila por chiste con win_rate, ELO, etc.
  - ``human_pairs.csv``         — agregado por par (chiste_x, chiste_y, votos)
  - ``human_aggregation.log``   — log con conteos
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path("data/analysis")
LOG_FILE = OUTPUT_DIR / "human_aggregation.log"

# Umbrales (alineados con joki-api/scripts/quality_report_strict.py)
TH_RAPIDAS = 0.10
TH_EMPATES = 0.45
TH_DOMINANTE = 0.75
TH_MEDIANA_MS = 30000
TH_FEEDBACK_LEN = 10


def get_database_url() -> str:
    """Resuelve DATABASE_URL desde env o desde joki-api/.env.local."""
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    joki_api_env = Path("C:/Localrepo/joki-api/.env.local")
    if joki_api_env.exists():
        for line in joki_api_env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(
        "DATABASE_URL no encontrada. Define la env var o asegurate de tener "
        "C:/Localrepo/joki-api/.env.local"
    )


def evaluar_calidad(s: dict) -> tuple[int, str]:
    """Devuelve (n_criterios_ok, nivel) replicando quality_report_strict.py."""
    completo = s["completada_en"] is not None
    target_alcanzado = (s["pares_unicos"] or 0) >= (s["target_pairs"] or 50)
    n_estados = s["n_estados"] or 0
    feedback = (s["feedback"] or "").strip()
    feedback_ok = len(feedback) >= TH_FEEDBACK_LEN
    no_speed = (s["frac_rapidas"] or 0) <= TH_RAPIDAS
    empates_ok = (s["frac_empates"] or 0) <= TH_EMPATES
    no_unico = (s["frac_dominante"] or 0) <= TH_DOMINANTE
    mediana_ok = (s["tiempo_mediano"] or 0) >= TH_MEDIANA_MS
    sin_dups = (s["total_resp"] or 0) == (s["pares_unicos"] or 0)
    pais_ok = s["country_mismatch"] is not True

    flags = [
        completo, target_alcanzado, n_estados >= 3, feedback_ok,
        no_speed, empates_ok, no_unico, mediana_ok, sin_dups, pais_ok,
    ]
    n_ok = sum(1 for f in flags if f)

    if not completo:
        nivel = "ABANDON"
    elif (s["frac_empates"] or 0) >= 0.85 and (s["tiempo_mediano"] or 0) < 20000:
        nivel = "REJECT"
    elif n_ok == 10:
        nivel = "GOLD"
    elif n_ok == 9:
        nivel = "SILVER"
    elif n_ok >= 7:
        if not no_speed or not empates_ok or not no_unico:
            nivel = "FLAG"
        else:
            nivel = "BRONZE"
    elif n_ok >= 5:
        nivel = "FLAG"
    else:
        nivel = "REJECT"
    return n_ok, nivel


async def cargar_datos(db_url: str, niveles: set[str]) -> tuple[list[dict], list[dict]]:
    """Carga sesiones aceptables y todas sus respuestas."""
    import asyncpg

    conn = await asyncpg.connect(db_url, statement_cache_size=0)
    try:
        rows = await conn.fetch(
            """
            SELECT s.id, s.completada_en, s.pais, s.dialect_zone, s.target_pairs,
                   s.feedback, s.country_mismatch, s.es_excedente, s.entry_source,
                   s.prolific_pid,
                   COUNT(r.*) AS total_resp,
                   COUNT(DISTINCT (LEAST(r.chiste_a_id, r.chiste_b_id),
                                   GREATEST(r.chiste_a_id, r.chiste_b_id))) AS pares_unicos,
                   COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY r.tiempo_ms), 0)::INT
                     AS tiempo_mediano,
                   COALESCE(SUM((r.tiempo_ms < 2000)::int)::float
                            / NULLIF(COUNT(r.*), 0), 0) AS frac_rapidas,
                   COALESCE(SUM((r.voto = '=')::int)::float
                            / NULLIF(COUNT(r.*), 0), 0) AS frac_empates,
                   COALESCE(GREATEST(
                       SUM((r.voto = 'A')::int),
                       SUM((r.voto = 'B')::int)
                   )::float / NULLIF(COUNT(r.*), 0), 0) AS frac_dominante,
                   (SELECT COUNT(*) FROM sesion_estado_emocional ee
                    WHERE ee.sesion_id = s.id) AS n_estados
            FROM sesion s
            LEFT JOIN respuesta r ON r.sesion_id = s.id
            GROUP BY s.id
            ORDER BY s.creada_en
            """
        )
        sesiones_ok: list[dict] = []
        for r in rows:
            d = dict(r)
            n_ok, nivel = evaluar_calidad(d)
            d["nivel"] = nivel
            d["n_criterios_ok"] = n_ok
            if nivel in niveles:
                sesiones_ok.append(d)

        if not sesiones_ok:
            return [], []

        sids = [s["id"] for s in sesiones_ok]
        responses = await conn.fetch(
            """
            SELECT r.id AS resp_id, r.sesion_id,
                   r.chiste_a_id, r.chiste_b_id, r.voto, r.chiste_elegido_id,
                   r.dimensiones, r.estrellas, r.reaccion, r.swapped, r.tipo_par,
                   r.creada_en
            FROM respuesta r
            WHERE r.sesion_id = ANY($1::uuid[])
            ORDER BY r.creada_en
            """,
            sids,
        )
        return sesiones_ok, [dict(r) for r in responses]
    finally:
        await conn.close()


def calcular_winrate_y_estrellas(responses: list[dict]) -> pd.DataFrame:
    """Win rate, conteos y estrellas medias por chiste.

    Convencion:
      - voto='A' -> chiste_a_id gana
      - voto='B' -> chiste_b_id gana
      - voto='=' -> empate
      - estrellas: cuando hay ganador, aplican al ganador. En empate no se
        atribuyen a un chiste especifico (porque calificaron al par).
    """
    stats: dict[str, dict] = defaultdict(lambda: {
        "games": 0, "wins": 0, "losses": 0, "ties": 0,
        "stars_sum": 0.0, "stars_n": 0,
    })

    for r in responses:
        a, b = r["chiste_a_id"], r["chiste_b_id"]
        stats[a]["games"] += 1
        stats[b]["games"] += 1
        if r["voto"] == "A":
            stats[a]["wins"] += 1
            stats[b]["losses"] += 1
        elif r["voto"] == "B":
            stats[b]["wins"] += 1
            stats[a]["losses"] += 1
        else:  # empate
            stats[a]["ties"] += 1
            stats[b]["ties"] += 1
        if r["estrellas"] is not None and r["voto"] in ("A", "B"):
            ganador = a if r["voto"] == "A" else b
            stats[ganador]["stars_sum"] += float(r["estrellas"])
            stats[ganador]["stars_n"] += 1

    rows = []
    for cid, s in stats.items():
        wr = (s["wins"] + 0.5 * s["ties"]) / s["games"] if s["games"] else 0.0
        stars = s["stars_sum"] / s["stars_n"] if s["stars_n"] else None
        rows.append({
            "chiste_id": cid,
            "games": s["games"],
            "wins": s["wins"],
            "losses": s["losses"],
            "ties": s["ties"],
            "win_rate": round(wr, 4),
            "stars_mean_when_winner": round(stars, 2) if stars is not None else None,
            "stars_n_when_winner": s["stars_n"],
        })
    return pd.DataFrame(rows)


def calcular_elo(
    responses: list[dict],
    n_iters: int = 100,
    k: int = 32,
    seed: int = 42,
    initial: float = 1500.0,
) -> pd.DataFrame:
    """ELO rating estable: ``n_iters`` corridas con shuffle aleatorio.

    Cada iteracion procesa todas las respuestas en orden aleatorio distinto;
    se promedia el rating final por chiste sobre las iteraciones (reduce
    sensibilidad al orden).
    """
    rng = random.Random(seed)
    chistes = set()
    for r in responses:
        chistes.add(r["chiste_a_id"])
        chistes.add(r["chiste_b_id"])

    history: dict[str, list[float]] = {c: [] for c in chistes}

    for _ in range(n_iters):
        ratings = {c: initial for c in chistes}
        order = list(responses)
        rng.shuffle(order)
        for r in order:
            a, b = r["chiste_a_id"], r["chiste_b_id"]
            ra, rb = ratings[a], ratings[b]
            ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
            eb = 1.0 - ea
            if r["voto"] == "A":
                sa, sb = 1.0, 0.0
            elif r["voto"] == "B":
                sa, sb = 0.0, 1.0
            else:
                sa, sb = 0.5, 0.5
            ratings[a] = ra + k * (sa - ea)
            ratings[b] = rb + k * (sb - eb)
        for c, rt in ratings.items():
            history[c].append(rt)

    rows = []
    for c, rts in history.items():
        rows.append({
            "chiste_id": c,
            "elo_mean": round(float(np.mean(rts)), 1),
            "elo_std": round(float(np.std(rts)), 1),
        })
    return pd.DataFrame(rows)


def agregar_por_par(responses: list[dict]) -> pd.DataFrame:
    """Agregado por par (normalizado por LEAST/GREATEST)."""
    stats: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"n_games": 0, "wins_x": 0, "wins_y": 0, "ties": 0}
    )
    for r in responses:
        a, b = r["chiste_a_id"], r["chiste_b_id"]
        x, y = (a, b) if a < b else (b, a)  # x = LEAST, y = GREATEST
        s = stats[(x, y)]
        s["n_games"] += 1
        if r["voto"] == "=":
            s["ties"] += 1
        elif r["voto"] == "A":
            # ganador = a; mapear a x/y
            if a == x:
                s["wins_x"] += 1
            else:
                s["wins_y"] += 1
        elif r["voto"] == "B":
            if b == x:
                s["wins_x"] += 1
            else:
                s["wins_y"] += 1
    rows = [{"chiste_x": x, "chiste_y": y, **v} for (x, y), v in stats.items()]
    return pd.DataFrame(rows)


def cargar_mapping(path: str) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def setup_logger() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aggregate_human")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agregacion de evaluaciones humanas con win rate + ELO")
    parser.add_argument("--mapping", default="data/traceability/mapping.json",
                        help="Mapping de chiste_id -> metadata (model, prompt, ...)")
    parser.add_argument("--niveles", nargs="+",
                        default=["GOLD", "SILVER", "BRONZE"],
                        choices=["GOLD", "SILVER", "BRONZE", "FLAG", "REJECT"],
                        help="Niveles de calidad a incluir (default: GOLD SILVER BRONZE)")
    parser.add_argument("--elo-iters", type=int, default=100,
                        help="Iteraciones de ELO con shuffle (default 100)")
    parser.add_argument("--elo-k", type=int, default=32,
                        help="K-factor ELO (default 32)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger = setup_logger()

    db_url = get_database_url()
    logger.info("DB     : %s", db_url.split("@")[-1])
    logger.info("Niveles: %s", args.niveles)

    sesiones, responses = asyncio.run(cargar_datos(db_url, set(args.niveles)))
    logger.info("Sesiones aceptables: %d", len(sesiones))
    logger.info("Respuestas         : %d", len(responses))

    # Desglose por nivel
    por_nivel: dict[str, int] = defaultdict(int)
    for s in sesiones:
        por_nivel[s["nivel"]] += 1
    for nivel in ["GOLD", "SILVER", "BRONZE", "FLAG"]:
        if nivel in por_nivel:
            logger.info("  %s: %d sesiones", nivel, por_nivel[nivel])

    if not responses:
        logger.warning("Sin respuestas para agregar. Saliendo.")
        return

    # Estadisticas globales
    n_a = sum(1 for r in responses if r["voto"] == "A")
    n_b = sum(1 for r in responses if r["voto"] == "B")
    n_tie = sum(1 for r in responses if r["voto"] == "=")
    logger.info("Distribucion de votos: A=%d (%.1f%%) B=%d (%.1f%%) empate=%d (%.1f%%)",
                n_a, 100 * n_a / len(responses),
                n_b, 100 * n_b / len(responses),
                n_tie, 100 * n_tie / len(responses))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Win rate + estrellas
    df_wr = calcular_winrate_y_estrellas(responses)
    logger.info("Chistes evaluados: %d", len(df_wr))

    # 2. ELO
    logger.info("Calculando ELO con %d iteraciones (K=%d)...",
                args.elo_iters, args.elo_k)
    df_elo = calcular_elo(responses, n_iters=args.elo_iters, k=args.elo_k,
                          seed=args.seed)

    # 3. Merge + metadata
    df = df_wr.merge(df_elo, on="chiste_id", how="left")
    mapping = cargar_mapping(args.mapping)
    for col in ["model_name", "prompt_id", "prompt_category",
                "reasoning_level", "condition_id"]:
        df[col] = df["chiste_id"].map(lambda x: mapping.get(x, {}).get(col, ""))

    df = df.sort_values("elo_mean", ascending=False).reset_index(drop=True)
    df["rank_elo"] = df.index + 1

    out_jokes = OUTPUT_DIR / "human_jokes_ranking.csv"
    df.to_csv(out_jokes, index=False, encoding="utf-8-sig")
    logger.info("[OK] %s (%d filas)", out_jokes, len(df))

    # 4. Pairs aggregated
    df_pairs = agregar_por_par(responses)
    df_pairs = df_pairs.sort_values("n_games", ascending=False)
    out_pairs = OUTPUT_DIR / "human_pairs.csv"
    df_pairs.to_csv(out_pairs, index=False, encoding="utf-8-sig")
    logger.info("[OK] %s (%d filas)", out_pairs, len(df_pairs))

    # 5. Top/bottom
    print()
    print("=" * 100)
    print("TOP 10 CHISTES POR ELO")
    print("=" * 100)
    cols_show = ["rank_elo", "chiste_id", "elo_mean", "elo_std", "win_rate",
                 "games", "stars_mean_when_winner", "model_name", "prompt_id",
                 "reasoning_level"]
    print(df.head(10)[cols_show].to_string(index=False))

    print()
    print("=" * 100)
    print("BOTTOM 10 CHISTES POR ELO")
    print("=" * 100)
    print(df.tail(10)[cols_show].to_string(index=False))

    # 6. Resumen por modelo
    if mapping:
        print()
        print("=" * 100)
        print("RESUMEN POR MODELO")
        print("=" * 100)
        df_no_empty = df[df["model_name"] != ""]
        if not df_no_empty.empty:
            agg_model = df_no_empty.groupby("model_name").agg(
                n_chistes=("chiste_id", "count"),
                elo_mean=("elo_mean", "mean"),
                win_rate_mean=("win_rate", "mean"),
                stars_mean=("stars_mean_when_winner", "mean"),
            ).round(2).sort_values("elo_mean", ascending=False)
            print(agg_model.to_string())

        # Por modo (reasoning_level)
        print()
        print("=" * 100)
        print("RESUMEN POR REASONING_LEVEL")
        print("=" * 100)
        if not df_no_empty.empty:
            agg_mode = df_no_empty.groupby("reasoning_level").agg(
                n_chistes=("chiste_id", "count"),
                elo_mean=("elo_mean", "mean"),
                win_rate_mean=("win_rate", "mean"),
            ).round(2).sort_values("elo_mean", ascending=False)
            print(agg_mode.to_string())

    print()
    logger.info("[OK] Agregacion humana completada.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
