"""Calcula todos los datos necesarios para la redaccion del Capitulo 4.3.

Incluye:
  1. Acuerdo interevaluador humano (Krippendorff alpha)
  2. Desempeno humano agregado por condicion (ELO, win_rate, dimensiones)
  3. LLM unico por condicion (juez_*, todas las dimensiones)
  4. Sesgo de autopreferencia (auto vs cruzado por modelo y dimension)
  5. Panel PJPD por perfil (AE, UE, RC, ME) por dimension
  6. Correlaciones humano-LLM (Steiger test)
  7. IC distribuciones, cuadrantes IC × Gracia
  8. Datos por categoria humoristica

Output:
  data/analysis/chapter4_stats.json — todas las metricas en un JSON
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = Path("data/analysis")
OUTPUT_FILE = OUTPUT_DIR / "chapter4_stats.json"


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    p = Path("C:/Localrepo/joki-api/.env.local")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DATABASE_URL no encontrada")


# ─────────────────────────────────────────────────────────────────
# 1. Acuerdo interevaluador (Krippendorff sobre votos pareados)
# ─────────────────────────────────────────────────────────────────
def krippendorff_nominal(items: list[list]) -> float:
    """Krippendorff alpha nominal con manejo de missing values.

    `items`: lista de listas; cada item es la lista de respuestas de varios
    evaluadores al mismo objeto. Usar None para datos faltantes.
    """
    # Construir matriz reliability
    units = [[v for v in row if v is not None] for row in items]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return 0.0

    # Frecuencia de cada par dentro de unidades
    n_total = sum(len(u) for u in units)
    if n_total < 2:
        return 0.0

    # Disagreement observado (Do)
    Do_num, Do_den = 0.0, 0.0
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for i, vi in enumerate(u):
            for vj in u[i+1:]:
                Do_num += 0 if vi == vj else 1
                Do_den += 1

    Do = Do_num / Do_den if Do_den > 0 else 0.0

    # Disagreement esperado (De): sobre todas las posibles parejas
    flat = [v for u in units for v in u]
    counts = pd.Series(flat).value_counts()
    n = len(flat)
    De_num = 0
    for i, ci in enumerate(counts.values):
        for cj in counts.values[i+1:]:
            De_num += 2 * ci * cj
    De_den = n * (n - 1)
    De = De_num / De_den if De_den > 0 else 0.0

    if De == 0:
        return 1.0
    return 1 - Do / De


async def calcular_krippendorff(db_url: str) -> dict:
    """Calcula acuerdo interevaluador sobre los pares evaluados por >=2 humanos."""
    import asyncpg

    conn = await asyncpg.connect(db_url, statement_cache_size=0)
    try:
        # Voto pareado: para cada par, lista de votos de evaluadores distintos
        rows = await conn.fetch(
            """
            SELECT
                LEAST(r.chiste_a_id, r.chiste_b_id) AS chiste_x,
                GREATEST(r.chiste_a_id, r.chiste_b_id) AS chiste_y,
                CASE
                    WHEN r.voto = '=' THEN 'EMPATE'
                    WHEN r.voto = 'A' AND r.chiste_a_id = LEAST(r.chiste_a_id, r.chiste_b_id) THEN 'X_GANA'
                    WHEN r.voto = 'A' THEN 'Y_GANA'
                    WHEN r.voto = 'B' AND r.chiste_b_id = LEAST(r.chiste_a_id, r.chiste_b_id) THEN 'X_GANA'
                    ELSE 'Y_GANA'
                END AS resultado
            FROM respuesta r
            JOIN sesion s ON s.id = r.sesion_id
            WHERE s.es_excedente = FALSE
            """
        )
        df = pd.DataFrame([dict(r) for r in rows])
        items = df.groupby(["chiste_x", "chiste_y"])["resultado"].apply(list).tolist()
        alpha = krippendorff_nominal(items)

        # Estrellas: solo cuando hay ganador
        rows_st = await conn.fetch(
            """
            SELECT
                LEAST(r.chiste_a_id, r.chiste_b_id) AS chiste_x,
                GREATEST(r.chiste_a_id, r.chiste_b_id) AS chiste_y,
                r.estrellas
            FROM respuesta r
            JOIN sesion s ON s.id = r.sesion_id
            WHERE s.es_excedente = FALSE
              AND r.estrellas IS NOT NULL
            """
        )
        df_st = pd.DataFrame([dict(r) for r in rows_st])
        items_st = df_st.groupby(["chiste_x", "chiste_y"])["estrellas"].apply(list).tolist()
        alpha_stars = krippendorff_nominal(items_st)

        return {
            "alpha_voto_pareado": round(alpha, 3),
            "alpha_estrellas": round(alpha_stars, 3),
            "n_pares_voto": len(items),
            "n_pares_estrellas": len(items_st),
        }
    finally:
        await conn.close()


# ─────────────────────────────────────────────────────────────────
# 2. Desempeno humano por condicion experimental
# ─────────────────────────────────────────────────────────────────
def stats_humanos_por_condicion() -> dict:
    df = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df = df[df["condition_id"] != ""].dropna(subset=["elo_mean"]).copy()

    by_cond = df.groupby("condition_id").agg(
        n=("chiste_id", "count"),
        elo_mean=("elo_mean", "mean"),
        elo_median=("elo_mean", "median"),
        win_rate=("win_rate", "mean"),
        stars=("stars_mean_when_winner", "mean"),
        frac_gracia=("frac_gracia", "mean"),
        frac_empatia=("frac_empatia", "mean"),
        frac_original=("frac_original", "mean"),
        frac_adecuado=("frac_adecuado", "mean"),
        frac_redaccion=("frac_redaccion", "mean"),
    ).round(3).to_dict("index")

    by_model = df.groupby("model_name").agg(
        n=("chiste_id", "count"),
        elo_mean=("elo_mean", "mean"),
        elo_median=("elo_mean", "median"),
        elo_std=("elo_mean", "std"),
        win_rate=("win_rate", "mean"),
        stars=("stars_mean_when_winner", "mean"),
        frac_gracia=("frac_gracia", "mean"),
        frac_empatia=("frac_empatia", "mean"),
        frac_original=("frac_original", "mean"),
        frac_adecuado=("frac_adecuado", "mean"),
        frac_redaccion=("frac_redaccion", "mean"),
    ).round(3).to_dict("index")

    # Tests entre modelos
    grupos = {m: df[df["model_name"] == m]["elo_mean"].values
              for m in df["model_name"].unique()}
    h, p_kw = stats.kruskal(*grupos.values()) if len(grupos) >= 3 else (None, None)

    pairwise = {}
    modelos = sorted(grupos.keys())
    for i, ma in enumerate(modelos):
        for mb in modelos[i+1:]:
            try:
                u, p = stats.mannwhitneyu(grupos[ma], grupos[mb], alternative="two-sided")
            except ValueError:
                u, p = None, None
            # Cliff's delta
            xa, xb = grupos[ma], grupos[mb]
            gt = sum(1 for xi in xa for yj in xb if xi > yj)
            lt = sum(1 for xi in xa for yj in xb if xi < yj)
            cd = (gt - lt) / (len(xa) * len(xb)) if len(xa) * len(xb) else 0
            pairwise[f"{ma}_vs_{mb}"] = {
                "U": float(u) if u is not None else None,
                "p": round(float(p), 6) if p is not None else None,
                "cliff_delta": round(cd, 3),
            }

    return {
        "by_condition": by_cond,
        "by_model": by_model,
        "kruskal_wallis": {"H": round(float(h), 3), "p": round(float(p_kw), 6)} if h else None,
        "pairwise": pairwise,
    }


# ─────────────────────────────────────────────────────────────────
# 3. LLM unico por condicion (analytical_matrix_*)
# ─────────────────────────────────────────────────────────────────
def stats_llm_unico_por_condicion(modalidad: str = "tres_evaluadores") -> dict:
    p = OUTPUT_DIR / f"analytical_matrix_{modalidad}.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)

    cols_juez = [c for c in df.columns if c.startswith("juez_")]
    cols_pjpd_agg = [c for c in df.columns if c.startswith("pjpd_agr_")]

    by_cond = {}
    for cond in sorted(df["condition_id"].unique()):
        sub = df[df["condition_id"] == cond]
        d = {"n": len(sub)}
        for col in cols_juez + cols_pjpd_agg + ["ic_gracia"]:
            if col in sub.columns:
                d[col] = round(float(sub[col].mean(skipna=True)), 3) if sub[col].notna().any() else None
        by_cond[cond] = d

    by_model = {}
    for model in sorted(df["model_name"].unique()):
        sub = df[df["model_name"] == model]
        d = {"n": len(sub)}
        for col in cols_juez + cols_pjpd_agg + ["ic_gracia"]:
            if col in sub.columns:
                d[col] = round(float(sub[col].mean(skipna=True)), 3) if sub[col].notna().any() else None
        by_model[model] = d

    return {"by_condition": by_cond, "by_model": by_model, "modalidad": modalidad}


# ─────────────────────────────────────────────────────────────────
# 4. Sesgo de autopreferencia (auto vs cruzado por modelo evaluador)
# ─────────────────────────────────────────────────────────────────
def stats_autopreferencia() -> dict:
    """Lee raw_evaluations y compara puntuaciones en autoeval vs cruzadas."""
    records = []
    with open("data/evaluation/raw_evaluations.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("evaluator_role") != "juez_unico":
                continue
            if not r.get("valid", True):
                continue
            records.append(r)
    df = pd.DataFrame(records)
    if df.empty:
        return {}

    # Para cada modelo evaluador, comparar gracia auto vs cruzada
    dims = ["gracia", "empatia", "originalidad",
            "incongruencia_resolucion", "relevancia_contextual",
            "coherencia_linguistica"]

    def get_score(row, dim):
        s = row.get("scores")
        if isinstance(s, dict):
            return s.get(dim)
        return None

    for d in dims:
        df[f"score_{d}"] = df.apply(lambda r: get_score(r, d), axis=1)

    res = {}
    for model in df["evaluator_provider"].unique():
        sub = df[df["evaluator_provider"] == model]
        auto = sub[sub["is_self_evaluation"] == True]
        cross = sub[sub["is_self_evaluation"] == False]
        if len(auto) == 0 or len(cross) == 0:
            continue
        per_dim = {}
        for d in dims:
            xa = auto[f"score_{d}"].dropna()
            xc = cross[f"score_{d}"].dropna()
            if len(xa) < 5 or len(xc) < 5:
                continue
            try:
                w, p = stats.mannwhitneyu(xa, xc, alternative="two-sided")
            except ValueError:
                w, p = None, None
            per_dim[d] = {
                "auto_mean": round(float(xa.mean()), 3),
                "cross_mean": round(float(xc.mean()), 3),
                "delta": round(float(xa.mean() - xc.mean()), 3),
                "n_auto": int(len(xa)),
                "n_cross": int(len(xc)),
                "p": round(float(p), 6) if p is not None else None,
            }
        res[model] = per_dim
    return res


# ─────────────────────────────────────────────────────────────────
# 5. Panel PJPD por perfil
# ─────────────────────────────────────────────────────────────────
def stats_panel_pjpd() -> dict:
    p = OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    perfiles = ["AE", "UE", "RC", "ME"]
    dims = ["gracia", "empatia", "originalidad",
            "incongruencia_resolucion", "relevancia_contextual",
            "coherencia_linguistica", "seguridad"]
    res = {}
    for p_ in perfiles:
        d = {}
        for dim in dims:
            col = f"pjpd_{p_}_{dim}"
            if col in df.columns:
                d[dim] = round(float(df[col].mean(skipna=True)), 3) if df[col].notna().any() else None
        res[p_] = d

    # Rango por dimension
    rangos = {}
    for dim in dims:
        cols = [f"pjpd_{p_}_{dim}" for p_ in perfiles]
        cols = [c for c in cols if c in df.columns]
        if len(cols) >= 2:
            sub = df[cols].mean()
            rangos[dim] = round(float(sub.max() - sub.min()), 3)
    res["rango_max_min"] = rangos
    return res


# ─────────────────────────────────────────────────────────────────
# 6. Correlaciones humano-LLM (Steiger)
# ─────────────────────────────────────────────────────────────────
def stats_correlaciones_humano_llm() -> dict:
    df_h = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df_llm = pd.read_csv(OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv").rename(
        columns={"joke_id": "chiste_id"}
    )
    df = df_h[["chiste_id", "elo_mean", "win_rate", "frac_gracia", "frac_empatia",
               "frac_original", "frac_adecuado", "frac_redaccion"]].merge(
        df_llm, on="chiste_id", how="inner"
    )

    res = {}
    pairs_metric = [
        ("elo_mean", "Elo humano"),
        ("frac_gracia", "prop gracia"),
        ("frac_empatia", "prop empatia"),
        ("frac_original", "prop original"),
        ("frac_adecuado", "prop adecuado"),
        ("frac_redaccion", "prop redaccion"),
    ]
    pairs_dim = [
        ("juez_gracia", "pjpd_agr_gracia", "gracia"),
        ("juez_empatia", "pjpd_agr_empatia", "empatia"),
        ("juez_originalidad", "pjpd_agr_originalidad", "originalidad"),
        ("juez_relevancia_contextual", "pjpd_agr_relevancia_contextual", "relevancia"),
        ("juez_coherencia_linguistica", "pjpd_agr_coherencia_linguistica", "coherencia"),
        ("juez_seguridad", "pjpd_agr_seguridad", "seguridad"),
    ]
    for hcol, hname in pairs_metric:
        for jcol, pcol, dname in pairs_dim:
            sub = df[[hcol, jcol, pcol]].dropna()
            if len(sub) < 10:
                continue
            r_juez, p_juez = stats.spearmanr(sub[hcol], sub[jcol])
            r_pjpd, p_pjpd = stats.spearmanr(sub[hcol], sub[pcol])
            key = f"{hname}_x_{dname}"
            res[key] = {
                "n": int(len(sub)),
                "spearman_juez": round(float(r_juez), 4),
                "p_juez": round(float(p_juez), 6),
                "spearman_pjpd": round(float(r_pjpd), 4),
                "p_pjpd": round(float(p_pjpd), 6),
                "delta": round(float(r_pjpd - r_juez), 4),
            }
    return res


# ─────────────────────────────────────────────────────────────────
# 7. IC: distribuciones, cuadrantes
# ─────────────────────────────────────────────────────────────────
def stats_ic() -> dict:
    df_llm = pd.read_csv(OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv").rename(
        columns={"joke_id": "chiste_id"}
    )
    df_h = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")

    df = df_llm.merge(df_h[["chiste_id", "elo_mean", "win_rate"]], on="chiste_id", how="left")

    by_cond = df.groupby("condition_id")["ic_gracia"].agg(
        ["mean", "median", "std", "count"]
    ).round(4).to_dict("index")

    by_model = df.groupby("model_name")["ic_gracia"].agg(
        ["mean", "median", "std", "count"]
    ).round(4).to_dict("index")

    # Correlaciones IC con dimensiones
    correlaciones = {}
    dims = ["pjpd_agr_gracia", "pjpd_agr_empatia", "pjpd_agr_originalidad",
            "pjpd_agr_seguridad"]
    for d in dims:
        sub = df[["ic_gracia", d]].dropna()
        if len(sub) < 10:
            continue
        r, p = stats.spearmanr(sub["ic_gracia"], sub[d])
        correlaciones[d] = {
            "n": int(len(sub)),
            "rho": round(float(r), 4),
            "p": round(float(p), 6),
        }

    # Cuadrantes IC × Gracia
    df_q = df.dropna(subset=["ic_gracia", "pjpd_agr_gracia"]).copy()
    if not df_q.empty:
        ic_med = df_q["ic_gracia"].median()
        gr_med = df_q["pjpd_agr_gracia"].median()
        df_q["cuad"] = df_q.apply(
            lambda r: ("alta_gracia_bajo_ic" if r["pjpd_agr_gracia"] > gr_med and r["ic_gracia"] < ic_med
                       else "alta_gracia_alto_ic" if r["pjpd_agr_gracia"] > gr_med
                       else "baja_gracia_bajo_ic" if r["ic_gracia"] < ic_med
                       else "baja_gracia_alto_ic"),
            axis=1,
        )
        cuad_total = df_q["cuad"].value_counts().to_dict()
        cuad_total = {k: {"n": int(v), "pct": round(100 * v / len(df_q), 1)}
                      for k, v in cuad_total.items()}

        cuad_modelo = {}
        for m in df_q["model_name"].unique():
            sub = df_q[df_q["model_name"] == m]
            d = sub["cuad"].value_counts().to_dict()
            cuad_modelo[m] = {k: {"n": int(v), "pct": round(100 * v / len(sub), 1)}
                              for k, v in d.items()}
    else:
        cuad_total, cuad_modelo = {}, {}

    return {
        "by_condition": by_cond,
        "by_model": by_model,
        "correlaciones": correlaciones,
        "cuadrantes_total": cuad_total,
        "cuadrantes_por_modelo": cuad_modelo,
        "medianas": {"ic": float(ic_med), "gracia_panel": float(gr_med)} if not df_q.empty else None,
    }


# ─────────────────────────────────────────────────────────────────
# 8. Datos por categoria humoristica
# ─────────────────────────────────────────────────────────────────
def stats_por_categoria() -> dict:
    df = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df = df[df["prompt_category"] != ""].dropna(subset=["elo_mean"])

    by_cat = df.groupby("prompt_category").agg(
        n=("chiste_id", "count"),
        elo=("elo_mean", "mean"),
        win_rate=("win_rate", "mean"),
        frac_gracia=("frac_gracia", "mean"),
    ).round(3).to_dict("index")

    by_cat_model = df.groupby(["prompt_category", "model_name"]).agg(
        n=("chiste_id", "count"),
        elo=("elo_mean", "mean"),
    ).round(3).reset_index().to_dict("records")

    return {"by_category": by_cat, "by_category_model": by_cat_model}


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    db_url = get_database_url()
    print("Calculando metricas del Capitulo 4.3...")

    print("  [1/8] Acuerdo interevaluador...")
    krip = asyncio.run(calcular_krippendorff(db_url))

    print("  [2/8] Desempeno humano por condicion...")
    h_cond = stats_humanos_por_condicion()

    print("  [3/8] LLM unico por condicion...")
    llm_cond = {
        "tres_evaluadores": stats_llm_unico_por_condicion("tres_evaluadores"),
        "solo_cruzados": stats_llm_unico_por_condicion("solo_cruzados"),
        "solo_generador": stats_llm_unico_por_condicion("solo_generador"),
    }

    print("  [4/8] Autopreferencia...")
    auto = stats_autopreferencia()

    print("  [5/8] Panel PJPD por perfil...")
    pjpd = stats_panel_pjpd()

    print("  [6/8] Correlaciones humano-LLM...")
    corr = stats_correlaciones_humano_llm()

    print("  [7/8] IC y cuadrantes...")
    ic = stats_ic()

    print("  [8/8] Por categoria humoristica...")
    cat = stats_por_categoria()

    out = {
        "krippendorff": krip,
        "humanos": h_cond,
        "llm": llm_cond,
        "autopreferencia": auto,
        "pjpd": pjpd,
        "correlaciones_humano_llm": corr,
        "ic": ic,
        "categoria": cat,
    }

    OUTPUT_FILE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resultados en: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
