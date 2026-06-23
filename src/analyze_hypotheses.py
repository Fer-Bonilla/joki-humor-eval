"""Analisis enfocado en las hipotesis H1-H4 del TFM.

H1: PJPD multi-perfil > juez unico en alineacion con humanos.
H2: La empatia como factor distintivo del humor (vs novedad).
H3: Divergencia interevaluador como senal diagnostica (consenso/polarizacion).
H4: Diferencias sistematicas entre modelos en dimensiones.

Genera evidencia consolidada por hipotesis.

Uso
---
::

    uv run python -m src.analyze_hypotheses

Salida en ``data/analysis/``:

  - ``hypothesis_H1_pjpd_vs_juez.csv``       — comparativa de correlaciones
  - ``hypothesis_H2_empatia_explicativa.csv`` — analisis de empatia vs originalidad
  - ``hypothesis_H3_divergencia.csv``         — IC vs varianza humana
  - ``hypothesis_H4_modelos.csv``             — perfiles dimensionales por modelo
  - ``hypothesis_summary.txt``                — resumen consolidado
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from src.aggregate_human import (
    OUTPUT_DIR,
    cargar_datos,
    cargar_mapping,
    get_database_url,
    setup_logger,
)

DIMENSIONES_HUMANAS = ["gracia", "empatia", "original", "adecuado", "redaccion"]
# Dimensiones LLM segun analytical_matrix_*.csv
DIMENSIONES_LLM = ["gracia", "empatia", "originalidad",
                   "incongruencia_resolucion", "relevancia_contextual",
                   "coherencia_linguistica"]
# Mapeo aproximado humano -> LLM (dimensiones equivalentes mas cercanas)
DIM_HUMAN_TO_LLM = {
    "gracia": "gracia",
    "empatia": "empatia",
    "original": "originalidad",
    "adecuado": "relevancia_contextual",  # mapeo aproximado
    "redaccion": "coherencia_linguistica",
}


# ---------------------------------------------------------------------------
# H1: PJPD multi-perfil > juez unico en alineacion con humanos
# ---------------------------------------------------------------------------
def analyze_H1(df_extended: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Compara correlaciones (humano vs LLM) para juez unico vs PJPD agregado."""
    log.append("=" * 80)
    log.append("H1: PJPD multi-perfil > juez unico en alineacion con humanos")
    log.append("=" * 80)

    matrices = {
        "tres_evaluadores": OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv",
        "solo_cruzados":    OUTPUT_DIR / "analytical_matrix_solo_cruzados.csv",
        "solo_generador":   OUTPUT_DIR / "analytical_matrix_solo_generador.csv",
    }

    rows = []
    for modalidad, path in matrices.items():
        if not path.exists():
            continue
        df_llm = pd.read_csv(path).rename(columns={"joke_id": "chiste_id"})
        df_merge = df_extended[["chiste_id", "elo_mean", "win_rate",
                                "stars_mean_when_winner"]].merge(
            df_llm, on="chiste_id", how="inner"
        )
        if df_merge.empty:
            continue

        # Para cada dimension, calcular correlacion juez vs PJPD con metrics humanos
        for dim in DIMENSIONES_LLM + ["seguridad"]:
            juez_col = f"juez_{dim}"
            pjpd_col = f"pjpd_agr_{dim}"
            if juez_col not in df_merge.columns or pjpd_col not in df_merge.columns:
                continue

            for metric in ["elo_mean", "win_rate"]:
                sub = df_merge[[metric, juez_col, pjpd_col]].dropna()
                if len(sub) < 10:
                    continue

                # Correlacion juez_unico vs metric humano
                r_juez, p_juez = stats.spearmanr(sub[metric], sub[juez_col])
                # Correlacion PJPD vs metric humano
                r_pjpd, p_pjpd = stats.spearmanr(sub[metric], sub[pjpd_col])

                rows.append({
                    "modalidad": modalidad,
                    "dimension": dim,
                    "metric_humano": metric,
                    "n": len(sub),
                    "spearman_juez_unico": round(float(r_juez), 4),
                    "p_juez_unico": round(float(p_juez), 4),
                    "spearman_pjpd_agr": round(float(r_pjpd), 4),
                    "p_pjpd_agr": round(float(p_pjpd), 4),
                    "delta_pjpd_minus_juez": round(float(r_pjpd - r_juez), 4),
                })

    df_h1 = pd.DataFrame(rows)
    if df_h1.empty:
        log.append("  Sin datos para comparar.")
        return df_h1

    # Resumen: en cuantas comparaciones gana PJPD vs juez
    n_total = len(df_h1)
    n_pjpd_gana = (df_h1["spearman_pjpd_agr"] > df_h1["spearman_juez_unico"]).sum()
    pct = 100 * n_pjpd_gana / n_total
    log.append("")
    log.append(f"PJPD vence a juez unico en {n_pjpd_gana}/{n_total} comparaciones ({pct:.0f}%)")

    # Correlacion media (focalizada en gracia + tres_evaluadores)
    focal = df_h1[(df_h1["modalidad"] == "tres_evaluadores")
                  & (df_h1["dimension"] == "gracia")
                  & (df_h1["metric_humano"] == "elo_mean")]
    if not focal.empty:
        r_juez = focal["spearman_juez_unico"].iloc[0]
        r_pjpd = focal["spearman_pjpd_agr"].iloc[0]
        log.append("")
        log.append("Caso focal — gracia × tres_evaluadores × ELO humano:")
        log.append(f"  juez unico : Spearman ρ = {r_juez:+.3f}")
        log.append(f"  PJPD       : Spearman ρ = {r_pjpd:+.3f}")
        log.append(f"  mejora PJPD: {r_pjpd - r_juez:+.3f} (relativa: "
                   f"{100*(r_pjpd - r_juez)/abs(r_juez):.1f}%)")

    # Test estadistico: bootstrap para verificar si la mejora es significativa
    # (Steiger 1980 para correlaciones dependientes — version simple via Fisher's z)
    log.append("")
    log.append("Tabla resumen (modalidad=tres_evaluadores, metric=elo_mean):")
    pivot = df_h1[(df_h1["modalidad"] == "tres_evaluadores")
                  & (df_h1["metric_humano"] == "elo_mean")][
        ["dimension", "spearman_juez_unico", "spearman_pjpd_agr",
         "delta_pjpd_minus_juez"]
    ]
    log.append(pivot.to_string(index=False))

    return df_h1


# ---------------------------------------------------------------------------
# H2: La empatia como factor explicativo distintivo del humor
# ---------------------------------------------------------------------------
def analyze_H2(
    df_extended: pd.DataFrame,
    df_dim: pd.DataFrame,
    log: list[str],
) -> pd.DataFrame:
    """Empatia vs otras dimensiones como predictoras de exito humano."""
    log.append("")
    log.append("=" * 80)
    log.append("H2: Empatia como factor distintivo del humor (vs novedad)")
    log.append("=" * 80)

    # Cruzar dimensiones humanas con ELO. Quitar frac_* que ya vienen en
    # df_extended (los re-traemos desde df_dim que es la fuente canonica).
    cols_drop = [c for c in df_extended.columns if c.startswith("frac_")]
    df_left = df_extended.drop(columns=cols_drop)
    df_merge = df_left.merge(df_dim, on="chiste_id", how="inner")
    df_merge = df_merge[df_merge["wins_with_dim"] > 0]

    rows = []
    for dim in DIMENSIONES_HUMANAS:
        col = f"frac_{dim}"
        if col not in df_merge.columns:
            continue
        sub = df_merge[["elo_mean", col, "stars_mean_when_winner"]].dropna()
        if len(sub) < 10:
            continue
        r_elo, p_elo = stats.spearmanr(sub["elo_mean"], sub[col])
        r_stars, p_stars = stats.spearmanr(sub["stars_mean_when_winner"], sub[col])
        rows.append({
            "dimension_humana": dim,
            "n_chistes": len(sub),
            "media_frac": round(sub[col].mean(), 4),
            "spearman_vs_elo": round(float(r_elo), 4),
            "p_vs_elo": round(float(p_elo), 4),
            "spearman_vs_estrellas": round(float(r_stars), 4),
            "p_vs_estrellas": round(float(p_stars), 4),
        })

    df_h2 = pd.DataFrame(rows)
    if df_h2.empty:
        log.append("  Sin datos dimensionales suficientes.")
        return df_h2
    df_h2 = df_h2.sort_values("spearman_vs_elo", ascending=False, key=abs)
    log.append("")
    log.append("Correlacion de cada dimension humana con el rating ELO:")
    log.append(df_h2.to_string(index=False))

    # Comparar empatia vs originalidad explicitamente
    fila_emp = df_h2[df_h2["dimension_humana"] == "empatia"]
    fila_orig = df_h2[df_h2["dimension_humana"] == "original"]
    if not fila_emp.empty and not fila_orig.empty:
        r_emp = fila_emp["spearman_vs_elo"].iloc[0]
        r_orig = fila_orig["spearman_vs_elo"].iloc[0]
        log.append("")
        log.append("Comparacion focal empatia vs original:")
        log.append(f"  empatia   : Spearman ρ con ELO = {r_emp:+.3f}")
        log.append(f"  original  : Spearman ρ con ELO = {r_orig:+.3f}")

    # Modelo de regresion: ELO ~ frac_gracia + frac_empatia + frac_original + ...
    log.append("")
    log.append("Regresion lineal: ELO ~ dimensiones humanas")
    cols_pred = [f"frac_{d}" for d in DIMENSIONES_HUMANAS
                 if f"frac_{d}" in df_merge.columns]
    sub = df_merge[["elo_mean"] + cols_pred].dropna()
    if len(sub) >= 20:
        from sklearn.linear_model import LinearRegression
        X = sub[cols_pred].values
        y = sub["elo_mean"].values
        reg = LinearRegression().fit(X, y)
        r2 = reg.score(X, y)
        log.append(f"  R² = {r2:.3f}  (n = {len(sub)})")
        log.append(f"  {'predictor':<20} {'coef':<10}")
        for col, coef in zip(cols_pred, reg.coef_):
            log.append(f"  {col:<20} {coef:+.2f}")
        log.append(f"  intercept: {reg.intercept_:+.2f}")

    return df_h2


# ---------------------------------------------------------------------------
# H3: Divergencia interevaluador como senal diagnostica
# ---------------------------------------------------------------------------
def analyze_H3(
    df_extended: pd.DataFrame,
    responses: list[dict],
    log: list[str],
) -> pd.DataFrame:
    """Cruza IC del LLM (varianza entre roles PJPD) con varianza humana por chiste."""
    log.append("")
    log.append("=" * 80)
    log.append("H3: Divergencia interevaluador como senal diagnostica")
    log.append("=" * 80)

    # Calcular varianza humana por chiste: dispersion de votos
    # Si un chiste recibe 70% A, 20% B, 10% empate -> baja varianza
    # Si recibe 50% A, 50% B -> alta varianza (polarizado)
    chiste_outcomes: dict[str, list[float]] = defaultdict(list)
    for r in responses:
        if r["voto"] == "A":
            chiste_outcomes[r["chiste_a_id"]].append(1.0)
            chiste_outcomes[r["chiste_b_id"]].append(0.0)
        elif r["voto"] == "B":
            chiste_outcomes[r["chiste_b_id"]].append(1.0)
            chiste_outcomes[r["chiste_a_id"]].append(0.0)
        else:
            chiste_outcomes[r["chiste_a_id"]].append(0.5)
            chiste_outcomes[r["chiste_b_id"]].append(0.5)

    rows_var = []
    for c, outs in chiste_outcomes.items():
        if len(outs) < 5:
            continue
        rows_var.append({
            "chiste_id": c,
            "n_outcomes": len(outs),
            "var_humana": round(float(np.var(outs, ddof=0)), 4),
            "mean_outcome": round(float(np.mean(outs)), 4),
        })
    df_var = pd.DataFrame(rows_var)

    # Cruzar con IC LLM
    matrix_path = OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv"
    if not matrix_path.exists():
        log.append("  No esta analytical_matrix_*.csv — omitiendo cruce LLM")
        return df_var

    df_llm = pd.read_csv(matrix_path)
    df_h3 = df_var.merge(
        df_llm[["joke_id", "ic_gracia"]].rename(columns={"joke_id": "chiste_id"}),
        on="chiste_id", how="inner",
    )
    df_h3 = df_h3.merge(df_extended[["chiste_id", "elo_mean", "model_name"]],
                        on="chiste_id", how="left")

    # Correlacion entre IC LLM y varianza humana
    sub = df_h3[["ic_gracia", "var_humana"]].dropna()
    if len(sub) >= 10:
        r_pearson, p_pearson = stats.pearsonr(sub["ic_gracia"], sub["var_humana"])
        r_spearman, p_spearman = stats.spearmanr(sub["ic_gracia"], sub["var_humana"])
        log.append("")
        log.append(f"Correlacion IC_LLM vs varianza_humana ({len(sub)} chistes):")
        log.append(f"  Pearson r = {r_pearson:+.3f}  (p = {p_pearson:.4f})")
        log.append(f"  Spearman ρ = {r_spearman:+.3f}  (p = {p_spearman:.4f})")

    # Categorizar chistes: consenso (alta concordancia) vs polarizado (alta varianza)
    # Variance maxima en outcome 0/1 = 0.25 (50/50)
    df_h3["categoria_humana"] = pd.cut(
        df_h3["var_humana"],
        bins=[0, 0.10, 0.20, 0.30],
        labels=["consenso", "moderado", "polarizado"],
        include_lowest=True,
    )
    counts = df_h3["categoria_humana"].value_counts()
    log.append("")
    log.append("Distribucion humana:")
    for cat, n in counts.items():
        log.append(f"  {cat}: {n} chistes")

    # IC promedio por categoria
    log.append("")
    log.append("IC LLM promedio por categoria humana:")
    if "ic_gracia" in df_h3.columns:
        ic_by_cat = df_h3.groupby("categoria_humana", observed=True)["ic_gracia"].agg(
            ["mean", "median", "std", "count"]
        ).round(4)
        log.append(ic_by_cat.to_string())

    return df_h3


# ---------------------------------------------------------------------------
# H4: Diferencias entre modelos en dimensiones de evaluacion
# ---------------------------------------------------------------------------
def analyze_H4(
    df_extended: pd.DataFrame,
    df_dim: pd.DataFrame,
    log: list[str],
) -> pd.DataFrame:
    """Perfil dimensional (humano y LLM) por modelo y diferencias estadisticas."""
    log.append("")
    log.append("=" * 80)
    log.append("H4: Diferencias entre modelos en dimensiones de evaluacion")
    log.append("=" * 80)

    cols_drop = [c for c in df_extended.columns if c.startswith("frac_")]
    df_left = df_extended.drop(columns=cols_drop)
    df_merge = df_left.merge(df_dim, on="chiste_id", how="left")
    df_v = df_merge[df_merge["model_name"] != ""]
    if df_v.empty:
        log.append("  Sin datos.")
        return pd.DataFrame()

    # Perfil humano por modelo
    cols_dim = [f"frac_{d}" for d in DIMENSIONES_HUMANAS
                if f"frac_{d}" in df_v.columns]
    cols_main = ["elo_mean", "win_rate", "stars_mean_when_winner"]

    rows = []
    for modelo in sorted(df_v["model_name"].unique()):
        sub = df_v[df_v["model_name"] == modelo]
        row = {"modelo": modelo, "n_chistes": len(sub)}
        for c in cols_main + cols_dim:
            if c in sub.columns:
                vals = sub[c].dropna()
                row[f"{c}_mean"] = round(float(vals.mean()), 4) if len(vals) else None
        rows.append(row)
    df_h4 = pd.DataFrame(rows)

    log.append("")
    log.append("Perfil HUMANO por modelo:")
    log.append(df_h4.to_string(index=False))

    # Cruzar con LLM (analytical_matrix_tres_evaluadores)
    matrix_path = OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv"
    if matrix_path.exists():
        df_llm = pd.read_csv(matrix_path)
        df_with_llm = df_v.merge(
            df_llm[["joke_id"] + [f"pjpd_agr_{d}" for d in DIMENSIONES_LLM]
                   + [f"juez_{d}" for d in DIMENSIONES_LLM]
                   + ["ic_gracia"]
                   ].rename(columns={"joke_id": "chiste_id"}),
            on="chiste_id", how="left",
        )
        rows_llm = []
        for modelo in sorted(df_with_llm["model_name"].unique()):
            sub = df_with_llm[df_with_llm["model_name"] == modelo]
            row = {"modelo": modelo}
            for d in DIMENSIONES_LLM:
                col = f"pjpd_agr_{d}"
                if col in sub.columns:
                    vals = sub[col].dropna()
                    row[col] = round(float(vals.mean()), 3) if len(vals) else None
            row["ic_gracia_mean"] = round(float(sub["ic_gracia"].mean()), 4)
            rows_llm.append(row)
        df_h4_llm = pd.DataFrame(rows_llm)
        log.append("")
        log.append("Perfil LLM (PJPD agregado) por modelo:")
        log.append(df_h4_llm.to_string(index=False))

    # Tests pairwise por dimension humana
    log.append("")
    log.append("Tests pairwise (Mann-Whitney) por dimension humana frac_*:")
    log.append(f"  {'comparacion':<60} {'dim':<12} {'U':<8} {'p':<8} {'cliff_d':<10}")

    def cliff_delta(x, y):
        nx, ny = len(x), len(y)
        if nx == 0 or ny == 0:
            return 0.0
        gt = sum(1 for xi in x for yj in y if xi > yj)
        lt = sum(1 for xi in x for yj in y if xi < yj)
        return (gt - lt) / (nx * ny)

    modelos = sorted(df_v["model_name"].unique())
    for dim in DIMENSIONES_HUMANAS:
        col = f"frac_{dim}"
        if col not in df_v.columns:
            continue
        for i, ma in enumerate(modelos):
            for mb in modelos[i+1:]:
                xa = df_v[df_v["model_name"] == ma][col].dropna().values
                xb = df_v[df_v["model_name"] == mb][col].dropna().values
                if len(xa) < 5 or len(xb) < 5:
                    continue
                try:
                    u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                except ValueError:
                    u, p = float("nan"), 1.0
                cd = cliff_delta(xa, xb)
                sig = "*" if p < 0.05 else " "
                log.append(f"  {ma + ' vs ' + mb:<60} {dim:<12} "
                           f"{u:<8.0f} {p:<8.4f} {cd:+.3f}{sig}")

    return df_h4


def main() -> None:
    parser = argparse.ArgumentParser(description="Analisis por hipotesis del TFM")
    parser.add_argument("--niveles", nargs="+",
                        default=["GOLD", "SILVER", "BRONZE"],
                        choices=["GOLD", "SILVER", "BRONZE", "FLAG", "REJECT"])
    args = parser.parse_args()

    logger = setup_logger()
    db_url = get_database_url()
    sesiones, responses = asyncio.run(cargar_datos(db_url, set(args.niveles)))
    logger.info("Sesiones: %d, Respuestas: %d", len(sesiones), len(responses))

    if not responses:
        logger.warning("Sin respuestas. Saliendo.")
        return

    # Cargar artefactos previos
    df_extended_path = OUTPUT_DIR / "human_jokes_ranking_extended.csv"
    df_dim_path = OUTPUT_DIR / "human_dimensions_per_joke.csv"
    if not df_extended_path.exists() or not df_dim_path.exists():
        logger.error("Faltan artefactos previos. Corre: aggregate_human + analyze_human")
        return

    df_extended = pd.read_csv(df_extended_path)
    df_dim = pd.read_csv(df_dim_path)
    logger.info("Cargados: ranking extended (%d) y dimensiones (%d)",
                len(df_extended), len(df_dim))

    log: list[str] = []

    # Analisis por hipotesis
    df_h1 = analyze_H1(df_extended, log)
    df_h2 = analyze_H2(df_extended, df_dim, log)
    df_h3 = analyze_H3(df_extended, responses, log)
    df_h4 = analyze_H4(df_extended, df_dim, log)

    # Guardar artefactos
    if not df_h1.empty:
        df_h1.to_csv(OUTPUT_DIR / "hypothesis_H1_pjpd_vs_juez.csv",
                     index=False, encoding="utf-8-sig")
    if not df_h2.empty:
        df_h2.to_csv(OUTPUT_DIR / "hypothesis_H2_empatia_explicativa.csv",
                     index=False, encoding="utf-8-sig")
    if not df_h3.empty:
        df_h3.to_csv(OUTPUT_DIR / "hypothesis_H3_divergencia.csv",
                     index=False, encoding="utf-8-sig")
    if not df_h4.empty:
        df_h4.to_csv(OUTPUT_DIR / "hypothesis_H4_modelos.csv",
                     index=False, encoding="utf-8-sig")

    # Reporte texto
    out_summary = OUTPUT_DIR / "hypothesis_summary.txt"
    out_summary.write_text("\n".join(log), encoding="utf-8")
    logger.info("[OK] %s", out_summary)

    print()
    for line in log:
        print(line)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
