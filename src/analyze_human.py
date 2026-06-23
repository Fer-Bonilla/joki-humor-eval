"""Analisis avanzado de las evaluaciones humanas.

Extiende ``aggregate_human.py`` con:

  1. **Bradley-Terry rating** — segundo metodo de rating (validacion cruzada con ELO).
  2. **Dimensiones humanas** — descompone wins por dimension seleccionada
     (gracia, empatia, original, adecuado, redaccion).
  3. **Tests estadisticos** — significancia de diferencias entre modelos
     (Kruskal-Wallis + Mann-Whitney pairwise + effect size).
  4. **Comparacion humano <-> LLM** — correlacion entre rating humano y
     scores del juez LLM (juez_gracia, pjpd_agr_gracia).

Uso
---
::

    # Despues de correr aggregate_human.py
    uv run python -m src.analyze_human

Salidas en ``data/analysis/``:

  - ``human_jokes_ranking_extended.csv`` — ranking + BT + dimensiones
  - ``human_dimensions_per_joke.csv``    — matriz chiste x dimension
  - ``human_vs_llm_comparison.csv``      — chistes con scores humanos y LLM lado a lado
  - ``statistical_tests.txt``            — reporte de tests estadisticos
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Reusar utilidades de aggregate_human
from src.aggregate_human import (
    OUTPUT_DIR,
    cargar_datos,
    cargar_mapping,
    get_database_url,
    setup_logger,
)

DIMENSIONES = ["gracia", "empatia", "original", "adecuado", "redaccion", "nose"]


def bradley_terry(
    responses: list[dict],
    max_iter: int = 1000,
    tol: float = 1e-6,
    initial: float = 1.0,
) -> dict[str, float]:
    """Calcula ratings Bradley-Terry via MLE iterativo.

    Modelo: P(i wins j) = pi / (pi + pj)
    Empates contribuyen 0.5 win a cada lado.

    Iteracion clasica (Hunter 2004):
        pi_new = W_i / sum_j ((wij + wji) / (pi + pj))
    donde W_i = total wins de i (incluyendo 0.5 por empate).

    Returns
    -------
    dict[chiste_id -> rating], normalizado a media geometrica = 1.0
    """
    # Recolectar wins (con empates como 0.5)
    chistes = set()
    wins: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in responses:
        a, b = r["chiste_a_id"], r["chiste_b_id"]
        chistes.add(a)
        chistes.add(b)
        if r["voto"] == "A":
            wins[a][b] += 1.0
        elif r["voto"] == "B":
            wins[b][a] += 1.0
        else:  # empate: 0.5 a cada lado
            wins[a][b] += 0.5
            wins[b][a] += 0.5

    chistes = list(chistes)
    p = {c: initial for c in chistes}

    for it in range(max_iter):
        p_new = {}
        for i in chistes:
            wi = sum(wins[i].values())
            denom = 0.0
            for j in chistes:
                if i == j:
                    continue
                games_ij = wins[i][j] + wins[j][i]
                if games_ij > 0:
                    denom += games_ij / (p[i] + p[j])
            p_new[i] = wi / denom if denom > 0 else p[i]

        # Normalizar a media geometrica = 1
        log_mean = np.mean([np.log(max(v, 1e-12)) for v in p_new.values()])
        norm = np.exp(log_mean)
        p_new = {c: v / norm for c, v in p_new.items()}

        # Convergencia
        max_diff = max(abs(p_new[c] - p[c]) for c in chistes)
        p = p_new
        if max_diff < tol:
            break

    return p


def dimensiones_por_chiste(responses: list[dict]) -> pd.DataFrame:
    """Cuenta wins por dimension para cada chiste.

    Convencion:
      - Cuando voto in (A, B), las dimensiones del array justifican esa eleccion.
      - El chiste ganador suma 1 win en cada dimension presente en el array.
      - 'nose' (no sabria decir) se cuenta aparte como neutro.
    """
    stats_dim: dict[str, dict[str, int]] = defaultdict(
        lambda: {d: 0 for d in DIMENSIONES} | {"games_with_dim": 0}
    )

    for r in responses:
        if r["voto"] not in ("A", "B"):
            continue
        dims = r.get("dimensiones") or []
        if not dims:
            continue
        ganador = r["chiste_a_id"] if r["voto"] == "A" else r["chiste_b_id"]
        stats_dim[ganador]["games_with_dim"] += 1
        for d in dims:
            if d in DIMENSIONES:
                stats_dim[ganador][d] += 1

    rows = []
    for chiste, s in stats_dim.items():
        n = s["games_with_dim"]
        row = {"chiste_id": chiste, "wins_with_dim": n}
        for d in DIMENSIONES:
            row[f"wins_{d}"] = s[d]
            row[f"frac_{d}"] = round(s[d] / n, 3) if n else None
        rows.append(row)
    return pd.DataFrame(rows)


def tests_modelos(df: pd.DataFrame, log_lines: list[str]) -> None:
    """Tests estadisticos de diferencias entre modelos."""
    df_v = df[(df["model_name"] != "") & df["elo_mean"].notna()]
    if df_v.empty:
        log_lines.append("Sin datos para tests por modelo.")
        return

    modelos = sorted(df_v["model_name"].unique())
    grupos = {m: df_v[df_v["model_name"] == m]["elo_mean"].values
              for m in modelos}

    log_lines.append("=" * 80)
    log_lines.append("TESTS ESTADISTICOS — diferencias de ELO entre modelos")
    log_lines.append("=" * 80)
    log_lines.append("")
    log_lines.append("Resumen por modelo:")
    log_lines.append(f"  {'modelo':<30} {'n':<4} {'media':<8} {'mediana':<8} {'std':<6}")
    for m, vals in grupos.items():
        log_lines.append(f"  {m:<30} {len(vals):<4} "
                         f"{np.mean(vals):<8.1f} {np.median(vals):<8.1f} "
                         f"{np.std(vals):<6.1f}")

    # Kruskal-Wallis (no parametrico, 3+ grupos)
    if len(grupos) >= 3:
        h, p = stats.kruskal(*grupos.values())
        log_lines.append("")
        log_lines.append(f"Kruskal-Wallis H={h:.3f}  p={p:.4f}")
        log_lines.append(f"  Conclusion: hay {'diferencias significativas' if p < 0.05 else 'NO diferencias'} "
                         f"entre los {len(grupos)} modelos (alpha=0.05)")

    # Mann-Whitney pairwise + Cliff's delta (effect size no parametrico)
    log_lines.append("")
    log_lines.append("Comparaciones pairwise (Mann-Whitney U + Cliff's delta):")
    log_lines.append(f"  {'modelo_A':<30} {'vs':<3} {'modelo_B':<30} "
                     f"{'U':<8} {'p':<8} {'cliff_delta':<12}")

    def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
        """Cliff's delta: P(X>Y) - P(X<Y). Rango [-1, 1]."""
        nx, ny = len(x), len(y)
        if nx == 0 or ny == 0:
            return 0.0
        gt = sum(1 for xi in x for yj in y if xi > yj)
        lt = sum(1 for xi in x for yj in y if xi < yj)
        return (gt - lt) / (nx * ny)

    for i, ma in enumerate(modelos):
        for mb in modelos[i+1:]:
            xa, xb = grupos[ma], grupos[mb]
            try:
                u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            except ValueError:
                u, p = float("nan"), 1.0
            cd = cliff_delta(xa, xb)
            sig = "*" if p < 0.05 else " "
            log_lines.append(f"  {ma:<30} vs  {mb:<30} "
                             f"{u:<8.0f} {p:<8.4f} {cd:<12.3f}{sig}")

    log_lines.append("")
    log_lines.append("  Interpretacion Cliff's delta: |d|<0.147 trivial, "
                     "<0.33 pequeno, <0.474 medio, >=0.474 grande")


def tests_reasoning(df: pd.DataFrame, log_lines: list[str]) -> None:
    """Tests por nivel de razonamiento."""
    df_v = df[(df["reasoning_level"] != "") & df["elo_mean"].notna()]
    if df_v.empty:
        return

    grupos = {m: df_v[df_v["reasoning_level"] == m]["elo_mean"].values
              for m in sorted(df_v["reasoning_level"].unique())}

    log_lines.append("")
    log_lines.append("=" * 80)
    log_lines.append("TESTS — diferencias de ELO entre niveles de razonamiento")
    log_lines.append("=" * 80)
    log_lines.append("")
    log_lines.append("Resumen por nivel:")
    log_lines.append(f"  {'nivel':<15} {'n':<4} {'media':<8} {'mediana':<8} {'std':<6}")
    for m, vals in grupos.items():
        log_lines.append(f"  {m:<15} {len(vals):<4} "
                         f"{np.mean(vals):<8.1f} {np.median(vals):<8.1f} "
                         f"{np.std(vals):<6.1f}")

    if len(grupos) >= 2:
        h, p = stats.kruskal(*grupos.values()) if len(grupos) >= 3 else \
               stats.mannwhitneyu(*grupos.values(), alternative="two-sided")
        test_name = "Kruskal-Wallis" if len(grupos) >= 3 else "Mann-Whitney"
        log_lines.append("")
        log_lines.append(f"{test_name}: stat={h:.3f}  p={p:.4f}")


def comparar_humano_llm(
    df_human: pd.DataFrame,
    log_lines: list[str],
    output_dir: Path,
) -> pd.DataFrame | None:
    """Cruza ranking humano con scores del juez LLM (analytical_matrix_*).

    Busca los archivos analytical_matrix_*.csv en output_dir.
    """
    log_lines.append("")
    log_lines.append("=" * 80)
    log_lines.append("COMPARACION HUMANO ↔ LLM")
    log_lines.append("=" * 80)

    matrices = {
        "tres_evaluadores": output_dir / "analytical_matrix_tres_evaluadores.csv",
        "solo_cruzados":    output_dir / "analytical_matrix_solo_cruzados.csv",
        "solo_generador":   output_dir / "analytical_matrix_solo_generador.csv",
    }

    df_combined: pd.DataFrame | None = None
    for modalidad, path in matrices.items():
        if not path.exists():
            log_lines.append(f"  [SKIP] {path.name} no existe")
            continue
        df_llm = pd.read_csv(path)
        df_llm = df_llm[["joke_id", "juez_gracia", "pjpd_agr_gracia"]].copy()
        df_llm.columns = ["chiste_id",
                          f"juez_gracia_{modalidad}",
                          f"pjpd_agr_gracia_{modalidad}"]

        df_merge = df_human[["chiste_id", "elo_mean", "win_rate",
                             "stars_mean_when_winner", "model_name",
                             "reasoning_level"]].merge(df_llm, on="chiste_id",
                                                       how="inner")

        if df_merge.empty:
            log_lines.append(f"  [{modalidad}] sin chistes en comun")
            continue

        log_lines.append("")
        log_lines.append(f"Modalidad: {modalidad} ({len(df_merge)} chistes en comun)")

        # Pearson y Spearman
        for llm_col in [f"juez_gracia_{modalidad}", f"pjpd_agr_gracia_{modalidad}"]:
            sub = df_merge[["elo_mean", "win_rate", llm_col]].dropna()
            if len(sub) < 5:
                log_lines.append(f"  {llm_col}: muestra pequena ({len(sub)})")
                continue
            r_p_elo, p_p_elo = stats.pearsonr(sub["elo_mean"], sub[llm_col])
            r_s_elo, p_s_elo = stats.spearmanr(sub["elo_mean"], sub[llm_col])
            r_p_wr, p_p_wr = stats.pearsonr(sub["win_rate"], sub[llm_col])
            r_s_wr, p_s_wr = stats.spearmanr(sub["win_rate"], sub[llm_col])
            log_lines.append(f"  {llm_col}:")
            log_lines.append(f"    vs ELO     : Pearson r={r_p_elo:+.3f} (p={p_p_elo:.4f})  "
                             f"Spearman ρ={r_s_elo:+.3f} (p={p_s_elo:.4f})")
            log_lines.append(f"    vs winrate : Pearson r={r_p_wr:+.3f} (p={p_p_wr:.4f})  "
                             f"Spearman ρ={r_s_wr:+.3f} (p={p_s_wr:.4f})")

        # Acumular para el CSV consolidado (solo la modalidad principal)
        if modalidad == "tres_evaluadores":
            df_combined = df_merge

    return df_combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analisis avanzado humano: BT + dimensiones + tests + comp LLM")
    parser.add_argument("--mapping", default="data/traceability/mapping.json")
    parser.add_argument("--niveles", nargs="+",
                        default=["GOLD", "SILVER", "BRONZE"],
                        choices=["GOLD", "SILVER", "BRONZE", "FLAG", "REJECT"])
    parser.add_argument("--ranking-csv",
                        default="data/analysis/human_jokes_ranking.csv",
                        help="CSV con ELO y win_rate ya calculados")
    args = parser.parse_args()

    logger = setup_logger()

    # Cargar respuestas (mismas sesiones que aggregate_human)
    db_url = get_database_url()
    sesiones, responses = asyncio.run(cargar_datos(db_url, set(args.niveles)))
    logger.info("Sesiones: %d   Respuestas: %d", len(sesiones), len(responses))

    if not responses:
        logger.warning("Sin respuestas. Saliendo.")
        return

    # Cargar ranking previo (con ELO)
    ranking_path = Path(args.ranking_csv)
    if not ranking_path.exists():
        logger.error("Falta %s. Corre primero: uv run python -m src.aggregate_human",
                     ranking_path)
        return
    df_rank = pd.read_csv(ranking_path)
    logger.info("Ranking previo cargado: %d chistes", len(df_rank))

    # 1. Bradley-Terry
    logger.info("Calculando Bradley-Terry...")
    bt = bradley_terry(responses)
    df_bt = pd.DataFrame([
        {"chiste_id": c, "bt_rating": round(v, 4)}
        for c, v in bt.items()
    ])
    # Equivalente en escala ELO (400 * log10(rating))
    df_bt["bt_elo_equivalent"] = (400 * np.log10(df_bt["bt_rating"])).round(1)

    # 2. Dimensiones
    logger.info("Calculando dimensiones humanas...")
    df_dim = dimensiones_por_chiste(responses)
    out_dim = OUTPUT_DIR / "human_dimensions_per_joke.csv"
    df_dim.to_csv(out_dim, index=False, encoding="utf-8-sig")
    logger.info("[OK] %s (%d filas)", out_dim, len(df_dim))

    # 3. Merge ranking + BT + dimensiones
    df_extended = df_rank.merge(df_bt, on="chiste_id", how="left")
    df_extended = df_extended.merge(
        df_dim[["chiste_id", "frac_gracia", "frac_empatia", "frac_original",
                "frac_adecuado", "frac_redaccion"]],
        on="chiste_id", how="left",
    )
    out_ext = OUTPUT_DIR / "human_jokes_ranking_extended.csv"
    df_extended.to_csv(out_ext, index=False, encoding="utf-8-sig")
    logger.info("[OK] %s (%d filas)", out_ext, len(df_extended))

    # 4. Tests estadisticos
    log_lines: list[str] = []
    tests_modelos(df_extended, log_lines)
    tests_reasoning(df_extended, log_lines)

    # Correlacion ELO vs BT (control: deberian estar muy correlacionados)
    sub_bt = df_extended[["elo_mean", "bt_elo_equivalent"]].dropna()
    if len(sub_bt) >= 5:
        r_p, p_p = stats.pearsonr(sub_bt["elo_mean"], sub_bt["bt_elo_equivalent"])
        r_s, p_s = stats.spearmanr(sub_bt["elo_mean"], sub_bt["bt_elo_equivalent"])
        log_lines.append("")
        log_lines.append("=" * 80)
        log_lines.append("CONTROL — ELO vs Bradley-Terry (debe ser muy alta correlacion)")
        log_lines.append("=" * 80)
        log_lines.append(f"  Pearson r={r_p:+.3f} (p={p_p:.6f})")
        log_lines.append(f"  Spearman ρ={r_s:+.3f} (p={p_s:.6f})")

    # 5. Comparacion humano <-> LLM
    df_compare = comparar_humano_llm(df_extended, log_lines, OUTPUT_DIR)
    if df_compare is not None:
        out_cmp = OUTPUT_DIR / "human_vs_llm_comparison.csv"
        df_compare.to_csv(out_cmp, index=False, encoding="utf-8-sig")
        logger.info("[OK] %s (%d filas)", out_cmp, len(df_compare))

    # Escribir reporte de tests
    out_tests = OUTPUT_DIR / "statistical_tests.txt"
    out_tests.write_text("\n".join(log_lines), encoding="utf-8")
    logger.info("[OK] %s", out_tests)

    # Imprimir reporte
    print()
    for line in log_lines:
        print(line)

    # Top 10 con BT
    print()
    print("=" * 100)
    print("TOP 10 POR BRADLEY-TERRY (equivalente ELO)")
    print("=" * 100)
    cols = ["rank_elo", "chiste_id", "elo_mean", "bt_elo_equivalent", "win_rate",
            "games", "model_name", "prompt_id", "reasoning_level"]
    df_bt_sorted = df_extended.sort_values("bt_elo_equivalent", ascending=False)
    print(df_bt_sorted.head(10)[cols].to_string(index=False))

    print()
    logger.info("Analisis avanzado completado.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
