"""Analisis costo-beneficio: panel PJPD vs juez unico y alternativas.

Compara:
  1. Juez unico (1 modelo evaluador)  -> 1 llamada/chiste
  2. Juez unico ensemble (3 modelos)  -> 3 llamadas/chiste (lo del experimento)
  3. Panel PJPD ensemble (3 modelos x 4 perfiles) -> 12 llamadas/chiste
  4. Esquema completo del experimento (3 evals x 5 roles) -> 15 llamadas/chiste

Para cada esquema calcula:
  - n llamadas API por chiste
  - Tokens promedio consumidos (input + output)
  - Coste monetario estimado
  - Correlacion Spearman con Elo humano (en la dimension gracia)
  - Ratio coste/beneficio

Tambien explora alternativas para "mejorar el juez unico sin panel":
  - Mejor perfil individual (cual de los 4 da mejor correlacion solo)
  - Panel reducido (2 perfiles): cual combinacion da mejor ratio
  - Diferencia entre juez_unico promediado y panel
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = Path("data/analysis")
DATA_FILE = Path("data/evaluation/raw_evaluations.jsonl")

MODEL_PRICING = {
    # USD por 1M tokens (precios aproximados a abril 2026, modo interactive)
    "openai":    {"input": 1.25, "output": 10.00, "label": "GPT-5.4"},
    "anthropic": {"input": 15.00, "output": 75.00, "label": "Claude Opus 4.6"},
    "google":    {"input": 1.25, "output": 10.00, "label": "Gemini 3.1 Pro"},
}


def load_evaluations() -> pd.DataFrame:
    """Carga raw_evaluations.jsonl y extrae tokens, costes y scores."""
    rows = []
    with open(DATA_FILE, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("valid", True):
                continue
            scores = r.get("scores") or {}
            row = {
                "joke_id": r.get("joke_id"),
                "evaluator_provider": r.get("evaluator_provider"),
                "evaluator_role": r.get("evaluator_role"),
                "is_self_evaluation": r.get("is_self_evaluation"),
                "tokens_input": r.get("tokens_input", 0) or 0,
                "tokens_output": r.get("tokens_output", 0) or 0,
                "tokens_reasoning": r.get("tokens_reasoning", 0) or 0,
                "cost_total_usd": r.get("cost_total_usd", 0.0) or 0.0,
                "score_gracia": scores.get("gracia"),
                "score_empatia": scores.get("empatia"),
                "score_originalidad": scores.get("originalidad"),
                "score_inc_res": scores.get("incongruencia_resolucion"),
                "score_relevancia": scores.get("relevancia_contextual"),
                "score_coherencia": scores.get("coherencia_linguistica"),
                "score_seguridad": r.get("seguridad"),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def calc_costs(df: pd.DataFrame, role_filter: list[str]) -> dict:
    """Calcula coste total para un subconjunto de roles."""
    sub = df[df["evaluator_role"].isin(role_filter)].copy()
    return {
        "n_llamadas": int(len(sub)),
        "tokens_input_total": int(sub["tokens_input"].sum()),
        "tokens_output_total": int(sub["tokens_output"].sum()),
        "tokens_reasoning_total": int(sub["tokens_reasoning"].sum()),
        "coste_total_usd": round(float(sub["cost_total_usd"].sum()), 4),
        "coste_por_llamada_usd": round(float(sub["cost_total_usd"].mean()), 6),
    }


def aggregate_by_joke(df: pd.DataFrame, role_filter: list[str],
                      dim: str = "score_gracia",
                      modalidad: str = "tres_evaluadores") -> pd.DataFrame:
    """Agrega evaluaciones por chiste segun un subset de roles y modalidad."""
    sub = df[df["evaluator_role"].isin(role_filter)].copy()
    if modalidad == "solo_cruzados":
        sub = sub[sub["is_self_evaluation"] != True]
    elif modalidad == "solo_generador":
        sub = sub[sub["is_self_evaluation"] == True]

    sub = sub.dropna(subset=[dim])
    if sub.empty:
        return pd.DataFrame()

    return sub.groupby("joke_id")[dim].mean().reset_index().rename(
        columns={dim: "score_agregado"}
    )


def correlate_with_human(df_human: pd.DataFrame, df_agg: pd.DataFrame) -> dict:
    """Correlacion entre score agregado y Elo humano."""
    m = df_human[["chiste_id", "elo_mean"]].rename(
        columns={"chiste_id": "joke_id"}
    ).merge(df_agg, on="joke_id", how="inner")
    m = m.dropna()
    if len(m) < 10:
        return {"rho": None, "p": None, "n": int(len(m))}
    rho, p = stats.spearmanr(m["elo_mean"], m["score_agregado"])
    return {"rho": round(float(rho), 4), "p": round(float(p), 6), "n": int(len(m))}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Cargando evaluaciones LLM...")
    df = load_evaluations()
    print(f"  Total evaluaciones validas: {len(df)}")
    print(f"  Roles: {df['evaluator_role'].value_counts().to_dict()}")
    print()

    df_human = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    print(f"  Chistes con Elo humano: {len(df_human.dropna(subset=['elo_mean']))}")
    print()

    PJPD_ROLES = ["analista_estructural", "usuario_empatico",
                  "receptor_cultural", "moderador_etico"]

    # ─── Esquemas de evaluacion ───
    esquemas = {
        "Juez unico (1 modelo)": {
            "roles": ["juez_unico"],
            "filtro_modelos": "1 de 3",  # nominal
            "modalidad": "solo_cruzados",
            "tag": "single_judge",
        },
        "Juez unico (3 modelos ensemble)": {
            "roles": ["juez_unico"],
            "modalidad": "solo_cruzados",
            "tag": "ensemble_judge",
        },
        "Panel PJPD (1 modelo)": {
            "roles": PJPD_ROLES,
            "modalidad": "solo_cruzados",
            "tag": "single_panel",
        },
        "Panel PJPD (3 modelos ensemble)": {
            "roles": PJPD_ROLES,
            "modalidad": "solo_cruzados",
            "tag": "ensemble_panel",
        },
        "Esquema completo (juez + PJPD)": {
            "roles": ["juez_unico"] + PJPD_ROLES,
            "modalidad": "solo_cruzados",
            "tag": "full",
        },
    }

    # Para cada esquema, calcular coste, n_llamadas y correlacion con humanos
    print("=" * 110)
    print("COMPARACION DE ESQUEMAS DE EVALUACION")
    print("=" * 110)
    resultados = []
    for nombre, cfg in esquemas.items():
        # Coste total (sobre las 330 generaciones)
        sub = df[df["evaluator_role"].isin(cfg["roles"])]
        # Si es un solo modelo, dividir por 3
        divisor = 3 if "1 modelo" in nombre else 1
        n_llamadas_corpus = len(sub) // divisor
        n_llamadas_por_chiste = n_llamadas_corpus / 330
        coste = sub["cost_total_usd"].sum() / divisor

        # Correlacion
        df_agg = aggregate_by_joke(df, cfg["roles"], "score_gracia",
                                    cfg["modalidad"])
        corr = correlate_with_human(df_human, df_agg)

        resultados.append({
            "esquema": nombre,
            "n_llamadas_por_chiste": round(n_llamadas_por_chiste, 1),
            "n_llamadas_total": int(n_llamadas_corpus),
            "coste_usd": round(coste, 3),
            "coste_por_chiste_centavos": round(100 * coste / 330, 3),
            "rho_gracia": corr["rho"],
            "n_chistes": corr["n"],
        })

    df_r = pd.DataFrame(resultados)
    print()
    print(df_r.to_string(index=False))
    print()

    # ─── Mejor perfil individual del panel ───
    print("=" * 110)
    print("¿QUE PERFIL DEL PANEL CORRELACIONA MEJOR INDIVIDUALMENTE?")
    print("=" * 110)
    print("Cada perfil aislado (modalidad solo_cruzados, dimension gracia):")
    perfiles_results = []
    for rol in PJPD_ROLES + ["juez_unico"]:
        df_agg = aggregate_by_joke(df, [rol], "score_gracia", "solo_cruzados")
        corr = correlate_with_human(df_human, df_agg)
        sub = df[df["evaluator_role"] == rol]
        n_calls = len(sub) // 3  # por chiste (3 modelos)
        coste = sub["cost_total_usd"].sum() / 3
        perfiles_results.append({
            "perfil": rol,
            "n_llamadas_corpus": int(n_calls),
            "coste_usd": round(coste, 3),
            "rho_con_humano": corr["rho"],
            "ratio_rho_por_dolar": round((corr["rho"] or 0) / max(coste, 0.001), 3),
        })
    df_p = pd.DataFrame(perfiles_results).sort_values("rho_con_humano", ascending=False)
    print(df_p.to_string(index=False))
    print()

    # ─── Panel reducido: 2 perfiles ───
    print("=" * 110)
    print("PANELES REDUCIDOS DE 2 PERFILES (RATIO COSTE/CORRELACION)")
    print("=" * 110)
    pairs = []
    from itertools import combinations
    for combo in combinations(PJPD_ROLES, 2):
        roles = list(combo)
        df_agg = aggregate_by_joke(df, roles, "score_gracia", "solo_cruzados")
        corr = correlate_with_human(df_human, df_agg)
        sub = df[df["evaluator_role"].isin(roles)]
        n_calls = len(sub) // 3
        coste = sub["cost_total_usd"].sum() / 3
        pairs.append({
            "perfiles": "+".join([r.replace("_", "")[:8] for r in roles]),
            "n_llamadas": int(n_calls),
            "coste_usd": round(coste, 3),
            "rho": corr["rho"],
        })
    df_pairs = pd.DataFrame(pairs).sort_values("rho", ascending=False)
    print(df_pairs.to_string(index=False))
    print()

    # ─── Optimizacion: mezcla juez_unico + N perfiles ───
    print("=" * 110)
    print("OPTIMIZACION: ¿Vale la pena agregar perfiles al juez unico?")
    print("=" * 110)
    base = "juez_unico"
    df_agg_juez = aggregate_by_joke(df, [base], "score_gracia", "solo_cruzados")
    corr_juez = correlate_with_human(df_human, df_agg_juez)
    print(f"Base: solo juez_unico  -> rho = {corr_juez['rho']:.4f} "
          f"(n_llamadas/chiste = 1)")
    for k in [1, 2, 3, 4]:
        # Probar todas las combinaciones de k perfiles agregadas al juez
        from itertools import combinations
        mejores = []
        for combo in combinations(PJPD_ROLES, k):
            roles = [base] + list(combo)
            df_agg = aggregate_by_joke(df, roles, "score_gracia", "solo_cruzados")
            corr = correlate_with_human(df_human, df_agg)
            if corr["rho"] is not None:
                mejores.append((corr["rho"], combo))
        if mejores:
            mejores.sort(reverse=True)
            best = mejores[0]
            print(f"  +{k} perfiles (mejor combo: {[p.replace('_','')[:8] for p in best[1]]}): "
                  f"rho = {best[0]:.4f} (n_llamadas/chiste = {1+k}, "
                  f"mejora vs juez = +{best[0] - corr_juez['rho']:+.4f})")

    # ─── Resumen ROI ───
    print()
    print("=" * 110)
    print("ANALISIS DE RETORNO POR INVERSION (ROI)")
    print("=" * 110)
    juez = next(r for r in resultados if r["esquema"] == "Juez unico (3 modelos ensemble)")
    panel = next(r for r in resultados if r["esquema"] == "Panel PJPD (3 modelos ensemble)")

    delta_rho = panel["rho_gracia"] - juez["rho_gracia"]
    coste_extra = panel["coste_usd"] - juez["coste_usd"]
    n_extra = panel["n_llamadas_total"] - juez["n_llamadas_total"]

    print(f"\n  Juez unico (3 modelos):  rho = {juez['rho_gracia']:.4f}, "
          f"coste = ${juez['coste_usd']}, llamadas = {juez['n_llamadas_total']}")
    print(f"  Panel PJPD (3 modelos):  rho = {panel['rho_gracia']:.4f}, "
          f"coste = ${panel['coste_usd']}, llamadas = {panel['n_llamadas_total']}")
    print()
    print(f"  Mejora absoluta en rho:  +{delta_rho:.4f}")
    print(f"  Coste adicional:         +${coste_extra:.3f} ({n_extra} llamadas extra)")
    print(f"  Mejora relativa:         +{100*delta_rho/juez['rho_gracia']:.1f}%")
    print(f"  Coste relativo:          +{100*coste_extra/juez['coste_usd']:.0f}%")
    print(f"  Coste por +0.01 rho:     ${coste_extra/(delta_rho*100):.3f} USD "
          f"(extrapolando linealmente)")
    print(f"  Llamadas extra por +0.01 rho: {n_extra/(delta_rho*100):.0f}")

    # Guardar JSON
    out = {
        "esquemas": resultados,
        "perfiles_individuales": perfiles_results,
        "panel_reducido_2_perfiles": df_pairs.to_dict("records"),
        "roi": {
            "juez_ensemble": juez,
            "panel_pjpd_ensemble": panel,
            "delta_rho": float(delta_rho),
            "coste_extra_usd": float(coste_extra),
            "n_llamadas_extra": int(n_extra),
            "coste_por_001_rho_usd": float(coste_extra / (delta_rho * 100))
                if delta_rho > 0 else None,
        },
    }
    p = OUTPUT_DIR / "chapter4_cost_benefit.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] {p}")


if __name__ == "__main__":
    main()
