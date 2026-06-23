"""Generacion de figuras del Capitulo 4 del TFM.

Produce los PDFs de las figuras a partir de los CSVs ya generados por
``aggregate_human.py``, ``analyze_human.py`` y ``analyze_hypotheses.py``.

Salida en ``figures/``:
  fig_4_01_ranking_elo_modelo.pdf
  fig_4_02_perfil_dimensional_humano.pdf
  fig_4_03_distribucion_estrellas_empates.pdf
  fig_4_04_pjpd_vs_juez_unico.pdf
  fig_4_05_correlacion_humano_llm.pdf
  fig_4_06_scatter_humano_vs_llm.pdf
  fig_4_07_dimensiones_humanas.pdf
  fig_4_08_distribucion_ic.pdf
  fig_4_09_ic_vs_varianza_humana.pdf
  fig_4_10_top_bottom_chistes.pdf

Uso
---
::

    uv run python -m src.plot_results
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

OUTPUT_FIG = Path("figures")
INPUT_DIR = Path("data/analysis")

# Paleta de colores consistente
COLOR_GEMINI = "#4285F4"   # azul Google
COLOR_CLAUDE = "#D97757"   # naranja Anthropic
COLOR_GPT = "#10A37F"      # verde OpenAI
MODEL_COLORS = {
    "gemini-3.1-pro-preview": COLOR_GEMINI,
    "claude-opus-4-6": COLOR_CLAUDE,
    "gpt-5.4": COLOR_GPT,
}
MODEL_LABELS = {
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "claude-opus-4-6": "Claude Opus 4.6",
    "gpt-5.4": "GPT-5.4",
}
DIM_LABELS_HUM = {
    "frac_gracia": "Gracia",
    "frac_empatia": "Empatía",
    "frac_original": "Originalidad",
    "frac_adecuado": "Adecuado",
    "frac_redaccion": "Redacción",
}

# Estilo global
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_csv(name: str) -> pd.DataFrame | None:
    p = INPUT_DIR / name
    if not p.exists():
        print(f"  [SKIP] {name} no existe")
        return None
    return pd.read_csv(p)


# ─────────────────────────────────────────────────────────────────
# Fig 4.1 — Ranking ELO por modelo (boxplot + dispersion individual)
# ─────────────────────────────────────────────────────────────────
def fig_ranking_elo_modelo(df: pd.DataFrame) -> None:
    df = df.dropna(subset=["model_name", "elo_mean"])
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]
    palette = [MODEL_COLORS[m] for m in order]
    labels = [MODEL_LABELS[m] for m in order]

    sns.boxplot(data=df, x="model_name", y="elo_mean", order=order,
                palette=palette, showfliers=False, ax=ax,
                boxprops=dict(alpha=0.5))
    sns.stripplot(data=df, x="model_name", y="elo_mean", order=order,
                  palette=palette, size=4, alpha=0.85, ax=ax,
                  edgecolor="black", linewidth=0.4)

    ax.set_xticklabels(labels)
    ax.set_xlabel("Modelo generador")
    ax.set_ylabel("Puntuación ELO (humanos)")
    ax.set_title("Distribución del Humor Score (ELO) por modelo generador")
    ax.axhline(1500, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    medians = df.groupby("model_name")["elo_mean"].median()
    for i, m in enumerate(order):
        if m in medians.index:
            ax.text(i, medians[m] + 8, f"med={medians[m]:.0f}",
                    ha="center", fontsize=8, color="black", fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_01_ranking_elo_modelo.pdf")
    plt.close()
    print("  [OK] fig_4_01_ranking_elo_modelo.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.2 — Perfil dimensional humano por modelo (radar)
# ─────────────────────────────────────────────────────────────────
def fig_perfil_dimensional_radar(df: pd.DataFrame) -> None:
    df_v = df[df["model_name"] != ""].copy()
    cols = ["frac_gracia", "frac_empatia", "frac_original",
            "frac_adecuado", "frac_redaccion"]
    means = df_v.groupby("model_name")[cols].mean()

    if means.empty:
        print("  [SKIP] sin datos para perfil radar")
        return

    labels = [DIM_LABELS_HUM[c] for c in cols]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for model in ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]:
        if model not in means.index:
            continue
        vals = means.loc[model, cols].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2,
                color=MODEL_COLORS[model], label=MODEL_LABELS[model])
        ax.fill(angles, vals, alpha=0.12, color=MODEL_COLORS[model])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(["0,10", "0,20", "0,30", "0,40", "0,50"], fontsize=8)
    ax.set_title("Perfil dimensional humano por modelo\n(proporción de menciones por dimensión cuando es ganador)",
                 pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.10))
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_02_perfil_dimensional_humano.pdf")
    plt.close()
    print("  [OK] fig_4_02_perfil_dimensional_humano.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.3 — Distribución de estrellas y empates
# ─────────────────────────────────────────────────────────────────
def fig_distribucion_estrellas_empates(df: pd.DataFrame) -> None:
    df_v = df.dropna(subset=["stars_mean_when_winner", "model_name"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]

    # Panel izquierdo: estrellas
    sns.violinplot(data=df_v, x="model_name", y="stars_mean_when_winner",
                   order=order, palette=[MODEL_COLORS[m] for m in order],
                   ax=axes[0], inner="box", alpha=0.7)
    axes[0].set_xticklabels([MODEL_LABELS[m] for m in order])
    axes[0].set_xlabel("Modelo generador")
    axes[0].set_ylabel("Estrellas medias (cuando ganó)")
    axes[0].set_title("Distribución de estrellas por chiste ganador")
    axes[0].set_ylim(1, 5)

    # Panel derecho: tasa de empates por chiste (ties / games)
    df_v["tie_rate"] = df_v["ties"] / df_v["games"].replace(0, np.nan)
    sns.boxplot(data=df_v, x="model_name", y="tie_rate", order=order,
                palette=[MODEL_COLORS[m] for m in order], ax=axes[1],
                showfliers=False, boxprops=dict(alpha=0.6))
    sns.stripplot(data=df_v, x="model_name", y="tie_rate", order=order,
                  palette=[MODEL_COLORS[m] for m in order], size=3, alpha=0.6,
                  ax=axes[1], edgecolor="black", linewidth=0.3)
    axes[1].set_xticklabels([MODEL_LABELS[m] for m in order])
    axes[1].set_xlabel("Modelo generador")
    axes[1].set_ylabel("Proporción de empates en sus pares")
    axes[1].set_title("Tasa de empates por chiste")

    plt.suptitle("Calidad subjetiva (estrellas) y discriminabilidad (empates) por modelo",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_03_distribucion_estrellas_empates.pdf")
    plt.close()
    print("  [OK] fig_4_03_distribucion_estrellas_empates.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.4 — PJPD vs Juez único: correlaciones por dimensión
# ─────────────────────────────────────────────────────────────────
def fig_pjpd_vs_juez(df: pd.DataFrame) -> None:
    """Barras pareadas por dimension: spearman juez_unico vs PJPD agregado.

    Recomputa Spearman(Elo, dim) para juez y PJPD directamente desde la matriz
    analitica de tres evaluadores y el Elo humano (la MISMA fuente que la tabla
    de alineacion). Antes leia hypothesis_H1_*.csv, que podia quedar
    desactualizado y mostrar deltas distintos a los de la tabla.
    """
    from scipy import stats as _stats
    mat = pd.read_csv(INPUT_DIR / "analytical_matrix_tres_evaluadores.csv")
    hr = pd.read_csv(INPUT_DIR / "human_jokes_ranking_extended.csv")
    idc = "chiste_id" if "chiste_id" in hr.columns else "joke_id"
    base = (hr[[idc, "elo_mean"]].rename(columns={idc: "joke_id"})
            .merge(mat, on="joke_id", how="inner").dropna(subset=["elo_mean"]))
    dims = ["gracia", "empatia", "originalidad", "incongruencia_resolucion",
            "relevancia_contextual", "coherencia_linguistica", "seguridad"]
    recs = []
    for d in dims:
        s = base[["elo_mean", f"juez_{d}", f"pjpd_agr_{d}"]].dropna()
        if len(s) < 10:
            continue
        rj = float(_stats.spearmanr(s["elo_mean"], s[f"juez_{d}"]).statistic)
        rp = float(_stats.spearmanr(s["elo_mean"], s[f"pjpd_agr_{d}"]).statistic)
        # Delta a partir de las correlaciones REDONDEADAS a 3 decimales, igual
        # que la tabla de alineacion (p. ej. gracia 0,314-0,290 = +0,024;
        # relevancia 0,154-0,125 = +0,029), para que la anotacion coincida.
        recs.append({"dimension": d, "spearman_juez_unico": rj,
                     "spearman_pjpd_agr": rp,
                     "delta_pjpd_minus_juez": round(rp, 3) - round(rj, 3)})
    sub = pd.DataFrame(recs)
    if sub.empty:
        return

    sub = sub.sort_values("spearman_pjpd_agr", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(sub))
    bar_h = 0.38
    ax.barh(y - bar_h/2, sub["spearman_juez_unico"], bar_h,
            label="Juez único", color="#9CA3AF", edgecolor="black", alpha=0.8)
    ax.barh(y + bar_h/2, sub["spearman_pjpd_agr"], bar_h,
            label="PJPD agregado", color="#1F4E79", edgecolor="black", alpha=0.85)

    for i, row in enumerate(sub.itertuples()):
        delta = row.delta_pjpd_minus_juez
        if delta > 0:
            ax.text(max(row.spearman_juez_unico, row.spearman_pjpd_agr) + 0.01,
                    i, f"+{delta:.3f}", va="center", fontsize=8, color="#1F4E79",
                    fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(sub["dimension"])
    ax.set_xlabel("Correlación de Spearman con ELO humano")
    ax.set_title("Alineación con humanos: PJPD agregado vs juez único\n(modalidad: tres evaluadores)")
    ax.axvline(0, color="black", linewidth=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_04_pjpd_vs_juez_unico.pdf")
    plt.close()
    print("  [OK] fig_4_04_pjpd_vs_juez_unico.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.5 — Heatmap de correlaciones humano-LLM
# ─────────────────────────────────────────────────────────────────
def fig_correlacion_humano_llm(df: pd.DataFrame) -> None:
    """Heatmap: dimension LLM x modalidad x metric -> spearman PJPD."""
    if df.empty:
        return
    pivot = df.pivot_table(
        index="dimension",
        columns=["modalidad", "metric_humano"],
        values="spearman_pjpd_agr",
        aggfunc="first",
    )
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-0.5, vmax=0.5, ax=ax, cbar_kws={"label": "Spearman ρ"},
                linewidths=0.4, linecolor="white")
    ax.set_title("Correlación humano ↔ LLM (PJPD agregado)\npor dimensión, modalidad y métrica humana")
    ax.set_xlabel("(Modalidad, Métrica humana)")
    ax.set_ylabel("Dimensión LLM")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_05_correlacion_humano_llm.pdf")
    plt.close()
    print("  [OK] fig_4_05_correlacion_humano_llm.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.6 — Scatter ELO humano vs juez_gracia LLM
# ─────────────────────────────────────────────────────────────────
def fig_scatter_humano_vs_llm(df: pd.DataFrame) -> None:
    needed = ["elo_mean", "pjpd_agr_gracia_tres_evaluadores", "model_name"]
    if not all(c in df.columns for c in needed):
        return
    sub = df.dropna(subset=needed)
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    for model in ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]:
        d = sub[sub["model_name"] == model]
        if d.empty:
            continue
        ax.scatter(d["pjpd_agr_gracia_tres_evaluadores"], d["elo_mean"],
                   s=45, color=MODEL_COLORS[model], label=MODEL_LABELS[model],
                   alpha=0.7, edgecolor="black", linewidth=0.4)

    # Linea de tendencia global
    if len(sub) >= 5:
        z = np.polyfit(sub["pjpd_agr_gracia_tres_evaluadores"],
                       sub["elo_mean"], 1)
        x = np.linspace(sub["pjpd_agr_gracia_tres_evaluadores"].min(),
                        sub["pjpd_agr_gracia_tres_evaluadores"].max(), 100)
        ax.plot(x, np.poly1d(z)(x), "--", color="black", alpha=0.5,
                label="Tendencia lineal")

    from scipy import stats as scistats
    r, p = scistats.spearmanr(sub["pjpd_agr_gracia_tres_evaluadores"],
                              sub["elo_mean"])
    ax.text(0.03, 0.97, f"Spearman ρ = {r:+.3f}\np = {p:.4f}\nn = {len(sub)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="gray", alpha=0.85))

    ax.set_xlabel("PJPD agregado · gracia (LLM, modalidad tres evaluadores)")
    ax.set_ylabel("Puntuación ELO humana")
    ax.set_title("Alineación entre rating humano y juicio del panel LLM")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_06_scatter_humano_vs_llm.pdf")
    plt.close()
    print("  [OK] fig_4_06_scatter_humano_vs_llm.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.7 — Dimensiones humanas: importancia por modelo
# ─────────────────────────────────────────────────────────────────
def fig_dimensiones_humanas(df: pd.DataFrame) -> None:
    """Barras agrupadas: media de frac_dim por modelo."""
    df_v = df[df["model_name"] != ""].copy()
    cols = ["frac_gracia", "frac_empatia", "frac_original",
            "frac_adecuado", "frac_redaccion"]
    means = df_v.groupby("model_name")[cols].mean()

    if means.empty:
        return

    order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]
    means = means.reindex([m for m in order if m in means.index])

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cols))
    n_models = len(means)
    bar_w = 0.27

    for i, model in enumerate(means.index):
        offset = (i - (n_models - 1) / 2) * bar_w
        ax.bar(x + offset, means.loc[model, cols], bar_w,
               label=MODEL_LABELS[model], color=MODEL_COLORS[model],
               edgecolor="black", linewidth=0.4, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([DIM_LABELS_HUM[c] for c in cols])
    ax.set_xlabel("Dimensión humana")
    ax.set_ylabel("Proporción de menciones (cuando ganó)")
    ax.set_title("Dimensiones humanas mencionadas como justificación de victoria, por modelo")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_07_dimensiones_humanas.pdf")
    plt.close()
    print("  [OK] fig_4_07_dimensiones_humanas.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.8 — Distribución del IC LLM
# ─────────────────────────────────────────────────────────────────
def fig_distribucion_ic(df_h3: pd.DataFrame) -> None:
    # IC sobre el corpus COMPLETO (330 chistes), coherente con el pie de figura
    # y con los cuadrantes IC x Gracia. df_h3 solo cubre los 120 chistes
    # evaluados por humanos y produciria una mediana distinta (0,0052 vs 0,0069).
    mat = pd.read_csv(INPUT_DIR / "analytical_matrix_tres_evaluadores.csv")
    serie_ic = mat["ic_gracia"].dropna()
    if serie_ic.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(serie_ic, bins=25, color="#5B9BD5",
            edgecolor="black", alpha=0.85)
    mean = serie_ic.mean()
    median = serie_ic.median()
    ax.axvline(mean, color="red", linestyle="--", linewidth=1.4,
               label=f"Media = {mean:.4f}")
    ax.axvline(median, color="green", linestyle=":", linewidth=1.4,
               label=f"Mediana = {median:.4f}")
    ax.set_xlabel("Índice de Controversia (IC) sobre gracia")
    ax.set_ylabel("Número de chistes")
    ax.set_title("Distribución del Índice de Controversia entre roles PJPD\n(corpus completo, n = 330 chistes)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_08_distribucion_ic.pdf")
    plt.close()
    print("  [OK] fig_4_08_distribucion_ic.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.9 — IC LLM vs varianza humana
# ─────────────────────────────────────────────────────────────────
def fig_ic_vs_varianza(df_h3: pd.DataFrame) -> None:
    if df_h3.empty or "var_humana" not in df_h3.columns:
        return
    sub = df_h3.dropna(subset=["ic_gracia", "var_humana"])
    if len(sub) < 10:
        return

    from scipy import stats as scistats
    r, p = scistats.spearmanr(sub["ic_gracia"], sub["var_humana"])

    fig, ax = plt.subplots(figsize=(8, 6))
    if "model_name" in sub.columns:
        for model in ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]:
            d = sub[sub["model_name"] == model]
            if d.empty:
                continue
            ax.scatter(d["ic_gracia"], d["var_humana"], s=40,
                       color=MODEL_COLORS.get(model, "gray"),
                       label=MODEL_LABELS.get(model, model),
                       alpha=0.7, edgecolor="black", linewidth=0.4)
    else:
        ax.scatter(sub["ic_gracia"], sub["var_humana"], s=40,
                   color="#5B9BD5", alpha=0.7, edgecolor="black", linewidth=0.4)

    z = np.polyfit(sub["ic_gracia"], sub["var_humana"], 1)
    x = np.linspace(sub["ic_gracia"].min(), sub["ic_gracia"].max(), 100)
    ax.plot(x, np.poly1d(z)(x), "--", color="black", alpha=0.5,
            label="Tendencia lineal")

    ax.text(0.03, 0.97, f"Spearman ρ = {r:+.3f}\np = {p:.4f}\nn = {len(sub)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor="gray", alpha=0.85))

    ax.set_xlabel("Índice de Controversia LLM (entre roles PJPD)")
    ax.set_ylabel("Varianza humana del outcome (gana/pierde)")
    ax.set_title("Relación entre divergencia analítica del LLM y varianza de gusto humano")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_09_ic_vs_varianza_humana.pdf")
    plt.close()
    print("  [OK] fig_4_09_ic_vs_varianza_humana.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.X — Efecto del razonamiento (con vs sin razonamiento extendido)
# ─────────────────────────────────────────────────────────────────
def fig_efecto_razonamiento(df: pd.DataFrame) -> None:
    """Compara modo estandar vs razonamiento extendido por modelo.

    El experimento sigue un diseno factorial 3 modelos x 2 modos. Para cada
    modelo se compara el modo estandar (reasoning_level='none' para GPT y
    Claude, 'low' para Gemini) con el modo razonamiento extendido ('high').
    """
    df_v = df[df["model_name"] != ""].copy()
    if df_v.empty:
        return

    # Normalizar el modo: high = "Razonamiento extendido", resto = "Estándar"
    df_v["modo"] = df_v["reasoning_level"].apply(
        lambda x: "Razonamiento extendido" if x == "high" else "Estándar"
    )

    # Mapeo de condiciones C1-C6 segun la metodologia (Tabla 3.3)
    cond_map = {
        ("gpt-5.4", "none"): "C1",
        ("gpt-5.4", "high"): "C2",
        ("claude-opus-4-6", "none"): "C3",
        ("claude-opus-4-6", "high"): "C4",
        ("gemini-3.1-pro-preview", "low"): "C5",
        ("gemini-3.1-pro-preview", "high"): "C6",
    }
    df_v["condicion"] = df_v.apply(
        lambda r: cond_map.get((r["model_name"], r["reasoning_level"]), ""),
        axis=1,
    )
    df_v = df_v[df_v["condicion"] != ""]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    order_modelos = ["gpt-5.4", "claude-opus-4-6", "gemini-3.1-pro-preview"]
    modos = ["Estándar", "Razonamiento extendido"]

    # ─────── Panel A: ELO por modelo y modo ───────
    bar_w = 0.36
    x = np.arange(len(order_modelos))
    palette_modos = {
        "Estándar": "#9CA3AF",                  # gris medio
        "Razonamiento extendido": "#1F4E79",    # azul oscuro
    }

    for i, modo in enumerate(modos):
        means_elo = []
        sems_elo = []
        for m in order_modelos:
            sub = df_v[(df_v["model_name"] == m) & (df_v["modo"] == modo)]
            if sub.empty:
                means_elo.append(np.nan)
                sems_elo.append(0)
            else:
                means_elo.append(sub["elo_mean"].mean())
                sems_elo.append(sub["elo_mean"].sem())
        offset = (i - 0.5) * bar_w
        axes[0].bar(x + offset, means_elo, bar_w, yerr=sems_elo, capsize=4,
                    color=palette_modos[modo], edgecolor="black",
                    linewidth=0.5, alpha=0.85, label=modo)

        # Etiquetas con valor numerico
        for j, val in enumerate(means_elo):
            if not np.isnan(val):
                axes[0].text(x[j] + offset, val + 6, f"{val:.0f}",
                             ha="center", va="bottom", fontsize=8,
                             fontweight="bold")

    # Anotacion del delta entre modos por modelo
    for j, m in enumerate(order_modelos):
        e_std = df_v[(df_v["model_name"] == m) & (df_v["modo"] == "Estándar")]["elo_mean"].mean()
        e_raz = df_v[(df_v["model_name"] == m) & (df_v["modo"] == "Razonamiento extendido")]["elo_mean"].mean()
        if not (np.isnan(e_std) or np.isnan(e_raz)):
            delta = e_raz - e_std
            sign = "+" if delta >= 0 else ""
            color_delta = "green" if delta > 0 else "red"
            axes[0].annotate(f"Δ = {sign}{delta:.1f}",
                             xy=(j, max(e_std, e_raz) + 30),
                             ha="center", fontsize=8.5, color=color_delta,
                             fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([MODEL_LABELS[m] for m in order_modelos])
    axes[0].set_xlabel("Modelo generador")
    axes[0].set_ylabel("Puntuación ELO media (humanos)")
    axes[0].set_title("Efecto del razonamiento extendido sobre el Humor Score (ELO)")
    axes[0].axhline(1500, color="gray", linestyle="--", linewidth=0.7, alpha=0.4)
    axes[0].legend(title="Modo de generación", loc="lower right")
    axes[0].set_ylim(1380, 1620)

    # ─────── Panel B: Win rate por modelo y modo ───────
    for i, modo in enumerate(modos):
        means_wr = []
        sems_wr = []
        for m in order_modelos:
            sub = df_v[(df_v["model_name"] == m) & (df_v["modo"] == modo)]
            if sub.empty:
                means_wr.append(np.nan)
                sems_wr.append(0)
            else:
                means_wr.append(sub["win_rate"].mean())
                sems_wr.append(sub["win_rate"].sem())
        offset = (i - 0.5) * bar_w
        axes[1].bar(x + offset, means_wr, bar_w, yerr=sems_wr, capsize=4,
                    color=palette_modos[modo], edgecolor="black",
                    linewidth=0.5, alpha=0.85, label=modo)
        for j, val in enumerate(means_wr):
            if not np.isnan(val):
                axes[1].text(x[j] + offset, val + 0.012, f"{val:.2f}",
                             ha="center", va="bottom", fontsize=8,
                             fontweight="bold")

    # Anotacion del delta
    for j, m in enumerate(order_modelos):
        w_std = df_v[(df_v["model_name"] == m) & (df_v["modo"] == "Estándar")]["win_rate"].mean()
        w_raz = df_v[(df_v["model_name"] == m) & (df_v["modo"] == "Razonamiento extendido")]["win_rate"].mean()
        if not (np.isnan(w_std) or np.isnan(w_raz)):
            delta_w = w_raz - w_std
            sign = "+" if delta_w >= 0 else ""
            color_delta = "green" if delta_w > 0 else "red"
            axes[1].annotate(f"Δ = {sign}{delta_w:.3f}",
                             xy=(j, max(w_std, w_raz) + 0.05),
                             ha="center", fontsize=8.5, color=color_delta,
                             fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([MODEL_LABELS[m] for m in order_modelos])
    axes[1].set_xlabel("Modelo generador")
    axes[1].set_ylabel("Win rate medio (humanos)")
    axes[1].set_title("Efecto del razonamiento extendido sobre el Win rate")
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=0.7, alpha=0.4)
    axes[1].legend(title="Modo de generación", loc="lower right")
    axes[1].set_ylim(0.30, 0.75)

    plt.suptitle("Comparación del efecto del razonamiento extendido por modelo",
                 fontsize=12, y=1.02, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_11_efecto_razonamiento.pdf")
    plt.close()
    print("  [OK] fig_4_11_efecto_razonamiento.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.X bis — Efecto del razonamiento por condicion (boxplot)
# ─────────────────────────────────────────────────────────────────
def fig_efecto_razonamiento_boxplot(df: pd.DataFrame) -> None:
    """Boxplot por condicion experimental (C1-C6) mostrando dispersion.

    Complementa la figura de barras con la dispersion intra-condicion.
    """
    df_v = df[df["model_name"] != ""].copy()
    if df_v.empty:
        return

    cond_map = {
        ("gpt-5.4", "none"): ("C1", "GPT estándar"),
        ("gpt-5.4", "high"): ("C2", "GPT razonamiento"),
        ("claude-opus-4-6", "none"): ("C3", "Claude estándar"),
        ("claude-opus-4-6", "high"): ("C4", "Claude razonamiento"),
        ("gemini-3.1-pro-preview", "low"): ("C5", "Gemini estándar"),
        ("gemini-3.1-pro-preview", "high"): ("C6", "Gemini razonamiento"),
    }
    df_v["cond_codigo"] = df_v.apply(
        lambda r: cond_map.get((r["model_name"], r["reasoning_level"]),
                               ("", ""))[0], axis=1)
    df_v["cond_label"] = df_v.apply(
        lambda r: cond_map.get((r["model_name"], r["reasoning_level"]),
                               ("", ""))[1], axis=1)
    df_v = df_v[df_v["cond_codigo"] != ""]

    cond_order = ["C1", "C2", "C3", "C4", "C5", "C6"]
    df_v = df_v[df_v["cond_codigo"].isin(cond_order)].copy()

    color_estandar = "#9CA3AF"
    color_razon = "#1F4E79"
    palette_cond = {
        "C1": color_estandar, "C3": color_estandar, "C5": color_estandar,
        "C2": color_razon,    "C4": color_razon,    "C6": color_razon,
    }
    palette_list = [palette_cond[c] for c in cond_order]
    labels = [cond_map.get(("gpt-5.4", "none"))[1] if c == "C1"
              else cond_map.get(("gpt-5.4", "high"))[1] if c == "C2"
              else cond_map.get(("claude-opus-4-6", "none"))[1] if c == "C3"
              else cond_map.get(("claude-opus-4-6", "high"))[1] if c == "C4"
              else cond_map.get(("gemini-3.1-pro-preview", "low"))[1] if c == "C5"
              else cond_map.get(("gemini-3.1-pro-preview", "high"))[1]
              for c in cond_order]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.boxplot(data=df_v, x="cond_codigo", y="elo_mean", order=cond_order,
                palette=palette_list, ax=ax, showfliers=False,
                boxprops=dict(alpha=0.55))
    sns.stripplot(data=df_v, x="cond_codigo", y="elo_mean", order=cond_order,
                  palette=palette_list, size=4, alpha=0.85, ax=ax,
                  edgecolor="black", linewidth=0.4)

    ax.set_xticklabels([f"{c}\n{l}" for c, l in zip(cond_order, labels)],
                       fontsize=8.5)
    ax.set_xlabel("Condición experimental")
    ax.set_ylabel("Puntuación ELO (humanos)")
    ax.set_title("Distribución del Humor Score (ELO) por las 6 condiciones del diseño factorial 3×2")
    ax.axhline(1500, color="gray", linestyle="--", linewidth=0.7, alpha=0.4)

    legend_elements = [
        Patch(facecolor=color_estandar, edgecolor="black",
              label="Modo estándar (none/low)", alpha=0.7),
        Patch(facecolor=color_razon, edgecolor="black",
              label="Razonamiento extendido (high)", alpha=0.7),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              title="Modo de generación")

    # Lineas de pareo entre cada modelo (estandar -> razonamiento)
    for i in range(0, 6, 2):
        # Extender visualmente con un trazo del par
        m_std = df_v[df_v["cond_codigo"] == cond_order[i]]["elo_mean"].mean()
        m_raz = df_v[df_v["cond_codigo"] == cond_order[i+1]]["elo_mean"].mean()
        if not (np.isnan(m_std) or np.isnan(m_raz)):
            ax.plot([i, i+1], [m_std, m_raz], "o-", color="black",
                    alpha=0.4, linewidth=1.2, markersize=6)
            delta = m_raz - m_std
            sign = "+" if delta >= 0 else ""
            color_delta = "green" if delta > 0 else "red"
            ax.text(i + 0.5, max(m_std, m_raz) + 18, f"Δ = {sign}{delta:.1f}",
                    ha="center", fontsize=9, color=color_delta,
                    fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_12_efecto_razonamiento_boxplot.pdf")
    plt.close()
    print("  [OK] fig_4_12_efecto_razonamiento_boxplot.pdf")


# ─────────────────────────────────────────────────────────────────
# Fig 4.10 — Top 10 vs Bottom 10 chistes (heatmap dimensiones)
# ─────────────────────────────────────────────────────────────────
def fig_top_bottom_chistes(df_ext: pd.DataFrame) -> None:
    df_sorted = df_ext.sort_values("elo_mean", ascending=False).copy()
    top10 = df_sorted.head(10)
    bot10 = df_sorted.tail(10)
    selected = pd.concat([top10, bot10])
    selected["grupo"] = ["TOP 10"] * len(top10) + ["BOTTOM 10"] * len(bot10)

    cols_dim = ["frac_gracia", "frac_empatia", "frac_original",
                "frac_adecuado", "frac_redaccion"]
    if not all(c in selected.columns for c in cols_dim):
        return

    matrix = selected.set_index("chiste_id")[cols_dim].copy()
    matrix.columns = [DIM_LABELS_HUM[c] for c in cols_dim]

    fig, ax = plt.subplots(figsize=(8, 9))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                cbar_kws={"label": "Proporción"}, linewidths=0.4,
                linecolor="white", ax=ax, vmin=0, vmax=0.8)

    for i in range(10):
        ax.add_patch(plt.Rectangle((0, i), len(cols_dim), 1, fill=False,
                                    edgecolor="green", linewidth=1.5))
    for i in range(10, 20):
        ax.add_patch(plt.Rectangle((0, i), len(cols_dim), 1, fill=False,
                                    edgecolor="red", linewidth=1.5))

    ax.set_title("Perfil dimensional de chistes top 10 (verde) y bottom 10 (rojo)")
    ax.set_xlabel("Dimensión humana")
    ax.set_ylabel("ID del chiste (ordenado por ELO)")

    legend_elements = [
        Patch(edgecolor="green", facecolor="white", label="TOP 10 (mayor ELO)"),
        Patch(edgecolor="red", facecolor="white", label="BOTTOM 10 (menor ELO)"),
    ]
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.30, -0.02), loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG / "fig_4_10_top_bottom_chistes.pdf")
    plt.close()
    print("  [OK] fig_4_10_top_bottom_chistes.pdf")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    print(f"Output directory: {OUTPUT_FIG.resolve()}")
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    df_rank = load_csv("human_jokes_ranking.csv")
    df_ext = load_csv("human_jokes_ranking_extended.csv")
    df_h1 = load_csv("hypothesis_H1_pjpd_vs_juez.csv")
    df_h3 = load_csv("hypothesis_H3_divergencia.csv")
    df_cmp = load_csv("human_vs_llm_comparison.csv")

    if df_rank is None:
        print("[ERROR] human_jokes_ranking.csv no existe. Corre primero "
              "'uv run python -m src.aggregate_human'")
        return

    print()
    print("Generando figuras del Capitulo 4...")

    fig_ranking_elo_modelo(df_rank)
    if df_ext is not None:
        fig_perfil_dimensional_radar(df_ext)
        fig_dimensiones_humanas(df_ext)
        fig_top_bottom_chistes(df_ext)
    fig_distribucion_estrellas_empates(df_rank)
    fig_efecto_razonamiento(df_rank)
    fig_efecto_razonamiento_boxplot(df_rank)

    if df_h1 is not None:
        fig_pjpd_vs_juez(df_h1)
        fig_correlacion_humano_llm(df_h1)

    if df_cmp is not None:
        fig_scatter_humano_vs_llm(df_cmp)

    if df_h3 is not None:
        fig_distribucion_ic(df_h3)
        fig_ic_vs_varianza(df_h3)

    # Listar archivos generados
    print()
    print("=" * 70)
    print("FIGURAS GENERADAS")
    print("=" * 70)
    pdfs = sorted(OUTPUT_FIG.glob("*.pdf"))
    for p in pdfs:
        size_kb = p.stat().st_size / 1024
        print(f"  {p.name:<50} {size_kb:>7.1f} KB")
    print(f"\nTotal: {len(pdfs)} figuras en {OUTPUT_FIG.resolve()}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
