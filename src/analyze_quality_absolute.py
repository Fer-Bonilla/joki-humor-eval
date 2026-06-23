"""Analisis exploratorio de calidad humoristica ABSOLUTA basado en estrellas.

A diferencia del Elo (ranking relativo), las estrellas (1-5) tienen
interpretacion absoluta inherente:
  1 = pesimo, 2 = malo, 3 = neutral, 4 = bueno, 5 = excelente

Este script trabaja sobre los CSVs ya generados por aggregate_human.py:
  - human_jokes_ranking.csv (120 chistes con stars_mean_when_winner)
  - human_jokes_ranking_extended.csv (+ metadata: modelo, prompt, categoria)

Produce:
  - Distribucion de estrellas medias por chiste
  - Indice de Calidad Absoluta (% chistes con media >=4)
  - Comparacion entre modelos / condiciones / categorias
  - Figuras y reporte JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

OUTPUT_DIR = Path("data/analysis")
OUTPUT_FIG = Path("figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_GEMINI = "#4285F4"
COLOR_CLAUDE = "#D97757"
COLOR_GPT = "#10A37F"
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

# Umbrales de calidad absoluta sobre la media de estrellas por chiste
TH_BUENO = 3.5      # chistes con media >=3.5 -> "buenos"
TH_NEUTRO_BAJO = 2.5  # chistes con media [2.5, 3.5) -> "neutros"
TH_MALO = 2.5       # chistes con media <2.5 -> "malos"


def calcular_metricas(s: pd.Series, label: str) -> dict:
    """Resumen de la distribucion."""
    s = s.dropna().astype(float)
    if s.empty:
        return {}
    return {
        "label": label,
        "n": int(len(s)),
        "mean": round(float(s.mean()), 3),
        "median": round(float(s.median()), 3),
        "std": round(float(s.std()), 3),
        "p10": round(float(s.quantile(0.10)), 3),
        "p25": round(float(s.quantile(0.25)), 3),
        "p75": round(float(s.quantile(0.75)), 3),
        "p90": round(float(s.quantile(0.90)), 3),
        "min": round(float(s.min()), 3),
        "max": round(float(s.max()), 3),
        "pct_buenos": round(100 * (s >= TH_BUENO).mean(), 1),  # >=3.5
        "pct_excelentes": round(100 * (s >= 4.0).mean(), 1),  # >=4.0
        "pct_malos": round(100 * (s < TH_MALO).mean(), 1),  # <2.5
        "pct_neutros": round(100 * ((s >= TH_MALO) & (s < TH_BUENO)).mean(), 1),
    }


def fig_distribucion_global(df: pd.DataFrame) -> None:
    """Histograma y CDF de stars_mean_when_winner sobre los 120 chistes."""
    s = df["stars_mean_when_winner"].dropna().astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: histograma
    ax = axes[0]
    bins = np.arange(1, 5.25, 0.25)
    counts, edges, patches = ax.hist(s, bins=bins, color="#5B9BD5",
                                     edgecolor="black", linewidth=0.4, alpha=0.85)
    # Colorear por umbrales
    for i, p in enumerate(patches):
        center = (edges[i] + edges[i+1]) / 2
        if center < TH_MALO:
            p.set_facecolor("#E74C3C")
        elif center < TH_BUENO:
            p.set_facecolor("#F39C12")
        else:
            p.set_facecolor("#27AE60")
        p.set_alpha(0.75)

    mean = float(s.mean())
    median = float(s.median())
    ax.axvline(mean, color="black", linestyle=":", linewidth=1.4,
               label=f"Media = {mean:.2f}")
    ax.axvline(median, color="black", linestyle="--", linewidth=1.4,
               label=f"Mediana = {median:.2f}")
    ax.axvline(3.0, color="gray", linestyle="-", linewidth=0.8, alpha=0.6,
               label="Punto neutral (3,0)")
    ax.set_xlabel("Estrellas medias por chiste (cuando ganó)")
    ax.set_ylabel("Número de chistes")
    ax.set_title("Distribución de calidad absoluta por chiste",
                 fontweight="bold")
    ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: torta de categorías
    ax = axes[1]
    n = len(s)
    n_malos = int((s < TH_MALO).sum())
    n_neutros = int(((s >= TH_MALO) & (s < TH_BUENO)).sum())
    n_buenos = int((s >= TH_BUENO).sum())
    sizes = [n_malos, n_neutros, n_buenos]
    labels_p = [
        f"Malos\n(<2,5)\n{n_malos} ({100*n_malos/n:.1f}%)",
        f"Neutros\n([2,5; 3,5))\n{n_neutros} ({100*n_neutros/n:.1f}%)",
        f"Buenos\n(>=3,5)\n{n_buenos} ({100*n_buenos/n:.1f}%)",
    ]
    colors = ["#E74C3C", "#F39C12", "#27AE60"]
    wedges, texts = ax.pie(sizes, labels=labels_p, colors=colors,
                           wedgeprops=dict(edgecolor="white", linewidth=1.5),
                           startangle=90, counterclock=False,
                           textprops={"fontsize": 10})
    ax.set_title(f"Composición cualitativa del corpus (n = {n} chistes)",
                 fontweight="bold")

    plt.suptitle(
        "Calidad humorística absoluta: media de estrellas por chiste",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_15_calidad_absoluta_global.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


def fig_comparativa_modelos(df: pd.DataFrame) -> None:
    """Boxplot + violin + barras de % buenos por modelo."""
    df = df[df["model_name"].isin(MODEL_COLORS.keys())].copy()
    order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel A: violin con stripplot
    ax = axes[0]
    sns.violinplot(data=df, x="model_name", y="stars_mean_when_winner",
                   order=order, palette=[MODEL_COLORS[m] for m in order],
                   inner=None, alpha=0.5, ax=ax, cut=0)
    sns.stripplot(data=df, x="model_name", y="stars_mean_when_winner",
                  order=order, palette=[MODEL_COLORS[m] for m in order],
                  size=4, alpha=0.85, edgecolor="black", linewidth=0.4, ax=ax)
    ax.axhline(TH_BUENO, color="green", linestyle="--", linewidth=0.8, alpha=0.6,
               label=f"Umbral 'bueno' (>={TH_BUENO})")
    ax.axhline(TH_MALO, color="red", linestyle="--", linewidth=0.8, alpha=0.6,
               label=f"Umbral 'malo' (<{TH_MALO})")
    ax.axhline(3.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.4)
    ax.set_xticklabels([MODEL_LABELS[m] for m in order])
    ax.set_xlabel("Modelo generador")
    ax.set_ylabel("Estrellas medias por chiste (1–5)")
    ax.set_title("Distribución de calidad absoluta por modelo",
                 fontweight="bold")
    ax.set_ylim(1, 5)
    ax.legend(loc="lower right", fontsize=8)

    # Medianas anotadas
    medians = df.groupby("model_name")["stars_mean_when_winner"].median()
    for i, m in enumerate(order):
        if m in medians.index:
            ax.text(i, medians[m] + 0.06, f"med = {medians[m]:.2f}",
                    ha="center", fontsize=8, fontweight="bold")

    # Panel B: % buenos / neutros / malos por modelo
    ax = axes[1]
    cats = []
    for m in order:
        s = df[df["model_name"] == m]["stars_mean_when_winner"].dropna()
        if s.empty:
            cats.append((0, 0, 0))
            continue
        n = len(s)
        cats.append((
            100 * (s < TH_MALO).sum() / n,
            100 * ((s >= TH_MALO) & (s < TH_BUENO)).sum() / n,
            100 * (s >= TH_BUENO).sum() / n,
        ))
    cats = np.array(cats)
    labels = [MODEL_LABELS[m] for m in order]

    x = np.arange(len(order))
    w = 0.27
    bars1 = ax.bar(x - w, cats[:, 0], w, color="#E74C3C", edgecolor="black",
                   linewidth=0.4, label=f"Malos (<{TH_MALO})")
    bars2 = ax.bar(x, cats[:, 1], w, color="#F39C12", edgecolor="black",
                   linewidth=0.4, label=f"Neutros ([{TH_MALO};{TH_BUENO}))")
    bars3 = ax.bar(x + w, cats[:, 2], w, color="#27AE60", edgecolor="black",
                   linewidth=0.4, label=f"Buenos (>={TH_BUENO})")
    for bars, vals in [(bars1, cats[:, 0]), (bars2, cats[:, 1]), (bars3, cats[:, 2])]:
        for b, v in zip(bars, vals):
            if v > 1:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2,
                        f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Porcentaje del corpus del modelo (%)")
    ax.set_title("Composición cualitativa por modelo", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, max(cats.flatten()) + 12)

    plt.suptitle("Calidad humorística absoluta por modelo generador",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_16_calidad_absoluta_modelo.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


def fig_heatmap_modelo_categoria(df: pd.DataFrame) -> None:
    """Heatmap de estrellas medias por modelo × categoría."""
    df = df[(df["model_name"] != "") & (df["prompt_category"] != "")].copy()
    if df.empty:
        return

    grp = df.groupby(["model_name", "prompt_category"])["stars_mean_when_winner"].agg(
        ["mean", "count"]
    ).reset_index()
    pivot = grp.pivot(index="model_name", columns="prompt_category", values="mean")
    counts = grp.pivot(index="model_name", columns="prompt_category", values="count")

    order = [m for m in ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]
             if m in pivot.index]
    pivot = pivot.reindex(order)
    counts = counts.reindex(order)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    cmap = sns.diverging_palette(15, 145, as_cmap=True, s=85, l=55, center="light")

    annot = np.empty_like(pivot.values, dtype=object)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            n = counts.values[i, j]
            if pd.isna(v):
                annot[i, j] = ""
            else:
                annot[i, j] = f"{v:.2f}\n(n={int(n)})"

    sns.heatmap(pivot.values, annot=annot, fmt="", cmap=cmap, center=2.5,
                vmin=1.5, vmax=4.0,
                xticklabels=pivot.columns,
                yticklabels=[MODEL_LABELS[m] for m in order],
                cbar_kws={"label": "Estrellas medias"},
                linewidths=0.5, linecolor="white", ax=ax,
                annot_kws={"fontsize": 9, "fontweight": "bold"})
    ax.set_title("Estrellas medias por modelo × categoría humorística",
                 fontweight="bold", pad=10)
    ax.set_xlabel("Categoría humorística")
    ax.set_ylabel("Modelo")

    fig.text(0.5, -0.05,
             "1 = muy malo · 2 = malo · 2,5 = umbral 'malo' · 3 = neutral · "
             "3,5 = umbral 'bueno' · 4 = bueno · 5 = excelente",
             ha="center", va="top", fontsize=8, style="italic", color="dimgray")

    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_17_estrellas_modelo_categoria.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    print("Cargando CSV de ranking extendido...")
    df = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df = df.dropna(subset=["stars_mean_when_winner"]).copy()
    print(f"  Chistes con estrellas: {len(df)}")
    print()

    # ─── Metricas globales ───
    print("=" * 80)
    print("METRICAS GLOBALES DE CALIDAD ABSOLUTA")
    print("=" * 80)
    m_global = calcular_metricas(df["stars_mean_when_winner"], "Todos los chistes")
    print(f"  n = {m_global['n']} chistes (los que fueron ganadores al menos una vez)")
    print(f"  Media:        {m_global['mean']}")
    print(f"  Mediana:      {m_global['median']}")
    print(f"  Desv. std:    {m_global['std']}")
    print(f"  Rango [min, max]: [{m_global['min']}, {m_global['max']}]")
    print(f"  Percentiles: P10={m_global['p10']} P25={m_global['p25']} "
          f"P75={m_global['p75']} P90={m_global['p90']}")
    print()
    print(f"  Composición cualitativa:")
    print(f"    Malos       (<2,5): {m_global['pct_malos']}%")
    print(f"    Neutros [2,5; 3,5): {m_global['pct_neutros']}%")
    print(f"    Buenos      (>=3,5): {m_global['pct_buenos']}%")
    print(f"    Excelentes   (>=4,0): {m_global['pct_excelentes']}%")
    print()

    # Interpretación
    media = m_global["mean"]
    print("INTERPRETACION CUALITATIVA:")
    if media < 2:
        nivel = "muy bajo (chistes consistentemente malos)"
    elif media < 2.5:
        nivel = "bajo (mayoría debajo del umbral aceptable)"
    elif media < 3:
        nivel = "bajo-medio (debajo del punto neutral de 3,0)"
    elif media < 3.5:
        nivel = "medio (cerca del punto neutral; ni claramente buenos ni malos)"
    elif media < 4:
        nivel = "medio-alto (mayoría aceptables, algunos buenos)"
    else:
        nivel = "alto (predominio de chistes buenos)"
    print(f"  Nivel global del corpus: {nivel}")
    print(f"  Distancia al punto neutral (3,0): {media - 3.0:+.2f}")
    print()

    # ─── Por modelo ───
    print("=" * 80)
    print("METRICAS POR MODELO")
    print("=" * 80)
    by_model = {}
    for model in MODEL_COLORS:
        sub = df[df["model_name"] == model]["stars_mean_when_winner"]
        if not sub.empty:
            by_model[model] = calcular_metricas(sub, MODEL_LABELS[model])
            m = by_model[model]
            print(f"\n  {m['label']} (n = {m['n']})")
            print(f"    Media: {m['mean']} | Mediana: {m['median']}")
            print(f"    % Malos: {m['pct_malos']}% | Neutros: {m['pct_neutros']}% | "
                  f"Buenos: {m['pct_buenos']}% | Excelentes (>=4): {m['pct_excelentes']}%")

    # ─── Test estadistico ───
    print()
    print("=" * 80)
    print("TEST KRUSKAL-WALLIS sobre estrellas medias por chiste entre modelos")
    print("=" * 80)
    grupos = [df[df["model_name"] == m]["stars_mean_when_winner"].dropna().values
              for m in MODEL_COLORS]
    h, p = stats.kruskal(*grupos)
    print(f"  H = {h:.3f}, p = {p:.6f}")

    print()
    print("Pairwise Mann-Whitney + Cliff's delta:")
    for i, m1 in enumerate(list(MODEL_COLORS.keys())):
        for m2 in list(MODEL_COLORS.keys())[i+1:]:
            x = df[df["model_name"] == m1]["stars_mean_when_winner"].dropna().values
            y = df[df["model_name"] == m2]["stars_mean_when_winner"].dropna().values
            u, p_pair = stats.mannwhitneyu(x, y, alternative="two-sided")
            gt = sum(1 for xi in x for yj in y if xi > yj)
            lt = sum(1 for xi in x for yj in y if xi < yj)
            cd = (gt - lt) / (len(x) * len(y))
            sig = " *" if p_pair < 0.05 else ""
            print(f"  {MODEL_LABELS[m1]:<22} vs {MODEL_LABELS[m2]:<22}: "
                  f"U={u:.0f} p={p_pair:.6f} delta={cd:+.3f}{sig}")

    # ─── Por categoría ───
    print()
    print("=" * 80)
    print("ESTRELLAS MEDIAS POR CATEGORIA HUMORISTICA")
    print("=" * 80)
    cat = df.dropna(subset=["prompt_category"])
    cat = cat[cat["prompt_category"] != ""]
    if not cat.empty:
        cat_stats = []
        for c, grp in cat.groupby("prompt_category"):
            s = grp["stars_mean_when_winner"].astype(float)
            cat_stats.append({
                "categoria": c,
                "n": int(len(s)),
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "pct_buenos": round(100 * (s >= TH_BUENO).mean(), 1),
            })
        cat_stats = sorted(cat_stats, key=lambda d: -d["mean"])
        print(f"\n  {'Categoria':<10} {'n':<4} {'media':<7} {'mediana':<8} {'%>=3.5':<7}")
        for c in cat_stats:
            print(f"  {c['categoria']:<10} {c['n']:<4} {c['mean']:<7} "
                  f"{c['median']:<8} {c['pct_buenos']:<7}")

    # ─── Por reasoning_level ───
    print()
    print("=" * 80)
    print("ESTRELLAS MEDIAS POR NIVEL DE RAZONAMIENTO")
    print("=" * 80)
    rl = df.dropna(subset=["reasoning_level"])
    rl = rl[rl["reasoning_level"] != ""]
    for r in ["none", "low", "high"]:
        sub = rl[rl["reasoning_level"] == r]["stars_mean_when_winner"]
        if not sub.empty:
            print(f"  {r:<6}: n={len(sub):<3} media={sub.mean():.3f} "
                  f"mediana={sub.median():.2f} %>=3.5={100*(sub>=TH_BUENO).mean():.1f}%")

    # Guardar JSON
    out_json = OUTPUT_DIR / "chapter4_quality_absolute.json"
    out_json.write_text(
        json.dumps({
            "global": m_global,
            "by_model": by_model,
            "kruskal_wallis": {"H": float(h), "p": float(p)},
            "umbrales": {"malo": TH_MALO, "bueno": TH_BUENO, "neutro": 3.0},
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] {out_json}")

    # Figuras
    print()
    print("Generando figuras...")
    fig_distribucion_global(df)
    fig_comparativa_modelos(df)
    fig_heatmap_modelo_categoria(df)


if __name__ == "__main__":
    main()
