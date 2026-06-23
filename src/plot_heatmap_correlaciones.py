"""Heatmap de correlaciones Spearman entre dimensiones humanas y dimensiones LLM.

Genera dos paneles lado a lado para facilitar la comparacion visual:
  - Panel izquierdo: dimensiones humanas vs juez unico LLM
  - Panel derecho:  dimensiones humanas vs PJPD agregado LLM

Cada celda muestra el coeficiente Spearman, con asterisco de significancia.

Output:
  figures/fig_4_11_heatmap_correlaciones_humano_llm.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

OUTPUT_FIG = Path("figures")
INPUT_DIR = Path("data/analysis")

# Dimensiones humanas (frac_*)
DIM_HUMANAS = [
    ("frac_gracia", "Gracia"),
    ("frac_empatia", "Empatía"),
    ("frac_original", "Originalidad"),
    ("frac_adecuado", "Adecuado"),
    ("frac_redaccion", "Redacción"),
]

# Dimensiones LLM (sin la familia de prefijo)
DIM_LLM = [
    ("gracia", "Gracia"),
    ("empatia", "Empatía"),
    ("originalidad", "Originalidad"),
    ("incongruencia_resolucion", "Inc.-res."),
    ("relevancia_contextual", "Relevancia"),
    ("coherencia_linguistica", "Coherencia"),
    ("seguridad", "Seguridad"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def calcular_matriz(df: pd.DataFrame, prefijo_llm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (matriz_rho, matriz_p, matriz_n) para las correlaciones."""
    n_h = len(DIM_HUMANAS)
    n_l = len(DIM_LLM)
    rho = np.zeros((n_h, n_l))
    p_mat = np.ones((n_h, n_l))
    n_mat = np.zeros((n_h, n_l), dtype=int)

    for i, (h_col, _) in enumerate(DIM_HUMANAS):
        for j, (l_dim, _) in enumerate(DIM_LLM):
            l_col = f"{prefijo_llm}{l_dim}"
            if h_col not in df.columns or l_col not in df.columns:
                rho[i, j] = np.nan
                continue
            sub = df[[h_col, l_col]].dropna()
            if len(sub) < 10:
                rho[i, j] = np.nan
                continue
            r, p = stats.spearmanr(sub[h_col], sub[l_col])
            rho[i, j] = r
            p_mat[i, j] = p
            n_mat[i, j] = len(sub)
    return rho, p_mat, n_mat


def annot_with_stars(rho: np.ndarray, p_mat: np.ndarray) -> np.ndarray:
    """Construye anotaciones con estrellas de significancia: * p<0.05, ** p<0.01, *** p<0.001."""
    out = np.empty_like(rho, dtype=object)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            r = rho[i, j]
            p = p_mat[i, j]
            if np.isnan(r):
                out[i, j] = ""
                continue
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            # Coma decimal espanola
            out[i, j] = f"{r:+.2f}".replace(".", ",") + stars
    return out


def main() -> None:
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    df_h = pd.read_csv(INPUT_DIR / "human_jokes_ranking_extended.csv")
    df_llm = pd.read_csv(INPUT_DIR / "analytical_matrix_tres_evaluadores.csv").rename(
        columns={"joke_id": "chiste_id"}
    )

    keep_cols_h = ["chiste_id"] + [c for c, _ in DIM_HUMANAS]
    df = df_h[keep_cols_h].merge(df_llm, on="chiste_id", how="inner")
    print(f"Chistes en interseccion: {len(df)}")

    # Calcular matrices para juez unico y para PJPD agregado
    rho_juez, p_juez, n_juez = calcular_matriz(df, "juez_")
    rho_pjpd, p_pjpd, n_pjpd = calcular_matriz(df, "pjpd_agr_")

    annot_juez = annot_with_stars(rho_juez, p_juez)
    annot_pjpd = annot_with_stars(rho_pjpd, p_pjpd)

    h_labels = [lbl for _, lbl in DIM_HUMANAS]
    l_labels = [lbl for _, lbl in DIM_LLM]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    cmap = sns.diverging_palette(220, 20, as_cmap=True, s=80, l=55, n=200)
    vmin, vmax = -0.5, 0.5

    # Panel izquierdo: juez unico
    sns.heatmap(rho_juez, annot=annot_juez, fmt="", cmap=cmap, vmin=vmin, vmax=vmax,
                center=0, ax=axes[0], cbar=False,
                xticklabels=l_labels, yticklabels=h_labels,
                linewidths=0.5, linecolor="white",
                annot_kws={"fontsize": 9, "fontweight": "bold"})
    axes[0].set_title("Juez único LLM (modalidad: tres evaluadores)",
                      fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Dimensión LLM (juez_*)", fontsize=10)
    axes[0].set_ylabel("Dimensión humana (frac_*)", fontsize=10)
    axes[0].tick_params(axis="x", rotation=35)
    for tick in axes[0].get_xticklabels():
        tick.set_ha("right")

    # Panel derecho: PJPD agregado
    hm = sns.heatmap(rho_pjpd, annot=annot_pjpd, fmt="", cmap=cmap, vmin=vmin, vmax=vmax,
                     center=0, ax=axes[1], cbar=True,
                     cbar_kws={"label": "Spearman ρ", "shrink": 0.85},
                     xticklabels=l_labels, yticklabels=h_labels,
                     linewidths=0.5, linecolor="white",
                     annot_kws={"fontsize": 9, "fontweight": "bold"})
    axes[1].set_title("Panel PJPD agregado (modalidad: tres evaluadores)",
                      fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Dimensión LLM (pjpd_agr_*)", fontsize=10)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=35)
    for tick in axes[1].get_xticklabels():
        tick.set_ha("right")

    # Leyenda de significancia + n
    n_total = int(n_pjpd.max())
    fig.text(0.5, -0.04,
             f"Significancia estadística: *** p < 0,001  ·  ** p < 0,01  ·  * p < 0,05  "
             f"(n = {n_total} chistes en común)",
             ha="center", va="top", fontsize=9, style="italic", color="dimgray")

    fig.suptitle(
        "Correlaciones Spearman: dimensiones humanas (filas) vs dimensiones LLM (columnas)",
        fontsize=12, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_11_heatmap_correlaciones_humano_llm.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")

    # Mostrar resumen de hallazgos
    print()
    print("=" * 80)
    print("RESUMEN — Correlaciones Spearman dimension humana × dimension LLM")
    print("=" * 80)
    print()
    print(f"{'':<13} {'JUEZ UNICO':>40}    {'PJPD AGREGADO':>40}")
    print(f"{'Dim humana':<13} " + " ".join([f"{l:>7}" for l in l_labels])
          + "    " + " ".join([f"{l:>7}" for l in l_labels]))
    for i, (_, h_lbl) in enumerate(DIM_HUMANAS):
        line_juez = " ".join([f"{rho_juez[i, j]:>+7.2f}" if not np.isnan(rho_juez[i, j]) else "    n/a"
                              for j in range(len(DIM_LLM))])
        line_pjpd = " ".join([f"{rho_pjpd[i, j]:>+7.2f}" if not np.isnan(rho_pjpd[i, j]) else "    n/a"
                              for j in range(len(DIM_LLM))])
        print(f"{h_lbl:<13} {line_juez}    {line_pjpd}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
