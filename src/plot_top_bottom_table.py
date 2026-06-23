"""Genera un PDF con tablas comparativas de TOP 10 y BOTTOM 10 chistes.

Carga el ranking humano (ELO) y el texto de los chistes desde la BD de
``joki-api``. Produce un PDF de dos paginas (landscape) con:
  - Pagina 1: TOP 10 chistes (mejor ELO)
  - Pagina 2: BOTTOM 10 chistes (peor ELO)

Cada tabla incluye: rank, ID, modelo, modo, prompt, ELO, WR, texto.

Uso
---
::

    uv run python -m src.plot_top_bottom_table
"""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT_FIG = Path("figures")
INPUT_DIR = Path("data/analysis")

MODEL_LABELS = {
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "claude-opus-4-6": "Claude Opus 4.6",
    "gpt-5.4": "GPT-5.4",
}

MODO_LABEL = {
    "none": "Estándar",
    "low": "Estándar (low)",
    "high": "Razonamiento ext.",
}


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    joki_api_env = Path("C:/Localrepo/joki-api/.env.local")
    if joki_api_env.exists():
        for line in joki_api_env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DATABASE_URL no encontrada")


async def cargar_textos_chistes(ids: list[str]) -> dict[str, str]:
    import asyncpg
    db_url = get_database_url()
    conn = await asyncpg.connect(db_url, statement_cache_size=0)
    try:
        rows = await conn.fetch(
            "SELECT id, texto FROM chiste WHERE id = ANY($1::varchar[])",
            ids,
        )
        return {r["id"]: r["texto"] for r in rows}
    finally:
        await conn.close()


def render_table_page(pdf: PdfPages, df: pd.DataFrame, title: str,
                      color_header: str, color_band: str) -> None:
    """Renderiza una pagina con una tabla de chistes."""
    n = len(df)
    # Tamano A4 landscape (11.69 x 8.27 in)
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Titulo
    ax.text(0.5, 0.96, title, ha="center", va="top",
            fontsize=14, fontweight="bold")

    # Configuracion del layout
    headers = ["#", "ID", "Modelo", "Modo", "Prompt", "ELO", "WR", "Texto del chiste"]
    col_widths = [0.025, 0.045, 0.085, 0.075, 0.045, 0.045, 0.040, 0.640]
    col_x = [0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)
    # Normalizar ancho total a [0.02, 0.98]
    total = col_x[-1]
    col_x = [0.02 + 0.96 * (x / total) for x in col_x]

    # Posicion vertical de la tabla
    top_y = 0.91
    row_h = 0.075   # alto disponible por fila

    # Header
    header_y = top_y
    for i, (h, x0, x1) in enumerate(zip(headers, col_x[:-1], col_x[1:])):
        rect = plt.Rectangle((x0, header_y - row_h), x1 - x0, row_h,
                             facecolor=color_header, edgecolor="black",
                             linewidth=0.6)
        ax.add_patch(rect)
        ax.text((x0 + x1) / 2, header_y - row_h / 2, h, ha="center",
                va="center", fontsize=9, fontweight="bold", color="white")

    # Filas
    for idx, (_, row) in enumerate(df.iterrows()):
        y_top = header_y - row_h - idx * row_h
        y_bot = y_top - row_h

        # Banda alterna
        if idx % 2 == 1:
            ax.add_patch(plt.Rectangle(
                (col_x[0], y_bot), col_x[-1] - col_x[0], row_h,
                facecolor=color_band, edgecolor="none", alpha=0.35,
            ))

        # Bordes de columna
        for x0, x1 in zip(col_x[:-1], col_x[1:]):
            ax.add_patch(plt.Rectangle((x0, y_bot), x1 - x0, row_h,
                                        facecolor="none", edgecolor="black",
                                        linewidth=0.3))

        # Contenido
        cells = [
            str(row["rank"]),
            row["chiste_id"],
            MODEL_LABELS.get(row["model_name"], row["model_name"])[:18],
            MODO_LABEL.get(row["reasoning_level"], row["reasoning_level"] or "-"),
            row["prompt_id"] or "-",
            f"{row['elo_mean']:.0f}",
            f"{row['win_rate']:.2f}",
            row["texto"],
        ]
        for i, (cell, x0, x1) in enumerate(zip(cells, col_x[:-1], col_x[1:])):
            cx = (x0 + x1) / 2
            cy = (y_top + y_bot) / 2
            if i == len(cells) - 1:
                # Texto del chiste con wrap a la izquierda
                wrapped = textwrap.fill(cell, width=110)
                ax.text(x0 + 0.005, cy, wrapped, ha="left", va="center",
                        fontsize=7.0, family="serif")
            else:
                ax.text(cx, cy, cell, ha="center", va="center",
                        fontsize=8, family="serif")

    # Pie de pagina
    ax.text(0.5, 0.02,
            "Notas: ELO calculado con K=32 y 100 iteraciones (shuffle aleatorio). "
            "WR = Win rate ajustado por empates ((wins + 0.5 × ties) / games). "
            "Modo 'Estándar (low)' aplica solo a Gemini, que requiere razonamiento mínimo.",
            ha="center", va="bottom", fontsize=7, style="italic", color="gray")

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    ranking_path = INPUT_DIR / "human_jokes_ranking.csv"
    if not ranking_path.exists():
        print(f"[ERROR] {ranking_path} no existe. Corre primero "
              "'uv run python -m src.aggregate_human'")
        return

    df = pd.read_csv(ranking_path)
    df = df.dropna(subset=["elo_mean"]).copy()
    df = df.sort_values("elo_mean", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    # Top 10 y Bottom 10
    top10 = df.head(10).copy()
    bot10 = df.tail(10).copy().sort_values("elo_mean", ascending=True).reset_index(drop=True)

    # Cargar textos de los 20 chistes
    ids = list(top10["chiste_id"]) + list(bot10["chiste_id"])
    print(f"Cargando texto de {len(ids)} chistes desde la BD...")
    textos = asyncio.run(cargar_textos_chistes(ids))
    print(f"  Recuperados: {len(textos)}/{len(ids)}")

    top10["texto"] = top10["chiste_id"].map(textos).fillna("[texto no disponible]")
    bot10["texto"] = bot10["chiste_id"].map(textos).fillna("[texto no disponible]")

    # Generar PDF multi-pagina
    out_pdf = OUTPUT_FIG / "fig_4_13_chistes_top_bottom_texto.pdf"
    with PdfPages(out_pdf) as pdf:
        # Pagina 1: TOP 10
        render_table_page(
            pdf, top10,
            title="TOP 10 chistes — mejor Humor Score (ELO humano)",
            color_header="#1F4E79",   # azul oscuro
            color_band="#D9E2F3",     # azul claro
        )
        # Pagina 2: BOTTOM 10
        render_table_page(
            pdf, bot10,
            title="BOTTOM 10 chistes — peor Humor Score (ELO humano)",
            color_header="#9E2A2B",   # rojo oscuro
            color_band="#F4CCCC",     # rojo claro
        )

    print()
    print("=" * 70)
    print(f"PDF generado: {out_pdf}")
    print("=" * 70)
    size_kb = out_pdf.stat().st_size / 1024
    print(f"  Tamaño: {size_kb:.1f} KB")
    print(f"  Páginas: 2 (landscape A4)")
    print(f"  TOP 10 ELO range: {top10['elo_mean'].min():.0f} → {top10['elo_mean'].max():.0f}")
    print(f"  BOT 10 ELO range: {bot10['elo_mean'].min():.0f} → {bot10['elo_mean'].max():.0f}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
