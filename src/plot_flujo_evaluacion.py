"""Genera la Figura 4.2: Flujo de evaluacion para un chiste individual.

Diagrama esquematico que muestra como cada chiste se evalua mediante:
  3 modelos evaluadores × (1 evaluador unico + 4 perfiles del panel) = 15 evaluaciones

Output:
  figures/fig_4_02_flujo_evaluacion_15.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

OUTPUT_FIG = Path("figures")

COLOR_GEMINI = "#4285F4"
COLOR_CLAUDE = "#D97757"
COLOR_GPT = "#10A37F"
COLOR_PANEL = "#5B6F8A"
COLOR_UNICO = "#9E9E9E"
COLOR_CHISTE = "#F4B400"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def main() -> None:
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 80)
    ax.set_aspect("equal")
    ax.axis("off")

    # Chiste fuente (centro izquierda)
    chiste_box = mpatches.FancyBboxPatch(
        (3, 35), 14, 10, boxstyle="round,pad=0.4",
        facecolor=COLOR_CHISTE, edgecolor="black", linewidth=1.2, alpha=0.85,
    )
    ax.add_patch(chiste_box)
    ax.text(10, 40, "Chiste\n(generado)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")

    # 3 evaluadores LLM
    modelos = [
        ("GPT-5.4", COLOR_GPT, 60),
        ("Claude Opus 4.6", COLOR_CLAUDE, 40),
        ("Gemini 3.1 Pro", COLOR_GEMINI, 20),
    ]
    for nombre, color, y in modelos:
        box = mpatches.FancyBboxPatch(
            (24, y - 3), 18, 6, boxstyle="round,pad=0.3",
            facecolor=color, edgecolor="black", linewidth=1.0, alpha=0.85,
        )
        ax.add_patch(box)
        ax.text(33, y, nombre, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")
        # Linea desde chiste
        ax.annotate("", xy=(24, y), xytext=(17, 40),
                    arrowprops=dict(arrowstyle="->", color="gray",
                                    linewidth=0.8, alpha=0.6))

    # 5 roles por modelo
    roles = [
        ("Juez único", COLOR_UNICO),
        ("AE", COLOR_PANEL),
        ("UE", COLOR_PANEL),
        ("RC", COLOR_PANEL),
        ("ME", COLOR_PANEL),
    ]
    role_x_start = 50

    for nombre, _, y_modelo in modelos:
        for i, (rol, color) in enumerate(roles):
            rx = role_x_start + i * 9
            box = mpatches.FancyBboxPatch(
                (rx, y_modelo - 2), 7, 4, boxstyle="round,pad=0.2",
                facecolor=color, edgecolor="black", linewidth=0.6, alpha=0.85,
            )
            ax.add_patch(box)
            ax.text(rx + 3.5, y_modelo, rol, ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white")
            # Linea modelo -> rol
            ax.annotate("", xy=(rx, y_modelo), xytext=(42, y_modelo),
                        arrowprops=dict(arrowstyle="-", color="gray",
                                        linewidth=0.4, alpha=0.5))

    # Etiqueta lateral
    ax.text(50, 73, "5 evaluaciones por modelo (1 juez único + 4 perfiles del panel)",
            ha="left", va="center", fontsize=10, fontweight="bold")

    # Recuadro total
    total_box = mpatches.FancyBboxPatch(
        (47, 5), 50, 10, boxstyle="round,pad=0.4",
        facecolor="#1F4E79", edgecolor="black", linewidth=1.2, alpha=0.9,
    )
    ax.add_patch(total_box)
    ax.text(72, 10, "Total: 3 modelos × 5 roles = 15 evaluaciones por chiste\n"
                    "(330 chistes × 15 = 4 950 evaluaciones LLM)",
            ha="center", va="center", fontsize=10, color="white",
            fontweight="bold")

    # Leyenda perfiles panel
    legend_y = 75
    ax.text(2, legend_y, "Perfiles del panel:", fontsize=8, fontweight="bold")
    leyenda = [
        "AE = Analista Estructural",
        "UE = Usuario Empático",
        "RC = Receptor Cultural",
        "ME = Moderador Ético",
    ]
    for i, txt in enumerate(leyenda):
        ax.text(2, legend_y - 2.5 - i * 2, txt, fontsize=7, family="serif")

    # Titulo
    ax.text(50, 79, "Flujo de evaluación automática para un chiste individual",
            ha="center", va="center", fontsize=12, fontweight="bold")

    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_02_flujo_evaluacion_15.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
