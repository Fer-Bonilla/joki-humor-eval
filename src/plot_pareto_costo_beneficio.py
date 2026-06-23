"""Frontera de Pareto: trade-off entre coste (numero de llamadas API)
y alineacion con humanos (rho Spearman) para distintas configuraciones
del marco de evaluacion.

Evalua todas las combinaciones posibles de roles (32 configuraciones)
y dibuja:
  - Todos los puntos coloreados por categoria de configuracion
  - La frontera de Pareto (configuraciones no dominadas)
  - Configuraciones notables resaltadas
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = Path("data/analysis")
OUTPUT_FIG = Path("figures")
DATA_FILE = Path("data/evaluation/raw_evaluations.jsonl")

PJPD_ROLES = [
    "analista_estructural",
    "usuario_empatico",
    "receptor_cultural",
    "moderador_etico",
]
ROL_LABELS = {
    "juez_unico": "Juez único",
    "analista_estructural": "AE",
    "usuario_empatico": "UE",
    "receptor_cultural": "RC",
    "moderador_etico": "ME",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_evaluations() -> pd.DataFrame:
    rows = []
    with open(DATA_FILE, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("valid", True):
                continue
            scores = r.get("scores") or {}
            rows.append({
                "joke_id": r.get("joke_id"),
                "role": r.get("evaluator_role"),
                "is_self": r.get("is_self_evaluation"),
                "score_gracia": scores.get("gracia"),
            })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame, roles: list[str],
              modalidad: str = "solo_cruzados") -> pd.DataFrame:
    sub = df[df["role"].isin(roles)].copy()
    if modalidad == "solo_cruzados":
        sub = sub[sub["is_self"] != True]
    sub = sub.dropna(subset=["score_gracia"])
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby("joke_id")["score_gracia"].mean().reset_index()


def correlate(df_human: pd.DataFrame, df_agg: pd.DataFrame) -> float | None:
    if df_agg.empty:
        return None
    m = df_human.merge(df_agg, on="joke_id", how="inner").dropna()
    if len(m) < 10:
        return None
    rho, _ = stats.spearmanr(m["elo_mean"], m["score_gracia"])
    return float(rho)


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Filtra puntos de la frontera de Pareto (max rho, min llamadas)."""
    sorted_pts = sorted(points, key=lambda p: (p["n_llamadas"], -p["rho"]))
    frontier = []
    best_rho = -np.inf
    for p in sorted_pts:
        if p["rho"] > best_rho:
            frontier.append(p)
            best_rho = p["rho"]
    return frontier


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)
    print("Cargando evaluaciones...")
    df = load_evaluations()
    print(f"  n evaluaciones validas: {len(df)}\n")

    df_human = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df_human = df_human[["chiste_id", "elo_mean"]].rename(
        columns={"chiste_id": "joke_id"}
    ).dropna()

    # Generar todas las configuraciones
    all_roles = ["juez_unico"] + PJPD_ROLES
    configs = []
    for k in range(1, len(all_roles) + 1):
        for combo in combinations(all_roles, k):
            roles = list(combo)
            df_agg = aggregate(df, roles)
            rho = correlate(df_human, df_agg)
            if rho is None:
                continue
            # Numero de llamadas por chiste (en modalidad ensemble de 3 modelos)
            n_llamadas = len(roles)
            configs.append({
                "roles": roles,
                "labels": [ROL_LABELS[r] for r in roles],
                "n_llamadas": n_llamadas,
                "n_perfiles_pjpd": sum(1 for r in roles if r in PJPD_ROLES),
                "incluye_juez": "juez_unico" in roles,
                "rho": round(rho, 4),
                "id": "+".join([ROL_LABELS[r] for r in roles]),
            })

    df_c = pd.DataFrame(configs)
    print(f"  Configuraciones evaluadas: {len(df_c)}")

    # Frontera de Pareto
    frontier = pareto_frontier(configs)
    df_f = pd.DataFrame(frontier)
    print(f"  Configuraciones en la frontera de Pareto: {len(df_f)}")
    print()
    print("FRONTERA DE PARETO:")
    for f in frontier:
        marca = " ⭐" if f["n_llamadas"] in (1, 2) and f["rho"] > 0.30 else ""
        print(f"  n_llamadas={f['n_llamadas']} rho={f['rho']:.4f} → "
              f"{f['id']}{marca}")
    print()

    # ─── Figura ───
    fig, ax = plt.subplots(figsize=(11, 6.5))

    # Colorear segun tipo de configuracion
    colors_map = {
        ("juez_solo",): "#9CA3AF",
        ("pjpd_solo_1",): "#5B9BD5",
        ("pjpd_solo_n",): "#1F4E79",
        ("juez_pjpd",): "#D97757",
    }

    def categorize(c):
        roles = c["roles"]
        if roles == ["juez_unico"]:
            return "Juez único"
        if c["incluye_juez"] and c["n_perfiles_pjpd"] >= 1:
            return "Juez + perfiles PJPD"
        if not c["incluye_juez"] and c["n_perfiles_pjpd"] == 1:
            return "1 perfil PJPD individual"
        return "Combinación PJPD (sin juez)"

    cat_colors = {
        "Juez único": "#9CA3AF",
        "1 perfil PJPD individual": "#5B9BD5",
        "Combinación PJPD (sin juez)": "#1F4E79",
        "Juez + perfiles PJPD": "#D97757",
    }

    df_c["categoria"] = df_c.apply(categorize, axis=1)

    # Dibujar todos los puntos
    for cat, color in cat_colors.items():
        sub = df_c[df_c["categoria"] == cat]
        if sub.empty:
            continue
        ax.scatter(sub["n_llamadas"], sub["rho"], s=70, c=color,
                   edgecolor="black", linewidth=0.5, alpha=0.85,
                   label=cat, zorder=3)

    # Frontera de Pareto (linea conectando los puntos)
    df_f_sorted = df_f.sort_values("n_llamadas")
    ax.plot(df_f_sorted["n_llamadas"], df_f_sorted["rho"],
            "k--", linewidth=1.5, alpha=0.6, label="Frontera de Pareto",
            zorder=2)
    ax.fill_between(df_f_sorted["n_llamadas"], 0, df_f_sorted["rho"],
                    alpha=0.04, color="black")

    # Anotar puntos clave: frontera de Pareto + esquema completo
    for f in frontier:
        ax.annotate(
            f["id"],
            xy=(f["n_llamadas"], f["rho"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="lightyellow",
                      edgecolor="black", linewidth=0.5, alpha=0.9),
        )

    # Resaltar punto del esquema completo (juez + 4 perfiles)
    full = df_c[df_c["n_llamadas"] == 5]
    if not full.empty:
        ax.scatter(full["n_llamadas"], full["rho"],
                   s=200, facecolors="none", edgecolor="red", linewidth=2,
                   zorder=4, label="Esquema completo del experimento")
        for _, r in full.iterrows():
            ax.annotate(
                "Esquema completo\n(juez + 4 perfiles)",
                xy=(r["n_llamadas"], r["rho"]),
                xytext=(-90, -25), textcoords="offset points",
                fontsize=8, fontstyle="italic", color="red",
                arrowprops=dict(arrowstyle="->", color="red", lw=0.8),
            )

    # Resaltar el punto "panel completo PJPD"
    pjpd_full = df_c[(df_c["n_llamadas"] == 4) & (~df_c["incluye_juez"])]
    if not pjpd_full.empty:
        ax.scatter(pjpd_full["n_llamadas"], pjpd_full["rho"],
                   s=200, facecolors="none", edgecolor="darkblue", linewidth=2,
                   zorder=4)
        for _, r in pjpd_full.iterrows():
            ax.annotate(
                "Panel PJPD\n(4 perfiles, sin juez)",
                xy=(r["n_llamadas"], r["rho"]),
                xytext=(15, -25), textcoords="offset points",
                fontsize=8, fontstyle="italic", color="darkblue",
                arrowprops=dict(arrowstyle="->", color="darkblue", lw=0.8),
            )

    # Linea horizontal del juez unico
    juez_solo = df_c[(df_c["n_llamadas"] == 1) & (df_c["incluye_juez"])]
    if not juez_solo.empty:
        rho_juez = juez_solo["rho"].iloc[0]
        ax.axhline(rho_juez, color="#9CA3AF", linestyle=":", linewidth=1.2,
                   alpha=0.6, label=f"ρ del juez único solo ({rho_juez:.3f})")

    ax.set_xlabel("Número de llamadas API por chiste (en ensemble de 3 modelos)",
                  fontsize=11)
    ax.set_ylabel("Correlación Spearman con Elo humano (gracia)", fontsize=11)
    ax.set_title("Frontera de Pareto: coste-beneficio de las configuraciones del marco",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, alpha=0.2)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

    # Anotacion explicativa
    fig.text(0.02, 0.02,
             "La frontera de Pareto (línea discontinua) marca las configuraciones "
             "no dominadas: ninguna otra ofrece mejor ρ a igual o menor coste. "
             "El esquema completo del experimento (5 llamadas) NO está en la frontera.",
             fontsize=8, style="italic", color="dimgray", wrap=True)

    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_18_pareto_costo_beneficio.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")

    # Guardar datos
    out_json = OUTPUT_DIR / "chapter4_pareto_configs.json"
    out_json.write_text(
        json.dumps({
            "configs": [{"id": c["id"], "n_llamadas": c["n_llamadas"],
                        "rho": c["rho"], "incluye_juez": c["incluye_juez"]}
                       for c in configs],
            "frontier": [{"id": f["id"], "n_llamadas": f["n_llamadas"],
                         "rho": f["rho"]} for f in frontier],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {out_json}")


if __name__ == "__main__":
    main()
