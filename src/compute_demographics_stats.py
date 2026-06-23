"""Calcula estadisticas descriptivas del perfil sociodemografico de los evaluadores.

Produce:
  - chapter4_demographics.json con todas las metricas
  - figures/fig_4_12_perfiles_demograficos.pdf (panel multi-grafico)
  - figures/fig_4_13_tiempos_evaluacion.pdf (distribucion de tiempos)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUTPUT_DIR = Path("data/analysis")
OUTPUT_FIG = Path("figures")

# Umbrales (alineados con quality_report_strict)
TH_RAPIDAS = 0.10
TH_EMPATES = 0.45
TH_DOMINANTE = 0.75
TH_MEDIANA_MS = 30000
TH_FEEDBACK_LEN = 10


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


def evaluar_calidad(s: dict) -> str:
    completo = s["completada_en"] is not None
    target_alcanzado = (s["pares_unicos"] or 0) >= (s["target_pairs"] or 50)
    n_estados = s["n_estados"] or 0
    feedback = (s["feedback"] or "").strip()
    feedback_ok = len(feedback) >= TH_FEEDBACK_LEN
    no_speed = (s["frac_rapidas"] or 0) <= TH_RAPIDAS
    empates_ok = (s["frac_empates"] or 0) <= TH_EMPATES
    no_unico = (s["frac_dominante"] or 0) <= TH_DOMINANTE
    mediana_ok = (s["tiempo_mediano"] or 0) >= TH_MEDIANA_MS
    sin_dups = (s["total_resp"] or 0) == (s["pares_unicos"] or 0)
    pais_ok = s["country_mismatch"] is not True

    flags = [completo, target_alcanzado, n_estados >= 3, feedback_ok,
             no_speed, empates_ok, no_unico, mediana_ok, sin_dups, pais_ok]
    n_ok = sum(1 for f in flags if f)

    if not completo:
        return "ABANDON"
    if (s["frac_empates"] or 0) >= 0.85 and (s["tiempo_mediano"] or 0) < 20000:
        return "REJECT"
    if n_ok == 10:
        return "GOLD"
    if n_ok == 9:
        return "SILVER"
    if n_ok >= 7:
        if not no_speed or not empates_ok or not no_unico:
            return "FLAG"
        return "BRONZE"
    if n_ok >= 5:
        return "FLAG"
    return "REJECT"


async def cargar_datos(db_url: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga sesiones aceptables (GOLD+SILVER+BRONZE) y sus respuestas."""
    import asyncpg
    conn = await asyncpg.connect(db_url, statement_cache_size=0)
    try:
        # Sesiones completas con metricas de calidad
        rows = await conn.fetch(
            """
            SELECT s.id, s.creada_en, s.completada_en,
                   s.edad, s.pais, s.genero, s.tipo_humor,
                   s.profesion, s.escolaridad, s.dialect_zone,
                   s.entry_source, s.es_excedente, s.target_pairs,
                   s.feedback, s.country_mismatch,
                   COUNT(r.*) AS total_resp,
                   COUNT(DISTINCT (LEAST(r.chiste_a_id, r.chiste_b_id),
                                   GREATEST(r.chiste_a_id, r.chiste_b_id))) AS pares_unicos,
                   COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY r.tiempo_ms), 0)::INT
                     AS tiempo_mediano,
                   COALESCE(AVG(r.tiempo_ms), 0)::INT AS tiempo_medio,
                   COALESCE(MIN(r.tiempo_ms), 0)::INT AS tiempo_min,
                   COALESCE(MAX(r.tiempo_ms), 0)::INT AS tiempo_max,
                   COALESCE(SUM((r.tiempo_ms < 2000)::int)::float / NULLIF(COUNT(r.*), 0), 0)
                     AS frac_rapidas,
                   COALESCE(SUM((r.voto = '=')::int)::float / NULLIF(COUNT(r.*), 0), 0)
                     AS frac_empates,
                   COALESCE(GREATEST(SUM((r.voto = 'A')::int),
                                     SUM((r.voto = 'B')::int))::float
                            / NULLIF(COUNT(r.*), 0), 0) AS frac_dominante,
                   (SELECT COUNT(*) FROM sesion_estado_emocional ee
                    WHERE ee.sesion_id = s.id) AS n_estados,
                   EXTRACT(EPOCH FROM (s.completada_en - s.creada_en))::INT
                     AS duracion_seg
            FROM sesion s
            LEFT JOIN respuesta r ON r.sesion_id = s.id
            GROUP BY s.id
            ORDER BY s.creada_en
            """
        )
        sesiones = []
        for r in rows:
            d = dict(r)
            d["nivel"] = evaluar_calidad(d)
            sesiones.append(d)
        df_ses = pd.DataFrame(sesiones)

        # Filtrar a GOLD+SILVER+BRONZE (los utilizables)
        df_ok = df_ses[df_ses["nivel"].isin(["GOLD", "SILVER", "BRONZE"])].copy()
        sids = list(df_ok["id"])

        # Cargar todas las respuestas (para distribuciones de tiempos)
        responses = await conn.fetch(
            """
            SELECT sesion_id, tiempo_ms, voto
            FROM respuesta
            WHERE sesion_id = ANY($1::uuid[])
            """,
            sids,
        )
        df_resp = pd.DataFrame([dict(r) for r in responses])

        return df_ok, df_resp
    finally:
        await conn.close()


def _normalizar_edad(edad: str | None) -> str:
    """Normaliza diferentes formatos de edad a las 5 categorias estandar."""
    if not edad:
        return "Sin dato"
    e = str(edad).strip()
    # Mapear separadores raros (en-dash, em-dash, hyphen)
    e = e.replace("–", "-").replace("—", "-")
    # Categorias estandar del formulario
    if "18" in e and "24" in e:
        return "18-24"
    if "25" in e and "34" in e:
        return "25-34"
    if "35" in e and "44" in e:
        return "35-44"
    if "45" in e and "54" in e:
        return "45-54"
    if "55" in e or "+" in e:
        return "55+"
    return e[:15]


def calcular_estadisticas(df_ses: pd.DataFrame, df_resp: pd.DataFrame) -> dict:
    n = len(df_ses)
    out: dict = {"n_sesiones_utilizables": n}

    # Distribucion por nivel
    out["niveles"] = df_ses["nivel"].value_counts().to_dict()

    # Distribucion por entry_source
    out["entry_source"] = df_ses["entry_source"].value_counts().to_dict()

    # Periodo de recoleccion
    out["periodo"] = {
        "inicio": str(df_ses["creada_en"].min()),
        "fin": str(df_ses["completada_en"].max()) if df_ses["completada_en"].notna().any() else None,
    }

    # Demografia
    out["genero"] = df_ses["genero"].value_counts().to_dict()
    df_ses["edad_norm"] = df_ses["edad"].apply(_normalizar_edad)
    out["edad"] = df_ses["edad_norm"].value_counts().to_dict()
    out["pais"] = df_ses["pais"].value_counts().to_dict()
    out["dialect_zone"] = df_ses["dialect_zone"].value_counts().to_dict()
    out["tipo_humor"] = df_ses["tipo_humor"].value_counts().to_dict()
    out["profesion"] = df_ses["profesion"].value_counts().to_dict()
    out["escolaridad"] = df_ses["escolaridad"].value_counts().to_dict()

    # Tiempos
    out["tiempos"] = {
        "duracion_total_segs": {
            "mean": float(df_ses["duracion_seg"].mean()),
            "median": float(df_ses["duracion_seg"].median()),
            "std": float(df_ses["duracion_seg"].std()),
            "min": float(df_ses["duracion_seg"].min()),
            "max": float(df_ses["duracion_seg"].max()),
        },
        "tiempo_medio_por_respuesta_ms": {
            "mean": float(df_ses["tiempo_medio"].mean()),
            "median": float(df_ses["tiempo_medio"].median()),
            "std": float(df_ses["tiempo_medio"].std()),
        },
        "tiempo_mediano_por_respuesta_ms": {
            "mean": float(df_ses["tiempo_mediano"].mean()),
            "median": float(df_ses["tiempo_mediano"].median()),
        },
    }

    # Respuestas: tiempo por respuesta agregado sobre TODAS las respuestas
    if not df_resp.empty:
        t = df_resp["tiempo_ms"].astype(float)
        out["tiempo_por_respuesta_global"] = {
            "n": int(len(t)),
            "mean_ms": float(t.mean()),
            "median_ms": float(t.median()),
            "p25_ms": float(t.quantile(0.25)),
            "p75_ms": float(t.quantile(0.75)),
            "p10_ms": float(t.quantile(0.10)),
            "p90_ms": float(t.quantile(0.90)),
            "min_ms": float(t.min()),
            "max_ms": float(t.max()),
        }

    return out


# ─────────────────────────────────────────────────────────────────
# FIGURA: panel 2x3 con distribuciones demograficas
# ─────────────────────────────────────────────────────────────────
def fig_perfiles_demograficos(df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df = df.copy()
    df["edad_norm"] = df["edad"].apply(_normalizar_edad)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    # Orden zona dialectal
    zone_order = ["peninsular", "mexico_ca", "andina", "rioplatense", "caribena"]
    zone_labels = {"peninsular": "Peninsular", "mexico_ca": "México-CA",
                   "andina": "Andina", "rioplatense": "Rioplatense",
                   "caribena": "Caribeña"}

    palette = sns.color_palette("Set2", 8)

    # 1. Zona dialectal
    ax = axes[0, 0]
    zone_counts = df["dialect_zone"].value_counts().reindex(zone_order, fill_value=0)
    zone_counts.index = [zone_labels[z] for z in zone_counts.index]
    bars = ax.bar(zone_counts.index, zone_counts.values,
                  color=palette[:len(zone_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Distribución por zona dialectal", fontweight="bold")
    ax.set_ylabel("Número de evaluadores")
    ax.tick_params(axis="x", rotation=30)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    # Cuota nominal 6/zona
    ax.axhline(6, color="gray", linestyle="--", linewidth=0.8, alpha=0.7,
               label="Cuota nominal (6)")
    ax.legend(loc="upper right", fontsize=8)
    for b, v in zip(bars, zone_counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, str(int(v)),
                ha="center", fontsize=8, fontweight="bold")

    # 2. Edad
    ax = axes[0, 1]
    edad_order = ["18-24", "25-34", "35-44", "45-54", "55+"]
    edad_counts = df["edad_norm"].value_counts().reindex(edad_order, fill_value=0)
    bars = ax.bar(edad_counts.index, edad_counts.values,
                  color=palette[:len(edad_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Distribución por edad", fontweight="bold")
    ax.set_ylabel("Número de evaluadores")
    for b, v in zip(bars, edad_counts.values):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, str(int(v)),
                    ha="center", fontsize=8, fontweight="bold")

    # 3. Género
    ax = axes[0, 2]
    g_counts = df["genero"].value_counts()
    bars = ax.bar(g_counts.index, g_counts.values,
                  color=palette[:len(g_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Distribución por género", fontweight="bold")
    ax.set_ylabel("Número de evaluadores")
    ax.tick_params(axis="x", rotation=20)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    for b, v in zip(bars, g_counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, str(int(v)),
                ha="center", fontsize=8, fontweight="bold")

    # 4. Escolaridad
    ax = axes[1, 0]
    esc_counts = df["escolaridad"].value_counts()
    # Truncar etiquetas largas
    esc_labels = [s[:25] + "…" if len(s) > 27 else s for s in esc_counts.index]
    bars = ax.barh(esc_labels, esc_counts.values,
                   color=palette[:len(esc_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Distribución por escolaridad", fontweight="bold")
    ax.set_xlabel("Número de evaluadores")
    ax.invert_yaxis()
    for b, v in zip(bars, esc_counts.values):
        ax.text(v + 0.1, b.get_y() + b.get_height() / 2, str(int(v)),
                va="center", fontsize=8, fontweight="bold")

    # 5. Profesion
    ax = axes[1, 1]
    prof_counts = df["profesion"].value_counts().head(8)
    prof_labels = [s[:25] + "…" if len(s) > 27 else s for s in prof_counts.index]
    bars = ax.barh(prof_labels, prof_counts.values,
                   color=palette[:len(prof_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Distribución por profesión (top 8)", fontweight="bold")
    ax.set_xlabel("Número de evaluadores")
    ax.invert_yaxis()
    for b, v in zip(bars, prof_counts.values):
        ax.text(v + 0.1, b.get_y() + b.get_height() / 2, str(int(v)),
                va="center", fontsize=8, fontweight="bold")

    # 6. Tipo de humor preferido
    ax = axes[1, 2]
    th_counts = df["tipo_humor"].value_counts().head(8)
    th_labels = [s[:25] + "…" if len(s) > 27 else s for s in th_counts.index]
    bars = ax.barh(th_labels, th_counts.values,
                   color=palette[:len(th_counts)], edgecolor="black", linewidth=0.5)
    ax.set_title("Tipo de humor preferido (autoreportado)", fontweight="bold")
    ax.set_xlabel("Número de evaluadores")
    ax.invert_yaxis()
    for b, v in zip(bars, th_counts.values):
        ax.text(v + 0.1, b.get_y() + b.get_height() / 2, str(int(v)),
                va="center", fontsize=8, fontweight="bold")

    plt.suptitle(f"Perfil sociodemográfico del panel de evaluación humana (n = {len(df)})",
                 fontsize=12, fontweight="bold", y=1.00)
    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_12_perfiles_demograficos.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


# ─────────────────────────────────────────────────────────────────
# FIGURA: distribucion de tiempos
# ─────────────────────────────────────────────────────────────────
def fig_tiempos(df_ses: pd.DataFrame, df_resp: pd.DataFrame) -> None:
    if df_resp.empty:
        return

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: histograma de tiempo por respuesta (segundos)
    ax = axes[0]
    t_s = df_resp["tiempo_ms"].astype(float) / 1000
    t_clip = t_s[t_s <= 300]  # cap a 5 min para visualizacion
    ax.hist(t_clip, bins=60, color="#5B9BD5", edgecolor="black", linewidth=0.4,
            alpha=0.85)
    median = float(t_s.median())
    mean = float(t_s.mean())
    ax.axvline(median, color="green", linestyle="--", linewidth=1.4,
               label=f"Mediana = {median:.1f} s")
    ax.axvline(mean, color="red", linestyle=":", linewidth=1.4,
               label=f"Media = {mean:.1f} s")
    ax.set_xlabel("Tiempo por respuesta (segundos)")
    ax.set_ylabel("Número de respuestas")
    ax.set_title("Distribución del tiempo dedicado a cada par",
                 fontweight="bold")
    ax.set_xlim(0, 300)
    n_excluidos = int((t_s > 300).sum())
    if n_excluidos:
        ax.text(0.98, 0.95, f"({n_excluidos} respuestas > 5 min no mostradas)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                style="italic", color="dimgray")
    ax.legend(loc="upper right")

    # Panel B: distribucion de duracion total de sesion
    ax = axes[1]
    dur_min = df_ses["duracion_seg"].astype(float) / 60
    ax.hist(dur_min, bins=20, color="#9C7AC8", edgecolor="black", linewidth=0.4,
            alpha=0.85)
    median_dur = float(dur_min.median())
    mean_dur = float(dur_min.mean())
    ax.axvline(median_dur, color="green", linestyle="--", linewidth=1.4,
               label=f"Mediana = {median_dur:.1f} min")
    ax.axvline(mean_dur, color="red", linestyle=":", linewidth=1.4,
               label=f"Media = {mean_dur:.1f} min")
    ax.set_xlabel("Duración total de sesión (minutos)")
    ax.set_ylabel("Número de evaluadores")
    ax.set_title("Distribución de la duración total por sesión",
                 fontweight="bold")
    ax.legend(loc="upper right")

    plt.suptitle("Tiempos de evaluación: por respuesta individual y por sesión completa",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUTPUT_FIG / "fig_4_13_tiempos_evaluacion.pdf"
    plt.savefig(out)
    plt.close()
    print(f"[OK] {out}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    db_url = get_database_url()
    OUTPUT_FIG.mkdir(parents=True, exist_ok=True)

    print("Cargando datos de la BD...")
    df_ses, df_resp = asyncio.run(cargar_datos(db_url))
    print(f"  Sesiones utilizables (GOLD/SILVER/BRONZE): {len(df_ses)}")
    print(f"  Respuestas totales: {len(df_resp)}")

    print("\nCalculando estadisticas...")
    stats_obj = calcular_estadisticas(df_ses, df_resp)
    out_json = OUTPUT_DIR / "chapter4_demographics.json"
    out_json.write_text(json.dumps(stats_obj, indent=2, ensure_ascii=False,
                                    default=str), encoding="utf-8")
    print(f"  [OK] {out_json}")

    print("\nGenerando figuras...")
    fig_perfiles_demograficos(df_ses)
    fig_tiempos(df_ses, df_resp)

    # Resumen impreso
    print()
    print("=" * 80)
    print("RESUMEN DEMOGRAFICO")
    print("=" * 80)
    print(f"  n sesiones utilizables: {stats_obj['n_sesiones_utilizables']}")
    print(f"  Niveles: {stats_obj['niveles']}")
    print(f"  Entry source: {stats_obj['entry_source']}")
    print()
    print(f"  Genero: {stats_obj['genero']}")
    print(f"  Edad: {stats_obj['edad']}")
    print(f"  Zona dialectal: {stats_obj['dialect_zone']}")
    print()
    print(f"  Duracion media sesion: {stats_obj['tiempos']['duracion_total_segs']['mean']/60:.1f} min")
    print(f"  Duracion mediana sesion: {stats_obj['tiempos']['duracion_total_segs']['median']/60:.1f} min")
    print(f"  Tiempo medio por respuesta (global): "
          f"{stats_obj['tiempo_por_respuesta_global']['median_ms']/1000:.1f} s mediana, "
          f"{stats_obj['tiempo_por_respuesta_global']['mean_ms']/1000:.1f} s media")


if __name__ == "__main__":
    main()
