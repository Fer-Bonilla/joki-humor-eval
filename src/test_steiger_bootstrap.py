"""Test estadistico riguroso para la diferencia entre correlaciones dependientes.

Para cada dimension LLM, queremos contrastar:
    H0: rho(humano, juez_dim) = rho(humano, pjpd_dim)
    H1: rho(humano, pjpd_dim) > rho(humano, juez_dim)

Las dos correlaciones se calculan sobre la MISMA muestra de chistes y comparten
la variable "humano". Son correlaciones dependientes con superposicion (overlapping
dependent correlations). El test apropiado es:

  - Test Z de Steiger (1980): version analitica clasica.
  - Bootstrap: version no parametrica, mas robusta a no-normalidad de Spearman.

Reportamos ambos por triangulacion.

Output: chapter4_steiger_bootstrap.json + impresion tabular.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTPUT_DIR = Path("data/analysis")

DIM_LLM = [
    ("gracia", "Gracia"),
    ("empatia", "Empatía"),
    ("originalidad", "Originalidad"),
    ("incongruencia_resolucion", "Inc.-resolución"),
    ("relevancia_contextual", "Relevancia"),
    ("coherencia_linguistica", "Coherencia"),
    ("seguridad", "Seguridad"),
]


def fisher_z(r: float) -> float:
    """Transformacion Fisher z."""
    r = max(min(r, 0.9999), -0.9999)
    return 0.5 * np.log((1 + r) / (1 - r))


def steiger_z2(r12: float, r13: float, r23: float, n: int) -> tuple[float, float]:
    """Test Z2 de Steiger para correlaciones dependientes con overlapping.

    r12 = correlacion entre humano y juez_dim
    r13 = correlacion entre humano y pjpd_dim
    r23 = correlacion entre juez_dim y pjpd_dim

    Returns: (Z, p) — p de dos colas
    """
    z1 = fisher_z(r12)
    z2 = fisher_z(r13)
    rm2 = (r12**2 + r13**2) / 2
    f = (1 - r23) / (2 * (1 - rm2))
    h = (1 - f * rm2) / (1 - rm2)
    z = (z1 - z2) * np.sqrt((n - 3) / (2 * (1 - r23) * h))
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def bootstrap_delta_rho(x: np.ndarray, y_juez: np.ndarray, y_pjpd: np.ndarray,
                       n_boot: int = 10000, seed: int = 20260524) -> dict:
    """Bootstrap del Delta(rho) = rho(x, y_pjpd) - rho(x, y_juez).

    Reporta IC percentil, IC BCa (correccion de sesgo + aceleracion por jackknife)
    y p-valor bootstrap unilateral (H1: PJPD > juez).
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yj, yp = x[idx], y_juez[idx], y_pjpd[idx]
        deltas[b] = (stats.spearmanr(xb, yp).statistic
                     - stats.spearmanr(xb, yj).statistic)
    delta_obs = (stats.spearmanr(x, y_pjpd).statistic
                 - stats.spearmanr(x, y_juez).statistic)

    # Jackknife para BCa
    jk = np.empty(n)
    allidx = np.arange(n)
    for i in range(n):
        m = allidx != i
        jk[i] = (stats.spearmanr(x[m], y_pjpd[m]).statistic
                 - stats.spearmanr(x[m], y_juez[m]).statistic)
    # BCa
    z0 = stats.norm.ppf(np.clip(np.mean(deltas < delta_obs), 1e-9, 1 - 1e-9))
    jbar = jk.mean()
    num = np.sum((jbar - jk) ** 3)
    den = 6.0 * (np.sum((jbar - jk) ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0
    zlo, zhi = stats.norm.ppf(0.025), stats.norm.ppf(0.975)
    a1 = stats.norm.cdf(z0 + (z0 + zlo) / (1 - a * (z0 + zlo)))
    a2 = stats.norm.cdf(z0 + (z0 + zhi) / (1 - a * (z0 + zhi)))
    bca_lo, bca_hi = np.percentile(deltas, [100 * a1, 100 * a2])

    return {
        "delta_observed": float(delta_obs),
        "ci_95_low": float(np.percentile(deltas, 2.5)),
        "ci_95_high": float(np.percentile(deltas, 97.5)),
        "bca_low": float(bca_lo),
        "bca_high": float(bca_hi),
        "p_bootstrap_one_sided": float((deltas <= 0).mean()),
        "n_boot": int(n_boot),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Cargar datos
    print("Cargando datos...")
    df_h = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    df_llm = pd.read_csv(OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv").rename(
        columns={"joke_id": "chiste_id"}
    )
    df = df_h[["chiste_id", "elo_mean"]].merge(df_llm, on="chiste_id", how="inner")
    df = df.dropna(subset=["elo_mean"])
    print(f"  n = {len(df)} chistes\n")

    resultados = []
    print("=" * 110)
    print("TEST DE DIFERENCIA DE CORRELACIONES: rho(humano, PJPD) vs rho(humano, juez_unico)")
    print("=" * 110)
    print(f"{'Dim. LLM':<18} {'rho_juez':>9} {'rho_pjpd':>9} "
          f"{'Δρ':>7} {'Z Steiger':>11} {'p Steiger':>11} "
          f"{'CI 95% Δρ':>22} {'p boot':>9}")
    print("-" * 110)

    x = df["elo_mean"].values
    for dim, label in DIM_LLM:
        juez_col = f"juez_{dim}"
        pjpd_col = f"pjpd_agr_{dim}"
        if juez_col not in df.columns or pjpd_col not in df.columns:
            continue
        sub = df[["elo_mean", juez_col, pjpd_col]].dropna()
        if len(sub) < 10:
            continue

        x = sub["elo_mean"].values
        yj = sub[juez_col].values
        yp = sub[pjpd_col].values

        r_juez, _ = stats.spearmanr(x, yj)
        r_pjpd, _ = stats.spearmanr(x, yp)
        r_jpp, _ = stats.spearmanr(yj, yp)

        # Steiger
        z, p_st = steiger_z2(r_juez, r_pjpd, r_jpp, len(sub))

        # Bootstrap
        bs = bootstrap_delta_rho(x, yj, yp)

        delta = r_pjpd - r_juez
        ci_str = f"[{bs['ci_95_low']:+.3f}, {bs['ci_95_high']:+.3f}]"
        sig_steiger = "*" if p_st < 0.05 else " "
        sig_boot = "*" if bs["p_bootstrap_one_sided"] < 0.05 else " "
        print(f"{label:<18} {r_juez:>+9.3f} {r_pjpd:>+9.3f} {delta:>+7.3f} "
              f"{z:>+11.3f} {p_st:>10.4f}{sig_steiger} {ci_str:>22} "
              f"{bs['p_bootstrap_one_sided']:>8.4f}{sig_boot}")

        resultados.append({
            "dimension": dim,
            "label": label,
            "n": int(len(sub)),
            "rho_juez": round(float(r_juez), 4),
            "rho_pjpd": round(float(r_pjpd), 4),
            "delta": round(float(delta), 4),
            "rho_juez_pjpd": round(float(r_jpp), 4),
            "steiger_z": round(float(z), 4),
            "steiger_p": round(float(p_st), 6),
            "bootstrap": {
                "ci_95_low": round(bs["ci_95_low"], 4),
                "ci_95_high": round(bs["ci_95_high"], 4),
                "p_one_sided": round(bs["p_bootstrap_one_sided"], 4),
                "n_boot": bs["n_boot"],
            },
        })

    print()
    print("Significancia (Steiger y bootstrap): * = p < 0,05")
    print("Bootstrap p one-sided: fraccion de iteraciones donde Δρ ≤ 0 (H0: PJPD no mejora)")
    print()

    out = {
        "dimension_evaluada": "rho de Spearman entre Elo humano y dimension LLM",
        "modalidad_llm": "tres_evaluadores",
        "comparacion": "rho(humano, PJPD agregado) vs rho(humano, juez unico)",
        "test_steiger": "Z2 de Steiger (1980) para correlaciones dependientes con overlapping",
        "bootstrap": "5000 resamples con reemplazo sobre los chistes",
        "resultados": resultados,
    }
    p = OUTPUT_DIR / "chapter4_steiger_bootstrap.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {p}")


if __name__ == "__main__":
    main()
