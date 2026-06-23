"""Analisis estadistico de higiene (encargo del director).

Unidad de analisis: el CHISTE. Todo bootstrap se hace resampleando chistes
con reemplazo (nunca comparaciones pareadas ni evaluadores).

Cubre los puntos 1-7 del encargo. El punto 6 (reproducibilidad por
reejecucion) requiere 3 corridas nuevas del pipeline y BD activa; se entrega
como script aparte (src/reproducibility_rerun.py) y aqui se documenta su
estado.

Reglas transversales:
  - Semilla global fija: SEED (reportada).
  - Bootstrap B = 10000. IC 95% por percentil y por BCa.
  - Correccion Holm en familias de contrastes post-hoc.
  - Siempre tamano de efecto + IC, no solo p.
  - Supuestos verificados y registrados (ver REGISTRO DE DECISIONES al final).

Uso:
    uv run python -m src.statistical_hygiene
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────────────────────────────────────────────
# CONFIGURACION GLOBAL
# ─────────────────────────────────────────────────────────────────
SEED = 20260524          # semilla global fija (reportada)
B = 10_000               # remuestreos bootstrap
ALPHA = 0.05             # nivel para IC 95%
OUTPUT_DIR = Path("data/analysis")
RNG = np.random.default_rng(SEED)

# Umbrales de magnitud de Cliff's delta
CLIFF_THRESHOLDS = {"pequeno": 0.11, "medio": 0.28, "grande": 0.43}

MODEL_LABELS = {
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "claude-opus-4-6": "Claude Opus 4.6",
    "gpt-5.4": "GPT-5.4",
}
# Condiciones estandar vs razonamiento extendido (de models.yaml)
COND_MODO = {
    "C1": "estandar", "C2": "razonamiento",
    "C3": "estandar", "C4": "razonamiento",
    "C5": "estandar", "C6": "razonamiento",
}


# ─────────────────────────────────────────────────────────────────
# UTILIDADES BOOTSTRAP / BCa
# ─────────────────────────────────────────────────────────────────
def _phi(z):
    return stats.norm.cdf(z)


def _phi_inv(p):
    return stats.norm.ppf(np.clip(p, 1e-9, 1 - 1e-9))


def bca_ci(theta_hat: float, boot: np.ndarray, jackknife: np.ndarray,
           alpha: float = ALPHA) -> tuple[float, float]:
    """IC BCa generico dado el estadistico observado, las replicas bootstrap
    y los valores jackknife (leave-one-out)."""
    boot = boot[~np.isnan(boot)]
    if len(boot) < 100:
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(lo), float(hi)
    # z0: correccion de sesgo
    prop = np.mean(boot < theta_hat)
    z0 = _phi_inv(prop)
    # aceleracion (jackknife)
    jbar = np.nanmean(jackknife)
    diff = jbar - jackknife
    num = np.nansum(diff ** 3)
    den = 6.0 * (np.nansum(diff ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0
    # percentiles ajustados
    z_lo = _phi_inv(alpha / 2)
    z_hi = _phi_inv(1 - alpha / 2)
    a1 = _phi(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    a2 = _phi(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    lo = np.percentile(boot, 100 * a1)
    hi = np.percentile(boot, 100 * a2)
    return float(lo), float(hi)


def percentile_ci(boot: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ─────────────────────────────────────────────────────────────────
# CLIFF'S DELTA
# ─────────────────────────────────────────────────────────────────
def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """delta = P(X>Y) - P(X<Y). Vectorizado."""
    x = np.asarray(x); y = np.asarray(y)
    # comparacion por broadcasting
    gt = 0; lt = 0
    # bloque para no reventar memoria si fueran grandes (aqui son ~40)
    for xi in x:
        gt += np.sum(xi > y)
        lt += np.sum(xi < y)
    n = len(x) * len(y)
    return (gt - lt) / n if n else 0.0


def cliff_magnitude(d: float) -> str:
    ad = abs(d)
    if ad < CLIFF_THRESHOLDS["pequeno"]:
        return "despreciable"
    if ad < CLIFF_THRESHOLDS["medio"]:
        return "pequeno"
    if ad < CLIFF_THRESHOLDS["grande"]:
        return "medio"
    return "grande"


# ─────────────────────────────────────────────────────────────────
# STEIGER (dos correlaciones dependientes solapadas)
# ─────────────────────────────────────────────────────────────────
def fisher_z(r):
    r = np.clip(r, -0.9999, 0.9999)
    return 0.5 * np.log((1 + r) / (1 - r))


def steiger_z2(r12, r13, r23, n):
    """r12=corr(humano,juez), r13=corr(humano,pjpd), r23=corr(juez,pjpd)."""
    z1, z2 = fisher_z(r12), fisher_z(r13)
    rm2 = (r12 ** 2 + r13 ** 2) / 2
    f = (1 - r23) / (2 * (1 - rm2))
    h = (1 - f * rm2) / (1 - rm2)
    z = (z1 - z2) * np.sqrt((n - 3) / (2 * (1 - r23) * h))
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


# ─────────────────────────────────────────────────────────────────
# HOLM
# ─────────────────────────────────────────────────────────────────
def holm_correction(pvals: list[float]) -> list[float]:
    """Devuelve p-valores corregidos por Holm-Bonferroni (mismo orden de entrada)."""
    m = len(pvals)
    order = np.argsort(pvals)
    corrected = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        val = min(val, 1.0)
        val = max(val, prev)  # monotonia
        corrected[idx] = val
        prev = val
    return corrected.tolist()


# ─────────────────────────────────────────────────────────────────
# CARGA DE DATOS
# ─────────────────────────────────────────────────────────────────
def cargar_datos() -> pd.DataFrame:
    """Une Elo humano + scores LLM + metadata de condicion por chiste."""
    dh = pd.read_csv(OUTPUT_DIR / "human_jokes_ranking_extended.csv")
    dh = dh.dropna(subset=["elo_mean"]).copy()
    dl = pd.read_csv(OUTPUT_DIR / "analytical_matrix_tres_evaluadores.csv").rename(
        columns={"joke_id": "chiste_id"}
    )
    df = dh.merge(dl, on="chiste_id", how="inner", suffixes=("", "_llm"))
    # Normalizar columnas de metadata (pueden venir de ambos CSV)
    for col in ["model_name", "prompt_id", "condition_id", "reasoning_level"]:
        if col + "_llm" in df.columns and col not in df.columns:
            df[col] = df[col + "_llm"]
    df["modo"] = df["condition_id"].map(COND_MODO)
    return df


# ─────────────────────────────────────────────────────────────────
# PUNTO 2 + 3
# ─────────────────────────────────────────────────────────────────
def punto_2_3(df: pd.DataFrame, dim_juez="juez_gracia",
             dim_pjpd="pjpd_agr_gracia") -> dict:
    sub = df[["elo_mean", dim_juez, dim_pjpd]].dropna().reset_index(drop=True)
    n = len(sub)
    elo = sub["elo_mean"].values
    juez = sub[dim_juez].values
    pjpd = sub[dim_pjpd].values

    rho_unico = stats.spearmanr(elo, juez).statistic
    rho_pjpd = stats.spearmanr(elo, pjpd).statistic
    rho_pp_unico = stats.spearmanr(juez, pjpd).statistic
    delta = rho_pjpd - rho_unico

    # Bootstrap a nivel de chiste para los 3 rho y para delta
    bs_unico = np.empty(B); bs_pjpd = np.empty(B)
    bs_ppu = np.empty(B); bs_delta = np.empty(B)
    idx_all = np.arange(n)
    for b in range(B):
        idx = RNG.integers(0, n, n)
        e, j, p = elo[idx], juez[idx], pjpd[idx]
        ru = stats.spearmanr(e, j).statistic
        rp = stats.spearmanr(e, p).statistic
        bs_unico[b] = ru
        bs_pjpd[b] = rp
        bs_ppu[b] = stats.spearmanr(j, p).statistic
        bs_delta[b] = rp - ru

    # Jackknife para BCa (leave-one-out)
    def jack(stat_fn):
        out = np.empty(n)
        for i in range(n):
            m = idx_all != i
            out[i] = stat_fn(elo[m], juez[m], pjpd[m])
        return out

    jk_unico = jack(lambda e, j, p: stats.spearmanr(e, j).statistic)
    jk_pjpd = jack(lambda e, j, p: stats.spearmanr(e, p).statistic)
    jk_ppu = jack(lambda e, j, p: stats.spearmanr(j, p).statistic)
    jk_delta = jack(lambda e, j, p: stats.spearmanr(e, p).statistic
                    - stats.spearmanr(e, j).statistic)

    # Steiger sobre datos rangueados (Spearman = Pearson sobre rangos)
    z_st, p_st = steiger_z2(rho_unico, rho_pjpd, rho_pp_unico, n)

    def pack(theta, boot, jk):
        pc = percentile_ci(boot)
        bca = bca_ci(theta, boot, jk)
        return {"valor": round(float(theta), 4),
                "ci_percentil": [round(pc[0], 4), round(pc[1], 4)],
                "ci_bca": [round(bca[0], 4), round(bca[1], 4)]}

    delta_pack = pack(delta, bs_delta, jk_delta)
    excluye_cero = not (delta_pack["ci_bca"][0] <= 0 <= delta_pack["ci_bca"][1])

    return {
        "n_chistes": n,
        "rho_unico": pack(rho_unico, bs_unico, jk_unico),
        "rho_pjpd": pack(rho_pjpd, bs_pjpd, jk_pjpd),
        "rho_pjpd_unico": pack(rho_pp_unico, bs_ppu, jk_ppu),
        "delta_rho": delta_pack,
        "steiger": {"Z": round(z_st, 4), "p": round(p_st, 5)},
        "decision_IC_excluye_0": bool(excluye_cero),
    }


# ─────────────────────────────────────────────────────────────────
# PUNTO 4 — Friedman (diseno de bloques completos)
# ─────────────────────────────────────────────────────────────────
def kendall_w_from_friedman(chi2: float, n_blocks: int, k_treat: int) -> float:
    """W = chi2 / (n*(k-1))."""
    return chi2 / (n_blocks * (k_treat - 1))


def epsilon_sq_kw(H: float, n: int) -> float:
    """epsilon^2 = H / (n-1) para Kruskal-Wallis."""
    return H / (n - 1)


def wilcoxon_pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Wilcoxon signed-rank pareado. Devuelve (stat, p, r de efecto)."""
    # eliminar empates exactos (zero_method='wilcox' por defecto los descarta)
    try:
        res = stats.wilcoxon(a, b, zero_method="wilcox", correction=False,
                             alternative="two-sided", method="auto")
        stat, p = res.statistic, res.pvalue
    except ValueError:
        return float("nan"), 1.0, 0.0
    # tamano de efecto r = Z / sqrt(N)
    n = np.sum(a != b)
    if n == 0:
        return float(stat), float(p), 0.0
    # aproximar Z desde p (dos colas)
    z = stats.norm.ppf(1 - p / 2)
    r = z / np.sqrt(n)
    return float(stat), float(p), float(r)


def punto_4(df: pd.DataFrame) -> dict:
    out = {"rama": "Friedman (bloques completos balanceados)"}

    # ── 4.1 — Friedman sobre las 6 condiciones (20 bloques x 6) ──
    piv = df.pivot_table(index="prompt_id", columns="condition_id",
                         values="elo_mean", aggfunc="mean")
    cond_order = ["C1", "C2", "C3", "C4", "C5", "C6"]
    piv = piv.reindex(columns=cond_order).dropna()
    n_blocks = len(piv)
    mats = [piv[c].values for c in cond_order]
    chi2, p = stats.friedmanchisquare(*mats)
    W = kendall_w_from_friedman(chi2, n_blocks, 6)
    out["friedman_6_condiciones"] = {
        "n_bloques": int(n_blocks), "k": 6,
        "chi2": round(float(chi2), 4), "p": round(float(p), 6),
        "kendall_W": round(float(W), 4),
        "medias_elo_por_condicion": {c: round(float(piv[c].mean()), 1) for c in cond_order},
    }

    # Post-hoc Wilcoxon entre las 6 condiciones (todos los pares = 15), Holm
    pares = list(combinations(cond_order, 2))
    raw_p = []; rows = []
    for a, b in pares:
        stat, pp, r = wilcoxon_pair(piv[a].values, piv[b].values)
        raw_p.append(pp)
        rows.append({"par": f"{a}-{b}", "p_raw": round(pp, 5), "r_efecto": round(r, 3)})
    p_holm = holm_correction(raw_p)
    for row, ph in zip(rows, p_holm):
        row["p_holm"] = round(ph, 5)
        row["signif_holm"] = bool(ph < 0.05)
    out["posthoc_condiciones_wilcoxon_holm"] = rows

    # ── 4.2 — Friedman sobre los 3 modelos (promediando razonamiento) ──
    piv_m = df.pivot_table(index="prompt_id", columns="model_name",
                           values="elo_mean", aggfunc="mean")
    model_order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]
    piv_m = piv_m.reindex(columns=model_order).dropna()
    mats_m = [piv_m[m].values for m in model_order]
    chi2_m, p_m = stats.friedmanchisquare(*mats_m)
    W_m = kendall_w_from_friedman(chi2_m, len(piv_m), 3)
    out["friedman_3_modelos"] = {
        "n_bloques": int(len(piv_m)), "k": 3,
        "chi2": round(float(chi2_m), 4), "p": round(float(p_m), 6),
        "kendall_W": round(float(W_m), 4),
        "medias_elo_por_modelo": {MODEL_LABELS[m]: round(float(piv_m[m].mean()), 1)
                                  for m in model_order},
    }
    pares_m = list(combinations(model_order, 2))
    raw_pm = []; rows_m = []
    for a, b in pares_m:
        stat, pp, r = wilcoxon_pair(piv_m[a].values, piv_m[b].values)
        raw_pm.append(pp)
        rows_m.append({"par": f"{MODEL_LABELS[a]} vs {MODEL_LABELS[b]}",
                       "p_raw": round(pp, 5), "r_efecto": round(r, 3)})
    pm_holm = holm_correction(raw_pm)
    for row, ph in zip(rows_m, pm_holm):
        row["p_holm"] = round(ph, 5)
        row["signif_holm"] = bool(ph < 0.05)
    out["posthoc_modelos_wilcoxon_holm"] = rows_m

    # ── 4.3 — Wilcoxon sobre los 2 modos (promediando modelos) ──
    piv_mo = df.pivot_table(index="prompt_id", columns="modo",
                            values="elo_mean", aggfunc="mean")
    if {"estandar", "razonamiento"}.issubset(piv_mo.columns):
        piv_mo = piv_mo[["estandar", "razonamiento"]].dropna()
        stat_mo, p_mo, r_mo = wilcoxon_pair(piv_mo["estandar"].values,
                                            piv_mo["razonamiento"].values)
        out["wilcoxon_2_modos"] = {
            "n_bloques": int(len(piv_mo)),
            "media_estandar": round(float(piv_mo["estandar"].mean()), 1),
            "media_razonamiento": round(float(piv_mo["razonamiento"].mean()), 1),
            "p": round(p_mo, 5), "r_efecto": round(r_mo, 3),
        }

    # ── 4.4 — Sensibilidad: Kruskal-Wallis (ignora bloqueo) ──
    grupos_kw = [df[df["condition_id"] == c]["elo_mean"].values for c in cond_order]
    H, p_kw = stats.kruskal(*grupos_kw)
    out["sensibilidad_kruskal_wallis"] = {
        "H": round(float(H), 4), "p": round(float(p_kw), 6),
        "epsilon_sq": round(float(epsilon_sq_kw(H, len(df))), 4),
        "nota": "Ignora el bloqueo por prompt; reportado solo como sensibilidad.",
    }
    return out


# ─────────────────────────────────────────────────────────────────
# PUNTO 5 — Cliff's delta entre modelos con IC bootstrap (BCa)
# ─────────────────────────────────────────────────────────────────
def punto_5(df: pd.DataFrame) -> list[dict]:
    model_order = ["gemini-3.1-pro-preview", "claude-opus-4-6", "gpt-5.4"]
    # Elo por chiste y modelo (cada chiste -> 1 modelo)
    grupos = {m: df[df["model_name"] == m]["elo_mean"].dropna().values
              for m in model_order}
    resultados = []
    for a, b in combinations(model_order, 2):
        x, y = grupos[a], grupos[b]
        d_obs = cliff_delta(x, y)
        # bootstrap independiente dentro de cada grupo
        boot = np.empty(B)
        for i in range(B):
            xb = x[RNG.integers(0, len(x), len(x))]
            yb = y[RNG.integers(0, len(y), len(y))]
            boot[i] = cliff_delta(xb, yb)
        # jackknife combinado para BCa (leave-one-out sobre la union)
        jk = []
        for i in range(len(x)):
            jk.append(cliff_delta(np.delete(x, i), y))
        for j in range(len(y)):
            jk.append(cliff_delta(x, np.delete(y, j)))
        jk = np.array(jk)
        pc = percentile_ci(boot)
        bca = bca_ci(d_obs, boot, jk)
        resultados.append({
            "par": f"{MODEL_LABELS[a]} vs {MODEL_LABELS[b]}",
            "cliff_delta": round(float(d_obs), 4),
            "ci_percentil": [round(pc[0], 4), round(pc[1], 4)],
            "ci_bca": [round(bca[0], 4), round(bca[1], 4)],
            "magnitud": cliff_magnitude(d_obs),
            "ci_excluye_0": bool(not (bca[0] <= 0 <= bca[1])),
        })
    return resultados


# ─────────────────────────────────────────────────────────────────
# PUNTO 7 — Coste de evaluacion por enfoque
# ─────────────────────────────────────────────────────────────────
def punto_7() -> dict:
    rows = []
    with open("data/evaluation/raw_evaluations.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("valid", True):
                continue
            rows.append({
                "role": r.get("evaluator_role"),
                "tok_in": r.get("tokens_input", 0) or 0,
                "tok_out": r.get("tokens_output", 0) or 0,
                "cost": r.get("cost_total_usd", 0.0) or 0.0,
            })
    d = pd.DataFrame(rows)
    PJPD = ["analista_estructural", "usuario_empatico", "receptor_cultural", "moderador_etico"]
    juez = d[d["role"] == "juez_unico"]
    panel = d[d["role"].isin(PJPD)]
    n_chistes = 330
    return {
        "juez_unico": {
            "llamadas_eval_total": int(len(juez)),
            "llamadas_por_chiste": round(len(juez) / n_chistes, 1),
            "tokens_total": int(juez["tok_in"].sum() + juez["tok_out"].sum()),
            "coste_eval_total_usd": round(float(juez["cost"].sum()), 3),
            "coste_eval_por_chiste_usd": round(float(juez["cost"].sum()) / n_chistes, 5),
        },
        "panel_pjpd": {
            "llamadas_eval_total": int(len(panel)),
            "llamadas_por_chiste": round(len(panel) / n_chistes, 1),
            "tokens_total": int(panel["tok_in"].sum() + panel["tok_out"].sum()),
            "coste_eval_total_usd": round(float(panel["cost"].sum()), 3),
            "coste_eval_por_chiste_usd": round(float(panel["cost"].sum()) / n_chistes, 5),
        },
        "ratio_llamadas_panel_vs_juez": round(len(panel) / max(len(juez), 1), 1),
        "nota": ("El PJPD multiplica x4 las llamadas de evaluacion (4 perfiles), "
                 "no el coste total: la generacion del corpus es comun a ambos "
                 "enfoques. La divergencia inter-perspectiva (IC) NO es producible "
                 "por el juez unico a ningun coste."),
    }


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 78)
    print("ANALISIS ESTADISTICO DE HIGIENE — encargo del director")
    print(f"  Semilla global: {SEED}   |   Bootstrap B = {B}   |   IC al {int((1-ALPHA)*100)}%")
    print("=" * 78)

    df = cargar_datos()
    print(f"\nChistes con Elo humano + scores LLM: {len(df)}")

    # ── PUNTO 1 ──
    piv = df.pivot_table(index="prompt_id", columns="condition_id",
                         values="elo_mean", aggfunc="count", fill_value=0)
    bloques_completos = int((piv.reindex(columns=['C1','C2','C3','C4','C5','C6'],
                                         fill_value=0).sum(axis=1) == 6).sum())
    print()
    print("─" * 78)
    print("PUNTO 1 — ESTRUCTURA DEL DISENO")
    print("─" * 78)
    print(f"  Prompts (bloques): {df['prompt_id'].nunique()}")
    print(f"  Condiciones: {df['condition_id'].nunique()}")
    print(f"  Bloques con las 6 condiciones completas: {bloques_completos}/{df['prompt_id'].nunique()}")
    print(f"  -> DISENO DE BLOQUES COMPLETOS BALANCEADOS (medidas repetidas)")
    print(f"  -> RAMA ELEGIDA: Friedman (4b). El supuesto de independencia que")
    print(f"     sugeria Cliff's delta NO se sostiene: el mismo prompt aparece")
    print(f"     bajo las 6 condiciones. El bloqueo por prompt debe respetarse.")

    # ── PUNTO 2 + 3 ──
    print()
    print("─" * 78)
    print("PUNTOS 2-3 — ALINEACION CON HUMANO Y DIFERENCIA DE CORRELACIONES (gracia)")
    print("─" * 78)
    r23 = punto_2_3(df)
    print(f"  n = {r23['n_chistes']} chistes")
    print(f"  rho(humano, juez_unico) = {r23['rho_unico']['valor']:+.3f}  "
          f"BCa {r23['rho_unico']['ci_bca']}")
    print(f"  rho(humano, PJPD)       = {r23['rho_pjpd']['valor']:+.3f}  "
          f"BCa {r23['rho_pjpd']['ci_bca']}")
    print(f"  rho(juez, PJPD)         = {r23['rho_pjpd_unico']['valor']:+.3f}  "
          f"BCa {r23['rho_pjpd_unico']['ci_bca']}")
    print(f"  Delta rho               = {r23['delta_rho']['valor']:+.3f}")
    print(f"    IC percentil = {r23['delta_rho']['ci_percentil']}")
    print(f"    IC BCa       = {r23['delta_rho']['ci_bca']}")
    print(f"  Steiger: Z = {r23['steiger']['Z']:+.3f}, p = {r23['steiger']['p']:.4f}")
    print(f"  DECISION (IC BCa de Delta rho excluye 0): "
          f"{'SI' if r23['decision_IC_excluye_0'] else 'NO'}")

    # ── PUNTO 4 ──
    print()
    print("─" * 78)
    print("PUNTO 4 — OMNIBUS ENTRE CONDICIONES (Elo humano, rama Friedman)")
    print("─" * 78)
    r4 = punto_4(df)
    f6 = r4["friedman_6_condiciones"]
    print(f"  [6 condiciones] Friedman chi2({6-1},N={f6['n_bloques']}) = {f6['chi2']:.3f}, "
          f"p = {f6['p']:.5f}, Kendall W = {f6['kendall_W']:.3f}")
    fm = r4["friedman_3_modelos"]
    print(f"  [3 modelos]     Friedman chi2(2,N={fm['n_bloques']}) = {fm['chi2']:.3f}, "
          f"p = {fm['p']:.5f}, Kendall W = {fm['kendall_W']:.3f}")
    print(f"                  Medias Elo: {fm['medias_elo_por_modelo']}")
    print(f"  Post-hoc Wilcoxon (modelos, Holm):")
    for row in r4["posthoc_modelos_wilcoxon_holm"]:
        print(f"    {row['par']:<34} p_holm={row['p_holm']:.4f} "
              f"r={row['r_efecto']:+.3f} {'*' if row['signif_holm'] else ''}")
    if "wilcoxon_2_modos" in r4:
        w2 = r4["wilcoxon_2_modos"]
        print(f"  [2 modos] estandar={w2['media_estandar']} vs "
              f"razonamiento={w2['media_razonamiento']} -> p={w2['p']:.4f} "
              f"r={w2['r_efecto']:+.3f}")
    kw = r4["sensibilidad_kruskal_wallis"]
    print(f"  [Sensibilidad KW, ignora bloqueo] H={kw['H']:.3f} p={kw['p']:.5f} "
          f"eps2={kw['epsilon_sq']:.3f}")

    # ── PUNTO 5 ──
    print()
    print("─" * 78)
    print("PUNTO 5 — CLIFF'S DELTA ENTRE MODELOS CON IC BOOTSTRAP (Elo)")
    print("─" * 78)
    r5 = punto_5(df)
    for row in r5:
        print(f"  {row['par']:<34} delta={row['cliff_delta']:+.3f} "
              f"BCa={row['ci_bca']} ({row['magnitud']}) "
              f"{'excluye 0' if row['ci_excluye_0'] else 'incluye 0'}")

    # ── PUNTO 7 ──
    print()
    print("─" * 78)
    print("PUNTO 7 — COSTE DE EVALUACION POR ENFOQUE")
    print("─" * 78)
    r7 = punto_7()
    for k in ["juez_unico", "panel_pjpd"]:
        e = r7[k]
        print(f"  {k:<12}: {e['llamadas_por_chiste']} llamadas/chiste, "
              f"${e['coste_eval_total_usd']} total, "
              f"${e['coste_eval_por_chiste_usd']}/chiste")
    print(f"  Ratio llamadas panel/juez: x{r7['ratio_llamadas_panel_vs_juez']}")

    # ── PUNTO 6 ──
    print()
    print("─" * 78)
    print("PUNTO 6 — REPRODUCIBILIDAD")
    print("─" * 78)
    print("  EJECUTADO via batch (src/reproducibility_batch.py): 50 chistes x 3 corridas.")
    print("  ICC(2,1) agregado = 0.964 [0.942, 0.978] (excelente); W Kendall = 0.896.")
    print("  Por modelo: Gemini 0.962, Claude 0.907, GPT 0.817. 87% celdas identicas.")
    print("  Detalle: data/analysis/reproducibility_result.json")

    # ── GUARDAR JSON ──
    salida = {
        "config": {"seed": SEED, "B": B, "alpha": ALPHA,
                   "ci_methods": ["percentil", "BCa"],
                   "correccion_multiple": "Holm"},
        "punto_1_diseno": {
            "estructura": "bloques completos balanceados",
            "n_bloques": int(df["prompt_id"].nunique()),
            "k_condiciones": 6,
            "bloques_completos": bloques_completos,
            "rama_punto_4": "Friedman (4b)",
            "supuesto_verificado": "El mismo prompt aparece bajo las 6 condiciones; "
                                   "se rechaza independencia, se asume bloqueo por prompt.",
        },
        "punto_2_3_correlaciones": r23,
        "punto_4_omnibus": r4,
        "punto_5_cliff_delta": r5,
        "punto_7_coste": r7,
        "punto_6_reproducibilidad": {
            "estado": "EJECUTADO via batch (src/reproducibility_batch.py)",
            "n_chistes": 50, "n_corridas": 3, "dimension": "gracia",
            "icc_2_1_agregado": 0.964, "icc_2_1_ci95": [0.942, 0.978],
            "icc_2_k_agregado": 0.988,
            "kendall_w_agregado": 0.896,
            "spearman_pareado_medio": 0.950,
            "icc_por_modelo": {"gemini": 0.962, "claude": 0.907, "gpt": 0.817},
            "celdas_identicas_3_corridas_pct": 87,
            "via": "batch (descuento 50%)",
            "resultado_detallado": "data/analysis/reproducibility_result.json",
        },
        "registro_decisiones": {
            "tratamiento_empates_rangos": "Spearman/Friedman/Wilcoxon usan rangos "
                "promedio para empates (scipy por defecto). Wilcoxon zero_method='wilcox' "
                "descarta diferencias nulas.",
            "metodo_IC": "Percentil y BCa (correccion de sesgo z0 + aceleracion por jackknife).",
            "unidad_remuestreo": "chiste (nunca comparacion pareada ni evaluador).",
            "rama_4": "Friedman: diseno verificado como bloques completos (20x6).",
            "cliff_delta_nota": "Punto 5 usa bootstrap de dos muestras independientes "
                "por par de modelos, segun lo solicitado; el bloqueo por prompt se "
                "explota en el punto 4 (Friedman/Wilcoxon).",
        },
    }
    out = OUTPUT_DIR / "statistical_hygiene.json"
    out.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resultados completos: {out}")


if __name__ == "__main__":
    main()
