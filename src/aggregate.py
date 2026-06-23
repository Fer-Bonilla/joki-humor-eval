"""Agregación de resultados y cálculo de la matriz analítica (Paso 4).

Tres modalidades (post-hoc sobre las mismas 4950 evaluaciones, NO requiere
llamadas adicionales):

  - ``tres_evaluadores`` : incluye las 3 evaluaciones por modelo (spec vigente).
  - ``solo_cruzados``    : excluye autoevaluaciones (is_self_evaluation=False).
                           Medida conservadora libre de autopreferencia.
  - ``solo_generador``   : solo autoevaluaciones (is_self_evaluation=True).
                           Aisla el sesgo de autopreferencia.

Calcula puntuaciones del juez unico, PJPD por perfil, PJPD agregado,
e Indice de Controversia (sobre gracia) para cada modalidad.

Uso:
    uv run python -m src.aggregate --evaluations data/evaluation/raw_evaluations.jsonl

Produce 3 CSVs:
    data/analysis/analytical_matrix_tres_evaluadores.csv
    data/analysis/analytical_matrix_solo_cruzados.csv
    data/analysis/analytical_matrix_solo_generador.csv
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.utils.audit import setup_logging
from src.utils.schemas import (
    EvaluationRecord,
    EVALUATION_DIMENSIONS,
    PJPD_ROLES,
)

OUTPUT_DIR = Path("data/analysis")
LOG_FILE = OUTPUT_DIR / "aggregation.log"

ALL_DIMENSIONS = EVALUATION_DIMENSIONS + ["seguridad"]

# Modalidades de agregacion (spec 3.6.2)
MODALIDADES: dict[str, Callable[[EvaluationRecord], bool]] = {
    "tres_evaluadores": lambda rec: True,
    "solo_cruzados": lambda rec: not rec.is_self_evaluation,
    "solo_generador": lambda rec: rec.is_self_evaluation,
}


def load_evaluations(path: str) -> list[EvaluationRecord]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(EvaluationRecord.from_json_line(line.strip()))
    return records


def get_score(record: EvaluationRecord, dim: str) -> float | None:
    """Extract score for a dimension from an evaluation record."""
    if dim == "seguridad":
        return record.seguridad
    if record.scores:
        return record.scores.get(dim)
    return None


def calcular_ic(scores_gracia_4_perfiles: list[float]) -> float:
    """Controversy Index: population variance / max variance (spec 7.3)."""
    if len(scores_gracia_4_perfiles) < 2:
        return 0.0
    varianza = np.var(scores_gracia_4_perfiles, ddof=0)
    var_max = 4.0  # (4-0)^2 / 4 con k=4 perfiles
    return float(varianza / var_max)


def build_matrix(
    records: list[EvaluationRecord],
    mapping: dict,
    logger,
    modalidad: str,
) -> pd.DataFrame:
    """Construye la matriz analitica para una modalidad (filtra records).

    Estructura (1 fila por chiste):
      - joke_id, condition_id, prompt_id, prompt_category, model_name, reasoning_level
      - juez_<dim>        : media de las evaluaciones del juez_unico (sobre
                            los proveedores que pasan el filtro de modalidad)
      - pjpd_{AE,UE,RC,ME}_<dim> : media por perfil PJPD
      - pjpd_agr_<dim>    : media de los 4 perfiles PJPD
      - ic_gracia         : indice de controversia sobre gracia PJPD
    """
    predicate = MODALIDADES[modalidad]
    filtered = [r for r in records if r.valid and predicate(r)]
    logger.info("Modalidad %s: %d records (de %d validos totales)",
                modalidad, len(filtered), sum(1 for r in records if r.valid))

    # Organizar: joke_id -> evaluator_provider -> role -> list[EvaluationRecord]
    organized: dict[str, dict[str, dict[str, list[EvaluationRecord]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for e in filtered:
        organized[e.joke_id][e.evaluator_provider][e.evaluator_role].append(e)

    rows = []
    joke_ids = sorted(organized.keys())
    profile_abbrev = {
        "analista_estructural": "AE",
        "usuario_empatico": "UE",
        "receptor_cultural": "RC",
        "moderador_etico": "ME",
    }

    for joke_id in joke_ids:
        row: dict[str, any] = {"joke_id": joke_id}

        # Metadata del chiste desde mapping
        info = mapping.get(joke_id, {})
        row["condition_id"] = info.get("condition_id", "")
        row["prompt_id"] = info.get("prompt_id", "")
        row["prompt_category"] = info.get("prompt_category", "")
        row["model_name"] = info.get("model_name", "")
        row["reasoning_level"] = info.get("reasoning_level", "")

        joke_data = organized[joke_id]

        # Juez unico (media sobre evaluadores que pasaron el filtro)
        for dim in ALL_DIMENSIONS:
            scores = []
            for provider_data in joke_data.values():
                for rec in provider_data.get("juez_unico", []):
                    s = get_score(rec, dim)
                    if s is not None:
                        scores.append(s)
            row[f"juez_{dim}"] = round(float(np.mean(scores)), 3) if scores else None

        # PJPD por perfil
        pjpd_dim_scores: dict[str, list[float]] = defaultdict(list)
        for role in PJPD_ROLES:
            abbr = profile_abbrev[role]
            for dim in ALL_DIMENSIONS:
                scores = []
                for provider_data in joke_data.values():
                    for rec in provider_data.get(role, []):
                        s = get_score(rec, dim)
                        if s is not None:
                            scores.append(s)
                col = f"pjpd_{abbr}_{dim}"
                mean_val = round(float(np.mean(scores)), 3) if scores else None
                row[col] = mean_val
                if mean_val is not None:
                    pjpd_dim_scores[dim].append(mean_val)

        # PJPD agregado
        for dim in ALL_DIMENSIONS:
            profile_means = pjpd_dim_scores.get(dim, [])
            row[f"pjpd_agr_{dim}"] = (
                round(float(np.mean(profile_means)), 3) if profile_means else None
            )

        # Indice de Controversia sobre gracia (solo PJPD)
        gracia_scores = []
        for role in PJPD_ROLES:
            scores = []
            for provider_data in joke_data.values():
                for rec in provider_data.get(role, []):
                    s = get_score(rec, "gracia")
                    if s is not None:
                        scores.append(s)
            if scores:
                gracia_scores.append(float(np.mean(scores)))

        row["ic_gracia"] = (
            round(calcular_ic(gracia_scores), 4) if len(gracia_scores) >= 2 else None
        )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Aggregate evaluation results (3 modalidades)")
    parser.add_argument("--evaluations", default="data/evaluation/raw_evaluations.jsonl")
    parser.add_argument("--mapping", default="data/traceability/mapping.json")
    args = parser.parse_args()

    logger = setup_logging(LOG_FILE, "aggregate")

    evals = load_evaluations(args.evaluations)
    valid_evals = [e for e in evals if e.valid]
    logger.info("Loaded %d evaluations (%d valid)", len(evals), len(valid_evals))

    # Diagnostico rapido de autoevaluaciones
    n_self = sum(1 for e in valid_evals if e.is_self_evaluation)
    logger.info("De los validos: %d autoevaluaciones, %d cruzadas",
                n_self, len(valid_evals) - n_self)

    with open(args.mapping, encoding="utf-8") as f:
        mapping = json.load(f)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Una matriz por modalidad
    for modalidad in MODALIDADES:
        df = build_matrix(evals, mapping, logger, modalidad)
        out_file = OUTPUT_DIR / f"analytical_matrix_{modalidad}.csv"
        # utf-8-sig: BOM para compatibilidad con Excel
        df.to_csv(out_file, index=False, encoding="utf-8-sig")
        logger.info(
            "[%s] matriz guardada: %s (%d chistes, %d columnas)",
            modalidad, out_file, len(df), len(df.columns),
        )

        if "juez_gracia" in df.columns and df["juez_gracia"].notna().any():
            logger.info("[%s] Mean gracia (juez): %.2f",
                        modalidad, df["juez_gracia"].mean())
        if "pjpd_agr_gracia" in df.columns and df["pjpd_agr_gracia"].notna().any():
            logger.info("[%s] Mean gracia (PJPD): %.2f",
                        modalidad, df["pjpd_agr_gracia"].mean())
        if "ic_gracia" in df.columns and df["ic_gracia"].notna().any():
            logger.info("[%s] Mean IC: %.3f", modalidad, df["ic_gracia"].mean())


if __name__ == "__main__":
    main()
