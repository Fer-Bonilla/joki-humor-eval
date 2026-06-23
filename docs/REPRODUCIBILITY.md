# Reproducibilidad

## Entorno

```bash
uv sync     # crea el entorno exacto desde pyproject.toml + uv.lock
```

Python 3.12. Sin dependencias de servicios externos para la parte reproducible.

## Frontera de reproducibilidad

El estudio tiene dos tramos:

| Tramo | Requiere | En este repo |
|---|---|---|
| **Aguas arriba** — generación del corpus (APIs LLM) y recolección humana (BD + app web) | Claves de API y base de datos Supabase | Se incluye el **código como procedencia**, pero **no es re-ejecutable** aquí. Sus **salidas** sí se incluyen (corpus, evaluaciones, datos humanos agregados). |
| **Aguas abajo** — análisis estadístico y figuras | Solo los datos incluidos | **Totalmente reproducible** con los comandos de abajo. |

Esto es deliberado: la generación cuesta dinero (APIs) y los datos crudos de
participantes no se publican por privacidad. La reproducción parte de los artefactos
ya exportados a `data/`.

## Script → salida (tramo reproducible)

| Comando | Lee | Produce |
|---|---|---|
| `uv run python -m src.compute_chapter4_stats` | `data/analysis/analytical_matrix_*.csv`, `human_jokes_ranking_extended.csv` | `chapter4_stats.json` (cuadrantes IC×Gracia, medianas, correlaciones) |
| `uv run python -m src.test_steiger_bootstrap` | matrices + Elo humano | `chapter4_steiger_bootstrap.json` (alineación PJPD vs juez; Steiger + BCa) |
| `uv run python -m src.statistical_hygiene` | matrices + Elo + `reproducibility_result.json` | `statistical_hygiene.json` (Friedman, Cliff's δ con IC BCa, ICC) |
| `uv run python -m src.analyze_hypotheses` | matrices + datos humanos | `hypothesis_H1..H4.csv`, `hypothesis_summary.txt` |
| `uv run python -m src.analyze_cost_benefit` | `raw_evaluations.jsonl` + Elo humano | `chapter4_cost_benefit.json`, `chapter4_pareto_configs.json` |
| `uv run python -m src.analyze_quality_absolute` | datos humanos | `chapter4_quality_absolute.json` + figs 4.15–4.17 |
| `uv run python -m src.plot_results` | `data/analysis/*` | `figures/fig_4_*.pdf` |
| `uv run python -m src.plot_heatmap_correlaciones` · `plot_pareto_costo_beneficio` · `plot_top_bottom_table` | `data/analysis/*` (+ raw evals) | figuras |

Parámetros fijados (semillas): bootstrap `B = 10 000`, semilla `20260524`; Elo
iterativo `K = 32`, 100 corridas, semilla `42`. Los resultados son deterministas.

## Procedencia (tramo NO re-ejecutable aquí)

| Script | Función | Por qué no corre aquí |
|---|---|---|
| `src/generate.py` | Genera el corpus con las 3 APIs | Requiere `OPENAI/ANTHROPIC/GOOGLE_API_KEY` |
| `src/evaluate.py` | Ejecuta las evaluaciones LLM (juez + 4 perfiles) | Requiere claves de API |
| `src/reproducibility_batch.py` / `reproducibility_rerun.py` | Reejecuta evaluación para el ICC | Requiere claves de API (salida incluida) |
| `src/aggregate_human.py` | Agrega respuestas humanas → Elo/win-rate/estrellas | Requiere la BD Supabase |
| `src/compute_demographics_stats.py` | Perfil demográfico | Requiere la BD Supabase |

Sus salidas ya están en `data/` (corpus, `raw_evaluations.jsonl`, `human_*.csv`,
`reproducibility_result.json`, `chapter4_demographics.json`), por lo que el análisis
completo se reproduce sin ellas.

## Verificación

Esta copia se validó ejecutando `compute_chapter4_stats`, `test_steiger_bootstrap`,
`analyze_hypotheses`, `analyze_cost_benefit`, `analyze_quality_absolute` y
`plot_results` en un entorno limpio: regeneran los resultados y las 21 figuras a
partir de los datos incluidos.
