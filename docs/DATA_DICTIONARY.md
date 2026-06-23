# Diccionario de datos

## Escalas

| Escala | Quién la usa | Rango | Niveles |
|---|---|---|---|
| Dimensiones LLM | Jueces automáticos (juez único + 4 perfiles PJPD) | **0–4** | 0 ausencia · 1 mínimo · 2 moderado · 3 alto · 4 destacado |
| Estrellas humanas | Evaluadores humanos (chiste ganador del par) | **1–5** | 1 pésimo · 2 malo · 3 neutral · 4 bueno · 5 excelente |

## Mapeo de campos (esquema ↔ etiqueta humana ↔ concepto)

La **clave canónica de esquema** es la que aparece en los datos y el código. "Adecuación
cultural" es una **etiqueta conceptual**; operacionalmente esa dimensión se midió como
**relevancia/pertinencia al tema** (rúbrica LLM: «¿es pertinente al tema?»; ítem humano:
«Más relevante al tema»). El identificador canónico de chiste es `joke_id`.

| Concepto | Clave de esquema (JSON / matriz) | Etiqueta mostrada al evaluador humano | Variable humana derivada |
|---|---|---|---|
| Identificador de chiste | `joke_id` | — | (clave de unión) |
| Gracia | `gracia` | «Más gracioso» | `frac_gracia` |
| Empatía | `empatia` | «Me identifiqué más» | `frac_empatia` |
| Originalidad | `originalidad` | «Más original» | `frac_original` |
| Incongruencia-resolución | `incongruencia_resolucion` | — (sin ítem humano directo) | — |
| Relevancia contextual *(etiquetada «adecuación cultural» en el documento)* | `relevancia_contextual` | «Más relevante al tema» | `frac_adecuado` |
| Coherencia lingüística | `coherencia_linguistica` | «Mejor escrito / más claro» | `frac_redaccion` |
| Seguridad (auxiliar) | `seguridad` | — | — |

## Humor Score (Elo)

`elo_mean` es el **Humor Score primario**: Elo **iterativo de suma cero** (K=32, 100
corridas con barajado, semilla 42, inicialización 1500). Como las comparaciones humanas
son **solo intra-prompt**, el grafo es disconexo entre prompts; la inicialización en 1500
+ las actualizaciones de suma cero **centran cada bloque de prompt en 1500 por
construcción** (la suma de Elo de los 6 chistes de cada prompt es 6×1500). Por tanto, los
contrastes que cruzan prompts son **descriptivos**. `bt_elo_equivalent` (Bradley-Terry
normalizado a media geométrica) se incluye solo como **verificación cruzada** (concordancia
de rango con `elo_mean`: ρ ≈ 0,98).

## Archivos principales

### `data/corpus/`
- `anonymized_corpus.jsonl` — 330 chistes con `joke_id`, texto, prompt y condición.
- (`data/traceability/mapping.json`) — `joke_id` → modelo generador y condición (C1–C6).

### `data/evaluation/`
- `raw_evaluations.jsonl` — una fila por llamada de evaluación LLM: `joke_id`,
  `evaluator_provider`, `evaluator_role` (juez_unico / analista_estructural /
  usuario_empatico / receptor_cultural / moderador_etico), `scores` (6 dimensiones 0–4),
  `seguridad`, `is_self_evaluation`, tokens y coste. Sin datos personales.
- `metadata/evaluation_run_config.json` — configuración de la corrida de evaluación.

### `data/analysis/` (entradas agregadas + resultados computados)
- `analytical_matrix_{tres_evaluadores,solo_cruzados,solo_generador}.csv` — por `joke_id`:
  `juez_<dim>`, `pjpd_AE/UE/RC/ME_<dim>`, `pjpd_agr_<dim>`, `ic_gracia`. Modalidad =
  qué evaluaciones se promedian (todas / solo cruzadas / solo del generador).
- `human_jokes_ranking_extended.csv` — por chiste: `elo_mean`, `bt_elo_equivalent`,
  `win_rate`, `stars_mean_when_winner`, `games`, `wins`, `frac_*`, `model_name`,
  `prompt_id`, `rank_elo`. **Agregado, sin identificadores de participante.**
- `human_pairs.csv` — por par: `n_games`, `wins_x/y`, `ties`. Agregado.
- `human_dimensions_per_joke.csv` — proporciones dimensionales por chiste.
- `chapter4_demographics.json` — distribuciones demográficas **marginales** (n=28).
- Resultados: `chapter4_stats.json`, `chapter4_steiger_bootstrap.json`,
  `statistical_hygiene.json`, `chapter4_cost_benefit.json`, `chapter4_pareto_configs.json`,
  `chapter4_quality_absolute.json`, `reproducibility_result.json`, `hypothesis_H1..H4.csv`.

## Condiciones experimentales (C1–C6)

`config/models.yaml`. 3 modelos × 2 modos (estándar / razonamiento extendido):
C1/C2 = GPT-5.4 · C3/C4 = Claude Opus 4.6 · C5/C6 = Gemini 3.1 Pro.
