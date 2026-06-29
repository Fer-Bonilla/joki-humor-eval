# Marco de evaluación automática del humor generado por IA mediante panel de jueces LLM con roles evaluativos diferenciados

Paquete de reproducibilidad del Trabajo de Fin de Máster (Máster Universitario en
Inteligencia Artificial). Contiene el corpus, las configuraciones experimentales,
las evaluaciones automáticas, los datos humanos agregados, el código de análisis y
todos los resultados y figuras del documento.

**Autor:** Oscar Fernando Bonilla Suárez

## Qué evalúa el estudio

Un marco para evaluar humor breve en español generado por IA mediante un **Panel de
Jueces con Perspectivas Diferenciadas (PJPD)** —cuatro perfiles evaluativos (Analista
Estructural, Usuario Empático, Receptor Cultural, Moderador Ético)— frente a un **juez
LLM único**, contrastados con una **referencia humana** (comparaciones pareadas →
ranking Elo / Bradley-Terry).

- **3 modelos de frontera** × **2 modos de generación** = **6 condiciones** (C1–C6):
  GPT-5.4, Claude Opus 4.6, Gemini 3.1 Pro.
- **Corpus:** 330 chistes (55 prompts × 6 condiciones).
- **Evaluación automática:** 5 roles (juez único + 4 perfiles PJPD) × 3 modelos
  evaluadores, escala 0–4 en 6 dimensiones + seguridad.
- **Referencia humana:** 28 sesiones, 300 pares, 120 chistes evaluados; escala 1–5.

## Estructura del repositorio

```
config/        Diseño experimental: prompts de generación, prompts de evaluadores, condiciones
data/
  corpus/        Corpus anonimizado (330 chistes) + mapping de trazabilidad
  evaluation/    Evaluaciones LLM crudas (raw_evaluations.jsonl) + metadatos de la corrida
  traceability/  mapping.json (joke_id → modelo/condición)
  analysis/      Matrices analíticas, datos humanos AGREGADOS y resultados computados
src/           Código de generación, evaluación y análisis estadístico
figures/       Figuras del documento (PDF)
docs/          REPRODUCIBILITY.md · DATA_DICTIONARY.md · ETHICS.md
```

## Reproducir los resultados

Requiere [uv](https://docs.astral.sh/uv/). Desde la raíz del repo:

```bash
uv sync                                   # entorno desde uv.lock
uv run python -m src.compute_chapter4_stats     # estadísticos del cap. 4 + cuadrantes IC
uv run python -m src.test_steiger_bootstrap     # alineación PJPD vs juez (Steiger + bootstrap BCa)
uv run python -m src.statistical_hygiene        # Friedman, Cliff's δ, ICC reproducibilidad
uv run python -m src.analyze_cost_benefit       # coste-beneficio / frontera de Pareto
uv run python -m src.analyze_quality_absolute   # calidad absoluta (estrellas)
uv run python -m src.plot_results               # figuras
```

Todo lo anterior se reproduce **a partir de los datos incluidos**, sin claves de API
ni base de datos. Ver `docs/REPRODUCIBILITY.md` para el detalle script→salida y la
**frontera de reproducibilidad** (los pasos de generación y de recolección humana se
incluyen como procedencia, pero requieren claves/BD y no son re-ejecutables aquí).

Alternativa con `pip` (entorno fijado equivalente):
`python3.12 -m venv .venv && pip install -r requirements.txt`

### Semillas y determinismo

Todos los análisis son **deterministas**: las semillas aleatorias están fijadas en el
código (y se imprimen/guardan en las salidas). Valores utilizados:

| Componente | Parámetro | Valor |
|---|---|---|
| Bootstrap (Steiger BCa, Cliff's δ, Δρ) | semilla · iteraciones | `20260524` · `B = 10 000` |
| Ranking Elo iterativo | semilla · K · corridas | `42` · `K = 32` · `100` |
| Reproducibilidad (submuestra de chistes) | semilla | `20260524` |
| Detección de idioma (validación del corpus) | semilla | `0` |

Las versiones de dependencias están fijadas en `requirements.txt` (pip) y `uv.lock` (uv),
con Python 3.12. Reejecutar los scripts reproduce exactamente los valores del documento.

## Datos de participantes y ética

Solo se publican **datos humanos agregados** (rankings por chiste, comparaciones por
par y distribuciones demográficas marginales). **No se publican respuestas individuales
ni identificadores de participantes** por privacidad (RGPD y términos de Prolific). Ver
`docs/ETHICS.md`.

## Licencia y cita

- **Código:** MIT (ver `LICENSE`).
- **Datos y figuras:** CC-BY-4.0.
- Cómo citar: ver `CITATION.cff`.
