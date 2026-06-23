# Tratamiento de datos y ética

## Participantes humanos

La referencia humana se recogió de **28 sesiones** de evaluación mediante (a) la
plataforma **Prolific** (con remuneración) y (b) un canal de invitación directa. Cada
sesión consistió en comparaciones pareadas de chistes con puntuación de estrellas y
selección de dimensiones, precedidas de consentimiento informado.

## Qué se publica y qué no

**Se publica (agregado, no identificable):**
- Rankings por chiste (`elo_mean`, `win_rate`, estrellas medias) — nivel chiste.
- Comparaciones por par (`human_pairs.csv`) — nivel par.
- Proporciones dimensionales por chiste.
- Distribuciones demográficas **marginales** (género, edad por tramos, país, zona
  dialectal, profesión, escolaridad) sobre n=28.

**No se publica:**
- Respuestas individuales de los participantes.
- Identificadores de participante (p. ej. Prolific PID), marcas temporales por persona,
  direcciones IP ni cualquier dato que permita reidentificación.
- Cruces demográficos finos que pudieran individualizar (solo se publican marginales).

Las respuestas crudas de participantes residen en una base de datos privada y **no se
incluyen** en este repositorio.

## Justificación

La no publicación de datos crudos de participantes responde a la protección de datos
personales (RGPD) y a los términos de uso de Prolific. Los artefactos publicados son
suficientes para reproducir todos los análisis estadísticos del estudio (ver
`REPRODUCIBILITY.md`), sin exponer información personal.

## Contenido generado por IA

El corpus son chistes **generados por modelos de IA**; no contiene datos personales. Las
evaluaciones LLM (`raw_evaluations.jsonl`) son salidas de modelos, sin datos personales.

## Contacto

Para solicitudes legítimas relacionadas con los datos, contactar al autor a través de la
institución donde se depositó el Trabajo de Fin de Máster.
