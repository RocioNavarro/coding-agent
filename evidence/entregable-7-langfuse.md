# Entregable 7 · Trazas de análisis de PrintScript

La autora confirmó los dos Trace IDs en las capturas de Langfuse del **13/12/2026**. Las horas corresponden al inicio de cada ejecución.

## Primera ejecución · Memoria y recuperación RAG

| Campo | Valor observado |
|---|---|
| Trace ID | `b1c57564fb2104eb82ca84536307c594` |
| Inicio | 18:05:34 |
| Duración total | 33,42 s |
| Tokens mostrados | Aproximadamente 59 000 |
| Costo mostrado por Langfuse | USD 0,008 |

En `memory-search`, el panel mostró `result_count=5` y referencias a `previous_tasks` en `used_entries`. Las tres consultas documentadas en las capturas de `rag-retrieval` registraron los siguientes resultados.

| Consulta exacta | Cantidad de elementos en `used_chunks` |
|---|---:|
| `PrintScript lexer parser interpreter flow` | 3 |
| `Kotlin null safety` | 3 |
| `Kotlin sealed classes` | 3 |

Estos conteos describen la selección del recuperador por consulta. No se suman a las métricas del informe de las 18:36:01.

## Ejecución definitiva · Traza e informe

| Campo | Valor observado |
|---|---|
| Trace ID | `4be40a462d0d4aef13b46dc429bd6694` |
| Inicio | 18:36:01 |
| Raíz | `orchestrated-task` |
| Modelo y modo | GPT-6 Luna · `analysis` |
| Estado | `completed` en una iteración |
| Duración total | 39,05 s |
| Clasificación de la tarea | 3,85 s |
| Explorer | 19,87 s |
| Researcher | 0,07 s |
| Revisión del plan | 15,22 s |
| Escritura del resumen de memoria | `memory-summary-write` registrada |
| Tokens mostrados | Aproximadamente 41 000 |
| Costo mostrado por Langfuse | USD 0,005 |

La duración total incluye la espera de aprobación humana. Los 15,22 s de revisión del plan forman parte de la ejecución interactiva. La autora comprobó que la raíz `orchestrated-task` contiene el input original, el output final y las observaciones hijas. El informe vincula R1 y R2 en la sección 2 con sus identificadores `rag://` de la sección 14.

El costo y los tokens son lecturas del panel para esta traza. No se calcularon a partir de una tarifa supuesta. No se suman las duraciones de padres e hijos porque sus intervalos se superponen.

### Cómo leer la traza definitiva

1. La raíz conserva el pedido, el modo y el resultado. El árbol reúne la clasificación, Explorer, Researcher, las llamadas al modelo y la planificación bajo el mismo Trace ID.
2. Contrastá las citas del [informe de validación](validacion-final.md#del-resultado-de-búsqueda-a-la-cita) con el output de la raíz. R1 corresponde a la especificación de PrintScript y R2 a *Package definition and imports* de Kotlin.
3. Revisá el estado y el resultado en la raíz. El evento lógico `orchestrated-task-finished` actualiza esa observación en lugar de abrir una segunda traza. La CLI hace `flush()` al salir.

[Adaptador y ciclo de vida](../core/observability.py) · [Pruebas sin red](../tests/integration/test_langfuse_trace.py)

## Capturas para la entrega

La [traza principal](capturas/4be40a462d0d4aef13b46dc429bd6694/01-traza-principal.png) muestra el pedido, la raíz, las fases hasta la escritura de memoria y el comienzo del informe. Las vistas de las secciones 2 y 14 permiten seguir las citas en el output de esa misma ejecución.

### Ejecución definitiva · 18:36:01

| Captura | Qué se observa |
|---|---|
| [01 · Traza principal](capturas/4be40a462d0d4aef13b46dc429bd6694/01-traza-principal.png) | `orchestrated-task`, input y output, clasificación, agentes, planificación, revisión y persistencia del resumen. |
| [02 · Jerarquía](capturas/4be40a462d0d4aef13b46dc429bd6694/02-jerarquia.png) | Explorer y Researcher bajo la raíz, con sus ramas contraídas. |
| [03 · Informe, sección 2](capturas/4be40a462d0d4aef13b46dc429bd6694/03-informe-seccion-02.png) | R1 sobre procesamiento y R2 sobre paquetes e imports. |
| [04 · Informe, sección 14](capturas/4be40a462d0d4aef13b46dc429bd6694/04-informe-seccion-14.png) | Las dos referencias `rag://` completas y sus documentos. |

Los archivos 02 y 03 son idénticos. La misma vista muestra el árbol y el aporte documental. Las observaciones internas de Researcher que aparecen a continuación corresponden a la primera ejecución.

### Primera ejecución · 18:05:34

| Captura | Qué se observa |
|---|---|
| [05 · Memoria](capturas/b1c57564fb2104eb82ca84536307c594/05-memory-search.png) | Cinco resultados con referencias a tareas anteriores. |
| [06 · RAG de PrintScript](capturas/b1c57564fb2104eb82ca84536307c594/06-rag-printscript.png) | La consulta sobre lexer, parser e interpreter seleccionó tres fragmentos. |
| [07 · RAG de Kotlin, null safety](capturas/b1c57564fb2104eb82ca84536307c594/07-rag-kotlin-null-safety.png) | Tres fragmentos seleccionados, incluidos ejemplos del operador Elvis. |
| [08 · RAG de Kotlin, sealed classes](capturas/b1c57564fb2104eb82ca84536307c594/08-rag-kotlin-sealed-classes.png) | Tres fragmentos seleccionados, incluida la sección *API request-response handling*. |

### Calculadora · Verificación independiente

La [captura 09 de Git y pytest](capturas/calculadora/09-pytest.png) muestra la sustitución localizada en `calculator.py` y `1 passed in 0.01s`. Esta comprobación en terminal carece de Trace ID propio.

## Antecedente de julio

La referencia de julio de 2026 (`305dbfe787d6a2d92281f090ae027f88`) corresponde a la integración anterior. La indicación histórica de buscar el resultado en el input de otro evento quedó desactualizada. Para la entrega se utiliza la traza del 13 de diciembre.
