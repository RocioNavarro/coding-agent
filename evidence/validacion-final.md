# Validación final del TP2

Las ejecuciones interactivas de diciembre se realizaron con GPT-6 Luna antes de la corrección de políticas por llamada. Los resultados siguientes resumen las comprobaciones de la autora. Los pedidos reproducibles y los comandos están en el [README](../README.md). Las pruebas automatizadas que se indican por separado usan respuestas deterministas.

## PrintScript en modo analysis

**Objetivo.** Reconstruir la arquitectura de un repositorio Kotlin con Gradle y distinguir lo observado en el código de lo documentado en la especificación y en Kotlin. [Preparación y ejecución](../README.md#caso-de-uso-printscript).

**Ejecución definitiva del 13/12/2026 a las 18:36:01** · Trace ID `4be40a462d0d4aef13b46dc429bd6694`.

MainAgent coordinó Explorer y Researcher en una iteración. La tarea terminó en `completed`. El informe de 14 secciones identificó nueve módulos, sus dependencias, puntos de entrada, comandos, riesgos e inferencias. No se modificó código ni se ejecutaron validaciones. Al comparar el estado de Git de PrintScript antes y después no se observaron cambios adicionales. La memoria y el índice locales pueden persistir fuera del estado visible de Git.

| Módulos identificados | Papel en la arquitectura |
|---|---|
| `common`, `token` | Tipos compartidos y representación de tokens |
| `lexer`, `parser`, `interpreter` | Análisis léxico, construcción del árbol sintáctico y evaluación |
| `formatter`, `linter` | Formato y análisis estático |
| `runner`, `cli` | Coordinación de etapas y entrada por línea de comandos |

### Del resultado de búsqueda a la cita

Hubo cinco consultas RAG. La métrica global de Researcher contó **12 fragmentos recibidos, 6 aceptados y 6 descartados**. El informe citó dos. Las seis entradas descartadas por la consolidación pueden incluir duplicados y recortes por límite. La cifra 12 no representa todos los candidatos del índice ni necesariamente 12 fragmentos distintos.

| Cita del informe | Documento y sección | Qué aporta |
|---|---|---|
| R1 | `printscript-language-spec` · Arquitectura de procesamiento · chunk 2 | La especificación indica que el análisis léxico precede al sintáctico. Permite contrastar la función de lexer y parser con la estructura observada. |
| R2 | [kotlin-basic-syntax](https://kotlinlang.org/docs/basic-syntax.html) · Package definition and imports · chunk 2 | Explica la declaración de paquetes y los imports de Kotlin. Las dependencias concretas entre módulos se comprueban en el proyecto. |

Identificadores completos registrados en el informe del índice utilizado:

```text
R1  rag://9d563217649615dfae7d920a8c8823e11b8647b6db24ed9e277326c3ce7c5391/2
R2  rag://052c1881b6d4776ba7ace9fa857de8e5780896b193709c2ed561220f4564146e/2
```

La autora verificó R1 y R2 tanto en la [sección 2](capturas/4be40a462d0d4aef13b46dc429bd6694/03-informe-seccion-02.png) (aporte documental) como en la [sección 14](capturas/4be40a462d0d4aef13b46dc429bd6694/04-informe-seccion-14.png) (localización de cada fragmento). La [traza definitiva](entregable-7-langfuse.md) registró el pedido y el informe final bajo la misma raíz, además de la escritura del resumen de memoria. Sus 39,05 s incluyen la espera de aprobación humana. El criterio de una cita por cada familia documental se cumplió. Otra indexación puede cambiar los identificadores o el orden.

### Memoria y segunda tarea de PrintScript

En la [primera ejecución](entregable-7-langfuse.md#primera-ejecución--memoria-y-recuperación-rag) del 13/12/2026 a las 18:05:34, Trace ID `b1c57564fb2104eb82ca84536307c594`, Langfuse registró [la búsqueda de memoria](capturas/b1c57564fb2104eb82ca84536307c594/05-memory-search.png) con `result_count=5` y referencias `used_entries` a `previous_tasks`. Se recuperaron entradas persistidas. Ese contador por sí solo no indica qué conclusiones cambiaron ni cuántos archivos se evitaron. El [escenario de memoria](../tests/integration/test_memory_scenario.py) compara dos instancias, comprueba la recarga y mide la reducción de lecturas.

Como segunda tarea sobre el mismo proyecto, el [análisis histórico de concurrencia](tarea-2-bug-encontrado-y-arreglado.md) registra el pedido, las fuentes y el resultado tras corregir el ciclo de herramientas. La evidencia consultada no permitió fundamentar un mecanismo concreto de multithreading en el intérprete. No encontrarlo en esas fuentes tampoco descarta su existencia en todo el proyecto. Esa ejecución es anterior a la validación final con Luna.

## Calculadora aislada en modo change

**Pedido reproducible**

> Corregí el bug de la calculadora en calculator.py y verificá sus tests.

[Preparación, ejecución y verificación independiente](../README.md#demostración-de-cambio-con-los-cinco-agentes).

En **dos ejecuciones reales** MainAgent completó el pedido en una iteración de planificación por ejecución. Explorer localizó el defecto. Researcher recuperó el contrato RAG de [la demo](../prepare_change_demo.py), que exige dividir preservando la firma. Implementer propuso el reemplazo localizado. Se aprobó el plan y se autorizaron por separado la escritura y el comando.

Cambio observado en `calculator.py`, resumido:

```diff
 def divide(a, b):
-    return a * b
+    return a / b
```

El caso `divide(10, 2)` devolvía 20 y debía devolver 5. Tester ejecutó `python -B -m pytest -q -p no:cacheprovider test_calculator.py`, procedente de `commands.test`. La validación terminó en `passed`, Reviewer decidió `approved` y MainAgent terminó en `completed`. La [comprobación independiente mediante Git y pytest](capturas/calculadora/09-pytest.png) confirmó el cambio y **1 passed**. El contrato y el test permanecieron protegidos. Esta demo se ejecutó fuera de PrintScript.

## Controles y recuperación

| Comprobación manual | Resultado y alcance |
|---|---|
| Rechazar la escritura | La escritura propuesta quedó denegada. |
| Autorizar la escritura y rechazar el comando | `blocked`, sin archivos modificados ni validaciones. Se detuvo el lote antes de aplicar la propuesta. |
| Solicitar una modificación en `analysis` | `blocked`, sin subagentes y con cero iteraciones. La clasificación del modelo no amplía el permiso de la sesión. |
| Evidencia insuficiente | Se verificó la recuperación. Si falta información de impacto, el orquestador puede solicitar otra exploración dirigida y vuelve a evaluar antes del preflight. |

El rechazo previo a la ejecución evita el efecto. Si una validación falla después de escribir, el sistema conserva el cambio y lo informa. No hay rollback automático.

## Verificación automatizada

Antes del ajuste de políticas, la autora registró **624 passed in 14.20s** y la primera auditoría local obtuvo **624 passed in 14.38s**. Tras el ajuste se ejecutaron 125 pruebas específicas en 11,85 s y `python -m pytest -q tests` obtuvo **632 passed in 14.24s**. La autora repitió el mismo comando en su terminal y confirmó **632 passed in 15.32s** y `git diff --check` sin errores. Las pruebas específicas están incluidas en el total. El cierre se verificó sin repetir llamadas a servicios externos.

- [Políticas por llamada](../tests/test_explorer_policy.py). Ocho casos nuevos cubren los cuatro permisos de lectura, rutas sensibles y protegidas, denegación y aprobación ausente con ejecutor inyectado, y consultas web con backend simulado.

- [Integración de cinco agentes](../tests/integration/test_advanced_cli.py). LLM guionado con RAG local, Git y pytest reales.
- [Autorizaciones](../tests/integration/test_change_authorization.py). Rechazos e invalidación de permisos antes de los efectos.
- [Citas de análisis](../tests/test_analysis_citations.py). Selección, trazabilidad y preservación de referencias con límites.
- [Progreso](../tests/integration/test_failed_command_scenario.py). Dos fallos simulados del mismo comando, detección de repetición y cierre en `max_iterations`.
- [Jerarquía de trazas](../tests/integration/test_langfuse_trace.py). SDK simulado. La [traza real](entregable-7-langfuse.md) se documenta por separado.
