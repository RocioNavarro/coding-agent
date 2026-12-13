# Auditoría del TP Final · Coding Agent Avanzado

**Corte del 13/12/2026.** Se contrastó la consigna original de cuatro páginas con el árbol de trabajo de `coding-agent-P2`, incluidos los cambios posteriores a `cbfbc09`. La revisión alcanza la copia local. Una clonación del último commit por sí sola no reproduce esta versión.

**Criterio.** CUMPLE indica que hay implementación o documentación y evidencia para el alcance pedido. CUMPLE PARCIALMENTE identifica una parte concreta sin cubrir. NO CUMPLE indica que falta el elemento exigido en los archivos revisados. Las [corridas de la autora](../evidence/validacion-final.md) se distinguen de los tests locales con modelos guionados.

## Entregables de la página 4

| N.º | Entregable | Estado | Dónde verificarlo |
|---|---|---|---|
| 1 | Código completo desde TP1 | CUMPLE | Ambas CLI están implementadas en la copia local. La suite incluye las regresiones por llamada. Para reproducirla hay que entregar también los archivos nuevos. |
| 2 | README de instalación, configuración y ejecución | CUMPLE | [Instalación](../README.md#instalación-del-proyecto), [variables](../README.md#variables-de-entorno) y [modos](../README.md#modos-de-ejecución-del-agente-avanzado). |
| 3 | Proyecto, objetivo y criterio de éxito | CUMPLE | [PrintScript](../README.md#caso-de-uso-printscript) para arquitectura y [calculadora](../README.md#demostración-de-cambio-con-los-cinco-agentes) para modificación controlada. |
| 4 | Arquitectura y estado compartido | CUMPLE | [Flujo, roles y estado](../README.md#flujo-completo-de-una-tarea-multiagente). |
| 5 | Base RAG documentada | CUMPLE | [Fuentes y procesamiento](../README.md#rag), [manifiesto](../rag.manifest.printscript.json) y [perfil](../profiles/printscript.yaml). |
| 6 | Dos tareas con resultado, fuentes e interpretación | CUMPLE | [Arquitectura y consulta sobre concurrencia en PrintScript](../evidence/validacion-final.md), esta última con [registro histórico](../evidence/tarea-2-bug-encontrado-y-arreglado.md). La calculadora suma un segundo proyecto con diff y validación. |
| 7 | Capturas de una traza completa | CUMPLE | La [raíz de las 18:36:01](../evidence/capturas/4be40a462d0d4aef13b46dc429bd6694/01-traza-principal.png) muestra el pedido, las fases y el resultado. [Capturas verificadas por Trace ID](../evidence/entregable-7-langfuse.md#capturas-para-la-entrega). Los archivos 02 y 03 muestran la misma vista. |
| 8 | Reflexión breve | CUMPLE | [Resultados, fallos, límites y mejoras](../evidence/reflexion-final.md). |

## Requisitos funcionales de las páginas 1 a 3

| Requisito | Estado | Implementación y comprobación |
|---|---|---|
| Conservar harness y cinco herramientas, sin framework de orquestación | CUMPLE | [Harness](../core/harness.py), [registro](../tools/registry.py), [dependencias](../pyproject.toml). Los dos puntos de entrada conviven. |
| MainAgent y cinco roles | CUMPLE | [Composición](../run_agent.py) en `build_main_agent` y `build_change_components`. [Orquestación](../agents/orchestrator.py) en `MainAgent._run_task`. [Prueba integral](../tests/integration/test_advanced_cli.py) y dos cambios reales. |
| Explorer y Researcher | CUMPLE | [Explorer](../agents/explorer.py) releva estructura y archivos. [Researcher](../agents/researcher.py) recupera y consolida evidencia. Ambos participaron en PrintScript. |
| Implementer, Tester y Reviewer | CUMPLE | [Implementer](../agents/implementer.py) conserva la propuesta, [Tester](../agents/tester.py) ejecuta validaciones y [Reviewer](../agents/reviewer.py) inspecciona el diff y los registros. La aprobación final exige resultados compatibles. |
| Estado común | CUMPLE | [TaskState](../core/task_state.py) conserva pedido, fase, plan, resultados, fuentes, efectos y observaciones. Los fragmentos de trabajo son efímeros. |
| Memoria por proyecto y prueba de reutilización | CUMPLE | [ProjectMemory](../agents/project_memory.py), cinco entradas recuperadas a las 18:05:34 y [dos ejecuciones con recarga e inspección incremental](../tests/integration/test_memory_scenario.py). |
| Especialización, chunking, embeddings e índice | CUMPLE | Kotlin y PrintScript. [Procesamiento](../rag/processing.py), [embeddings](../rag/embeddings.py) y [almacenamiento](../rag/vector_store.py). |
| Recuperación previa, procedencia y citas | CUMPLE | [RagRetriever](../rag/retriever.py) registra candidatos y selección. [Síntesis](../agents/analysis_summary.py) vincula extractos e identificadores. [Regresiones](../tests/test_analysis_citations.py) y R1/R2 reales. |
| RAG antes de la web | CUMPLE | [Researcher.run](../agents/researcher.py) evalúa suficiencia antes del fallback. [Proveedor web](../agents/web_research.py) prioriza dominios confiables. [Pruebas](../tests/test_researcher_agent.py). La demo de PrintScript deshabilita la web. |
| Contexto acotado y decisiones relevantes | CUMPLE | Explorer selecciona archivos, memoria guarda resúmenes y [LLMPlanGenerator.build_compact_evidence](../agents/orchestrator.py) limita el contexto de planificación a 12.000 caracteres. [Pruebas de contexto](../tests/test_analysis_context.py). El TP2 procesa un pedido por invocación. |
| Repetición y cambio de estrategia | CUMPLE | [ProgressMonitor](../core/progress.py) compara acciones y resultados. [Escenario de fallo repetido](../tests/integration/test_failed_command_scenario.py) acredita la recomendación y el límite de iteraciones con un ejecutor simulado. |
| Evidencia insuficiente, recuperación o detención | CUMPLE | [EvidenceSufficiencyPolicy.evaluate](../security/evidence_policy.py), [tests](../tests/test_evidence_policy.py) y [controles manuales](../evidence/validacion-final.md#controles-y-recuperación). El estado distingue faltantes, riesgos y acción recomendada. |
| Configuración y políticas antes de cada llamada | CUMPLE | Explorer comprueba las cuatro herramientas y los accesos indirectos. Researcher evalúa cada petición web. [Regresiones por llamada](../tests/test_explorer_policy.py). |
| Observabilidad usada en una prueba | CUMPLE | [Langfuse](../core/observability.py), [LLM](../core/llm_client.py) y [traza real](../evidence/entregable-7-langfuse.md). Las métricas dependen de los datos disponibles. La traza exitosa no acredita un fallo ni una búsqueda web. [Pruebas del adaptador](../tests/integration/test_langfuse_trace.py) cubren ambos caminos sin red. |
| Caso verificable y tareas de RAG, memoria, detención y trazado | CUMPLE | [Validación final](../evidence/validacion-final.md). Las dos modalidades tienen criterios y efectos distintos. |

### Alcance de los controles por llamada

La página 2 de la consigna exige que «La configuración debe validarse antes de ejecutar cada tool call». Se evalúan los argumentos concretos contra la configuración efectiva cargada para la ejecución. No se vuelve a leer el YAML del disco en cada llamada.

En la revisión inicial, un archivo ficticio `demo.pem` fue rechazado por el motor y sin embargo su contenido se obtuvo por lectura directa y por búsqueda desde la raíz. También se reprodujo una consulta web con un backend simulado pese a que el perfil requería aprobación. La corrección posterior a la línea base de 624 pruebas cubre ambos recorridos.

- [CLI](../run_agent.py#L151). La composición entrega a Explorer la sesión con el YAML y perfil efectivos. La validación de inicio sigue vigente.
- [BaseAgent](../agents/base.py#L264) y [ToolRegistry](../tools/registry.py#L79). Verifican disponibilidad, herramientas admitidas, esquema y valores predeterminados.
- [Registro de Explorer](../agents/explorer.py#L1035). Antes del ejecutor, [PolicyEngine.evaluate](../security/policy_engine.py#L69) decide sobre la herramienta, la ruta y el contexto. Sólo `allow` permite actuar. Los listados y las búsquedas filtran rutas protegidas. El permiso `read` también alcanza `find_files` y `search_text`. Las lecturas internas de contenido usan el contexto del mismo agente.
- [Proveedor web](../agents/web_research.py#L114). Evalúa cada consulta, incluida la ampliación tras buscar en dominios prioritarios. Si falta aprobación, la consulta se bloquea. El [ejecutor del TP1](../core/supervision.py#L51) ya evaluaba cada llamada.

En `change`, [PolicyPreflight y ExecutionAuthorization](../core/planned_operations.py) vinculan el plan y las operaciones concretas. La [prueba de autorizaciones](../tests/integration/test_change_authorization.py) verifica que rechazar una operación impida ejecutar el lote. Los controles de aplicación no equivalen a aislamiento del sistema operativo.

**Extra opcional.** [ToolRegistry](../tools/registry.py) registra definiciones explícitas. No se acredita descubrimiento automático de plugins. No se computa como requisito obligatorio.

## Comprobación previa a entregar

1. Incluir en el paquete el árbol probado y los documentos nuevos. La copia local contiene archivos necesarios sin versionar, entre ellos `prepare_change_demo.py`, `core/behavior.py`, `core/impact.py`, `security/process_environment.py` y pruebas nuevas. Excluir credenciales, rutas personales, índices y memoria privada.
2. Conservar las rutas de las [capturas verificadas](../evidence/entregable-7-langfuse.md#capturas-para-la-entrega) al preparar la entrega. Los nueve PNG se abrieron y los enlaces relativos funcionan en la copia local.
3. Comprobar en la copia de entrega el [comando de la suite](../README.md#suite-completa-de-tests). La autora verificó de manera independiente `632 passed in 15.32s` en `tests/` y `git diff --check` sin errores.
