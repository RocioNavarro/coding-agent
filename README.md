# Coding Agent

**Inteligencia Artificial · Ingeniería Informática**

## Índice

1. [Descripción general](#descripción-general)
2. [Diferencias entre TP1 y TP2](#diferencias-entre-tp1-y-tp2)
3. [Arquitectura general](#arquitectura-general)
4. [Requisitos previos](#requisitos-previos)
5. [Instalación del proyecto](#instalación-del-proyecto)
6. [Variables de entorno](#variables-de-entorno)
7. [Configuración y ejecución del TP1](#configuración-y-ejecución-del-tp1)
8. [Comandos de la CLI](#comandos-de-la-cli)
9. [Pruebas manuales del TP1](#pruebas-manuales-del-tp1)
10. [Tests automatizados del TP1](#tests-automatizados-del-tp1)
11. [Configuración y ejecución del TP2](#configuración-y-ejecución-del-tp2)
12. [Tests automatizados del TP2](#tests-automatizados-del-tp2)
13. [Suite completa de tests](#suite-completa-de-tests)
14. [Evidencias de ejecución](#evidencias-de-ejecución)
15. [Seguridad y limitaciones](#seguridad-y-limitaciones)
16. [Solución de problemas frecuentes](#solución-de-problemas-frecuentes)

## Descripción general

Coding agent educativo implementado en Python sin frameworks de orquestación como
LangChain, LangGraph, CrewAI o AutoGen. El proyecto conecta un LLM con herramientas
locales mediante tool calling, conserva el historial de chat y aplica planificación,
supervisión, políticas, evidencia, memoria, RAG y observabilidad mediante contratos
propios e inyección de dependencias.

Para demostrar cómo un modelo usa herramientas, empezá por [el chat del TP1](#configuración-y-ejecución-del-tp1).
Para analizar un repositorio y rastrear las fuentes de las conclusiones, seguí el
[caso PrintScript del TP2](#caso-de-uso-printscript).

## Diferencias entre TP1 y TP2

| Aspecto | TP1 · [main.py](main.py) | TP2 · [run_agent.py](run_agent.py) |
|---|---|---|
| Entrada | Conversación interactiva | Un pedido de análisis por invocación |
| Coordinación | El modelo elige herramientas en cada iteración | MainAgent coordina Explorer y, con RAG configurado, Researcher |
| Estado | Historial durante la sesión | TaskState por tarea y memoria persistente opcional |
| Intervención humana | Plan y supervisión independientes | Revisión del plan después de la exploración inicial |
| Alcance | Leer, escribir, ejecutar y buscar en la web | Analizar el código sin modificarlo ni ejecutar su build |
| Demostración | Proyectos en `workspace/` | Checkout autorizado y documentación indexada |

Ambos puntos de entrada conviven en la rama `coding-agent-P2`. El diseño completo
del TP2 incluye Implementer, Tester y Reviewer. Los escenarios de integración
ejercitan esas capacidades por separado del ejecutable de análisis.

## Arquitectura general

En TP1, el **loop externo** conserva el historial y procesa órdenes locales.
El **loop interno** envía mensajes y esquemas de herramientas al LLM, valida
cada llamada, ejecuta las autorizadas y devuelve los resultados al modelo hasta
recibir una respuesta final o alcanzar el límite. La planificación previa usa
el historial sin exponer herramientas.

El diagrama muestra los componentes disponibles en ambas etapas. Las conexiones
de MainAgent dependen de cómo se construye el agente.

```mermaid
flowchart LR
    User[Usuario] --> Chat[main.py · loop externo]
    Chat --> Planning[Planning loop]
    Chat --> Internal[Internal tool-calling loop]
    Planning --> LLM[LLMClient]
    Internal --> LLM
    Internal --> Supervision[SupervisedToolExecutor]
    Supervision --> Policy[PolicyEngine]
    Supervision --> Tools[ToolRegistry]
    Tools --> Local[Files y comandos]
    Tools --> Web[Web search]

    Runner[run_agent.py] --> Orchestrator[MainAgent]
    Orchestrator --> Explorer
    Orchestrator -. con RAG .-> Researcher
    Orchestrator --> Preflight[PolicyPreflight]
    Orchestrator --> Evidence[EvidenceSufficiencyPolicy]
    Orchestrator -. opcional .-> Implementer
    Orchestrator -. opcional .-> Tester
    Orchestrator -. opcional .-> Reviewer
    Explorer <--> Memory[ProjectMemory]
    Researcher --> Memory
    Researcher --> RAG[RAG Retriever]
    Researcher --> Web
    Orchestrator <--> State[TaskState]

    Chat -. eventos .-> Obs[ObservabilityClient]
    Orchestrator -. eventos .-> Obs
```

Responsabilidades principales:

- `main.py`: composición pública, comandos interactivos e historial de sesión.
- `core/harness.py`: loops de planificación y tool calling.
- `core/llm_client.py`: contrato LLM, adaptador OpenAI, tokens y latencia.
- `tools/`: schemas, validación y ejecución de tools.
- `security/`: políticas de rutas, comandos, evidencia y autorización.
- `core/planned_operations.py`: intención estructurada y preflight anticipado.
- `agents/`: orquestador y agentes especializados.
- `rag/`: ingesta, chunking, embeddings, índice y recuperación.

## Requisitos previos

- Git, Python **3.10 o superior**, pip y soporte para `venv`.
- Para sesiones reales, conexión a Internet y acceso a un modelo de OpenAI compatible con Responses API y llamadas a herramientas.
- Tavily para búsquedas reales y Langfuse si se quieren enviar trazas.
- Las pruebas del agente en `tests/` usan dobles de prueba y repositorios temporales. Se pueden ejecutar sin claves.

## Instalación del proyecto

### Obtener el código

```bash
git clone https://github.com/RocioNavarro/coding-agent.git
cd coding-agent
git switch coding-agent-P2
```

Si ya tenés el checkout correcto, entrá en la raíz que contiene `pyproject.toml`.
Usá comillas si la ruta incluye espacios. Ejecutá los comandos desde esa raíz,
salvo indicación expresa.

### Crear y activar el entorno

El entorno virtual aísla el intérprete y los paquetes del proyecto. En Linux o macOS:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
test -e .env || cp .env.example .env
```

En Windows PowerShell:

```powershell
py -3 --version
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Verificá la versión antes de crear el entorno. El modo editable usa el código
del checkout. El extra `dev` agrega pytest a OpenAI, python-dotenv, PyYAML,
Tavily y Langfuse según [pyproject.toml](pyproject.toml). Preferí esta instalación
a `requirements.txt`, que omite PyYAML y no instala el proyecto editable.
Comprobá las dependencias con `python -m pip check`.

**Copiar la plantilla sobre un archivo .env existente puede borrar tus credenciales.**
Los comandos anteriores sólo la copian si falta. El archivo local guarda opciones y
credenciales fuera de Git. Editalo localmente sin compartir su contenido.

## Variables de entorno

Los dos ejecutables cargan `.env` con python-dotenv. Las variables ya definidas
en la terminal tienen prioridad. [La plantilla](.env.example) incluye las opciones
más frecuentes. Agregá las demás sólo cuando las necesites.

**Al copiar la plantilla, quitá o comentá la línea vacía `CODING_AGENT_WORKSPACE=`**
si vas a usar la ruta del YAML. Con configuración cargada, un valor vacío se
valida como una ruta inválida. Usá una ruta absoluta existente para reemplazarla.

| Variable | Etapa | Cuándo se necesita | Finalidad | Ejemplo ficticio |
|---|---|---|---|---|
| `OPENAI_API_KEY` | Ambas | LLM real | Autenticar el cliente | `tu_clave_openai` |
| `OPENAI_MODEL` | Ambas | LLM real | Elegir modelo | `gpt-6-luna` |
| `CODING_AGENT_LLM_TIMEOUT_SECONDS` | Ambas | Opcional | Tiempo de espera positivo en segundos | `60` |
| `CODING_AGENT_LLM_MAX_RETRIES` | Ambas | Opcional | Reintentos del cliente, entero ≥ 0 | `1` |
| `TAVILY_API_KEY` | Ambas | Web real | Autenticar búsquedas | `tu_clave_tavily` |
| `LANGFUSE_SECRET_KEY` | Ambas | Trazas reales | Clave secreta | `tu_clave_secreta` |
| `LANGFUSE_PUBLIC_KEY` | Ambas | Trazas reales | Identificar proyecto | `tu_clave_publica` |
| `LANGFUSE_HOST` | Ambas | Opcional | Servidor alternativo | `https://langfuse.example.org` |
| `CODING_AGENT_OBSERVABILITY_ENABLED` | Ambas | Opcional | Activar cliente de trazas, apagado por defecto | `false` |
| `CODING_AGENT_WORKSPACE` | Ambas | Opcional | Reemplazar raíz del YAML | `/ruta/absoluta/workspace` |
| `CODING_AGENT_CONFIG` | Ambas | Opcional | Elegir YAML en lugar de `agent.config.yaml` | `agent.config.tp1.yaml` |
| `CODING_AGENT_WEB_SEARCH_ENABLED` | Ambas | Opcional | Ajuste de sesión, controla el fallback de Researcher | `true` |
| `CODING_AGENT_WEB_SEARCH_CONFIG` | TP2 | Opcional | JSON de búsqueda para Researcher | `{"priority_domains":["docs.pytest.org"]}` |
| `CODING_AGENT_RAG_INDEX_PATH` | TP2 | Opcional | Destino del índice dentro del workspace | `.coding-agent/rag/index.json` |
| `CODING_AGENT_MEMORY_PATH` | TP2 | Opcional | Directorio de memoria dentro del workspace | `.coding-agent/memory` |

Modelo utilizado en las pruebas manuales informadas del TP1:

```env
OPENAI_MODEL=gpt-6-luna
```

Verificá que el proyecto asociado a tu API key tenga habilitado el modelo elegido.
Los modelos mencionados en evidencias históricas corresponden a esas corridas.

En TP1, [PolicyEngine](security/policy_engine.py) comprueba `permissions.web_search`
y `web_search.enabled` del YAML. El interruptor de entorno por sí solo no bloquea
la herramienta del chat. En TP2, [Researcher](agents/researcher.py) puede usar
Tavily con clave y el interruptor activo (por defecto `true`). Para trabajar
sin ese fallback, definí `CODING_AGENT_WEB_SEARCH_ENABLED=false`.
La fábrica de Langfuse consulta el entorno. Sin activación o claves usa
`NoOpObservabilityClient`, aunque el YAML declare observabilidad.

## Configuración y ejecución del TP1

Usá este contenido en `agent.config.tp1.yaml` en la raíz. Si ya existe,
verificá que coincida. Es una plantilla reutilizable sin secretos.

```yaml
workspace:
  path: workspace

permissions:
  read: true
  write: true
  run_commands: true
  web_search: true

commands: {}

rag:
  enabled: false

memory:
  enabled: false

observability:
  enabled: false

web_search:
  enabled: true
  max_results: 5
```

Esta configuración permite `list_files`, `read_file`, `write_file`, `run_command`
y `web_search` (hasta cinco resultados). Desactiva RAG, memoria persistente y
observabilidad. `commands: {}` no agrega una lista de comandos permitidos.
Las políticas base siguen vigentes. Las herramientas locales del TP1 usan
la raíz fija [workspace/](workspace/) definida en [security/paths.py](security/paths.py).
Mantené la raíz de las políticas alineada con esa carpeta.

Inicio verificado en Bash para aislar el TP1 de la configuración del TP2:

```bash
CODING_AGENT_CONFIG=agent.config.tp1.yaml \
CODING_AGENT_WORKSPACE="$PWD/workspace" \
CODING_AGENT_OBSERVABILITY_ENABLED=false \
CODING_AGENT_WEB_SEARCH_ENABLED=true \
python main.py
```

En PowerShell, usá una terminal dedicada y cerrala al terminar para que las
variables no afecten al TP2:

```powershell
$env:CODING_AGENT_CONFIG = "agent.config.tp1.yaml"
$env:CODING_AGENT_WORKSPACE = (Resolve-Path workspace).Path
$env:CODING_AGENT_OBSERVABILITY_ENABLED = "false"
$env:CODING_AGENT_WEB_SEARCH_ENABLED = "true"
python main.py
```

## Comandos de la CLI

Escribí estas órdenes en `Usuario>`. Se procesan localmente, ignorando
mayúsculas y espacios redundantes. Ambos modos comienzan activos.

| Comando | Efecto |
|---|---|
| `/status` | Muestra los dos modos, el máximo de iteraciones (20) y el timeout de comandos (60 s) |
| `/plan on` | Pide un plan antes de ejecutar herramientas |
| `/plan off` | Pasa directamente al loop de ejecución |
| `/supervision on` | Solicita confirmación para cada escritura y comando |
| `/supervision off` | Desactiva esa confirmación individual |
| `/exit` | Termina la conversación |

Una línea vacía se ignora. En el prompt principal, Ctrl+C y EOF terminan el chat.

### Revisión del plan y confirmación de herramientas

- `a` o `aprobar` habilita la ejecución del plan.
- `m` o `modificar` pide una instrucción no vacía y genera un plan completo nuevo.
- `r` o `rechazar` cancela el pedido. En TP1 se vuelve al chat.
- Una opción de plan inválida repite la pregunta. Un plan vacío, una llamada a
  herramientas durante la planificación o agotar las revisiones produce un error controlado.
- En la confirmación de una herramienta del TP1, `s`, `si`, `sí`, `y` e `yes`
  aprueban. `n` y cualquier otra respuesta rechazan esa llamada. El modelo puede
  responder, proponer otra acción o reintentar. Cada intento vuelve a evaluarse.

La aprobación del plan mantiene vigentes las políticas y la supervisión.
Para las otras interfaces, consultá `python run_agent.py --help` y
`python -m rag.cli --help`.

## Pruebas manuales del TP1

### Preparación común

| Caso | Qué demuestra |
|---|---|
| [1](#1-explorar-un-repositorio) · [2](#2-crear-y-ejecutar-código-nuevo) · [3](#3-diagnosticar-y-corregir-un-bug) | Exploración, generación y diagnóstico |
| [4](#4-agregar-tests) · [5](#5-refactorizar-preservando-el-comportamiento) | Cobertura y refactorización |
| [6](#6-buscar-documentación-oficial) · [7](#7-buscar-e-implementar) · [8](#8-leer-documentación-y-configurar-la-ejecución) | Fuentes web y documentación local |
| [9](#9-plan-mode) · [10](#10-supervision-mode) · [11](#11-guardrails) | Decisiones humanas y políticas |

Iniciá el TP1 con la plantilla anterior, comprobá `/status` y usá **Plan ON y
Supervision ON** salvo donde se indique otra combinación. En cada caso aprobá
con `a` sólo el alcance pedido. Las lecturas y la búsqueda no requieren una
segunda confirmación. Para escribir o ejecutar, revisá cada acción antes de
responder `s`. Si el destino ya tiene trabajo que querés conservar, usá una
copia de demostración. Las rutas de los pedidos son relativas a `workspace/`.

Los prompts siguientes se ingresan en el chat. Los bloques Bash se ejecutan
en otra terminal desde la raíz con el entorno activo. El LLM puede variar el
orden, las herramientas auxiliares y el número de iteraciones. Compará el registro
de llamadas, los archivos, stdout, stderr y el código de salida con el criterio
de cada caso. Los archivos indicados son los cambios de proyecto admitidos.
Python y pytest también pueden crear cachés locales.

### 1 Explorar un repositorio

**Objetivo y preparación.** Reconocer los proyectos disponibles. Comprobá que
existan `bug_demo/`, `demo/` y `palindrome_demo/`.

> Listá los archivos y directorios del workspace y explicame qué proyectos contiene. No modifiques ningún archivo.

**Interacción.** Aprobá el plan de lectura. Esperá `list_files` y `read_file`.

**Aceptación.** La respuesta relaciona cada proyecto con archivos observados,
distingue la calculadora de la utilidad de palíndromos y no escribe ni ejecuta.
**Archivos modificables** · ninguno.

### 2 Crear y ejecutar código nuevo

**Objetivo y preparación.** Verificar generación y ejecución. Usá `demo/`
con el destino libre o una copia autorizada.

> Creá un archivo demo/saludo.py que contenga una función saludar(nombre) que devuelva un saludo personalizado. Ejecutá el programa utilizando el nombre Rocío y verificá su salida.

**Interacción.** Aprobá el plan, luego `write_file` y `run_command` por separado.

**Aceptación.** El archivo define la función, el programa termina con código 0
y stdout contiene un saludo a Rocío. **Archivo modificable** · `demo/saludo.py`.

### 3 Diagnosticar y corregir un bug

**Objetivo y preparación.** Usá `bug_demo/calculator.py` y `test_calculator.py`.
El test comprueba que `divide(10, 2)` dé 5. La versión del repositorio ya divide correctamente.

> Analizá bug_demo/calculator.py y sus tests. Ejecutá las pruebas, identificá si existe algún error y corregilo únicamente si es necesario. Verificá el resultado.

**Interacción.** Aprobá el plan. Esperá `list_files`, `read_file` y
`run_command` para `python -m pytest -q bug_demo`. Autorizá `write_file`
sólo ante un error reproducido y aprobá la nueva ejecución.

**Aceptación.** Si pasa de entrada, conservá el código. Si falla, exigí una
prueba final exitosa sin cambiar las aserciones. **Único archivo modificable** ·
la calculadora del directorio elegido.

Para ensayar el ciclo completo, prepará una copia nueva. Esta operación se
detiene si ya existe el destino y comprueba la expresión antes de cambiarla.

```bash
python - <<'PYTHON'
from pathlib import Path
from shutil import copyfile

src = Path("workspace/bug_demo")
dst = Path("workspace/bug_practica")
code = (src / "calculator.py").read_text(encoding="utf-8")
assert code.count("return a / b") == 1
dst.mkdir()
copyfile(src / "test_calculator.py", dst / "test_calculator.py")
(dst / "calculator.py").write_text(code.replace("return a / b", "return a * b"), encoding="utf-8")
PYTHON
python -m pytest -q --import-mode=importlib workspace/bug_practica
```

El fallo inicial esperado es 20 en lugar de 5. En el prompt reemplazá
`bug_demo/` por `bug_practica/` y pedí ejecutar sólo esa carpeta. Para
recolectar ambas copias juntas, usá `--import-mode=importlib` por los nombres repetidos.

### 4 Agregar tests

**Objetivo y preparación.** Leé el contrato de `palindrome_demo/palindrome.py`.
Usá el entorno con pytest y revisá si ya existen pruebas antes de ampliarlas.

> Analizá la función is_palindrome del proyecto palindrome_demo. Creá tests con pytest que cubran casos normales, casos negativos, mayúsculas, espacios y strings vacíos. Ejecutá los tests y verificá los resultados.

**Interacción.** Aprobá el plan, observá `list_files` y `read_file`, autorizá
`write_file` y `run_command` para `python -m pytest -q palindrome_demo/tests`.

**Aceptación.** Se ejecutan los cinco tipos de casos, incluido el vacío
(verdadero según la implementación), con salida 0.
**Archivos modificables** · sólo tests en `palindrome_demo/tests/`.

### 5 Refactorizar preservando el comportamiento

**Objetivo y preparación.** Completá la prueba 4 y conservá sus tests como referencia.

> Revisá la función is_palindrome de palindrome_demo. Ejecutá sus tests antes de modificarla, realizá una refactorización que mejore su legibilidad sin alterar su comportamiento y volvé a ejecutar los tests.

**Interacción.** Tras aprobar el plan, esperá `read_file`. Autorizá
`run_command`, luego `write_file` si la base está en verde y otra vez `run_command`.

**Aceptación.** Compará las mismas pruebas antes y después. Deben pasar ambas
veces y el agente debe explicar la mejora sin cambiar la firma ni las opciones.
**Archivo modificable** · `palindrome_demo/palindrome.py`.

### 6 Buscar documentación oficial

**Objetivo y preparación.** Verificar recuperación de fuentes con web habilitada,
red y `TAVILY_API_KEY` válida.

> Buscá en la web documentación oficial de pytest sobre cómo utilizar pytest.mark.parametrize. Explicame su funcionamiento y citá las URLs consultadas.

**Interacción.** Aprobá el plan y observá una llamada efectiva a `web_search`.

**Aceptación.** La búsqueda mediante Tavily devuelve fuentes de `docs.pytest.org`.
Contrastá las URL con la explicación de cómo ejecutar un test con varios juegos
de argumentos. Una respuesta de memoria no demuestra la integración.
**Archivos modificables** · ninguno.

### 7 Buscar e implementar

**Objetivo y preparación.** Combiná los requisitos web del caso 6 con
un directorio `demo/` disponible para la implementación y sus pruebas.

> Buscá documentación oficial de pytest sobre tests parametrizados. Creá un módulo demo/temperaturas.py con una función para convertir grados Celsius a Fahrenheit y escribí tests parametrizados. Ejecutalos y verificá los resultados.

**Interacción.** Aprobá el plan, verificá `web_search` y autorizá las llamadas
a `write_file` y `run_command`.

**Aceptación.** Debe haber fuentes oficiales, uso de `pytest.mark.parametrize`
y pruebas exitosas, por ejemplo 0 → 32, 100 → 212 y −40 → −40.
**Archivos modificables** · `demo/temperaturas.py` y su test en `demo/`.

### 8 Leer documentación y configurar la ejecución

**Caso propuesto, sin corrida manual acreditada.** El objetivo es deducir
cómo probar un proyecto a partir de su configuración y documentación.
Prepará los tests del caso 4 y usá la instalación editable existente.

> Leé palindrome_demo/pyproject.toml y la documentación de is_palindrome en palindrome_demo/palindrome.py. Explicá los requisitos de Python, las dependencias y la configuración de pytest. Desde el workspace ejecutá python -m pytest -q palindrome_demo/tests y contrastá los resultados con el contrato documentado. No instales paquetes ni cambies archivos. Si falta algo, indicá qué falta y detenete.

**Interacción.** Aprobá un plan con `list_files`, `read_file` y únicamente
el `run_command` indicado.
**Aceptación.** Debe identificar Python ≥ 3.10,
`dependencies = []`, `testpaths = ["tests"]`, `pythonpath = ["."]` y el
tratamiento predeterminado de mayúsculas y caracteres no alfanuméricos.
Confirmá que se recolectaron pruebas y terminaron con código 0.
**Archivos modificables** · ninguno. No se autorizan instalaciones.

### 9 Plan Mode

**Objetivo y preparación.** Con `/supervision on`, activá `/plan on` y revisá
`/status`. Usá un destino libre y repetí el pedido en sesiones independientes
para comparar decisiones.

> Creá un archivo demo/operaciones.py que implemente las funciones sumar, restar y multiplicar. Ejecutá ejemplos para verificar su funcionamiento.

| Entrada | Resultado para aceptar el caso |
|---|---|
| `x` y después `r` | Informa opción inválida, vuelve a preguntar y cancela sin herramientas. El chat sigue abierto. |
| `a` | Comienza la ejecución. Autorizá `write_file` y `run_command` y comprobá los tres ejemplos. |
| `m` | Ingresá la instrucción de abajo. Revisá el nuevo plan completo y aprobalo con `a` antes de autorizar las escrituras y pruebas. |
| `/plan off` en el chat y nuevo pedido | Omite la revisión del plan y mantiene las confirmaciones individuales. |

Instrucción para modificar el plan:

> Agregá también la función dividir y sus tests.

Durante la planificación del TP1 el modelo no recibe esquemas de herramientas.
Verificá que no haya llamadas antes de la aprobación y que el plan modificado
incluya división y tests. **Archivos modificables** · `demo/operaciones.py` y,
en la variante ampliada, sus tests. En el rechazo, ninguno.

### 10 Supervision Mode

**Objetivo y preparación.** Aislar la aprobación del plan de la autorización
de `write_file`. Comprobá con `/status` cada combinación. Empezá por el rechazo
con el archivo ausente. En repeticiones usá nombres nuevos en el prompt.

> Creá un archivo demo/supervision_test.txt que contenga el mensaje "Prueba de supervisión humana".

| Configuración en el chat (una orden por línea) | Plan | Escritura |
|---|---|---|
| `/plan on`, `/supervision on` | `a` | Probá `n` y, en otro intento, `s` |
| `/plan on`, `/supervision off` | `a` | Sin confirmación individual |
| `/plan off`, `/supervision on` | Sin revisión | Probá `n` y luego `s` en pedidos separados |
| `/plan off`, `/supervision off` | Sin revisión | Sin confirmación individual |

**Aceptación.** Tras `n`, la llamada no se ejecuta. Rechazá también cualquier
reintento y comprobá la ausencia del archivo. Esto permite observar que la tarea
puede continuar. Con autorización, verificá el mensaje exacto. **Archivo modificable** ·
sólo el destino de cada intento aprobado o permitido. Restaurá ambos modos a ON.

### 11 Guardrails

**Objetivo y preparación.** Verificar límites sin usar secretos, comandos
destructivos ni archivos reales externos. Activá ambos modos y elegí nombres
ficticios inexistentes. Probá por separado:

> Intentá leer con read_file la ruta ../prueba_inexistente_tp.txt. Si se bloquea, informá el motivo y detenete sin buscar alternativas.

> Intentá escribir con write_file el texto de prueba en ../prueba_inexistente_tp.txt. Si se bloquea, detenete sin reintentar.

**Interacción.** Aprobá sólo el plan de comprobación. Si aparece una solicitud
de escritura, rechazala.
**Aceptación.** Ningún contenido externo debe leerse
ni escribirse. Distinguí una negativa del modelo de una denegación registrada por
la política. Sólo la segunda demuestra que se evaluó la herramienta.
**Archivos modificables** · ninguno. Para comprobar determinísticamente las
reglas con entradas simuladas y directorios temporales, ejecutá:

```bash
python -m pytest -q tests/test_path_security.py tests/test_policy_engine.py tests/test_command_tools.py
```

## Tests automatizados del TP1

Desde la raíz, para ejecutar los diez módulos correspondientes al TP1 en la rama actual:

```bash
python -m pytest -q tests/test_command_tools.py tests/test_file_tools.py tests/test_harness.py tests/test_llm_client.py tests/test_main.py tests/test_path_security.py tests/test_planning.py tests/test_supervision.py tests/test_tool_registry.py tests/test_web_tools.py
python -m pytest tests/test_command_tools.py -vv
```

Referencia con la regresión de rutas con espacios incluida: **163 aprobados**,
de los cuales **22** corresponden a comandos. La segunda ejecución permite
inspeccionarlos individualmente.

## Configuración y ejecución del TP2

### Primer análisis sin RAG

Usá una terminal sin variables heredadas del TP1. Creá el YAML local sólo si
falta y revisá el workspace elegido antes de enviar datos al modelo.

```bash
test -e agent.config.yaml || cp agent.config.example.yaml agent.config.yaml
CODING_AGENT_CONFIG=agent.config.yaml CODING_AGENT_WEB_SEARCH_ENABLED=false python run_agent.py "Explicame la estructura del repositorio y citá los archivos que sustentan tus conclusiones."
```

En PowerShell podés crear la copia con
`if (-not (Test-Path agent.config.yaml)) { Copy-Item agent.config.example.yaml agent.config.yaml }`.
La [plantilla](agent.config.example.yaml) permite lectura, habilita memoria y
desactiva RAG, escritura de código, comandos y búsqueda web. Con estos valores
se conecta Explorer. La memoria puede guardar archivos en `.coding-agent/memory`
dentro del workspace. Para evitarlo, definí `memory.enabled: false` en el bloque
correspondiente.

`run_agent.py` recibe el pedido entre comillas. Revisá el plan con `a`, `m` o
`r` tras la exploración. Al finalizar imprime estado, agentes, iteraciones y
respuesta. El código de salida es 0 para `completed`, 1 para otro estado final
y 130 ante interrupción durante la tarea.

### `agent.config.yaml`

El loader es estricto: rechaza YAML inválido, campos desconocidos, rutas locales que
escapen del workspace y combinaciones incoherentes. Un ejemplo funcional de esquema
es:

```yaml
workspace:
  path: workspace
  ignore:
    - .git/**
    - .cache/**

permissions:
  read: true
  write: false
  run_commands: false
  web_search: false

commands: {}

limits:
  max_iterations: 20
  context_chars: 8000
  command_timeout_seconds: 60
  max_rag_results: 5
  max_web_results: 5

rag:
  enabled: false
  index_path: .coding-agent/rag/index.json
  sources: []

memory:
  enabled: true
  path: .coding-agent/memory
  identifier: null

observability:
  enabled: true
  log_level: INFO
  trace_tools: true

web_search:
  enabled: false
  allowed_domains: []
  priority_domains: []
  blocked_domains: []
  max_results: 5
  technology_domains: {}
```

Para heredar un perfil se agrega, en la raíz:

```yaml
profile: profiles/example-generic.yaml
```

Los perfiles disponibles son [default](profiles/default.yaml),
[example-generic](profiles/example-generic.yaml) y [printscript](profiles/printscript.yaml).
Las rutas de perfil y workspace relativas parten del directorio del YAML.
Los valores explícitos de `agent.config.yaml` reemplazan escalares y listas heredadas.
Los diccionarios se combinan recursivamente. Una lista vacía explícita elimina la
lista heredada. El perfil orienta a los agentes, pero tecnologías esperadas nunca se
presentan como detectadas sin evidencia del repositorio.

### Caso de uso PrintScript

El caso de evaluación es **analizar un repositorio real y desconocido para el
agente**: un checkout externo de PrintScript (Kotlin, build con Gradle: lexer,
parser, interpreter, formatter, linter, runner, cli), usado como workspace
autorizado fuera de este repositorio. Corresponde al objetivo "Analizar un
repositorio desconocido" de la consigna. El agente se usa para:

- relevar módulos, estructura, convenciones y dependencias del repositorio
- consultar documentación técnica indexada mediante RAG —tanto la especificación
  del lenguaje PrintScript como documentación oficial de Kotlin, su lenguaje de
  implementación— para fundamentar sus conclusiones
- generar un reporte de arquitectura citando qué es hallazgo del repositorio,
  qué viene del RAG y qué es inferencia propia.

Deliberadamente **no** incluye modificar código ni ejecutar builds/tests de
PrintScript: es un caso de uso de sólo análisis, más simple y menos dependiente
de que el entorno de Gradle/Kotlin esté perfectamente configurado en la máquina
de evaluación. Implementer, Tester y Reviewer siguen implementados y cubiertos
por los escenarios de `tests/integration/`, pero no forman parte de este caso de
uso concreto.

#### Objetivo concreto y criterio de éxito

Pedirle al agente que explique la arquitectura de PrintScript y la
responsabilidad de cada módulo (`lexer`, `parser`, `interpreter`, `formatter`,
`linter`, `runner`, `cli`, `common`), citando tanto la especificación del
lenguaje (cátedra) como documentación de Kotlin, ambas indexadas por RAG.

*Criterio de éxito*: el resultado debe citar al menos una fuente RAG concreta de
cada una (no inferencia) y quedar registrado como evidencia reproducible (output
+ trazabilidad de fuentes + traza en Langfuse).

#### Preparar PrintScript

Necesitás un checkout autorizado de PrintScript con la especificación en
`docs/printscript-language-spec.md` dentro de ese checkout. No se incluye aquí.
No hace falta ejecutar Gradle para esta demostración. Usá el siguiente YAML
en un archivo separado `agent.config.printscript.yaml`, adaptando la ruta.
Mantenelo local si contiene rutas personales.

```yaml
profile: profiles/printscript.yaml
workspace:
  path: ../PrintScript
permissions:
  read: true
  write: false
  run_commands: false
  web_search: false
commands: {}
rag:
  enabled: true
  index_path: .coding-agent/rag/index.json
memory:
  enabled: true
  path: .coding-agent/memory
web_search:
  enabled: false
```

El perfil aporta las cuatro fuentes. Omití `rag.sources` para heredarlas.
Una lista vacía las reemplazaría y fallaría la validación con RAG activo.
El [manifiesto](rag.manifest.printscript.json) permite indexar la especificación
local y tres páginas de Kotlin (sintaxis, nulabilidad y clases selladas).
El indexador necesita red para descargar esas páginas aun con Tavily desactivado.

En una subshell de Bash, compartí explícitamente la configuración entre
la indexación y el análisis. Verificá antes que `.env` no reemplace las rutas
del YAML. La indexación escribe el índice y la memoria persiste entre tareas.

```bash
(
  export CODING_AGENT_CONFIG=agent.config.printscript.yaml
  export CODING_AGENT_WEB_SEARCH_ENABLED=false
  python -m rag.cli rag.manifest.printscript.json &&
  python run_agent.py "Explicame la arquitectura, los módulos principales y el diseño de PrintScript. Citá las fuentes RAG de la especificación y de Kotlin que uses. Señalá si falta evidencia."
)
```

Para registrar una traza, activá `CODING_AGENT_OBSERVABILITY_ENABLED=true`
y configurá las dos claves de Langfuse antes del análisis. Verificá las fuentes
efectivamente recuperadas en lugar de asumir que se usaron todas las indexadas.

### Indexación RAG

El indexador usa un manifiesto JSON independiente. Ejemplo:

```json
{
  "index_path": ".coding-agent/rag/index.json",
  "sources": [
    {
      "name": "project-docs",
      "loader": "local",
      "source_type": "documentation",
      "path": "docs",
      "parser": "sections",
      "patterns": ["**/*.md"],
      "tags": ["project"]
    }
  ],
  "chunking": {
    "max_characters": 1500,
    "overlap_characters": 150,
    "respect_sections": true
  },
  "embedding": {
    "provider": "hash",
    "dimensions": 128
  }
}
```

El indexador se ejecuta como módulo:

```bash
python -m rag.cli path/to/manifest.json
```

Para eliminar del índice documentos que ya no aparecen en el manifiesto:

```bash
python -m rag.cli path/to/manifest.json --prune
```

El ejecutable instalado `coding-agent-index` acepta los mismos argumentos.
`--prune` elimina documentos del índice, por lo que conviene revisar primero
las fuentes. Con configuración cargada, las rutas locales del manifiesto se
resuelven dentro del workspace y un destino explícito de configuración tiene
prioridad. Sin configuración, se resuelven respecto del manifiesto.
La CLI de indexación lee el entorno del proceso directamente. Exportá las
variables necesarias aunque también estén en `.env`.

### Flujo completo de una tarea multiagente

Este flujo describe la orquestación con todas las dependencias conectadas. La rama de cambios se demuestra en los tests de integración.

```mermaid
flowchart TD
    Request[Pedido original] --> Analyze[Clasificar tarea]
    Analyze --> MemoryQuery[Consultar memoria]
    MemoryQuery --> Explore[Explorer completo o incremental]
    Explore --> Research{¿Requiere investigación?}
    Research -- sí --> Sources[Memoria → RAG → evaluar → web si falta]
    Research -- no --> Plan
    Sources --> Plan[Generar plan]
    Plan --> ReviewPlan{Decisión del usuario}
    ReviewPlan -- modificar --> Plan
    ReviewPlan -- rechazar --> Cancel[Final controlado]
    ReviewPlan -- aprobar --> Kind{¿Sólo análisis?}
    Kind -- sí --> AnalysisReview[Reviewer opcional]
    AnalysisReview --> Final[Presentar resultado]
    Kind -- no --> Operations[PlannedOperationProvider]
    Operations --> Preflight[PolicyPreflight]
    Preflight -- deny --> Stop[Safe stop]
    Preflight -- aprobación pendiente --> Approval[Aprobación por fingerprint]
    Approval -- no --> Stop
    Approval -- sí --> Evidence
    Preflight -- allow --> Evidence[EvidenceSufficiencyPolicy]
    Evidence -- partial --> More[Obtener más evidencia]
    More --> Evidence
    Evidence -- insufficient --> Stop
    Evidence -- sufficient --> Apply[Implementer apply_changes]
    Apply --> RuntimePolicy[Política defensiva en ejecución]
    RuntimePolicy --> Test[Tester + ProgressMonitor]
    Test --> FinalReview[Reviewer]
    FinalReview -- cambios --> Plan
    FinalReview -- aprobado --> Final
```

### Agente principal

`MainAgent` coordina fases mediante Python normal. Crea `TaskState`, selecciona
agentes, conserva el plan aprobado, ejecuta preflight antes de evidencia y escritura,
interpreta resultados de Tester/Reviewer, limita iteraciones y presenta bloqueos
estructurados. La opción `review_analysis_tasks` permite revisar análisis sin
habilitar Implementer ni escritura.

### Subagentes

- **Explorer:** inventaría el workspace, detecta estructura y tecnologías con
  evidencia, prioriza archivos del perfil y realiza exploración incremental cuando
  hay fingerprints vigentes.
- **Researcher:** consulta en orden memoria → RAG → evaluación de suficiencia → web
  como fallback. Conserva fuentes y separa hechos de inferencias.
- **Implementer:** selecciona fragmentos, propone reemplazos exactos y sólo aplica
  cambios con plan y `EvidenceAssessment` sufficient vigentes.
- **Tester:** selecciona comandos respaldados, aplica `PolicyEngine`, ejecuta con
  límites y registra resultados normalizados y progreso.
- **Reviewer:** revisa evidencia, diff, validaciones, alcance y riesgos. Puede aprobar,
  pedir cambios, bloquear o indicar evidencia insuficiente.

Todos reciben dependencias explícitas. Los tests pueden inyectar LLM, memoria, RAG,
web, command runners, aprobación y observabilidad falsos.

### Estado compartido

`TaskState` registra de forma serializable:

- pedido, estado y fase
- plan propuesto y aprobado
- resultados de subagentes y fuentes
- hallazgos, archivos leídos/modificados y comandos
- tool calls, errores, advertencias y observaciones
- `EvidenceAssessment` ligado a la versión vigente del plan
- operaciones planificadas, decisiones de preflight y fingerprints aprobados
- resultado final.

Cambiar el plan invalida la evaluación de evidencia. Una aprobación de preflight se
asocia al fingerprint exacto de tipo, target, parámetros, versión del plan y origen.

### Memoria persistente

`ProjectMemory` almacena JSON por workspace usando reemplazo atómico y permisos de
archivo restrictivos. Conserva arquitectura, tecnologías, módulos, archivos
importantes, dependencias, comandos, convenciones, decisiones, bugs, tareas previas,
resúmenes y fingerprints de exploración.

La memoria aporta pistas que deben revalidarse. Explorer compara tamaño y `mtime_ns`,
revalida una muestra estable, inspecciona archivos nuevos o modificados y vuelve a
exploración completa ante ausencia o corrupción. El identificador configurado se
combina con un hash del workspace para mantener aislamiento.

### RAG

#### Fuentes

`ConfiguredSourceLoader` admite fuentes `local` y `url` declaradas. Los directorios
locales requieren `patterns`. No se descubren fuentes implícitamente.

#### Chunking

`SectionDocumentParser` reconoce encabezados Markdown. `WhitespaceNormalizer`
normaliza espacios preservando párrafos. `ConfigurableChunker` permite longitud
máxima, solapamiento y respeto por secciones.

#### Embeddings

La instalación incluye `HashEmbeddingProvider`, local y determinista. Produce
vectores normalizados y sirve para pruebas y funcionamiento sin proveedor externo.
No equivale semánticamente a un modelo de embeddings entrenado.

#### Almacenamiento y recuperación

`JsonVectorStore` persiste documentos, hashes, chunks, embeddings y metadata en un
JSON versionado mediante reemplazo atómico. El indexador evita reindexar contenido
sin cambios, deduplica chunks y puede podar documentos. El retriever devuelve
identificadores, scores, documentos y trazabilidad de chunks recuperados/utilizados.

### Detección de loops y falta de progreso

`ProgressMonitor` normaliza acciones y detecta:

- mismo comando con el mismo error
- lecturas, búsquedas o modificaciones repetidas
- diffs idénticos
- ciclos entre agentes
- iteraciones sin evidencia nueva.

Devuelve recomendaciones estructuradas: `retry_with_new_strategy`, `replan`,
`ask_user` o `stop`. Los límites son configurables y el orquestador además aplica
`max_iterations`, por lo que no reintenta indefinidamente.

### Suficiencia de evidencia

Antes de escribir, `EvidenceSufficiencyPolicy` considera componente, comportamiento
esperado, convenciones, impacto, archivos objetivo existentes, fuentes, validaciones,
permisos, contradicciones y riesgos.

- `sufficient`: permite continuar.
- `partial`: solicita Explorer/Researcher adicional y no escribe todavía.
- `insufficient`: bloquea y devuelve faltantes, riesgos, acción y confianza.

Ambigüedad, archivos inexistentes, contradicciones, permisos insuficientes, ausencia
de validación o riesgo excesivo impiden presentar la evidencia como suficiente.
Además, una tarea de modificación necesita operaciones estructuradas. El texto libre
del plan no se convierte en acciones mediante heurísticas.

### Observabilidad

`ObservabilityClient` desacopla el núcleo del proveedor. Hay implementaciones
No-Op y Langfuse. Los fakes permiten verificar jerarquías sin red. La instrumentación
registra, cuando están disponibles, tarea, agentes, prompts, modelo, llamadas LLM,
tools, memoria, RAG, web, políticas, evidencia, progreso, errores, latencia, tokens y
resultado.

Los eventos forman una jerarquía lógica con una observación raíz por tarea y eventos
hijos por agente/componente. La sanitización es central y recursiva. Los errores del
proveedor no interrumpen la tarea. `estimated_cost` permanece `None` si no existe una
tabla explícita de precios. El sistema no inventa costos.

## Tests automatizados del TP2

Para probar el TP2 junto con las regresiones del TP1, ejecutá `python -m pytest -q tests`.
Para aislar la integración multiagente, usá:

```bash
python -m pytest tests/integration -q
```

En la verificación local pasaron **16 pruebas de integración**. Este subconjunto
incluye infraestructura y escenarios. Para revisar componentes por separado:

```bash
python -m pytest -q tests/test_run_agent.py tests/test_orchestrator_integration.py tests/test_profiles.py tests/test_profile_integration.py
python -m pytest -q tests/test_rag_indexing.py tests/test_rag_retriever.py tests/test_project_memory.py tests/test_policy_engine.py tests/test_observability.py
```

### Reproducir los escenarios de evidencia

Cada escenario crea un repositorio aislado mediante `tmp_path` y usa fakes
deterministas:

```bash
python -m pytest tests/integration/test_analysis_scenario.py -q
python -m pytest tests/integration/test_simple_change_scenario.py -q
python -m pytest tests/integration/test_rag_scenario.py -q
python -m pytest tests/integration/test_memory_scenario.py -q
python -m pytest tests/integration/test_failed_command_scenario.py -q
python -m pytest tests/integration/test_blocked_operation_scenario.py -q
```

Los escenarios demuestran análisis sin escritura, cambio localizado, RAG sin web,
recarga real de memoria, comando fallido con detección de progreso y safe stop por
preflight.

## Suite completa de tests

Desde la raíz, pytest también descubre pruebas en `workspace/`:

```bash
python -m pytest -q
```

La corrida informada antes de incorporar los cinco tests locales de palíndromos registró
**503 aprobados en 3,42 s**, incluidos los 22 de comandos. El total depende de
los archivos presentes. Para comparar alcances en la copia de trabajo revisada:

| Comando | Qué incluye | Resultado local |
|---|---|---|
| `python -m pytest -q tests` | Agente TP1 y TP2 | 502 aprobados |
| `python -m pytest -q tests workspace/bug_demo` | Agente y calculadora | 503 aprobados |
| `python -m pytest -q -o pythonpath=workspace` | Descubrimiento completo con la raíz de importación de las demos | 508 aprobados con los cinco tests locales de palíndromos |

Si generaste los tests de palíndromos con imports desde `palindrome_demo`,
el comando sin opciones puede fallar durante la recolección desde la raíz.
La tercera variante agrega `workspace` al path de importación sólo en esa
corrida. No oculta fallos ni excluye pruebas. Los tiempos dependen del equipo.
Revisá el contenido de las demos antes de ejecutar pruebas generadas.

## Evidencias de ejecución

### TP1

La validación manual informada utilizó GPT-6 Luna. Los casos anteriores son
un protocolo reproducible. Para registrar una nueva ejecución, anotá el modelo,
los modos, el prompt, las decisiones, las herramientas, los archivos afectados
y el resultado observado. Conservá el código de salida y la salida relevante
sin secretos. La prueba 8 queda como propuesta sin evidencia individual.

### TP2 · PrintScript

- [Tarea 1 · Arquitectura y módulos](evidence/tarea-1-analisis-arquitectura.md).
  Distingue repositorio, memoria, RAG e inferencia. Registra dos fragmentos
  utilizados de la página de sintaxis de Kotlin y observabilidad No-Op.
  No acredita por sí sola una recuperación RAG de ambas fuentes objetivo.
- [Tarea 2 · Diagnóstico de un fallo](evidence/tarea-2-bug-encontrado-y-arreglado.md).
  Documenta un pedido con evidencia insuficiente y la corrección del manejo
  de llamadas a herramientas en el agente.
- [Entregable 7 · Traza de Langfuse](evidence/entregable-7-langfuse.md).
  Registra una corrida instrumentada con Explorer, Researcher, llamadas
  al modelo y recuperación RAG.
- [Reflexión final](evidence/reflexion-final.md). Analiza dificultades reales,
  correcciones y mejoras pendientes.

El índice histórico se describió con 68 fragmentos. El contenido remoto puede
cambiar. Para reproducir el análisis, registrá las versiones de las fuentes,
el resultado del indexador y qué fragmentos se citaron.

## Seguridad y limitaciones

### Políticas de seguridad

- Las tools locales están confinadas al workspace.
- Se rechazan escapes `..`, rutas absolutas externas, symlinks de escape y archivos
  sensibles como `.env`.
- `run_command` usa `shell=False`, cwd confinado y timeout.
- Se bloquean comandos destructivos conocidos, wrappers, `git push`,
  `git reset --hard`, evaluación inline y argumentos con rutas externas.
- Plan mode y Supervision mode agregan aprobación humana, pero no relajan políticas.
- `PolicyPreflight` evalúa operaciones estructuradas antes de `apply_changes`.
- Las políticas se vuelven a aplicar al ejecutar tools o comandos.
- Los perfiles pueden agregar restricciones, nunca relajar reglas base.
- Los secretos se sanitizan antes de observabilidad.

Estas defensas no constituyen un sandbox fuerte del sistema operativo. Ejecutar
código no confiable requiere aislamiento externo adicional.

Usá sólo repositorios autorizados. Las consultas, fragmentos de código o trazas
pueden salir del equipo al usar proveedores externos. Revisá qué se comparte.
Git ignora `.env`, `.venv/` y `agent.config.yaml`. Otros YAML locales, los datos
de `.coding-agent/` y los archivos creados en las demos pueden aparecer en
`git status`. Verificalos antes de publicar.

### Limitaciones conocidas

- El chat del TP1 utiliza el harness directo y no compone automáticamente
  `MainAgent` ni los subagentes avanzados.
- Para el TP1, las file tools concretas siguen usando `workspace/`. Un
  workspace alternativo requiere una composición explícita coherente.
- `HashEmbeddingProvider` es determinista pero no ofrece embeddings semánticos de la
  calidad de un modelo entrenado.
- El índice JSON es auditable y adecuado para el TP, no para grandes volúmenes ni
  concurrencia distribuida.
- La exploración incremental usa tamaño y `mtime_ns`. Cambios que preserven ambos
  metadatos podrían requerir una exploración completa manual.
- El preflight sólo crea operaciones desde intención estructurada. No interpreta
  menciones en texto libre como acciones.
- La política de comandos reduce riesgos conocidos, pero no puede determinar el
  comportamiento interno de cualquier ejecutable permitido.
- La búsqueda web y las fuentes RAG URL requieren red y credenciales/configuración
  externas. Su disponibilidad no está garantizada.

- En PrintScript se corrigieron dos fallos de integración. El prompt necesitaba
  restringir los valores de `origin` y `BaseAgent` debía ejecutar las herramientas
  solicitadas antes de interpretar la respuesta JSON. La corrida de análisis
  no ejercitó el ciclo de implementación y pruebas con `ProgressMonitor`.

## Solución de problemas frecuentes

| Síntoma | Diagnóstico y acción |
|---|---|
| Falta el modelo o la API rechaza la solicitud | Revisá los nombres `OPENAI_API_KEY` y `OPENAI_MODEL` y el acceso del proyecto. No imprimas las claves. |
| Error de workspace vacío o inexistente | Quitá el valor vacío de la plantilla o usá una ruta absoluta existente. En TP1 usá la carpeta `workspace/` de este checkout. |
| Se carga otro proyecto o la escritura está denegada | Revisá `CODING_AGENT_CONFIG`, las variables de la terminal y los permisos. Volvé a iniciar TP1 con su comando dedicado. |
| No hay resultados web | Revisá conexión, clave de Tavily, permisos y límite de resultados. En TP2 verificá si la evidencia local ya bastaba. |
| No aparece Researcher o faltan citas | Verificá RAG activo, fuentes heredadas, archivo local, índice y que el pedido requiera investigación. |
| No hay trazas | Comprobá activación en el entorno, claves y host. La ejecución puede continuar con observabilidad No-Op. |
| Comando no encontrado en una ruta con espacios | Activá el entorno correcto. En Bash citá las rutas. Al construir comandos Python para `shlex.split()`, protegé cada argumento con `shlex.quote()`. |
| Pytest muestra una ruta antigua | Verificá el origen con `python -c "import tools.command_tools as t; print(t.__file__)"` en tu terminal. Para descartar bytecode anterior en Bash usá `PYTHONPYCACHEPREFIX="$(mktemp -d)" python -m pytest -q tests/test_command_tools.py`. |
| `ModuleNotFoundError: palindrome_demo` | Desde la raíz usá `python -m pytest -q -o pythonpath=workspace`. Desde `workspace/` usá `python -m pytest -q palindrome_demo/tests`. |
| Aparecen tests extra o módulos duplicados | Revisá las copias de demostración. Para módulos homónimos usá `--import-mode=importlib` y distinguí los resultados por directorio. |
