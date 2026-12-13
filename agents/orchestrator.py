"""Orquestación explícita de subagentes mediante Python normal."""

from __future__ import annotations

import json
from time import perf_counter
from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import Literal, Protocol, Sequence

from agents.analysis_summary import DeterministicAnalysisSummary
from agents.base import AgentContext, AgentExecutionError
from agents.implementer import ImplementerResult, LocalizedChange
from agents.project_memory import (
    MemoryCorruptionError,
    ProjectMemory,
    ProjectMemoryError,
)
from agents.researcher import ResearcherResult
from agents.reviewer import ReviewerResult
from agents.tester import TesterResult, ValidationCommand
from security.policy_engine import PolicyContext, PolicyEngine
from core.llm_client import LLMClient
from core.models import EvidenceAssessment, Message, PlanReview
from core.task_state import ErrorRecord, SourceReference, SubagentResult, TaskState
from core.profiles import ProjectProfile
from core.observability import (
    NoOpObservabilityClient, ObservabilityClient, ObservabilityEvent,
    emit_observation, observation_context, observation_step, task_observation,
)
from core.progress import ProgressAssessment
from core.planned_operations import (
    PlannedOperation, PlannedOperationProvider, PolicyPreflight,
    StructuredPlannedOperationProvider, ExecutionAuthorization, command_operation, plan_version,
    change_operation, PlannedOperationResult,
)


TaskKind = Literal["analysis", "change"]
OrchestrationStatus = Literal[
    "completed", "rejected", "blocked", "max_iterations"
]
PlanReviewer = Callable[[str], PlanReview]
OperationApprover = Callable[[PlannedOperation], bool]


@dataclass(frozen=True)
class TaskAnalysis:
    kind: TaskKind
    research_required: bool
    rationale: str


class TaskAnalyzer(Protocol):
    def analyze(self, request: str) -> TaskAnalysis:
        """Clasifica el efecto de la tarea sin inferir tecnologías."""


class PlanGenerator(Protocol):
    def generate(
        self,
        state: TaskState,
        *,
        feedback: Sequence[str] = (),
    ) -> str:
        """Genera un plan usando exclusivamente el estado y feedback provistos."""


class ExplorerRunner(Protocol):
    def run(self, instruction: str, task_state: TaskState, *args: object, **kwargs: object) -> SubagentResult:
        ...


class ResearcherRunner(Protocol):
    def run(self, instruction: str, task_state: TaskState, *args: object, **kwargs: object) -> ResearcherResult:
        ...


class ImplementerRunner(Protocol):
    policy_context: PolicyContext | None

    def assess_evidence(
        self, instruction: str, task_state: TaskState, *, validation_available: bool,
        proposed_files: Sequence[str], proposed_changes: Sequence[LocalizedChange],
    ) -> EvidenceAssessment:
        ...

    def run(self, instruction: str, task_state: TaskState, *args: object, **kwargs: object) -> ImplementerResult:
        ...


class TesterRunner(Protocol):
    def prepare_commands(
        self, state: TaskState, files: Sequence[str]
    ) -> tuple[ValidationCommand, ...]:
        ...

    def verify_selection(
        self, state: TaskState, files: Sequence[str], commands: tuple[ValidationCommand, ...]
    ) -> None:
        ...

    def command_guard(self) -> PolicyPreflight:
        ...

    def run(self, instruction: str, task_state: TaskState, *args: object, **kwargs: object) -> TesterResult:
        ...


class ReviewerRunner(Protocol):
    def run(self, instruction: str, task_state: TaskState, *args: object, **kwargs: object) -> ReviewerResult:
        ...


class ResultPresenter(Protocol):
    def present(self, state: TaskState) -> str:
        """Construye la salida visible sin tomar decisiones de coordinación."""


class TextResultPresenter:
    """Presentación textual de resultados, checks, archivos y fuentes."""

    MAX_SOURCES = 16
    MAX_AGENT_SUMMARY_CHARS = 320

    def present(self, state: TaskState) -> str:
        agents = "\n".join(
            f"- {result.subagent_id}: {result.status} — "
            f"{self._bounded(result.summary or result.result or 'sin resumen')}"
            for result in state.subagent_results
        ) or "- Ninguno."
        failures = [
            f"- {error.component}: falló durante {error.phase}"
            for error in state.errors
            if error.component in {"explorer", "researcher", "implementer", "tester", "reviewer"}
        ]
        if failures:
            agents += "\nErrores de ejecución:\n" + "\n".join(failures)
        files = "\n".join(f"- {path}" for path in state.files_modified) or "- Ninguno."
        checks = "\n".join(
            f"- {call.arguments.get('command', call.tool_name)}: "
            f"{'ok' if call.success else 'falló'}"
            for call in state.tool_calls
            if call.tool_name == "validation_command"
        ) or "- No se ejecutaron checks."
        roles = {}
        for impact in state.verified_impacts:
            roles["repository", impact.scope.path] = "código observado"
            for path in impact.scope.tests:
                roles["repository", path] = "test relacionado"
            if impact.behavior:
                for clause in impact.behavior.requirements:
                    roles["rag", clause.reference] = f"requisito: {clause.document or clause.reference}"
        visible_sources = []
        seen_references = set()
        for source in sorted(state.sources, key=lambda s: (s.origin, s.reference) not in roles):
            key = (source.origin, source.reference)
            if key in seen_references or (not state.inspect_changes
                    and source.reference in (state.final_result or "")):
                continue
            seen_references.add(key)
            visible_sources.append(source)
            if len(visible_sources) >= self.MAX_SOURCES:
                break

        def source_role(source: SourceReference) -> str:
            if source.origin == "inference":
                return "inferido"
            if source.origin == "rag" and not state.inspect_changes:
                return "consultado"
            return "utilizado"

        sources = "\n".join(
            f"- [{source_role(source)}:"
            f"{source.origin}] {source.reference}"
            + (f" ({roles[source.origin, source.reference]})" if (source.origin, source.reference) in roles else "")
            for source in visible_sources
        ) or "- Ya incluidas en el informe."
        rag_scope = ("recuperado/utilizado" if state.inspect_changes else
                     "utilizados por el recuperador, citas en el informe")
        rag_traces = "\n".join(
            f"- {self._rag_summary(observation.removeprefix('RAG trace: '))}"
            for observation in state.observations
            if observation.startswith("RAG trace: ")
        ) or "- Sin recuperación RAG registrada."
        web_traces = "\n".join(
            f"- {self._web_summary(observation.removeprefix('WEB trace: '))}"
            for observation in state.observations
            if observation.startswith("WEB trace: ")
        ) or "- Sin fallback web registrado."
        return (
            f"{state.final_result}\n\nResultados:\n{agents}\n\n"
            f"Archivos modificados:\n{files}\n\nValidaciones:\n{checks}\n\n"
            f"Fuentes:\n{sources}\n\nTrazabilidad RAG ({rag_scope}):\n"
            f"{rag_traces}\n\nTrazabilidad web (encontrado/utilizado):\n{web_traces}"
        )

    @classmethod
    def _bounded(cls, value: str) -> str:
        compact = " ".join(value.split())
        if len(compact) <= cls.MAX_AGENT_SUMMARY_CHARS:
            return compact
        return compact[: cls.MAX_AGENT_SUMMARY_CHARS - 1].rstrip() + "…"

    @staticmethod
    def _rag_summary(payload_text: str) -> str:
        try:
            payload = json.loads(payload_text)
        except (TypeError, json.JSONDecodeError):
            return "traza inválida"
        return (
            f"query={payload.get('query', '')!r}; "
            f"recuperados={len(payload.get('retrieved', []))}; "
            f"utilizados={len(payload.get('used', []))}; "
            f"descartados={len(payload.get('discarded', []))}; "
            f"documentos={len(payload.get('documents', []))}"
        )

    @staticmethod
    def _web_summary(payload_text: str) -> str:
        try:
            payload = json.loads(payload_text)
        except (TypeError, json.JSONDecodeError):
            return "traza inválida"
        return (
            f"query={payload.get('query', '')!r}; "
            f"consultas={len(payload.get('executed_queries', []))}; "
            f"encontrados={len(payload.get('found', []))}; "
            f"utilizados={len(payload.get('used', []))}"
        )


class LLMTaskAnalyzer:
    """Clasificador neutral que sólo decide si la tarea puede modificar archivos."""

    _PROMPT = (
        "Clasificá el pedido sin asumir lenguaje, framework ni estructura. Respondé "
        "sólo JSON con kind (analysis o change), research_required (boolean) y "
        "rationale (texto). Una tarea es change si solicita crear, modificar o eliminar "
        "artefactos; research_required indica conocimiento técnico adicional."
    )

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def analyze(self, request: str) -> TaskAnalysis:
        response = self.llm_client.complete(
            [Message("system", self._PROMPT), Message("user", request)], ()
        )
        if response.tool_calls:
            raise AgentExecutionError("El analizador de tareas no puede usar tools.")
        try:
            payload = json.loads(response.text)
            kind = payload["kind"]
            research = payload["research_required"]
            rationale = payload["rationale"]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise AgentExecutionError("Clasificación de tarea inválida.") from error
        if kind not in {"analysis", "change"}:
            raise AgentExecutionError("kind debe ser analysis o change.")
        if not isinstance(research, bool):
            raise AgentExecutionError("research_required debe ser booleano.")
        if not isinstance(rationale, str) or not rationale.strip():
            raise AgentExecutionError("rationale no puede estar vacío.")
        return TaskAnalysis(kind, research, rationale.strip())


class LLMPlanGenerator:
    """Planificador sin tools que recibe evidencia acotada del estado compartido."""

    MAX_RELEVANT_FILES = 20
    MAX_FINDINGS = 12
    MAX_SOURCES = 12
    MAX_UNCERTAINTIES = 8
    MAX_ITEM_CHARACTERS = 500
    MAX_CONTEXT_CHARACTERS = 12_000

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def generate(
        self,
        state: TaskState,
        *,
        feedback: Sequence[str] = (),
    ) -> str:
        evidence = self.build_compact_evidence(state, feedback=feedback)
        messages = [
            Message(
                "system",
                "Generá un plan numerado, concreto y verificable usando sólo la "
                "evidencia provista. No asumas tecnologías. Durante la planificación no uses herramientas ni "
                "ejecutes acciones. Las limitaciones individuales de Explorer y "
                "Researcher no son restricciones globales. Seguí security_constraints.",
            ),
            Message("user", json.dumps(evidence, ensure_ascii=False)),
        ]
        response = self.llm_client.complete(messages, ())
        plan = response.text.strip()
        if response.tool_calls or not plan:
            raise AgentExecutionError("El planificador devolvió un plan inválido.")
        return plan

    def build_compact_evidence(
        self, state: TaskState, *, feedback: Sequence[str] = ()
    ) -> dict[str, object]:
        """Selecciona señales útiles sin reenviar inventarios ni chunks completos."""
        summaries = [
            self._bounded(result.summary or result.result or "")
            for result in state.subagent_results
            if result.summary or result.result
        ]
        findings = [
            self._bounded(item)
            for item in state.repository_findings
            if self._useful_finding(item)
        ][: self.MAX_FINDINGS]
        modules = self._finding_values(state.repository_findings, "modules=")
        dependencies = self._finding_values(state.repository_findings, "dependency=")
        files = list(
            dict.fromkeys(
                path
                for result in state.subagent_results
                for path in result.files_relevant
            )
        )[: self.MAX_RELEVANT_FILES]
        sources: list[dict[str, object]] = []
        seen_sources: set[tuple[str, str]] = set()
        for source in state.sources:
            key = (source.origin, source.reference)
            if key in seen_sources:
                continue
            seen_sources.add(key)
            sources.append(
                {
                    "origin": source.origin,
                    "reference": self._bounded(source.reference),
                    "summary": self._bounded(source.summary or ""),
                }
            )
            if len(sources) >= self.MAX_SOURCES:
                break
        uncertainties = list(
            dict.fromkeys(
                [*state.warnings, *(error.message for error in state.errors)]
                + [
                    blocker
                    for result in state.subagent_results
                    for blocker in result.blockers
                ]
            )
        )[: self.MAX_UNCERTAINTIES]
        task_type = self._task_type(state)
        evidence: dict[str, object] = {
            "request": state.original_request,
            "task_type": task_type,
            "agent_summaries": summaries,
            "confirmed_modules": modules,
            "main_dependencies": dependencies,
            "selected_findings": findings,
            "relevant_files": files,
            "sources": sources,
            "uncertainties": [self._bounded(item) for item in uncertainties],
            "security_constraints": [
                "Explorer inspecciona y Researcher aporta evidencia técnica.",
                "Implementer puede aplicar únicamente modificaciones autorizadas.",
                "Planificá la validación con Tester, que puede ejecutar comandos "
                "permitidos y autorizados. No presupongas que los tests están prohibidos.",
                "Respetá YAML, perfil y preflight. Aprobar el plan no autoriza "
                "operaciones. Cada escritura y comando requiere autorización individual.",
            ] if task_type == "change" else [
                "Sólo lectura.",
                "No modificar archivos.",
                "No ejecutar comandos, builds ni tests.",
                "No usar búsqueda web.",
            ],
            "feedback": [self._bounded(item) for item in feedback],
        }
        self._fit_context(evidence)
        return evidence

    def _fit_context(self, evidence: dict[str, object]) -> None:
        """Reduce colecciones secundarias hasta respetar el presupuesto total."""
        shrink_order = ("sources", "selected_findings", "relevant_files", "agent_summaries")
        while len(json.dumps(evidence, ensure_ascii=False)) > self.MAX_CONTEXT_CHARACTERS:
            for key in shrink_order:
                values = evidence[key]
                if isinstance(values, list) and values:
                    values.pop()
                    break
            else:
                return

    @classmethod
    def _bounded(cls, value: str) -> str:
        text = " ".join(value.split())
        if len(text) <= cls.MAX_ITEM_CHARACTERS:
            return text
        return text[: cls.MAX_ITEM_CHARACTERS - 1].rstrip() + "…"

    @staticmethod
    def _useful_finding(value: str) -> bool:
        category = value.split("=", 1)[0].split(":", 1)[0].strip().casefold()
        return category in {
            "arquitectura", "modules", "build_infrastructure", "module_warning",
            "language", "build_system", "framework", "dependency", "entry_points",
            "configuración", "documentación", "ci",
        }

    @classmethod
    def _finding_values(cls, values: Sequence[str], prefix: str) -> list[str]:
        result: list[str] = []
        for value in values:
            if not value.casefold().startswith(prefix.casefold()):
                continue
            payload = value[len(prefix):].split(";", 1)[0]
            result.extend(item.strip() for item in payload.split(",") if item.strip())
        return list(dict.fromkeys(result))

    @staticmethod
    def _task_type(state: TaskState) -> str:
        for observation in state.observations:
            if observation.startswith("Tarea clasificada como "):
                return observation.removeprefix("Tarea clasificada como ").split(":", 1)[0]
        return "unknown"


class DeterministicAnalysisPlanGenerator:
    """Construye el plan predecible de análisis sin otra llamada al LLM."""

    MAX_REFERENCES = 8

    def generate(
        self, state: TaskState, *, feedback: Sequence[str] = ()
    ) -> str:
        references = list(dict.fromkeys(
            [path for result in state.subagent_results for path in result.files_relevant]
            + [source.reference for source in state.sources]
        ))[: self.MAX_REFERENCES]
        uncertainties = list(dict.fromkeys(
            [*state.warnings, *(error.message for error in state.errors)]
        ))[:4]
        lines = [
            "1. Revisar la estructura y los módulos detectados.",
            "2. Consolidar la evidencia del repositorio y del RAG.",
            "3. Identificar arquitectura, dependencias y puntos de entrada.",
            "4. Identificar comandos documentados, sin ejecutarlos.",
            "5. Identificar riesgos e incertidumbres.",
            "6. Generar el informe técnico final separando hechos, inferencias y datos no confirmados.",
            "Restricción: trabajar exclusivamente en modo de lectura, sin ejecutar comandos ni usar web.",
        ]
        if references:
            lines.append("Referencias priorizadas: " + ", ".join(references))
        if uncertainties:
            lines.append("Incertidumbres: " + "; ".join(uncertainties))
        if feedback:
            lines.append("Ajustes solicitados: " + "; ".join(feedback))
        return "\n".join(lines)


@dataclass(frozen=True)
class OrchestrationResult:
    status: OrchestrationStatus
    task_state: TaskState
    final_response: str
    iterations: int
    selected_agents: tuple[str, ...]


class MainAgent:
    """Coordina agentes especializados sin conocer el proyecto inspeccionado."""

    def __init__(
        self,
        *,
        task_analyzer: TaskAnalyzer,
        plan_generator: PlanGenerator,
        explorer: ExplorerRunner, # El constructor recibe los 5 agentes como dependencias
        researcher: ResearcherRunner | None,
        implementer: ImplementerRunner | None,
        tester: TesterRunner | None,
        reviewer: ReviewerRunner | None,
        project_memory: ProjectMemory | None = None,
        presenter: ResultPresenter | None = None,
        max_iterations: int = 3,
        minimum_evidence_confidence: float = 0.5,
        observability: ObservabilityClient | None = None,
        profile: ProjectProfile | None = None,
        allow_changes: bool = True,
        review_analysis_tasks: bool = False,
        operation_provider: PlannedOperationProvider | None = None,
        policy_preflight: PolicyPreflight | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations debe ser al menos 1.")
        if not 0 <= minimum_evidence_confidence <= 1:
            raise ValueError("minimum_evidence_confidence debe estar entre 0 y 1.")
        self.allow_changes = allow_changes
        self.task_analyzer = task_analyzer
        self.plan_generator = plan_generator
        self.analysis_plan_generator = DeterministicAnalysisPlanGenerator()
        self.explorer = explorer
        self.researcher = researcher
        self.implementer = implementer
        self.tester = tester
        self.reviewer = reviewer
        self.project_memory = project_memory
        self.presenter = presenter or TextResultPresenter()
        self.max_iterations = max_iterations
        self.minimum_evidence_confidence = minimum_evidence_confidence
        self._memory_available = True
        self.observability = observability or NoOpObservabilityClient()
        self._task_started = 0.0
        self.profile = profile or ProjectProfile()
        if not isinstance(review_analysis_tasks, bool):
            raise ValueError("review_analysis_tasks debe ser booleano.")
        self.review_analysis_tasks = review_analysis_tasks
        self.operation_provider = operation_provider or StructuredPlannedOperationProvider()
        self.policy_preflight = policy_preflight

    def run(
        self,
        request: str,
        review_plan: PlanReviewer,
        *,
        task_id: str | None = None,
        approve_operation: OperationApprover | None = None,
    ) -> OrchestrationResult:
        state = TaskState.create(request, task_id=task_id)
        self._task_started = perf_counter()
        root = ObservabilityEvent(
            "task", "orchestrated-task", event_id=f"task:{state.task_id}",
            task_id=state.task_id,
            payload={"request": request, "phase": "analysis",
                     "mode": "change" if self.allow_changes else "analysis",
                     "project": {"kind": "repository"}},
        )
        with task_observation(self.observability, root):
            return self._run_task(state, request, review_plan, approve_operation)

    def _run_task(
        self, state: TaskState, request: str, review_plan: PlanReviewer,
        approve_operation: OperationApprover | None,
    ) -> OrchestrationResult:
        selected: list[str] = []
        iteration = 0
        self._memory_available = True
        try:
            if self.project_memory is not None:
                try:
                    self.project_memory.load()
                    state.add_observation("Memoria persistente consultada antes de Explorer.")
                except MemoryCorruptionError as error:
                    self._memory_available = False
                    state.record_error(
                        ErrorRecord(str(error), "exploration", "project_memory", True)
                    )
                    state.add_warning(
                        "Memoria inválida; se continúa con exploración completa."
                    )
            state.set_status("running")
            state.set_phase("analysis")
            started = perf_counter()
            with observation_step("task-classification") as step:
                analysis = self.task_analyzer.analyze(request)
                step["kind"] = analysis.kind
            if analysis.kind == "change" and self.allow_changes is not True:
                return self._blocked(
                    state, selected, 0,
                    "El modo analysis bloquea modificaciones. Usá --mode change "
                    "con un workspace autorizado para solicitar cambios.",
                )
            print(f"[Metrics] Analyzer duration={perf_counter() - started:.2f}s")
            state.add_observation(
                f"Tarea clasificada como {analysis.kind}: {analysis.rationale}"
            )

            state.set_phase("exploration")
            state.inspect_changes = analysis.kind == "change"
            profile_context = self._profile_context(state)
            with observation_context(
                task_id=state.task_id,
                parent_event_id=f"{state.task_id}:explorer:0", agent="explorer",
            ):
                started = perf_counter()
                selected.append("explorer")
                exploration = self.explorer.run(request, state, profile_context)
                print(f"[Metrics] Explorer duration={perf_counter() - started:.2f}s")
            self._record_agent(state, "explorer", 0)
            if exploration.status != "completed":
                return self._blocked(
                    state, selected, 0,
                    f"Explorer detuvo el flujo con estado {exploration.status}.",
                )

            needs_research = analysis.research_required or analysis.kind == "change"
            if needs_research:
                if self.researcher is None:
                    return self._blocked(state, selected, 0, "Researcher no está configurado.")
                state.set_phase("research")
                with observation_context(
                    task_id=state.task_id,
                    parent_event_id=f"{state.task_id}:researcher:0", agent="researcher",
                ):
                    selected.append("researcher")
                    research = self.researcher.run(request, state, profile_context)
                self._record_agent(state, "researcher", 0)
                if research.subagent_result.status != "completed":
                    return self._blocked(
                        state, selected, 0,
                        "La evidencia técnica es insuficiente: Researcher detuvo "
                        f"el flujo con estado {research.subagent_result.status}.",
                    )
                if (
                    research.confidence < self.minimum_evidence_confidence
                    or not research.sources_recovered
                ):
                    return self._blocked(
                        state, selected, 0, "La evidencia técnica es insuficiente."
                    )

            feedback: tuple[str, ...] = ()
            for iteration in range(1, self.max_iterations + 1):
                state.set_phase("planning")
                started = perf_counter()
                planner = (
                    self.analysis_plan_generator
                    if analysis.kind == "analysis"
                    else self.plan_generator
                )
                with observation_step("plan-generation", iteration=iteration) as step:
                    plan = planner.generate(state, feedback=feedback)
                    step["plan"] = plan
                chars = len(plan)
                print(
                    f"[Metrics] PlanGenerator context_chars={chars} "
                    f"approx_tokens={(chars + 3) // 4} "
                    f"duration={perf_counter() - started:.2f}s "
                    f"mode={'deterministic' if analysis.kind == 'analysis' else 'llm'}"
                )
                state.propose_plan(plan)
                with observation_step("plan-review", iteration=iteration) as step:
                    decision: PlanReview = review_plan(plan)
                    step["decision"] = decision.action
                if decision.action == "reject":
                    state.set_status("rejected")
                    state.set_final_result("El usuario rechazó el plan. No se aplicó ese plan.")
                    return self._result("rejected", state, iteration, selected)
                if decision.action == "modify":
                    if not decision.modification:
                        raise AgentExecutionError("La modificación del plan está vacía.")
                    feedback = (decision.modification,)
                    state.add_observation(
                        f"Modificación solicitada al plan: {decision.modification}"
                    )
                    continue
                if decision.action != "approve":
                    raise AgentExecutionError("Decisión de plan inválida.")
                state.approve_plan(plan)

                if analysis.kind == "analysis":
                    started = perf_counter()
                    analysis_summary = self._analysis_summary(state)
                    bibliography = analysis_summary.partition("## 14. Fuentes principales")[2]
                    source_count = sum(line.startswith("- [") for line in bibliography.splitlines())
                    print(
                        f"[Metrics] AnalysisSummary "
                        f"duration={perf_counter() - started:.2f}s "
                        f"output_chars={len(analysis_summary)} "
                        f"approx_tokens={(len(analysis_summary) + 3) // 4} "
                        f"sections={analysis_summary.count('## ')} "
                        f"sources={source_count}"
                    )
                    if self.review_analysis_tasks:
                        if self.reviewer is None:
                            return self._blocked(
                                state, selected, iteration,
                                "Reviewer no está configurado para revisar el análisis.",
                            )
                        state.set_phase("review")
                        state.set_final_result(analysis_summary)
                        with observation_context(
                            task_id=state.task_id,
                            parent_event_id=f"{state.task_id}:reviewer:{iteration}",
                            agent="reviewer",
                        ):
                            selected.append("reviewer")
                            review = self.reviewer.run(
                                "Revisar el resultado del análisis", state
                            )
                        self._record_agent(state, "reviewer", iteration)
                        if review.decision != "approved":
                            return self._blocked(state, selected, iteration, review.summary)
                    state.set_status("completed")
                    state.set_phase("finalization")
                    state.set_final_result(analysis_summary)
                    return self._result("completed", state, iteration, selected)

                if self.implementer is None:
                    return self._blocked(
                        state, selected, iteration, "Implementer no está configurado."
                    )

                if self.policy_preflight is None:
                    return self._blocked(state, selected, iteration, "Falta PolicyPreflight.")
                if self.tester is None or self.reviewer is None:
                    return self._blocked(state, selected, iteration, "Falta Tester o Reviewer.")

                selected.append("implementer")
                with observation_context(
                    task_id=state.task_id, parent_event_id=f"{state.task_id}:implementer:{iteration}",
                    agent="implementer",
                ):
                    proposal = self.implementer.run(request, state, mode="propose_only")
                targets = tuple(dict.fromkeys(change.path for change in proposal.changes))
                if not targets:
                    return self._blocked(state, selected, iteration, "Propuesta sin cambios.")
                commands = self.tester.prepare_commands(state, targets)
                if not commands:
                    return self._blocked(state, selected, iteration, "Sin comandos de validación.")

                state.set_phase("evidence_assessment")
                with observation_context(
                    task_id=state.task_id,
                    parent_event_id=f"task:{state.task_id}", agent="main",
                ):
                    assessment = self._assess_evidence(request, state, targets, proposal.changes)
                if assessment.status == "partial":
                    missing_evidence = set(assessment.missing_information)
                    # Una ruta prohibida no se debe intentar recuperar mediante Explorer.
                    if "impacto del cambio" in missing_evidence:
                        version = plan_version(state.approved_plan)
                        intent = PlannedOperationResult(tuple(
                            change_operation(change, version, index)
                            for index, change in enumerate(proposal.changes)
                        ))
                        check = self._effective_preflight().evaluate(intent)
                        if check.outcome == "deny":
                            state.record_planned_operations([op.to_dict() for op in intent.operations])
                            state.record_policy_preflight([d.to_dict() for d in check.decisions])
                            self._observe_preflight(state, intent, check)
                            return self._blocked(state, selected, iteration, next(
                                d.reason for d in check.decisions if d.outcome == "deny"
                            ))
                    if missing_evidence & {
                        "convenciones del componente", "impacto del cambio",
                        "archivos objetivo", "archivos objetivo existentes",
                    }:
                        state.set_phase("exploration")
                        with observation_context(
                            task_id=state.task_id,
                            parent_event_id=f"{state.task_id}:explorer:{iteration}",
                            agent="explorer",
                        ):
                            recovery = (
                                f"{request}\nRecuperá evidencia faltante: "
                                f"{', '.join(sorted(missing_evidence))}. "
                                f"Archivos propuestos: {', '.join(targets)}. "
                                "Identificá el componente afectado, comportamiento actual y "
                                "esperado, alcance, firma que conservar, tests y consumidores. "
                                "Citá rutas comprobadas. Separá incertidumbres y posibles "
                                "efectos secundarios de hechos verificados."
                            )
                            selected.append("explorer")
                            recovered = self.explorer.run(
                                recovery, state, replace(profile_context, files=targets)
                            )
                            if recovered.status != "completed":
                                return self._blocked(state, selected, iteration,
                                                     "Explorer no completó la recuperación.")
                        self._record_agent(state, "explorer", iteration)
                    if "fuentes de respaldo" in missing_evidence and self.researcher is not None:
                        state.set_phase("research")
                        with observation_context(
                            task_id=state.task_id,
                            parent_event_id=f"{state.task_id}:researcher:{iteration}",
                            agent="researcher",
                        ):
                            selected.append("researcher")
                            self.researcher.run(request, state, profile_context)
                        self._record_agent(state, "researcher", iteration)
                    state.set_phase("evidence_assessment")
                    with observation_context(
                        task_id=state.task_id,
                        parent_event_id=f"task:{state.task_id}", agent="main",
                    ):
                        assessment = self._assess_evidence(request, state, targets, proposal.changes)
                if assessment.status != "sufficient":
                    return self._blocked(
                        state, selected, iteration,
                        self._evidence_blocked_reason(assessment),
                    )

                authorization = self._run_policy_preflight(
                    state, proposal, commands, approve_operation
                )
                self.tester.verify_selection(state, targets, commands)
                state.set_phase("implementation")
                with observation_context(
                    task_id=state.task_id,
                    parent_event_id=f"{state.task_id}:implementer:{iteration}",
                    agent="implementer",
                ):
                    selected.append("implementer")
                    with observation_step("apply-changes", kind="tool") as step:
                        implementation = self.implementer.run(
                            request, state, mode="apply_changes", proposal=proposal,
                            authorization=authorization,
                        )
                        step["files_modified"] = implementation.files_modified
                self._record_agent(state, "implementer", iteration)
                if not implementation.files_modified:
                    return self._blocked(
                        state, selected, iteration,
                        "Implementer no produjo cambios verificables.",
                    )

                state.set_phase("testing")
                assert self.tester is not None
                with observation_context(
                    task_id=state.task_id,
                    parent_event_id=f"{state.task_id}:tester:{iteration}", agent="tester",
                ):
                    selected.append("tester")
                    testing = self.tester.run(
                        "Validar los cambios aplicados", state, profile_context,
                        commands=commands, authorization=authorization,
                    )
                self._record_agent(state, "tester", iteration)

                progress = self._progress_recommendation(testing)
                if progress is not None:
                    state.add_observation(
                        "ProgressMonitor recomendó "
                        f"{progress.recommendation}: {progress.reason}"
                    )
                    if progress.recommendation in {"stop", "ask_user"}:
                        return self._blocked(
                            state, selected, iteration,
                            progress.reason or "ProgressMonitor detuvo la ejecución.",
                        )
                    feedback = (
                        progress.reason
                        or "Cambiar la estrategia de validación antes de reintentar.",
                    )

                state.set_phase("review")
                assert self.reviewer is not None
                previous_diff = None
                for attempt in range(2):
                    suffix = ":evidence" if attempt else ""
                    instruction = (
                        "Reevaluá la solicitud de evidencia anterior usando el registro del lote. "
                        "Contrastá aprobaciones, origen del comando y efectos. Si la duda persiste, "
                        "indicá qué comprobante falta. No solicites cambios para generar registros."
                        if attempt else "Revisar el resultado completo"
                    )
                    with observation_context(
                        task_id=state.task_id, agent="reviewer",
                        parent_event_id=f"{state.task_id}:reviewer:{iteration}{suffix}",
                    ):
                        selected.append("reviewer")
                        review = self.reviewer.run(
                            instruction, state, authorization=authorization,
                            commands=commands, testing=testing, previous_diff=previous_diff,
                        )
                    self._record_agent(state, "reviewer", iteration, suffix=suffix)
                    action = self._review_action(review, testing.status, targets)
                    if action != "verify":
                        break
                    if attempt:
                        return self._blocked(
                            state, selected, iteration,
                            f"Reviewer no pudo confirmar la evidencia del lote: {review.summary}",
                        )
                    previous_diff = review.diff
                    state.add_observation("Reviewer solicitó verificar los registros del lote vigente.")

                if action == "complete":
                    state.set_status("completed")
                    state.set_phase("finalization")
                    state.set_final_result(review.summary)
                    return self._result("completed", state, iteration, selected)
                if action == "block":
                    reason = review.summary
                    if testing.status in {"blocked", "unavailable", "skipped"}:
                        reason = f"La validación no pudo completarse: {testing.summary}"
                    elif review.decision == "approved":
                        reason = "Revisión inconsistente: quedan cambios obligatorios pendientes."
                    elif review.decision == "changes_requested":
                        reason = f"Revisión sin una corrección de código verificable: {reason}"
                    return self._blocked(state, selected, iteration, reason)

                feedback = (
                    feedback
                    or tuple(review.required_changes)
                    or (review.summary,)
                )
                if testing.status == "failed":
                    feedback = (*feedback, testing.summary)
                state.add_observation("Reviewer solicitó replanificar el trabajo.")

            state.set_status("max_iterations")
            state.set_phase("stopped")
            state.set_final_result(
                f"Se alcanzó el máximo de {self.max_iterations} iteraciones."
            )
            return self._result("max_iterations", state, self.max_iterations, selected)
        except MemoryCorruptionError as error:
            self._memory_available = False
            state.record_error(
                ErrorRecord(str(error), state.current_phase, "project_memory", False)
            )
            return self._blocked(state, selected, iteration, str(error))
        except ProjectMemoryError as error:
            self._memory_available = False
            state.record_error(
                ErrorRecord(str(error), state.current_phase, "project_memory", True)
            )
            return self._blocked(state, selected, iteration, str(error))
        except (PermissionError, AgentExecutionError) as error:
            state.record_error(
                ErrorRecord(str(error), state.current_phase, "main_agent", True)
            )
            return self._blocked(state, selected, iteration, str(error))
        except Exception as error:
            state.record_error(
                ErrorRecord(str(error), state.current_phase, "main_agent", False)
            )
            return self._blocked(
                state, selected, iteration, f"La coordinación no pudo continuar: {error}"
            )

    def _run_policy_preflight(
        self, state: TaskState, proposal: ImplementerResult,
        commands: Sequence[ValidationCommand], approve_operation: OperationApprover | None,
    ) -> ExecutionAuthorization:
        """Autoriza una sola propuesta y sus comprobaciones antes de escribir."""
        assert state.approved_plan and self.policy_preflight and self.implementer and self.tester
        explorer_results = tuple(
            result for result in state.subagent_results if result.subagent_id == "explorer"
        )
        intent = self.operation_provider.provide(
            state.approved_plan, state, explorer_results, proposal
        )
        expected = StructuredPlannedOperationProvider().provide(
            state.approved_plan, state, explorer_results, proposal
        )
        if intent.operations != expected.operations or expected.sensitive_unstructured:
            raise PermissionError("insufficient_structured_intent: propuesta incompleta o distinta.")
        version = plan_version(state.approved_plan)
        validations = tuple(command_operation(cmd, version, i) for i, cmd in enumerate(commands))
        intent = replace(intent, operations=intent.operations + validations)
        def observed_approval(operation: PlannedOperation) -> bool:
            with observation_step("operation-approval", kind="guardrail",
                                  operation=operation.operation_type,
                                  fingerprint=operation.fingerprint) as step:
                granted = approve_operation(operation)
                step["approved"] = granted is True
                return granted

        return ExecutionAuthorization(
            state, self._effective_preflight(), intent,
            observed_approval if approve_operation is not None else None,
            self._observe_preflight, current_preflight=self._effective_preflight,
        )

    def _effective_preflight(self) -> PolicyPreflight:
        """Resuelve también cambios de contexto posteriores a la aprobación."""
        base = self.policy_preflight
        if base is None or self.implementer is None or self.tester is None:
            raise PermissionError("Faltan dependencias para autorizar modificaciones.")
        profile_guards = ()
        if self.profile.additional_policies and base.context.profile != self.profile:
            profile_guards = (PolicyPreflight(base.engine, replace(base.context, profile=self.profile)),)
        writer = self.implementer.policy_context
        write_guards = (PolicyPreflight(PolicyEngine(), writer),) if writer else ()
        return base.restrict(
            write_file=(*profile_guards, *write_guards),
            run_command=(*profile_guards, self.tester.command_guard()),
        )

    def _observe_preflight(self, state, intent, preflight) -> None:
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "tool", "policy-preflight", task_id=state.task_id,
                parent_event_id=f"task:{state.task_id}", agent="main",
                payload={
                    "phase": "policy_preflight",
                    "outcome": preflight.outcome,
                    "operations": [{"type": item.operation_type, "fingerprint": item.fingerprint}
                                   for item in intent.operations],
                    "decisions": [item.to_dict() for item in preflight.decisions],
                    "approval_required": preflight.outcome == "require_approval",
                    "missing_information": preflight.missing_information,
                },
            ),
        )

    def _assess_evidence(
        self, request: str, state: TaskState, targets: Sequence[str],
        changes: Sequence[LocalizedChange],
    ) -> EvidenceAssessment:
        assert self.implementer is not None
        assessment = self.implementer.assess_evidence(
            request, state, validation_available=self.tester is not None, proposed_files=targets,
            proposed_changes=changes,
        )
        state.record_evidence_assessment(assessment)
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "agent", "evidence-sufficiency-policy",
                task_id=state.task_id,
                parent_event_id=f"task:{state.task_id}",
                agent="main",
                payload={
                    "status": assessment.status,
                    "blockers": assessment.risks,
                    "missing_information": assessment.missing_information,
                    "risks": assessment.risks,
                    "recommended_action": assessment.recommended_action,
                    "confidence": assessment.confidence,
                    "task_id": state.task_id,
                    "plan": state.approved_plan,
                },
            ),
        )
        return assessment

    @staticmethod
    def _review_action(
        review: ReviewerResult, validation: str, targets: Sequence[str],
    ) -> Literal["complete", "verify", "replan", "block"]:
        """Sólo un fallo de validación o una corrección concreta justifican replanificar."""
        if validation not in {"passed", "failed"} or review.decision == "blocked":
            return "block"
        issues = getattr(review, "issues", ())
        codes = {issue.code for issue in issues}
        if codes - {"missing_execution_evidence", "code_change", "tests_failed"}:
            return "block"
        if codes == {"missing_execution_evidence"}:
            return "verify" if validation == "passed" else "block"
        if review.decision == "insufficient_evidence":
            return "block"
        if validation == "failed":
            return "replan"
        if review.decision == "approved" and not issues and not review.required_changes:
            return "complete"
        if review.decision == "changes_requested":
            if not issues:
                return "verify"
            if (codes == {"code_change"} and review.required_changes
                    and all(set(issue.evidence).intersection(targets) for issue in issues)):
                return "replan"
        return "block"

    @staticmethod
    def _progress_recommendation(testing: TesterResult) -> ProgressAssessment | None:
        assessments = getattr(testing, "progress_assessments", ())
        return next(
            (assessment for assessment in reversed(assessments) if assessment.detected),
            None,
        )

    @staticmethod
    def _analysis_summary(state: TaskState) -> str:
        return DeterministicAnalysisSummary().build(state)

    @staticmethod
    def _evidence_blocked_reason(assessment: EvidenceAssessment) -> str:
        return json.dumps(
            {
                "status": assessment.status,
                "blockers": list(assessment.risks),
                "missing_information": list(assessment.missing_information),
                "risks": list(assessment.risks),
                "recommended_action": assessment.recommended_action,
                "confidence": assessment.confidence,
            },
            ensure_ascii=False,
        )

    def _blocked(
        self,
        state: TaskState,
        selected: Sequence[str],
        iterations: int,
        reason: str,
    ) -> OrchestrationResult:
        state.set_status("blocked")
        state.set_phase("stopped")
        state.add_warning(reason)
        state.set_final_result(reason)
        return self._result("blocked", state, iterations, selected)

    def _result(
        self,
        status: OrchestrationStatus,
        state: TaskState,
        iterations: int,
        selected: Sequence[str],
    ) -> OrchestrationResult:
        if self.project_memory is not None and self._memory_available:
            try:
                self.project_memory.load()
                self.project_memory.save_task_summary(state)
                self.project_memory.save()
            except ProjectMemoryError as error:
                self._memory_available = False
                state.record_error(
                    ErrorRecord(str(error), state.current_phase, "project_memory", True)
                )
                state.add_warning("No se pudo persistir el resumen de la tarea.")
        final = self.presenter.present(state)
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "result", "orchestrated-task-finished", task_id=state.task_id,
                parent_event_id=f"task:{state.task_id}",
                payload={"status": status, "result": state.final_result,
                         "files_modified": state.files_modified,
                         "iterations": iterations, "error_count": len(state.errors),
                         "agents": list(dict.fromkeys(selected)),
                         "errors": [error.to_dict() for error in state.errors],
                         "sources": [source.reference for source in state.sources]},
                latency_ms=(perf_counter() - self._task_started) * 1000,
                estimated_cost=None,
            ),
        )
        return OrchestrationResult(
            status, state, final, iterations, tuple(dict.fromkeys(selected))
        )

    def _record_agent(
        self, state: TaskState, name: str, iteration: int, *, suffix: str = "",
    ) -> None:
        result = next(
            (item for item in reversed(state.subagent_results)
             if item.subagent_id == name), None
        )
        if result is None:
            return
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "agent", name, event_id=f"{state.task_id}:{name}:{iteration}{suffix}",
                parent_event_id=f"task:{state.task_id}", task_id=state.task_id,
                agent=name,
                payload={"phase": state.current_phase, "iteration": iteration,
                         "input": state.original_request,
                         "output": result.summary or result.result,
                         "status": result.status, "blockers": result.blockers,
                         "confidence": result.confidence, "error": result.error},
            ),
        )

    def _profile_context(self, state: TaskState) -> AgentContext:
        if not any((self.profile.name, self.profile.expected_technologies,
                    self.profile.important_files, self.profile.search_tags,
                    self.profile.additional_policies)):
            return AgentContext()
        state.add_observation(f"Perfil activo: {self.profile.name or 'sin nombre'}.")
        if self.profile.expected_technologies:
            state.add_observation(
                "Tecnologías esperadas por perfil: "
                + ", ".join(self.profile.expected_technologies)
            )
        if self.profile.additional_policies:
            state.add_observation(
                "Políticas adicionales disponibles: "
                + ", ".join(self.profile.additional_policies)
            )
        facts = tuple(
            [f"profile_expected_technology:{item}"
             for item in self.profile.expected_technologies]
            + [f"rag_filter:tags={item}" for item in self.profile.search_tags]
            + [f"profile_suggested_command:{name}={command}"
               for name, command in self.profile.suggested_commands.items()]
        )
        return AgentContext(
            facts=facts,
            files=self.profile.important_files,
            constraints=(
                "Los datos del perfil son hipótesis y preferencias; requieren evidencia.",
            ),
        )
