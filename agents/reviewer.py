"""Reviewer genérico basado en diff, evidencia, alcance y validaciones previas."""

from __future__ import annotations

import json
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence, get_args

from agents.base import AgentContext, AgentExecutionError, AgentInput, BaseAgent
from agents.tester import TesterResult, ValidationCommand
from core.planned_operations import ExecutionAuthorization
from core.llm_client import LLMClient
from core.models import Message
from core.task_state import SourceReference, SubagentResult, TaskState
from security.process_environment import local_process_env
from tools.registry import ToolRegistry


ReviewDecision = Literal[
    "approved", "changes_requested", "blocked", "insufficient_evidence"
]
ReviewSeverity = Literal["none", "low", "medium", "high", "critical"]
SEVERITY_ORDER: dict[ReviewSeverity, int] = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}
MAX_DIFF_CHARACTERS = 40_000


REVIEWER_SYSTEM_PROMPT = """Sos Reviewer, un revisor técnico independiente del lenguaje.
Evaluá sólo el pedido, plan, arquitectura, convenciones, diff, alcance, fuentes y
validaciones provistos. No agregues reglas propias de un ecosistema. Identificá
cambios innecesarios, riesgos, regresiones y evidencia faltante. No modifiques
archivos ni solicites tools. No apruebes sólo porque pasaron las validaciones.
En el registro del lote, vinculá operaciones, preflight, aprobaciones individuales y
efectos por fingerprint y versión del plan. Aprobar el plan no autoriza operaciones.
policy_preflight refleja el resultado final. approval_required=false puede indicar
que ya se aprobó. Sólo policy_approvals acredita las aprobaciones individuales.
agent_configuration es un origen válido cuando el registro verifica el comando
contra la configuración efectiva y las políticas. No exijas además documentación
en el repositorio. Una ejecución exitosa por sí sola no demuestra autorización."""


class ReviewFormatError(AgentExecutionError):
    """Error reparable del contrato JSON sin incluir la respuesta del modelo."""


@dataclass(frozen=True)
class DiffSnapshot:
    patch: str
    files: tuple[str, ...]
    available: bool = True
    error: str | None = None


class DiffProvider(ABC):
    """Proveedor de diff de sólo lectura."""

    @abstractmethod
    def get_diff(self, modified_files: Sequence[str]) -> DiffSnapshot:
        """Obtiene el diff limitado a archivos declarados como modificados."""


class GitDiffProvider(DiffProvider):
    """Obtiene un diff sin hooks, shell ni operaciones mutadoras."""

    def __init__(
        self,
        repository_root: str | Path,
        *,
        timeout_seconds: float = 10.0,
        max_characters: int = MAX_DIFF_CHARACTERS,
    ) -> None:
        root = Path(repository_root).resolve()
        if not root.is_dir():
            raise ValueError("repository_root debe ser un directorio existente.")
        self._root = root
        self._timeout = timeout_seconds
        self._max_characters = max_characters

    def get_diff(self, modified_files: Sequence[str]) -> DiffSnapshot:
        if not modified_files:
            return DiffSnapshot("", ())
        try:
            completed = subprocess.run(
                ["git", "--literal-pathspecs", "-c", "core.fsmonitor=false", "diff",
                 "--no-ext-diff", "--no-textconv", "--no-color", "--", *modified_files],
                cwd=self._root,
                env=local_process_env(),
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return DiffSnapshot("", tuple(modified_files), False, str(error))
        if completed.returncode != 0:
            return DiffSnapshot(
                "", tuple(modified_files), False,
                completed.stderr.strip() or "git diff falló."
            )
        patch = completed.stdout
        if len(patch) > self._max_characters:
            patch = patch[: self._max_characters] + "\n… [diff truncado]"
        return DiffSnapshot(patch, tuple(modified_files))


@dataclass(frozen=True)
class ReviewIssue:
    code: str
    message: str
    severity: ReviewSeverity
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.severity not in SEVERITY_ORDER:
            raise ValueError("severity inválida.")
        if not self.code.strip() or not self.message.strip() or not self.evidence:
            raise ValueError("Cada issue requiere código, mensaje y evidencia.")


@dataclass(frozen=True)
class ReviewerResult:
    decision: ReviewDecision
    summary: str
    issues: tuple[ReviewIssue, ...]
    severity: ReviewSeverity
    required_changes: tuple[str, ...]
    optional_suggestions: tuple[str, ...]
    confidence: float
    diff: DiffSnapshot
    subagent_result: SubagentResult


class ReviewerAgent(BaseAgent):
    """Revisa el resultado completo sin modificar archivos ni ejecutar validaciones."""

    _OUTPUT_INSTRUCTION = f"""Respondé sólo con un objeto JSON, sin Markdown ni tools.
Estas siete claves son obligatorias. Usá los valores literales sin traducir.
- decision: texto, uno de {", ".join(get_args(ReviewDecision))}.
- summary: texto no vacío con la conclusión de la revisión.
- severity: texto, uno de {", ".join(SEVERITY_ORDER)}.
- issues: lista de objetos. Cada uno requiere code y message (textos no vacíos),
  severity (mismos valores que arriba) y evidence (lista no vacía de textos no vacíos).
- required_changes: lista de textos no vacíos.
- optional_suggestions: lista de textos no vacíos.
- confidence: número entre 0 y 1 inclusive.
Usá [] para las listas sin elementos a nivel superior. No inventes evidencia.
Para pedir comprobantes del lote usá issues[].code=missing_execution_evidence.
Ante una infracción de seguridad usá security_violation y decision=blocked.
Para modificar código usá code_change, citá la ruta afectada en evidence e indicá
la corrección concreta en required_changes. No pidas editar para aportar registros."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        diff_provider: DiffProvider,
        name: str = "reviewer",
    ) -> None:
        super().__init__(
            name=name,
            role="Evidence-based Change Reviewer",
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            allowed_tools=(),
            llm_client=llm_client,
        )
        self.diff_provider = diff_provider

    def specialization_prompt(self) -> str:
        return "No apruebes si falta evidencia o si Tester no ejecutó checks confiables."

    def run(
        self,
        instruction: str,
        task_state: TaskState,
        context: AgentContext | None = None,
        available_tools: ToolRegistry | None = None,
        *,
        authorization: ExecutionAuthorization | None = None,
        commands: Sequence[ValidationCommand] = (),
        testing: TesterResult | None = None,
        previous_diff: DiffSnapshot | None = None,
    ) -> ReviewerResult:
        with self._error_guard(task_state, action="revisar"):
            modified = task_state.files_modified
            diff = self.diff_provider.get_diff(modified)
            if previous_diff is not None and diff != previous_diff:
                raise AgentExecutionError("El diff cambió durante la recuperación de evidencia.")
            prerequisite = self._prerequisite_issue(task_state, diff)
            if prerequisite is not None:
                return self._finish_without_llm(
                    task_state, instruction, diff, prerequisite
                )

            deterministic = self._deterministic_issues(task_state, diff)
            evidence = None
            if task_state.inspect_changes or task_state.planned_operations or authorization:
                if authorization is None or testing is None:
                    raise AgentExecutionError("Reviewer requiere registros vigentes de autorización y Tester.")
                evidence = authorization.review_evidence(task_state, commands, testing)
            messages = self._build_review_context(instruction, task_state, context, diff, evidence)
            parsed = self._request_review(messages)
            if authorization is not None and testing is not None:
                if evidence != authorization.review_evidence(task_state, commands, testing):
                    raise AgentExecutionError("Cambió la evidencia durante la revisión.")
            issues = tuple((*deterministic, *parsed["issues"]))
            decision = self._enforce_decision(parsed["decision"], issues, task_state)
            required = tuple(
                dict.fromkeys(
                    (*parsed["required_changes"], *(issue.message for issue in deterministic))
                )
            )
            severity = self._max_severity(issues, parsed["severity"])
            summary = parsed["summary"]
            return self._finish(
                task_state,
                instruction,
                diff,
                decision,
                summary,
                issues,
                severity,
                required,
                parsed["optional_suggestions"],
                parsed["confidence"],
            )

    @staticmethod
    def _prerequisite_issue(
        state: TaskState, diff: DiffSnapshot
    ) -> ReviewIssue | None:
        if not state.approved_plan:
            return ReviewIssue(
                "missing_plan", "No existe un plan aprobado para comparar.",
                "high", ("TaskState.approved_plan",)
            )
        if not state.files_modified:
            return ReviewIssue(
                "missing_changes", "No hay archivos modificados para revisar.",
                "medium", ("TaskState.files_modified",)
            )
        if not diff.available or not diff.patch.strip():
            return ReviewIssue(
                "missing_diff", "El diff no está disponible para la revisión.",
                "high", (diff.error or "Diff vacío",)
            )
        explorer = any(
            result.subagent_id == "explorer" and result.files_relevant
            for result in state.subagent_results
        )
        research = any(
            result.subagent_id == "researcher"
            and result.status == "completed"
            and result.sources
            for result in state.subagent_results
        )
        tester = any(result.subagent_id == "tester" for result in state.subagent_results)
        if not explorer or not research or not tester or not state.sources:
            missing = ", ".join(
                name
                for name, present in (
                    ("Explorer", explorer), ("Researcher", research),
                    ("Tester", tester), ("fuentes", bool(state.sources))
                )
                if not present
            )
            return ReviewIssue(
                "insufficient_evidence",
                f"Falta evidencia obligatoria: {missing}.",
                "high",
                ("TaskState.subagent_results", "TaskState.sources"),
            )
        return None

    @staticmethod
    def _deterministic_issues(
        state: TaskState, diff: DiffSnapshot
    ) -> tuple[ReviewIssue, ...]:
        issues: list[ReviewIssue] = []
        explorer_scope = {
            path
            for result in state.subagent_results
            if result.subagent_id == "explorer"
            for path in result.files_relevant
        }
        implementer_scope = {
            path
            for result in state.subagent_results
            if result.subagent_id == "implementer"
            for path in result.files_relevant
        }
        outside = tuple(path for path in state.files_modified if path not in explorer_scope)
        if outside:
            issues.append(
                ReviewIssue(
                    "out_of_scope",
                    "Hay archivos modificados fuera del alcance identificado por Explorer.",
                    "high",
                    outside,
                )
            )
        unrelated = tuple(
            path
            for path in state.files_modified
            if path in explorer_scope and path not in implementer_scope
        )
        if unrelated:
            issues.append(
                ReviewIssue(
                    "unrelated_files",
                    "Hay archivos modificados que Implementer no declaró necesarios.",
                    "medium",
                    unrelated,
                )
            )
        diff_missing = tuple(path for path in state.files_modified if path not in diff.files)
        if diff_missing:
            issues.append(
                ReviewIssue(
                    "diff_scope_mismatch",
                    "El diff no cubre todos los archivos registrados como modificados.",
                    "high",
                    diff_missing,
                )
            )
        tester_results = tuple(
            result for result in state.subagent_results if result.subagent_id == "tester"
        )
        latest = tester_results[-1]
        if latest.status == "failed":
            issues.append(
                ReviewIssue(
                    "tests_failed", "Tester informó validaciones fallidas.",
                    "high", latest.findings or (latest.summary or "Tester failed",)
                )
            )
        elif latest.status in {"blocked", "unavailable", "skipped"}:
            issues.append(
                ReviewIssue(
                    "validation_incomplete",
                    f"La validación terminó con estado {latest.status}.",
                    "high", latest.blockers or (latest.summary or latest.status,)
                )
            )
        return tuple(issues)

    def _build_review_context(
        self,
        instruction: str,
        state: TaskState,
        context: AgentContext | None,
        diff: DiffSnapshot,
        evidence: dict | None,
    ) -> list[Message]:
        agent_summaries = [
            {
                "agent": result.subagent_id,
                "status": result.status,
                "summary": result.summary,
                "findings": list(result.findings),
                "files_relevant": list(result.files_relevant),
                "blockers": list(result.blockers),
                "confidence": result.confidence,
            }
            for result in state.subagent_results
        ]
        if evidence is not None:
            execution = f"Registro del lote: {json.dumps(evidence, ensure_ascii=False)}"
        else:
            checks = [call.to_dict() for call in state.tool_calls if call.tool_name == "validation_command"]
            execution = f"Checks ejecutados: {json.dumps(checks, ensure_ascii=False)}"
        selected = context or AgentContext()
        facts = (
            f"Pedido original: {state.original_request}",
            f"Plan aprobado: {state.approved_plan}",
            f"Arquitectura y convenciones: {json.dumps(state.repository_findings, ensure_ascii=False)}",
            f"Archivos modificados: {json.dumps(state.files_modified, ensure_ascii=False)}",
            f"Diff: {diff.patch}",
            f"Resultados de subagentes: {json.dumps(agent_summaries, ensure_ascii=False)}",
            f"Fuentes: {json.dumps([source.to_dict() for source in state.sources], ensure_ascii=False)}",
            execution,
        )
        return self.build_context(
            AgentInput(
                instruction,
                state.task_id,
                AgentContext(
                    facts=(*selected.facts, *facts),
                    sources=selected.sources,
                    files=state.files_modified,
                    constraints=(
                        *selected.constraints,
                        "No introducir reglas que no estén en las convenciones provistas.",
                    ),
                ),
            )
        )

    def _request_review(self, messages: list[Message]) -> dict[str, object]:
        """Reutiliza la revisión original sin volver a leer Git ni ejecutar herramientas."""
        for attempt in range(self._MAX_OUTPUT_ATTEMPTS):
            response = self.llm_client.complete(messages, ())
            if response.tool_calls:
                raise AgentExecutionError("Reviewer no puede solicitar tools.")
            try:
                return self._parse_response(response.text)
            except ReviewFormatError as error:
                if attempt + 1 == self._MAX_OUTPUT_ATTEMPTS:
                    raise ReviewFormatError(f"Reviewer agotó la reparación. {error}") from error
                messages = [*messages, Message(
                    "user", f"Formato inválido: {error} Devolvé el objeto JSON completo "
                    "según el contrato de Reviewer, usando únicamente la evidencia original."
                )]
        raise AgentExecutionError("Se agotaron los intentos de revisión.")

    @staticmethod
    def _parse_response(text: str) -> dict[str, object]:
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, TypeError) as error:
            raise ReviewFormatError("Reviewer devolvió JSON inválido.") from error
        if not isinstance(payload, dict):
            raise ReviewFormatError("La respuesta de Reviewer debe ser un objeto.")
        decision = payload.get("decision")
        severity = payload.get("severity")
        confidence = payload.get("confidence")
        if "decision" not in payload:
            raise ReviewFormatError("Falta el campo obligatorio 'decision' de Reviewer.")
        if not isinstance(decision, str):
            raise ReviewFormatError("El campo 'decision' de Reviewer debe ser texto.")
        if decision not in get_args(ReviewDecision):
            raise ReviewFormatError(
                "Valor no permitido para 'decision'. Opciones: " + ", ".join(get_args(ReviewDecision))
            )
        if not isinstance(severity, str) or severity not in SEVERITY_ORDER:
            raise ReviewFormatError("severity de Reviewer inválida.")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ReviewFormatError("confidence de Reviewer inválida.")
        summary = payload.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ReviewFormatError("summary de Reviewer no puede estar vacío.")
        issues = ReviewerAgent._parse_issues(payload.get("issues"))
        required = ReviewerAgent._text_list(payload, "required_changes")
        optional = ReviewerAgent._text_list(payload, "optional_suggestions")
        return {
            "decision": decision,
            "summary": summary.strip(),
            "issues": issues,
            "severity": severity,
            "required_changes": required,
            "optional_suggestions": optional,
            "confidence": float(confidence),
        }

    @staticmethod
    def _parse_issues(value: object) -> tuple[ReviewIssue, ...]:
        if not isinstance(value, list):
            raise ReviewFormatError("issues debe ser una lista.")
        issues = []
        for index, item in enumerate(value):
            location = f"issues[{index}]"
            if not isinstance(item, dict):
                raise ReviewFormatError(f"{location} debe ser un objeto.")
            for name in ("code", "message"):
                if not isinstance(item.get(name), str) or not item[name].strip():
                    raise ReviewFormatError(f"{location}.{name} debe ser texto no vacío.")
            severity = item.get("severity")
            if not isinstance(severity, str) or severity not in SEVERITY_ORDER:
                raise ReviewFormatError(f"{location}.severity inválida.")
            evidence = item.get("evidence")
            if not isinstance(evidence, list) or not evidence or not all(
                isinstance(entry, str) and entry.strip() for entry in evidence
            ):
                raise ReviewFormatError(f"{location}.evidence requiere una lista no vacía de textos.")
            issues.append(ReviewIssue(item["code"], item["message"], severity, tuple(evidence)))
        return tuple(issues)

    @staticmethod
    def _text_list(payload: Mapping[str, object], name: str) -> tuple[str, ...]:
        value = payload.get(name)
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ReviewFormatError(f"{name} debe ser una lista de textos.")
        return tuple(item.strip() for item in value)

    @staticmethod
    def _enforce_decision(
        proposed: object,
        issues: Sequence[ReviewIssue],
        state: TaskState,
    ) -> ReviewDecision:
        codes = {issue.code for issue in issues}
        if proposed == "blocked" or "security_violation" in codes:
            return "blocked"
        if proposed == "insufficient_evidence":
            return "insufficient_evidence"
        if "validation_incomplete" in codes:
            latest = next(
                result for result in reversed(state.subagent_results)
                if result.subagent_id == "tester"
            )
            return "blocked" if latest.status == "blocked" else "insufficient_evidence"
        if codes:
            return "changes_requested"
        return proposed  # type: ignore[return-value]

    @staticmethod
    def _max_severity(
        issues: Sequence[ReviewIssue], proposed: object
    ) -> ReviewSeverity:
        severities = [issue.severity for issue in issues]
        if proposed in SEVERITY_ORDER:
            severities.append(proposed)  # type: ignore[arg-type]
        return max(severities, key=SEVERITY_ORDER.get) if severities else "none"  # type: ignore[arg-type]

    def _finish_without_llm(
        self,
        state: TaskState,
        instruction: str,
        diff: DiffSnapshot,
        issue: ReviewIssue,
    ) -> ReviewerResult:
        decision: ReviewDecision = (
            "blocked" if issue.code == "missing_plan" else "insufficient_evidence"
        )
        return self._finish(
            state, instruction, diff, decision, issue.message, (issue,),
            issue.severity, (issue.message,), (), 0.0
        )

    def _finish(
        self,
        state: TaskState,
        instruction: str,
        diff: DiffSnapshot,
        decision: ReviewDecision,
        summary: str,
        issues: Sequence[ReviewIssue],
        severity: ReviewSeverity,
        required: Sequence[str],
        optional: Sequence[str],
        confidence: float,
    ) -> ReviewerResult:
        subagent = SubagentResult(
            self.name,
            instruction,
            decision,
            result=summary,
            summary=summary,
            findings=tuple(
                f"{issue.code}: {issue.message} Evidencia: {', '.join(issue.evidence)}"
                for issue in issues
            ),
            recommendations=tuple((*required, *optional)),
            blockers=tuple(required) if decision != "approved" else (),
            files_relevant=tuple(state.files_modified),
            confidence=confidence,
        )
        state.add_subagent_result(subagent)
        state.add_source(
            SourceReference("inference", f"reviewer:{state.task_id}", summary)
        )
        state.add_observation(
            f"Reviewer decision={decision}; severity={severity}; issues={len(issues)}."
        )
        return ReviewerResult(
            decision,
            summary,
            tuple(issues),
            severity,
            tuple(required),
            tuple(optional),
            confidence,
            diff,
            subagent,
        )
