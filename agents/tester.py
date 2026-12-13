"""Tester genérico: selecciona evidencia de validación y ejecuta checks acotados."""

from __future__ import annotations

import shlex
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal, Sequence

from agents.base import AgentContext, BaseAgent
from core.llm_client import LLMClient
from core.planned_operations import ExecutionAuthorization, PolicyPreflight
from core.profiles import ProjectProfile
from core.progress import ProgressAssessment, ProgressMonitor
from core.settings import AgentSettings
from core.task_state import SubagentResult, TaskState, ToolExecutionRecord
from core.observability import (
    NoOpObservabilityClient, ObservabilityClient, ObservabilityEvent,
    emit_observation,
)
from security.process_environment import local_process_env
from security.command_policy import CommandPolicyError, validate_command
from security.policy_engine import PolicyContext, PolicyDecision, PolicyEngine
from tools.registry import ToolRegistry


ValidationStatus = Literal["passed", "failed", "skipped", "blocked", "unavailable"]
CommandOrigin = Literal[
    "script", "configuration", "documentation", "project_memory",
    "agent_configuration", "explorer", "project_profile"
]


@dataclass(frozen=True)
class TesterLimits:
    timeout_seconds: float = 60.0
    max_commands: int = 5
    max_output_chars: int = 8_000
    max_retries: int = 0

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds debe ser positivo.")
        if self.max_commands <= 0:
            raise ValueError("max_commands debe ser positivo.")
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars debe ser positivo.")
        if self.max_retries < 0:
            raise ValueError("max_retries no puede ser negativo.")


@dataclass(frozen=True)
class ValidationCommand:
    command: str
    origin: CommandOrigin
    evidence: str
    check_type: str = "validation"
    scope_files: tuple[str, ...] = ()
    priority: int = 100

    def __post_init__(self) -> None:
        for name in ("command", "evidence", "check_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} no puede estar vacío.")
            object.__setattr__(self, name, value.strip())
        if not all(isinstance(path, str) and path.strip() for path in self.scope_files):
            raise ValueError("scope_files debe contener rutas no vacías.")
        object.__setattr__(self, "scope_files", tuple(self.scope_files))


@dataclass(frozen=True)
class CommandOutcome:
    exit_code: int | None
    duration_ms: float
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    unavailable: bool = False


@dataclass(frozen=True)
class ValidationRecord:
    command: str
    origin: CommandOrigin
    evidence: str
    check_type: str
    exit_code: int | None
    duration_ms: float
    output: str
    status: ValidationStatus
    attempts: int

    def to_tool_call(self, index: int) -> ToolExecutionRecord:
        """Representación única para registrar y cotejar la ejecución."""
        return ToolExecutionRecord(
            f"tester-{index}",
            "validation_command",
            {"command": self.command, "origin": self.origin},
            self.status == "passed",
            {
                "exit_code": self.exit_code,
                "duration_ms": self.duration_ms,
                "output": self.output,
                "status": self.status,
                "attempts": self.attempts,
                "evidence": self.evidence,
            },
            None if self.status == "passed" else self.output,
        )


@dataclass(frozen=True)
class TesterResult:
    status: ValidationStatus
    records: tuple[ValidationRecord, ...]
    modified_files: tuple[str, ...]
    summary: str
    subagent_result: SubagentResult
    progress_assessments: tuple[ProgressAssessment, ...] = ()


class ValidationCommandProvider(ABC):
    """Fuente desacoplada de comandos respaldados por evidencia."""

    @abstractmethod
    def get_commands(
        self, task_state: TaskState, modified_files: Sequence[str]
    ) -> Sequence[ValidationCommand]:
        """Devuelve comandos existentes; nunca debe inventarlos."""


class TaskStateCommandProvider(ValidationCommandProvider):
    """Recupera comandos que Explorer registró con su evidencia concreta."""

    def get_commands(
        self, task_state: TaskState, modified_files: Sequence[str]
    ) -> Sequence[ValidationCommand]:
        commands: list[ValidationCommand] = []
        for command, evidence in task_state.detected_commands:
            commands.append(
                ValidationCommand(
                    command=command,
                    origin=self._origin_from_evidence(evidence),
                    evidence=evidence,
                    priority=50,
                )
            )
        return commands

    @staticmethod
    def _origin_from_evidence(evidence: str) -> CommandOrigin:
        lowered = evidence.casefold()
        if any(token in lowered for token in ("readme", ".md", ".rst", ".adoc")):
            return "documentation"
        if any(token in lowered for token in ("scripts/", "bin/", ".sh", ".ps1", ".bat")):
            return "script"
        return "configuration"


class StaticCommandProvider(ValidationCommandProvider):
    """Proveedor útil para configuración del agente, memoria y tests."""

    def __init__(self, commands: Sequence[ValidationCommand]) -> None:
        self._commands = tuple(commands)

    def get_commands(
        self, task_state: TaskState, modified_files: Sequence[str]
    ) -> Sequence[ValidationCommand]:
        return self._commands


class ValidationExecutor(ABC):
    @abstractmethod
    def execute(self, command: str, *, timeout_seconds: float) -> CommandOutcome:
        """Ejecuta una única validación sin shell."""


class SubprocessValidationExecutor(ValidationExecutor):
    """Executor real confinado al repositorio y sin interpretación de shell."""

    def __init__(self, repository_root: str | Path) -> None:
        root = Path(repository_root).resolve()
        if not root.is_dir():
            raise ValueError("repository_root debe ser un directorio existente.")
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def execute(self, command: str, *, timeout_seconds: float) -> CommandOutcome:
        arguments = shlex.split(command)
        started = perf_counter()
        try:
            completed = subprocess.run(
                arguments,
                cwd=self._root,
                env=local_process_env(),
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
            return CommandOutcome(
                completed.returncode,
                (perf_counter() - started) * 1000,
                completed.stdout,
                completed.stderr,
            )
        except subprocess.TimeoutExpired as error:
            return CommandOutcome(
                None,
                (perf_counter() - started) * 1000,
                self._text(error.stdout),
                self._text(error.stderr),
                timed_out=True,
            )
        except (FileNotFoundError, OSError) as error:
            return CommandOutcome(
                None,
                (perf_counter() - started) * 1000,
                stderr=str(error),
                unavailable=True,
            )

    @staticmethod
    def _text(value: str | bytes | None) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else value.decode(errors="replace")


class ValidationSafetyPolicy:
    """Bloquea instalaciones, VCS mutador y comandos fuera del workspace."""

    _FORBIDDEN_ACTIONS = frozenset(
        {"add", "commit", "install", "publish", "push", "remove", "uninstall",
         "update", "upgrade"}
    )
    _SHELL_TOKENS = frozenset({"&&", "||", ";", "|", ">", ">>", "<"})

    def __init__(self, repository_root: str | Path) -> None:
        self._root = Path(repository_root).resolve()

    def validate(self, command: str) -> tuple[bool, str]:
        try:
            arguments = shlex.split(command)
        except ValueError as error:
            return False, f"Comando inválido: {error}"
        if not arguments:
            return False, "El comando está vacío."
        executable = Path(arguments[0])
        if executable.is_absolute() or not (self._root / executable).resolve().is_relative_to(self._root):
            return False, "El ejecutable debe provenir del PATH o del workspace."
        lowered = {argument.casefold() for argument in arguments[1:]}
        if lowered & self._FORBIDDEN_ACTIONS:
            return False, "El comando solicita una operación mutadora o instalación."
        if any(argument in self._SHELL_TOKENS for argument in arguments):
            return False, "No se permiten operadores de shell."
        try:
            validate_command(arguments, self._root)
        except CommandPolicyError as error:
            return False, str(error)
        return True, "Comando permitido."


class TesterAgent(BaseAgent):
    """Selecciona checks proporcionales, los ejecuta una vez y registra evidencia."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        repository_root: str | Path,
        providers: Sequence[ValidationCommandProvider],
        executor: ValidationExecutor | None = None,
        limits: TesterLimits | None = None,
        safety_policy: ValidationSafetyPolicy | None = None,
        name: str = "tester",
        profile: ProjectProfile | None = None,
        policy_engine: PolicyEngine | None = None,
        policy_context: PolicyContext | None = None,
        progress_monitor: ProgressMonitor | None = None,
        observability: ObservabilityClient | None = None,
    ) -> None:
        super().__init__(
            name=name,
            role="Generic Change Validator",
            system_prompt="Validá sólo con comandos respaldados por evidencia.",
            allowed_tools=(),
            llm_client=llm_client,
        )
        self.root = Path(repository_root).resolve()
        self.providers = tuple(providers)
        self.executor = executor or SubprocessValidationExecutor(repository_root)
        self.limits = limits or TesterLimits()
        self.safety_policy = safety_policy or ValidationSafetyPolicy(repository_root)
        self.profile = profile or ProjectProfile()
        self.policy_engine = policy_engine or PolicyEngine()
        self.observability = observability or NoOpObservabilityClient()
        self.progress_monitor = progress_monitor or ProgressMonitor(
            observability=self.observability
        )
        self.policy_context = policy_context or PolicyContext(
            agent=name,
            workspace=Path(repository_root),
            settings=AgentSettings(supervision_enabled=False),
            profile=self.profile,
        )

    def specialization_prompt(self) -> str:
        return "No generes ni ejecutes comandos desde el LLM."

    def run(
        self,
        instruction: str,
        task_state: TaskState,
        context: AgentContext | None = None,
        available_tools: ToolRegistry | None = None,
        *,
        authorization: ExecutionAuthorization | None = None,
        commands: tuple[ValidationCommand, ...] | None = None,
    ) -> TesterResult:
        with self._error_guard(task_state, action="validar"):
            modified = task_state.files_modified
            if not modified:
                return self._finish(
                    task_state, "skipped", (), modified,
                    "No hay archivos modificados que validar.", instruction
                )
            targets = authorization.targets if authorization and authorization.targets else modified
            selected = self.prepare_commands(task_state, targets)
            if commands is not None and selected != commands:
                return self._finish(task_state, "blocked", (), modified,
                                    "La selección de comandos cambió tras el preflight.", instruction)
            if not selected:
                return self._finish(
                    task_state, "unavailable", (), modified,
                    "No se encontraron comandos de validación respaldados por evidencia.",
                    instruction,
                )

            if authorization is not None:
                try:
                    authorization.begin_validation(task_state, selected, self.root)
                except OSError as error:
                    return self._finish(task_state, "blocked", (), modified, str(error), instruction)
            executions = []
            for index, command in enumerate(selected, 1):
                execution = self._execute(command, task_state, index, selected, authorization)
                executions.append(execution)
                if execution[0].status == "blocked":
                    break
            records = tuple(record for record, _ in executions)
            progress = tuple(
                assessment
                for _, assessments in executions
                for assessment in assessments
            )
            status = self._overall_status(records)
            summary = self._summary(status, records)
            return self._finish(
                task_state, status, records, modified, summary, instruction,
                progress_assessments=progress,
            )

    def prepare_commands(
        self, state: TaskState, files: Sequence[str],
    ) -> tuple[ValidationCommand, ...]:
        """Usa los mismos proveedores antes del preflight y al validar."""
        discovered = tuple(
            item for provider in self.providers for item in provider.get_commands(state, files)
        )
        return self.select_commands((*discovered, *self._profile_commands(discovered, state)), files)

    def command_guard(self) -> PolicyPreflight:
        if self.policy_context.workspace != self.root:
            raise PermissionError("Workspace de Tester inconsistente.")
        if isinstance(self.executor, SubprocessValidationExecutor) and self.executor.root != self.root:
            raise PermissionError("Workspace del ejecutor inconsistente.")
        guard = PolicyPreflight(self.policy_engine, self.policy_context)
        if self.profile.additional_policies and self.policy_context.profile != self.profile:
            profile_guard = PolicyPreflight(
                self.policy_engine, replace(self.policy_context, profile=self.profile)
            )
            guard = guard.restrict(run_command=(profile_guard,))
        return guard

    def verify_selection(
        self, state: TaskState, files: Sequence[str], commands: tuple[ValidationCommand, ...]
    ) -> None:
        if self.prepare_commands(state, files) != commands:
            raise PermissionError("La selección de comandos cambió tras el preflight.")
        for command in commands:
            allowed, reason = self.safety_policy.validate(command.command)
            if not allowed:
                raise PermissionError(reason)

    def _profile_commands(
        self, discovered: Sequence[ValidationCommand], state: TaskState
    ) -> tuple[ValidationCommand, ...]:
        discovered_types = {item.check_type for item in discovered}
        selected: list[ValidationCommand] = []
        for check_type, command in self.profile.suggested_commands.items():
            state.add_observation(
                f"Comando sugerido considerado: {command}; origen: project_profile."
            )
            if not discovered and not state.repository_findings:
                state.add_warning(
                    f"Comando sugerido no ejecutado sin evidencia de compatibilidad: {command}."
                )
                continue
            if check_type in discovered_types and all(
                item.command != command
                for item in discovered
                if item.check_type == check_type
            ):
                state.add_warning(
                    f"Comando sugerido desplazado por evidencia del repositorio: {command}."
                )
                continue
            selected.append(
                ValidationCommand(
                    command, "project_profile", self.profile.name or "project_profile",
                    check_type=check_type, priority=200,
                )
            )
        return tuple(selected)

    def select_commands(
        self,
        commands: Sequence[ValidationCommand],
        modified_files: Sequence[str],
    ) -> tuple[ValidationCommand, ...]:
        """Deduplica y antepone checks cuyo alcance intersecta el cambio."""
        unique: dict[str, ValidationCommand] = {}
        for command in commands:
            current = unique.get(command.command)
            if current is None or command.priority < current.priority:
                unique[command.command] = command
        modified = set(modified_files)
        ordered = sorted(
            unique.values(),
            key=lambda item: (
                0 if item.scope_files and modified.intersection(item.scope_files) else 1,
                item.priority,
                item.command,
            ),
        )
        return tuple(ordered[: self.limits.max_commands])

    def _execute(
        self, command: ValidationCommand, state: TaskState, index: int,
        selected: tuple[ValidationCommand, ...], authorization: ExecutionAuthorization | None,
    ) -> tuple[ValidationRecord, tuple[ProgressAssessment, ...]]:
        outcome: CommandOutcome | None = None
        progress: list[ProgressAssessment] = []
        for attempts in range(1, self.limits.max_retries + 2):
            guard = self.command_guard()
            decision = guard.decide("run_command", {"command": command.command})
            try:
                if decision.outcome == "deny":
                    raise PermissionError(decision.reason)
                allowed, reason = self.safety_policy.validate(command.command)
                if not allowed:
                    raise PermissionError(reason)
                if authorization is None or selected[index - 1] != command:
                    raise PermissionError("Falta autorización para validar.")
                if attempts > 1 or index > 1:
                    self.verify_selection(state, authorization.targets or state.files_modified, selected)
                authorization.check_commands(state, selected, self.root)
                if decision.outcome == "require_approval":
                    authorization.check_guard("run_command", guard)
            except OSError as error:
                record = ValidationRecord(
                    command.command, command.origin, command.evidence, command.check_type,
                    None, 0.0, str(error), "blocked", attempts - 1,
                )
                state.add_observation(f"Política aplicada a comando {command.command}: {error}")
                state.record_tool_call(record.to_tool_call(index))
                self._record_policy_decision(command, decision, record)
                return record, tuple(progress)
            outcome = self.executor.execute(
                command.command, timeout_seconds=self.limits.timeout_seconds
            )
            if attempts == 1:
                state.record_command(command.command)
            progress.append(
                self.progress_monitor.record_tool_call(
                    self.name,
                    "run_command",
                    {"command": command.command, "origin": command.origin},
                    self._progress_result(outcome),
                    justification=command.evidence,
                )
            )
            progress.append(
                self.progress_monitor.record_iteration(
                    evidence=(self._progress_evidence(command.command, outcome),)
                )
            )
            if outcome.exit_code == 0 or outcome.timed_out or outcome.unavailable:
                break
        assert outcome is not None
        if outcome.unavailable:
            status: ValidationStatus = "unavailable"
        elif outcome.timed_out or outcome.exit_code != 0:
            status = "failed"
        else:
            status = "passed"
        output = self._truncate("\n".join(part for part in (outcome.stdout, outcome.stderr) if part))
        record = ValidationRecord(
            command.command, command.origin, command.evidence, command.check_type,
            outcome.exit_code, outcome.duration_ms, output, status, attempts
        )
        if command.origin == "project_profile":
            state.add_observation(
                f"Comando sugerido ejecutado: {command.command}; origen: project_profile."
            )
        state.record_tool_call(record.to_tool_call(index))
        self._record_policy_decision(command, decision, record)
        return record, tuple(progress)

    @staticmethod
    def _progress_result(outcome: CommandOutcome) -> dict[str, object]:
        success = outcome.exit_code == 0 and not outcome.timed_out and not outcome.unavailable
        error = outcome.stderr or (
            "timeout" if outcome.timed_out else
            "command unavailable" if outcome.unavailable else
            f"exit_code={outcome.exit_code}"
        )
        return {
            "success": success,
            "result": {
                "exit_code": outcome.exit_code,
                "stdout": outcome.stdout,
                "stderr": outcome.stderr,
            },
            "error": None if success else error,
        }

    @staticmethod
    def _progress_evidence(command: str, outcome: CommandOutcome) -> str:
        return "|".join(
            (
                command,
                str(outcome.exit_code),
                outcome.stdout,
                outcome.stderr,
                str(outcome.timed_out),
                str(outcome.unavailable),
            )
        )

    def _record_policy_decision(
        self,
        command: ValidationCommand,
        decision: PolicyDecision,
        record: ValidationRecord,
    ) -> None:
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "tool", "tester-policy-decision", agent=self.name,
                payload={
                    "tool": "run_command",
                    "command": command.command,
                    "origin": command.origin,
                    "decision": decision.outcome,
                    "reason": decision.reason,
                    "approval_required": decision.outcome == "require_approval",
                    "result": record.status,
                    "exit_code": record.exit_code,
                },
                latency_ms=record.duration_ms,
            ),
        )

    def _truncate(self, output: str) -> str:
        if len(output) <= self.limits.max_output_chars:
            return output
        return output[: self.limits.max_output_chars] + "… [truncado]"

    @staticmethod
    def _overall_status(records: Sequence[ValidationRecord]) -> ValidationStatus:
        statuses = {record.status for record in records}
        if "blocked" in statuses:
            return "blocked"
        if "failed" in statuses:
            return "failed"
        if statuses == {"unavailable"}:
            return "unavailable"
        if "unavailable" in statuses:
            return "blocked"
        if statuses == {"passed"}:
            return "passed"
        return "unavailable"

    @staticmethod
    def _summary(status: ValidationStatus, records: Sequence[ValidationRecord]) -> str:
        return (
            f"Validación {status}: {sum(record.status == 'passed' for record in records)} "
            f"de {len(records)} checks pasaron."
        )

    def _finish(
        self,
        state: TaskState,
        status: ValidationStatus,
        records: Sequence[ValidationRecord],
        modified: Sequence[str],
        summary: str,
        instruction: str,
        *,
        progress_assessments: Sequence[ProgressAssessment] = (),
    ) -> TesterResult:
        result = SubagentResult(
            self.name,
            instruction,
            status,
            result=summary,
            summary=summary,
            findings=tuple(
                f"{record.check_type}: {record.command} -> {record.status}"
                for record in records
            ),
            files_relevant=tuple(modified),
            blockers=(summary,) if status in {"blocked", "unavailable"} else (),
            confidence=1.0 if status in {"passed", "failed"} else 0.0,
        )
        state.add_subagent_result(result)
        state.add_observation(summary)
        return TesterResult(
            status, tuple(records), tuple(modified), summary, result,
            tuple(progress_assessments),
        )
