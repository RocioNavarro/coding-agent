"""Intención estructurada y preflight de políticas previo a modificaciones."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol, Sequence

from core.task_state import TaskState
from security.policy_engine import PolicyContext, PolicyDecision, PolicyEngine


if TYPE_CHECKING:
    from agents.implementer import LocalizedChange
    from agents.tester import TesterResult, ValidationCommand


OperationType = Literal[
    "read_file", "write_file", "modify_file", "delete_file", "run_command",
    "install_dependency", "git_operation", "unknown_sensitive_operation",
]
PreflightOutcome = Literal[
    "allow", "deny", "require_approval", "insufficient_structured_intent"
]
_OPERATION_TYPES = frozenset(
    {"read_file", "write_file", "modify_file", "delete_file", "run_command",
     "install_dependency", "git_operation", "unknown_sensitive_operation"}
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class PlannedOperation:
    operation_id: str
    operation_type: OperationType
    source: str
    target: str
    parameters: Mapping[str, Any]
    plan_version: str
    requires_structured_intent: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("operation_id", "source", "target", "plan_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} no puede estar vacío.")
            object.__setattr__(self, name, value.strip())
        if self.operation_type not in _OPERATION_TYPES:
            raise ValueError("operation_type inválido.")
        if not isinstance(self.requires_structured_intent, bool):
            raise ValueError("requires_structured_intent debe ser booleano.")
        for name in ("parameters", "metadata"):
            value = getattr(self, name)
            if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
                raise ValueError(f"{name} debe ser un mapping con claves de texto.")
            object.__setattr__(self, name, _freeze(value))

    @property
    def fingerprint(self) -> str:
        payload = {
            "operation_type": self.operation_type,
            "target": self.target,
            "parameters": _plain(self.parameters),
            "plan_version": self.plan_version,
            "source": self.source,
        }
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "source": self.source,
            "target": self.target,
            "parameters": _plain(self.parameters),
            "plan_version": self.plan_version,
            "requires_structured_intent": self.requires_structured_intent,
            "metadata": _plain(self.metadata),
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class PlannedOperationResult:
    operations: tuple[PlannedOperation, ...] = ()
    missing_information: tuple[str, ...] = ()
    sensitive_unstructured: tuple[str, ...] = ()
    confidence: float = 0.0
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all(isinstance(item, PlannedOperation) for item in self.operations):
            raise ValueError("operations debe contener PlannedOperation.")
        for name in ("missing_information", "sensitive_unstructured", "provenance"):
            values = getattr(self, name)
            if not all(isinstance(item, str) and item.strip() for item in values):
                raise ValueError(f"{name} debe contener textos no vacíos.")
            object.__setattr__(self, name, tuple(item.strip() for item in values))
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence debe estar entre 0 y 1.")
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "confidence", float(self.confidence))


class PlannedOperationProvider(Protocol):
    def provide(
        self,
        approved_plan: str,
        state: TaskState,
        explorer_results: Sequence[Any],
        proposal: Any | None = None,
    ) -> PlannedOperationResult:
        ...


def change_operation(change: LocalizedChange, version: str, index: int) -> PlannedOperation:
    """Incluye posición, reemplazo exacto y huella del archivo leído."""
    return PlannedOperation(
        f"proposal:{index}", "modify_file", "implementer_propose_only", change.path,
        {"path": change.path, "old_text": change.old_text, "new_text": change.new_text,
         "explanation": change.explanation, "index": index, "sha256": change.sha256},
        version,
    )


def command_operation(command: ValidationCommand, version: str, index: int) -> PlannedOperation:
    return PlannedOperation(
        f"command:{index}", "run_command", "tester", command.command,
        {"command": command.command, "origin": command.origin, "evidence": command.evidence,
         "index": index}, version,
    )


def plan_version(plan: str) -> str:
    return hashlib.sha256(plan.encode("utf-8")).hexdigest()


class StructuredPlannedOperationProvider:
    """Extrae sólo operaciones respaldadas por campos ya estructurados."""

    def provide(self, approved_plan, state, explorer_results, proposal=None) -> PlannedOperationResult:
        version = plan_version(approved_plan)
        operations: list[PlannedOperation] = []
        provenance: list[str] = []
        # La relevancia limita el alcance, nunca constituye una orden de escritura.
        scope = {path for result in explorer_results for path in result.files_relevant}
        for index, change in enumerate(getattr(proposal, "changes", ())):
            if change.path not in scope:
                raise PermissionError("Cambio fuera del alcance de Explorer.")
            operations.append(change_operation(change, version, index))
            provenance.append(f"implementer_propose_only:{change.path}")
        sensitive = tuple(
            item.removeprefix("Sensitive operation without structured intent: ").strip()
            for item in state.observations
            if item.startswith("Sensitive operation without structured intent: ")
        )
        missing = (
            ("Falta intención estructurada para una operación sensible.",)
            if sensitive else
            ("No existen operaciones estructuradas para la tarea de modificación.",)
            if not operations else ()
        )
        return PlannedOperationResult(
            tuple(operations), missing, sensitive,
            1.0 if operations and not sensitive else 0.0,
            tuple(dict.fromkeys(provenance)),
        )


@dataclass(frozen=True)
class PreflightDecision:
    operation_id: str
    outcome: PreflightOutcome
    reason: str
    policy: str
    source: str
    approval_required: bool
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class PolicyPreflightResult:
    outcome: PreflightOutcome
    decisions: tuple[PreflightDecision, ...]
    missing_information: tuple[str, ...] = ()
    recommended_action: str = "proceed"


class PolicyPreflight:
    def __init__(
        self, engine: PolicyEngine, context: PolicyContext,
        *, guards: Mapping[str, Sequence[PolicyPreflight]] | None = None,
    ) -> None:
        self.engine = engine
        self.context = context
        self.guards = {key: tuple(value) for key, value in (guards or {}).items()}

    def restrict(self, **guards: Sequence[PolicyPreflight]) -> PolicyPreflight:
        """Agrega restricciones a las existentes sin reemplazar ninguna."""
        combined = dict(self.guards)
        for tool, items in guards.items():
            combined[tool] = (*combined.get(tool, ()), *items)
        return PolicyPreflight(self.engine, self.context, guards=combined)

    def conditions(self) -> str:
        """Detecta cambios en permisos, configuración, perfil o supervisión del lote."""
        guards = [(tool, guard.conditions()) for tool, items in self.guards.items() for guard in items]
        context = (type(self.engine).__qualname__, self.context, guards)
        return hashlib.sha256(repr(context).encode()).hexdigest()

    def decide(self, tool: str, parameters: dict[str, Any]) -> PolicyDecision:
        """Interseca políticas globales, de perfil y del agente ejecutor."""
        contexts = [self.context]
        settings = self.context.settings
        if settings and settings.agent_config and settings.agent_config is not self.context.config:
            contexts.append(replace(self.context, config=settings.agent_config, profile=None))
        if self.context.config and self.context.profile and self.context.config.profile != self.context.profile:
            contexts.append(replace(self.context, profile=None))
        decisions = [self.engine.evaluate(tool, parameters, ctx) for ctx in contexts]
        for guard in self.guards.get(tool, ()):
            if guard.context.workspace != self.context.workspace:
                raise PermissionError("Workspace del agente distinto del autorizado.")
            decisions.append(guard.decide(tool, parameters))
        return max(decisions, key=lambda d: {"allow": 0, "require_approval": 1, "deny": 2}[d.outcome])

    def evaluate(
        self,
        intent: PlannedOperationResult,
        *,
        approved_fingerprints: Sequence[str] = (),
    ) -> PolicyPreflightResult:
        if intent.sensitive_unstructured or not intent.operations:
            return PolicyPreflightResult(
                "insufficient_structured_intent", (), intent.missing_information,
                "request_structured_intent",
            )
        approvals = frozenset(approved_fingerprints)
        decisions: list[PreflightDecision] = []
        for operation in intent.operations:
            tool, parameters = self._policy_input(operation)
            decision = self.decide(tool, parameters)
            outcome: PreflightOutcome = decision.outcome
            if outcome == "require_approval" and operation.fingerprint in approvals:
                outcome = "allow"
                reason = "Aprobación exacta vigente para la operación."
            else:
                reason = decision.reason
            decisions.append(
                PreflightDecision(
                    operation.operation_id, outcome, reason, "PolicyEngine",
                    operation.source, outcome == "require_approval", operation.fingerprint,
                )
            )
        overall: PreflightOutcome = (
            "deny" if any(item.outcome == "deny" for item in decisions) else
            "require_approval" if any(item.outcome == "require_approval" for item in decisions) else
            "allow"
        )
        action = {"allow": "proceed", "deny": "stop", "require_approval": "request_approval"}[overall]
        return PolicyPreflightResult(overall, tuple(decisions), (), action)

    @staticmethod
    def _policy_input(operation: PlannedOperation) -> tuple[str, dict[str, Any]]:
        if operation.operation_type == "run_command":
            return "run_command", {"command": operation.parameters.get("command", operation.target)}
        if operation.operation_type == "read_file":
            return "read_file", {"path": operation.target}
        if operation.operation_type in {"write_file", "modify_file", "delete_file"}:
            return "write_file", {"path": operation.target, "content": operation.parameters.get("new_text", "")}
        return operation.operation_type, dict(operation.parameters)


class ExecutionAuthorization:
    """Autorización efímera de un lote. El registro serializado no otorga permisos."""

    def __init__(
        self, state: TaskState, preflight: PolicyPreflight, intent: PlannedOperationResult,
        approve: Callable[[PlannedOperation], bool] | None = None,
        observe: Callable[[TaskState, PlannedOperationResult, PolicyPreflightResult], None] | None = None,
        *, current_preflight: Callable[[], PolicyPreflight] | None = None,
    ) -> None:
        if not state.approved_plan or not state.has_current_sufficient_evidence:
            raise PermissionError("Falta plan aprobado o evidencia suficiente vigente.")
        self._state = state
        self._plan = state.approved_plan
        self._assessment = state.evidence_assessment
        self._current_preflight = current_preflight or (lambda: preflight)
        self._intent = intent
        self._workspace = preflight.context.workspace
        self._version = plan_version(self._plan)
        state.record_planned_operations([op.to_dict() for op in intent.operations])
        self._epoch = state.authorization_epoch
        self._conditions = preflight.conditions()
        for op in intent.operations:
            if op.operation_type == "modify_file":
                required = {"path", "old_text", "new_text", "index", "sha256"}
                if (not required.issubset(op.parameters) or op.parameters["path"] != op.target
                        or len(op.parameters["sha256"]) != 64):
                    raise PermissionError("Se requiere un cambio exacto con huella de archivo.")
            elif op.operation_type != "run_command" or op.parameters.get("command") != op.target:
                raise PermissionError("Operación no admitida por el flujo de modificación.")
        if any(op.plan_version != self._version for op in intent.operations):
            raise PermissionError("La operación no corresponde al plan aprobado.")
        result = preflight.evaluate(intent)
        self._record(result, observe)
        if result.outcome in {"deny", "insufficient_structured_intent"}:
            raise PermissionError(json.dumps({
                "status": "denied" if result.outcome == "deny" else result.outcome,
                "decisions": [d.to_dict() for d in result.decisions],
                "missing_information": result.missing_information,
                "recommended_action": result.recommended_action,
            }, ensure_ascii=False))
        approvals = []
        for op, decision in zip(intent.operations, result.decisions, strict=True):
            if decision.approval_required:
                if approve is None:
                    raise PermissionError("approval_required: falta aprobación individual.")
                if approve(op) is not True:
                    raise PermissionError("La operación planificada no fue aprobada.")
                approvals.append(op.fingerprint)
        self._approved = tuple(approvals)
        self._written: dict[str, str] = {}
        self._started = False
        self._validation_started = False
        self._tool_offset = len(state.tool_calls)
        self._command_offset = len(state.commands_executed)
        self.check(state)
        for fingerprint in approvals:
            state.record_policy_approval(fingerprint)
        if approvals:
            self._record(preflight.evaluate(intent, approved_fingerprints=self._approved), observe)

    @property
    def workspace(self) -> Path:
        return self._workspace

    def _record(self, result: PolicyPreflightResult, observe: Callable | None) -> None:
        self._state.record_policy_preflight([d.to_dict() for d in result.decisions])
        if observe:
            observe(self._state, self._intent, result)

    def check(self, state: TaskState) -> None:
        """Vuelve a consultar todas las políticas antes de cada efecto."""
        preflight = self._current_preflight()
        if (state is not self._state or state.authorization_epoch != self._epoch
                or state.approved_plan != self._plan or not state.has_current_sufficient_evidence
                or state.evidence_assessment is not self._assessment
                or self._conditions != preflight.conditions()):
            raise PermissionError("La autorización perdió vigencia.")
        result = preflight.evaluate(self._intent, approved_fingerprints=self._approved)
        if result.outcome != "allow":
            raise PermissionError("La política vigente no autoriza el lote.")

    def review_evidence(
        self, state: TaskState, commands: Sequence[ValidationCommand], testing: TesterResult,
    ) -> dict[str, Any]:
        """Coteja los registros públicos con el lote vivo sin emitir permisos nuevos."""
        self.check_commands(state, commands, self._workspace)
        policy = self._current_preflight()
        decisions = policy.evaluate(self._intent, approved_fingerprints=self._approved).decisions
        if (not self._started or not self._validation_started
                or state.planned_operations != tuple(op.to_dict() for op in self._intent.operations)
                or state.policy_preflight != tuple(d.to_dict() for d in decisions)
                or state.policy_approvals != self._approved
                or not set(self.targets).issubset(state.files_modified)):
            raise PermissionError("Registros de ejecución, preflight o aprobaciones inconsistentes.")

        checks = [call for call in state.tool_calls[self._tool_offset:]
                  if call.tool_name == "validation_command"]
        if (len(checks) != len(commands) or len(testing.records) != len(commands)
                or state.commands_executed[self._command_offset:] != tuple(c.command for c in commands)
                or not commands or testing.subagent_result not in state.subagent_results
                or testing.status != testing.subagent_result.status
                or testing.modified_files != state.files_modified):
            raise PermissionError("Faltan registros de validación del lote actual.")
        executed = []
        for op in self._intent.operations:
            if op.operation_type == "modify_file":
                effect = {"path": op.target, "sha256_after": self._written[op.target]}
            else:
                index = op.parameters["index"]
                call, record = checks[index], testing.records[index]
                if (call != record.to_tool_call(index + 1)
                        or (testing.status == "passed" and (not call.success or record.exit_code != 0))
                        or call.arguments.get("command") != op.target
                        or call.arguments.get("origin") != op.parameters["origin"]
                        or not isinstance(call.result, dict)
                        or call.result.get("evidence") != op.parameters["evidence"]
                        or not call.result.get("attempts")):
                    raise PermissionError("La validación registrada no coincide con la autorizada.")
                if op.parameters["origin"] == "agent_configuration":
                    config = policy.context.config
                    key = op.parameters["evidence"]
                    if (not config or not key.startswith("commands.")
                            or config.commands.get(key.removeprefix("commands.")) != op.target):
                        raise PermissionError("El comando no coincide con su configuración de origen.")
                effect = call.to_dict()
            executed.append({"operation_id": op.operation_id, "fingerprint": op.fingerprint,
                             "individually_approved": op.fingerprint in self._approved,
                             "effect": effect})
        return {"plan_version": self._version, "planned_operations": state.planned_operations,
                "tester_status": testing.status, "files_modified": testing.modified_files,
                "policy_preflight": state.policy_preflight, "policy_approvals": self._approved,
                "executed_operations": executed}

    def _matches(self, kind: OperationType, operations: Sequence[PlannedOperation]) -> bool:
        expected = tuple(op.fingerprint for op in self._intent.operations if op.operation_type == kind)
        return expected == tuple(op.fingerprint for op in operations)

    def check_guard(self, tool: str, guard: PolicyPreflight) -> None:
        if guard.context.workspace != self._workspace:
            raise PermissionError("Workspace no autorizado.")
        for operation in self._intent.operations:
            name, parameters = guard._policy_input(operation)
            if name != tool:
                continue
            decision = guard.decide(name, parameters)
            if decision.outcome == "deny" or (
                decision.outcome == "require_approval" and operation.fingerprint not in self._approved
            ):
                raise PermissionError(decision.reason)

    def begin_write(self, state: TaskState, changes: Sequence[LocalizedChange]) -> None:
        self.check(state)
        operations = [change_operation(c, self._version, i) for i, c in enumerate(changes)]
        if self._started or not changes or not self._matches("modify_file", operations):
            raise PermissionError("La propuesta no coincide con las modificaciones autorizadas.")
        self._started = True

    def record_write(self, path: str, content: bytes) -> None:
        self._written[path] = hashlib.sha256(content).hexdigest()

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(op.target for op in self._intent.operations
                                   if op.operation_type == "modify_file"))

    def begin_validation(self, state: TaskState, commands: Sequence[ValidationCommand], root: Path) -> None:
        if self._validation_started:
            raise PermissionError("Ya se usó esta autorización de validación.")
        self.check_commands(state, commands, root)
        self._validation_started = True

    def check_commands(self, state: TaskState, commands: Sequence[ValidationCommand], root: Path) -> None:
        self.check(state)
        operations = [command_operation(c, self._version, i) for i, c in enumerate(commands)]
        if self._workspace != root or not self._matches("run_command", operations):
            raise PermissionError("Los comandos o el workspace difieren de los autorizados.")
        for op in self._intent.operations:
            if op.operation_type == "modify_file":
                path = root / op.target
                if (path.resolve() != path or not path.is_file()
                        or self._written.get(op.target) != hashlib.sha256(path.read_bytes()).hexdigest()):
                    raise PermissionError("El contenido aplicado cambió antes de validar.")
