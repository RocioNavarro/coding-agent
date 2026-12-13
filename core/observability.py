"""Observabilidad desacoplada, segura y opcional para el coding agent."""

from __future__ import annotations

import logging
import os
import re
from time import perf_counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, runtime_checkable


ObservabilityEventType = Literal[
    "task", "agent", "prompt", "model", "llm_call", "tool", "rag", "web",
    "iteration", "error", "result",
]
_EVENT_TYPES = frozenset(
    {"task", "agent", "prompt", "model", "llm_call", "tool", "rag", "web",
     "iteration", "error", "result"}
)
_SECRET_KEY = re.compile(
    r"(?:api[_-]?key|password|passwd|secret|token|authorization|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?i)\b(api[_-]?key|password|passwd|secret|token|authorization|credential)"
    r"(\s*[=:]\s*)([^\s,;]+)"
)
_CREDENTIAL_VALUE = re.compile(
    r"(?i)(?:\bBearer\s+)[A-Za-z0-9._~+/=-]+|"
    r"\b(?:sk-[A-Za-z0-9_-]{4,}|gh[pousr]_[A-Za-z0-9_]{4,})\b"
)
_REDACTED = "***"
_CURRENT_CONTEXT: ContextVar[tuple[str | None, str | None, str | None]] = ContextVar(
    "coding_agent_observation_context", default=(None, None, None)
)

# Tabla estática de referencia pública (USD por millón de tokens: entrada, salida).
# Puede desactualizarse con el tiempo; por eso sólo se usa para modelos conocidos
# y nunca se inventa un costo para un modelo ausente de esta tabla.
_MODEL_PRICING_USD_PER_MILLION_TOKENS: Mapping[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o1": (15.00, 60.00),
    "o1-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
}


def estimate_cost(
    model: str | None, input_tokens: int | None, output_tokens: int | None
) -> float | None:
    """Estima el costo en USD sólo para modelos con precio público conocido.

    Devuelve ``None`` para cualquier modelo ausente de la tabla: el sistema no
    inventa costos para modelos que no puede tasar con una fuente pública.
    """
    if not model or input_tokens is None or output_tokens is None:
        return None
    pricing = _MODEL_PRICING_USD_PER_MILLION_TOKENS.get(model)
    if pricing is None:
        return None
    input_price, output_price = pricing
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


@dataclass(frozen=True)
class ObservabilityEvent:
    """Evento normalizado que no depende del proveedor de telemetría."""

    event_type: ObservabilityEventType
    name: str
    event_id: str | None = None
    parent_event_id: str | None = None
    task_id: str | None = None
    agent: str | None = None
    model: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    estimated_cost: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.event_type not in _EVENT_TYPES:
            raise ValueError("event_type de observabilidad inválido.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name no puede estar vacío.")
        object.__setattr__(self, "name", self.name.strip())
        for field_name in ("event_id", "parent_event_id", "task_id", "agent", "model", "timestamp"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} debe ser texto no vacío.")
            if isinstance(value, str):
                object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.payload, Mapping):
            raise ValueError("payload debe ser un mapping.")
        object.__setattr__(self, "payload", dict(self.payload))
        for field_name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{field_name} debe ser un entero no negativo.")
        for field_name in ("latency_ms", "estimated_cost"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(f"{field_name} debe ser un número no negativo.")
            if value is not None:
                object.__setattr__(self, field_name, float(value))


@runtime_checkable
class ObservabilityClient(Protocol):
    """Contrato mínimo para proveedores de observabilidad intercambiables."""

    def record(self, event: ObservabilityEvent) -> None:
        """Registra un evento sin afectar el flujo principal."""

    def flush(self) -> None:
        """Intenta enviar eventos pendientes sin afectar el flujo principal."""


class NoOpObservabilityClient:
    """Implementación segura cuando la observabilidad no está disponible."""

    def record(self, event: ObservabilityEvent) -> None:
        return None

    def flush(self) -> None:
        return None


def sanitize_observability_data(value: Any) -> Any:
    """Copia recursivamente datos y oculta claves y valores sensibles."""
    if isinstance(value, Mapping):
        return {
            str(key): (
                _REDACTED
                if _SECRET_KEY.search(str(key))
                else sanitize_observability_data(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_observability_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_observability_data(item) for item in value)
    if isinstance(value, str):
        redacted = _SECRET_VALUE.sub(r"\1\2***", value)
        return _CREDENTIAL_VALUE.sub(_REDACTED, redacted)
    return value


@dataclass
class _TaskTrace:
    """Estado de una sola ejecución, aislado incluso si se reutiliza el task_id."""

    client: LangfuseObservabilityClient
    event: ObservabilityEvent
    started: float = field(default_factory=perf_counter)
    spans: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)

    def start(self, parent_id: str | None, **arguments: Any) -> Any:
        parent = self.spans.get(parent_id) or self.spans.get(self.event.event_id)
        if parent is None:
            return None  # Si falló la raíz, no crear trazas huérfanas.
        try:
            return parent.start_observation(**arguments)
        except Exception:
            self.client._logger.warning("No se pudo iniciar la observación hija.")
            return None

    def finish(self, key: str, **updates: Any) -> None:
        span = self.spans.pop(key, None)
        if span is None:
            return
        try:
            if updates:
                span.update(**sanitize_observability_data(updates))
        except Exception:
            self.client._logger.warning("No se pudo actualizar la observación.")
        finally:
            try:
                span.end()
            except Exception:
                self.client._logger.warning("No se pudo cerrar la observación.")

    def record(self, event: ObservabilityEvent, arguments: dict[str, Any]) -> None:
        payload = arguments["input"]
        if event.event_type == "task" and event.event_id == self.event.event_id:
            arguments["input"] = payload["request"]
            arguments["metadata"]["mode"] = payload["mode"]
            self.spans[event.event_id] = self.client._client.start_observation(**arguments)
        elif event.name == "orchestrated-task-finished":
            self.result = payload
        elif event.event_id and event.event_id in self.spans:
            self.finish(event.event_id, output=payload.get("output"), metadata=payload)
        else:
            if event.event_type == "llm_call":
                for key, value in arguments["usage_details"].items():
                    metric = key.removesuffix("_tokens")
                    self.usage[metric] = self.usage.get(metric, 0) + value
                arguments["metadata"]["tool_calls"] = payload.get("tool_calls", [])
                arguments.pop("cost_details", None)  # La estimación queda sólo en metadata.
                arguments["output"] = payload.get("response", payload.get("error"))
                arguments["input"] = payload.get("prompt")
                if "error" in payload:
                    arguments["level"] = "ERROR"
            child = self.start(event.parent_event_id, **arguments)
            if child is not None:
                child.end()

    def close(self, error: str | None) -> None:
        root = self.event.event_id
        for key in reversed(tuple(self.spans)):
            if key != root:
                self.finish(key, level="ERROR", status_message="Etapa interrumpida")
        metadata = dict(self.result)
        output = metadata.pop("result", None)
        if error or not self.result:
            metadata.update(status="error", error_count=1, error=error or "Resultado ausente")
            output = metadata["error"]
        metadata.update(mode=self.event.payload.get("mode"), task_id=self.event.task_id,
                        duration_ms=(perf_counter() - self.started) * 1000)
        if self.usage:
            metadata["llm_usage"] = self.usage
        level = {"error": "ERROR", "blocked": "WARNING"}.get(metadata.get("status"), "DEFAULT")
        self.finish(root, metadata=metadata, output=output, level=level)


_ACTIVE_TRACE: ContextVar[_TaskTrace | None] = ContextVar("active_task_trace", default=None)


@contextmanager
def task_observation(client: ObservabilityClient, event: ObservabilityEvent):
    """Mantiene la raíz abierta hasta la salida de MainAgent, incluso por excepción."""
    trace = _TaskTrace(client, event) if isinstance(client, LangfuseObservabilityClient) else None
    token = _ACTIVE_TRACE.set(trace)
    error = None
    try:
        with observation_context(task_id=event.task_id, parent_event_id=None):
            emit_observation(client, event)
        with observation_context(task_id=event.task_id, parent_event_id=event.event_id):
            yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        _ACTIVE_TRACE.reset(token)
        if trace:
            trace.close(error)


@contextmanager
def observation_step(name: str, *, kind: str = "chain", **metadata: Any):
    """Etapa interna opcional. El cuerpo se ejecuta una sola vez, aun si falla el SDK."""
    trace = _ACTIVE_TRACE.get()
    output: dict[str, Any] = {}
    if trace is None:
        yield output
        return
    task, parent, agent = _CURRENT_CONTEXT.get()
    key = f"{parent}:{name}"
    child = trace.start(parent, name=name, as_type=kind,
                        metadata=sanitize_observability_data(metadata))
    if child is None:
        yield output
        return
    trace.spans[key] = child
    token = _CURRENT_CONTEXT.set((task, key, agent))
    try:
        yield output
    except BaseException as exc:
        trace.finish(key, level="ERROR", status_message=type(exc).__name__)
        raise
    else:
        trace.finish(key, output=output or None)
    finally:
        _CURRENT_CONTEXT.reset(token)


class LangfuseObservabilityClient:
    """Adaptador tolerante a fallos para Langfuse Python SDK v4."""

    def __init__(self, sdk_client: Any, *, logger: logging.Logger | None = None) -> None:
        self._client = sdk_client
        self._logger = logger or logging.getLogger(__name__)
        self._contexts: dict[str, tuple[str, str]] = {}
        self._task_roots: dict[str, tuple[str, str]] = {}

    def record(self, event: ObservabilityEvent) -> None:
        try:
            safe_payload = sanitize_observability_data(event.payload)
            metadata = sanitize_observability_data(
                {
                    "event_type": event.event_type,
                    "event_id": event.event_id,
                    "parent_event_id": event.parent_event_id,
                    "task_id": event.task_id,
                    "agent": event.agent,
                    "latency_ms": event.latency_ms,
                    "estimated_cost": event.estimated_cost,
                }
            )
            arguments: dict[str, Any] = {
                "name": event.name,
                "as_type": self._observation_type(event.event_type),
                "input": safe_payload,
                "metadata": metadata,
            }
            if event.event_type == "llm_call":
                arguments["model"] = event.model
                usage = {
                    "input_tokens": event.input_tokens,
                    "output_tokens": event.output_tokens,
                    "total_tokens": event.total_tokens,
                }
                arguments["usage_details"] = {
                    key: value for key, value in usage.items() if value is not None
                }
                if event.estimated_cost is not None:
                    arguments["cost_details"] = {
                        "estimated_cost": event.estimated_cost
                    }
            trace = _ACTIVE_TRACE.get()
            if trace is not None and trace.client is self:
                trace.record(event, arguments)
                return
            parent_context = self._contexts.get(event.parent_event_id or "")
            if parent_context is None and event.task_id:
                parent_context = self._task_roots.get(event.task_id)
            if parent_context is not None:
                arguments["trace_context"] = {
                    "trace_id": parent_context[0],
                    "parent_span_id": parent_context[1],
                }
            observation = self._client.start_observation(**arguments)
            if event.event_id:
                trace_id = getattr(observation, "trace_id", None)
                observation_id = getattr(observation, "id", None) or getattr(observation, "observation_id", None)
                if trace_id and observation_id:
                    self._contexts[event.event_id] = (trace_id, observation_id)
                    if event.event_type == "task" and event.task_id:
                        self._task_roots[event.task_id] = (trace_id, observation_id)
            observation.end()
        except Exception as error:
            self._logger.warning("Langfuse no pudo registrar el evento: %s", sanitize_observability_data(str(error)))

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception as error:
            self._logger.warning("Langfuse no pudo enviar eventos pendientes: %s", sanitize_observability_data(str(error)))

    @staticmethod
    def _observation_type(event_type: ObservabilityEventType) -> str:
        return {
            "agent": "agent",
            "llm_call": "generation",
            "tool": "tool",
            "rag": "retriever",
        }.get(event_type, "span")


LangfuseFactory = Callable[..., Any]


def emit_observation(client: ObservabilityClient, event: ObservabilityEvent) -> None:
    """Sanitiza y emite sin permitir que telemetría interrumpa la tarea."""
    current_task, current_parent, current_agent = _CURRENT_CONTEXT.get()
    safe = ObservabilityEvent(
        event_type=event.event_type,
        name=event.name,
        event_id=event.event_id,
        parent_event_id=event.parent_event_id or current_parent,
        task_id=event.task_id or current_task,
        agent=event.agent or current_agent,
        model=event.model,
        payload=sanitize_observability_data(event.payload),
        input_tokens=event.input_tokens,
        output_tokens=event.output_tokens,
        total_tokens=event.total_tokens,
        latency_ms=event.latency_ms,
        estimated_cost=event.estimated_cost,
        timestamp=event.timestamp,
    )
    try:
        client.record(safe)
    except Exception:
        logging.getLogger(__name__).warning(
            "El cliente de observabilidad rechazó un evento.", exc_info=True
        )


@contextmanager
def observation_context(
    *, task_id: str | None, parent_event_id: str | None, agent: str | None = None
):
    """Propaga relación lógica a eventos internos sin acoplar componentes."""
    trace = _ACTIVE_TRACE.get()
    if (trace and task_id == trace.event.task_id and agent and parent_event_id
            and parent_event_id != trace.event.event_id and parent_event_id not in trace.spans):
        child = trace.start(trace.event.event_id, name=agent, as_type="agent",
                            input=sanitize_observability_data(trace.event.payload["request"]))
        if child is not None:
            trace.spans[parent_event_id] = child
    token = _CURRENT_CONTEXT.set((task_id, parent_event_id, agent))
    try:
        yield
    finally:
        _CURRENT_CONTEXT.reset(token)


def build_observability_client(
    *,
    environ: Mapping[str, str] | None = None,
    langfuse_factory: LangfuseFactory | None = None,
    logger: logging.Logger | None = None,
) -> ObservabilityClient:
    """Selecciona Langfuse o No-Op sin exigir credenciales ni SDK al arrancar."""
    environment = environ if environ is not None else os.environ
    selected_logger = logger or logging.getLogger(__name__)
    raw_enabled = environment.get("CODING_AGENT_OBSERVABILITY_ENABLED", "false")
    if raw_enabled.strip().casefold() not in {"true", "1", "yes", "on"}:
        return NoOpObservabilityClient()
    public_key = environment.get("LANGFUSE_PUBLIC_KEY")
    secret_key = environment.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        selected_logger.warning(
            "Observabilidad deshabilitada: faltan credenciales de Langfuse."
        )
        return NoOpObservabilityClient()
    try:
        if langfuse_factory is None:
            from langfuse import Langfuse

            langfuse_factory = Langfuse
        arguments = {"public_key": public_key, "secret_key": secret_key}
        host = environment.get("LANGFUSE_HOST")
        if host:
            arguments["host"] = host
        sdk_client = langfuse_factory(**arguments)
        return LangfuseObservabilityClient(sdk_client, logger=selected_logger)
    except Exception as error:
        selected_logger.warning(
            "Observabilidad Langfuse no disponible; se usa NoOp: %s", sanitize_observability_data(str(error))
        )
        return NoOpObservabilityClient()
