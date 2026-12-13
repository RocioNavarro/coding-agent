"""CLI avanzada. El modo elegido limita las acciones que puede solicitar el modelo."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from dotenv import load_dotenv

from agents.explorer import EXPLORER_ALLOWED_TOOLS, ExplorerAgent
from agents.implementer import ImplementerAgent, ScopedWritePolicy
from agents.orchestrator import LLMPlanGenerator, LLMTaskAnalyzer, MainAgent
from agents.project_memory import ProjectMemory
from agents.researcher import ResearcherAgent
from agents.reviewer import GitDiffProvider, ReviewerAgent
from agents.tester import (
    StaticCommandProvider, SubprocessValidationExecutor, TaskStateCommandProvider,
    TesterAgent, TesterLimits, ValidationCommand,
)
from core.config import AgentConfig
from core.llm_client import LLMClientError, ObservedLLMClient, OpenAILLMClient
from core.models import PlanReview
from core.observability import ObservabilityClient, build_observability_client
from core.planned_operations import PlannedOperation, PolicyPreflight
from core.settings import AgentSettings
from rag.embeddings import HashEmbeddingProvider
from rag.retriever import RagRetriever
from rag.vector_store import JsonVectorStore, VectorStoreError
from security.policy_engine import AgentToolPermissions, PolicyContext, PolicyEngine


Mode = Literal["analysis", "change"]


class ProgressTaskAnalyzer:
    def __init__(self, delegate: LLMTaskAnalyzer) -> None:
        self.delegate = delegate

    def analyze(self, request: str):
        print("[LLM] Analizando la tarea...", flush=True)
        return self.delegate.analyze(request)


class ProgressPlanGenerator:
    def __init__(self, delegate: LLMPlanGenerator) -> None:
        self.delegate = delegate

    def generate(self, state, *, feedback=()):
        print("[LLM] Generando el plan...", flush=True)
        return self.delegate.generate(state, feedback=feedback)


class ProgressRunner:
    def __init__(self, delegate, message: str) -> None:
        self.delegate = delegate
        self.message = message

    def run(self, *args, **kwargs):
        print(self.message, flush=True)
        return self.delegate.run(*args, **kwargs)


def validate_mode(config: AgentConfig, mode: Mode) -> None:
    """Comprueba requisitos locales antes de crear clientes o consultar el modelo."""
    if mode not in {"analysis", "change"}:
        raise ValueError("Modo inválido. Usá analysis o change.")
    root = config.workspace.path
    if not root.is_dir() or root.resolve() != root:
        raise ValueError("El workspace no está disponible.")
    if not config.permissions.read:
        raise PermissionError("Se requiere permissions.read=true para explorar.")
    if config.memory.enabled and not config.memory.path.resolve().is_relative_to(root):
        raise ValueError("La memoria debe estar dentro del workspace.")
    if config.rag.enabled and not config.rag.index_path.resolve().is_relative_to(root):
        raise ValueError("El índice RAG debe estar dentro del workspace.")
    denied = config.profile.additional_policies.get("denied_tools", ())
    if EXPLORER_ALLOWED_TOOLS.intersection(denied):
        raise PermissionError("El perfil impide explorar el proyecto.")
    if mode == "analysis":
        return
    for permission in ("write", "run_commands"):
        if not getattr(config.permissions, permission):
            raise PermissionError(f"El modo change requiere permissions.{permission}=true.")
    if {"write_file", "run_command"}.intersection(denied):
        raise PermissionError("El perfil impide escribir o validar cambios.")
    if not config.rag.enabled or not config.rag.sources:
        raise ValueError("El modo change requiere RAG habilitado y fuentes técnicas configuradas.")
    store = JsonVectorStore(config.rag.index_path)
    store.load()
    sources = {source.name for source in config.rag.sources}
    indexed = {chunk.metadata.source_name for chunk in store.all_chunks()}
    if not indexed or not indexed.issubset(sources):
        raise ValueError("Índice RAG vacío o ajeno a las fuentes configuradas. Reindexá el proyecto.")
    if any(len(chunk.embedding) != HashEmbeddingProvider().dimensions for chunk in store.all_chunks()):
        raise ValueError("Índice RAG incompatible. Usá embeddings hash de 128 dimensiones.")
    git_dir = root / ".git"
    if not shutil.which("git") or not (git_dir / "HEAD").is_file() or git_dir.is_symlink():
        raise ValueError("Reviewer requiere Git y un repositorio independiente en el workspace.")


@dataclass(frozen=True)
class ChangeComponents:
    implementer: ImplementerAgent
    tester: TesterAgent
    reviewer: ReviewerAgent
    preflight: PolicyPreflight


def build_change_components(
    config: AgentConfig, settings: AgentSettings, client: ObservedLLMClient,
    observability: ObservabilityClient,
) -> ChangeComponents:
    """Comparte raíz y permisos. Cada efecto requiere una confirmación independiente."""
    root = config.workspace.path
    engine = PolicyEngine()

    def context(name: str, *tools: str) -> PolicyContext:
        allowed = frozenset(tools)
        return PolicyContext(
            name, root, permissions=AgentToolPermissions(allowed, allowed),
            config=config, settings=settings, profile=config.profile,
        )

    commands = tuple(
        ValidationCommand(value, "agent_configuration", f"commands.{key}", check_type=key)
        for key, value in config.commands.items()
    )
    provider = StaticCommandProvider(commands) if commands else TaskStateCommandProvider()
    return ChangeComponents(
        implementer=ImplementerAgent(
            llm_client=client, write_policy=ScopedWritePolicy(root),
            policy_context=context("implementer", "write_file"),
        ),
        tester=TesterAgent(
            llm_client=client, repository_root=root, providers=(provider,),
            executor=SubprocessValidationExecutor(root), profile=config.profile,
            limits=TesterLimits(timeout_seconds=config.limits.command_timeout_seconds),
            policy_engine=engine, policy_context=context("tester", "run_command"),
            observability=observability,
        ),
        reviewer=ReviewerAgent(llm_client=client, diff_provider=GitDiffProvider(root)),
        preflight=PolicyPreflight(engine, context("main", "write_file", "run_command")),
    )


def build_main_agent(
    settings: AgentSettings, observability: ObservabilityClient, mode: Mode = "analysis",
) -> MainAgent:
    """Compone únicamente las capacidades habilitadas por modo y configuración."""
    config = settings.agent_config
    if config is None:
        raise ValueError("Falta agent.config.yaml. Copiá y adaptá agent.config.example.yaml.")
    validate_mode(config, mode)
    llm_client = ObservedLLMClient(OpenAILLMClient(), observability)
    change = build_change_components(config, settings, llm_client, observability) if mode == "change" else None

    project_memory = None
    if config.memory.enabled:
        project_memory = ProjectMemory(
            config.workspace.path,
            identifier=config.memory.identifier,
            storage_root=config.memory.path,
            observability=observability,
        )

    explorer = ExplorerAgent(
        repository_root=config.workspace.path,
        settings=settings,
        llm_client=llm_client,
        project_memory=project_memory,
        profile=config.profile,
        observability=observability,
    )

    researcher = None
    if config.rag.enabled and config.rag.sources:
        retriever = RagRetriever(
            embedding_provider=HashEmbeddingProvider(),
            vector_store=JsonVectorStore(config.rag.index_path),
            top_k=config.limits.max_rag_results,
            observability=observability,
        )
        web = config.web_search
        web_allowed = (
            settings.web_search_enabled and config.permissions.web_search and web.enabled
            and "web_search" not in config.profile.additional_policies.get("denied_tools", ())
        )
        web_config = dict(settings.web_search_config or {})
        if web_allowed:
            web_config["max_results"] = min(int(web_config.get("max_results", 5)), web.max_results)
            if web.allowed_domains:
                requested = web_config.get("allowed_domains") or web.allowed_domains
                if isinstance(requested, str):
                    requested = (requested,)
                allowed = set(requested).intersection(web.allowed_domains)
                if not allowed:
                    raise PermissionError("Las restricciones web no tienen dominios en común.")
                web_config["allowed_domains"] = sorted(allowed)
            blocked = web_config.get("blocked_domains", ())
            if isinstance(blocked, str):
                blocked = (blocked,)
            web_config["blocked_domains"] = [*blocked, *web.blocked_domains]
        researcher = ResearcherAgent.from_settings(
            llm_client=llm_client,
            project_memory=project_memory,
            knowledge_retriever=retriever,
            observability=observability,
            settings=replace(settings, web_search_enabled=web_allowed, web_search_config=web_config),
            profile=config.profile,
        )

    return MainAgent(
        task_analyzer=ProgressTaskAnalyzer(LLMTaskAnalyzer(llm_client)),
        allow_changes=mode == "change",
        plan_generator=ProgressPlanGenerator(LLMPlanGenerator(llm_client)),
        explorer=ProgressRunner(explorer, "[Explorer] Inspeccionando el repositorio..."),
        researcher=(
            ProgressRunner(researcher, "[Researcher] Consultando evidencia...")
            if researcher is not None
            else None
        ),
        implementer=change.implementer if change else None,
        tester=change.tester if change else None,
        reviewer=change.reviewer if change else None,
        policy_preflight=change.preflight if change else None,
        max_iterations=config.limits.max_iterations if change else 3,
        project_memory=project_memory,
        observability=observability,
        profile=config.profile,
    )


def interactive_plan_review(plan: str) -> PlanReview:
    """Diálogo de aprobación por consola, igual en espíritu al de main.py."""
    print("\n--- Plan propuesto ---")
    print(plan)
    while True:
        answer = input("\n[a]probar / [r]echazar / [m]odificar: ").strip().lower()
        if answer in {"a", "aprobar"}:
            return PlanReview("approve")
        if answer in {"r", "rechazar"}:
            return PlanReview("reject")
        if answer in {"m", "modificar"}:
            modification = input("Modificación solicitada: ").strip()
            if modification:
                return PlanReview("modify", modification)
            print("La modificación no puede estar vacía.")
            continue
        print("Opción inválida. Usá a, r o m.")


def interactive_operation_review(operation: PlannedOperation) -> bool:
    """Muestra el contenido exacto y rechaza respuestas ambiguas."""
    print(f"\n--- Operación {operation.operation_type} ---")
    print(json.dumps(operation.to_dict(), ensure_ascii=True, indent=2))
    if operation.operation_type == "run_command":
        print("El comando puede ejecutar código del proyecto. Esta autorización no lo aísla.")
    return input("¿Autorizás esta operación exacta? [s/N] ").strip().casefold() in {"s", "sí", "si"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ejecuta una tarea de MainAgent.")
    parser.add_argument(
        "--mode", choices=("analysis", "change"), default="analysis",
        help="Límite de permisos de la sesión. Por defecto, analysis.",
    )
    parser.add_argument(
        "request", help="Pedido en texto, ej. 'Explicame la arquitectura de este repositorio'."
    )
    args = parser.parse_args(argv)

    load_dotenv()
    observability = None
    try:
        settings = AgentSettings.from_environment()
        observability = build_observability_client()
        agent = build_main_agent(settings, observability, mode=args.mode)
        print(f"Modo: {args.mode} | Workspace: {settings.agent_config.workspace.path}")
        result = agent.run(
            args.request, interactive_plan_review,
            approve_operation=interactive_operation_review if args.mode == "change" else None,
        )
    except (KeyboardInterrupt, EOFError):
        print("\nOperación cancelada por el usuario.", file=sys.stderr)
        return 130
    except LLMClientError as error:
        print(f"Error de configuración del LLM: {error}", file=sys.stderr)
        return 1
    except (ValueError, OSError, VectorStoreError) as error:
        print(f"Bloqueado: {error}", file=sys.stderr)
        return 1
    finally:
        if observability is not None:
            observability.flush()

    print("\n=== Resultado ===")
    print(f"Estado: {result.status}")
    print(f"Agentes usados: {', '.join(result.selected_agents) or 'ninguno'}")
    print(f"Iteraciones: {result.iterations}\n")
    print(result.final_response)

    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
