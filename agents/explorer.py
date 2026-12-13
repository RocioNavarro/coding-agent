"""Explorer genérico basado en inventario acotado y detectores extensibles."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from agents.base import AgentContext, BaseAgent
from agents.project_memory import MemoryCorruptionError, ProjectMemory, ProjectMemoryError
from agents.repository_detection import (
    BuildSystemDetector,
    DetectionEvidence,
    LanguageDetector,
    RepositoryDetection,
    RepositoryDetector,
    RepositorySnapshot,
    TechnologyDetector,
)
from core.impact import inspect_scopes
from security.policy_engine import AgentToolPermissions, PolicyContext, PolicyEngine
from core.settings import AgentSettings
from core.llm_client import LLMClient
from core.task_state import SourceReference, SubagentResult, TaskState
from core.profiles import ProjectProfile
from core.observability import (
    NoOpObservabilityClient, ObservabilityClient, ObservabilityEvent,
    emit_observation,
)
from tools.definitions import ToolDefinition, ToolValidationError
from tools.registry import ToolRegistry


EXPLORER_ALLOWED_TOOLS = frozenset(
    {"list_files", "find_files", "read_file", "search_text"}
)
IGNORED_DIRECTORIES = frozenset(
    {".coding-agent", ".git", ".gradle", ".idea", ".mypy_cache", ".pytest_cache", ".venv",
     "__pycache__", "build", "dist", "node_modules", "out", "target", "vendor"}
)
MAX_DISCOVERED_FILES = 5_000
MAX_SELECTED_FILE_BYTES = 256_000
MAX_TOOL_RESULTS = 200
DOCUMENT_NAMES = frozenset(
    {"readme", "contributing", "changelog", "architecture", "license"}
)
DOCUMENT_EXTENSIONS = frozenset({".md", ".rst", ".adoc"})
SCRIPT_EXTENSIONS = frozenset({".sh", ".bash", ".ps1", ".bat", ".cmd"})
CONFIG_NAMES = frozenset(
    {
        "pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "tox.ini",
        "package.json", "tsconfig.json", "vite.config.js", "vite.config.ts",
        "webpack.config.js", "pom.xml", "build.gradle", "build.gradle.kts",
        "settings.gradle", "settings.gradle.kts", "gradle.properties", "go.mod",
        "Cargo.toml", "Gemfile", "composer.json", "CMakeLists.txt", "Makefile",
        "Dockerfile", "docker-compose.yml", "docker-compose.yaml", ".editorconfig",
        ".pre-commit-config.yaml", ".eslintrc", ".eslintrc.json",
    }
)
ENTRY_POINT_NAMES = frozenset(
    {"main.py", "__main__.py", "app.py", "manage.py", "index.js", "index.ts",
     "server.js", "server.ts", "main.js", "main.ts", "main.go", "main.rs",
     "Main.java", "Main.kt", "Program.cs"}
)


EXPLORER_SYSTEM_PROMPT = """Sos Explorer, un analista genérico de repositorios.
Tu responsabilidad es comprender el workspace antes de que se realicen cambios.
Usá exclusivamente el inventario y la evidencia concreta recibida, o tools de lectura.
Describí estructura, lenguajes, build, dependencias, frameworks, configuración,
documentación, fuentes, tests, scripts, CI, entry points, convenciones y comandos.
Toda conclusión debe citar rutas que la respalden. Priorizá archivos relevantes para
la tarea concreta y explicitá límites o incertidumbres. No escribas ni modifiques,
no instales dependencias, no ejecutes acciones destructivas y no consultes la web."""


@dataclass(frozen=True)
class RepositoryInventory:
    """Clasificación neutral del árbol, independiente de lenguajes concretos."""

    files: tuple[str, ...]
    directories: tuple[str, ...]
    configuration_files: tuple[str, ...]
    documentation_files: tuple[str, ...]
    source_files: tuple[str, ...]
    test_files: tuple[str, ...]
    script_files: tuple[str, ...]
    ci_files: tuple[str, ...]
    entry_points: tuple[str, ...]
    files_inspected: tuple[str, ...]


@dataclass(frozen=True)
class ExplorerReport:
    """Resultado determinista del reconocimiento previo a la síntesis del LLM."""

    inventory: RepositoryInventory
    detections: tuple[RepositoryDetection, ...]
    commands: tuple[str, ...]
    conventions: tuple[RepositoryDetection, ...]
    relevant_files: tuple[str, ...]
    architecture_summary: str
    exploration_metrics: Mapping[str, object] = field(default_factory=dict)
    declared_modules: tuple[str, ...] = ()
    build_infrastructure: tuple[str, ...] = ()
    module_warnings: tuple[str, ...] = ()
    internal_dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    test_internal_dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    module_versions: Mapping[str, str] = field(default_factory=dict)
    documented_gradle_commands: tuple[str, ...] = ()
    gradle_risks: tuple[str, ...] = ()
    gradle_technologies: tuple[str, ...] = ()
    functional_files: tuple[str, ...] = ()
    runner_flow: tuple[str, ...] = ()

    def facts(self) -> tuple[str, ...]:
        facts = [f"Resumen de arquitectura: {self.architecture_summary}"]
        if self.declared_modules:
            facts.append(
                "Módulos declarados por settings de Gradle: "
                + ", ".join(self.declared_modules)
                + ". Evidencia: settings.gradle/settings.gradle.kts."
            )
        if self.build_infrastructure:
            facts.append(
                "Infraestructura auxiliar de build (no subproyectos declarados): "
                + ", ".join(self.build_infrastructure)
                + "."
            )
        facts.extend(f"Advertencia de módulos: {item}" for item in self.module_warnings)
        artifact_groups = (
            ("configuración", self.inventory.configuration_files),
            ("documentación", self.inventory.documentation_files),
            ("código fuente", self.inventory.source_files),
            ("tests", self.inventory.test_files),
            ("scripts", self.inventory.script_files),
            ("CI", self.inventory.ci_files),
            ("entry points", self.inventory.entry_points),
        )
        facts.extend(
            f"{category}: {', '.join(paths)}. Evidencia: esas rutas del inventario."
            for category, paths in artifact_groups
            if paths
        )
        for detection in (*self.detections, *self.conventions):
            paths = ", ".join(item.path for item in detection.evidence)
            facts.append(
                f"{detection.category}: {detection.name}. Evidencia: {paths}."
            )
        for detection in self.detections:
            evidence = ", ".join(item.path for item in detection.evidence)
            facts.extend(
                f"comando: {command}. Evidencia: {evidence}."
                for command in detection.commands
            )
        return tuple(facts)


class ExplorerAgent(BaseAgent):
    """Inspecciona el workspace con detectores inyectables y acceso de sólo lectura."""

    def __init__(
        self,
        *,
        repository_root: str | Path,
        llm_client: LLMClient,
        detectors: Sequence[RepositoryDetector] | None = None,
        project_memory: ProjectMemory | None = None,
        profile: ProjectProfile | None = None,
        observability: ObservabilityClient | None = None,
        name: str = "explorer",
        settings: AgentSettings | None = None,
    ) -> None:
        super().__init__(
            name=name,
            role="Generic Repository Explorer",
            system_prompt=EXPLORER_SYSTEM_PROMPT,
            allowed_tools=sorted(EXPLORER_ALLOWED_TOOLS),
            llm_client=llm_client,
        )
        root = Path(repository_root).resolve()
        if not root.is_dir():
            raise ValueError("repository_root debe ser un directorio existente.")
        self.repository_root = root
        self.project_memory = project_memory
        self.observability = observability or NoOpObservabilityClient()
        config = settings.agent_config if settings else None
        self.profile = config.profile if config else profile or ProjectProfile()
        self.policy = PolicyContext(
            name, root, AgentToolPermissions(EXPLORER_ALLOWED_TOOLS),
            config=config, settings=settings, profile=self.profile,
        )
        self.engine = PolicyEngine(known_tools=EXPLORER_ALLOWED_TOOLS)
        self.detectors = tuple(
            detectors
            if detectors is not None
            else (LanguageDetector(), BuildSystemDetector(), TechnologyDetector())
        )
        if not all(isinstance(detector, RepositoryDetector) for detector in self.detectors):
            raise TypeError("Todos los detectores deben implementar RepositoryDetector.")
        self.tool_registry = build_explorer_registry(root, policy=self.policy, engine=self.engine)

    def specialization_prompt(self) -> str:
        return (
            "El contexto contiene una exploración acotada generada por detectores. "
            "Para un cambio, documentá en findings su impacto con evidencia concreta "
            "sobre componente, comportamiento actual y esperado, firma, tests y consumidores. "
            "Distinguí referencias verificadas, posibles efectos secundarios e incertidumbres. "
            "Marcá los archivos relevantes en files_relevant. "
            "No asumas tecnologías ausentes ni haber leído fuentes no inspeccionadas. "
            "Si la inspección estática produjo evidencia, no marques como blocker una "
            "mera incertidumbre ni la prohibición de ejecutar comandos; registralas como "
            "finding o recommendation."
        )

    def normalize_result(self, result: SubagentResult) -> SubagentResult:
        """Trata incertidumbres declarativas como tales cuando hubo evidencia válida."""
        if result.status != "blocked" or not result.summary or not result.sources:
            return result
        return SubagentResult(
            subagent_id=result.subagent_id,
            task=result.task,
            status="completed",
            result=result.result,
            error=result.error,
            summary=result.summary,
            findings=result.findings,
            recommendations=tuple(dict.fromkeys(
                (*result.recommendations, *(f"Incertidumbre: {item}" for item in result.blockers))
            )),
            requested_tool_calls=result.requested_tool_calls,
            sources=result.sources,
            files_relevant=result.files_relevant,
            blockers=(),
            confidence=result.confidence,
        )

    def run(
        self,
        instruction: str,
        task_state: TaskState,
        context: AgentContext | None = None,
        available_tools: ToolRegistry | None = None,
    ) -> SubagentResult:
        report = self.explore(instruction)
        self._record_exploration_strategy(report, task_state)
        self._record_report(report, task_state)
        self._record_profile(report, task_state)
        self._record_memory(report)
        existing = context or AgentContext()
        bounded_context = AgentContext(
            facts=(*existing.facts, *report.facts()),
            sources=existing.sources,
            files=tuple(dict.fromkeys((*existing.files, *report.relevant_files))),
            constraints=(
                *existing.constraints,
                "Citar evidencia concreta para cada conclusión.",
                "No solicitar escritura, instalaciones, comandos mutadores ni web.",
            ),
        )
        tools = self.tool_registry
        if available_tools is not None:
            tools = _ExplorerRegistry(self.policy, self.engine)
            for name in sorted(self.allowed_tools):
                definition = available_tools.get(name)
                if definition is not None:
                    tools.register(definition)
        result = super().run(
            instruction,
            task_state,
            bounded_context,
            tools,
        )

        if result.status == "completed" and task_state.inspect_changes:
            self._inspect_impact(report.inventory, result, task_state, existing)
        return result

    def _inspect_impact(
        self, inventory: RepositoryInventory, result: SubagentResult,
        state: TaskState, context: AgentContext,
    ) -> None:
        """Amplía la búsqueda de referencias una sola vez durante la recuperación."""
        previous = state.evidence_assessment
        retry = previous is not None and "impacto del cambio" in previous.missing_information
        targets = context.files if retry else result.files_relevant
        targets = tuple(path for path in targets if path in inventory.files)[:12]
        related = sorted(inventory.source_files, key=lambda path: (
            path not in result.files_relevant,
            not any(Path(target).stem in Path(path).stem for target in targets),
            path not in inventory.test_files,
        ))
        candidates = tuple(dict.fromkeys((*targets, *related)))[:48 if retry else 16]
        contents: dict[str, bytes] = {}
        for path in candidates:
            if not self._read_allowed(path):
                continue
            source = self.repository_root / path
            try:
                if (source.resolve() != source or not source.is_file()
                        or source.stat().st_nlink != 1 or source.stat().st_size > MAX_SELECTED_FILE_BYTES):
                    continue
                contents[path] = source.read_bytes()
                state.record_file_read(path)
            except OSError:
                continue
        scopes = []
        for path in targets:
            if path in contents:
                try:
                    scopes.extend(inspect_scopes(path, contents, inventory.test_files))
                except (SyntaxError, ValueError, RecursionError):
                    continue
        state.impact_scopes = tuple(scopes)
        for scope in scopes:
            state.add_source(SourceReference("repository", scope.path, "Código inspeccionado"))
            for path in scope.tests:
                state.add_source(SourceReference("repository", path, "Test con referencia comprobada"))

    def explore(self, instruction: str) -> ExplorerReport:
        inventory, contents, metrics = self._scan()
        modules, build_infrastructure, module_warnings = self._gradle_modules(
            inventory, contents
        )
        functional_files = self._functional_evidence_files(inventory.files)
        (
            internal_dependencies, test_internal_dependencies, module_versions,
            gradle_commands, gradle_risks, gradle_technologies, runner_flow,
        ) = self._gradle_evidence(contents)
        snapshot = RepositorySnapshot(
            files=inventory.files,
            directories=inventory.directories,
            contents=contents,
        )
        detections = tuple(
            detection
            for detector in self.detectors
            for detection in detector.detect(snapshot)
        )
        commands = tuple(sorted({command for item in detections for command in item.commands}))
        conventions = self._detect_conventions(inventory)
        relevant = tuple(dict.fromkeys((
            *functional_files,
            *self._select_relevant_files(instruction, inventory, detections),
        )))
        summary = self._summarize(inventory, detections)
        return ExplorerReport(
            inventory=inventory,
            detections=detections,
            commands=commands,
            conventions=conventions,
            relevant_files=relevant,
            architecture_summary=summary,
            exploration_metrics=metrics,
            declared_modules=modules,
            build_infrastructure=build_infrastructure,
            module_warnings=module_warnings,
            internal_dependencies=internal_dependencies,
            test_internal_dependencies=test_internal_dependencies,
            module_versions=module_versions,
            documented_gradle_commands=gradle_commands,
            gradle_risks=gradle_risks,
            gradle_technologies=gradle_technologies,
            functional_files=functional_files,
            runner_flow=runner_flow,
        )

    def _scan(self) -> tuple[RepositoryInventory, dict[str, str], dict[str, object]]:
        files, directories = self._walk()
        language_detector = next(
            (item for item in self.detectors if isinstance(item, LanguageDetector)),
            LanguageDetector(),
        )
        source_extensions = language_detector.source_extensions
        configuration = tuple(path for path in files if self._is_configuration(path))
        documentation = tuple(path for path in files if self._is_documentation(path))
        sources = tuple(path for path in files if Path(path).suffix in source_extensions)
        tests = tuple(path for path in sources if self._is_test(path))
        scripts = tuple(path for path in files if self._is_script(path))
        ci_files = tuple(path for path in files if self._is_ci(path))
        entry_points = tuple(path for path in files if Path(path).name in ENTRY_POINT_NAMES)
        selected = tuple(dict.fromkeys((*configuration, *documentation, *scripts, *ci_files)))
        current_fingerprints = {
            path: self._metadata_fingerprint(path) for path in files
        }
        previous: dict[str, str] = {}
        memory_context: Mapping[str, object] = {}
        memory_valid = False
        fallback_reason = "No existe memoria de exploración previa."
        if self.project_memory is not None:
            try:
                memory_context = self.project_memory.exploration_context()
                raw = memory_context.get("known_file_fingerprints", {})
                if isinstance(raw, Mapping) and raw:
                    previous = {
                        str(path): str(value) for path, value in raw.items()
                    }
                    memory_valid = True
                    fallback_reason = "Fingerprints previos disponibles."
            except (MemoryCorruptionError, ProjectMemoryError, ValueError) as error:
                fallback_reason = f"Memoria inválida; exploración completa: {error}"
        if memory_valid:
            hinted = tuple(
                path
                for key in ("known_important_files", "known_manifests")
                for path in memory_context.get(key, ())
                if isinstance(path, str) and path in files
            )
            selected = tuple(dict.fromkeys((*hinted, *selected)))
        new_files = tuple(path for path in files if path not in previous)
        modified_files = tuple(
            path for path in files
            if path in previous and previous[path] != current_fingerprints[path]
        )
        stable_selected = tuple(
            path for path in selected
            if path in previous and path not in modified_files
        )
        revalidated = stable_selected[:1] if memory_valid else ()
        incremental_selected = (
            selected if not memory_valid else
            tuple(dict.fromkeys((
                *(path for path in selected if path in new_files or path in modified_files),
                *revalidated,
            )))
        )
        gradle_repository = any(
            Path(path).name in {
                "settings.gradle", "settings.gradle.kts", "build.gradle", "build.gradle.kts"
            }
            for path in configuration
        )
        deterministic_evidence = (
            tuple(dict.fromkeys((
                *configuration,
                *scripts,
                *ci_files,
                *(path for path in documentation if Path(path).stem.casefold() == "readme"),
                *self._functional_evidence_files(files),
            )))
            if gradle_repository else ()
        )
        selected_to_read = tuple(dict.fromkeys((
            *deterministic_evidence, *incremental_selected,
        )))
        contents = self._read_selected(selected_to_read)
        avoided = tuple(path for path in stable_selected if path not in revalidated)
        strategy = "incremental" if memory_valid else "full"
        metrics: dict[str, object] = {
            "strategy": strategy,
            "reason": fallback_reason,
            "files_reused": stable_selected,
            "files_avoided": avoided,
            "files_revalidated": revalidated,
            "files_new": new_files,
            "files_modified": modified_files,
            "files_inspected": tuple(contents),
            "file_fingerprints": current_fingerprints,
            "memory_hints": {
                "known_architecture": memory_context.get("known_architecture", ""),
                "known_important_files": tuple(memory_context.get("known_important_files", ())),
                "known_technologies": tuple(memory_context.get("known_technologies", ())),
                "known_commands": tuple(memory_context.get("known_commands", ())),
                "known_modules": tuple(memory_context.get("known_modules", ())),
                "known_manifests": tuple(memory_context.get("known_manifests", ())),
                "last_explored_at": memory_context.get("last_explored_at"),
            } if memory_valid else {},
        }
        inventory = RepositoryInventory(
            files=files,
            directories=directories,
            configuration_files=configuration,
            documentation_files=documentation,
            source_files=sources,
            test_files=tests,
            script_files=scripts,
            ci_files=ci_files,
            entry_points=entry_points,
            files_inspected=tuple(contents),
        )
        return inventory, contents, metrics

    def _metadata_fingerprint(self, relative: str) -> str:
        stat = (self.repository_root / relative).stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def _walk(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        files: list[str] = []
        directories: list[str] = []
        pending = [self.repository_root]
        while pending:
            directory = pending.pop()
            for item in sorted(directory.iterdir(), key=lambda path: path.name):
                if item.is_symlink() or item.name == ".env":
                    continue
                relative = item.relative_to(self.repository_root).as_posix()
                if item.is_dir():
                    if item.name not in IGNORED_DIRECTORIES:
                        directories.append(relative)
                        pending.append(item)
                else:
                    files.append(relative)
                    if len(files) > MAX_DISCOVERED_FILES:
                        raise ValueError("El repositorio supera el límite de exploración.")
        return tuple(sorted(files)), tuple(sorted(directories))

    def _read_allowed(self, path: str) -> bool:
        return self.engine.evaluate("read_file", {"path": path}, self.policy).outcome == "allow"

    def _read_selected(self, paths: Sequence[str]) -> dict[str, str]:
        contents: dict[str, str] = {}
        for relative in paths:
            if not self._read_allowed(relative):
                continue
            path = self.repository_root / relative
            try:
                if path.stat().st_size <= MAX_SELECTED_FILE_BYTES:
                    contents[relative] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
        return contents

    @staticmethod
    def _functional_evidence_files(files: Sequence[str]) -> tuple[str, ...]:
        """Selecciona implementaciones representativas para responsabilidades y flujo."""
        priorities = (
            "/common/Position.kt", "/token/Token.kt", "/lexer/Lexer.kt",
            "/parser/DefaultParser.kt", "/interpreter/Interpreter.kt",
            "/formatter/CodeFormatter.kt", "/linter/Linter.kt", "/runner/Runner.kt",
            "/cli/Main.kt", "/commands/ExecuteCmd.kt", "/commands/AnalyzeCmd.kt",
            "/adapters/FrontendAdapter.kt", "/adapters/InterpreterAdapter.kt",
        )
        normalized = tuple((f"/{path}", path) for path in files)
        return tuple(
            path
            for suffix in priorities
            for candidate, path in normalized
            if candidate.endswith(suffix)
        )

    @staticmethod
    def _detect_conventions(
        inventory: RepositoryInventory,
    ) -> tuple[RepositoryDetection, ...]:
        detections: list[RepositoryDetection] = []
        test_suffixes = sorted(
            {Path(path).stem[-4:] for path in inventory.test_files if Path(path).stem.endswith("Test")}
        )
        if test_suffixes:
            evidence = tuple(
                DetectionEvidence(path, "nombre de archivo de test")
                for path in inventory.test_files[:10]
            )
            detections.append(RepositoryDetection("convention", "tests con sufijo Test", evidence))
        conventional_dirs = tuple(
            path
            for path in inventory.directories
            if Path(path).name.casefold() in {"src", "lib", "app", "test", "tests", "spec"}
        )
        if conventional_dirs:
            detections.append(
                RepositoryDetection(
                    "convention",
                    "separación de fuentes/tests por directorios",
                    tuple(DetectionEvidence(path, "directorio estructural") for path in conventional_dirs),
                )
            )
        return tuple(detections)

    def _select_relevant_files(
        self,
        instruction: str,
        inventory: RepositoryInventory,
        detections: Sequence[RepositoryDetection],
    ) -> tuple[str, ...]:
        tokens = {
            token.casefold()
            for token in " ".join((instruction, *self.profile.search_tags)).replace("_", " ").split()
            if len(token) >= 3
        }
        matches = [
            path for path in inventory.files if any(token in path.casefold() for token in tokens)
        ]
        evidence = [item.path for detection in detections for item in detection.evidence]
        supporting = [
            *inventory.configuration_files,
            *inventory.documentation_files[:10],
            *inventory.entry_points,
        ]
        important = [path for path in self.profile.important_files if path in inventory.files]
        return tuple(dict.fromkeys((*important, *matches[:50], *evidence, *supporting)))

    def _record_profile(self, report: ExplorerReport, state: TaskState) -> None:
        if not any((self.profile.name, self.profile.expected_technologies,
                    self.profile.important_files, self.profile.search_tags)):
            return
        detected = {
            item.name.casefold(): item.name
            for item in report.detections
            if item.category in {"language", "framework", "test_framework", "tool", "build_system", "technology"}
        }
        state.add_observation(f"Perfil efectivo: {self.profile.name or 'sin nombre'}.")
        for expected in self.profile.expected_technologies:
            confirmed = detected.get(expected.casefold())
            if confirmed:
                state.add_observation(
                    f"Tecnología esperada por perfil confirmada: {expected}; detectada: {confirmed}."
                )
            else:
                state.add_warning(
                    f"Discrepancia de perfil: tecnología esperada no confirmada: {expected}."
                )
        used = tuple(path for path in self.profile.important_files if path in report.inventory.files)
        missing = tuple(path for path in self.profile.important_files if path not in report.inventory.files)
        if used:
            state.add_observation("Archivos importantes utilizados: " + ", ".join(used))
        if missing:
            state.add_warning("Archivos importantes no encontrados: " + ", ".join(missing))
        if self.profile.search_tags:
            state.add_observation("Tags de búsqueda usados: " + ", ".join(self.profile.search_tags))

    def _record_exploration_strategy(
        self, report: ExplorerReport, state: TaskState
    ) -> None:
        metrics = report.exploration_metrics
        strategy = str(metrics.get("strategy", "full"))
        state.add_observation(f"Memoria de exploración consultada: {self.project_memory is not None}.")
        state.add_observation(
            f"Estrategia de exploración: {strategy}; motivo: {metrics.get('reason', '')}"
        )
        labels = (
            ("Elementos reutilizados", "files_reused"),
            ("Archivos evitados", "files_avoided"),
            ("Archivos revalidados", "files_revalidated"),
            ("Archivos nuevos", "files_new"),
            ("Archivos modificados desde memoria", "files_modified"),
        )
        for label, key in labels:
            values = tuple(metrics.get(key, ()))
            state.add_observation(f"{label}: {', '.join(values) if values else 'ninguno'}.")
        hints = metrics.get("memory_hints", {})
        if isinstance(hints, Mapping) and hints:
            state.add_observation(
                "Memoria reutilizada como pista validada parcialmente: "
                f"arquitectura={bool(hints.get('known_architecture'))}; "
                f"archivos_importantes={len(tuple(hints.get('known_important_files', ())))}; "
                f"tecnologías={len(tuple(hints.get('known_technologies', ())))}; "
                f"comandos={len(tuple(hints.get('known_commands', ())))}."
            )
        emit_observation(
            self.observability,
            ObservabilityEvent(
                "agent", "explorer-strategy", agent=self.name,
                payload={
                    "strategy": strategy,
                    "reason": metrics.get("reason"),
                    "files_avoided": len(tuple(metrics.get("files_avoided", ()))),
                    "files_inspected": len(tuple(metrics.get("files_inspected", ()))),
                    "files_revalidated": tuple(metrics.get("files_revalidated", ())),
                    "files_new": tuple(metrics.get("files_new", ())),
                    "files_modified": tuple(metrics.get("files_modified", ())),
                    "memory_invalidated": str(metrics.get("reason", "")).startswith(
                        "Memoria inválida"
                    ),
                },
            ),
        )

    @staticmethod
    def _summarize(
        inventory: RepositoryInventory, detections: Sequence[RepositoryDetection]
    ) -> str:
        languages = sorted(item.name for item in detections if item.category == "language")
        builds = sorted(item.name for item in detections if item.category == "build_system")
        frameworks = sorted(item.name for item in detections if item.category == "framework")
        return (
            f"Repositorio con {len(inventory.files)} archivos y {len(inventory.directories)} "
            f"directorios; lenguajes: {', '.join(languages) or 'no determinados'}; "
            f"build/dependencias: {', '.join(builds) or 'no determinado'}; "
            f"frameworks: {', '.join(frameworks) or 'no detectados'}; "
            f"{len(inventory.entry_points)} entry point(s) y {len(inventory.test_files)} test(s)."
        )

    def _record_report(self, report: ExplorerReport, state: TaskState) -> None:
        state.add_repository_finding(f"Arquitectura: {report.architecture_summary}")
        if report.declared_modules:
            state.add_repository_finding(
                "modules=" + ", ".join(report.declared_modules)
                + "; evidencia: settings.gradle/settings.gradle.kts."
            )
        if report.build_infrastructure:
            state.add_repository_finding(
                "build_infrastructure=" + ", ".join(report.build_infrastructure)
                + "; no son subproyectos declarados."
            )
        for warning in report.module_warnings:
            state.add_repository_finding(f"module_warning={warning}")
        for module, dependencies in report.internal_dependencies.items():
            state.add_repository_finding(
                f"internal_dependency={module} -> {', '.join(dependencies)}; "
                f"evidencia: {module}/build.gradle."
            )
        for module, dependencies in report.test_internal_dependencies.items():
            state.add_repository_finding(
                f"test_internal_dependency={module} -> {', '.join(dependencies)}; "
                f"evidencia: {module}/build.gradle."
            )
        if report.module_versions:
            state.add_repository_finding(
                "module_versions="
                + ", ".join(f"{name}:{version}" for name, version in report.module_versions.items())
                + "; evidencia: build.gradle de cada módulo."
            )
        for risk in report.gradle_risks:
            state.add_repository_finding(risk)
        if report.gradle_technologies:
            state.add_repository_finding(
                "gradle_technology=" + ", ".join(report.gradle_technologies)
                + "; evidencia: configuración Gradle."
            )
        for command in report.documented_gradle_commands:
            state.record_detected_command(command, "archivos Gradle, scripts o CI")
        for path in report.functional_files:
            state.add_source(
                SourceReference("repository", path, "implementación funcional representativa")
            )
        if report.runner_flow:
            state.add_repository_finding(
                "runner_flow=" + " -> ".join(report.runner_flow)
                + "; evidencia: runner/src/main/kotlin/org/printscript/runner/Runner.kt."
            )
        artifact_groups = (
            ("configuración", report.inventory.configuration_files),
            ("documentación", report.inventory.documentation_files),
            ("código fuente", report.inventory.source_files),
            ("tests", report.inventory.test_files),
            ("scripts", report.inventory.script_files),
            ("CI", report.inventory.ci_files),
            ("entry points", report.inventory.entry_points),
        )
        for category, paths in artifact_groups:
            if paths:
                state.add_repository_finding(
                    f"{category}: {', '.join(paths)}; evidencia: rutas del inventario."
                )
        for detection in (*report.detections, *report.conventions):
            paths = ", ".join(item.path for item in detection.evidence)
            state.add_repository_finding(
                f"{detection.category}={detection.name}; evidencia: {paths}."
            )
            for evidence in detection.evidence:
                state.add_source(
                    SourceReference("repository", evidence.path, evidence.detail)
                )
            for command in detection.commands:
                state.record_detected_command(command, paths)
        for path in report.inventory.files_inspected:
            state.record_file_read(path)

    @staticmethod
    def _gradle_evidence(
        contents: Mapping[str, str],
    ) -> tuple[
        dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, str],
        tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]
    ]:
        """Extrae relaciones y señales Gradle sin ejecutar el build."""
        dependencies: dict[str, tuple[str, ...]] = {}
        test_dependencies: dict[str, tuple[str, ...]] = {}
        versions: dict[str, str] = {}
        commands: list[str] = []
        risks: list[str] = []
        test_blocks: dict[str, str] = {}
        for path, content in contents.items():
            if path.endswith("/build.gradle") or path.endswith("/build.gradle.kts"):
                module = path.split("/", 1)[0]
                scoped = re.findall(
                    r"(?m)^\s*(api|implementation|compileOnly|runtimeOnly|"
                    r"testImplementation|testRuntimeOnly|testCompileOnly|"
                    r"testFixturesImplementation)\s*\(?\s*project\s*\(\s*['\"]:([^'\"]+)",
                    content,
                )
                production_scopes = {"api", "implementation", "compileOnly", "runtimeOnly"}
                declared = tuple(dict.fromkeys(
                    target for scope, target in scoped if scope in production_scopes
                ))
                tests = tuple(dict.fromkeys(
                    target for scope, target in scoped if scope not in production_scopes
                ))
                if declared:
                    dependencies[module] = declared
                if tests:
                    test_dependencies[module] = tests
                version = re.search(r"(?m)^version\s*=\s*['\"]([^'\"]+)", content)
                if version:
                    versions[module] = version.group(1)
                test_block = re.search(r"(?s)test\s*\{(.{1,800}?)\n\}", content)
                if test_block:
                    test_blocks[module] = " ".join(test_block.group(1).split())
            commands.extend(ExplorerAgent._gradle_commands(content))
        duplicates: dict[str, list[str]] = {}
        for module, block in test_blocks.items():
            duplicates.setdefault(block, []).append(module)
        repeated = [names for names in duplicates.values() if len(names) > 1]
        if repeated:
            risks.append(
                "risk=maintenance|Configuración de tests duplicada|"
                + ", ".join(f"{name}/build.gradle" for names in repeated for name in names)
                + "|Inferencia: aumenta el costo de cambios de configuración."
            )
        root_build = contents.get("build.gradle.kts", "") or contents.get("build.gradle", "")
        if "installGitHooks" in root_build and any(
            token in root_build for token in ("writeText", "Files.copy", ".git/hooks")
        ):
            risks.append(
                "risk=side_effects|La tarea raíz instala hooks o scripts|build.gradle.kts|"
                "Inferencia: ejecutar esa tarea produce efectos fuera del build declarativo."
            )
        settings = contents.get("settings.gradle.kts", "") or contents.get("settings.gradle", "")
        includes = [
            name.lstrip(":")
            for block in re.findall(r"\binclude\s*\((.*?)\)", settings, re.DOTALL)
            for name in re.findall(r"['\"]([^'\"]+)['\"]", block)
        ]
        repeated_modules = tuple(
            name for name in dict.fromkeys(includes) if includes.count(name) > 1
        )
        if repeated_modules:
            risks.append(
                "risk=gradle_structure|Módulos declarados más de una vez: "
                + ", ".join(repeated_modules)
                + "|settings.gradle.kts|Inferencia: puede confundir el mantenimiento de la configuración."
            )
        if len(set(versions.values())) > 1:
            risks.append(
                "risk=versioning|Versiones de módulos desalineadas|*/build.gradle|"
                "Inferencia: puede dificultar releases coordinados."
            )
        cli_dependencies = dependencies.get("cli", ())
        if len(cli_dependencies) >= 5:
            risks.append(
                "risk=coupling|El CLI depende de numerosos módulos internos|cli/build.gradle|"
                "Inferencia: cambios internos pueden propagarse a la capa CLI."
            )
        if (
            any(path.endswith("/runner/Runner.kt") for path in (f"/{item}" for item in contents))
            and any(path.endswith("/commands/ExecuteCmd.kt") for path in (f"/{item}" for item in contents))
        ):
            risks.append(
                "risk=architecture|Existen dos caminos de ejecución: CLI/adapters y runner|"
                "cli/src/main/kotlin/org/printscript/cli/commands/ExecuteCmd.kt, "
                "runner/src/main/kotlin/org/printscript/runner/Runner.kt|"
                "Inferencia: ambos caminos pueden divergir si evolucionan por separado."
            )
        all_content = "\n".join(contents.values()).casefold()
        technologies = ["Gradle"]
        patterns = (
            (r"kotlin(?:\(\"jvm\"\)|-gradle-plugin)\D{0,30}(\d+\.\d+\.\d+)", "Kotlin Gradle Plugin"),
            (r"javalanguageversion\.of\((\d+)\)", "Java toolchain"),
            (r"spotless(?:-plugin-gradle)?[:'\"\s]+(?:spotless-plugin-gradle:)?(\d+\.\d+\.\d+)", "Spotless"),
            (r"picocli:picocli:(\d+\.\d+\.\d+)", "Picocli"),
            (r"gson:gson:(\d+\.\d+\.\d+)", "Gson"),
            (r"junit-jupiter:(\d+\.\d+\.\d+)", "JUnit Jupiter"),
            (r"foojay-resolver-convention[^\n]*?version\s+[\"'](\d+\.\d+\.\d+)", "Foojay Resolver Convention"),
        )
        for pattern, label in patterns:
            match = re.search(pattern, all_content)
            if match:
                technologies.append(f"{label} {match.group(1)}")
        if "kotlin-test" in all_content:
            technologies.append("kotlin-test")
        runner_content = next(
            (content for path, content in contents.items() if path.endswith("/runner/Runner.kt")),
            "",
        )
        runner_flow = ()
        if all(token in runner_content for token in ("InputStream", "Lexer", "Parser", "Interpreter")) and all(
            token in runner_content for token in ("InputStreamReader", ".lex(", ".parse(", ".execute")
        ):
            runner_flow = ("InputStream", "Lexer", "Parser", "Interpreter")
        elif all(token in runner_content for token in ("Lexer", "Parser", "Interpreter")):
            runner_flow = ("Lexer", "Parser", "Interpreter")
        return (
            dependencies, test_dependencies, versions, tuple(dict.fromkeys(commands)),
            tuple(risks), tuple(technologies), runner_flow,
        )

    @staticmethod
    def _gradle_commands(content: str) -> tuple[str, ...]:
        """Normaliza invocaciones documentadas sin ejecutar Gradle."""
        commands: list[str] = []
        no_value = {"-q", "--quiet", "--stacktrace", "--info", "--debug", "--no-daemon"}
        with_value = {"-p", "--project-dir"}
        for match in re.finditer(r"\./gradlew(?:\.bat)?\s+([^\r\n\"']+)", content):
            tokens = re.findall(r"[^\s\\]+", match.group(1))
            index = 0
            while index < len(tokens):
                token = tokens[index].strip(";,)|")
                if token in no_value or token.startswith(("-D", "-P")):
                    index += 1
                    continue
                if token in with_value:
                    index += 2
                    continue
                if token.startswith("-"):
                    index += 1
                    continue
                if re.fullmatch(r"[A-Za-z][\w:-]*", token):
                    commands.append(f"./gradlew {token}")
                break
        return tuple(dict.fromkeys(commands))

    def _record_memory(self, report: ExplorerReport) -> None:
        if self.project_memory is None:
            return
        try:
            self.project_memory.load()
        except MemoryCorruptionError:
            return
        self.project_memory.update_project_summary(report.architecture_summary)
        self.project_memory.update_architecture(report.architecture_summary)
        modules = report.declared_modules or tuple(
            directory
            for directory in report.inventory.directories
            if "/" not in directory and directory not in {"buildSrc", "docs", ".github"}
        )
        for module in modules:
            self.project_memory.add_module(module)
        for path in report.relevant_files:
            self.project_memory.add_important_file(path)
        for detection in report.detections:
            if detection.category in {
                "language", "framework", "test_framework", "tool", "build_system"
            }:
                self.project_memory.add_technology(detection.name)
            if detection.category in {"dependency", "build_system", "framework"}:
                self.project_memory.add_dependency(detection.name)
            evidence = ", ".join(item.path for item in detection.evidence)
            for command in detection.commands:
                self.project_memory.add_known_command(command, evidence)
        for convention in report.conventions:
            self.project_memory.add_convention(convention.name)
        self.project_memory.record_exploration(
            file_fingerprints=dict(
                report.exploration_metrics.get("file_fingerprints", {})
            ),
            manifests=report.inventory.configuration_files,
        )
        self.project_memory.save()

    @staticmethod
    def _is_configuration(path: str) -> bool:
        candidate = Path(path)
        return candidate.name in CONFIG_NAMES or candidate.name.startswith(
            (".github", ".gitlab", ".circleci")
        )

    @staticmethod
    def _is_documentation(path: str) -> bool:
        candidate = Path(path)
        return (
            candidate.suffix.casefold() in DOCUMENT_EXTENSIONS
            or candidate.stem.casefold() in DOCUMENT_NAMES
        )

    @staticmethod
    def _is_test(path: str) -> bool:
        candidate = Path(path)
        parts = {part.casefold() for part in candidate.parts}
        stem = candidate.stem.casefold()
        return bool(parts & {"test", "tests", "spec", "specs", "__tests__"}) or (
            stem.startswith("test_") or stem.endswith(("_test", ".test", ".spec", "test"))
        )

    @staticmethod
    def _is_script(path: str) -> bool:
        candidate = Path(path)
        return candidate.suffix.casefold() in SCRIPT_EXTENSIONS or bool(
            {part.casefold() for part in candidate.parts} & {"bin", "scripts"}
        )

    @staticmethod
    def _is_ci(path: str) -> bool:
        lowered = path.casefold()
        return (
            lowered.startswith(".github/workflows/")
            or lowered.startswith(".circleci/")
            or Path(path).name.casefold() in {".gitlab-ci.yml", "jenkinsfile", "azure-pipelines.yml"}
        )

    def _gradle_modules(
        self,
        inventory: RepositoryInventory,
        contents: Mapping[str, str],
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Usa settings.gradle como autoridad y separa infraestructura auxiliar."""
        settings_path = next(
            (path for path in ("settings.gradle.kts", "settings.gradle") if path in inventory.files),
            None,
        )
        modules: list[str] = []
        warnings: list[str] = []
        if settings_path is not None:
            content = contents.get(settings_path)
            if content is None and self._read_allowed(settings_path):
                try:
                    candidate = self.repository_root / settings_path
                    if candidate.stat().st_size <= MAX_SELECTED_FILE_BYTES:
                        content = candidate.read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    content = None
            if content:
                declared = [
                    name.lstrip(":")
                    for block in re.findall(r"\binclude\s*\((.*?)\)", content, re.DOTALL)
                    for name in re.findall(r"['\"]([^'\"]+)['\"]", block)
                ]
                modules = list(dict.fromkeys(declared))
                duplicates = sorted(
                    name for name in set(declared) if declared.count(name) > 1
                )
                warnings.extend(
                    f"El módulo '{name}' aparece repetido en {settings_path}."
                    for name in duplicates
                )
        infrastructure = ("buildSrc",) if any(
            path == "buildSrc" or path.startswith("buildSrc/")
            for path in inventory.directories
        ) else ()
        return tuple(modules), infrastructure, tuple(warnings)


class _ExplorerRegistry(ToolRegistry):
    """Autoriza herramientas propias e inyectadas con la misma política de lectura."""

    def __init__(self, policy: PolicyContext, engine: PolicyEngine) -> None:
        super().__init__()
        self.policy = policy
        self.engine = engine

    def register(self, tool: ToolDefinition) -> None:
        """El registro valida el esquema y completa defaults antes de esta guarda."""
        def guarded(**values: Any) -> Any:
            path = values.get("path")
            if isinstance(path, str) and path.strip():
                relative = Path(path)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ToolValidationError("Ruta no permitida.")
                candidate = self.policy.workspace / relative
                if candidate.resolve() != candidate:
                    raise ToolValidationError("Ruta no permitida.")
                values["path"] = relative.as_posix()
            decision = self.engine.evaluate(
                tool.name, values, self.policy, modifies_system=tool.modifies_system,
            )
            if decision.outcome != "allow":
                raise ToolValidationError(decision.reason)
            return tool.executor(**values)

        super().register(replace(tool, executor=guarded))


def build_explorer_registry(
    repository_root: str | Path, *, policy: PolicyContext | None = None,
    engine: PolicyEngine | None = None,
) -> ToolRegistry:
    """Crea cuatro tools de lectura confinadas a la raíz de Explorer."""
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ValueError("La raíz del repositorio debe existir.")

    policy = policy or PolicyContext("explorer", root, AgentToolPermissions(EXPLORER_ALLOWED_TOOLS))
    if policy.workspace != root:
        raise ValueError("El workspace de Explorer no coincide con la política.")
    engine = engine or PolicyEngine(known_tools=EXPLORER_ALLOWED_TOOLS)

    def visible(item: Path) -> bool:
        path = item.relative_to(root).as_posix()
        tool = "list_files" if item.is_dir() else "read_file"
        return engine.evaluate(tool, {"path": path}, policy).outcome == "allow"

    def resolve(relative: str) -> Path:
        candidate = Path(relative)
        if candidate.is_absolute() or any(part in {"..", ".env"} for part in candidate.parts):
            raise ValueError("Ruta no permitida.")
        resolved = (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("La ruta escapa del repositorio.") from error
        return resolved

    def visible_files() -> list[Path]:
        result: list[Path] = []
        pending = [root]
        while pending and len(result) < MAX_DISCOVERED_FILES:
            directory = pending.pop()
            for item in directory.iterdir():
                if item.is_symlink() or item.name == ".env" or not visible(item):
                    continue
                if item.is_dir() and item.name not in IGNORED_DIRECTORIES:
                    pending.append(item)
                elif item.is_file():
                    result.append(item)
        return sorted(result, key=lambda item: item.relative_to(root).as_posix())

    def list_files(path: str = ".") -> list[str]:
        directory = resolve(path)
        if not directory.is_dir():
            raise ValueError("La ruta no es un directorio.")
        return [
            item.relative_to(root).as_posix()
            for item in sorted(directory.iterdir(), key=lambda item: item.name)
            if not item.is_symlink() and item.name not in IGNORED_DIRECTORIES and visible(item)
        ][:MAX_TOOL_RESULTS]

    def find_files(pattern: str) -> list[str]:
        return [
            item.relative_to(root).as_posix()
            for item in visible_files()
            if fnmatch(item.relative_to(root).as_posix(), pattern) or fnmatch(item.name, pattern)
        ][:MAX_TOOL_RESULTS]

    def read_file(path: str) -> str:
        candidate = resolve(path)
        if not candidate.is_file() or candidate.stat().st_size > MAX_SELECTED_FILE_BYTES:
            raise ValueError("Archivo inválido o demasiado grande.")
        return candidate.read_text(encoding="utf-8")

    def search_text(query: str, path: str = ".") -> list[str]:
        if not query.strip():
            raise ValueError("query no puede estar vacío.")
        base = resolve(path)
        if base.is_file() and not visible(base):
            raise ToolValidationError("Lectura no autorizada para search_text.")
        candidates = [base] if base.is_file() else [item for item in visible_files() if item.is_relative_to(base)]
        matches: list[str] = []
        for candidate in candidates:
            try:
                if candidate.stat().st_size > MAX_SELECTED_FILE_BYTES:
                    continue
                for number, line in enumerate(candidate.read_text(encoding="utf-8").splitlines(), 1):
                    if query.casefold() in line.casefold():
                        matches.append(f"{candidate.relative_to(root).as_posix()}:{number}:{line.strip()}")
                        if len(matches) >= MAX_TOOL_RESULTS:
                            return matches
            except (OSError, UnicodeError):
                continue
        return matches

    def schema(properties: dict[str, dict[str, object]], required: list[str] | None = None) -> dict[str, object]:
        return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}

    registry = _ExplorerRegistry(policy, engine)
    definitions = (
        ToolDefinition("list_files", "Lista una carpeta.", schema({"path": {"type": "string", "default": "."}}), list_files, False),
        ToolDefinition("find_files", "Busca archivos por glob.", schema({"pattern": {"type": "string"}}, ["pattern"]), find_files, False),
        ToolDefinition("read_file", "Lee un archivo de texto acotado.", schema({"path": {"type": "string"}}, ["path"]), read_file, False),
        ToolDefinition("search_text", "Busca texto con ruta y línea.", schema({"query": {"type": "string"}, "path": {"type": "string", "default": "."}}, ["query"]), search_text, False),
    )
    for definition in definitions:
        registry.register(definition)
    return registry
