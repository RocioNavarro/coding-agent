"""Subagente genérico de investigación con memoria, RAG y fallback web."""

from __future__ import annotations

import json
import os
from time import perf_counter
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from agents.analysis_summary import citation_excerpt
from agents.base import AgentContext, AgentExecutionError, AgentInput, BaseAgent
from core.llm_client import LLMClient
from core.observability import ObservabilityClient
from core.research_ports import (
    EvidenceFragment,
    KnowledgeRetriever,
    ProjectMemoryProvider,
    WebSearchProvider,
)
from core.settings import AgentSettings
from core.task_state import SourceOrigin, SourceReference, SubagentResult, TaskState
from core.profiles import ProjectProfile
from security.policy_engine import PolicyContext
from tools.registry import ToolRegistry

__all__ = [
    "EvidenceFragment",
    "KnowledgeRetriever",
    "ProjectMemoryProvider",
    "WebSearchProvider",
    "EvidenceSufficiencyEvaluator",
    "ThresholdSufficiencyEvaluator",
    "ProviderName",
    "ResearchQuery",
    "SufficiencyAssessment",
    "ResearcherResult",
    "ResearcherAgent",
]


RESEARCHER_SYSTEM_PROMPT = """Sos Researcher, un investigador técnico genérico.
Sintetizá exclusivamente la evidencia recuperada y diferenciá repositorio, memoria
del proyecto, RAG, web e inferencias. Indicá contradicciones, incertidumbres y datos
faltantes. No inventes APIs, versiones ni comportamientos. No escribas archivos, no
modifiques código y no solicites tools: los proveedores ya fueron consultados por el
pipeline en el orden memoria, RAG y web sólo como fallback."""


ProviderName = Literal["project_memory", "rag", "web"]


@dataclass(frozen=True)
class ResearchQuery:
    provider: ProviderName
    text: str


@dataclass(frozen=True)
class SufficiencyAssessment:
    """Decisión explícita sobre cobertura, confianza y huecos de evidencia."""

    sufficient: bool
    confidence: float
    missing_information: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sufficient, bool):
            raise ValueError("sufficient debe ser booleano.")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence debe estar entre 0 y 1.")
        object.__setattr__(self, "confidence", float(self.confidence))
        if not all(isinstance(item, str) and item.strip() for item in self.missing_information):
            raise ValueError("missing_information debe contener textos no vacíos.")
        object.__setattr__(
            self,
            "missing_information",
            tuple(item.strip() for item in self.missing_information),
        )


class EvidenceSufficiencyEvaluator(ABC):
    @abstractmethod
    def evaluate(
        self, query: str, fragments: Sequence[EvidenceFragment]
    ) -> SufficiencyAssessment:
        """Evalúa si la evidencia disponible permite responder responsablemente."""


class ThresholdSufficiencyEvaluator(EvidenceSufficiencyEvaluator):
    """Evaluador neutral basado en cantidad, diversidad de origen y relevancia."""

    def evaluate(
        self, query: str, fragments: Sequence[EvidenceFragment]
    ) -> SufficiencyAssessment:
        useful = [fragment for fragment in fragments if fragment.relevance >= 0.5]
        origins = {fragment.origin for fragment in useful}
        confidence = min(1.0, len(useful) * 0.2 + len(origins) * 0.15)
        sufficient = len(useful) >= 2 and len(origins) >= 2
        missing = () if sufficient else ("Falta evidencia suficiente y diversa.",)
        return SufficiencyAssessment(sufficient, confidence, missing)


@dataclass(frozen=True)
class ResearcherResult:
    """Salida completa del pipeline y su representación común persistida."""

    queries_performed: tuple[ResearchQuery, ...]
    sources_recovered: tuple[SourceReference, ...]
    fragments_used: tuple[EvidenceFragment, ...]
    technical_summary: str
    confidence: float
    missing_information: tuple[str, ...]
    web_needed: bool
    web_used: bool
    subagent_result: SubagentResult


class ResearcherAgent(BaseAgent):
    """Investiga en orden fijo y usa web sólo tras evidencia insuficiente."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        project_memory: ProjectMemoryProvider | None,
        knowledge_retriever: KnowledgeRetriever,
        web_search: WebSearchProvider | None = None,
        sufficiency_evaluator: EvidenceSufficiencyEvaluator | None = None,
        name: str = "researcher",
        profile: ProjectProfile | None = None,
    ) -> None:
        super().__init__(
            name=name,
            role="Technical Researcher",
            system_prompt=RESEARCHER_SYSTEM_PROMPT,
            allowed_tools=(),
            llm_client=llm_client,
        )
        self.project_memory = project_memory
        self.knowledge_retriever = knowledge_retriever
        self.web_search = web_search
        self.sufficiency_evaluator = (
            sufficiency_evaluator or ThresholdSufficiencyEvaluator()
        )
        self.profile = profile or ProjectProfile()

    @classmethod
    def from_settings(
        cls,
        *,
        llm_client: LLMClient,
        project_memory: ProjectMemoryProvider | None,
        knowledge_retriever: KnowledgeRetriever,
        settings: AgentSettings,
        sufficiency_evaluator: EvidenceSufficiencyEvaluator | None = None,
        name: str = "researcher",
        profile: ProjectProfile | None = None,
        observability: ObservabilityClient | None = None,
    ) -> "ResearcherAgent":
        """Compone Researcher con el fallback web habilitado por configuración."""
        provider: WebSearchProvider | None = None
        if settings.web_search_enabled and os.getenv("TAVILY_API_KEY"):
            from agents.web_research import ConfiguredWebSearchProvider, WebSearchConfig

            web_config = dict(settings.web_search_config or {})
            web_config.setdefault(
                "priority_domains", list((profile or ProjectProfile()).priority_web_domains)
            )
            config = settings.agent_config
            provider = ConfiguredWebSearchProvider(
                policy_context=PolicyContext(
                    name, config.workspace.path, config=config, settings=settings,
                    profile=config.profile,
                ) if config else None,
                config=WebSearchConfig.from_dict(web_config), observability=observability,
            )
        return cls(
            llm_client=llm_client,
            project_memory=project_memory,
            knowledge_retriever=knowledge_retriever,
            web_search=provider,
            sufficiency_evaluator=sufficiency_evaluator,
            name=name,
            profile=profile,
        )

    def specialization_prompt(self) -> str:
        return (
            "La entrada contiene consultas y fragmentos ya recuperados. Devolvé un "
            "resumen técnico; toda afirmación debe poder vincularse a esos fragmentos."
        )

    def run(
        self,
        instruction: str,
        task_state: TaskState,
        context: AgentContext | None = None,
        available_tools: ToolRegistry | None = None,
    ) -> ResearcherResult:
        if not isinstance(task_state, TaskState):
            raise TypeError("task_state debe ser una instancia de TaskState.")
        started = perf_counter()
        queries: list[ResearchQuery] = []
        rag_audits: list[Mapping[str, Any]] = []
        web_audit: Mapping[str, Any] | None = None
        with self._error_guard(task_state, action="investigar"):
            query = self.build_research_query(instruction, task_state, context)

            memory = ()
            if self.project_memory is not None:
                queries.append(ResearchQuery("project_memory", query))
                memory = self._validate_fragments(
                    self.project_memory.search(query, limit=5), "project_memory"
                )

            rag_fragments: list[EvidenceFragment] = []
            for rag_query in self.build_rag_queries(instruction, task_state):
                queries.append(ResearchQuery("rag", rag_query))
                recovered = self._validate_fragments(
                    self.knowledge_retriever.retrieve_filtered(
                        rag_query,
                        filters=self._build_rag_filters(
                            task_state, context, query=rag_query
                        ),
                        limit=3,
                    ),
                    "rag",
                )
                rag_fragments.extend(recovered)
                audit = self.knowledge_retriever.retrieval_audit()
                if audit:
                    rag_audits.append(audit)
                    task_state.add_observation(
                        "RAG trace: "
                        + json.dumps(self._compact_rag_audit(audit), ensure_ascii=False)
                    )
            rag = self._deduplicate_rag(rag_fragments, analysis=self._is_analysis(task_state))

            repository = self._repository_fragments(task_state, context)
            fragments = list(self._deduplicate_fragments((*repository, *memory, *rag)))
            print(
                f"[Metrics] RAG scope=researcher_total queries={len(rag_audits)} "
                f"chunks_retrieved={len(rag_fragments)} "
                f"chunks_accepted={len(rag)} "
                f"chunks_discarded={max(0, len(rag_fragments) - len(rag))}"
            )
            initial_assessment = self.sufficiency_evaluator.evaluate(query, fragments)
            web_needed = not initial_assessment.sufficient
            web_used = False

            if web_needed and self.web_search is not None:
                queries.append(ResearchQuery("web", query))
                web = self._validate_fragments(
                    self.web_search.search_context(
                        query,
                        limit=5,
                        technologies=self._detected_technologies(task_state),
                        rag_metadata=tuple(
                            metadata
                            for audit in rag_audits
                            for metadata in self._rag_metadata(audit)
                        ),
                    ),
                    "web",
                )
                web_audit = self.web_search.search_audit()
                if web_audit:
                    task_state.add_observation(
                        "WEB trace: "
                        + json.dumps(
                            self._compact_web_audit(web_audit), ensure_ascii=False
                        )
                    )
                fragments.extend(web)
                web_used = True
                final_assessment = self.sufficiency_evaluator.evaluate(query, fragments)
            else:
                final_assessment = initial_assessment

            missing = final_assessment.missing_information
            if web_needed and self.web_search is None:
                if not self._is_analysis(task_state):
                    missing = (*missing, "La búsqueda web no está configurada.")
                task_state.add_observation(
                    "WEB trace: "
                    + json.dumps(
                        {
                            "query": query,
                            "executed_queries": [],
                            "found": [],
                            "used": [],
                            "conclusions": ["La búsqueda web no está disponible."],
                        },
                        ensure_ascii=False,
                    )
                )

            fragments = list(self._deduplicate_fragments(fragments))
            sources = tuple(fragment.to_source() for fragment in fragments)
            for source in sources:
                task_state.add_source(source)
            task_state.add_observation(
                "Researcher partial result: "
                + json.dumps(
                    {
                        "queries_performed": [
                            {"provider": item.provider, "text": item.text}
                            for item in queries
                        ],
                        "sources_recovered": [
                            source.to_dict() for source in sources
                        ],
                    },
                    ensure_ascii=False,
                )
            )
            deterministic = self._is_analysis(task_state)
            try:
                subagent_result = (
                    self._synthesize_deterministic(
                        instruction, task_state, fragments, final_assessment, missing
                    )
                    if deterministic
                    else self._synthesize(
                        instruction, task_state, context, queries, fragments,
                        final_assessment, missing,
                    )
                )
            except Exception:
                print(
                    f"[Metrics] Researcher duration={perf_counter() - started:.2f}s "
                    f"synthesis_mode={'deterministic' if deterministic else 'llm'} "
                    f"outcome=failed {self._query_metrics(queries)} "
                    f"chunks_retrieved={len(rag_fragments)} "
                    f"chunks_accepted={len(rag)} "
                    f"chunks_discarded={max(0, len(rag_fragments) - len(rag))} "
                    f"unique_sources={len(sources)} output_chars=0 approx_tokens=0"
                )
                raise

        if (task_state.inspect_changes or deterministic) and subagent_result.status == "completed":
            task_state.research_fragments = self._deduplicate_fragments((
                *task_state.research_fragments,
                *(item for item in fragments if item.origin == "rag"),
            ))
        task_state.add_source(
            SourceReference(
                "inference",
                f"researcher:{task_state.task_id}",
                subagent_result.summary,
            )
        )
        task_state.add_subagent_result(subagent_result)
        for item in missing:
            task_state.add_warning(item)
        task_state.add_observation(
            f"Researcher usó web: {'sí' if web_used else 'no'}; "
            f"confianza: {final_assessment.confidence:.2f}."
        )
        result = ResearcherResult(
            queries_performed=tuple(queries),
            sources_recovered=sources,
            fragments_used=tuple(fragments),
            technical_summary=subagent_result.summary or subagent_result.result or "",
            confidence=final_assessment.confidence,
            missing_information=tuple(missing),
            web_needed=web_needed,
            web_used=web_used,
            subagent_result=subagent_result,
        )
        output = result.technical_summary
        print(
            f"[Metrics] Researcher duration={perf_counter() - started:.2f}s "
            f"synthesis_mode={'deterministic' if deterministic else 'llm'} "
            f"outcome=completed {self._query_metrics(queries)} "
            f"chunks_retrieved={len(rag_fragments)} "
            f"chunks_accepted={len(rag)} "
            f"chunks_discarded={max(0, len(rag_fragments) - len(rag))} "
            f"unique_sources={len(sources)} output_chars={len(output)} "
            f"approx_tokens={(len(output) + 3) // 4}"
        )
        return result

    @staticmethod
    def _query_metrics(queries: Sequence[ResearchQuery]) -> str:
        memory_queries = sum(item.provider == "project_memory" for item in queries)
        rag_queries = sum(item.provider == "rag" for item in queries)
        return (
            f"memory_queries={memory_queries} rag_queries={rag_queries} "
            f"total_research_queries={len(queries)}"
        )

    def build_research_query(
        self,
        instruction: str,
        task_state: TaskState,
        context: AgentContext | None = None,
    ) -> str:
        """Produce una consulta breve para memoria, sin inventarios ni pedido duplicado."""
        parts = ["Investigación técnica: " + self._compact_instruction(instruction)]
        confirmed = self._detected_technologies(task_state)
        if confirmed:
            parts.append("Tecnologías confirmadas por Explorer: " + ", ".join(confirmed))
        if self.profile.expected_technologies:
            parts.append(
                "Hipótesis secundarias del perfil: "
                + ", ".join(self.profile.expected_technologies)
            )
        if self.profile.search_tags:
            parts.append("Tags de búsqueda del perfil: " + ", ".join(self.profile.search_tags))
            task_state.add_observation(
                "Tags usados en consultas: " + ", ".join(self.profile.search_tags)
            )
        if self.profile.rag_sources:
            references = tuple(source.name for source in self.profile.rag_sources)
            task_state.add_observation(
                "Fuentes RAG efectivas consideradas: " + ", ".join(references)
            )
        return "\n".join(parts)

    def build_rag_queries(
        self, instruction: str, task_state: TaskState
    ) -> tuple[str, ...]:
        """Deriva necesidades concretas en queries cortas y trazables."""
        text = f"{instruction} {task_state.original_request}".casefold()
        project_name = self.profile.name.strip() if self.profile.name else ""
        queries: list[str] = []
        analysis_terms = {"arquitectura", "architecture", "módulo", "modulo", "module"}
        if project_name and any(term in text for term in analysis_terms):
            queries.extend(
                (
                    f"{project_name} language architecture modules",
                    f"{project_name} lexer parser interpreter flow",
                    f"{project_name} language specification",
                )
            )
        technologies = {item.casefold() for item in self._detected_technologies(task_state)}
        if "kotlin" in technologies and "gradle" in technologies and any(
            term in text for term in analysis_terms
        ):
            queries.append("Kotlin Gradle multi-module architecture")
        if "sealed" in text:
            queries.append("Kotlin sealed classes")
        if "null safety" in text or "nulabilidad" in text:
            queries.append("Kotlin null safety")
        if (self._is_analysis(task_state) and "kotlin" in text
                and any(term in text for term in analysis_terms)
                and not any(term in text for term in ("sealed", "null safety", "nulabilidad"))):
            queries.append("Kotlin basic syntax package imports")
        if not queries:
            subject = project_name or "project"
            queries.append(f"{subject} {self._compact_instruction(instruction, limit=160)}")
        return tuple(dict.fromkeys(queries))

    def _build_rag_filters(
        self, state: TaskState, context: AgentContext | None, *, query: str | None = None
    ) -> dict[str, tuple[str, ...]]:
        filters: dict[str, list[str]] = {}
        supported = {"technology", "language", "framework", "source_type", "module", "tags", "source"}
        for finding in state.repository_findings:
            prefix, separator, remainder = finding.partition("=")
            key = prefix.strip().casefold()
            if separator and key in supported:
                value = remainder.split(";", 1)[0].strip()
                if value:
                    filters.setdefault(key, []).append(value)
        if context is not None:
            for fact in context.facts:
                if not fact.startswith("rag_filter:"):
                    continue
                expression = fact.removeprefix("rag_filter:")
                key, separator, value = expression.partition("=")
                key = key.strip().casefold()
                if separator and key in supported and value.strip():
                    filters.setdefault(key, []).append(value.strip())
        if query and self.profile.name and self.profile.name.casefold() in query.casefold():
            matching_sources = tuple(
                source.name
                for source in self.profile.rag_sources
                if self.profile.name.casefold() in source.name.casefold()
            )
            if matching_sources:
                return {"source": matching_sources}
        if query and "kotlin" in query.casefold():
            return {"tags": ("kotlin",)}
        if self.profile.search_tags:
            filters.setdefault("tags", []).extend(self.profile.search_tags)
        return {key: tuple(dict.fromkeys(values)) for key, values in filters.items()}

    @staticmethod
    def _compact_rag_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
        def summarize(items: object) -> list[dict[str, Any]]:
            if not isinstance(items, list):
                return []
            return [
                {
                    "chunk_id": item.get("chunk_id"),
                    "score": item.get("score"),
                    "document_id": item.get("metadata", {}).get("document_id"),
                    "source_name": item.get("metadata", {}).get("source_name"),
                    "path_or_url": item.get("metadata", {}).get("path_or_url"),
                    "section": item.get("metadata", {}).get("section"),
                    "tags": item.get("metadata", {}).get("tags", []),
                }
                for item in items
                if isinstance(item, dict)
            ]

        return {
            "query": audit.get("query"),
            "filters": audit.get("filters", {}),
            "retrieved": summarize(audit.get("retrieved_chunks")),
            "used": summarize(audit.get("used_chunks")),
            "discarded": summarize(audit.get("discarded_chunks")),
            "scores": audit.get("scores", {}),
            "documents": audit.get("documents", []),
            "conclusions": audit.get("conclusions", []),
            "sufficiency": audit.get("sufficiency", {}),
        }

    @staticmethod
    def _detected_technologies(state: TaskState) -> tuple[str, ...]:
        categories = {
            "technology", "language", "framework", "test_framework",
            "tool", "build_system",
        }
        values = []
        for finding in state.repository_findings:
            prefix, separator, remainder = finding.partition("=")
            if separator and prefix.strip().casefold() in categories:
                value = remainder.split(";", 1)[0].strip()
                if value:
                    values.append(value)
        return tuple(dict.fromkeys(values))

    @staticmethod
    def _rag_metadata(
        audit: Mapping[str, Any] | None,
    ) -> tuple[Mapping[str, Any], ...]:
        if not audit or not isinstance(audit.get("used_chunks"), list):
            return ()
        return tuple(
            item["metadata"]
            for item in audit["used_chunks"]
            if isinstance(item, dict) and isinstance(item.get("metadata"), dict)
        )

    @staticmethod
    def _compact_web_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
        def results(name: str) -> list[dict[str, Any]]:
            values = audit.get(name)
            if not isinstance(values, list):
                return []
            return [
                {
                    "url": item.get("url"),
                    "title": item.get("title"),
                    "snippet": item.get("snippet"),
                    "domain": item.get("domain"),
                    "priority": item.get("priority"),
                }
                for item in values
                if isinstance(item, dict)
            ]

        return {
            "query": audit.get("query"),
            "executed_queries": audit.get("executed_queries", []),
            "found": results("found"),
            "used": results("used"),
            "conclusions": audit.get("conclusions", []),
        }

    def _synthesize(
        self,
        instruction: str,
        state: TaskState,
        context: AgentContext | None,
        queries: Sequence[ResearchQuery],
        fragments: Sequence[EvidenceFragment],
        assessment: SufficiencyAssessment,
        missing: Sequence[str],
    ) -> SubagentResult:
        bounded_fragments = [
            {
                **item.to_dict(),
                "content": item.content[:1_200],
            }
            for item in fragments[:12]
        ]
        corroboration = self._processing_flow_corroboration(fragments, state)
        facts = (
            f"Consultas: {json.dumps([query.__dict__ for query in queries], ensure_ascii=False)}",
            f"Fragmentos aceptados: {json.dumps(bounded_fragments, ensure_ascii=False)}",
            f"Confianza evaluada: {assessment.confidence}",
            f"Información faltante: {json.dumps(list(missing), ensure_ascii=False)}",
            corroboration,
        )
        selected = context or AgentContext()
        agent_input = AgentInput(
            instruction=instruction,
            task_id=state.task_id,
            context=AgentContext(
                facts=(*selected.facts, *facts),
                sources=selected.sources,
                files=selected.files,
                constraints=(
                    *selected.constraints,
                    "No agregar afirmaciones sin respaldo en los fragmentos.",
                ),
            ),
        )
        def _reject_tool_calls(response):
            if response.tool_calls:
                raise AgentExecutionError("Researcher no puede solicitar tools.")

        base_result = self._complete_and_parse(
            agent_input, ToolRegistry(), _reject_tool_calls
        )
        sources = tuple(fragment.to_source() for fragment in fragments)
        summary = base_result.summary
        if corroboration.startswith("HECHO CONFIRMADO") and corroboration not in summary:
            summary = f"{summary}\n{corroboration}".strip()
        return SubagentResult(
            subagent_id=base_result.subagent_id,
            task=base_result.task,
            status="completed" if assessment.sufficient else "blocked",
            result=summary,
            error=base_result.error,
            summary=summary,
            findings=tuple(dict.fromkeys((*base_result.findings, corroboration))),
            recommendations=base_result.recommendations,
            requested_tool_calls=(),
            sources=sources,
            files_relevant=base_result.files_relevant,
            blockers=tuple(missing),
            confidence=assessment.confidence,
        )

    def _synthesize_deterministic(
        self,
        instruction: str,
        state: TaskState,
        fragments: Sequence[EvidenceFragment],
        assessment: SufficiencyAssessment,
        missing: Sequence[str],
    ) -> SubagentResult:
        """Sintetiza evidencia de analysis localmente, sin invocar al LLM."""
        repository = [item for item in fragments if item.origin == "repository"]
        rag = [item for item in fragments if item.origin == "rag"]
        memory = [item for item in fragments if item.origin == "project_memory"]
        corroboration = self._processing_flow_corroboration(fragments, state)

        def references(items: Sequence[EvidenceFragment], limit: int = 10) -> str:
            return ", ".join(item.reference for item in items[:limit]) or "Ninguna."

        useful_missing = tuple(
            item for item in missing if "búsqueda web" not in item.casefold()
        )
        sections = [
            "Evidencia confirmada del repositorio: " + references(repository),
            "Fragmentos RAG aceptados por Researcher: " + references(rag),
            "Coincidencias entre repositorio y RAG: " + corroboration,
            "Inferencias razonables: las responsabilidades detalladas deben validarse contra los archivos citados.",
            "Información no confirmada: " + ("; ".join(useful_missing) or "Ninguna adicional."),
            "Fuentes consultadas: " + references(fragments, 16),
            "Evidencia descartada o insuficiente: consultar las entradas RAG trace del estado.",
        ]
        summary = "\n".join(sections)
        has_minimum = bool(repository or rag or memory)
        return SubagentResult(
            subagent_id=self.name,
            task=instruction,
            status="completed" if has_minimum else "blocked",
            result=summary,
            summary=summary,
            findings=(corroboration,),
            recommendations=useful_missing,
            sources=tuple(item.to_source() for item in fragments),
            files_relevant=tuple(item.reference for item in repository[:20]),
            blockers=() if has_minimum else ("No se recuperó evidencia mínima.",),
            confidence=assessment.confidence if has_minimum else 0.0,
        )

    @staticmethod
    def _deduplicate_rag(
        fragments: Sequence[EvidenceFragment], *, limit: int = 6, analysis: bool = False
    ) -> tuple[EvidenceFragment, ...]:
        if analysis:
            # Una misma referencia puede responder mejor a la segunda consulta.
            # Reservar lugar para documentos distintos antes del límite global.
            preferred = {}
            ranked = sorted(fragments, key=lambda item: item.relevance, reverse=True)
            for item in ranked:
                excerpt = citation_excerpt(item)
                if not excerpt:
                    continue
                meta = item.metadata or {}
                document = meta.get("document_id") or meta.get("source_name") or item.reference
                prior = preferred.get(document)
                if prior is None or len(citation_excerpt(prior).split()) < 8 <= len(excerpt.split()):
                    preferred[document] = item
            unique = {}
            for item in (*preferred.values(), *ranked):
                unique.setdefault((item.reference, item.content), item)
            return tuple(unique.values())[:limit]

        best: dict[tuple[str, str], EvidenceFragment] = {}
        for fragment in fragments:
            key = (fragment.reference, fragment.content)
            previous = best.get(key)
            if previous is None or fragment.relevance > previous.relevance:
                best[key] = fragment
        return tuple(sorted(best.values(), key=lambda item: item.relevance, reverse=True)[:limit])

    @staticmethod
    def _deduplicate_fragments(
        fragments: Sequence[EvidenceFragment],
    ) -> tuple[EvidenceFragment, ...]:
        best: dict[tuple[str, str, str, str, str], EvidenceFragment] = {}
        for fragment in fragments:
            metadata = fragment.metadata or {}
            key = (
                fragment.origin,
                str(metadata.get("source_name", "")),
                str(metadata.get("path_or_url", fragment.reference)),
                str(metadata.get("section", "")),
                str(metadata.get("chunk_id", fragment.reference)),
            )
            previous = best.get(key)
            if previous is None or fragment.relevance > previous.relevance:
                best[key] = fragment
        return tuple(best.values())

    @staticmethod
    def _is_analysis(state: TaskState) -> bool:
        return any(
            observation.startswith("Tarea clasificada como analysis:")
            for observation in state.observations
        )

    @staticmethod
    def _processing_flow_corroboration(
        fragments: Sequence[EvidenceFragment], state: TaskState
    ) -> str:
        terms = ("lexer", "parser", "interpreter")
        rag_confirmed = any(
            fragment.origin == "rag"
            and fragment.metadata.get("source_name") == "printscript-language-spec"
            and "arquitectura de procesamiento" in str(fragment.metadata.get("section", "")).casefold()
            and all(term in fragment.content.casefold() for term in terms)
            for fragment in fragments
        )
        repository_text = " ".join(
            [*state.repository_findings]
            + [source.reference for source in state.sources if source.origin == "repository"]
            + [fragment.reference + " " + fragment.content for fragment in fragments if fragment.origin == "repository"]
        ).casefold()
        repository_confirmed = all(term in repository_text for term in terms)
        if rag_confirmed and repository_confirmed:
            return "HECHO CONFIRMADO — El flujo lexer → parser → interpreter está respaldado por el repositorio y la especificación RAG."
        if rag_confirmed or repository_confirmed:
            return "CONFIRMACIÓN PARCIAL — El flujo lexer → parser → interpreter tiene respaldo en una sola clase de evidencia."
        return "NO CONFIRMADO — No hay evidencia suficiente del flujo lexer → parser → interpreter."

    @staticmethod
    def _compact_instruction(value: str, *, limit: int = 240) -> str:
        text = " ".join(value.split())
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    @staticmethod
    def _validate_fragments(
        fragments: Sequence[EvidenceFragment], expected_origin: SourceOrigin
    ) -> tuple[EvidenceFragment, ...]:
        result = tuple(fragments)
        if not all(isinstance(item, EvidenceFragment) for item in result):
            raise AgentExecutionError("Un proveedor devolvió fragmentos inválidos.")
        if any(item.origin != expected_origin for item in result):
            raise AgentExecutionError(
                f"El proveedor {expected_origin} devolvió un origen incorrecto."
            )
        return result

    @staticmethod
    def _repository_fragments(
        state: TaskState, context: AgentContext | None
    ) -> tuple[EvidenceFragment, ...]:
        sources = [source for source in state.sources if source.origin == "repository"]
        if context is not None:
            sources.extend(source for source in context.sources if source.origin == "repository")
        return tuple(
            EvidenceFragment(
                "repository",
                source.reference,
                source.summary or f"Evidencia del repositorio: {source.reference}",
            )
            for source in sources
        )
