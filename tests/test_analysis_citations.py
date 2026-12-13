"""Citas del informe con recuperación determinista, sin servicios externos."""

from agents.analysis_summary import DeterministicAnalysisSummary
from agents.orchestrator import TextResultPresenter
from core.profiles import ProjectProfile
from core.research_ports import EvidenceFragment
from core.task_state import SourceReference, TaskState
from tests.integration.fakes import FakeMemory, FakeRAG
from tests.integration.scenario_support import researcher_for


def chunk(document, index, section, content, query, score=0.75):
    return EvidenceFragment(
        "rag", f"rag://{document}/{index}", content, score,
        {"document_id": document, "source_name": document, "section": section,
         "query": query, "path_or_url": ("/home/example/docs/spec.md" if document == "printscript-language-spec"
                                           else f"docs/{document}.md")},
    )


class Documentation(FakeRAG):
    def retrieve_filtered(self, query, *, filters=None, limit=5):
        self.calls.append((query, filters, limit))
        if "PrintScript" in query:
            return [chunk("printscript-language-spec", 2, "Arquitectura de procesamiento",
                          "El lexer precede al parser y al interpreter.", query)]
        if "sealed" in query:
            return [
                chunk("sealed", 0, "document", "Sealed classes | Kotlin Documentation", query, .95),
                chunk("sealed", 13, "API request-response handling",
                      "Sealed classes model a fixed set of API responses.", query),
                chunk("sealed", 16, "What's next", "Learn more about inheritance.", query),
            ]
        if "null safety" in query:
            return [chunk("null", 10, "Elvis operator",
                          "Use an alternative value when the expression is null.", query)]
        if "package" in query:
            return [chunk("syntax", 2, "Package definition and imports",
                          "The package declaration precedes imports.", query)]
        return []


def analyze(request):
    state = TaskState.create(request)
    state.add_observation("Tarea clasificada como analysis: sólo lectura.")
    state.add_repository_finding("modules=lexer, parser, interpreter")
    for i in range(24):
        state.add_source(SourceReference("repository", f"src/Module{i}.kt"))
    researcher = researcher_for(FakeMemory(), Documentation(()))
    researcher.profile = ProjectProfile(name="PrintScript")
    researcher.run(request, state)
    return state


def test_report_links_contributions_to_consolidated_chunks_after_many_repository_sources():
    state = analyze("Analizar arquitectura PrintScript, Kotlin sealed classes y null safety")
    report = DeterministicAnalysisSummary().build(state)
    body, bibliography = report.split("## 14. Fuentes principales")
    assert bibliography.count("- [") == 16
    assert bibliography.count("[repository]") == 13
    assert bibliography.count("[rag]") == 3
    assert "El lexer precede al parser" in body
    assert "Sealed classes model a fixed set" in body
    assert "alternative value" in body
    assert "API request-response handling" in bibliography
    assert "docs/sealed.md" in bibliography
    assert "spec.md" in bibliography and "/home/example" not in report
    for number in range(1, 4):
        assert body.count(f"[R{number}]") == bibliography.count(f"[R{number}]") == 1
    assert "rag://printscript-language-spec/2" in bibliography
    assert "rag://sealed/13" in bibliography
    assert "rag://null/10" in bibliography
    assert "rag://sealed/0" not in report and "rag://sealed/16" not in report
    assert any(f.reference == "rag://sealed/0" for f in state.research_fragments)
    state.set_final_result(report)
    output = TextResultPresenter().present(state)
    assert "[consultado:rag] rag://sealed/0" in output
    assert "[utilizado:rag] rag://sealed/0" not in output


def test_general_kotlin_architecture_request_and_overflow_keep_both_citations():
    state = analyze("Explicame la arquitectura de PrintScript. Citá fuentes RAG de Kotlin.")
    for i in range(90):
        state.add_warning(f"{i} " + "texto " * 50)
    report = DeterministicAnalysisSummary().build(state)
    assert len(report) <= DeterministicAnalysisSummary.MAX_OUTPUT_CHARS
    assert all(f"## {i}." in report for i in range(1, 15))
    assert "rag://syntax/2" in report and "rag://printscript-language-spec/2" in report
    assert "package declaration" in report


def test_audit_memory_and_unverified_references_cannot_create_citations():
    state = TaskState.create("Analizar arquitectura")
    state.add_source(SourceReference("project_memory", "task-1", "sealed classes"))
    state.add_source(SourceReference("rag", "rag://doc/2", "Sólo una referencia"))
    state.add_observation('RAG trace: {"used": [{"chunk_id": "other"}]}')
    state.research_fragments = (
        chunk("doc", 2, "API", "Sign in with a valid account.", "Kotlin sealed classes"),
        chunk("other", 1, "Types", "Sealed classes limit inheritance.", "Kotlin sealed classes"),
    )
    report = DeterministicAnalysisSummary().build(state)
    assert "[rag]" not in report and "[R1]" not in report
    assert "Sin fragmentos RAG pertinentes" in report


def test_analysis_reserves_room_for_textual_support_before_six_chunk_limit():
    from agents.researcher import ResearcherAgent

    query = "Kotlin sealed classes"
    titles = [
        chunk("sealed", i, "document", "Sealed classes | Kotlin Documentation", query, .95)
        for i in range(6)
    ]
    example = chunk("sealed", 13, "Example", "Sealed classes limit inheritance.", query)
    spec = chunk("spec", 2, "Flow", "The parser consumes tokens.", "parser flow")
    fragments = [*titles, example, spec]
    accepted = ResearcherAgent._deduplicate_rag(fragments, analysis=True)
    assert len(accepted) == 6 and accepted[:2] == (example, spec)
    assert ResearcherAgent._deduplicate_rag(fragments) == tuple(titles)
