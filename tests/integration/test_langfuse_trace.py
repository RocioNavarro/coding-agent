"""Ciclo completo con un SDK en memoria. Ningún transporte ni credencial real."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

import run_agent
from core.models import LLMResponse, LLMUsage, Message, PlanReview, ToolCall
from core.observability import LangfuseObservabilityClient, NoOpObservabilityClient
from prepare_change_demo import REQUEST
from tests.integration.fakes import ScriptedLLM, FixedSufficiencyEvaluator
from tests.integration.scenario_support import agent_payload
from tests.integration.test_advanced_cli import demo, responses, review_request


class Span:
    """Superficie de Langfuse 4.18: id, trace_id y creación desde el padre."""

    def __init__(self, sdk, parent, **data):
        self.sdk = sdk
        self.parent = parent
        self.id = f"{len(sdk.spans) + 1:016x}"
        self.trace_id = parent.trace_id if parent else f"{len(sdk.spans) + 1:032x}"
        self.data = data
        self.ends = 0
        sdk.spans.append(self)

    def start_observation(self, **data):
        if self.ends:
            self.sdk.errors.append("parent already closed")
        return Span(self.sdk, self, **data)

    def update(self, **data):
        if self.ends:
            self.sdk.errors.append("update after end")
        self.data.update(data)
        if self.sdk.broken:
            raise RuntimeError("update unavailable")

    def end(self):
        self.ends += 1
        if any(s.parent is self and not s.ends for s in self.sdk.spans):
            self.sdk.errors.append("child still open")


class SDK:
    def __init__(self, broken=False):
        self.broken = broken
        self.spans = []
        self.errors = []
        self.flushes = 0

    def start_observation(self, **data):
        return Span(self, None, **data)

    def flush(self):
        self.flushes += 1
        if any(not span.ends for span in self.spans):
            self.errors.append("flush before end")
        if self.broken:
            raise RuntimeError("flush unavailable")

    def named(self, name):
        return [s for s in self.spans if s.data["name"] == name]

    def assert_tree(self):
        root, = [s for s in self.spans if s.parent is None]
        assert root.data["name"] == "orchestrated-task"
        assert not self.named("orchestrated-task-finished")
        assert {s.trace_id for s in self.spans} == {root.trace_id}
        assert all(s.ends == 1 for s in self.spans) and not self.errors
        return root


def test_analysis_tree_real_memory_rag_and_tool(demo, monkeypatch):
    sdk = SDK()
    config = demo.agent_config
    config = replace(config, memory=replace(config.memory, enabled=True))
    call = ToolCall("read-1", "read_file", {"path": "calculator.py"})
    llm = ScriptedLLM((
        {"kind": "analysis", "research_required": True, "rationale": "Consultar contrato"},
        LLMResponse(Message("assistant", "", [call]), "", [call], "fake", LLMUsage(1, 2, 3), 1),
        agent_payload("Calculadora inspeccionada.", files=("calculator.py",),
                      sources=({"origin": "repository", "reference": "calculator.py"},)),
    ))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(replace(demo, agent_config=config),
                                       LangfuseObservabilityClient(sdk))

    def approve(_):
        assert not sdk.spans[0].ends
        assert sdk.named("explorer")[0].ends == sdk.named("researcher")[0].ends == 1
        return PlanReview("approve")

    result = agent.run("Analizá la calculadora en calculator.py", approve)
    assert result.status == "completed", result.final_response
    root = sdk.assert_tree()
    assert root.data["output"] == result.task_state.final_result
    assert root.data["metadata"]["mode"] == "analysis"
    explorer, = sdk.named("explorer")
    researcher, = sdk.named("researcher")
    assert explorer.parent is researcher.parent is root
    assert sdk.named("explorer-strategy")[0].parent is explorer
    assert sdk.named("read_file")[0].parent is explorer
    assert sdk.named("memory-search")[0].parent is researcher
    assert sdk.named("memory-summary-write")[0].parent is root
    assert sdk.named("rag-retrieval") and all(s.parent is researcher for s in sdk.named("rag-retrieval"))
    assert [s.parent for s in sdk.named("llm-completion")] == [
        sdk.named("task-classification")[0], explorer, explorer,
    ]
    assert root.data["metadata"]["llm_usage"] == {"input": 7, "output": 6, "total": 13}


@pytest.mark.parametrize("broken", [False, True])
def test_change_cli_flush_after_root_and_no_repeated_effects(demo, monkeypatch, broken):
    sdk = SDK(broken)
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    monkeypatch.setattr(run_agent, "build_observability_client", lambda: LangfuseObservabilityClient(sdk))
    answers = Mock(side_effect=["a", "s", "s"])
    monkeypatch.setattr("builtins.input", answers)
    assert run_agent.main(["--mode", "change", REQUEST]) == 0
    assert answers.call_count == 3 and sdk.flushes == 1
    root = sdk.assert_tree()
    assert root.data["input"] == REQUEST and root.data["output"]
    meta = root.data["metadata"]
    assert meta["status"] == "completed" and meta["mode"] == "change"
    assert meta["iterations"] == 1 and meta["duration_ms"] > 0
    assert meta["agents"] == ["explorer", "researcher", "implementer", "tester", "reviewer"]
    assert [s.parent.data["name"] for s in sdk.named("llm-completion")] == [
        "task-classification", "explorer", "researcher", "plan-generation", "implementer", "reviewer",
    ]
    assert all(len(sdk.named(name)) == 1 for name in meta["agents"])
    assert sdk.named("apply-changes")[0].parent is sdk.named("implementer")[0]
    assert sdk.named("tester-policy-decision")[0].parent is sdk.named("tester")[0]
    assert sdk.named("evidence-sufficiency-policy")[0].parent is root
    assert [s.data["output"] for s in sdk.named("operation-approval")] == [{"approved": True}] * 2
    assert [s.data["input"]["outcome"] for s in sdk.named("policy-preflight")] == [
        "require_approval", "allow",
    ]


def test_blocked_and_interrupted_tasks_do_not_share_context(demo, monkeypatch):
    sdk = SDK()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses())
    agent = run_agent.build_main_agent(demo, LangfuseObservabilityClient(sdk))
    first = agent.run("password=private-example", Mock(), task_id="same")
    assert first.status == "blocked"
    agent.task_analyzer.analyze = Mock(side_effect=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        agent.run("interrumpida", Mock(), task_id="same")
    roots = [s for s in sdk.spans if not s.parent]
    assert len(roots) == 2 and roots[0].trace_id != roots[1].trace_id
    assert [s.data["metadata"]["status"] for s in roots] == ["blocked", "error"]
    assert roots[0].data["output"] == first.task_state.final_result
    assert roots[1].data["output"] == "KeyboardInterrupt"
    assert "llm_usage" not in roots[1].data["metadata"]
    assert "private-example" not in str([s.data for s in sdk.spans])
    assert all(s.ends == 1 for s in sdk.spans) and not sdk.errors


def test_disabled_and_failing_root_do_not_change_action(demo, monkeypatch):
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses("analysis"))
    sdk = Mock()
    sdk.start_observation.side_effect = RuntimeError("offline")
    for client in (NoOpObservabilityClient(), LangfuseObservabilityClient(sdk)):
        agent = run_agent.build_main_agent(demo, client)
        result = agent.run("Analizá la calculadora", lambda _: PlanReview("approve"))
        assert result.status == "completed"
        assert result.task_state.files_modified == result.task_state.commands_executed == ()
    sdk.start_observation.assert_called_once()


def test_web_fallback_shares_researcher(demo, monkeypatch):
    sdk = SDK()
    config = demo.agent_config
    config = replace(config, permissions=replace(config.permissions, web_search=True),
                     web_search=replace(config.web_search, enabled=True))
    settings = replace(demo, agent_config=config, web_search_enabled=True)
    monkeypatch.setenv("TAVILY_API_KEY", "fake-for-test")
    llm = ScriptedLLM((
        {"kind": "analysis", "research_required": True, "rationale": "Consultar contrato"},
        agent_payload("Calculadora inspeccionada.", files=("calculator.py",),
                      sources=({"origin": "repository", "reference": "calculator.py"},)),
    ))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(settings, LangfuseObservabilityClient(sdk))
    researcher = agent.researcher.delegate
    researcher.sufficiency_evaluator = FixedSufficiencyEvaluator(sufficient=False)
    researcher.web_search.backend = Mock(return_value=[])
    agent.run("Analizá la calculadora", lambda _: PlanReview("approve"))
    sdk.assert_tree()
    assert sdk.named("web-search")[0].parent is sdk.named("researcher")[0]


def test_llm_failure_closes_task_and_redacts_error(demo, monkeypatch):
    sdk = SDK()
    llm = ScriptedLLM((RuntimeError("password=private-example"),))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, LangfuseObservabilityClient(sdk))
    result = agent.run("Analizá la calculadora", Mock())
    root = sdk.assert_tree()
    assert root.data["metadata"]["status"] == result.status == "blocked"
    assert root.data["metadata"]["error_count"] > 0
    assert sdk.named("llm-error")[0].parent is sdk.named("task-classification")[0]
    assert "private-example" not in str([s.data for s in sdk.spans])


def test_recovery_keeps_each_review_and_its_generation_together(demo, monkeypatch):
    sdk = SDK()
    llm = responses(review_attempts=(review_request(),))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, LangfuseObservabilityClient(sdk), "change")
    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=lambda _: True)
    assert result.status == "completed"
    root = sdk.assert_tree()
    reviews = sdk.named("reviewer")
    assert len(reviews) == 2 and all(s.parent is root for s in reviews)
    assert [s.parent for s in sdk.named("llm-completion")[-2:]] == reviews
    assert len(sdk.named("apply-changes")) == len(sdk.named("tester")) == 1
