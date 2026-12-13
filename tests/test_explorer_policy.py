"""Autorización del TP2 por invocación, sin red ni repositorios externos."""

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import run_agent
from agents.explorer import ExplorerAgent
from agents.researcher import ResearcherAgent
from core.config import load_agent_config
from core.models import LLMResponse, LLMUsage, Message, ToolCall
from core.observability import NoOpObservabilityClient
from core.settings import AgentSettings
from core.task_state import TaskState
from security.policy_engine import PolicyEngine
from tests.integration.fakes import ScriptedLLM
from tests.integration.scenario_support import agent_payload
from tools.registry import ToolRegistry


@pytest.fixture
def config(tmp_path):
    (tmp_path / "repo").mkdir()
    yaml = tmp_path / "agent.yaml"
    yaml.write_text(
        "workspace: {path: repo}\npermissions: {read: true, web_search: true}\n"
        "web_search: {enabled: true, max_results: 5}\n", encoding="utf-8",
    )
    return load_agent_config(yaml, environ={})


def settings(config, **rules):
    profile = replace(config.profile, additional_policies=rules)
    return AgentSettings(agent_config=replace(config, profile=profile))


@pytest.mark.parametrize("name,args", [
    ("read_file", {"path": "public.md"}), ("list_files", {}),
    ("find_files", {"pattern": "*"}), ("search_text", {"query": "example"}),
])
def test_read_disabled_denies_each_tool_before_execution(config, name, args):
    disabled = replace(config, permissions=replace(config.permissions, read=False))
    agent = ExplorerAgent(repository_root=config.workspace.path, llm_client=Mock(),
                          settings=settings(disabled))
    result = agent.tool_registry.execute(name, args)
    assert not result["success"] and result["result"] is None
    assert "agent.config.yaml" in result["error"]


def test_cli_analysis_guards_indirect_reads_and_preserves_allowed_results(config, monkeypatch):
    root = config.workspace.path
    for path in ("public.md", "private.md", "demo.pem"):
        (root / path).write_text("example", encoding="utf-8")
    (root / "alias.md").symlink_to(root / "private.md")
    monkeypatch.setattr(run_agent, "OpenAILLMClient", Mock())
    main = run_agent.build_main_agent(settings(config, protected_paths=["private.md"]),
                                      NoOpObservabilityClient(), "analysis")
    explorer = main.explorer.delegate
    original = Path.read_text
    reads = []

    def tracked(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracked)
    explorer.explore("Analizar documentación")
    registry = explorer.tool_registry
    for path in ("./private.md", "alias.md", "demo.pem", "../agent.yaml", str(root / "public.md")):
        assert not registry.execute("read_file", {"path": path})["success"]
    assert not registry.execute("read_file", {"path": 1})["success"]
    assert registry.execute("list_files", {})["result"] == ["public.md"]
    assert registry.execute("find_files", {"pattern": "*"})["result"] == ["public.md"]
    assert registry.execute("search_text", {"query": "example"})["result"] == ["public.md:1:example"]
    assert registry.execute("read_file", {"path": "public.md"})["result"] == "example"
    assert set(reads) == {root / "public.md"}


@pytest.mark.parametrize("policy", ["denied_tools", "require_approval_tools"])
def test_injected_tool_never_runs_without_allow(config, policy):
    call = ToolCall("read", "read_file", {"path": "public.txt"})
    llm = ScriptedLLM((
        LLMResponse(Message("assistant", "", [call]), "", [call], "fake", LLMUsage(1, 1, 2), 1),
        agent_payload("Lectura bloqueada."),
    ))
    agent = ExplorerAgent(repository_root=config.workspace.path, llm_client=llm,
                          settings=settings(config, **{policy: ["read_file"]}))
    spy = Mock()
    injected = ToolRegistry()
    injected.register(replace(agent.tool_registry.get("read_file"), executor=spy))
    agent.run("Inspeccionar", TaskState.create("Inspeccionar"), available_tools=injected)
    spy.assert_not_called()
    result = json.loads(llm.prompts[-1][1][-1].content)
    assert not result["success"] and "project_profile" in result["error"]


def test_web_requires_allow_for_each_backend_request(config, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "synthetic")
    evaluate = PolicyEngine.evaluate
    checked = []

    def record(engine, name, args, context):
        checked.append((name, args["query"], args["max_results"]))
        return evaluate(engine, name, args, context)

    monkeypatch.setattr(PolicyEngine, "evaluate", record)
    for restricted in (True, False):
        checked.clear()
        session = settings(config, require_approval_tools=["web_search"] if restricted else [])
        session.web_search_config = {"priority_domains": ["example.org"]}
        provider = ResearcherAgent.from_settings(
            settings=session, llm_client=Mock(), project_memory=None, knowledge_retriever=Mock(),
        ).web_search
        provider.backend = Mock(return_value=[])
        if restricted:
            with pytest.raises(PermissionError, match="project_profile"):
                provider.search("demo")
            provider.backend.assert_not_called()
        else:
            provider.search("demo")
            assert provider.backend.call_count == 2
            assert checked == [("web_search", *call.args) for call in provider.backend.call_args_list]
