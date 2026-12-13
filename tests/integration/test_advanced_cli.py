"""Composición pública con un LLM determinista y cinco agentes concretos."""

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock
import subprocess

import pytest
import yaml

import run_agent
from agents.explorer import ExplorerAgent
from agents.implementer import ImplementerAgent
from agents.researcher import ResearcherAgent
from agents.reviewer import GitDiffProvider, ReviewerAgent
from agents.tester import SubprocessValidationExecutor, TesterAgent as AgentTester
from core.config import load_agent_config
from core.models import PlanReview
from core.planned_operations import plan_version
from core.settings import AgentSettings
from prepare_change_demo import COMMAND, REQUEST, prepare_demo
from rag.cli import index_manifest
from tests.integration.fakes import FakeObservability, ScriptedLLM
from tests.integration.scenario_support import agent_payload


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentSettings:
    path = prepare_demo(tmp_path)
    config = load_agent_config(path, environ={})
    monkeypatch.setattr(run_agent, "load_dotenv", lambda: None)
    monkeypatch.setenv("CODING_AGENT_CONFIG", str(path))
    for name in ("WORKSPACE", "RAG_INDEX_PATH", "MEMORY_PATH", "WEB_SEARCH_CONFIG"):
        monkeypatch.delenv("CODING_AGENT_" + name, raising=False)
    monkeypatch.setenv("CODING_AGENT_OBSERVABILITY_ENABLED", "false")
    return AgentSettings(agent_config=config)


BUG_REPORT = (
    "En calculator.py, divide(a, b) actualmente devuelve a * b; esto contradice contract.md, "
    "que especifica que debe devolver a / b."
)


def responses(
    kind: str = "change", *, invalid: tuple[dict, ...] = (), recovery: tuple[dict, ...] = (),
    review_attempts: tuple[dict | str, ...] = (),
    summary: str = "La función divide multiplica los argumentos.",
) -> ScriptedLLM:
    return ScriptedLLM((
        {"kind": kind, "research_required": False, "rationale": "pedido de prueba"},
        agent_payload(
            summary,
            files=("calculator.py",),
            # La trazabilidad del archivo debe sobrevivir aunque el modelo sólo lo mencione.
            sources=(),
        ),
        agent_payload("El contrato exige dividir y conservar la firma."),
        "1. Corregir divide en calculator.py. 2. Validar con pytest.",
        *invalid,
        {"summary": "Corregir divide", "proposed_change": "Usar división",
         "conventions_check": ["Conservar firma"], "changes": [
             {"path": "calculator.py", "old_text": "return a * b",
              "new_text": "return a / b", "explanation": "Cumplir el contrato."}]},
        *recovery,
        *review_attempts,
        {"decision": "approved", "summary": "Cambio validado por pytest y diff.",
         "severity": "none", "issues": [], "required_changes": [],
         "optional_suggestions": [], "confidence": 0.95},
    ))


def test_five_agents_with_real_rag_pytest_and_git(demo, monkeypatch):
    root = demo.agent_config.workspace.path
    before = subprocess.run(COMMAND.split(), cwd=root, capture_output=True, text=True)
    assert before.returncode == 1 and "assert 20 == 5" in before.stdout
    llm = responses(summary=BUG_REPORT)
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    observed = FakeObservability()
    agent = run_agent.build_main_agent(demo, observed, "change")
    assert isinstance(agent.explorer.delegate, ExplorerAgent)
    assert isinstance(agent.researcher.delegate, ResearcherAgent)
    assert isinstance(agent.implementer, ImplementerAgent)
    assert isinstance(agent.tester, AgentTester)
    assert isinstance(agent.tester.executor, SubprocessValidationExecutor)
    assert isinstance(agent.reviewer, ReviewerAgent)
    assert isinstance(agent.reviewer.diff_provider, GitDiffProvider)
    approvals = []
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda op: approvals.append(op) or True)
    state = result.task_state
    assert result.status == "completed", result.final_response
    assert result.selected_agents == ("explorer", "researcher", "implementer", "tester", "reviewer")
    assert [op.target for op in approvals] == ["calculator.py", COMMAND]
    assert state.files_modified == ("calculator.py",)
    scope, = state.impact_scopes
    assert scope.signature == "divide(a, b)" and scope.first_line == scope.last_line == 2
    assert scope.path == "calculator.py" and scope.digest == approvals[0].parameters["sha256"]
    assert scope.tests == scope.consumers == ()
    assert scope.candidate_tests == ("test_calculator.py",)
    impact, = state.verified_impacts
    assert impact.current_fragment == "return a * b" and impact.requested_behavior == REQUEST
    assert impact.technical_references == tuple(s.reference for s in state.sources if s.origin == "rag")
    assert state.evidence_assessment.status == "sufficient"
    assert state.commands_executed == (COMMAND,)
    assert any(src.origin == "rag" for src in state.sources)
    assert state.tool_calls[-1].result["exit_code"] == 0
    assert "1 passed" in state.tool_calls[-1].result["output"]
    assert len(llm.prompts) == 6
    context = str(llm.prompts[-1])
    assert "-    return a * b" in context and "+    return a / b" in context
    assert "1 passed" in context
    assert state.subagent_results[-1].status == "approved"
    assert observed.events[-1].name == "orchestrated-task-finished"
    assert any("Discrepancia respaldada" in item for item in state.observations)
    assert "calculator.py (código observado)" in result.final_response
    assert "(requisito: contract.md)" in result.final_response


@pytest.mark.parametrize("args", [[], ["--mode", "analysis"]])
def test_analysis_blocks_change_before_exploration(demo, monkeypatch, capsys, args):
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    assert run_agent.main([*args, REQUEST]) == 1
    output = capsys.readouterr().out
    assert "modo analysis bloquea" in output
    assert len(llm.prompts) == 1
    assert "return a * b" in (demo.agent_config.workspace.path / "calculator.py").read_text()


@pytest.mark.parametrize("mode", ["analysis", "change"])
def test_analysis_intent_does_not_trigger_writes(demo, monkeypatch, mode):
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses("analysis"))
    agent = run_agent.build_main_agent(demo, FakeObservability(), mode)
    if mode == "analysis":
        assert agent.implementer is agent.tester is agent.reviewer is agent.policy_preflight is None
    result = agent.run("Explicá la calculadora", lambda _: PlanReview("approve"))
    assert result.status == "completed", result.final_response
    assert result.selected_agents == ("explorer",)
    assert result.task_state.files_modified == result.task_state.commands_executed == ()


@pytest.mark.parametrize("answers,code", [
    (["r"], 1), (["a", "n"], 1), (["a", "s", ""], 1), (["a", "s", "s"], 0),
])
def test_cli_decisions(demo, monkeypatch, capsys, answers, code):
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    inputs = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert run_agent.main(["--mode", "change", REQUEST]) == code
    output = capsys.readouterr().out
    if len(answers) > 1:
        assert "return a * b" in output and "return a / b" in output
    if len(answers) > 2:
        assert COMMAND in output and "no lo aísla" in output
    expected = "return a * b" if code else "return a / b"
    assert expected in (demo.agent_config.workspace.path / "calculator.py").read_text()
    assert len(llm.prompts) == (4 if len(answers) == 1 else 5 if code else 6)


@pytest.mark.parametrize("missing", ["write", "run_commands", "read", "rag", "index", "git"])
def test_missing_prerequisites_block_before_llm(demo, monkeypatch, missing):
    config = demo.agent_config
    if missing in {"write", "run_commands", "read"}:
        config = replace(config, permissions=replace(config.permissions, **{missing: False}))
    elif missing == "rag":
        config = replace(config, rag=replace(config.rag, enabled=False))
    elif missing == "index":
        config = replace(config, rag=replace(config.rag, index_path=config.workspace.path / "missing"))
    else:
        monkeypatch.setattr(run_agent.shutil, "which", lambda _: None)
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: pytest.fail("unexpected LLM"))
    with pytest.raises((ValueError, PermissionError)):
        run_agent.build_main_agent(replace(demo, agent_config=config), FakeObservability(), "change")


def test_legacy_request_without_mode_uses_analysis(demo, monkeypatch, capsys):
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses("analysis"))
    monkeypatch.setattr("builtins.input", lambda _: "a")
    assert run_agent.main(["Explicá la arquitectura"]) == 0
    output = capsys.readouterr().out
    assert "Modo: analysis" in output and "Agentes usados: explorer" in output


def test_approval_cannot_override_protected_file(demo, monkeypatch):
    config = demo.agent_config
    profile = replace(config.profile, additional_policies={"protected_paths": ["calculator.py"]})
    settings = replace(demo, agent_config=replace(config, profile=profile))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses())
    agent = run_agent.build_main_agent(settings, FakeObservability(), "change")
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda _: pytest.fail("policy denied before approval"))
    assert result.status == "blocked"
    assert result.task_state.policy_preflight[0]["outcome"] == "deny"
    assert result.task_state.files_modified == result.task_state.commands_executed == ()
    assert "return a * b" in (config.workspace.path / "calculator.py").read_text()


def test_change_requires_individual_approvals_even_without_supervision(demo, monkeypatch):
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses())
    agent = run_agent.build_main_agent(
        replace(demo, supervision_enabled=False), FakeObservability(), "change"
    )
    result = agent.run(REQUEST, lambda _: PlanReview("approve"))
    assert result.status == "blocked" and "approval_required" in result.final_response
    assert result.task_state.files_modified == result.task_state.commands_executed == ()


def test_validation_does_not_inherit_parent_credentials_or_git_redirects(demo, monkeypatch):
    root = demo.agent_config.workspace.path
    monkeypatch.setenv("CODING_AGENT_TEST_TOKEN", "dummy")
    monkeypatch.setenv("GIT_DIR", "another-repository")
    (root / "check_env.py").write_text(
        "import os\nassert 'CODING_AGENT_TEST_TOKEN' not in os.environ\n"
        "assert 'GIT_DIR' not in os.environ\n", encoding="utf-8",
    )
    result = SubprocessValidationExecutor(root).execute("python -B check_env.py", timeout_seconds=10)
    assert result.exit_code == 0
    assert GitDiffProvider(root).get_diff(("calculator.py",)).available


def test_change_planner_distinguishes_planning_and_execution(demo, monkeypatch):
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    agent.run(REQUEST, lambda _: PlanReview("reject"))
    _, (system, context) = llm.prompts[3]
    assert not llm.tools[3] and "no uses herramientas" in system.content
    payload = json.loads(context.content)
    constraints = " ".join(payload["security_constraints"])
    assert payload["task_type"] == "change"
    assert "Sólo lectura" not in constraints and "No ejecutar comandos" not in constraints
    assert "Tester" in constraints and "permitidos y autorizados" in constraints
    assert "Implementer" in constraints and "Aprobar el plan no autoriza" in constraints


def test_analysis_plan_stays_read_only_in_change_session(demo, monkeypatch):
    llm = responses("analysis")
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    result = agent.run("Explicá la calculadora", lambda _: PlanReview("approve"))
    assert "exclusivamente en modo de lectura, sin ejecutar comandos" in result.task_state.approved_plan
    context = run_agent.LLMPlanGenerator(llm).build_compact_evidence(result.task_state)
    assert "No ejecutar comandos, builds ni tests." in context["security_constraints"]


@pytest.mark.parametrize(("fields", "reason"), [
    ({}, "Falta el campo"),
    ({"proposed_change": "  "}, "texto vacío"),
    ({"proposed_change": {"dato": "marca-privada"}}, "tipo incorrecto"),
    ({"proposed_change": "Dividir", "changes": []}, "lista no vacía"),
])
def test_invalid_proposal_blocks_before_preflight(demo, monkeypatch, fields, reason):
    bad = {"summary": "marca-privada", "conventions_check": ["Firma"], **fields}
    llm = responses(invalid=(bad, bad))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    target = demo.agent_config.workspace.path / "calculator.py"
    before = target.read_bytes()
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda _: pytest.fail("Operación inesperada"))
    assert result.status == "blocked" and reason in result.final_response
    assert len(llm.prompts) == 6
    repair = llm.prompts[5][1][-1].content
    assert reason in repair and "marca-privada" not in repair + result.final_response
    assert target.read_bytes() == before
    assert result.task_state.files_modified == result.task_state.commands_executed == ()


def test_repair_precedes_exact_authorization_and_never_repeats_after_it(demo, monkeypatch):
    llm = responses(invalid=({"summary": "Dividir", "proposed_change": ""},))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    approvals = []

    def approve(operation):
        approvals.append((operation.target, len(llm.prompts)))
        return True

    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=approve)
    assert result.status == "completed", result.final_response
    assert approvals == [("calculator.py", 6), (COMMAND, 6)]
    assert len(llm.prompts) == 7 and "return a / b" in str(llm.prompts[-1])
    system = llm.prompts[4][1][0].content
    assert "proposed_change: texto no vacío" in system and "findings" not in system
    assert "proposed_change" in llm.prompts[5][1][-1].content
    assert llm.tools[4] == llm.tools[5] == ()


def test_explorer_records_real_references_without_expanding_writes(demo, monkeypatch):
    root = demo.agent_config.workspace.path
    (root / "test_behavior.py").write_text(
        "from calculator import divide\nassert divide(8, 4) == 2\n"
    )
    (root / "client.py").write_text("from calculator import divide as ratio\nx = ratio(4, 2)\n")
    (root / "unused.py").write_text("from calculator import divide\n")
    before = (root / "calculator.py").read_bytes()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: responses())
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    approvals = []

    def deny(operation):
        approvals.append(operation.target)
        assert (root / "calculator.py").read_bytes() == before
        return False

    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=deny)
    state = result.task_state
    scope, = state.impact_scopes
    assert scope.tests == ("test_behavior.py",) and scope.consumers == ("client.py",)
    assert approvals == ["calculator.py"] and state.policy_preflight
    assert result.status == "blocked" and state.commands_executed == state.files_modified == ()
    assert (root / "calculator.py").read_bytes() == before


@pytest.mark.parametrize("related", [True, False])
def test_targeted_second_exploration_requires_independent_evidence(demo, monkeypatch, related):
    root = demo.agent_config.workspace.path
    # El contrato de divide no documenta esta otra función. El primer barrido
    # acotado encuentra tests con nombres similares, pero sin llamadas.
    target = root / "calculator.py"
    target.write_text("def quotient(a, b):\n    return a * b\n")
    before = target.read_bytes()
    for i in range(17):
        (root / f"test_calculator_{i}.py").write_text("# sin referencias\n")
    if related:
        (root / "test_usage.py").write_text(
            "from calculator import quotient\nassert quotient(8, 4) == 2\n"
        )
    llm = responses(recovery=(agent_payload(
        "Impacto localizado, según inferencia.", files=("calculator.py",),
    ),))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    approvals = []
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda op: approvals.append(op.target) or False)
    state = result.task_state
    assert result.status == "blocked" and len(llm.prompts) == 6
    instruction = json.loads(llm.prompts[5][1][1].content)["instruction"]
    assert "impacto del cambio" in instruction and "calculator.py" in instruction
    assert "tests y consumidores" in instruction
    assert state.commands_executed == state.files_modified == ()
    assert target.read_bytes() == before
    scope, = state.impact_scopes
    assert scope.component == "quotient" and not scope.consumers
    if related:
        assert scope.tests == ("test_usage.py",)
        assert state.evidence_assessment.status == "sufficient"
        assert approvals == ["calculator.py"] and state.policy_preflight
    else:
        assert scope.tests == ()
        assert state.evidence_assessment.missing_information == ("impacto del cambio",)
        assert not approvals and not state.policy_preflight


def test_reported_request_reaches_exact_write_approval_with_local_contract(demo, monkeypatch):
    request = (
        "Corregí el bug de calculator.py mediante un reemplazo localizado. "
        "Reemplazá exclusivamente el fragmento 'return a * b' por 'return a / b'. "
        "No reemplaces la función completa ni reescribas el archivo completo. "
        "Conservá la firma de divide, no modifiques los tests y ejecutá las validaciones autorizadas."
    )
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    root = demo.agent_config.workspace.path
    before = {path: path.read_bytes() for path in root.glob("*.py")}
    approvals = []
    result = agent.run(request, lambda _: PlanReview("approve"),
                       approve_operation=lambda op: approvals.append(op) or False)
    state = result.task_state
    assert result.status == "blocked" and state.evidence_assessment.status == "sufficient"
    operation, = approvals
    assert operation.target == "calculator.py"
    assert operation.parameters["old_text"] == "return a * b"
    assert operation.parameters["new_text"] == "return a / b"
    impact, = state.verified_impacts
    assert impact.technical_references and impact.scope.signature == "divide(a, b)"
    assert len(llm.prompts) == 5
    assert not state.policy_approvals and not state.files_modified and not state.commands_executed
    assert before == {path: path.read_bytes() for path in root.glob("*.py")}


@pytest.mark.parametrize("persistent", [False, True])
def test_review_repair_reuses_real_diff_and_checks_once(demo, monkeypatch, capsys, persistent):
    invalid = {"decision": "marca-privada", "summary": "No reproducir"}
    llm = responses(review_attempts=({}, invalid) if persistent else ({},))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    answers = iter(("a", "s", "s"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    calls = []
    for cls, name in ((ImplementerAgent, "run"), (SubprocessValidationExecutor, "execute"),
                      (GitDiffProvider, "get_diff")):
        original = getattr(cls, name)

        def record(self, *args, _method=original, **kwargs):
            calls.append(kwargs.get("mode", _method.__name__))
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, record)

    code = run_agent.main(["--mode", "change", REQUEST])
    output = capsys.readouterr().out
    assert calls == ["propose_only", "apply_changes", "execute", "get_diff"]
    assert len(llm.prompts) == 7 and llm.tools[-2:] == [(), ()]
    first, repaired = (entry[1] for entry in llm.prompts[-2:])
    assert repaired[:-1] == first and "Falta el campo obligatorio 'decision'" in repaired[-1].content
    assert "1 passed" in first[1].content and "+    return a / b" in first[1].content
    assert "Agentes usados: explorer, researcher, implementer, tester, reviewer" in output
    assert "Iteraciones: 1" in output
    assert "Archivos modificados:\n- calculator.py" in output
    assert f"Validaciones:\n- {COMMAND}: ok" in output
    assert "return a / b" in (demo.agent_config.workspace.path / "calculator.py").read_text()
    if persistent:
        assert code == 1 and "Estado: blocked" in output
        assert "reviewer: falló durante review" in output and "Valor no permitido" in output
        assert "marca-privada" not in output and "reviewer: approved" not in output
    else:
        assert code == 0 and "Estado: completed" in output and "reviewer: approved" in output


@pytest.mark.parametrize("case", ["contracts", "test", "unverified", "conflict", "wrong_expected"])
def test_unresolved_behavior_conflict_blocks_before_approval(demo, monkeypatch, case):
    config = demo.agent_config
    root = config.workspace.path
    summary = "Inspección finalizada."
    if case == "contracts":
        (root / "second.md").write_text(
            "Calculadora en calculator.py. " + "Notas de la especificación. " * 12
            + "divide(a, b) debe devolver a * b."
        )
        manifest = root.parent / "manifest.json"
        data = json.loads(manifest.read_text())
        data["sources"].append(dict(data["sources"][0], name="calculadora-segundo-contrato", path="second.md"))
        manifest.write_text(json.dumps(data))
        index_manifest(manifest, workspace=root)
        config_file = root.parent / "agent.config.yaml"
        settings = yaml.safe_load(config_file.read_text())
        settings["rag"]["sources"] = data["sources"]
        config_file.write_text(yaml.safe_dump(settings))
        demo = replace(demo, agent_config=load_agent_config(config_file, environ={}))
        summary = "No hay contradicciones."
    elif case == "test":
        (root / "test_rule.py").write_text(
            "from calculator import divide\nassert divide(10, 2) == 20\n"
        )
        summary = BUG_REPORT
    elif case == "unverified":
        summary = BUG_REPORT.replace("contract.md", "unknown.md")
    elif case == "conflict":
        summary = "Two specifications conflict. No priority was established."
    else:
        summary = BUG_REPORT.replace("a / b", "a - b")

    before = {path: path.read_bytes() for path in root.glob("*.py")}
    llm = responses(summary=summary)
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda _: pytest.fail("Se solicitó autorización"))
    state = result.task_state
    assert result.status == "blocked" and state.evidence_assessment.status == "insufficient"
    assert state.evidence_assessment.recommended_action == "request_help"
    assert not state.commands_executed and not state.files_modified and not state.policy_approvals
    assert before == {path: path.read_bytes() for path in root.glob("*.py")}
    assert "Fuentes contradictorias" in result.final_response
    assert "calculator.py (código observado)" in result.final_response
    assert "(requisito: contract.md)" in result.final_response
    if case == "contracts":
        assert "(requisito: second.md)" in result.final_response
        assert "Requisitos incompatibles" in result.final_response
    if case == "test":
        assert "test_rule.py (test relacionado)" in result.final_response
        assert "El criterio de test_rule.py difiere" in result.final_response


def test_compatible_test_and_negated_alerts_reach_preflight(demo, monkeypatch):
    root = demo.agent_config.workspace.path
    (root / "test_rule.py").write_text(
        "from calculator import divide\nassert divide(10, 2) == 5\n"
    )
    llm = responses(summary="No hay contradicciones entre fuentes. Sin ambigüedades. No hay riesgos excesivos.")
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    approvals = []
    result = agent.run(REQUEST, lambda _: PlanReview("approve"),
                       approve_operation=lambda op: approvals.append(op.target) or False)
    state = result.task_state
    assert state.evidence_assessment.status == "sufficient"
    assert approvals == ["calculator.py"] and state.policy_preflight
    assert state.verified_impacts[0].behavior.examples[0].expected == 5
    assert not state.commands_executed and not state.files_modified


REVIEW_SUMMARY = (
    "El diff coincide con la corrección prevista: conserva la firma y cambia únicamente el "
    "producto por división. Tester informa que el test terminó correctamente, pero la evidencia "
    "no documenta la autorización individual requerida ni confirma que el comando se eligió "
    "conforme a las instrucciones del repositorio."
)


def review_request(code="missing_execution_evidence", decision="changes_requested"):
    return {
        "decision": decision, "summary": REVIEW_SUMMARY, "severity": "medium",
        "issues": [{"code": code, "message": "Comprobar la operación", "severity": "medium",
                    "evidence": ["calculator.py"]}],
        "required_changes": ["Documentar aprobación y procedencia del comando."],
        "optional_suggestions": [], "confidence": 0.9,
    }


@pytest.mark.parametrize("persistent", [False, True])
def test_documentary_review_uses_verified_batch_without_repeating_effects(demo, monkeypatch, persistent):
    attempts = (review_request(),) * (2 if persistent else 1)
    llm = responses(review_attempts=attempts)
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    agent.implementer.run = Mock(wraps=agent.implementer.run)
    agent.tester.run = Mock(wraps=agent.tester.run)
    agent.tester.executor.execute = Mock(wraps=agent.tester.executor.execute)
    approvals = []
    plan = Mock(return_value=PlanReview("approve"))
    result = agent.run(REQUEST, plan, approve_operation=lambda op: approvals.append(op) or True)
    state = result.task_state
    assert result.status == ("blocked" if persistent else "completed"), result.final_response
    assert result.iterations == plan.call_count == 1
    assert [call.kwargs["mode"] for call in agent.implementer.run.call_args_list] == [
        "propose_only", "apply_changes",
    ]
    assert agent.tester.run.call_count == agent.tester.executor.execute.call_count == 1
    assert [op.target for op in approvals] == ["calculator.py", COMMAND]
    assert len(llm.prompts) == 7 and REVIEW_SUMMARY in str(llm.prompts[-1])
    assert [r.status for r in state.subagent_results if r.subagent_id == "reviewer"] == [
        "changes_requested", "changes_requested" if persistent else "approved",
    ]
    for _, (system, message) in llm.prompts[-2:]:
        assert "agent_configuration" in system.content
        facts = json.loads(message.content)["context"]["facts"]
        batch, = [json.loads(f.removeprefix("Registro del lote: ")) for f in facts
                  if f.startswith("Registro del lote: ")]
        assert batch["plan_version"] == plan_version(state.approved_plan)
        assert batch["planned_operations"] == [op.to_dict() for op in approvals]
        assert batch["policy_approvals"] == [op.fingerprint for op in approvals]
        assert batch["policy_preflight"] == list(state.policy_preflight)
        assert batch["tester_status"] == "passed" and batch["files_modified"] == ["calculator.py"]
        write, check = batch["executed_operations"]
        assert write["individually_approved"] and check["individually_approved"]
        assert [write["fingerprint"], check["fingerprint"]] == batch["policy_approvals"]
        assert write["effect"]["path"] == "calculator.py"
        assert check["effect"]["arguments"] == {"command": COMMAND, "origin": "agent_configuration"}
        assert check["effect"]["result"]["evidence"] == "commands.test"
        assert check["effect"]["result"]["exit_code"] == 0
        assert "1 passed" in check["effect"]["result"]["output"]
    if persistent:
        assert "no pudo confirmar la evidencia" in result.final_response
        assert f"{COMMAND}: ok" in result.final_response


@pytest.mark.parametrize("damage", ["approval", "preflight", "command", "file", "result"])
def test_review_rejects_invalid_execution_records_before_llm(demo, monkeypatch, damage):
    llm = responses()
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    original = agent.tester.run

    def invalidate(instruction, state, *args, **kwargs):
        outcome = original(instruction, state, *args, **kwargs)
        if damage == "approval":
            state._policy_approvals.pop()
        elif damage == "preflight":
            state.record_policy_preflight([])
        elif damage == "command":
            state.tool_calls[-1].arguments["command"] = "different"
        elif damage == "result":
            state.tool_calls[-1].result["exit_code"] = 1
        else:
            path = demo.agent_config.workspace.path / "calculator.py"
            path.write_text(path.read_text() + "# external edit\n")
        return outcome

    monkeypatch.setattr(agent.tester, "run", invalidate)
    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=lambda _: True)
    assert result.status == "blocked" and result.iterations == 1
    assert len(llm.prompts) == 5 and "reviewer: falló" in result.final_response
    assert result.task_state.commands_executed == (COMMAND,)
    assert result.task_state.files_modified == ("calculator.py",)


@pytest.mark.parametrize("code,decision", [
    ("security_violation", "changes_requested"),
    ("missing_execution_evidence", "blocked"),
    ("unknown", "changes_requested"),
])
def test_negative_review_does_not_silently_retry_or_approve(demo, monkeypatch, code, decision):
    llm = responses(review_attempts=(review_request(code, decision),))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=lambda _: True)
    assert result.status == "blocked" and len(llm.prompts) == 6
    assert result.task_state.commands_executed == (COMMAND,)


def test_concrete_review_change_requires_fresh_approval(demo, monkeypatch):
    request = review_request("code_change")
    request["summary"] = "Falta explicitar el tratamiento del divisor cero."
    request["required_changes"] = ["Agregar una comprobación del divisor antes de dividir."]
    change = {"summary": "Comprobar divisor", "proposed_change": "Validar antes de dividir",
              "conventions_check": ["Conservar firma"], "changes": [{
                  "path": "calculator.py", "old_text": "return a / b",
                  "new_text": "if b == 0:\n        raise ZeroDivisionError\n    return a / b",
                  "explanation": "Explicitar el caso cero.",
              }]}
    llm = responses(review_attempts=(
        request, "1. Validar el divisor. 2. Ejecutar pytest.", change,
        agent_payload("La función ahora divide.", files=("calculator.py",)),
    ))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    approvals = []
    plan = Mock(return_value=PlanReview("approve"))
    result = agent.run(REQUEST, plan, approve_operation=lambda op: approvals.append(op) or len(approvals) < 3)
    assert result.status == "blocked" and result.iterations == plan.call_count == 2
    assert [op.target for op in approvals] == ["calculator.py", COMMAND, "calculator.py"], result.final_response
    assert approvals[0].fingerprint != approvals[2].fingerprint
    assert approvals[0].plan_version != approvals[2].plan_version
    assert result.task_state.commands_executed == (COMMAND,)
    assert (demo.agent_config.workspace.path / "calculator.py").read_text() == (
        "def divide(a, b):\n    return a / b\n"
    )


def test_approval_with_pending_required_changes_cannot_complete(demo, monkeypatch):
    review = {**review_request(decision="approved"), "issues": []}
    llm = responses(review_attempts=(review,))
    monkeypatch.setattr(run_agent, "OpenAILLMClient", lambda: llm)
    agent = run_agent.build_main_agent(demo, FakeObservability(), "change")
    result = agent.run(REQUEST, lambda _: PlanReview("approve"), approve_operation=lambda _: True)
    assert result.status == "blocked" and "cambios obligatorios pendientes" in result.final_response
    assert len(llm.prompts) == 6 and result.task_state.commands_executed == (COMMAND,)
