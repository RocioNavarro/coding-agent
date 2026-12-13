"""Autorización de efectos reales y bloqueos antes de la primera escritura."""

from dataclasses import replace
from pathlib import Path

import pytest

from agents.orchestrator import MainAgent
from agents.researcher import EvidenceFragment
from agents.tester import (
    CommandOutcome, StaticCommandProvider, SubprocessValidationExecutor, ValidationCommand,
)
from core.config import load_agent_config
from core.models import PlanReview
from core.planned_operations import PlannedOperation, PolicyPreflight
from core.profiles import ProjectProfile
from core.settings import AgentSettings
from security.policy_engine import AgentToolPermissions, PolicyContext, PolicyEngine
from tests.integration.fakes import (
    FakeMemory, FakeRAG, ScriptedCommandRunner, ScriptedPlanner, ScriptedReviewer,
    StaticTaskAnalyzer,
)
from tests.integration.scenario_support import (
    build_tester, explorer_for, implementer_for, researcher_for,
)

TARGET = "src/value.py"
BEFORE = "VALUE = 'before'\n"
AFTER = "VALUE = 'after'\n"
COMMAND = "python -B check.py"


def build_change(root: Path, *, write: bool = True, run_commands: bool = True):
    config_path = root.parent / "permissions.yaml"
    config_path.write_text(
        f"workspace:\n  path: {root.name}\npermissions:\n  read: true\n"
        f"  write: {str(write).lower()}\n  run_commands: {str(run_commands).lower()}\n"
        f"commands:\n  test: {COMMAND}\n", encoding="utf-8",
    )
    config = load_agent_config(config_path, environ={})
    (root / "check.py").write_text(
        "from src.value import VALUE\nassert VALUE == 'after'\nprint('validated')\n",
        encoding="utf-8",
    )
    runner = ScriptedCommandRunner({COMMAND: (CommandOutcome(0, 1.0),)})
    agent = MainAgent(
        task_analyzer=StaticTaskAnalyzer("change"),
        plan_generator=ScriptedPlanner(("Modify the value and validate the change.",)),
        explorer=explorer_for(root, (TARGET, "README.md")),
        researcher=researcher_for(FakeMemory(), FakeRAG((EvidenceFragment(
            "rag", "docs://contract", "Localized contract.", 0.95
        ),))),
        implementer=implementer_for(root, TARGET, BEFORE.strip(), AFTER.strip()),
        tester=build_tester(root, COMMAND, runner),
        reviewer=ScriptedReviewer(("approved",)),
        policy_preflight=PolicyPreflight(
            PolicyEngine(), PolicyContext("main", root, config=config, settings=AgentSettings())
        ),
    )
    return agent, runner


def run_change(agent: MainAgent, approve=lambda op: True):
    return agent.run("Change the value", lambda plan: PlanReview("approve"),
                     approve_operation=approve)


def assert_blocked(result, root: Path, runner: ScriptedCommandRunner) -> None:
    assert result.status == "blocked", result.final_response
    assert result.task_state.files_modified == ()
    assert result.task_state.commands_executed == ()
    assert runner.calls == []
    assert (root / TARGET).read_text(encoding="utf-8") == BEFORE


def test_one_generation_two_approvals_and_real_validation(simple_change_repository):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    agent.tester.executor = SubprocessValidationExecutor(root)
    requested: list[PlannedOperation] = []
    result = run_change(agent, lambda op: requested.append(op) or True)

    assert result.status == "completed", result.final_response
    assert len(agent.implementer.llm_client.prompts) == 1
    assert [op.target for op in requested] == [TARGET, COMMAND]
    assert requested[0].parameters["old_text"] == BEFORE.strip()
    assert requested[0].parameters["new_text"] == AFTER.strip()
    assert len(requested[0].parameters["sha256"]) == 64
    assert tuple(op.fingerprint for op in requested) == result.task_state.policy_approvals
    assert result.task_state.files_modified == (TARGET,)
    assert result.task_state.commands_executed == (COMMAND,)
    assert result.task_state.tool_calls[-1].result["exit_code"] == 0
    assert "validated" in result.task_state.tool_calls[-1].result["output"]
    assert (root / TARGET).read_text(encoding="utf-8") == AFTER
    assert simple_change_repository.modified_files() == (TARGET,)
    assert runner.calls == []


@pytest.mark.parametrize("permission", ["write", "run_commands"])
def test_yaml_deny_prevents_all_effects(simple_change_repository, permission):
    root = simple_change_repository.root
    agent, runner = build_change(root, **{permission: False})
    requests = []
    result = run_change(agent, lambda op: requests.append(op) or True)
    assert_blocked(result, root, runner)
    assert any(d["outcome"] == "deny" for d in result.task_state.policy_preflight)
    assert not requests


@pytest.mark.parametrize("reject", ["modify_file", "run_command", "missing_callback"])
def test_human_rejection_stops_entire_batch(simple_change_repository, reject):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    requested = []

    def approve(op: PlannedOperation) -> bool:
        requested.append(op.operation_type)
        return op.operation_type != reject

    result = run_change(agent, None if reject == "missing_callback" else approve)
    assert_blocked(result, root, runner)
    assert not result.task_state.policy_approvals
    if reject != "missing_callback":
        assert requested[-1] == reject


def test_no_preflight_no_generation_or_effects(simple_change_repository):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    agent.policy_preflight = None
    result = run_change(agent)
    assert_blocked(result, root, runner)
    assert "PolicyPreflight" in result.final_response
    assert agent.implementer.llm_client.prompts == []


@pytest.mark.parametrize("restriction", ["profile", "writer", "tester", "workspace", "command"])
def test_restrictions_are_intersected(simple_change_repository, restriction):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    denied = AgentToolPermissions(allowed_tools=frozenset())
    if restriction == "profile":
        agent.profile = ProjectProfile(additional_policies={"protected_paths": ["src/*"]})
    elif restriction == "writer":
        agent.implementer.policy_context = PolicyContext("implementer", root, denied)
    elif restriction == "tester":
        agent.tester.policy_context = PolicyContext("tester", root, denied)
    elif restriction == "workspace":
        agent.tester.policy_context = PolicyContext("tester", root.parent)
    else:
        agent.tester.profile = ProjectProfile(additional_policies={"denied_commands": [COMMAND]})
    assert_blocked(run_change(agent), root, runner)


@pytest.mark.parametrize("change", ["command", "settings", "file", "profile", "tester_permission"])
def test_change_during_confirmation_is_detected(simple_change_repository, change):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    external = BEFORE + "# external edit\n"

    def approve(operation: PlannedOperation) -> bool:
        if operation.operation_type == "run_command":
            if change == "command":
                agent.tester.providers = (StaticCommandProvider((
                    ValidationCommand("other-check", "configuration", "changed"),
                )),)
            elif change == "profile":
                agent.profile = ProjectProfile(additional_policies={"protected_paths": [TARGET]})
            elif change == "tester_permission":
                agent.tester.policy_context = PolicyContext(
                    "tester", root, AgentToolPermissions(allowed_tools=frozenset())
                )
            elif change == "settings":
                agent.policy_preflight.context.settings.supervision_enabled = False
            else:
                (root / TARGET).write_text(external, encoding="utf-8")
        return True

    result = run_change(agent, approve)
    assert result.status == "blocked"
    assert result.task_state.files_modified == result.task_state.commands_executed == ()
    assert not runner.calls
    expected = external if change == "file" else BEFORE
    assert (root / TARGET).read_text(encoding="utf-8") == expected


def test_approval_required_only_by_tester_is_resolved(simple_change_repository):
    root = simple_change_repository.root
    agent, runner = build_change(root)
    agent.policy_preflight.context.settings.supervision_enabled = False
    agent.tester.policy_context = replace(
        agent.tester.policy_context,
        permissions=AgentToolPermissions(approval_tools=frozenset({"run_command"})),
    )
    requested = []
    result = run_change(agent, lambda op: requested.append(op.target) or True)
    assert result.status == "completed", result.final_response
    assert requested == [COMMAND]
    assert runner.calls == [(COMMAND, 60.0)]
