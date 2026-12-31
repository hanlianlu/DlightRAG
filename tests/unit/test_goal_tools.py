# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The goal tools carry a turn's identity and round context; authority lives behind the service."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.goals.goal import (
    BLOCKED_AFTER_ROUNDS,
    DEFAULT_MAX_ROUNDS,
    GOAL_INVALID_TRANSITION,
    GOAL_STALE_REVISION,
    Goal,
)
from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.agent_modules.goals.module import GoalsModule, GoalTurn
from dlightrag.agent_modules.goals.tools import (
    GOAL_TOOL_NAMES,
    CreateGoalArgs,
    GetGoalArgs,
    GoalHost,
    UpdateGoalArgs,
    goal_tool_declarations,
    goal_tools,
)
from dlightrag.engine.agent.run.bindings import RunToolClaim
from dlightrag.engine.agent.run.composer import child_forbidden_tools, compose
from dlightrag.engine.agent.run.contract import NO_FACTS, Accepted, Door, RunFacts, Shape
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult
from tests.support.goals import FakeGoalStore
from tests.support.modules import PLAN, registry_of, run_services
from tests.support.tool_helpers import tool_runtime
from tests.support.tool_shapes import ToolShape

_OWNER = "owner-1"
_SESSION = "session-1"
_RUN = "run-1"


def _service(*, goal_round: int | None = None) -> tuple[GoalService, FakeGoalStore]:
    store = FakeGoalStore()
    return GoalService(store=store), store


def _tools(
    service: GoalService,
    *,
    goal_round: int | None = None,
    completion_refusal: Any = None,
    goal: Goal | None = None,
) -> dict[str, AgentTool]:
    """The tools of a Run admitted with ``goal``, or with none."""
    host = GoalHost(
        service=service,
        owner_id=_OWNER,
        run_id=_RUN,
        session_id=_SESSION,
        goal_round=goal_round,
        completion_refusal=completion_refusal,
        seen=None if goal is None else (goal.id, goal.revision),
    )
    return {tool.name: tool for tool in goal_tools(host=host)}


async def _call(tool: AgentTool, args: BaseModel) -> ToolResult:
    return await tool.execute(args, tool_runtime(tool_name=tool.name))


async def _seed(service: GoalService, **kwargs: int) -> Goal:
    return await service.create(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id=_RUN,
        objective="finish the sealed Polestar model",
        max_rounds=kwargs.get("max_rounds", 4),
    )


def test_the_goal_tools_are_declared_with_their_replay_facts() -> None:
    tools = _tools(_service()[0])

    assert tuple(tools) == GOAL_TOOL_NAMES
    assert [declaration.name for declaration in goal_tool_declarations()] == list(GOAL_TOOL_NAMES)
    assert tools["create_goal"].replay_policy == "never"
    assert tools["update_goal"].replay_policy == "never"
    assert tools["get_goal"].replay_policy == "replayable"
    assert tools["get_goal"].read_only
    for tool in tools.values():
        assert tool.description


def test_a_skills_own_statement_of_done_is_what_achieved_means_and_the_host_checks_only_the_delivery() -> (
    None
):
    """The goal section states the full contract; tool descriptions stay concise without duplicating it."""
    from dlightrag.agent_modules.goals.module import GOAL_GUIDANCE

    create = next(d for d in goal_tool_declarations() if d.name == "create_goal").description
    update = next(d for d in goal_tool_declarations() if d.name == "update_goal").description
    assert "in its own words when its work is done" in GOAL_GUIDANCE
    assert "that is what achieved means" in GOAL_GUIDANCE
    assert "A delivery that passes is not the work done" in GOAL_GUIDANCE
    assert "where it does" in GOAL_GUIDANCE and "refusal to complete" in GOAL_GUIDANCE
    assert "statement of done" in create
    # the gate itself is unchanged: an unattested sealed delivery still refuses complete
    assert "`update_goal complete` is a refusal" in GOAL_GUIDANCE
    assert "sealed delivery is attested" in update


@pytest.mark.asyncio
async def test_complete_is_refused_while_a_sealed_skill_delivery_is_unattested() -> None:
    """A skipped read or unpassed verifier leaves the goal active; blocked is the honest exit."""
    service, _ = _service()
    await _seed(service)
    tools = _tools(service, completion_refusal=lambda: "required read was skipped")
    result = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="complete"),
    )

    assert result.is_error
    assert "goal_completion_unattested" in result.text_content
    assert "required read was skipped" in result.text_content
    assert "still active" in result.text_content
    stored = await service.get(owner_id=_OWNER, session_id=_SESSION)
    assert stored is not None and stored.phase.value == "active"


@pytest.mark.asyncio
async def test_the_completion_gate_is_not_consulted_for_other_actions() -> None:
    service, _ = _service()
    await _seed(service)
    tools = _tools(service, completion_refusal=lambda: "delivery is not attested")
    result = await _call(
        tools["get_goal"],
        GetGoalArgs(),
    )

    assert not result.is_error
    assert result.text_content.startswith("goal ")


@pytest.mark.asyncio
async def test_blocked_still_ends_a_goal_the_completion_gate_refused() -> None:
    service, _ = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal, completion_refusal=lambda: "delivery is not attested")
    result = await _call(
        tools["update_goal"],
        UpdateGoalArgs(
            action="blocked",
            blocked_reason="the sealed model cannot reconcile the supplier-finance balance",
        ),
    )

    assert not result.is_error
    stored = await service.get(owner_id=_OWNER, session_id=_SESSION)
    assert stored is not None and stored.phase.value == "blocked"


def test_a_goal_cap_has_no_product_ceiling() -> None:
    assert CreateGoalArgs(objective="one long task").max_goal_rounds == DEFAULT_MAX_ROUNDS
    assert CreateGoalArgs(objective="one long task", max_goal_rounds=1_000).max_goal_rounds == 1_000
    updated = UpdateGoalArgs(
        action="edit",
        max_goal_rounds=1_000,
    )
    assert updated.max_goal_rounds == 1_000
    # The argument schema states the default the model must size above.
    cap = CreateGoalArgs.model_fields["max_goal_rounds"].description
    assert cap is not None
    assert f"default is {DEFAULT_MAX_ROUNDS}" in cap


@pytest.mark.asyncio
async def test_create_returns_the_goal_its_revision_and_its_rounds() -> None:
    service, store = _service()

    result = await _call(
        _tools(service)["create_goal"],
        CreateGoalArgs(objective="finish the sealed Polestar model"),
    )

    assert not result.is_error
    assert store.rows[(_OWNER, _SESSION)] is not None
    goal = store.rows[(_OWNER, _SESSION)]
    assert goal.id in result.text_content
    assert f"rounds 0/{DEFAULT_MAX_ROUNDS}" in result.text_content
    # The tool result tells the model what happens after this Run, so it need not infer it.
    assert "continues it automatically" in result.text_content
    assert (
        "if the process restarts, recovery takes the durable goal up again" in result.text_content
    )
    assert result.details is not None
    assert result.details["goal_action"] == "create"
    assert result.details["goal_id"] == goal.id


@pytest.mark.asyncio
async def test_get_says_when_the_conversation_carries_nothing() -> None:
    service, _ = _service()

    empty = await _call(_tools(service)["get_goal"], GetGoalArgs())
    assert not empty.is_error
    assert empty.text_content == "this conversation carries no goal"

    seeded = await _seed(service)
    found = await _call(_tools(service)["get_goal"], GetGoalArgs())
    assert seeded.id in found.text_content


@pytest.mark.asyncio
async def test_a_goal_round_can_complete_but_not_create_edit_pause_or_resume() -> None:
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service, goal_round=1, goal=goal)

    created = await _call(tools["create_goal"], CreateGoalArgs(objective="another"))
    assert created.is_error
    assert "direct human turn" in created.text_content

    for action in ("edit", "pause", "resume"):
        refused = await _call(
            tools["update_goal"],
            UpdateGoalArgs(action=action, objective="new"),
        )
        assert refused.is_error, action
        assert "human" in refused.text_content

    completed = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="complete"),
    )
    assert not completed.is_error
    assert store.rows[(_OWNER, _SESSION)].phase == "complete"


@pytest.mark.asyncio
async def test_a_goal_round_cannot_block_before_its_third_round() -> None:
    service, store = _service()
    goal = await _seed(service)

    refused = await _call(
        _tools(service, goal_round=1, goal=goal)["update_goal"],
        UpdateGoalArgs(
            action="blocked",
            blocked_reason="the filings portal is down",
        ),
    )
    assert refused.is_error
    assert f"needs {BLOCKED_AFTER_ROUNDS} rounds started" in refused.text_content

    # Three started rounds are the reference threshold; the same call then moves the goal.
    mature = Goal(
        id=goal.id,
        revision=goal.revision,
        objective=goal.objective,
        phase=goal.phase,
        max_rounds=goal.max_rounds,
        rounds_started=BLOCKED_AFTER_ROUNDS,
    )
    store.rows[(_OWNER, _SESSION)] = mature
    blocked = await _call(
        _tools(service, goal_round=BLOCKED_AFTER_ROUNDS, goal=goal)["update_goal"],
        UpdateGoalArgs(
            action="blocked",
            blocked_reason="the filings portal is down",
        ),
    )
    assert not blocked.is_error
    assert store.rows[(_OWNER, _SESSION)].blocked_reason == "the filings portal is down"


@pytest.mark.asyncio
async def test_a_human_turn_blocks_immediately_and_clears_on_resume() -> None:
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal)

    blocked = await _call(
        tools["update_goal"],
        UpdateGoalArgs(
            action="blocked",
            blocked_reason="the filings portal is down",
        ),
    )
    assert not blocked.is_error
    assert "blocked: the filings portal is down" in blocked.text_content

    resumed = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="resume"),
    )
    assert not resumed.is_error
    assert store.rows[(_OWNER, _SESSION)].phase == "active"
    assert store.rows[(_OWNER, _SESSION)].blocked_reason is None


@pytest.mark.asyncio
async def test_update_needs_no_goal_id_and_no_read_and_follows_the_runs_own_changes() -> None:
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal)

    edited = await _call(tools["update_goal"], UpdateGoalArgs(action="edit", objective="sharper"))
    completed = await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))

    assert not edited.is_error and not completed.is_error
    assert store.rows[(_OWNER, _SESSION)].phase == "complete"
    assert "goal_id" not in UpdateGoalArgs.model_json_schema()["properties"]


@pytest.mark.asyncio
async def test_a_goal_changed_elsewhere_refuses_the_update_and_shows_where_it_now_stands() -> None:
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service)
    await _call(tools["get_goal"], GetGoalArgs())

    # A human pauses it from the Web goal bar while this Run works.
    await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="other-run",
        goal_id=goal.id,
        revision=goal.revision,
        action="pause",
        human_control=True,
    )
    refused = await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))

    assert refused.is_error
    assert refused.details is not None
    assert refused.details["goal_error"] == GOAL_STALE_REVISION
    assert "paused" in refused.text_content and goal.objective in refused.text_content
    assert store.rows[(_OWNER, _SESSION)].phase == "paused"
    # The refusal showed the Run the goal as it stands, so its next call acts on that.
    assert not (await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))).is_error


async def _human_pauses(service: GoalService, goal: Goal) -> None:
    """The Web goal bar pauses the goal while a Run works."""
    await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="web",
        goal_id=goal.id,
        revision=goal.revision,
        action="pause",
        human_control=True,
    )


@pytest.mark.asyncio
async def test_a_direct_turn_is_held_to_the_goal_it_was_admitted_with() -> None:
    """A human pause between admission and the Run's first goal call refuses its complete."""
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal)

    await _human_pauses(service, goal)
    refused = await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))

    assert refused.is_error
    assert "paused" in refused.text_content
    assert store.rows[(_OWNER, _SESSION)].phase == "paused"


@pytest.mark.asyncio
async def test_a_run_admitted_with_no_goal_must_see_the_goal_that_exists_now() -> None:
    service, store = _service()
    tools = _tools(service)
    goal = await _seed(service)

    refused = await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))
    assert refused.is_error
    assert goal.objective in refused.text_content
    assert store.rows[(_OWNER, _SESSION)].phase == "active"
    # The refusal showed the goal, so the Run's next update acts on it.
    assert not (await _call(tools["update_goal"], UpdateGoalArgs(action="complete"))).is_error


def _door(*, continuation_kind: str | None = None) -> Door:
    return Door(
        owner_id=_OWNER,
        caller=None,
        person_started=True,
        web_search=False,
        model_guidance="",
        egress="allowlist",
        agent_session_id=_SESSION,
        continuation_kind=continuation_kind,
    )


@pytest.mark.asyncio
async def test_the_door_pins_the_goal_a_direct_turn_is_admitted_with_through_to_its_tools() -> None:
    """Admission stores the pair, so any process that executes the Run holds the same one."""
    service, store = _service()
    goal = await _seed(service)
    module = GoalsModule(service)

    admission = await module.admit(_door())
    assert admission.stored == {"goal_id": goal.id, "goal_revision": goal.revision}
    # A goal round carries the pair its driver admitted it with, and a conversation with no goal
    # has none to pin.
    assert (await module.admit(_door(continuation_kind="goal_round"))).stored == {}
    assert (await GoalsModule(_service()[0]).admit(_door())).stored == {}
    assert (await GoalsModule(None).admit(_door())).pin is None

    # Another process claims the Run after the pause, and the first update is still refused.
    await _human_pauses(service, goal)
    accepted = Accepted(plan=PLAN, prepared={**admission.stored, "agent_session_id": _SESSION})
    claim = RunToolClaim(_OWNER, _RUN, "worker", 1, check_cancelled=lambda: None)  # type: ignore[arg-type]
    turn = await module.resolve(accepted, claim)
    assert turn == GoalTurn(None, (goal.id, goal.revision))
    run = run_services(
        facts=RunFacts(
            owner_id=_OWNER, run_id=_RUN, session_id=_SESSION, resolved={module.key: turn}
        )
    )
    update = module.bind(NO_FACTS, Shape(held=frozenset()), run).tools["update_goal"]()
    refused = await _call(update, UpdateGoalArgs(action="complete"))

    assert refused.is_error
    assert store.rows[(_OWNER, _SESSION)].phase == "paused"


async def _update_tool_of_the_run_claimed_again(
    module: GoalsModule, admission_stored: Mapping[str, Any]
) -> AgentTool:
    """The `update_goal` another process composes when it claims this Run after the first died:
    it knows of the goal only what the Run was admitted with and what the record says."""
    accepted = Accepted(plan=PLAN, prepared={**admission_stored, "agent_session_id": _SESSION})
    claim = RunToolClaim(_OWNER, _RUN, "worker-2", 2, check_cancelled=lambda: None)  # type: ignore[arg-type]
    turn = await module.resolve(accepted, claim)
    run = run_services(
        facts=RunFacts(
            owner_id=_OWNER, run_id=_RUN, session_id=_SESSION, resolved={module.key: turn}
        )
    )
    return module.bind(NO_FACTS, Shape(held=frozenset()), run).tools["update_goal"]()


@pytest.mark.asyncio
async def test_a_run_recovered_after_its_own_update_is_not_refused_for_the_revision_it_wrote() -> (
    None
):
    service, store = _service()
    goal = await service.create(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="web",
        objective="finish the model",
        max_rounds=4,
    )
    module = GoalsModule(service)
    admission = await module.admit(_door())
    assert admission.stored == {"goal_id": goal.id, "goal_revision": goal.revision}

    # The first process edits the goal and dies: the record is at revision 2, written by this Run.
    first = _tools(service, goal=goal)["update_goal"]
    assert not (await _call(first, UpdateGoalArgs(action="edit", objective="finish it"))).is_error
    assert store.rows[(_OWNER, _SESSION)].revision == goal.revision + 1

    # Its update, in the process that claims it next, is the first call and it goes through.
    recovered = await _update_tool_of_the_run_claimed_again(module, admission.stored)
    result = await _call(recovered, UpdateGoalArgs(action="edit", objective="finish it well"))

    assert not result.is_error
    assert store.rows[(_OWNER, _SESSION)].objective == "finish it well"
    assert store.rows[(_OWNER, _SESSION)].revision == goal.revision + 2


@pytest.mark.asyncio
async def test_a_run_recovered_after_a_change_by_anyone_else_is_still_refused() -> None:
    service, store = _service()
    goal = await service.create(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="web",
        objective="finish the model",
        max_rounds=4,
    )
    module = GoalsModule(service)
    admission = await module.admit(_door())
    first = _tools(service, goal=goal)["update_goal"]
    assert not (await _call(first, UpdateGoalArgs(action="edit", objective="finish it"))).is_error
    # The human edits it from the Web goal bar after the Run's own update, before recovery.
    edited = store.rows[(_OWNER, _SESSION)]
    await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="web",
        goal_id=goal.id,
        revision=edited.revision,
        action="edit",
        objective="a different outcome",
        human_control=True,
    )

    recovered = await _update_tool_of_the_run_claimed_again(module, admission.stored)
    refused = await _call(recovered, UpdateGoalArgs(action="edit", objective="finish it well"))

    assert refused.is_error
    assert refused.details is not None
    assert refused.details["goal_error"] == GOAL_STALE_REVISION
    assert "a different outcome" in refused.text_content
    assert store.rows[(_OWNER, _SESSION)].objective == "a different outcome"


@pytest.mark.asyncio
async def test_a_run_recovered_after_it_created_the_goal_holds_the_goal_it_created() -> None:
    service, store = _service()
    module = GoalsModule(service)
    admission = await module.admit(_door())
    assert admission.stored == {}
    created = await _call(_tools(service)["create_goal"], CreateGoalArgs(objective="finish it"))
    assert not created.is_error

    recovered = await _update_tool_of_the_run_claimed_again(module, admission.stored)
    result = await _call(recovered, UpdateGoalArgs(action="complete"))

    assert not result.is_error
    assert store.rows[(_OWNER, _SESSION)].phase == "complete"


@pytest.mark.asyncio
async def test_a_goal_round_is_held_to_the_goal_it_was_admitted_with() -> None:
    service, _ = _service()
    goal = await _seed(service)
    await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="other-run",
        goal_id=goal.id,
        revision=goal.revision,
        action="edit",
        objective="a different outcome",
    )

    refused = await _call(
        _tools(service, goal_round=1, goal=goal)["update_goal"],
        UpdateGoalArgs(action="complete"),
    )

    assert refused.is_error
    assert "a different outcome" in refused.text_content


@pytest.mark.asyncio
async def test_a_goal_round_cannot_create_a_second_goal_through_the_tool() -> None:
    service, _ = _service()
    await _seed(service)

    refused = await _call(
        _tools(service, goal_round=1)["create_goal"], CreateGoalArgs(objective="another")
    )

    assert refused.is_error
    assert refused.details is not None
    assert refused.details["goal_error"] == GOAL_INVALID_TRANSITION


@pytest.mark.asyncio
async def test_a_paused_goal_is_resumed_by_the_human_not_by_the_tool() -> None:
    """Pause is a human control; the model's tool path cannot undo a human pause."""
    service, store = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal)

    paused = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="pause"),
    )
    assert not paused.is_error
    paused_goal = store.rows[(_OWNER, _SESSION)]
    assert paused_goal.phase == "paused"

    refused = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="resume"),
    )
    assert refused.is_error
    assert "human" in refused.text_content

    resumed = await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id=_RUN,
        goal_id=goal.id,
        revision=paused_goal.revision,
        action="resume",
        human_control=True,
    )
    assert resumed.phase == "active"


@pytest.mark.asyncio
async def test_create_replaces_a_completed_goal_and_refuses_an_unfinished_one() -> None:
    """One goal per conversation: a finished goal yields to a new objective."""
    service, store = _service()
    first = await _seed(service)
    tools = _tools(service, goal=first)

    unfinished = await _call(tools["create_goal"], CreateGoalArgs(objective="another objective"))
    assert unfinished.is_error
    assert "unfinished goal" in unfinished.text_content

    await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="complete"),
    )
    completed = await _call(tools["create_goal"], CreateGoalArgs(objective="another objective"))

    assert not completed.is_error
    replacement = store.rows[(_OWNER, _SESSION)]
    assert replacement.id != first.id
    assert replacement.objective == "another objective"
    assert replacement.phase == "active"
    assert replacement.rounds_started == 0


@pytest.mark.asyncio
async def test_a_terminal_round_result_is_a_full_closing_brief() -> None:
    """The last tool result tells the model what the reader's closing message must contain."""
    service, _ = _service()
    goal = await _seed(service)
    tools = _tools(service, goal=goal)

    complete = await _call(
        tools["update_goal"],
        UpdateGoalArgs(action="complete"),
    )
    text = complete.text_content.lower()
    assert "closing message" in text
    assert "outcome" in text
    assert "evidence" in text
    assert "concrete results" in text
    assert "user directly" in text

    blocked_service, _ = _service()
    blocked_goal = await _seed(blocked_service)
    blocked = await _call(
        _tools(blocked_service, goal=blocked_goal)["update_goal"],
        UpdateGoalArgs(
            action="blocked",
            blocked_reason="the filings portal is down",
        ),
    )
    blocked_text = blocked.text_content.lower()
    assert "closing message" in blocked_text
    assert "what remains" in blocked_text
    assert "blocking condition" in blocked_text
    assert "resume" in blocked_text


def test_goal_declarations_are_research_tools_a_child_never_holds() -> None:
    """The declaration surface matches the gate: opt-in for a Run, absent from every Child."""
    registry = registry_of(ToolShape(goals=True), Path())
    held = {"goals": NO_FACTS}
    names = {declaration.name for declaration in compose(registry, held).declarations}
    assert set(GOAL_TOOL_NAMES) <= names
    assert set(GOAL_TOOL_NAMES) <= child_forbidden_tools(registry)

    child = {declaration.name for declaration in compose(registry, held, child=True).declarations}
    assert not set(GOAL_TOOL_NAMES) & child


def test_goal_input_models_forbid_extra_fields_such_as_max_rounds() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        CreateGoalArgs.model_validate({"objective": "do work", "max_rounds": 10})
    with pytest.raises(ValidationError):
        UpdateGoalArgs.model_validate({"action": "edit", "max_rounds": 10})
    with pytest.raises(ValidationError):
        GetGoalArgs.model_validate({"extra": True})


@pytest.mark.asyncio
async def test_archive_completed_goal_runs_only_for_the_completing_run(tmp_path: Path) -> None:
    """Follow-up turns after goal completion must NOT re-archive `workspace-snapshot.tar.gz`."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from dlightrag.agent_modules.goals.module import archive_completed_goal
    from dlightrag.engine.agent.run.agentspace import RunAgentspace

    service, _ = _service()
    goal = await service.create(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="run-1",
        objective="finish report",
        max_rounds=4,
    )
    await service.update(
        owner_id=_OWNER,
        session_id=_SESSION,
        run_id="run-1",
        goal_id=goal.id,
        revision=goal.revision,
        action="complete",
    )

    workspace = tmp_path / "ws"
    (workspace / "artifacts").mkdir(parents=True)
    (workspace / "artifacts" / "report.md").write_text("# Done\n", encoding="utf-8")
    bound = RunAgentspace(
        epoch=1, workspace=workspace, spill_dir=tmp_path / "spill", environment=MagicMock()
    )

    completing_session: Any = SimpleNamespace(
        owner_id=_OWNER, run_id="run-1", pending_publications=[]
    )
    await archive_completed_goal(
        session=completing_session,
        bound=bound,
        session_id=_SESSION,
        goal_service=service,
    )
    assert len(completing_session.pending_publications) == 1
    assert completing_session.pending_publications[0].filename == "workspace-snapshot.tar.gz"

    follow_up_session: Any = SimpleNamespace(
        owner_id=_OWNER, run_id="run-2", pending_publications=[]
    )
    await archive_completed_goal(
        session=follow_up_session,
        bound=bound,
        session_id=_SESSION,
        goal_service=service,
    )
    assert follow_up_session.pending_publications == []
