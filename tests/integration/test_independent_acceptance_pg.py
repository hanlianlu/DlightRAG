# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run asked to be independent is one, from acceptance to the end, over PostgreSQL (ADR 0019).

Every surface that accepts a Run says it the same way: the REST route, the MCP tool and the Web
conversation. What is held against the rows is the one the Run is read back from once it has reached a
terminal state (its accepted input, which outlives the prepared input a Run is executed from), so the
tests settle each Run and read it there. A conversation is independent as the Run of its newest turn
was accepted, so what continues it, a fork of it, a goal round and a message that wakes it are held to
the same.

The zone a Run was asked from (the clock line of its request states the owner's local time in it) is
accepted, kept and inherited by the same surfaces and by the same record, and is read at the end.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient
from mcp import Client

from dlightrag.adapters.http.rest.auth import get_current_user
from dlightrag.adapters.http.server import create_app
from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.conversation_messages import PGConversationMessages
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.conversations.messages import MessageLimits, MessageRefused
from dlightrag.agent_modules.conversations.module import CONVERSATIONS_PIN, ConversationsModule
from dlightrag.agent_modules.schedules.module import SchedulesModule
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.answer.service import build_answers
from dlightrag.application.answer.service.contracts import StartedBy
from dlightrag.application.config.loading import set_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.policies.service import RuntimePolicies
from dlightrag.application.runs import RunService
from dlightrag.application.web_conversations.models import ConversationHistoryPageRequest
from dlightrag.application.web_conversations.service import WebConversationService
from dlightrag.engine.agent.run.continuation_handles import run_context_message
from tests.integration.test_answer_run_api_pg import (
    _Capabilities,  # pyright: ignore[reportPrivateUsage]
    _CapabilityView,  # pyright: ignore[reportPrivateUsage]
    _Resources,  # pyright: ignore[reportPrivateUsage]
    _Retrieval,  # pyright: ignore[reportPrivateUsage]
    _StoreScheduler,  # pyright: ignore[reportPrivateUsage]
)
from tests.support.agent_browser import never_registers
from tests.support.application_double import application_double, delegate
from tests.support.model_connections import static_source
from tests.support.modules import door_modules, message_limits
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

USER = UserContext(user_id="alice", auth_mode="jwt", claims={"iss": "https://issuer.test"})
OWNER = owner_id_from_user(USER)
ROOMY = MessageLimits(chain=20, per_hour=100, per_conversation=100)


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_independent_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": name}, min_size=1, max_size=8
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(name)


@pytest.fixture
async def store(pool: Any) -> PGRunStore:
    created = PGRunStore(pool=pool)
    await created.initialize()
    return created


def build(store: PGRunStore, config: DlightragConfig, tmp_path: Path, access: Any = None) -> Any:
    """The Application double over the real run store, accepting Runs with the conversations Module."""
    application = application_double(config)
    application.corpora.alist_workspace_records.return_value = [{"workspace": "default"}]
    delegate(application.retrieval, _Retrieval(), "planner_for", "warm", "schema_for")
    scheduler = _StoreScheduler(store)
    policies = RuntimePolicies(store=store)
    application.runs = RunService(store=store, scheduler=scheduler)
    modules = (
        *door_modules(policies=policies, agent_may_register=never_registers),
        ConversationsModule(
            conversations=AsyncMock(),
            workspace_root=tmp_path,
            messenger=AsyncMock(),
            inbox=AsyncMock(),
            limits=message_limits,
        ),
    )
    application.answers = build_answers(
        store=store,
        blob_store=PGRunBlobStore(pool=store._operation_pool),  # noqa: SLF001
        coordinator=cast(Any, scheduler),
        retrieval=application.retrieval,
        capabilities=cast(Any, _Capabilities()),
        capability_view=cast(Any, _CapabilityView()),
        models=cast(Any, SimpleNamespace(query_image_describer=lambda _bindings: MagicMock())),
        resources=cast(Any, _Resources()),
        bindings=static_source(),
        policies=policies,
        modules=modules,
        access=access,
        child_roster_cursor_secret=b"independent-acceptance-test",
    )
    return application


@pytest.fixture
async def world(store: PGRunStore, pool: Any, tmp_path: Path) -> AsyncIterator[SimpleNamespace]:
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={"working_dir": str(tmp_path / "storage")}
    )
    set_config(config)
    app = create_app()
    application = build(store, config, tmp_path)
    app.state.application = application
    app.dependency_overrides[get_current_user] = lambda: USER
    web = WebConversationService(
        store=PGWebConversationStore(pool=pool, run_store=store),
        answers=application.answers,
        max_attachments=8,
        cursor_secret=b"independent-acceptance-cursor",
        message_wakes=PGConversationMessages(pool=pool),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(
            app=app, application=application, client=client, store=store, pool=pool, web=web
        )
    app.dependency_overrides.clear()


async def settle(store: PGRunStore, run_id: str) -> None:
    """The Run, the one at the head of the queue, finishes well."""
    claimed = await store.claim_next(worker_id="worker-1")
    assert claimed is not None and claimed.run.run_id == run_id
    await store.finish_success(
        owner_id=OWNER,
        run_id=run_id,
        worker_id=str(claimed.run.lease_owner),
        fencing_epoch=int(claimed.run.fencing_epoch),
        result={"answer": "done", "contexts": {"chunks": []}, "sources": []},
    )


async def stored(store: PGRunStore, run_id: str) -> tuple[Any, Any, Any]:
    """The Run as it is held while queued: its prepared input's option and pin; then read it back."""
    record = await store.get_run(owner_id=OWNER, run_id=run_id)
    assert record is not None
    prepared = record.prepared_input or {}
    return prepared.get("independent"), prepared.get(CONVERSATIONS_PIN), record


async def finished_as(store: PGRunStore, run_id: str) -> bool | None:
    """Settle the Run and read what it was accepted as from the record that outlives its execution."""
    await settle(store, run_id)
    record = await store.get_run(owner_id=OWNER, run_id=run_id)
    assert record is not None and record.status == "succeeded"
    assert record.prepared_input is None
    return (record.accepted_input or {}).get("independent")


@pytest.mark.parametrize("asked", [True, False])
async def test_the_rest_route_accepts_a_run_independent_and_everything_that_continues_it_is(
    world: SimpleNamespace, asked: bool
) -> None:
    response = await world.client.post(
        "/answer",
        json={"query": "q", "independent": asked},
        headers={"Idempotency-Key": f"rest-{asked}"},
    )
    assert response.status_code == 202, response.text
    root = response.json()["run_id"]
    independent, pinned, _ = await stored(world.store, root)
    # While it waits it is held with the option and with no way into the other conversations.
    assert independent is asked and pinned is (not asked)
    assert await finished_as(world.store, root) is asked

    made = [root]
    for kind, parent in (("follow-up", root), ("fork", root), ("follow-up", None)):
        parent = parent or made[-1]
        continued = await world.client.post(f"/answer/{parent}/{kind}", json={"content": "go on"})
        assert continued.status_code == 202, continued.text
        run_id = continued.json()["run_id"]
        independent, pinned, _ = await stored(world.store, run_id)
        assert independent is asked and pinned is (not asked)
        assert await finished_as(world.store, run_id) is asked
        made.append(run_id)


@pytest.mark.parametrize("asked", [True, False])
async def test_the_mcp_tool_accepts_a_run_independent_as_asked(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, asked: bool
) -> None:
    # The transport composes the process it serves at its start: it is handed this one instead.
    monkeypatch.setattr(mcp_server, "create_application", AsyncMock(return_value=world.application))
    monkeypatch.setattr(
        mcp_server, "_ensure_application", AsyncMock(return_value=world.application)
    )
    monkeypatch.setattr(
        mcp_server, "_resolve_authorized_query_workspaces", AsyncMock(return_value=["default"])
    )
    monkeypatch.setattr(mcp_server, "_owner_id", lambda: OWNER)

    async with Client(mcp_server.mcp_app) as client:
        result = await client.call_tool(
            "answer", {"query": "q", "independent": asked, "idempotency_key": f"mcp-{asked}"}
        )

    assert not result.is_error
    run_id = cast(dict[str, Any], result.structured_content)["run_id"]
    independent, pinned, _ = await stored(world.store, run_id)
    assert independent is asked and pinned is (not asked)
    assert await finished_as(world.store, run_id) is asked


async def test_a_web_conversation_is_begun_independent_and_stays_so_with_its_forks(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    first = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="q1",
        workspaces=("default",), independent=True,
    )  # fmt: skip
    assert first is not None
    conversation = first.conversation.conversation_id
    assert await finished_as(store, first.run.run_id) is True
    # A later turn that does not ask is the conversation's choice made at the start, not a new one.
    second = await web.start_answer(
        USER, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="q2",
        workspaces=("default",), independent=False,
    )  # fmt: skip
    assert second is not None
    assert await finished_as(store, second.run.run_id) is True
    forked = await web.fork_answer(
        USER, parent_run_id=second.run.run_id, submission_id=str(uuid.uuid7()),
        query="fork", authorized_workspaces=("default",),
    )  # fmt: skip
    assert forked is not None
    assert await finished_as(store, forked.run.run_id) is True
    ordinary = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="plain",
        workspaces=("default",),
    )  # fmt: skip
    assert ordinary is not None
    assert await finished_as(store, ordinary.run.run_id) is False
    for conversation_id, expected in (
        (conversation, True),
        (forked.conversation.conversation_id, True),
        (ordinary.conversation.conversation_id, False),
    ):
        page = await web._store.history_page(  # noqa: SLF001
            OWNER, conversation_id, page=ConversationHistoryPageRequest(limit=10)
        )
        assert page is not None and page.conversation.independent is expected


async def test_a_message_never_reaches_an_independent_conversation_and_wakes_nothing(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    alone = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="on my own",
        workspaces=("default",), independent=True,
    )  # fmt: skip
    sender = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="sends",
        workspaces=("default",),
    )  # fmt: skip
    assert alone is not None and sender is not None
    await finished_as(store, alone.run.run_id)
    await finished_as(store, sender.run.run_id)
    messages = PGConversationMessages(pool=world.pool)

    with pytest.raises(MessageRefused) as refused:
        await messages.append(
            owner_id=OWNER, run_id=sender.run.run_id,
            conversation_id=alone.conversation.conversation_id, text="please do X",
            wake=True, woken_run=False, limits=ROOMY,
        )  # fmt: skip

    assert "independent" in str(refused.value)
    assert await web.wake_for_messages(OWNER, alone.conversation.conversation_id) == "delivered"
    assert (await store.claim_next(worker_id="worker-1")) is None


async def test_a_goal_round_that_begins_a_conversation_is_independent_as_the_goal_was(
    world: SimpleNamespace,
) -> None:
    web = world.web
    prompt = '<goal_round>\nObjective: "x"\nRound: 1/3\nContinue.</goal_round>'
    runs: dict[bool, str] = {}
    for independent in (True, False):
        row = await web._store.create_conversation(OWNER)  # noqa: SLF001
        conversation = str(row["conversation_id"])
        assert await web.accept_goal_round_now(
            owner_id=OWNER, conversation_id=conversation, prompt=prompt,
            workspaces=("default",), goal_id=f"goal-{independent}", goal_revision=1,
            goal_round=1, independent=independent, started_by=StartedBy(USER),
        )  # fmt: skip
        page = await web._store.history_page(  # noqa: SLF001
            OWNER, conversation, page=ConversationHistoryPageRequest(limit=10)
        )
        assert page is not None and page.conversation.independent is independent
        runs[independent] = page.turns[-1].run.run_id
    for independent, run_id in runs.items():
        assert await finished_as(world.store, run_id) is independent


async def test_a_run_accepted_independent_makes_independent_schedules_as_stored_not_as_defaulted(
    world: SimpleNamespace,
) -> None:
    """What a Run holds of the Schedules is restored from the input it was accepted with."""
    from dlightrag.engine.agent.run.contract import Accepted
    from tests.support.modules import PLAN, run_services

    runs: dict[bool, str] = {}
    for independent in (True, False):
        first = await world.web.start_answer(
            USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="q",
            workspaces=("default",), independent=independent,
        )  # fmt: skip
        assert first is not None
        runs[independent] = first.run.run_id
    for independent, run_id in runs.items():
        _, _, record = await stored(world.store, run_id)
        pin = SchedulesModule(None).restore(
            Accepted(plan=PLAN, prepared=record.prepared_input), run_services()
        )
        assert pin is not None and pin.manage is True and pin.independent is independent
        await finished_as(world.store, run_id)


async def test_the_turn_a_schedules_fire_starts_is_accepted_independent_as_the_schedule_is(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    started: dict[str, tuple[str, str]] = {}
    for name, independent in (("alone", True), ("plain", False)):
        turn = await web.accept_scheduled_turn(
            caller=USER, idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
            conversation_id=None, query="[Scheduled: x]\n\nSummarise.", workspaces=("default",),
            title=name, independent=independent,
        )  # fmt: skip
        started[name] = (turn.run_id, turn.conversation_id)
    # A goal fire's conversation is made before its first turn, which begins it.
    goal_conversation = await web.ensure_scheduled_conversation(
        caller=USER,
        idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, "goal")),
        conversation_id=None,
    )
    goal_turn = await web.accept_scheduled_turn(
        caller=USER, idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, "goal-turn")),
        conversation_id=goal_conversation.conversation_id, query="[Scheduled: x]\n\nSummarise.",
        workspaces=("default",), title="goal", independent=True,
    )  # fmt: skip
    started["goal"] = (goal_turn.run_id, goal_turn.conversation_id)

    assert await finished_as(store, started["alone"][0]) is True
    assert await finished_as(store, started["plain"][0]) is False
    assert await finished_as(store, started["goal"][0]) is True
    # The conversation a keeping Schedule opens is independent from its first fire, and its next fire,
    # which asks the same, goes on in it.
    again = await web.accept_scheduled_turn(
        caller=USER, idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, "alone-again")),
        conversation_id=started["alone"][1], query="[Scheduled: x]\n\nSummarise.",
        workspaces=("default",), title="alone", independent=True,
    )  # fmt: skip
    assert await finished_as(store, again.run_id) is True
    page = await web._store.history_page(  # noqa: SLF001
        OWNER, started["alone"][1], page=ConversationHistoryPageRequest(limit=10)
    )
    assert page is not None and page.conversation.independent is True


async def test_a_goal_round_of_a_conversation_that_has_turns_is_accepted_as_the_conversation_began(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    prompt = '<goal_round>\nObjective: "x"\nRound: 2/3\nContinue.</goal_round>'
    conversations: dict[bool, str] = {}
    for independent in (True, False):
        first = await web.start_answer(
            USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="q",
            workspaces=("default",), independent=independent,
        )  # fmt: skip
        assert first is not None
        await finished_as(store, first.run.run_id)
        conversations[independent] = first.conversation.conversation_id
    for began_independent, conversation in conversations.items():
        # The round asks for neither: it goes on as its conversation began, which is what its Run says.
        assert await web.accept_goal_round_now(
            owner_id=OWNER, conversation_id=conversation, prompt=prompt, workspaces=("default",),
            goal_id="goal-1", goal_revision=1, goal_round=2,
        )  # fmt: skip
        page = await web._store.history_page(  # noqa: SLF001
            OWNER, conversation, page=ConversationHistoryPageRequest(limit=10)
        )
        assert page is not None
        assert await finished_as(store, page.turns[-1].run.run_id) is began_independent


# ---------------------------------------------------------------------------
# The zone a Run was asked from is kept with it the same way (the clock line states it)
# ---------------------------------------------------------------------------


async def zone_of(store: Any, run_id: str) -> str | None:
    """Settle the Run, and read the zone it was accepted in from the record that outlives it."""
    await finished_as(store, run_id)
    record = await store.get_run(owner_id=OWNER, run_id=run_id)
    assert record is not None
    return (record.accepted_input or {}).get("timezone")


async def test_the_rest_route_keeps_the_zone_a_run_was_asked_from_and_its_continuations_ask_from_it(
    world: SimpleNamespace,
) -> None:
    bad = await world.client.post("/answer", json={"query": "q", "timezone": "Mars/Olympus"})
    assert bad.status_code == 422

    response = await world.client.post(
        "/answer",
        json={"query": "q", "timezone": "Asia/Shanghai"},
        headers={"Idempotency-Key": "zone-rest"},
    )
    assert response.status_code == 202, response.text
    root = response.json()["run_id"]
    record = await world.store.get_run(owner_id=OWNER, run_id=root)
    assert record is not None and (record.prepared_input or {})["timezone"] == "Asia/Shanghai"
    assert await zone_of(world.store, root) == "Asia/Shanghai"

    made = [root]
    for kind in ("follow-up", "fork", "follow-up"):
        continued = await world.client.post(f"/answer/{made[-1]}/{kind}", json={"content": "go on"})
        assert continued.status_code == 202, continued.text
        made.append(continued.json()["run_id"])
        assert await zone_of(world.store, made[-1]) == "Asia/Shanghai"

    plain = await world.client.post("/answer", json={"query": "q"})
    assert plain.status_code == 202
    assert await zone_of(world.store, plain.json()["run_id"]) is None


async def test_the_mcp_tool_keeps_the_zone_it_was_given(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_server, "create_application", AsyncMock(return_value=world.application))
    monkeypatch.setattr(
        mcp_server, "_ensure_application", AsyncMock(return_value=world.application)
    )
    monkeypatch.setattr(
        mcp_server, "_resolve_authorized_query_workspaces", AsyncMock(return_value=["default"])
    )
    monkeypatch.setattr(mcp_server, "_owner_id", lambda: OWNER)

    async with Client(mcp_server.mcp_app) as client:
        result = await client.call_tool(
            "answer", {"query": "q", "timezone": "Europe/Paris", "idempotency_key": "zone-mcp"}
        )
        refused = await client.call_tool("answer", {"query": "q", "timezone": "Mars/Olympus"})

    assert not result.is_error and refused.is_error
    run_id = cast(dict[str, Any], result.structured_content)["run_id"]
    assert await zone_of(world.store, run_id) == "Europe/Paris"


async def test_a_web_turn_keeps_its_zone_and_what_nobody_submits_after_it_is_asked_from_it(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    first = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="q1",
        workspaces=("default",), timezone="Asia/Shanghai",
    )  # fmt: skip
    assert first is not None
    conversation = first.conversation.conversation_id
    assert await zone_of(store, first.run.run_id) == "Asia/Shanghai"
    prompt = '<goal_round>\nObjective: "x"\nRound: 2/3\nContinue.</goal_round>'

    # A round nobody typed is for whoever wrote last, in the zone they wrote from.
    assert await web.accept_goal_round_now(
        owner_id=OWNER, conversation_id=conversation, prompt=prompt, workspaces=("default",),
        goal_id="goal-1", goal_revision=1, goal_round=2,
    )  # fmt: skip
    seed = await web._store.submission_seed(  # noqa: SLF001
        OWNER, conversation, attachment_limit=0
    )
    assert seed is not None and seed.timezone == "Asia/Shanghai"
    page = await web._store.history_page(  # noqa: SLF001
        OWNER, conversation, page=ConversationHistoryPageRequest(limit=10)
    )
    assert page is not None
    assert await zone_of(store, page.turns[-1].run.run_id) == "Asia/Shanghai"

    # The next person's turn says its own, and a turn that says none is asked from none: the zone
    # is not a setting the conversation or its owner keeps.
    second = await web.start_answer(
        USER, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="q2",
        workspaces=("default",), timezone="America/New_York",
    )  # fmt: skip
    assert second is not None
    assert await zone_of(store, second.run.run_id) == "America/New_York"
    third = await web.start_answer(
        USER, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="q3",
        workspaces=("default",),
    )  # fmt: skip
    assert third is not None
    assert await zone_of(store, third.run.run_id) is None
    forked = await web.fork_answer(
        USER, parent_run_id=second.run.run_id, submission_id=str(uuid.uuid7()),
        query="fork", authorized_workspaces=("default",),
    )  # fmt: skip
    assert forked is not None
    assert await zone_of(store, forked.run.run_id) == "America/New_York"


async def test_a_schedules_fire_is_for_the_schedules_zone_in_whatever_conversation_it_goes(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    first = await web.start_answer(
        USER, conversation_id=None, submission_id=str(uuid.uuid7()), query="q1",
        workspaces=("default",), timezone="America/New_York",
    )  # fmt: skip
    assert first is not None
    await zone_of(store, first.run.run_id)

    fire = await web.accept_scheduled_turn(
        caller=USER, idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, "zone-fire")),
        conversation_id=first.conversation.conversation_id,
        query="[Scheduled: x]\n\nSummarise.", workspaces=("default",), title="Review",
        timezone="Asia/Tokyo",
    )  # fmt: skip

    assert await zone_of(store, fire.run_id) == "Asia/Tokyo"


async def test_a_goal_command_that_is_a_new_conversations_first_act_starts_its_rounds_in_the_browsers_zone(
    world: SimpleNamespace,
) -> None:
    """Nothing came before it to ask a zone of: the command names it, and the rounds after take it."""
    from datetime import UTC, datetime

    from dlightrag.adapters.postgres.answer.goals import PGAnswerGoalStore
    from dlightrag.agent_modules.goals.goal_service import GoalService
    from dlightrag.application.answer.context import ContextAssembler
    from dlightrag.application.answer.continuation.goal_rounds import GoalRoundDriver
    from dlightrag.application.answer.execution.input import AnswerRunInput
    from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
    from dlightrag.engine.ai.capacity import ModelProfile
    from dlightrag.engine.evidence.ledger import EvidenceLedger

    goals = GoalService(store=PGAnswerGoalStore(pool=world.pool))
    driver = GoalRoundDriver(
        goals=goals, answers=world.application.answers.runs, runs=world.application.runs
    )
    web = WebConversationService(
        store=PGWebConversationStore(pool=world.pool, run_store=world.store),
        answers=world.application.answers,
        max_attachments=8,
        cursor_secret=b"zone-goal-cursor",
        goals=goals,
        goal_rounds=driver,
    )
    driver.bind_round_turns(web)
    row = await web._store.create_conversation(OWNER)  # noqa: SLF001
    conversation = str(row["conversation_id"])

    command = await web.command(
        USER, conversation, "goal", "ship the report", workspaces=["default"],
        timezone="Asia/Shanghai",
    )  # fmt: skip

    assert command is not None and command.tone == "success", command
    page = await web._store.history_page(  # noqa: SLF001
        OWNER, conversation, page=ConversationHistoryPageRequest(limit=10)
    )
    assert page is not None and len(page.turns) == 1
    first = page.turns[-1].run.run_id
    # Read back on the real acceptance path: what the queued Run is executed from, and from the
    # input the clock line of its request is made from.
    record = await world.store.get_run(owner_id=OWNER, run_id=first)
    assert record is not None and record.prepared_input is not None
    accepted = AnswerRunInput.from_request(record.prepared_input)
    assert (accepted.continuation_kind, accepted.goal_round) == ("goal_round", 1)
    assert accepted.timezone == "Asia/Shanghai"
    clock = (
        await ContextAssembler(
            model_profile=ModelProfile(context_window_tokens=100_000),
            query=accepted.query,
            history=PriorTurns(),
            query_images=None,
            resource_manifest=(),
            began=datetime(2026, 3, 14, 9, 26, tzinfo=UTC),
            timezone=accepted.timezone,
        ).control_turn(evidence=EvidenceLedger(), working=WorkingContextProjection())
    ).messages[-1]
    assert clock["role"] == "user"
    assert clock["content"] == (
        f"{accepted.query}\n\n"
        + run_context_message(
            "Current date and time, when this Run began: Saturday 2026-03-14 17:26 Asia/Shanghai "
            "(UTC+08:00), which is Saturday 2026-03-14 09:26 UTC."
        )
    )
    assert await zone_of(world.store, first) == "Asia/Shanghai"

    # Each round after it takes the zone from the one before: nobody types it, so nobody names it.
    assert await web.accept_goal_round_now(
        owner_id=OWNER, conversation_id=conversation, prompt="<goal_round>2</goal_round>",
        workspaces=("default",), goal_id="goal-x", goal_revision=1, goal_round=2,
    )  # fmt: skip
    page = await web._store.history_page(  # noqa: SLF001
        OWNER, conversation, page=ConversationHistoryPageRequest(limit=10)
    )
    assert page is not None
    assert await zone_of(world.store, page.turns[-1].run.run_id) == "Asia/Shanghai"
