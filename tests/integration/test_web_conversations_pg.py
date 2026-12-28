# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Integration tests for server-owned Web conversation command events on PostgreSQL.

Exercises the real contract against a live database: the appended migration and its
constraints, the sequence counter commands share with turns, the merged history page and
its cursor, owner scoping, and the conversation cascade. Every test runs inside a
throwaway database created and dropped per test, so the configured administrative
database is never mutated. Connection settings come from the shared integration-test
PostgreSQL environment; skipped if unavailable.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.answer.goals import PGAnswerGoalStore
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.web_conversations import (
    PGWebConversationStore,
)
from dlightrag.agent_modules.goals.goal import Goal, GoalPhase
from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.application.answer.accepted_policies import AcceptedPolicies
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.application.web_conversations.models import (
    AgentspaceSnapshotChanges,
    CommandTone,
    ConversationDeletion,
    ConversationHistoryCursor,
    ConversationHistoryPage,
    ConversationHistoryPageRequest,
    ConversationQueueConflict,
    GoalRoundGuard,
    QueuedDeliveryGuard,
    queued_delivery_digest,
)
from dlightrag.engine.runtime.policy import (
    MAX_RECLAIMS_WITHOUT_PROGRESS,
    RUN_ABANDONED_ERROR_KIND,
)
from dlightrag.engine.runtime.records import (
    DeletedSession,
    PreparedRunEnvelope,
    RunAccessScope,
    SessionWorkBusyError,
    run_request_fingerprint,
)
from tests.support.pg import (
    PG_CONN_KWARGS,
    drop_database,
    end_run,
    skip_without_postgres,
)
from tests.support.schedules import manual_fire

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
]

_OWNER = "principal-alpha"
#: What a person nothing tightens is under, kept with the words they queue.
_WIDE = AcceptedPolicies(effort_ceiling="max", active_run_limit=None, sandbox_egress="open")
_OTHER_OWNER = "principal-beta"
_MAX_COMMANDS = 100


@pytest.fixture
async def db_name() -> AsyncIterator[str]:
    """Provision an isolated throwaway database and yield its name."""
    await skip_without_postgres()

    name = f"dlightrag_webcommands_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    try:
        yield name
    finally:
        await drop_database(name)


@pytest.fixture
async def pool(db_name: str) -> AsyncIterator[Any]:
    """Yield a pool bound to this test's throwaway database."""
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": db_name}, min_size=1, max_size=8
    )
    try:
        yield created
    finally:
        await created.close()


@pytest.fixture
async def runs(pool: Any) -> PGRunStore:
    store = PGRunStore(pool=pool)
    await store.initialize()
    return store


@pytest.fixture
async def store(pool: Any, runs: PGRunStore) -> PGWebConversationStore:
    created = PGWebConversationStore(pool=pool, run_store=runs)
    await created.initialize()
    return created


def _request(query: str = "why", **extra: Any) -> dict[str, Any]:
    return {
        "query": query,
        "workspaces": ["alpha"],
        "history": [],
        "agent_session_id": "00000000-0000-7000-8000-000000000001",
        "agent_lane_id": "main",
        **extra,
    }


def _turn_envelope(
    *, owner: str, request: dict[str, Any], submission_id: str, fingerprint: str
) -> PreparedRunEnvelope:
    return PreparedRunEnvelope(
        run_kind="answer",
        lane="query",
        submitted_by=owner,
        access_scope=RunAccessScope(kind="owner", scope_id=owner),
        submission_key=submission_id,
        request_fingerprint=fingerprint,
        payload=request,
        accepted_input=accepted_input_envelope(request),
        retention_seconds=365 * 24 * 60 * 60,
    )


async def _conversation(store: PGWebConversationStore, owner: str = _OWNER) -> str:
    row = await store.create_conversation(owner)
    return str(row["conversation_id"])


async def _submit(store: PGWebConversationStore, conversation_id: str, query: str) -> None:
    """Accept one submission so the conversation carries a turn at its allocated number."""
    request = {**_request(query), "agent_session_id": conversation_id}
    submission_id = str(uuid.uuid4())
    created = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint="why",
    )
    assert created is not None


async def _append(
    store: PGWebConversationStore,
    conversation_id: str,
    *,
    name: str = "goal",
    input: str = "",
    result: str = "No goal in this conversation. /goal <objective> creates one.",
    tone: CommandTone = "success",
    result_data: dict[str, Any] | None = None,
    owner: str = _OWNER,
):
    return await store.append_command(
        owner,
        conversation_id,
        name=name,
        command_input=input,
        result=result,
        tone=tone,
        result_data=result_data,
    )


async def _count(pool: Any, table: str, **where: Any) -> int:
    clause = " AND ".join(f"{column} = ${index}" for index, column in enumerate(where, start=1))
    async with pool.acquire() as conn:
        return int(
            await conn.fetchval(
                f"SELECT count(*)::int FROM {table} "  # noqa: S608 - fixed table/column names
                + (f"WHERE {clause}" if clause else ""),
                *where.values(),
            )
        )


async def _history(
    store: PGWebConversationStore,
    conversation_id: str,
    *,
    limit: int,
    cursor: ConversationHistoryCursor | None = None,
    owner: str = _OWNER,
) -> ConversationHistoryPage | None:
    return await store.history_page(
        owner,
        conversation_id,
        page=ConversationHistoryPageRequest(limit=limit, cursor=cursor),
    )


# ---------------------------------------------------------------------------
# The shared counter and its constraints
# ---------------------------------------------------------------------------


async def test_a_command_allocates_the_conversations_shared_sequence(
    store: PGWebConversationStore, pool: Any
) -> None:
    conversation_id = await _conversation(store)

    first = await _append(
        store,
        conversation_id,
        result_data={"kind": "goal_status", "goal": None},
    )
    second = await _append(
        store,
        conversation_id,
        input="cap 12",
        result="Ongoing goal\nObjective: ship it\nRound: 0/12",
        result_data={
            "kind": "goal_status",
            "goal": {
                "objective": "ship it",
                "phase": "active",
                "max_rounds": 12,
                "rounds_started": 0,
                "blocked_reason": None,
            },
        },
    )
    legacy = await _append(store, conversation_id, input="clear", result="Goal cleared.")

    assert first is not None and second is not None and legacy is not None
    assert (first.sequence, second.sequence, legacy.sequence) == (1, 2, 3)
    assert (first.name, first.input, first.result, first.tone) == (
        "goal",
        "",
        "No goal in this conversation. /goal <objective> creates one.",
        "success",
    )
    assert first.result_data == {"kind": "goal_status", "goal": None}
    assert second.result_data is not None
    assert second.result_data["goal"]["max_rounds"] == 12
    assert second.result_data["goal"]["blocked_reason"] is None
    assert legacy.result_data is None
    assert first.created_at.tzinfo is not None
    head = await store.submission_seed(_OWNER, conversation_id, attachment_limit=0)
    assert head is not None and head.head.content_revision == 3
    assert await _count(pool, "web_conversation_commands") == 3


async def test_commands_and_turns_share_one_ordering_space(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "first turn")
    claim = await runs.claim_next(worker_id="worker-order")
    assert claim is not None
    await runs.finish_success(
        owner_id=_OWNER,
        run_id=claim.run.run_id,
        worker_id="worker-order",
        fencing_epoch=claim.run.fencing_epoch,
        result={"answer": "done"},
    )
    await _append(store, conversation_id, input="pause", result="Paused goal")
    await _submit(store, conversation_id, "second turn")
    await _append(store, conversation_id, input="resume", result="Ongoing goal")

    page = await _history(store, conversation_id, limit=3)

    assert page is not None
    assert [turn.turn_number for turn in page.turns] == [3]
    assert [command.sequence for command in page.commands] == [2, 4]
    assert page.next_cursor == ConversationHistoryCursor(
        conversation_id=uuid.UUID(conversation_id),
        before_sequence=2,
    )
    second = await _history(store, conversation_id, limit=3, cursor=page.next_cursor)
    assert second is not None
    assert [turn.turn_number for turn in second.turns] == [1]
    assert second.commands == ()
    assert second.next_cursor is None
    # The stored ordering number is the turn number: one counter, no overlap, no gap.
    assert await _count(pool, "web_conversation_commands") == 2
    assert await _count(pool, "web_conversation_turns") == 2


async def test_command_history_pages_traverse_the_sequence_space_once(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store)
    for index in range(1, 6):
        await _append(
            store,
            conversation_id,
            input=f"cap {index}",
            result=f"rounds {index}",
            result_data={"kind": "goal_invalid", "reason": "cap"},
        )

    seen: list[int] = []
    cursor: ConversationHistoryCursor | None = None
    while True:
        page = await _history(store, conversation_id, limit=2, cursor=cursor)
        assert page is not None
        assert page.turns == ()
        page_sequences = [command.sequence for command in page.commands]
        assert page_sequences == sorted(page_sequences)  # chronological in the model
        assert all(
            command.result_data == {"kind": "goal_invalid", "reason": "cap"}
            for command in page.commands
        )
        seen.extend(page_sequences)
        cursor = page.next_cursor
        if cursor is None:
            break

    assert sorted(seen) == [1, 2, 3, 4, 5]
    assert len(seen) == len(set(seen))
    assert len(seen) <= _MAX_COMMANDS


async def test_a_foreign_principal_never_appends_or_reads_commands(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store, owner=_OWNER)
    first = await _append(store, conversation_id)
    assert first is not None

    assert await _append(store, conversation_id, owner=_OTHER_OWNER) is None
    assert await _history(store, conversation_id, limit=10, owner=_OTHER_OWNER) is None
    assert await _history(store, conversation_id, limit=10, owner=_OWNER) is not None


async def test_the_command_table_rejects_an_unknown_tone_and_a_foreign_conversation(
    store: PGWebConversationStore, pool: Any
) -> None:
    conversation_id = await _conversation(store)
    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.exceptions.CheckViolationError):
            await conn.execute(
                """
                INSERT INTO web_conversation_commands
                    (principal_id, conversation_id, command_id, sequence, name, input, result, tone)
                VALUES ($1, $2::uuid, $3::uuid, 1, 'goal', '', 'text', 'maybe')
                """,
                _OWNER,
                conversation_id,
                str(uuid.uuid4()),
            )
        with pytest.raises(asyncpg.exceptions.ForeignKeyViolationError):
            await conn.execute(
                """
                INSERT INTO web_conversation_commands
                    (principal_id, conversation_id, command_id, sequence, name, input, result, tone)
                VALUES ($1, $2::uuid, $3::uuid, 1, 'goal', '', 'text', 'success')
                """,
                _OWNER,
                str(uuid.uuid4()),
                str(uuid.uuid4()),
            )


async def test_deleting_a_conversation_cascades_its_commands(
    store: PGWebConversationStore, pool: Any
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "a turn")
    await _append(store, conversation_id)
    assert await _count(pool, "web_conversation_commands") == 1

    assert (await store.delete_conversation(_OWNER, conversation_id)).conversations == 1

    assert await _count(pool, "web_conversation_commands") == 0
    assert await _count(pool, "web_conversation_turns") == 0


# ---------------------------------------------------------------------------
# Messages queued behind a live Run
# ---------------------------------------------------------------------------


async def test_queued_messages_round_trip_in_position_order(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store)
    first = await store.append_queued_message(
        _OWNER, conversation_id, content="first", policies=_WIDE
    )
    second = await store.append_queued_message(
        _OWNER, conversation_id, content="second", policies=_WIDE
    )
    assert first is not None and second is not None
    assert (first.position, second.position) == (1, 2)

    messages = await store.queue_messages(_OWNER, conversation_id)

    assert messages is not None
    assert [message.content for message in messages] == ["first", "second"]
    assert [message.position for message in messages] == [1, 2]
    assert first.created_at.tzinfo is not None


async def test_queued_messages_are_owner_scoped(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store)
    assert await store.append_queued_message(
        _OWNER, conversation_id, content="mine", policies=_WIDE
    )

    assert await store.queue_messages(_OTHER_OWNER, conversation_id) is None
    assert (
        await store.append_queued_message(
            _OTHER_OWNER, conversation_id, content="theirs", policies=_WIDE
        )
        is None
    )


async def test_queued_message_edit_remove_and_reorder(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store)
    first = await store.append_queued_message(_OWNER, conversation_id, content="a", policies=_WIDE)
    second = await store.append_queued_message(_OWNER, conversation_id, content="b", policies=_WIDE)
    third = await store.append_queued_message(_OWNER, conversation_id, content="c", policies=_WIDE)
    assert first is not None and second is not None and third is not None

    edited = await store.edit_queued_message(
        _OWNER, conversation_id, first.message_id, content="a2"
    )
    assert edited is not None
    assert edited.content == "a2"
    assert edited.position == first.position

    reordered = await store.reorder_queued_messages(
        _OWNER,
        conversation_id,
        message_ids=[third.message_id, first.message_id, second.message_id],
    )
    assert reordered is not None
    assert [message.content for message in reordered] == ["c", "a2", "b"]
    assert [message.position for message in reordered] == [1, 2, 3]

    assert await store.remove_queued_message(_OWNER, conversation_id, second.message_id)
    assert not await store.remove_queued_message(_OWNER, conversation_id, second.message_id)

    messages = await store.queue_messages(_OWNER, conversation_id)
    assert messages is not None
    assert [message.content for message in messages] == ["c", "a2"]


async def test_a_stale_reorder_set_is_a_conflict(
    store: PGWebConversationStore,
) -> None:
    conversation_id = await _conversation(store)
    first = await store.append_queued_message(_OWNER, conversation_id, content="a", policies=_WIDE)
    second = await store.append_queued_message(_OWNER, conversation_id, content="b", policies=_WIDE)
    assert first is not None and second is not None

    with pytest.raises(ConversationQueueConflict):
        await store.reorder_queued_messages(_OWNER, conversation_id, message_ids=[first.message_id])
    with pytest.raises(ConversationQueueConflict):
        await store.reorder_queued_messages(
            _OWNER,
            conversation_id,
            message_ids=[first.message_id, first.message_id],
        )


async def test_deleting_a_conversation_drops_its_queue(
    store: PGWebConversationStore,
    pool: Any,
) -> None:
    conversation_id = await _conversation(store)
    assert await store.append_queued_message(_OWNER, conversation_id, content="a", policies=_WIDE)
    assert await _count(pool, "web_conversation_queue") == 1

    assert (await store.delete_conversation(_OWNER, conversation_id)).conversations == 1

    assert await _count(pool, "web_conversation_queue") == 0


# ---------------------------------------------------------------------------
# Admission reads the live Run
# ---------------------------------------------------------------------------


async def test_live_answer_run_is_the_conversations_non_terminal_answer(
    store: PGWebConversationStore,
    pool: Any,
) -> None:
    conversation_id = await _conversation(store)
    assert await store.live_answer_run(_OWNER, conversation_id) is None

    await _submit(store, conversation_id, "why")
    live = await store.live_answer_run(_OWNER, conversation_id)

    assert live is not None
    assert live.status == "queued"
    # A human turn has no continuation kind; a goal round states the one pause needs.
    assert live.continuation_kind is None
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs"
            " SET accepted_input_json ="
            "   COALESCE(accepted_input_json, '{}'::jsonb) ||"
            '   \'{"continuation_kind": "goal_round"}\'::jsonb'
            " WHERE run_id = ("
            "   SELECT answer_run_id FROM web_conversation_turns"
            "   WHERE principal_id = $1 AND conversation_id = $2::text::uuid"
            " )",
            _OWNER,
            conversation_id,
        )
    live = await store.live_answer_run(_OWNER, conversation_id)
    assert live is not None and live.continuation_kind == "goal_round"
    assert await store.live_answer_run(_OTHER_OWNER, conversation_id) is None

    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs"
            " SET status = 'succeeded', prepared_input_json = NULL,"
            " result_json = '{}'::jsonb, finished_at = NOW()"
            " WHERE run_id = ("
            "   SELECT answer_run_id FROM web_conversation_turns"
            "   WHERE principal_id = $1 AND conversation_id = $2::text::uuid"
            " )",
            _OWNER,
            conversation_id,
        )

    assert await store.live_answer_run(_OWNER, conversation_id) is None


async def test_deleting_a_conversation_names_the_session_it_removed(
    store: PGWebConversationStore, pool: Any
) -> None:
    """The disk follows the Session row: the deletion says which Session went, and only then.

    A new conversation already holds the Agent Session of its own id. Another owner's deletion
    of it removes nothing and names nothing. The Sessions a fork shares, and the ones a
    delete-all leaves, are held beside those scenarios (`test_web_answer_runs_pg.py`).
    """
    conversation_id = await _conversation(store)

    assert await store.delete_conversation(_OTHER_OWNER, conversation_id) == ConversationDeletion(0)
    assert await _count(pool, "dlightrag_agent_sessions") == 1

    assert await store.delete_conversation(_OWNER, conversation_id) == ConversationDeletion(
        1, sessions=(DeletedSession(_OWNER, conversation_id),)
    )
    assert await _count(pool, "dlightrag_agent_sessions") == 0
    assert await store.delete_conversation(_OWNER, conversation_id) == ConversationDeletion(0)


async def test_the_service_deletes_one_conversation_and_only_its_sessions_head_trees(
    store: PGWebConversationStore, tmp_path: Any
) -> None:
    """Deleting one conversation takes its own Session's files and no other Session's.

    The same owner's other conversation keeps its trees, and so does another owner's: the
    path of each is built from its own owner and Session, never from a pattern.
    """
    from dlightrag.application.access.principal import UserContext, owner_id_from_user
    from dlightrag.application.web_conversations.service import WebConversationService
    from dlightrag.engine.agent.run.agentspace import AgentspaceReclaimer, session_heads_root
    from tests.support.answers import answers_double

    user = UserContext(user_id="alice", auth_mode="jwt", claims={"iss": "https://idp.test"})
    owner = owner_id_from_user(user)
    doomed, kept = await _conversation(store, owner), await _conversation(store, owner)
    others = await _conversation(store, _OTHER_OWNER)
    for holder, session_id in ((owner, doomed), (owner, kept), (_OTHER_OWNER, others)):
        carried = session_heads_root(tmp_path, holder, session_id) / "run-1" / "workspace"
        carried.mkdir(parents=True)
        (carried / "model.py").write_text("x", encoding="utf-8")
    service = WebConversationService(
        store=store,
        answers=answers_double(),
        max_attachments=6,
        cursor_secret=b"integration-cursor-secret",
        workspace_heads=AgentspaceReclaimer(tmp_path),
    )

    assert await service.delete(user, doomed) is True
    await service.drain_reclaims()

    assert not session_heads_root(tmp_path, owner, doomed).exists()
    for holder, session_id in ((owner, kept), (_OTHER_OWNER, others)):
        tree = session_heads_root(tmp_path, holder, session_id)
        assert (tree / "run-1" / "workspace" / "model.py").is_file()

    assert await service.delete_all(user) == 1
    await service.drain_reclaims()
    assert not session_heads_root(tmp_path, owner, kept).exists()
    assert session_heads_root(tmp_path, _OTHER_OWNER, others).is_dir()


async def test_the_empty_conversation_sweep_removes_the_head_trees_of_the_sessions_it_deleted(
    store: PGWebConversationStore, tmp_path: Any
) -> None:
    """The hourly sweep deletes a Session's row along with its empty conversation, and used to
    leave the files its heads carried: nothing named the Session again. Each owner's trees go under
    that owner's own path, and a Session that was not deleted keeps its trees."""
    from dlightrag.application.web_conversations.service import WebConversationService
    from dlightrag.engine.agent.run.agentspace import AgentspaceReclaimer, session_heads_root
    from tests.support.answers import answers_double

    empty = [(owner, await _conversation(store, owner)) for owner in (_OWNER, _OTHER_OWNER)]
    in_use = await _conversation(store)
    await _submit(store, in_use, "a turn keeps this conversation")
    for holder, session_id in (*empty, (_OWNER, in_use)):
        carried = session_heads_root(tmp_path, holder, session_id) / "run-1" / "workspace"
        carried.mkdir(parents=True)
        (carried / "model.py").write_text("x", encoding="utf-8")
    service = WebConversationService(
        store=store,
        answers=answers_double(),
        max_attachments=6,
        cursor_secret=b"integration-cursor-secret",
        workspace_heads=AgentspaceReclaimer(tmp_path),
    )

    try:
        await service.start_retention()
    finally:
        await service.aclose()

    for holder, session_id in empty:
        assert not session_heads_root(tmp_path, holder, session_id).exists()
    assert session_heads_root(tmp_path, _OWNER, in_use).is_dir()


async def _work_head(pool: Any, session_id: str) -> str | None:
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT active_run_id::text FROM dlightrag_session_work_heads"
            " WHERE owner_id = $1 AND session_id = $2::text::uuid",
            _OWNER,
            session_id,
        )


async def test_a_session_admits_one_live_conversation_run_at_a_time(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "the first phase")
    active = await _work_head(pool, conversation_id)
    assert active is not None

    with pytest.raises(SessionWorkBusyError) as busy:
        await _submit(store, conversation_id, "a competing phase")
    assert busy.value.active_run_id == active

    # A different conversation is a different Session: it admits independently.
    other = await _conversation(store)
    await _submit(store, other, "another case")

    claim = await runs.claim_next(worker_id="worker-head")
    assert claim is not None
    assert claim.run.run_id == active
    await runs.finish_success(
        owner_id=_OWNER,
        run_id=active,
        worker_id="worker-head",
        fencing_epoch=claim.run.fencing_epoch,
        result={"answer": "phase done"},
    )

    assert await _work_head(pool, conversation_id) is None
    await _submit(store, conversation_id, "the next phase")
    assert await _work_head(pool, conversation_id) is not None


async def test_a_failed_or_deleted_conversation_run_releases_the_session_slot(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "a phase that fails")
    active = await _work_head(pool, conversation_id)
    assert active is not None
    claim = await runs.claim_next(worker_id="worker-head")
    assert claim is not None
    await runs.finish_failure(
        owner_id=_OWNER,
        run_id=claim.run.run_id,
        worker_id="worker-head",
        fencing_epoch=claim.run.fencing_epoch,
        error_kind="answer_stream_failed",
        error_message="phase failed",
    )
    assert await _work_head(pool, conversation_id) is None
    await _submit(store, conversation_id, "a retried phase")

    # Deleting the conversation while its Run is live takes the slot with it.
    assert (await store.delete_conversation(_OWNER, conversation_id)).conversations == 1
    assert await _work_head(pool, conversation_id) is None


async def _expire_leases(pool: Any) -> None:
    """Lapse every lease, as the clock does once a Run's worker is gone."""
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET lease_expires_at = NOW() - INTERVAL '1 minute'"
            " WHERE status = 'running'"
        )


async def test_a_run_cancelled_while_queued_releases_the_session_slot(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "a phase no worker took up")
    active = await _work_head(pool, conversation_id)
    assert active is not None

    cancelled = await runs.request_cancellation(owner_id=_OWNER, run_id=active)

    assert cancelled.outcome == "cancelled"
    assert await _work_head(pool, conversation_id) is None
    await _submit(store, conversation_id, "the next phase")


async def test_a_stopped_run_whose_worker_died_releases_the_session_slot_in_the_sweep(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "a phase that is stopped")
    claim = await runs.claim_next(worker_id="worker-gone")
    assert claim is not None
    stopped = await runs.request_cancellation(owner_id=_OWNER, run_id=claim.run.run_id)
    assert stopped.outcome == "pending"
    assert await _work_head(pool, conversation_id) == claim.run.run_id
    await _expire_leases(pool)

    assert (await runs.sweep_once()).cancelled == 1

    assert await _work_head(pool, conversation_id) is None
    await _submit(store, conversation_id, "the next phase")


async def test_a_run_given_up_after_repeated_crashes_releases_the_session_slot(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)
    await _submit(store, conversation_id, "a phase that kills its worker")
    active = await _work_head(pool, conversation_id)
    assert active is not None
    await store.append_queued_message(_OWNER, conversation_id, content="next", policies=_WIDE)
    for attempt in range(MAX_RECLAIMS_WITHOUT_PROGRESS):
        assert await runs.claim_next(worker_id=f"worker-{attempt}") is not None
        await _expire_leases(pool)

    # The reclaim that reaches the bound gives the Run up instead of handing it out.
    assert await runs.claim_next(worker_id="worker-last") is None

    record = await runs.get_run(owner_id=_OWNER, run_id=active)
    assert record is not None
    assert (record.status, record.error_kind) == ("failed", RUN_ABANDONED_ERROR_KIND)
    assert await _work_head(pool, conversation_id) is None
    # No observer hears of a swept Run: the recovery sweep's look is what starts the queued words.
    waiting = await store.waiting_turns(_OWNER, limit=10)
    assert [turn.conversation_id for turn in waiting] == [conversation_id]
    await _submit(store, conversation_id, "the next phase")


async def _deliver_queue(
    store: PGWebConversationStore,
    conversation_id: str,
    guard: QueuedDeliveryGuard,
) -> Any:
    """Accept one coalesced queued turn through the same fenced transaction a delivery uses."""
    request = {**_request("queued words"), "agent_session_id": conversation_id}
    submission_id = str(uuid.uuid4())
    return await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint="why",
        queue_guard=guard,
    )


async def test_a_queued_delivery_is_fenced_by_the_queue_it_read(
    store: PGWebConversationStore, pool: Any
) -> None:
    conversation_id = await _conversation(store)
    first = await store.append_queued_message(
        _OWNER, conversation_id, content="the first words", policies=_WIDE
    )
    second = await store.append_queued_message(
        _OWNER, conversation_id, content="the second words", policies=_WIDE
    )
    assert first is not None and second is not None
    stale = QueuedDeliveryGuard(
        message_ids=(first.message_id, second.message_id),
        digest=queued_delivery_digest([first, second]),
    )

    # The reader edits a message after the delivery read the queue: the transaction must
    # refuse the stale prompt, leave the queue, and admit nothing.
    await store.edit_queued_message(
        _OWNER, conversation_id, second.message_id, content="edited words"
    )
    assert await _deliver_queue(store, conversation_id, stale) is None
    assert await _count(pool, "web_conversation_turns") == 0
    assert await _count(pool, "web_conversation_queue") == 2

    messages = await store.queue_messages(_OWNER, conversation_id)
    assert messages is not None
    fresh = QueuedDeliveryGuard(
        message_ids=tuple(message.message_id for message in messages),
        digest=queued_delivery_digest(messages),
    )
    accepted = await _deliver_queue(store, conversation_id, fresh)
    assert accepted is not None
    # The words and the Run that answers them committed together, and the rows are gone.
    assert await store.queue_messages(_OWNER, conversation_id) == ()
    assert await _count(pool, "web_conversation_turns") == 1


async def test_two_simultaneous_acceptances_admit_exactly_one(
    store: PGWebConversationStore, runs: PGRunStore
) -> None:
    conversation_id = await _conversation(store)

    results = await asyncio.gather(
        _submit(store, conversation_id, "the human phase"),
        _submit(store, conversation_id, "the goal round"),
        return_exceptions=True,
    )

    successes = [result for result in results if not isinstance(result, BaseException)]
    refused = [result for result in results if isinstance(result, SessionWorkBusyError)]
    assert len(successes) == 1
    assert len(refused) == 1


async def test_the_workspace_inspector_reads_heads_snapshots_and_file_history(
    store: PGWebConversationStore, pool: Any, runs: PGRunStore
) -> None:
    from dlightrag.engine.runtime.records import SessionWorkBusyError

    conversation_id = await _conversation(store)
    session_id = conversation_id  # a new conversation owns the Agent Session of its own id
    first = str(uuid.uuid7())
    second = str(uuid.uuid7())
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_agent_sessions"
            " (owner_id, session_id, lease_run_id, fencing_epoch)"
            " VALUES ($1, $2::uuid, $3::uuid, 1)"
            " ON CONFLICT (owner_id, session_id) DO NOTHING",
            _OWNER,
            uuid.UUID(session_id),
            uuid.UUID(first),
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_heads"
            " (owner_id, session_id, lane_id, head_run_id, manifest_digest, revision)"
            " VALUES ($1, $2::uuid, 'main', $3::uuid, $4, 2)",
            _OWNER,
            uuid.UUID(session_id),
            uuid.UUID(second),
            "a" * 64,
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_snapshots"
            " (owner_id, session_id, run_id, parent_run_id, manifest_digest, manifest_json)"
            " VALUES ($1, $2::uuid, $3::uuid, NULL, $4, $5::jsonb),"
            "        ($1, $2::uuid, $6::uuid, $3::uuid, $7, $8::jsonb)",
            _OWNER,
            uuid.UUID(session_id),
            uuid.UUID(first),
            "b" * 64,
            json.dumps([{"path": "scripts/model.py", "digest": "c" * 64, "size": 11}]),
            uuid.UUID(second),
            "d" * 64,
            json.dumps(
                [
                    {"path": "scripts/model.py", "digest": "c" * 64, "size": 11},
                    {"path": "artifacts/report.html", "digest": "e" * 64, "size": 20},
                ]
            ),
        )

    heads = await store.agentspace_heads(_OWNER, conversation_id)
    assert heads is not None and len(heads) == 1
    assert (heads[0].lane_id, heads[0].head_run_id, heads[0].revision) == ("main", second, 2)
    snapshots = await store.agentspace_snapshots(_OWNER, conversation_id, limit=10)
    assert snapshots is not None
    assert [(snapshot.run_id, snapshot.file_count) for snapshot in snapshots] == [
        (second, 2),
        (first, 1),
    ]
    # The list carries the diff each snapshot represents, so the timeline needs no second read.
    assert [snapshot.changes for snapshot in snapshots] == [
        AgentspaceSnapshotChanges(added=1, changed=0, removed=0),
        AgentspaceSnapshotChanges(added=1, changed=0, removed=0),
    ]
    files = await store.agentspace_snapshot_files(_OWNER, conversation_id, second)
    assert files is not None
    # The detail's markers are the list's counts resolved onto the files.
    assert {(file.relative_path, file.change) for file in files} == {
        ("scripts/model.py", "unchanged"),
        ("artifacts/report.html", "added"),
    }
    versions = await store.agentspace_file_versions(_OWNER, conversation_id, "scripts/model.py")
    assert versions is not None
    assert [(version.run_id, version.change) for version in versions] == [
        (first, "added"),
        (second, "unchanged"),
    ]
    assert await store.agentspace_heads(_OTHER_OWNER, conversation_id) is None

    # Reset is refused while the Session works, then clears every branch and snapshot.
    await _submit(store, conversation_id, "work still going")
    working = await _work_head(pool, session_id)
    assert working is not None
    with pytest.raises(SessionWorkBusyError):
        await store.reset_session_agentspace(_OWNER, conversation_id)
    assert await store.agentspace_heads(_OWNER, conversation_id) == (heads[0],)

    await end_run(pool, owner_id=_OWNER, run_id=working)
    assert await store.reset_session_agentspace(_OWNER, conversation_id) == session_id
    assert await store.agentspace_heads(_OWNER, conversation_id) == ()
    assert await store.agentspace_snapshots(_OWNER, conversation_id, limit=10) == ()


async def test_a_snapshot_diffs_against_its_parent_and_reads_a_pruned_parent_as_empty(
    store: PGWebConversationStore, pool: Any
) -> None:
    conversation_id = await _conversation(store)
    session_id = conversation_id  # a new conversation owns the Agent Session of its own id
    first, second, third = (str(uuid.uuid7()) for _ in range(3))

    def manifest(*files: tuple[str, str]) -> str:
        return json.dumps(
            [{"path": path, "digest": digest, "size": len(path)} for path, digest in files]
        )

    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_agent_sessions"
            " (owner_id, session_id, lease_run_id, fencing_epoch)"
            " VALUES ($1, $2::uuid, $3::uuid, 1)"
            " ON CONFLICT (owner_id, session_id) DO NOTHING",
            _OWNER,
            uuid.UUID(session_id),
            uuid.UUID(first),
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_snapshots"
            " (owner_id, session_id, run_id, parent_run_id, manifest_digest, manifest_json)"
            " VALUES ($1, $2::uuid, $3::uuid, NULL, $4, $5::jsonb),"
            "        ($1, $2::uuid, $6::uuid, $3::uuid, $7, $8::jsonb),"
            "        ($1, $2::uuid, $9::uuid, $6::uuid, $10, $11::jsonb)",
            _OWNER,
            uuid.UUID(session_id),
            uuid.UUID(first),
            "a" * 64,
            manifest(("keep.md", "a" * 64), ("edit.md", "b" * 64), ("gone.md", "c" * 64)),
            uuid.UUID(second),
            "b" * 64,
            manifest(("keep.md", "a" * 64), ("edit.md", "d" * 64), ("new.md", "e" * 64)),
            uuid.UUID(third),
            "e" * 64,
            manifest(("keep.md", "a" * 64), ("edit.md", "d" * 64), ("new.md", "e" * 64)),
        )

    snapshots = await store.agentspace_snapshots(_OWNER, conversation_id, limit=10)
    assert snapshots is not None
    assert [(snapshot.run_id, snapshot.changes) for snapshot in snapshots] == [
        (third, AgentspaceSnapshotChanges(added=0, changed=0, removed=0)),
        (second, AgentspaceSnapshotChanges(added=1, changed=1, removed=1)),
        (first, AgentspaceSnapshotChanges(added=3, changed=0, removed=0)),
    ]
    files = await store.agentspace_snapshot_files(_OWNER, conversation_id, second)
    assert files is not None
    assert [(file.relative_path, file.change) for file in files] == [
        ("keep.md", "unchanged"),
        ("edit.md", "changed"),
        ("new.md", "added"),
    ]

    # Prune the middle snapshot the way the retained-history bound does. Its child still
    # names it in parent_run_id, but that parent manifest can no longer be read, so the
    # child is diffed against the empty one: every file it holds is added, none removed.
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_session_workspace_snapshots"
            " WHERE owner_id = $1 AND session_id = $2::text::uuid AND run_id = $3::uuid",
            _OWNER,
            session_id,
            uuid.UUID(second),
        )

    files = await store.agentspace_snapshot_files(_OWNER, conversation_id, third)
    assert files is not None
    assert [(file.relative_path, file.change) for file in files] == [
        ("keep.md", "added"),
        ("edit.md", "added"),
        ("new.md", "added"),
    ]
    snapshots = await store.agentspace_snapshots(_OWNER, conversation_id, limit=10)
    assert snapshots is not None
    assert [(snapshot.run_id, snapshot.changes) for snapshot in snapshots] == [
        (third, AgentspaceSnapshotChanges(added=3, changed=0, removed=0)),
        (first, AgentspaceSnapshotChanges(added=3, changed=0, removed=0)),
    ]


async def test_the_goal_round_reads_its_scope_and_session_conversation(
    store: PGWebConversationStore,
) -> None:
    """A `/goal` round continues the newest turn's workspaces, found from its Session."""
    conversation_id = await _conversation(store)
    assert await store.newest_answer_workspaces(_OWNER, conversation_id) is None
    assert await store.conversation_for_session(_OWNER, conversation_id) == conversation_id

    await _submit(store, conversation_id, "first")

    assert await store.newest_answer_workspaces(_OWNER, conversation_id) == ("alpha",)
    assert (
        await store.conversation_for_session(_OWNER, "00000000-0000-7000-8000-0000000000ff") is None
    )


async def _answer_goal(pool: Any, conversation_id: str) -> Any:
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    return await goals.create(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        objective="finish the model",
        max_rounds=4,
    )


def _goal_delivery(
    conversation_id: str, request_id: str, goal: Any, *, content: str
) -> tuple[dict[str, Any], str, str]:
    """One goal-round request, its submission key and its prompt digest."""
    import hashlib
    from uuid import NAMESPACE_URL, uuid5

    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    request = _request(
        content,
        agent_session_id=conversation_id,
        continuation_kind="goal_round",
        goal_id=goal.id,
        goal_revision=goal.revision,
        goal_round=goal.rounds_started,
    )
    submission_id = str(
        uuid5(NAMESPACE_URL, f"dlightrag-goal-delivery:{conversation_id}:{request_id}")
    )
    return request, submission_id, digest


async def test_a_goal_round_delivery_re_checks_the_goal_in_the_transaction(
    pool: Any, store: Any
) -> None:
    """A reserved round is admitted, and the delivered continuation is consumed, atomically."""
    import hashlib

    conversation_id = await _conversation(store)
    goal = await _answer_goal(pool, conversation_id)
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    request_id = str(uuid.uuid7())
    request = _request(
        content,
        agent_session_id=conversation_id,
        continuation_kind="goal_round",
        goal_id=goal.id,
        goal_revision=goal.revision + 1,
        goal_round=1,
    )
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert await store.enqueue_goal_round(
        _OWNER,
        conversation_id,
        request_id=request_id,
        content=content,
        prompt_digest=digest,
        goal_id=goal.id,
        goal_revision=goal.revision + 1,
        goal_round=1,
    )
    submission_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"dlightrag-goal-delivery:{conversation_id}:{request_id}",
        )
    )
    assert not await store.submission_exists(_OWNER, conversation_id, submission_id)

    accepted = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
        goal_round_guard=GoalRoundGuard(
            request_id=request_id,
            prompt_digest=digest,
            goal_id=goal.id,
            goal_revision=goal.revision + 1,
            goal_round=1,
        ),
    )

    assert accepted is not None
    assert await store.pending_goal_round(_OWNER, conversation_id) is None
    assert await store.submission_exists(_OWNER, conversation_id, submission_id)
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    stored = await goals.get(owner_id=_OWNER, session_id=conversation_id)
    assert stored is not None
    assert (stored.id, stored.rounds_started, stored.phase.value) == (goal.id, 1, "active")


async def test_a_goal_round_delivery_refuses_a_mixed_reserved_pair(pool: Any, store: Any) -> None:
    """Revision and rounds must describe one state: a mixed pair is another writer's change."""
    import hashlib

    conversation_id = await _conversation(store)
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    goal = await goals.create(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        objective="finish the model",
        max_rounds=4,
    )
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    request_id = str(uuid.uuid7())
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert await store.enqueue_goal_round(
        _OWNER,
        conversation_id,
        request_id=request_id,
        content=content,
        prompt_digest=digest,
        goal_id=goal.id,
        goal_revision=goal.revision + 1,
        goal_round=1,
    )
    edited = await goals.update(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        goal_id=goal.id,
        revision=goal.revision,
        action="edit",
        objective="finish the revised model",
    )
    assert edited.revision == goal.revision + 1 and edited.rounds_started == 0
    request = _request(
        content,
        agent_session_id=conversation_id,
        continuation_kind="goal_round",
        goal_id=goal.id,
        goal_revision=edited.revision,
        goal_round=1,
    )
    submission_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"dlightrag-goal-delivery:{conversation_id}:{request_id}",
        )
    )

    accepted = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
        goal_round_guard=GoalRoundGuard(
            request_id=request_id,
            prompt_digest=digest,
            goal_id=goal.id,
            goal_revision=goal.revision + 1,
            goal_round=1,
        ),
    )

    assert accepted is None
    assert await store.pending_goal_round(_OWNER, conversation_id) is not None
    stored = await goals.get(owner_id=_OWNER, session_id=conversation_id)
    assert stored is not None and (stored.rounds_started, stored.revision) == (0, edited.revision)


async def test_a_reserved_goal_round_is_refused_after_the_cap_dropped(
    pool: Any, store: Any
) -> None:
    """A cap lowered after reservation refuses cleanly instead of raising the DB round check."""
    import hashlib

    conversation_id = await _conversation(store)
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    goal = await goals.create(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        objective="finish the model",
        max_rounds=2,
    )
    started, _ = await goals.admit_round(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        goal_id=goal.id,
        revision=goal.revision,
    )
    lowered = await goals.update(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        goal_id=started.id,
        revision=started.revision,
        action="edit",
        max_rounds=1,
    )
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    request_id = str(uuid.uuid7())
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert await store.enqueue_goal_round(
        _OWNER,
        conversation_id,
        request_id=request_id,
        content=content,
        prompt_digest=digest,
        goal_id=started.id,
        goal_revision=lowered.revision + 1,
        goal_round=2,
    )
    request = _request(
        content,
        agent_session_id=conversation_id,
        continuation_kind="goal_round",
        goal_id=started.id,
        goal_revision=lowered.revision + 1,
        goal_round=2,
    )
    submission_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"dlightrag-goal-delivery:{conversation_id}:{request_id}",
        )
    )

    accepted = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
        goal_round_guard=GoalRoundGuard(
            request_id=request_id,
            prompt_digest=digest,
            goal_id=started.id,
            goal_revision=lowered.revision + 1,
            goal_round=2,
        ),
    )

    assert accepted is None
    assert await store.pending_goal_round(_OWNER, conversation_id) is not None


@pytest.mark.parametrize("change", ["pause", "clear", "move"])
async def test_a_goal_round_delivery_refuses_a_goal_that_moved(
    pool: Any, store: Any, change: str
) -> None:
    """The transaction's own re-read refuses a continuation the Web read still thought current."""
    import hashlib

    conversation_id = await _conversation(store)
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    goal = await goals.create(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        objective="finish the model",
        max_rounds=4,
    )
    started, _ = await goals.admit_round(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        goal_id=goal.id,
        revision=goal.revision,
    )
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    request_id = str(uuid.uuid7())
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    request, submission_id, _ = _goal_delivery(
        conversation_id, request_id, started, content=content
    )
    assert await store.enqueue_goal_round(
        _OWNER,
        conversation_id,
        request_id=request_id,
        content=content,
        prompt_digest=digest,
        goal_id=started.id,
        goal_revision=started.revision,
        goal_round=started.rounds_started,
    )
    if change == "pause":
        await goals.update(
            owner_id=_OWNER,
            session_id=conversation_id,
            run_id="",
            goal_id=started.id,
            revision=started.revision,
            action="pause",
            human_control=True,
        )
    elif change == "clear":
        await goals.clear(owner_id=_OWNER, session_id=conversation_id, run_id="")
    else:
        await goals.admit_round(
            owner_id=_OWNER,
            session_id=conversation_id,
            run_id="",
            goal_id=started.id,
            revision=started.revision,
        )

    refused = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
        goal_round_guard=GoalRoundGuard(
            request_id=request_id,
            prompt_digest=digest,
            goal_id=started.id,
            goal_revision=started.revision,
            goal_round=started.rounds_started,
        ),
    )

    assert refused is None
    assert await _count(pool, "web_conversation_turns") == 0
    assert await _count(pool, "dlightrag_runs") == 0
    assert await store.pending_goal_round(_OWNER, conversation_id) is not None


async def test_clear_goal_round_deletes_only_the_identity_it_read(store: Any) -> None:
    """A dropped continuation is deleted by identity: a stale clear leaves the newer row alone."""
    conversation_id = await _conversation(store)
    digest = "a" * 64
    request_id = str(uuid.uuid7())
    assert (
        await store.clear_goal_round(
            _OWNER, conversation_id, request_id=request_id, prompt_digest=digest
        )
        is False
    )

    assert await store.enqueue_goal_round(
        _OWNER,
        conversation_id,
        request_id=request_id,
        content="continue",
        prompt_digest=digest,
        goal_id="goal-1",
        goal_revision=2,
        goal_round=1,
    )
    # A clear that names a row this transaction did not read deletes nothing.
    assert (
        await store.clear_goal_round(
            _OWNER,
            conversation_id,
            request_id=str(uuid.uuid7()),
            prompt_digest=digest,
        )
        is False
    )
    pending = await store.pending_goal_round(_OWNER, conversation_id)
    assert pending is not None and pending.request_id == request_id

    assert (
        await store.clear_goal_round(
            _OWNER, conversation_id, request_id=request_id, prompt_digest=digest
        )
        is True
    )
    assert (
        await store.clear_goal_round(
            _OWNER, conversation_id, request_id=request_id, prompt_digest=digest
        )
        is False
    )


async def test_an_ensured_conversation_has_the_session_a_goal_hangs_from(
    pool: Any, store: Any
) -> None:
    """A goal fire makes the conversation first, so its Session exists before any Run does."""
    conversation_id = str(uuid.uuid4())

    await store.ensure_conversation(_OWNER, conversation_id)
    await store.ensure_conversation(_OWNER, conversation_id)

    seed = await store.submission_seed(_OWNER, conversation_id, attachment_limit=0)
    assert seed is not None
    assert (seed.head.conversation_id, seed.head.agent_session_id) == (
        conversation_id,
        conversation_id,
    )
    goals = GoalService(store=PGAnswerGoalStore(pool=pool))
    goal = await goals.create(
        owner_id=_OWNER,
        session_id=conversation_id,
        run_id="",
        objective="finish the review",
        max_rounds=3,
        goal_id="goal-chosen-by-its-fire",
    )
    assert goal.id == "goal-chosen-by-its-fire"
    assert await store.submission_seed(_OTHER_OWNER, conversation_id, attachment_limit=0) is None


async def test_the_blocked_goals_of_every_owner_are_listed_and_no_other_goal(
    pool: Any, store: Any
) -> None:
    """The goal Notices reconcile at a writer's start from this one query."""
    goals = PGAnswerGoalStore(pool=pool)
    mine, theirs, active = (
        await _conversation(store),
        await _conversation(store, _OTHER_OWNER),
        await _conversation(store),
    )

    def goal(goal_id: str, phase: GoalPhase) -> Goal:
        return Goal(
            id=goal_id,
            revision=1,
            objective="finish the model",
            phase=phase,
            max_rounds=3,
            rounds_started=1,
            blocked_reason="needs a decision" if phase is GoalPhase.BLOCKED else None,
        )

    blocked_mine, blocked_theirs = (
        goal("g-mine", GoalPhase.BLOCKED),
        goal("g-theirs", GoalPhase.BLOCKED),
    )
    await goals.insert(owner_id=_OWNER, session_id=mine, goal=blocked_mine, run_id="")
    await goals.insert(owner_id=_OTHER_OWNER, session_id=theirs, goal=blocked_theirs, run_id="")
    await goals.insert(
        owner_id=_OWNER, session_id=active, goal=goal("g-active", GoalPhase.ACTIVE), run_id=""
    )

    listed = {(item.owner_id, item.session_id): item.goal for item in await goals.list_blocked()}

    assert listed == {(_OWNER, mine): blocked_mine, (_OTHER_OWNER, theirs): blocked_theirs}


async def test_a_goal_is_read_back_for_the_run_that_wrote_its_current_revision_and_no_other(
    pool: Any, store: Any
) -> None:
    """A Run recovered after its own update holds the goal as that update left it."""
    goals = PGAnswerGoalStore(pool=pool)
    session = await _conversation(store)
    first = Goal.create("finish the model", max_rounds=3)
    await goals.insert(owner_id=_OWNER, session_id=session, goal=first, run_id="run-a")

    assert await goals.load_written_by(owner_id=_OWNER, session_id=session, run_id="run-a") == first
    assert await goals.load_written_by(owner_id=_OWNER, session_id=session, run_id="run-b") is None

    # The next revision is written by another Run: the first no longer wrote the current one.
    second = first.edit(revision=first.revision, objective="finish the model well")
    assert await goals.replace(
        owner_id=_OWNER, session_id=session, previous=first, goal=second, run_id="run-b"
    )
    assert await goals.load_written_by(owner_id=_OWNER, session_id=session, run_id="run-a") is None
    assert (
        await goals.load_written_by(owner_id=_OWNER, session_id=session, run_id="run-b") == second
    )
    assert (
        await goals.load_written_by(owner_id=_OTHER_OWNER, session_id=session, run_id="run-b")
        is None
    )


# ---------------------------------------------------------------------------
# A Schedule's Run that told its owner nothing is quiet (ADR 0007 §3)
# ---------------------------------------------------------------------------


async def _submit_run(store: PGWebConversationStore, conversation_id: str, query: str) -> str:
    """Accept one turn and give back the id of its Run."""
    request = {**_request(query), "agent_session_id": conversation_id}
    submission_id = str(uuid.uuid4())
    run_id = str(uuid.uuid7())
    created = await store.create_answer_turn(
        principal_id=_OWNER,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=_turn_envelope(
            owner=_OWNER,
            request=request,
            submission_id=submission_id,
            fingerprint=run_request_fingerprint(request),
        ),
        run_id=run_id,
        title_hint="why",
    )
    assert created is not None
    return run_id


async def _settle(pool: Any, run_id: str, status: str = "succeeded") -> None:
    async with pool.acquire() as conn:
        # The rows a Run in each state must hold: a Run that is over has no prepared input and a
        # finish time, a succeeded one a result, a failed one its error kind.
        await conn.execute(
            "UPDATE dlightrag_runs SET status = $2, "
            "prepared_input_json = CASE WHEN $2 IN ('queued', 'running') "
            "THEN prepared_input_json END, "
            "result_json = CASE WHEN $2 = 'succeeded' THEN '{}'::jsonb END, "
            "error_kind = CASE WHEN $2 = 'failed' THEN 'worker_lost' END, "
            "finished_at = CASE WHEN $2 IN ('queued', 'running') THEN NULL ELSE NOW() END "
            "WHERE run_id = $1::uuid",
            run_id,
            status,
        )


async def test_a_turn_kept_as_quiet_stays_quiet_whatever_becomes_of_its_schedule_and_no_other_is(
    pool: Any, runs: PGRunStore, store: PGWebConversationStore
) -> None:
    from dlightrag.adapters.postgres.runtime.schedules import PGScheduleStore
    from dlightrag.application.access.principal import UserContext
    from dlightrag.application.schedules.cadence import Cadence, CronExpression
    from dlightrag.application.schedules.model import FireState, Schedule, Target

    schedules = PGScheduleStore(pool=pool)
    now = datetime.datetime(2026, 12, 7, 12, tzinfo=datetime.UTC)
    user = UserContext(user_id="alpha", auth_mode="jwt", claims={})
    watching = await schedules.create(
        Schedule.create(
            owner_id=_OWNER,
            principal=user,
            name="Watch",
            prompt="Check.",
            workspaces=["alpha"],
            target=Target.SAME_CONVERSATION,
            cadence=Cadence("UTC", CronExpression.parse("0 * * * *"), None),
            max_tokens_per_day=1_000,
            now=now,
        ),
        max_active=20,
    )
    conversations: dict[str, str] = {}

    async def turn(query: str) -> str:
        # Each in a conversation of its own: a Session admits one live Run at a time.
        conversation_id = await _conversation(store)
        run_id = await _submit_run(store, conversation_id, query)
        conversations[run_id] = conversation_id
        return run_id

    async def fired(hour: int) -> str:
        run_id = await turn(f"check {hour}")
        due = await manual_fire(
            schedules, watching, now + datetime.timedelta(hours=hour), fires_kept=200
        )
        assert due is not None
        await schedules.finish_fire(
            _OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=run_id,
            conversation_id=conversations[run_id],
            failure_streak=3,
        )
        await _settle(pool, run_id)
        return run_id

    kept = await fired(1)
    unmarked = await fired(2)  # a Fire's Run that the Schedule did not keep as quiet
    person = await turn("a person asked")
    await _settle(pool, person)
    running = await turn("still working")
    await store.mark_turn_quiet(_OWNER, kept)
    await store.mark_turn_quiet(_OWNER, str(uuid.uuid4()))  # a Run with no turn is left alone

    expected = {kept: True, unmarked: False, person: False, running: False}

    async def read() -> tuple[dict[str, bool], dict[str, bool]]:
        turns: dict[str, bool] = {}
        for conversation_id in conversations.values():
            page = await _history(store, conversation_id, limit=5)
            assert page is not None
            (shown,) = page.turns
            turns[shown.answer_run_id] = shown.quiet
        activity = await store.recent_answer_runs(_OWNER, limit=20)
        return turns, {item.run_id: item.quiet for item in activity}

    assert await read() == (expected, expected)
    # Trimming the Schedule's Fires to none, or deleting the Schedule, rewrites nothing the page showed.
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM dlightrag_schedule_fires WHERE owner_id = $1", _OWNER)
    assert await read() == (expected, expected)
    assert await schedules.delete(_OWNER, watching.schedule_id)
    assert await read() == (expected, expected)


async def test_a_conversation_is_independent_as_its_newest_turns_run_was_accepted(
    store: PGWebConversationStore,
) -> None:
    """The page marks it and a later turn is accepted the same way: both read this one fact."""
    asked = await _conversation(store)
    ordinary = await _conversation(store)
    untouched = await _conversation(store)

    async def turn(conversation_id: str, **extra: Any) -> None:
        request = {**_request("Research ACME", **extra), "agent_session_id": conversation_id}
        submission_id = str(uuid.uuid4())
        created = await store.create_answer_turn(
            principal_id=_OWNER,
            conversation_id=conversation_id,
            submission_id=submission_id,
            envelope=_turn_envelope(
                owner=_OWNER,
                request=request,
                submission_id=submission_id,
                fingerprint=run_request_fingerprint(request),
            ),
            run_id=str(uuid.uuid7()),
            title_hint=None,
        )
        assert created is not None

    await turn(asked, independent=True)
    await turn(ordinary, independent=False)

    async def independent(conversation_id: str) -> tuple[bool, bool]:
        page = await _history(store, conversation_id, limit=10)
        seed = await store.submission_seed(_OWNER, conversation_id, attachment_limit=0)
        assert page is not None and seed is not None
        return page.conversation.independent, seed.head.independent

    assert await independent(asked) == (True, True)
    assert await independent(ordinary) == (False, False)
    # A conversation with no turn has not chosen, and another owner's reads nothing of it.
    assert await independent(untouched) == (False, False)
    assert await _history(store, asked, limit=10, owner=_OTHER_OWNER) is None


async def test_delete_conversations_deletes_selected_batch_with_runs_and_ignores_other_owners(
    store: PGWebConversationStore,
) -> None:
    """Batch deletion removes owned conversations and their linked runs atomically in one txn,
    ignoring foreign and already-missing IDs while leaving unselected conversations intact."""
    first = await _conversation(store)
    second = await _conversation(store)
    survivor = await _conversation(store)
    other_owner_cid = await _conversation(store, owner=_OTHER_OWNER)
    missing_cid = str(uuid.uuid4())

    for cid in (first, second, survivor):
        request = {**_request(f"q-{cid}"), "agent_session_id": cid}
        submission_id = str(uuid.uuid4())
        created = await store.create_answer_turn(
            principal_id=_OWNER,
            conversation_id=cid,
            submission_id=submission_id,
            envelope=_turn_envelope(
                owner=_OWNER,
                request=request,
                submission_id=submission_id,
                fingerprint=run_request_fingerprint(request),
            ),
            run_id=str(uuid.uuid7()),
            title_hint=None,
        )
        assert created is not None

    deletion = await store.delete_conversations(
        _OWNER,
        [second, first, first, other_owner_cid, missing_cid],
    )
    assert deletion.conversations == 2
    assert await _history(store, first, limit=10) is None
    assert await _history(store, second, limit=10) is None
    assert await _history(store, survivor, limit=10) is not None
    assert await _history(store, other_owner_cid, limit=10, owner=_OTHER_OWNER) is not None
