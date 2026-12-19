# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web conversation deletion fails closed on a malformed row or store result.

Batching, rollback and the bounded working set run against PostgreSQL in
tests/integration/test_web_answer_runs_pg.py.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dlightrag.adapters.postgres.web import web_conversations as pg_web
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.application.web_conversations.models import ConversationDeletion
from dlightrag.engine.runtime.records import DeletedSession, RunDeletion
from tests.support.pg_fakes import FakePool


@dataclass
class _DeletionState:
    conversations: dict[str, str]
    runs: dict[str, list[str]]
    blobs: set[str]
    sessions: set[str]
    routing: dict[str, str]


class _Transaction:
    def __init__(self, conn: _RecordingConnection) -> None:
        self._conn = conn
        self._snapshot: _DeletionState | None = None

    async def __aenter__(self) -> None:
        self._conn.transactions += 1
        self._snapshot = copy.deepcopy(self._conn.state)

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is not None:
            assert self._snapshot is not None
            self._conn.state = self._snapshot


class _RecordingConnection:
    def __init__(self, state: _DeletionState, *, malformed_run_row: bool = False) -> None:
        self.state = state
        self.malformed_run_row = malformed_run_row
        self.transactions = 0
        self.fetch_calls = 0
        self.fetchrow_calls = 0
        self.fetchval_calls = 0
        self.execute_calls = 0
        self.max_fetched_rows = 0
        self.max_pending_session_cleanups = 0
        self.released: list[tuple[list[str], list[str]]] = []
        self._pending_session_cleanups: list[str] = []

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    def _record_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.max_fetched_rows = max(self.max_fetched_rows, len(rows))
        return rows

    def delete_unreferenced_sessions(self, session_ids: list[str]) -> list[str]:
        """The Session cleanup a conversation deletion runs, answering with the rows it removed."""
        assert sorted(session_ids) == sorted(self._pending_session_cleanups)
        self._pending_session_cleanups = []
        removed: list[str] = []
        for session_id in session_ids:
            if session_id not in self.state.routing.values() and session_id in self.state.sessions:
                self.state.sessions.discard(session_id)
                removed.append(session_id)
        return removed

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls += 1
        assert not self._pending_session_cleanups
        if query == pg_web._LOCK_PRINCIPAL_CONVERSATION_BATCH:  # pyright: ignore[reportPrivateUsage]
            principal_id, limit = args
            assert principal_id == "owner"
            rows = [
                {"conversation_id": conversation_id, "agent_session_id": session_id}
                for conversation_id, session_id in sorted(self.state.conversations.items())[
                    : int(limit)
                ]
            ]
            return self._record_rows(rows)
        if query == pg_web._SELECT_LINKED_CONVERSATION_BATCH:  # pyright: ignore[reportPrivateUsage]
            principal_id, conversation_ids, limit = args
            assert principal_id == "owner"
            rows = [
                {"conversation_id": conversation_id}
                for conversation_id in sorted(conversation_ids)
                if self.state.runs.get(conversation_id)
            ][: int(limit)]
            return self._record_rows(rows)
        if query == pg_web._DELETE_CONVERSATION_BATCH:  # pyright: ignore[reportPrivateUsage]
            principal_id, conversation_ids, limit = args
            assert principal_id == "owner"
            assert len(conversation_ids) <= int(limit)
            rows: list[dict[str, Any]] = []
            for conversation_id in sorted(conversation_ids):
                assert not self.state.runs.get(conversation_id)
                session_id = self.state.conversations.pop(conversation_id, None)
                if session_id is not None:
                    self.state.runs.pop(conversation_id, None)
                    rows.append(
                        {"conversation_id": conversation_id, "agent_session_id": session_id}
                    )
            self._pending_session_cleanups = [row["agent_session_id"] for row in rows]
            self.max_pending_session_cleanups = max(
                self.max_pending_session_cleanups,
                len(self._pending_session_cleanups),
            )
            return self._record_rows(rows)
        if query == pg_web._SELECT_CONVERSATION_RUN_BATCH:  # pyright: ignore[reportPrivateUsage]
            principal_id, conversation_id, limit = args
            assert principal_id == "owner"
            run_ids = self.state.runs.get(str(conversation_id), [])[: int(limit)]
            if self.malformed_run_row and run_ids:
                self.malformed_run_row = False
                return self._record_rows([{"answer_run_id": "not-a-uuid"}])
            return self._record_rows([{"answer_run_id": run_id} for run_id in run_ids])
        raise AssertionError(f"unexpected fetch query: {query}")

    async def fetchrow(self, query: str, *args: Any) -> dict[str, str] | None:
        self.fetchrow_calls += 1
        assert not self._pending_session_cleanups
        if query != pg_web._LOCK_CONVERSATION:  # pyright: ignore[reportPrivateUsage]
            raise AssertionError(f"unexpected fetchrow query: {query}")
        principal_id, conversation_id = args
        assert principal_id == "owner"
        session_id = self.state.conversations.get(str(conversation_id))
        return {"agent_session_id": session_id} if session_id is not None else None

    async def fetchval(self, query: str, *args: Any) -> str | None:
        self.fetchval_calls += 1
        assert not self._pending_session_cleanups
        if query != pg_web._DELETE_CONVERSATION:  # pyright: ignore[reportPrivateUsage]
            raise AssertionError(f"unexpected fetchval query: {query}")
        principal_id, conversation_id = args
        assert principal_id == "owner"
        conversation_id = str(conversation_id)
        assert not self.state.runs.get(conversation_id)
        session_id = self.state.conversations.pop(conversation_id, None)
        if session_id is not None:
            self.state.runs.pop(conversation_id, None)
            self._pending_session_cleanups = [session_id]
            self.max_pending_session_cleanups = max(self.max_pending_session_cleanups, 1)
        return session_id

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls += 1
        if query == pg_web._RELEASE_STALE_SESSION_WORK:  # pyright: ignore[reportPrivateUsage]
            assert not self._pending_session_cleanups
            owners, session_ids = args
            assert set(owners) == {"owner"}
            self.released.append((list(owners), [str(value) for value in session_ids]))
            return "DELETE 0"
        raise AssertionError(f"unexpected execute query: {query}")


class _DeletingRunStore:
    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        malformed_result: bool = False,
        make_no_progress: bool = False,
    ) -> None:
        self.fail_on_call = fail_on_call
        self.malformed_result = malformed_result
        self.make_no_progress = make_no_progress
        self.calls = 0
        self.max_run_ids = 0

    async def delete_runs_in(
        self,
        conn: _RecordingConnection,
        *,
        owner_id: str,
        run_ids: list[str],
    ) -> RunDeletion:
        assert owner_id == "owner"
        self.calls += 1
        self.max_run_ids = max(self.max_run_ids, len(run_ids))
        if self.fail_on_call == self.calls:
            raise RuntimeError("injected batch failure")
        if self.make_no_progress:
            return RunDeletion(runs=0, artifacts=0)

        selected = set(run_ids)
        deleted = 0
        for conversation_id, linked_ids in conn.state.runs.items():
            survivors = [run_id for run_id in linked_ids if run_id not in selected]
            deleted += len(linked_ids) - len(survivors)
            conn.state.runs[conversation_id] = survivors
        removed_sessions: list[DeletedSession] = []
        for run_id in sorted(selected):
            conn.state.blobs.discard(run_id)
            session_id = conn.state.routing.pop(run_id, None)
            if (
                session_id is not None
                and session_id not in conn.state.routing.values()
                and session_id in conn.state.sessions
            ):
                # As the real store does: the Session row goes with its last Run, and the
                # deletion names it, so a caller that reclaims files hears of it.
                conn.state.sessions.discard(session_id)
                removed_sessions.append(DeletedSession(owner_id=owner_id, session_id=session_id))
        if self.malformed_result:
            return cast(Any, SimpleNamespace(runs="many", artifacts=0))
        return RunDeletion(runs=deleted, artifacts=deleted, sessions=tuple(removed_sessions))

    async def delete_unreferenced_sessions_in(
        self, conn: _RecordingConnection, *, sessions: list[tuple[str, str]]
    ) -> tuple[DeletedSession, ...]:
        """The one statement that deletes a Session row no routed Run references."""
        assert {owner for owner, _session in sessions} == {"owner"}
        removed = conn.delete_unreferenced_sessions([session for _owner, session in sessions])
        return tuple(DeletedSession(owner_id="owner", session_id=session) for session in removed)


def _id(value: int) -> str:
    return str(uuid.UUID(int=value))


def _state(*, conversations: int, runs_per_first: int = 0) -> _DeletionState:
    conversation_rows = {_id(index + 1): _id(1_000_000 + index) for index in range(conversations)}
    linked_runs = {conversation_id: [] for conversation_id in conversation_rows}
    if conversation_rows and runs_per_first:
        first = min(conversation_rows)
        linked_runs[first] = [_id(2_000_000 + index) for index in range(runs_per_first)]
    all_runs = {run_id for run_ids in linked_runs.values() for run_id in run_ids}
    return _DeletionState(
        conversations=conversation_rows,
        runs=linked_runs,
        blobs=set(all_runs),
        sessions=set(conversation_rows.values()),
        routing={},
    )


def _store(conn: _RecordingConnection, run_store: _DeletingRunStore) -> PGWebConversationStore:
    store = PGWebConversationStore(
        pool=cast(Any, FakePool(conn)),
        run_store=cast(Any, run_store),
    )
    store._initialized = True  # pyright: ignore[reportPrivateUsage]
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("connection_options", "run_store_options", "message"),
    (
        pytest.param(
            {"malformed_run_row": True},
            {},
            "non-canonical UUID",
            id="malformed-id",
        ),
        pytest.param(
            {},
            {"malformed_result": True},
            "invalid deletion result",
            id="malformed-store-result",
        ),
        pytest.param(
            {},
            {"make_no_progress": True},
            "no forward progress",
            id="run-id-collision",
        ),
    ),
)
async def test_malformed_deletion_inputs_fail_closed(
    connection_options: dict[str, Any],
    run_store_options: dict[str, Any],
    message: str,
) -> None:
    state = _state(conversations=1, runs_per_first=3)
    conversation_id = next(iter(state.conversations))
    before = copy.deepcopy(state)
    conn = _RecordingConnection(state, **connection_options)

    with pytest.raises(RuntimeError, match=message):
        await _store(conn, _DeletingRunStore(**run_store_options)).delete_conversation(
            "owner", conversation_id
        )

    assert conn.state == before


@pytest.mark.asyncio
async def test_a_conversation_deletion_names_the_session_whichever_statement_removed_it() -> None:
    """The Session row can go with the conversation's last Run (the run store's deletion) or
    after the conversation row (the cleanup that follows it); either way the result names it, with
    the owner, so the files its heads carry are reclaimed."""
    state = _state(conversations=1, runs_per_first=1)
    conversation_id = next(iter(state.conversations))
    session_id = state.conversations[conversation_id]
    state.routing[state.runs[conversation_id][0]] = session_id
    conn = _RecordingConnection(state)

    deletion = await _store(conn, _DeletingRunStore()).delete_conversation("owner", conversation_id)

    assert deletion == ConversationDeletion(
        conversations=1, sessions=(DeletedSession(owner_id="owner", session_id=session_id),)
    )
    assert session_id not in state.sessions
    # The work slot of the Session is released by its own statement, naming the Session.
    assert conn.released == [(["owner"], [session_id])]


@pytest.mark.asyncio
async def test_a_conversation_without_runs_still_has_its_session_removed_and_named() -> None:
    state = _state(conversations=1)
    conversation_id = next(iter(state.conversations))
    session_id = state.conversations[conversation_id]

    deletion = await _store(_RecordingConnection(state), _DeletingRunStore()).delete_conversation(
        "owner", conversation_id
    )

    assert deletion.sessions == (DeletedSession(owner_id="owner", session_id=session_id),)


@pytest.mark.asyncio
async def test_a_session_a_surviving_run_still_routes_to_is_not_named() -> None:
    """A fork's Run, in no conversation being deleted, routes to the Session: the row stays and
    so do the trees, and the deletion reports nothing to reclaim."""
    state = _state(conversations=1)
    conversation_id = next(iter(state.conversations))
    session_id = state.conversations[conversation_id]
    state.routing[_id(3_000_000)] = session_id
    conn = _RecordingConnection(state)

    deletion = await _store(conn, _DeletingRunStore()).delete_conversation("owner", conversation_id)

    assert deletion == ConversationDeletion(conversations=1)
    assert session_id in state.sessions


@pytest.mark.asyncio
async def test_deleting_every_conversation_names_each_session_that_went_and_not_the_survivor() -> (
    None
):
    state = _state(conversations=3)
    ordered = sorted(state.conversations.items())
    survivor = ordered[1][1]
    state.routing[_id(3_000_000)] = survivor  # a Run outside every conversation routes to it
    conn = _RecordingConnection(state)

    deletion = await _store(conn, _DeletingRunStore()).delete_all_conversations("owner")

    assert deletion.conversations == 3
    assert deletion.sessions == tuple(
        DeletedSession(owner_id="owner", session_id=session)
        for _conversation, session in ordered
        if session != survivor
    )
    assert state.sessions == {survivor}
