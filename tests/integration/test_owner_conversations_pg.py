# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The owner's other conversations, read and copied over, against PostgreSQL (ADR 0019).

The rows are the ones a Run's settlement and the Web write (a conversation, its turns, the heads and
snapshots of its Session); the trees are staged by the code that stages them. What a Run in one
conversation reaches of another is the owner's alone, and reading it changes nothing of it.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.owner_conversations import PGOwnerConversations
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.conversations.records import (
    PUBLISHED,
    ConversationGone,
    OwnConversation,
)
from dlightrag.agent_modules.conversations.tools import (
    ConversationsHost,
    copy_from_conversation_tool,
    read_conversation_tool,
)
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.application.answer.service.observation import AnswerObservation
from dlightrag.application.web_conversations.transcript import OwnerConversationRecords
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agentspace import (
    owner_shard,
    owner_tag,
    session_heads_root,
    stage_session_head,
)
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView
from dlightrag.engine.agent.tools.contracts import ToolResult
from dlightrag.engine.runtime.records import (
    PreparedRunEnvelope,
    RunAccessScope,
    run_request_fingerprint,
)
from tests.support.conversations import NoArtifacts
from tests.support.host_sandbox import HostEnvironment
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres
from tests.support.tool_helpers import tool_runtime

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

OWNER = "principal-alpha"


def _same_shard_owner() -> str:
    """Another owner whose files lie under the same shard directory, by a fixed search."""
    for number in range(10_000):
        candidate = f"another-owner-{number}"
        if owner_shard(candidate) == owner_shard(OWNER):
            return candidate
    raise AssertionError("no owner shares the shard")


OTHER = _same_shard_owner()


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_ownerconv_{uuid.uuid4().hex[:12]}"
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
async def store(pool: Any) -> PGWebConversationStore:
    runs = PGRunStore(pool=pool)
    await runs.initialize()
    created = PGWebConversationStore(pool=pool, run_store=runs)
    await created.initialize()
    return created


async def conversation(store: PGWebConversationStore, owner: str, *, title: str) -> str:
    row = await store.create_conversation(owner)
    conversation_id = str(row["conversation_id"])
    await store.rename_conversation(owner, conversation_id, title=title)
    return conversation_id


async def turn(store: PGWebConversationStore, owner: str, conversation_id: str, query: str) -> None:
    request = {
        "query": query,
        "workspaces": ["alpha"],
        "history": [],
        "agent_session_id": conversation_id,
        "agent_lane_id": "main",
    }
    submission_id = str(uuid.uuid4())
    created = await store.create_answer_turn(
        principal_id=owner,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=PreparedRunEnvelope(
            run_kind="answer",
            lane="query",
            submitted_by=owner,
            access_scope=RunAccessScope(kind="owner", scope_id=owner),
            submission_key=submission_id,
            request_fingerprint=run_request_fingerprint(request),
            payload=request,
            accepted_input=accepted_input_envelope(request),
            retention_seconds=365 * 24 * 60 * 60,
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
    )
    assert created is not None


async def save(
    pool: Any,
    root: Path,
    scratch: Path,
    owner: str,
    session_id: str,
    files: dict[str, bytes],
    *,
    lane: str = "main",
    manifest_extra: list[dict[str, Any]] | None = None,
) -> str:
    """Commit a head the way a settled Run does: the tree on disk, the snapshot and the lane's head."""
    workspace = scratch / uuid.uuid4().hex
    for relative, data in files.items():
        (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
        (workspace / relative).write_bytes(data)
    run_id = str(uuid.uuid4())
    staged = stage_session_head(
        workspace=workspace, heads_root=session_heads_root(root, owner, session_id), run_id=run_id
    )
    manifest = [
        {"path": file.relative_path, "digest": file.content_digest, "size": file.size_bytes}
        for file in staged.files
    ] + (manifest_extra or [])
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_agent_sessions (owner_id, session_id, lease_run_id,"
            " fencing_epoch) VALUES ($1, $2::uuid, $3::uuid, 1)"
            " ON CONFLICT (owner_id, session_id) DO NOTHING",
            owner,
            uuid.UUID(session_id),
            uuid.UUID(run_id),
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_snapshots"
            " (owner_id, session_id, run_id, parent_run_id, manifest_digest, manifest_json)"
            " VALUES ($1, $2::uuid, $3::uuid, NULL, $4, $5::jsonb)",
            owner,
            uuid.UUID(session_id),
            uuid.UUID(run_id),
            staged.manifest_digest,
            json.dumps(manifest),
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_heads"
            " (owner_id, session_id, lane_id, head_run_id, manifest_digest)"
            " VALUES ($1, $2::uuid, $3, $4::uuid, $5)",
            owner,
            uuid.UUID(session_id),
            lane,
            uuid.UUID(run_id),
            staged.manifest_digest,
        )
    return run_id


async def dump(pool: Any) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the tables a conversation lives in, for a before and after of a read."""
    tables = {
        "web_conversations": "principal_id, conversation_id",
        "web_conversation_turns": "principal_id, conversation_id, turn_number",
        "dlightrag_runs": "owner_id, run_id",
        "dlightrag_agent_sessions": "owner_id, session_id",
        "dlightrag_session_workspace_heads": "owner_id, session_id, lane_id",
        "dlightrag_session_workspace_snapshots": "owner_id, session_id, run_id",
        "dlightrag_session_work_heads": "owner_id, session_id",
        "dlightrag_answer_session_notes": "owner_id, session_id, relative_path",
        "dlightrag_answer_goals": "owner_id, session_id",
        "dlightrag_schedules": "owner_id, schedule_id",
        "dlightrag_schedule_fires": "owner_id, schedule_id, slot",
    }
    found: dict[str, list[tuple[Any, ...]]] = {}
    async with pool.acquire() as conn:
        for table, order in tables.items():
            rows = await conn.fetch(f"SELECT * FROM {table} ORDER BY {order}")  # noqa: S608 - fixed names
            found[table] = [tuple(row.values()) for row in rows]
    return found


def tree(root: Path) -> dict[str, tuple[bytes, int, int]]:
    found: dict[str, tuple[bytes, int, int]] = {}
    for current, _directories, names in os.walk(root):
        for name in names:
            path = Path(current) / name
            info = path.lstat()
            found[str(path.relative_to(root))] = (path.read_bytes(), info.st_ino, info.st_mtime_ns)
    return found


def records(store: PGWebConversationStore, pool: Any, view: ReaderView) -> OwnerConversationRecords:
    return OwnerConversationRecords(
        directory=PGOwnerConversations(pool=pool),
        store=store,
        artifacts=NoArtifacts(),
        activity=AnswerObservation(
            store=PGRunStore(pool=pool), child_roster_cursor_secret=b"owner-conversations-test"
        ),
        reader=lambda: view,
    )


READER = ReaderView(mask=ProtectedTextIndex.empty().mask, index=ProtectedTextIndex.empty())


async def test_the_list_is_the_owners_other_conversations_with_what_each_carries(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    here = await conversation(store, OWNER, title="Here")
    older = await conversation(store, OWNER, title="Older")
    newer = await conversation(store, OWNER, title="Newer")
    empty = await conversation(store, OWNER, title="Empty")
    theirs = await conversation(store, OTHER, title="Theirs")
    await turn(store, OWNER, older, "first question")
    await save(pool, root, scratch, OWNER, newer, {"a.txt": b"aa", "d/b.txt": b"b"})
    await save(pool, root, scratch, OTHER, theirs, {"secret.txt": b"s"})
    await turn(store, OTHER, theirs, "their question")
    directory = PGOwnerConversations(pool=pool)

    mine = await directory.conversations(
        owner_id=OWNER, excluding=OwnConversation(here, "main"), after=None, limit=10
    )
    others = await directory.conversations(owner_id=OTHER, excluding=None, after=None, limit=10)

    # The conversation the Run is in, an empty one and every one of another owner's are not listed.
    assert [
        (entry.conversation_id, entry.turns, entry.files, entry.file_bytes) for entry in mine
    ] == [
        (older, 1, 0, 0),
        (newer, 0, 2, 3),
    ]
    assert [entry.conversation_id for entry in others] == [theirs]
    assert empty not in {entry.conversation_id for entry in mine}
    assert mine[0].files_saved_at is None and mine[1].files_saved_at is not None

    first = await directory.conversations(owner_id=OWNER, excluding=None, after=None, limit=2)
    second = await directory.conversations(
        owner_id=OWNER, excluding=None, after=first[-1].position, limit=2
    )
    assert len({entry.conversation_id for entry in (*first, *second)}) == len(first) + len(second)
    assert await directory.entry(owner_id=OTHER, conversation_id=newer, excluding=None) is None
    assert await directory.entry(owner_id=OWNER, conversation_id=empty, excluding=None) is None
    assert (await directory.entry(owner_id=OWNER, conversation_id=newer, excluding=None)) == mine[1]


async def test_a_head_lists_what_it_carries_and_never_what_a_head_leaves_out(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    found = await conversation(store, OWNER, title="Old head")
    old_entries = [
        {"path": "skills/card/gate.md", "digest": "a" * 64, "size": 9},
        {"path": "notes/n.md", "digest": "b" * 64, "size": 1},
        {"path": "tmp/t", "digest": "c" * 64, "size": 1},
        {"path": "skillset/x", "digest": "d" * 64, "size": 4},
    ]
    await save(pool, root, scratch, OWNER, found, {"keep.txt": b"keep"}, manifest_extra=old_entries)
    directory = PGOwnerConversations(pool=pool)

    head = await directory.head(owner_id=OWNER, conversation_id=found)
    entry = await directory.entry(owner_id=OWNER, conversation_id=found, excluding=None)

    assert head is not None and [file.path for file in head.files] == ["keep.txt", "skillset/x"]
    assert entry is not None and (entry.files, entry.file_bytes) == (2, 8)
    assert await directory.head(owner_id=OTHER, conversation_id=found) is None
    for forged in (found.upper(), "not-a-uuid", "", str(uuid.uuid4()), found + " ", "../" + found):
        assert await directory.head(owner_id=OWNER, conversation_id=forged) is None
        assert await directory.entry(owner_id=OWNER, conversation_id=forged, excluding=None) is None


async def test_a_fork_has_its_own_lane_and_so_its_own_head(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    main = await conversation(store, OWNER, title="Main")
    fork = str(uuid.uuid4())
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO web_conversations (principal_id, conversation_id, agent_session_id,"
            " agent_lane_id, title) VALUES ($1, $2::uuid, $3::uuid, 'fork-1', 'Fork')",
            OWNER,
            fork,
            uuid.UUID(main),
        )
    await save(pool, root, scratch, OWNER, main, {"main.txt": b"m"})
    await save(
        pool, root, scratch, OWNER, main, {"fork.txt": b"f", "more.txt": b"f"}, lane="fork-1"
    )
    directory = PGOwnerConversations(pool=pool)

    in_main = await directory.head(owner_id=OWNER, conversation_id=main)
    in_fork = await directory.head(owner_id=OWNER, conversation_id=fork)
    listed = await directory.conversations(
        owner_id=OWNER, excluding=OwnConversation(main, "main"), after=None, limit=10
    )

    assert in_main is not None and [file.path for file in in_main.files] == ["main.txt"]
    assert in_fork is not None and [file.path for file in in_fork.files] == ["fork.txt", "more.txt"]
    assert in_main.head_run_id != in_fork.head_run_id and in_main.session_id == in_fork.session_id
    # From the main line, the fork is another conversation; the main line is not listed to itself.
    assert [entry.conversation_id for entry in listed] == [fork]


async def test_a_deleted_conversation_and_a_reset_workspace_are_no_longer_found(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    deleted = await conversation(store, OWNER, title="Deleted")
    reset = await conversation(store, OWNER, title="Reset")
    await turn(store, OWNER, reset, "kept turn")
    await save(pool, root, scratch, OWNER, deleted, {"a.txt": b"a"})
    await save(pool, root, scratch, OWNER, reset, {"b.txt": b"b"})
    directory = PGOwnerConversations(pool=pool)
    assert await directory.head(owner_id=OWNER, conversation_id=deleted) is not None
    async with pool.acquire() as conn:  # the turn's Run is over, so the Session is at rest
        await conn.execute("UPDATE dlightrag_session_work_heads SET active_run_id = NULL")

    await store.delete_conversation(OWNER, deleted)
    await store.reset_session_agentspace(OWNER, reset)

    assert await directory.entry(owner_id=OWNER, conversation_id=deleted, excluding=None) is None
    assert await directory.head(owner_id=OWNER, conversation_id=deleted) is None
    assert await directory.head(owner_id=OWNER, conversation_id=reset) is None
    left = await directory.entry(owner_id=OWNER, conversation_id=reset, excluding=None)
    assert left is not None and (left.turns, left.files) == (1, 0)


async def test_a_run_in_one_conversation_reads_and_copies_from_another_and_changes_nothing_there(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    here = await conversation(store, OWNER, title="Scheduled")
    earlier = await conversation(store, OWNER, title="Gold research")
    theirs = await conversation(store, OTHER, title="Gold, theirs")
    case = bytes(range(256)) * 9
    await turn(store, OWNER, earlier, "what is the gold price")
    await save(pool, root, scratch, OWNER, earlier, {"artifacts/case.json": case, "x.txt": b"x"})
    await save(pool, root, scratch, OTHER, theirs, {"artifacts/case.json": b"their case"})
    await turn(store, OTHER, theirs, "gold")
    host = ConversationsHost(
        conversations=records(store, pool, READER),
        owner_id=OWNER,
        own=OwnConversation(here, "main"),
        workspace_root=root,
    )
    reader = read_conversation_tool(host)
    copier = copy_from_conversation_tool(host, HostEnvironment(workspace), AccessScheduler())

    async def read(**args: Any) -> ToolResult:
        return await reader.execute(reader.input_model.model_validate(args), tool_runtime())

    async def copy(**args: Any) -> ToolResult:
        return await copier.execute(copier.input_model.model_validate(args), tool_runtime())

    rows_before, files_before = await dump(pool), tree(root)

    listing = await read()
    found = await read(find="GOLD PRICE")
    record = await read(conversation_id=earlier, path="transcript.md")
    directory = await read(conversation_id=earlier, path="files/artifacts")
    copied = await copy(
        conversation_id=earlier, source="files/artifacts/case.json", path="previous/case.json"
    )
    refused = await copy(conversation_id=theirs, source="files/artifacts/case.json", path="stolen")
    peeked = await read(conversation_id=theirs, path="transcript.md")

    assert earlier in listing.text_content and theirs not in listing.text_content
    assert earlier in found.text_content and "transcript.md:" in found.text_content
    assert (
        "what is the gold price" in record.text_content and "(not finished)" in record.text_content
    )
    assert directory.text_content == f"case.json | file | {len(case)} bytes"
    assert not copied.is_error, copied.text_content
    assert (workspace / "previous" / "case.json").read_bytes() == case
    assert refused.is_error and peeked.is_error
    assert not (workspace / "stolen").exists()
    # Reading and copying left every row and every file of the other conversation as they were.
    assert await dump(pool) == rows_before
    assert tree(root) == files_before


async def test_a_session_directory_of_the_other_owner_on_the_same_shard_is_not_reached(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    mine = await conversation(store, OWNER, title="Mine")
    theirs = await conversation(store, OTHER, title="Theirs")
    await save(pool, root, scratch, OTHER, theirs, {"secret.txt": b"s"})
    assert owner_tag(OTHER) != owner_tag(OWNER) and owner_shard(OTHER) == owner_shard(OWNER)
    host = ConversationsHost(
        conversations=records(store, pool, READER),
        owner_id=OWNER,
        own=OwnConversation(mine, "main"),
        workspace_root=root,
    )
    copier = copy_from_conversation_tool(host, HostEnvironment(workspace), AccessScheduler())

    result = await copier.execute(
        copier.input_model.model_validate(
            {"conversation_id": theirs, "source": "files", "path": "got"}
        ),
        tool_runtime(),
    )

    assert result.is_error and not any(workspace.iterdir())


async def give(
    pool: Any,
    owner: str,
    conversation_id: str,
    *,
    notes: dict[str, bytes],
    objective: str | None,
    schedule: str | None,
    artifacts: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> None:
    """Rows the Run side writes for a conversation: its notes, goal, Schedule Fire and results."""
    async with pool.acquire() as conn:
        for path, content in notes.items():
            await conn.execute(
                "INSERT INTO dlightrag_answer_session_notes (owner_id, session_id, relative_path,"
                " size_bytes, content_digest, content, revision, written_by_run_id, updated_at)"
                " VALUES ($1, $2::uuid, $3, $4, $5, $6, 1, $7::uuid, now())",
                owner,
                uuid.UUID(conversation_id),
                path,
                len(content),
                "0" * 64,
                content,
                uuid.uuid4(),
            )
        if objective is not None:
            await conn.execute(
                "INSERT INTO dlightrag_answer_goals (owner_id, session_id, goal_id, revision,"
                " objective, phase, max_rounds, rounds_started)"
                " VALUES ($1, $2::uuid, $3, 1, $4, 'active', 5, 2)",
                owner,
                uuid.UUID(conversation_id),
                f"goal-{uuid.uuid4()}",
                objective,
            )
        if schedule is not None:
            schedule_id = uuid.uuid4()
            await conn.execute(
                "INSERT INTO dlightrag_schedules (owner_id, schedule_id, name, prompt,"
                " workspaces, target, zone, cron, daily_ceiling, state, next_fire_at,"
                " principal_user_id, principal_auth_mode, principal_stamped_at)"
                " VALUES ($1, $2, $3, 'p', ARRAY['alpha'], 'new_conversation',"
                " 'Europe/Paris', '0 9 * * 1', 5, 'active', now(), 'u', 'jwt', now())",
                owner,
                schedule_id,
                schedule,
            )
            await conn.execute(
                "INSERT INTO dlightrag_schedule_fires (owner_id, schedule_id, fire_id, slot,"
                " state, conversation_id, claimed_at)"
                " VALUES ($1, $2, $3, now(), 'failed', $4::uuid, now())",
                owner,
                schedule_id,
                uuid.uuid4(),
                conversation_id,
            )
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'succeeded', prepared_input_json = NULL,"
            " finished_at = now(), result_json = $3::jsonb"
            " WHERE owner_id = $1 AND run_id IN (SELECT answer_run_id FROM web_conversation_turns"
            " WHERE principal_id = $1 AND conversation_id = $2::uuid)",
            owner,
            uuid.UUID(conversation_id),
            json.dumps({"answer": "Done.", "artifacts": artifacts, "sources": sources}),
        )


async def test_the_parts_of_a_conversation_are_the_owners_alone_are_read_without_a_change_and_go_with_it(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    here = await conversation(store, OWNER, title="Here")
    earlier = await conversation(store, OWNER, title="Earlier")
    theirs = await conversation(store, OTHER, title="Theirs")
    await turn(store, OWNER, earlier, "research gold")
    await turn(store, OTHER, theirs, "research silver")
    await save(pool, root, scratch, OWNER, earlier, {"a.txt": b"a"})
    await save(pool, root, scratch, OTHER, theirs, {"b.txt": b"b"})
    held = {"notes/plan.md": b"- one\n", "notes/raw.bin": b"\xff\xfe"}
    listed_artifact = {
        "resource_id": "res-1",
        "filename": "report.pdf",
        "media_type": "application/pdf",
        "byte_size": 12,
        "status": "available",
    }
    cited = {
        "id": "s1",
        "title": "Annual report",
        "type": "web",
        "source_uri": "https://example.test/a",
        "workspace": "__web_search__",
        "cited_chunk_ids": ["c1"],
        "chunks": [{"chunk_id": "c1", "content": "text"}],
    }
    await give(
        pool,
        OWNER,
        earlier,
        notes=held,
        objective="Finish the review",
        schedule="Weekly review",
        artifacts=[listed_artifact, {**listed_artifact, "resource_id": "res-2", "status": "gone"}],
        sources=[cited],
    )
    await give(
        pool,
        OTHER,
        theirs,
        notes={"notes/secret.md": b"theirs"},
        objective="Their goal",
        schedule="Their schedule",
        artifacts=[{**listed_artifact, "filename": "theirs.pdf"}],
        sources=[cited],
    )
    directory = PGOwnerConversations(pool=pool)
    found = records(store, pool, READER)
    host = ConversationsHost(
        conversations=found,
        owner_id=OWNER,
        own=OwnConversation(here, "main"),
        workspace_root=root,
    )
    reader = read_conversation_tool(host)
    rows_before, files_before = await dump(pool), tree(root)

    entry = await directory.entry(owner_id=OWNER, conversation_id=earlier, excluding=None)
    notes = await directory.notes(owner_id=OWNER, conversation_id=earlier)
    purpose = await directory.purpose(owner_id=OWNER, conversation_id=earlier)
    reading = await found.read(owner_id=OWNER, conversation_id=earlier, excluding=None)
    assert reading is not None
    parts = await reading.parts()

    assert entry is not None and (entry.notes, entry.purposeful) == (2, True)
    assert [(note.path, note.content) for note in notes] == sorted(held.items())
    assert purpose is not None and purpose.goal is not None and purpose.schedule is not None
    assert (purpose.goal.objective, purpose.goal.rounds_started) == ("Finish the review", 2)
    assert (purpose.schedule.name, purpose.schedule.cron) == ("Weekly review", "0 9 * * 1")
    assert {part.path: part.size for part in parts} == {
        f"{PUBLISHED}/turn-1/report.pdf": 12,
        "sources.md": next(part.size for part in parts if part.path == "sources.md"),
        "goal.md": next(part.size for part in parts if part.path == "goal.md"),
        "notes/plan.md": 6,
        "notes/raw.bin": 2,
    }
    assert await reading.step_turn_numbers() == (1,)
    assert [(step.turn, step.children) for step in await reading.step_turns()] == [(1, 0)]
    step = await reading.step_file(1, None)
    assert step is not None and step.path == "steps/turn-1.md"
    assert (step.text or "").startswith("# Steps of turn 1\n\nRun: succeeded\n")
    assert await found.read(owner_id=OWNER, conversation_id=theirs, excluding=None) is None
    # The Run's own conversation is no other conversation, and is not found as one.
    assert (
        await found.read(
            owner_id=OWNER, conversation_id=earlier, excluding=OwnConversation(earlier, "main")
        )
        is None
    )
    tree_text = await reader.execute(
        reader.input_model.model_validate({"conversation_id": earlier}), tool_runtime()
    )
    sources_text = await reader.execute(
        reader.input_model.model_validate({"conversation_id": earlier, "path": "sources.md"}),
        tool_runtime(),
    )
    assert "published/ | directory | 1 files, 12 bytes" in tree_text.text_content
    assert (
        "- Annual report | https://example.test/a | web | 1 cited passage"
        in sources_text.text_content
    )
    # The other owner's notes, goal, Schedule and files are not reached, whatever the identifier.
    assert await directory.notes(owner_id=OWNER, conversation_id=theirs) == ()
    assert await directory.purpose(owner_id=OWNER, conversation_id=theirs) is None
    peeked = await reader.execute(
        reader.input_model.model_validate({"conversation_id": theirs, "path": "notes"}),
        tool_runtime(),
    )
    assert peeked.is_error and peeked.text_content.startswith("No conversation of yours")
    # Reading it all changed no row and no file.
    assert await dump(pool) == rows_before
    assert tree(root) == files_before

    unread = await found.read(owner_id=OWNER, conversation_id=earlier, excluding=None)
    assert unread is not None
    async with pool.acquire() as conn:
        await conn.execute("UPDATE dlightrag_session_work_heads SET active_run_id = NULL")
    await store.delete_conversation(OWNER, earlier)

    assert await found.read(owner_id=OWNER, conversation_id=earlier, excluding=None) is None
    # A reading opened before the conversation went, that had read nothing yet, finds it gone.
    with pytest.raises(ConversationGone):
        await unread.parts()
    assert await directory.notes(owner_id=OWNER, conversation_id=earlier) == ()
    assert await directory.purpose(owner_id=OWNER, conversation_id=earlier) is None


async def test_a_published_file_is_copied_as_the_bytes_the_owner_downloads(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    """The real reader of a Published Artifact, over the real run store and its blobs."""
    from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
    from dlightrag.application.answer.service.artifacts import AnswerArtifacts
    from dlightrag.engine.agent.run.published_artifacts import artifact_resource_id
    from dlightrag.engine.runtime.records import PendingPublication

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    here = await conversation(store, OWNER, title="Here")
    earlier = await conversation(store, OWNER, title="Earlier")
    await turn(store, OWNER, earlier, "make the report")
    runs = PGRunStore(pool=pool)
    claimed = await runs.claim_next(worker_id="worker-1")
    assert claimed is not None
    content = bytes(range(256)) * 41
    resource_id = artifact_resource_id("report.pdf")
    await runs.finish_success(
        owner_id=OWNER,
        run_id=claimed.run.run_id,
        worker_id=str(claimed.run.lease_owner),
        fencing_epoch=int(claimed.run.fencing_epoch),
        result={
            "answer": "Done.",
            "artifacts": [
                {
                    "resource_id": resource_id,
                    "filename": "report.pdf",
                    "media_type": "application/pdf",
                    "byte_size": len(content),
                    "status": "available",
                }
            ],
            "sources": [],
        },
        publications=[
            PendingPublication(
                resource_id=resource_id,
                reference_kind="published_artifact",
                filename="report.pdf",
                mime_type="application/pdf",
                content=content,
            )
        ],
    )
    found = OwnerConversationRecords(
        directory=PGOwnerConversations(pool=pool),
        store=store,
        artifacts=AnswerArtifacts(store=runs, blob_store=PGRunBlobStore(pool=pool)),
        activity=AnswerObservation(store=runs, child_roster_cursor_secret=b"published-bytes-test"),
        reader=lambda: READER,
    )
    host = ConversationsHost(
        conversations=found,
        owner_id=OWNER,
        own=OwnConversation(here, "main"),
        workspace_root=tmp_path / "volume",
    )
    reader = read_conversation_tool(host)
    copier = copy_from_conversation_tool(host, HostEnvironment(workspace), AccessScheduler())

    listed = await reader.execute(
        reader.input_model.model_validate(
            {"conversation_id": earlier, "path": f"{PUBLISHED}/turn-1"}
        ),
        tool_runtime(),
    )
    copied = await copier.execute(
        copier.input_model.model_validate(
            {
                "conversation_id": earlier,
                "source": f"{PUBLISHED}/turn-1/report.pdf",
                "path": "got/report.pdf",
            }
        ),
        tool_runtime(),
    )

    assert listed.text_content == f"report.pdf | file | {len(content)} bytes"
    assert not copied.is_error, copied.text_content
    assert (workspace / "got" / "report.pdf").read_bytes() == content
    # Another owner holds none of it: the same Run id is unknown to them.
    assert (
        await AnswerArtifacts(store=runs, blob_store=PGRunBlobStore(pool=pool)).read(
            owner_id=OTHER, run_id=claimed.run.run_id, resource_id=resource_id
        )
        is None
    )


async def test_two_owners_who_hold_one_session_id_are_each_read_inside_their_own(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    """Session ids are unique per owner, not across them: nothing an owner reads may cross."""
    root, scratch = tmp_path / "volume", tmp_path / "scratch"
    mine = await conversation(store, OWNER, title="Mine")
    theirs = await conversation(store, OTHER, title="Theirs")
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE web_conversations SET agent_session_id = $1::uuid WHERE principal_id = $2",
            uuid.UUID(mine),
            OTHER,
        )
    await turn(store, OWNER, mine, "my question")
    await save(pool, root, scratch, OWNER, mine, {"mine.txt": b"mine"})
    await save(pool, root, scratch, OTHER, mine, {"theirs.txt": b"theirs-secret"})
    await give(
        pool,
        OWNER,
        mine,
        notes={"notes/mine.md": b"my note"},
        objective="My objective",
        schedule=None,
        artifacts=[],
        sources=[],
    )
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_answer_goals (owner_id, session_id, goal_id, revision,"
            " objective, phase, max_rounds, rounds_started)"
            " VALUES ($1, $2::uuid, 'theirs', 1, 'Their objective', 'active', 5, 2)",
            OTHER,
            uuid.UUID(mine),
        )
        await conn.execute(
            "INSERT INTO dlightrag_answer_session_notes (owner_id, session_id, relative_path,"
            " size_bytes, content_digest, content, revision, written_by_run_id, updated_at)"
            " VALUES ($1, $2::uuid, 'notes/theirs.md', 11, $3, $4, 1, $5::uuid, now())",
            OTHER,
            uuid.UUID(mine),
            "0" * 64,
            b"their note!",
            uuid.uuid4(),
        )
    directory = PGOwnerConversations(pool=pool)

    head = await directory.head(owner_id=OWNER, conversation_id=mine)
    entry = await directory.entry(owner_id=OWNER, conversation_id=mine, excluding=None)
    notes = await directory.notes(owner_id=OWNER, conversation_id=mine)
    purpose = await directory.purpose(owner_id=OWNER, conversation_id=mine)

    assert head is not None and [file.path for file in head.files] == ["mine.txt"]
    assert entry is not None and (entry.files, entry.notes) == (1, 1)
    assert [note.path for note in notes] == ["notes/mine.md"]
    assert purpose is not None and purpose.goal is not None
    assert purpose.goal.objective == "My objective"
    # The other owner's conversation is theirs, whatever Session id it holds.
    assert await directory.entry(owner_id=OWNER, conversation_id=theirs, excluding=None) is None
    theirs_head = await directory.head(owner_id=OTHER, conversation_id=theirs)
    assert theirs_head is not None and [file.path for file in theirs_head.files] == ["theirs.txt"]
