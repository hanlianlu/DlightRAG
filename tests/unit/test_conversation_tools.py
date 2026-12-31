# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Reading another conversation of the owner's and copying a part of it over (ADR 0019).

The port is a fake that holds what the PostgreSQL adapter would answer for each owner; the saved
workspaces are real trees on disk, staged as a Run stages them, so the copy is held against the bytes
a head really carries.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from dlightrag.agent_modules.conversations.module import (
    CONVERSATIONS_PIN,
    MESSAGE_LIMITS_PIN,
    ConversationsModule,
)
from dlightrag.agent_modules.conversations.records import (
    ArtifactReference,
    ConversationEntry,
    ConversationHead,
    ConversationNote,
    ConversationPart,
    ConversationPosition,
    ConversationPurpose,
    HeadFile,
    OwnConversation,
    StepTurn,
)
from dlightrag.agent_modules.conversations.tools import (
    COPY_FROM_CONVERSATION,
    READ_CONVERSATION,
    ConversationsHost,
    copy_from_conversation_tool,
    read_conversation_tool,
)
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agentspace import (
    session_heads_root,
    stage_session_head,
)
from dlightrag.engine.agent.run.contract import Accepted, Door
from dlightrag.engine.agent.tools.contracts import ToolResult
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError
from tests.support.host_sandbox import HostEnvironment
from tests.support.modules import PLAN, run_services
from tests.support.tool_helpers import tool_runtime

OWNER = "owner-alpha"
OTHER = "owner-beta"
BASE = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
OWN = OwnConversation(session_id=str(uuid.uuid4()), lane_id="main")


@dataclass
class Held:
    entry: ConversationEntry
    session_id: str
    head: ConversationHead | None = None
    transcript: str | None = None
    lane_id: str = "main"
    parts: tuple[ConversationPart, ...] = ()
    notes: tuple[ConversationNote, ...] = ()
    purpose: ConversationPurpose | None = None
    steps: dict[int, tuple[ConversationPart, ...]] = field(default_factory=dict)


class FakeReading:
    """One conversation as one call reads it: what its history holds, counted once it is asked."""

    def __init__(self, fake: FakeConversations, held: Held) -> None:
        self._fake = fake
        self._held = held

    @property
    def entry(self) -> ConversationEntry:
        return self._held.entry

    async def transcript(self) -> str:
        return (
            await self._fake.transcript(
                owner_id=self._owner(), conversation_id=self._held.entry.conversation_id
            )
        ) or ""

    def _owner(self) -> str:
        return next(owner for owner, held in self._fake.held.items() if self._held in held)

    async def parts(self) -> tuple[ConversationPart, ...]:
        return tuple(sorted(self._held.parts, key=lambda part: part.path))

    async def step_turn_numbers(self) -> tuple[int, ...]:
        return tuple(sorted(self._held.steps))

    async def step_turns(self) -> tuple[StepTurn, ...]:
        return tuple(
            StepTurn(
                turn,
                sum(1 for part in files if part.path.startswith(f"steps/turn-{turn}/")),
            )
            for turn, files in sorted(self._held.steps.items())
        )

    async def step_file(self, turn: int, child: int | None) -> ConversationPart | None:
        self._fake.steps_laid_out.append((turn, child))
        path = f"steps/turn-{turn}.md" if child is None else f"steps/turn-{turn}/child-{child}.md"
        return next((part for part in self._held.steps.get(turn, ()) if part.path == path), None)


@dataclass
class FakeConversations:
    """What the adapter answers, by owner: nothing of another owner's is ever returned."""

    held: dict[str, list[Held]] = field(default_factory=dict)
    transcripts_read: list[str] = field(default_factory=list)
    artifacts: dict[tuple[str, str, str], bytes] = field(default_factory=dict)
    """The bytes of a Published Artifact by owner, Run and resource."""
    steps_laid_out: list[tuple[int, int | None]] = field(default_factory=list)
    """The step files rendered, by turn and Child, one entry for each time."""
    readings_opened: list[str] = field(default_factory=list)
    """The conversations a tool call opened to read, one entry for each call."""

    def _of(self, owner_id: str) -> list[Held]:
        return self.held.get(owner_id, [])

    async def conversations(
        self,
        *,
        owner_id: str,
        excluding: OwnConversation | None,
        after: ConversationPosition | None,
        limit: int,
    ) -> tuple[ConversationEntry, ...]:
        found = sorted(
            (
                held.entry
                for held in self._of(owner_id)
                if (held.session_id, held.lane_id)
                != ((excluding.session_id, excluding.lane_id) if excluding else None)
            ),
            key=lambda entry: (entry.updated_at, entry.conversation_id),
            reverse=True,
        )
        if after is not None:
            found = [
                entry
                for entry in found
                if (entry.updated_at, entry.conversation_id)
                < (after.updated_at, after.conversation_id)
            ]
        return tuple(found[:limit])

    async def entry(
        self, *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> ConversationEntry | None:
        held = self._held(owner_id, conversation_id)
        if held is None or not (held.entry.turns or held.entry.files):
            # A conversation with no turn and no file holds nothing to read, as the adapter says.
            return None
        if excluding is not None and (held.session_id, held.lane_id) == (
            excluding.session_id,
            excluding.lane_id,
        ):
            return None
        return held.entry

    async def head(self, *, owner_id: str, conversation_id: str) -> ConversationHead | None:
        held = self._held(owner_id, conversation_id)
        return held.head if held else None

    async def transcript(self, *, owner_id: str, conversation_id: str) -> str | None:
        self.transcripts_read.append(conversation_id)
        held = self._held(owner_id, conversation_id)
        return held.transcript if held else None

    def _held(self, owner_id: str, conversation_id: str) -> Held | None:
        return next(
            (held for held in self._of(owner_id) if held.entry.conversation_id == conversation_id),
            None,
        )

    async def notes(self, *, owner_id: str, conversation_id: str) -> tuple[ConversationNote, ...]:
        held = self._held(owner_id, conversation_id)
        return held.notes if held else ()

    async def purpose(self, *, owner_id: str, conversation_id: str) -> ConversationPurpose | None:
        held = self._held(owner_id, conversation_id)
        return held.purpose if held else None

    async def read(
        self, *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> FakeReading | None:
        entry = await self.entry(
            owner_id=owner_id, conversation_id=conversation_id, excluding=excluding
        )
        held = self._held(owner_id, conversation_id)
        if entry is None or held is None:
            return None
        self.readings_opened.append(conversation_id)
        return FakeReading(self, held)

    async def artifact_bytes(self, *, owner_id: str, artifact: ArtifactReference) -> bytes | None:
        return self.artifacts.get((owner_id, artifact.run_id, artifact.resource_id))


def saved(
    root: Path, owner: str, session_id: str, files: dict[str, bytes], *, scratch: Path
) -> ConversationHead:
    """The tree a Run committed as a head, staged by the code that stages one."""
    workspace = scratch / uuid.uuid4().hex
    for relative, data in files.items():
        (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
        (workspace / relative).write_bytes(data)
    run_id = str(uuid.uuid4())
    staged = stage_session_head(
        workspace=workspace, heads_root=session_heads_root(root, owner, session_id), run_id=run_id
    )
    return ConversationHead(
        conversation_id="",
        session_id=session_id,
        head_run_id=run_id,
        saved_at=BASE,
        files=tuple(
            HeadFile(file.relative_path, file.size_bytes, file.content_digest)
            for file in staged.files
        ),
    )


def conversation(
    owner: str,
    *,
    title: str | None,
    age: int,
    transcript: str | None = None,
    files: dict[str, bytes] | None = None,
    root: Path,
    scratch: Path,
    fake: FakeConversations,
    lane: str = "main",
    session_id: str | None = None,
    parts: tuple[ConversationPart, ...] = (),
    notes: tuple[ConversationNote, ...] = (),
    purpose: ConversationPurpose | None = None,
    steps: dict[int, tuple[ConversationPart, ...]] | None = None,
) -> str:
    conversation_id = str(uuid.uuid4())
    session = session_id or str(uuid.uuid4())
    head = saved(root, owner, session, files, scratch=scratch) if files else None
    if head is not None:
        head = ConversationHead(
            conversation_id, head.session_id, head.head_run_id, head.saved_at, head.files
        )
    fake.held.setdefault(owner, []).append(
        Held(
            entry=ConversationEntry(
                conversation_id=conversation_id,
                title=title,
                updated_at=BASE + timedelta(days=age),
                turns=max(1, transcript.count("## Turn")) if transcript else 0,
                files=len(head.files) if head else 0,
                file_bytes=sum(file.size for file in head.files) if head else 0,
                files_saved_at=BASE if head else None,
                notes=len(notes),
                purposeful=purpose is not None,
            ),
            session_id=session,
            head=head,
            transcript=transcript,
            lane_id=lane,
            parts=parts,
            notes=notes,
            purpose=purpose,
            steps=steps or {},
        )
    )
    return conversation_id


@pytest.fixture
def world(tmp_path: Path) -> SimpleWorld:
    root = tmp_path / "volume"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return SimpleWorld(root, workspace, tmp_path / "scratch", FakeConversations())


@dataclass
class SimpleWorld:
    root: Path
    workspace: Path
    scratch: Path
    fake: FakeConversations

    def host(self, owner: str = OWNER) -> ConversationsHost:
        return ConversationsHost(
            conversations=self.fake, owner_id=owner, own=OWN, workspace_root=self.root
        )

    def add(self, owner: str = OWNER, **kwargs: Any) -> str:
        return conversation(owner, root=self.root, scratch=self.scratch, fake=self.fake, **kwargs)

    async def read(self, owner: str = OWNER, **args: Any) -> ToolResult:
        tool = read_conversation_tool(self.host(owner))
        return await tool.execute(
            tool.input_model.model_validate(args), tool_runtime(tool_name=READ_CONVERSATION)
        )

    async def copy(
        self, owner: str = OWNER, environment: HostEnvironment | None = None, **args: Any
    ) -> ToolResult:
        tool = copy_from_conversation_tool(
            self.host(owner), environment or HostEnvironment(self.workspace), AccessScheduler()
        )
        return await tool.execute(
            tool.input_model.model_validate(args),
            tool_runtime(tool_name=COPY_FROM_CONVERSATION),
        )


def tree_of(root: Path) -> dict[str, tuple[bytes, int, int]]:
    """Every file under ``root`` with its bytes, inode and modification time, links included."""
    found: dict[str, tuple[bytes, int, int]] = {}
    for current, _directories, names in os.walk(root):
        for name in names:
            path = Path(current) / name
            info = path.lstat()
            found[str(path.relative_to(root))] = (path.read_bytes(), info.st_ino, info.st_mtime_ns)
    return found


def workspace_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


# ------------------------------------------------------------------------------------------ listing


async def test_the_list_is_the_owners_other_conversations_newest_first(world: SimpleWorld) -> None:
    older = world.add(title="Older", age=1, transcript="## Turn 1\n")
    newer = world.add(title="Newer | with a bar", age=2, files={"a.txt": b"a"})
    own = world.add(title="This one", age=3, transcript="## Turn 1\n", session_id=OWN.session_id)
    empty_elsewhere = world.add(OTHER, title="Theirs", age=4, transcript="## Turn 1\n")

    result = await world.read()

    assert not result.is_error
    lines = result.text_content.splitlines()
    assert [line.split(" | ")[0] for line in lines] == [newer, older]
    assert "Newer / with a bar" in lines[0]
    assert "files/ (1 files, 1 bytes" in lines[0] and "transcript.md" not in lines[0]
    assert "transcript.md (1 turn)" in lines[1]
    assert own not in result.text_content and empty_elsewhere not in result.text_content


async def test_the_list_pages_by_a_cursor_and_filters_by_a_folded_title(world: SimpleWorld) -> None:
    ids = [
        world.add(title=f"Report {number}", age=number, transcript="## Turn 1\n")
        for number in range(1, 6)
    ]
    world.add(title="ＡＢＣ quarterly", age=9, transcript="## Turn 1\n")

    first = await world.read(limit=2)
    cursor = first.text_content.splitlines()[-1].split("cursor=")[1].split(")")[0].strip("'")
    second = await world.read(limit=2, cursor=cursor)

    seen = [
        line.split(" | ")[0]
        for line in [*first.text_content.splitlines(), *second.text_content.splitlines()]
        if " | " in line
    ]
    assert seen[0] != seen[2] and len(set(seen)) == 4
    assert set(seen) <= {*ids, *(entry.entry.conversation_id for entry in world.fake.held[OWNER])}
    titled = await world.read(title="abc")
    assert "ＡＢＣ quarterly" in titled.text_content and "Report" not in titled.text_content
    nothing = await world.read(title="no such title")
    assert nothing.text_content == "No other conversation of yours matches."


async def test_nothing_to_list_is_said_plainly(world: SimpleWorld) -> None:
    assert (await world.read()).text_content.startswith("You have no other conversation")


async def test_a_bad_cursor_is_refused_without_guessing(world: SimpleWorld) -> None:
    result = await world.read(cursor="not-a-cursor")
    assert result.is_error and "cursor is not one read_conversation printed" in result.text_content
    forged = base64.urlsafe_b64encode(json.dumps({"k": "dir", "o": 3}).encode()).decode()
    assert (await world.read(cursor=forged)).is_error


# --------------------------------------------------------------------------------------------- tree


async def test_a_conversation_shows_its_parts_and_files_by_directory(world: SimpleWorld) -> None:
    transcript = "# T\n\n## Turn 1 - x\n\nUser:\nhi\n\nAnswer:\nhello\n"
    found = world.add(
        title="Case",
        age=1,
        transcript=transcript,
        files={"previous/case.json": b"{}", "previous/x/y.txt": b"y", "top.txt": b"top"},
    )

    parts = await world.read(conversation_id=found)
    root = await world.read(conversation_id=found, path="files")
    inner = await world.read(conversation_id=found, path="files/previous/")

    assert "transcript.md | text | 1 turns" in parts.text_content
    assert "files/ | directory | 3 files, 6 bytes" in parts.text_content
    assert root.text_content.splitlines() == [
        "previous/ | directory | 2 files",
        "top.txt | file | 3 bytes",
    ]
    assert inner.text_content.splitlines() == [
        "case.json | file | 2 bytes",
        "x/ | directory | 1 files",
    ]
    for path in ("files/missing", "../x", "/files", "other"):
        assert (await world.read(conversation_id=found, path=path)).is_error
    file = await world.read(conversation_id=found, path="files/top.txt")
    assert not file.is_error and file.text_content == "top"
    cursor_on_file = await world.read(conversation_id=found, path="files/top.txt", cursor="x")
    assert cursor_on_file.is_error


async def test_a_workspace_text_file_reads_by_line_and_find_while_binary_and_oversized_direct_to_copy(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.agent_modules.conversations import tools as module_under_test

    found = world.add(
        title="Case",
        age=1,
        files={
            "artifacts/notes.txt": b"alpha\nbeta\ngamma\ndelta\n",
            "artifacts/raw.bin": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
            "artifacts/bad.dat": b"\xff\xfe\x00\xd8",
            "artifacts/big.txt": b"x" * 128,
        },
    )

    paged = await world.read(
        conversation_id=found, path="files/artifacts/notes.txt", offset=2, limit=2
    )
    hits = await world.read(conversation_id=found, path="files/artifacts/notes.txt", find="gam")
    binary = await world.read(conversation_id=found, path="files/artifacts/raw.bin")
    bad_utf = await world.read(conversation_id=found, path="files/artifacts/bad.dat")
    monkeypatch.setattr(module_under_test, "MAX_READ_FILE_BYTES", 64)
    oversized = await world.read(conversation_id=found, path="files/artifacts/big.txt")

    assert not paged.is_error and paged.text_content.splitlines()[:2] == ["beta", "gamma"]
    assert not hits.is_error and hits.text_content == "3:gamma"
    assert binary.is_error and "is not text: copy_from_conversation" in binary.text_content
    assert bad_utf.is_error and "is not text: copy_from_conversation" in bad_utf.text_content
    assert oversized.is_error and "too large to read directly" in oversized.text_content


async def test_the_listing_of_a_directory_pages_and_refuses_a_cursor_of_another_listing(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Many", age=1, files={f"d/{n:02d}.txt": b"x" for n in range(5)})

    first = await world.read(conversation_id=found, path="files/d", limit=2)
    cursor = first.text_content.splitlines()[-1].split("cursor=")[1].split(")")[0].strip("'")
    second = await world.read(conversation_id=found, path="files/d", limit=2, cursor=cursor)
    elsewhere = await world.read(conversation_id=found, path="files", cursor=cursor)

    assert first.text_content.splitlines()[:2] == [
        "00.txt | file | 1 bytes",
        "01.txt | file | 1 bytes",
    ]
    assert second.text_content.splitlines()[:2] == [
        "02.txt | file | 1 bytes",
        "03.txt | file | 1 bytes",
    ]
    assert elsewhere.is_error


async def test_the_transcript_reads_by_line_with_a_stable_continuation_and_finds_literals(
    world: SimpleWorld,
) -> None:
    lines = [f"line {number}" for number in range(1, 8)]
    found = world.add(title="T", age=1, transcript="\n".join(lines) + "\n")

    page = await world.read(conversation_id=found, path="transcript.md", offset=2, limit=3)
    rest = await world.read(conversation_id=found, path="transcript.md", offset=5)
    past = await world.read(conversation_id=found, path="transcript.md", offset=99)
    hits = await world.read(conversation_id=found, path="transcript.md", find="LINE ６")

    assert page.text_content.splitlines()[:3] == ["line 2", "line 3", "line 4"]
    assert "offset=5" in page.text_content
    assert rest.text_content.splitlines() == ["line 5", "line 6", "line 7"]
    assert past.is_error and "7 lines" in past.text_content
    assert hits.text_content == "6:line 6"
    assert (
        await world.read(conversation_id=found, path="transcript.md", find="zzz")
    ).text_content.startswith("No line")


async def test_an_unfound_conversation_is_one_answer_whatever_the_reason(
    world: SimpleWorld,
) -> None:
    theirs = world.add(OTHER, title="Theirs", age=1, transcript="x\n", files={"a": b"a"})
    nothing = world.add(title="Empty", age=2, transcript=None)
    world.fake.held[OWNER][-1].entry = ConversationEntry(nothing, "Empty", BASE, 0, 0, 0, None)
    answers = {
        (await world.read(conversation_id=target)).text_content
        for target in (theirs, nothing, str(uuid.uuid4()))
    }
    assert len(answers) == 1 and answers.pop().startswith("No conversation of yours")
    forged = await world.read(conversation_id=theirs, path="files")
    assert forged.is_error and forged.text_content.startswith("No conversation of yours")


async def test_a_search_finds_a_literal_in_the_records_with_line_numbers_and_a_bound(
    world: SimpleWorld,
) -> None:
    with_hit = world.add(
        title="Gold", age=2, transcript="# G\n\nUser:\nthe gold price\n\nAnswer:\nGOLD rose.\n"
    )
    world.add(title="Silver", age=1, transcript="# S\n\nonly silver\n")
    world.add(OTHER, title="Theirs", age=3, transcript="gold gold gold\n")

    found = await world.read(find="gold")

    assert with_hit in found.text_content and "Silver" not in found.text_content
    assert "transcript.md:4:the gold price" in found.text_content
    assert "transcript.md:7:GOLD rose." in found.text_content
    assert "Theirs" not in found.text_content
    assert (await world.read(find="platinum")).text_content.startswith("No other conversation")


async def test_a_search_reads_a_bounded_number_of_records_and_says_where_it_stopped(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.agent_modules.conversations import tools

    monkeypatch.setattr(tools, "SEARCH_SCAN_LIMIT", 3)
    for number in range(8):
        world.add(title=f"C{number}", age=number, transcript=f"# C{number}\n\nneedle {number}\n")

    page = await world.read(find="needle", limit=50)

    assert len(world.fake.transcripts_read) == 3
    assert "More: read_conversation(cursor=" in page.text_content
    cursor = page.text_content.splitlines()[-1].split("cursor=")[1].split(",")[0].strip("'")
    second = await world.read(find="needle", cursor=cursor, limit=50)
    assert len(world.fake.transcripts_read) == 6
    seen = [
        line.split(" | ")[0]
        for line in (page.text_content + second.text_content).splitlines()
        if " | " in line
    ]
    assert len(seen) == len(set(seen)) == 6


# ----------------------------------------------------------------------------------------- copying


async def test_a_file_copies_over_byte_for_byte_and_the_source_is_untouched(
    world: SimpleWorld,
) -> None:
    data = bytes(range(256)) * 40
    found = world.add(title="Case", age=1, files={"artifacts/case.json": data, "other.txt": b"o"})
    before = tree_of(world.root)

    result = await world.copy(
        conversation_id=found, source="files/artifacts/case.json", path="previous/case.json"
    )

    assert not result.is_error, result.text_content
    assert (world.workspace / "previous" / "case.json").read_bytes() == data
    assert workspace_files(world.workspace) == {"previous/case.json": data}
    # Neither bytes, inodes nor times of the saved tree moved: the source was only read.
    assert tree_of(world.root) == before
    effects = result.effects.workspace_inventory
    assert effects is not None and [fact.relative_path for fact in effects.upserts] == [
        "previous/case.json"
    ]


async def test_a_directory_copies_recursively_under_the_path(world: SimpleWorld) -> None:
    found = world.add(
        title="Case",
        age=1,
        files={"d/a.txt": b"a", "d/sub/b.txt": b"bb", "e.txt": b"e"},
    )

    result = await world.copy(conversation_id=found, source="files/d", path="got/here")
    everything = await world.copy(conversation_id=found, source="files", path="all")

    assert not result.is_error and not everything.is_error
    assert workspace_files(world.workspace) == {
        "got/here/a.txt": b"a",
        "got/here/sub/b.txt": b"bb",
        "all/d/a.txt": b"a",
        "all/d/sub/b.txt": b"bb",
        "all/e.txt": b"e",
    }


async def test_the_transcript_copies_as_a_text_file(world: SimpleWorld) -> None:
    found = world.add(title="T", age=1, transcript="# T\n\nUser:\nhéllo\n")

    result = await world.copy(conversation_id=found, source="transcript.md", path="notes-from/t.md")

    assert not result.is_error
    assert (world.workspace / "notes-from" / "t.md").read_text(
        encoding="utf-8"
    ) == "# T\n\nUser:\nhéllo\n"


async def test_an_existing_file_is_refused_unless_overwrite_is_given(world: SimpleWorld) -> None:
    found = world.add(title="Case", age=1, files={"d/a.txt": b"new", "d/b.txt": b"b"})
    (world.workspace / "out").mkdir()
    (world.workspace / "out" / "a.txt").write_bytes(b"mine")

    refused = await world.copy(conversation_id=found, source="files/d", path="out")

    assert refused.is_error and "out/a.txt" in refused.text_content
    assert "overwrite=true" in refused.text_content
    assert workspace_files(world.workspace) == {"out/a.txt": b"mine"}

    replaced = await world.copy(conversation_id=found, source="files/d", path="out", overwrite=True)

    assert not replaced.is_error
    assert workspace_files(world.workspace) == {"out/a.txt": b"new", "out/b.txt": b"b"}
    # POSIX cp semantics: copying a single file to an existing directory (even without a trailing '/')
    # lands inside that directory under its own filename, while still refusing to overwrite an existing
    # file unless overwrite=true or to overwrite a directory sitting at the final file path.
    (world.workspace / "dir").mkdir()
    into_existing = await world.copy(conversation_id=found, source="files/d/a.txt", path="dir")
    assert not into_existing.is_error and "dir/a.txt" in into_existing.text_content
    assert (world.workspace / "dir" / "a.txt").read_bytes() == b"new"
    duplicate = await world.copy(conversation_id=found, source="files/d/a.txt", path="dir")
    assert duplicate.is_error and "dir/a.txt" in duplicate.text_content
    (world.workspace / "dir" / "sub").mkdir()
    (world.workspace / "dir" / "sub" / "a.txt").mkdir()
    in_the_way = await world.copy(
        conversation_id=found, source="files/d/a.txt", path="dir/sub", overwrite=True
    )
    assert in_the_way.is_error and "directory" in in_the_way.text_content
    dir_in_dir_copy = await world.copy(
        conversation_id=found, source="files/d", path="dir/sub", overwrite=True
    )
    assert dir_in_dir_copy.is_error and "directory" in dir_in_dir_copy.text_content


async def test_the_other_owners_conversation_cannot_be_copied_and_nothing_is_written(
    world: SimpleWorld,
) -> None:
    theirs = world.add(OTHER, title="Theirs", age=1, files={"secret.txt": b"s"})

    result = await world.copy(conversation_id=theirs, source="files/secret.txt", path="got.txt")

    assert result.is_error and result.text_content.startswith("No conversation of yours")
    assert workspace_files(world.workspace) == {}


@pytest.mark.parametrize(
    "source",
    [
        "files/../x",
        "../files/a.txt",
        "/files/a.txt",
        "files/missing.txt",
        "other",
        ".blobs",
        "files/.blobs",
    ],
)
async def test_a_source_outside_the_conversations_tree_is_not_copied(
    world: SimpleWorld, source: str
) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"a"})

    result = await world.copy(conversation_id=found, source=source, path="got")

    assert result.is_error
    assert workspace_files(world.workspace) == {}


@pytest.mark.parametrize(
    "path", ["../x", "/abs", "a/../../x", "skills/x.txt", "Skills/../skills/y"]
)
async def test_a_destination_outside_the_workspace_or_in_skills_is_refused(
    world: SimpleWorld, path: str
) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"a"})

    result = await world.copy(conversation_id=found, source="files/a.txt", path=path)

    assert result.is_error
    assert workspace_files(world.workspace) == {}


async def test_a_link_in_the_saved_tree_is_not_followed(world: SimpleWorld, tmp_path: Path) -> None:
    found = world.add(title="Case", age=1, files={"d/a.txt": b"a", "d/b.txt": b"b"})
    held = world.fake.held[OWNER][-1].head
    assert held is not None
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"a")  # the same bytes, so only the link can be what refuses
    tree = world.root.rglob("a.txt")
    target = next(tree)
    target.unlink()
    target.symlink_to(outside)

    result = await world.copy(conversation_id=found, source="files/d", path="got")

    assert result.is_error
    assert workspace_files(world.workspace) == {}
    assert not (world.workspace / "got").exists()


async def test_a_directory_swapped_for_a_link_is_not_walked(
    world: SimpleWorld, tmp_path: Path
) -> None:
    found = world.add(title="Case", age=1, files={"d/a.txt": b"a"})
    elsewhere = tmp_path / "elsewhere"
    (elsewhere).mkdir()
    (elsewhere / "a.txt").write_bytes(b"a")
    directory = next(world.root.rglob("d"))
    for child in directory.iterdir():
        child.unlink()
    directory.rmdir()
    directory.symlink_to(elsewhere)

    result = await world.copy(conversation_id=found, source="files/d/a.txt", path="got.txt")

    assert result.is_error and not (world.workspace / "got.txt").exists()


async def test_bytes_that_are_not_what_the_manifest_names_are_not_copied(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"original"})
    next(world.root.rglob("a.txt")).write_bytes(
        b"tampered"
    )  # same size, other bytes: a copy of the blob

    result = await world.copy(conversation_id=found, source="files/a.txt", path="got.txt")

    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_a_source_that_goes_while_it_is_copied_leaves_no_part_of_it(
    world: SimpleWorld,
) -> None:
    found = world.add(
        title="Case", age=1, files={"d/a.txt": b"a" * 10, "d/b.txt": b"b" * 10, "d/z/c.txt": b"c"}
    )
    # The listing names three files; the last one read is gone, as a reset's removal leaves it.
    gone = sorted(world.root.rglob("c.txt"))[0]
    gone.unlink()

    result = await world.copy(conversation_id=found, source="files/d", path="out/deep")

    assert result.is_error and "changed while they were copied" in result.text_content
    assert not (world.workspace / "out").exists()
    assert list(world.workspace.iterdir()) == []


async def test_a_copy_that_does_not_fit_is_refused_whole(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.environment import agentspace

    found = world.add(title="Case", age=1, files={"d/a.txt": b"a" * 60, "d/b.txt": b"b" * 60})
    monkeypatch.setattr(agentspace, "WORKSPACE_MAX_BYTES", 100)
    (world.workspace / "mine.txt").write_bytes(b"m" * 10)
    environment = HostEnvironment(world.workspace)

    result = await world.copy(
        environment=environment, conversation_id=found, source="files/d", path="out"
    )

    assert (
        result.is_error
        and "quota" in result.text_content
        and "Nothing copied" in result.text_content
    )
    assert workspace_files(world.workspace) == {"mine.txt": b"m" * 10}
    assert not (world.workspace / "out").exists()
    monkeypatch.setattr(agentspace, "WORKSPACE_MAX_BYTES", 1000)
    again = await world.copy(
        environment=environment, conversation_id=found, source="files/d", path="out"
    )
    assert not again.is_error


async def test_a_file_an_older_head_carries_from_skills_scratch_or_notes_is_neither_listed_nor_read(
    world: SimpleWorld,
) -> None:
    # A head staged when skills/ was carried names it in its manifest and holds it on disk.
    found = world.add(title="Old", age=1, files={"keep.txt": b"keep"})
    held = world.fake.held[OWNER][-1].head
    assert held is not None
    tree = next(world.root.rglob("keep.txt")).parent
    for relative, data in {
        "skills/card/gate.md": b"| Gate 3 |",
        "notes/n.md": b"n",
        "tmp/t": b"t",
    }.items():
        (tree / relative).parent.mkdir(parents=True, exist_ok=True)
        (tree / relative).write_bytes(data)
    leaked = tuple(
        HeadFile(relative, len(data), hashlib.sha256(data).hexdigest())
        for relative, data in {
            "skills/card/gate.md": b"| Gate 3 |",
            "notes/n.md": b"n",
            "tmp/t": b"t",
        }.items()
    )
    world.fake.held[OWNER][-1].head = ConversationHead(
        held.conversation_id,
        held.session_id,
        held.head_run_id,
        held.saved_at,
        (*held.files, *leaked),
    )

    for source in ("files/skills/card/gate.md", "files/notes/n.md", "files/tmp/t"):
        refused = await world.copy(conversation_id=found, source=source, path="got")
        assert refused.is_error and workspace_files(world.workspace) == {}
    everything = await world.copy(conversation_id=found, source="files", path="all")
    assert not everything.is_error
    assert workspace_files(world.workspace) == {"all/keep.txt": b"keep"}


async def test_the_head_is_named_by_the_manifest_not_by_the_disk(world: SimpleWorld) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"a"})
    tree = next(world.root.rglob("a.txt")).parent
    (tree / "unlisted.txt").write_bytes(b"u")

    listed = await world.read(conversation_id=found, path="files")
    copied = await world.copy(conversation_id=found, source="files/unlisted.txt", path="u")

    assert "unlisted" not in listed.text_content
    assert copied.is_error and workspace_files(world.workspace) == {}


# ------------------------------------------------------------------------------------------ module


async def test_the_module_offers_the_tools_to_a_run_and_refuses_a_run_without_the_pins(
    world: SimpleWorld,
) -> None:
    from tests.support.modules import message_limits

    module = ConversationsModule(
        conversations=world.fake,
        workspace_root=world.root,
        messenger=AsyncMock(),
        inbox=AsyncMock(),
        limits=message_limits,
    )
    door = Door(
        owner_id=OWNER,
        caller=None,
        person_started=True,
        web_search=False,
        model_guidance="",
        egress="allowlist",
    )

    offered = await module.admit(door)
    assert offered.pin is not None and offered.stored[CONVERSATIONS_PIN] is True
    independent = await module.admit(replace(door, independent=True))
    assert independent.pin is None and independent.stored[CONVERSATIONS_PIN] is False
    nothing = await ConversationsModule(conversations=None, workspace_root=None).admit(door)
    assert nothing.pin is None and nothing.stored[CONVERSATIONS_PIN] is False

    run = run_services(environment=HostEnvironment(world.workspace))
    pinned = {
        CONVERSATIONS_PIN: True,
        MESSAGE_LIMITS_PIN: {"chain": 20, "per_hour": 60, "per_conversation": 12},
    }
    assert module.restore(Accepted(plan=PLAN, prepared=pinned), run) is not None
    unoffered = Accepted(plan=PLAN, prepared={CONVERSATIONS_PIN: False})
    assert module.restore(unoffered, run) is None
    with pytest.raises(IncompatibleActiveRunError):
        module.restore(Accepted(plan=PLAN, prepared={}), run)


# ------------------------------------------------------------------------------- the other parts


SOURCES_TEXT = "# Sources\n\n## Turn 1\n\n- A | https://e.test | web | 1 cited passage\n"


def text_part(path: str, text: str) -> ConversationPart:
    return ConversationPart(path, len(text.encode()), text=text)


def published(owner: str, world: SimpleWorld, path: str, data: bytes) -> ConversationPart:
    """A Published Artifact the owner can download: its part, and the bytes the port serves."""
    reference = ArtifactReference(run_id=str(uuid.uuid4()), resource_id=uuid.uuid4().hex)
    world.fake.artifacts[(owner, reference.run_id, reference.resource_id)] = data
    return ConversationPart(path, len(data), artifact=reference)


def with_parts(world: SimpleWorld, owner: str = OWNER) -> tuple[str, dict[str, bytes]]:
    """A conversation that carries every kind of part, and the bytes each should copy as."""
    report = bytes(range(256)) * 20
    parts = (
        published(owner, world, "published/turn-1/report.pdf", report),
        published(owner, world, "published/turn-2/data.csv", b"a,b\n1,2\n"),
        text_part("sources.md", SOURCES_TEXT),
        text_part("goal.md", "# Goal\nObjective: ship\n"),
        text_part("notes/plan.md", "- one\n- two\n- three\n"),
        text_part("notes/sub/idea.md", "idea\n"),
        ConversationPart("notes/raw.bin", 3),
    )
    found = world.add(
        owner,
        title="Rich",
        age=1,
        transcript="## Turn 1\n",
        parts=parts,
        notes=(ConversationNote("notes/plan.md", b""), ConversationNote("notes/raw.bin", b"")),
        purpose=ConversationPurpose(goal=None, schedule=None),
    )
    return found, {
        "published/turn-1/report.pdf": report,
        "published/turn-2/data.csv": b"a,b\n1,2\n",
    }


async def test_a_conversation_lists_what_its_owner_sees_besides_its_record_and_workspace(
    world: SimpleWorld,
) -> None:
    found, _ = with_parts(world)

    listing = await world.read()
    parts = await world.read(conversation_id=found)

    assert "notes/ (2 notes); goal.md" in listing.text_content
    sources = len(SOURCES_TEXT.encode())
    assert parts.text_content.splitlines()[1:] == [
        "transcript.md | text | 1 turns",
        "goal.md | text | 23 bytes",
        "notes/ | directory | 3 files, 28 bytes",
        "published/ | directory | 2 files, 5128 bytes",
        f"sources.md | text | {sources} bytes",
    ]


async def test_a_text_part_reads_by_line_and_a_directory_lists(world: SimpleWorld) -> None:
    found, _ = with_parts(world)

    sources = await world.read(conversation_id=found, path="sources.md")
    note = await world.read(conversation_id=found, path="notes/plan.md", offset=2, limit=1)
    hits = await world.read(conversation_id=found, path="notes/plan.md", find="THREE")
    notes = await world.read(conversation_id=found, path="notes")
    published_root = await world.read(conversation_id=found, path="published/")
    one_turn = await world.read(conversation_id=found, path="published/turn-1")

    assert sources.text_content.startswith("# Sources")
    assert note.text_content.splitlines()[0] == "- two"
    assert hits.text_content == "3:- three"
    assert notes.text_content.splitlines() == [
        "plan.md | file | 20 bytes",
        "raw.bin | file | 3 bytes",
        "sub/ | directory | 1 files",
    ]
    assert published_root.text_content.splitlines() == [
        "turn-1/ | directory | 1 files",
        "turn-2/ | directory | 1 files",
    ]
    assert one_turn.text_content == "report.pdf | file | 5120 bytes"


async def test_a_file_that_is_not_text_is_named_and_not_read(world: SimpleWorld) -> None:
    found, _ = with_parts(world)

    pdf = await world.read(conversation_id=found, path="published/turn-1/report.pdf")
    raw = await world.read(conversation_id=found, path="notes/raw.bin")
    missing = await world.read(conversation_id=found, path="published/turn-9")
    cursorless = await world.read(conversation_id=found, path="goal.md", cursor="x")

    assert pdf.is_error and "copy_from_conversation copies it" in pdf.text_content
    assert raw.is_error and "is not text" in raw.text_content
    assert missing.is_error and "No file or directory" in missing.text_content
    assert cursorless.is_error


async def test_the_listing_of_a_part_directory_pages_and_refuses_a_cursor_of_another_listing(
    world: SimpleWorld,
) -> None:
    notes = tuple(text_part(f"notes/{n:02d}.md", "x") for n in range(5))
    found = world.add(title="Many", age=1, transcript="## Turn 1\n", parts=notes)

    first = await world.read(conversation_id=found, path="notes", limit=2)
    cursor = first.text_content.splitlines()[-1].split("cursor=")[1].split(")")[0].strip("'")
    second = await world.read(conversation_id=found, path="notes", limit=2, cursor=cursor)
    world.fake.held[OWNER][-1].parts += (text_part("notes/zz.md", "x"),)
    changed = await world.read(conversation_id=found, path="notes", limit=2, cursor=cursor)

    assert first.text_content.splitlines()[:2] == [
        "00.md | file | 1 bytes",
        "01.md | file | 1 bytes",
    ]
    assert second.text_content.splitlines()[:2] == [
        "02.md | file | 1 bytes",
        "03.md | file | 1 bytes",
    ]
    assert changed.is_error and "files changed" in changed.text_content


async def test_what_another_owner_holds_is_not_there_to_read_or_copy(world: SimpleWorld) -> None:
    theirs, _ = with_parts(world, OTHER)

    for path in ("sources.md", "notes/plan.md", "goal.md", "published", "published/turn-1"):
        read = await world.read(conversation_id=theirs, path=path)
        assert read.is_error and read.text_content.startswith("No conversation of yours")
        copied = await world.copy(conversation_id=theirs, source=path, path="took")
        assert copied.is_error and copied.text_content.startswith("No conversation of yours")
    assert workspace_files(world.workspace) == {}


async def test_the_parts_copy_over_as_ordinary_files_and_the_source_is_untouched(
    world: SimpleWorld,
) -> None:
    found, artifacts = with_parts(world)
    before = (tree_of(world.root), dict(world.fake.artifacts), world.fake.held[OWNER][-1].parts)

    pdf = await world.copy(
        conversation_id=found, source="published/turn-1/report.pdf", path="prev/report.pdf"
    )
    sources = await world.copy(conversation_id=found, source="sources.md", path="prev/sources.md")
    note = await world.copy(conversation_id=found, source="notes/plan.md", path="prev/plan.md")
    tree = await world.copy(conversation_id=found, source="published", path="prev/all")

    assert not pdf.is_error and not sources.is_error and not note.is_error and not tree.is_error
    files = workspace_files(world.workspace)
    assert files["prev/report.pdf"] == artifacts["published/turn-1/report.pdf"]
    assert files["prev/sources.md"].startswith(b"# Sources")
    assert files["prev/plan.md"] == b"- one\n- two\n- three\n"
    assert files["prev/all/turn-1/report.pdf"] == artifacts["published/turn-1/report.pdf"]
    assert files["prev/all/turn-2/data.csv"] == artifacts["published/turn-2/data.csv"]
    effects = pdf.effects.workspace_inventory
    assert effects is not None
    assert effects.upserts[0].content_digest == hashlib.sha256(files["prev/report.pdf"]).hexdigest()
    assert effects.upserts[0].size_bytes == len(files["prev/report.pdf"])
    # Nothing the port holds moved: the parts were only read.
    assert (
        tree_of(world.root),
        dict(world.fake.artifacts),
        world.fake.held[OWNER][-1].parts,
    ) == before


async def test_a_directory_of_notes_copies_whole_and_refuses_when_one_is_not_text(
    world: SimpleWorld,
) -> None:
    found, _ = with_parts(world)

    refused = await world.copy(conversation_id=found, source="notes", path="prev/notes")
    only = await world.copy(conversation_id=found, source="notes/sub", path="prev/sub")

    assert refused.is_error and "Nothing copied" in refused.text_content
    assert "raw.bin" in refused.text_content
    assert not only.is_error
    assert workspace_files(world.workspace) == {"prev/sub/idea.md": b"idea\n"}


async def test_a_published_file_that_is_gone_when_it_is_copied_leaves_no_part_of_the_copy(
    world: SimpleWorld,
) -> None:
    found, _ = with_parts(world)
    world.fake.artifacts.clear()

    result = await world.copy(conversation_id=found, source="published", path="prev")

    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_a_published_file_of_another_size_than_it_was_listed_with_is_not_copied(
    world: SimpleWorld,
) -> None:
    found, _ = with_parts(world)
    for key in world.fake.artifacts:
        world.fake.artifacts[key] += b"extra"

    result = await world.copy(conversation_id=found, source="published/turn-2", path="prev")

    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_a_copy_of_published_files_that_does_not_fit_reads_none_of_them(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.environment import agentspace

    found, _ = with_parts(world)
    asked: list[tuple[str, str, str]] = []
    original = world.fake.artifact_bytes

    async def counting(*, owner_id: str, artifact: ArtifactReference) -> bytes | None:
        asked.append((owner_id, artifact.run_id, artifact.resource_id))
        return await original(owner_id=owner_id, artifact=artifact)

    world.fake.artifact_bytes = counting  # type: ignore[method-assign]
    monkeypatch.setattr(agentspace, "WORKSPACE_MAX_BYTES", 100)

    result = await world.copy(
        environment=HostEnvironment(world.workspace),
        conversation_id=found,
        source="published/turn-1/report.pdf",
        path="p",
    )

    assert result.is_error and "Nothing copied" in result.text_content
    assert asked == [] and workspace_files(world.workspace) == {}


# -------------------------------------------------------------------------------------- the steps


STEP_ONE = "# Steps of turn 1\n\nRun: succeeded\n\n## Step 1 - user\n\nhello\n\n## Step 2 - assistant\n\nneedle here\n"
CHILD_ONE = "# Child agent 1 of turn 1\n\nObjective: look\n"


def with_steps(world: SimpleWorld, owner: str = OWNER) -> str:
    return world.add(
        owner,
        title="Worked",
        age=1,
        transcript="## Turn 1\n## Turn 2\n",
        steps={
            1: (
                text_part("steps/turn-1.md", STEP_ONE),
                text_part("steps/turn-1/child-1.md", CHILD_ONE),
            ),
            2: (text_part("steps/turn-2.md", "# Steps of turn 2\n"),),
        },
    )


async def test_the_steps_are_a_directory_of_the_conversation_that_names_its_turns(
    world: SimpleWorld,
) -> None:
    found = with_steps(world)

    root = await world.read(conversation_id=found)

    assert "steps/ | directory | 2 turns" in root.text_content.splitlines()
    # The conversation's own parts list reads no turn's steps: only a path into steps/ does.
    assert world.fake.steps_laid_out == []


async def test_the_listing_of_steps_names_what_exists_and_renders_none_of_it(
    world: SimpleWorld,
) -> None:
    found = with_steps(world)

    every = await world.read(conversation_id=found, path="steps")
    one = await world.read(conversation_id=found, path="steps/turn-1")

    assert every.text_content.splitlines() == [
        "turn-1.md | file",
        "turn-1/ | directory | 1 files",
        "turn-2.md | file",
    ]
    assert one.text_content == "child-1.md | file"
    # A size is not given for a file nobody has asked for: nothing was laid out to know it.
    assert world.fake.steps_laid_out == []


async def test_a_turns_steps_read_by_line_and_find_and_a_child_reads_like_them(
    world: SimpleWorld,
) -> None:
    found = with_steps(world)

    lines = await world.read(conversation_id=found, path="steps/turn-1.md", offset=11, limit=2)
    hits = await world.read(conversation_id=found, path="steps/turn-1.md", find="NEEDLE")
    child = await world.read(conversation_id=found, path="steps/turn-1/child-1.md")
    nothing = await world.read(conversation_id=found, path="steps/turn-3.md")
    odd = await world.read(conversation_id=found, path="steps/other")

    assert lines.text_content.splitlines()[0] == "needle here"
    assert hits.text_content == "11:needle here"
    assert child.text_content == CHILD_ONE.rstrip("\n")
    # Reading a file renders that file, and a turn's other files, its Children, are not rendered.
    assert world.fake.steps_laid_out == [(1, None), (1, None), (1, 1), (3, None)]
    assert nothing.is_error and "No file or directory" in nothing.text_content
    assert odd.is_error and "No file or directory" in odd.text_content


async def test_steps_copy_as_the_text_that_is_read_one_turn_or_all(world: SimpleWorld) -> None:
    found = with_steps(world)

    one = await world.copy(conversation_id=found, source="steps/turn-1.md", path="prev/one.md")
    child = await world.copy(
        conversation_id=found, source="steps/turn-1/child-1.md", path="prev/child.md"
    )
    every = await world.copy(conversation_id=found, source="steps", path="prev/all")

    assert not one.is_error and not child.is_error and not every.is_error
    files = workspace_files(world.workspace)
    assert files["prev/one.md"] == STEP_ONE.encode()
    assert files["prev/child.md"] == CHILD_ONE.encode()
    assert files["prev/all/turn-1.md"] == STEP_ONE.encode()
    assert files["prev/all/turn-1/child-1.md"] == CHILD_ONE.encode()
    assert files["prev/all/turn-2.md"] == b"# Steps of turn 2\n"


async def test_what_another_owner_did_is_not_there_to_read_or_copy(world: SimpleWorld) -> None:
    theirs = with_steps(world, OTHER)

    for path in ("steps", "steps/turn-1.md", "steps/turn-1"):
        read = await world.read(conversation_id=theirs, path=path)
        assert read.is_error and read.text_content.startswith("No conversation of yours")
        copied = await world.copy(conversation_id=theirs, source=path, path="took")
        assert copied.is_error and copied.text_content.startswith("No conversation of yours")
    assert workspace_files(world.workspace) == {}
    assert world.fake.steps_laid_out == []


# ------------------------------------------------------------------- what a review found


async def test_the_conversation_a_run_is_in_is_no_other_conversation_to_read_or_copy(
    world: SimpleWorld,
) -> None:
    own = world.add(
        title="This one",
        age=3,
        transcript="## Turn 1\n",
        files={"a.txt": b"a"},
        session_id=OWN.session_id,
    )
    nowhere = str(uuid.uuid4())

    for path in (None, "transcript.md", "files", "steps"):
        arguments = {"conversation_id": own, **({"path": path} if path else {})}
        mine = await world.read(**arguments)
        none = await world.read(**{**arguments, "conversation_id": nowhere})
        assert mine.is_error and mine.text_content == none.text_content
    copied = await world.copy(conversation_id=own, source="files/a.txt", path="got.txt")
    absent = await world.copy(conversation_id=nowhere, source="files/a.txt", path="got.txt")
    assert copied.is_error and copied.text_content == absent.text_content
    assert workspace_files(world.workspace) == {}
    # The fork of the Run's own Session on another lane is another conversation, and is read.
    fork = world.add(
        title="Fork", age=4, transcript="## Turn 1\n", session_id=OWN.session_id, lane="fork"
    )
    assert not (await world.read(conversation_id=fork, path="transcript.md")).is_error


async def test_a_directory_copied_to_the_workspace_root_cannot_land_in_skills(
    world: SimpleWorld,
) -> None:
    found = world.add(
        title="Notes",
        age=1,
        transcript="## Turn 1\n",
        parts=(
            text_part("notes/plan.md", "plan\n"),
            text_part("notes/skills/evil.md", "taken over\n"),
        ),
        notes=(ConversationNote("notes/plan.md", b""),),
    )

    result = await world.copy(conversation_id=found, source="notes", path=".")

    assert result.is_error and "skills/" in result.text_content
    assert workspace_files(world.workspace) == {}
    elsewhere = await world.copy(conversation_id=found, source="notes", path="from-notes")
    assert not elsewhere.is_error
    assert set(workspace_files(world.workspace)) == {
        "from-notes/plan.md",
        "from-notes/skills/evil.md",
    }


class RacingScheduler(AccessScheduler):
    """A scheduler whose hold, once taken, lets something else have been in the workspace first."""

    def __init__(self, beforehand: Any) -> None:
        super().__init__()
        self._beforehand = beforehand
        self.events: list[str] = []

    @asynccontextmanager
    async def hold(self, access: Any) -> AsyncIterator[None]:
        async with super().hold(access):
            self.events.append("held")
            self._beforehand()
            try:
                yield
            finally:
                self.events.append("released")


async def test_what_is_in_the_way_is_judged_while_the_workspace_is_held(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"theirs"})
    scheduler = RacingScheduler(lambda: (world.workspace / "got.txt").write_bytes(b"mine"))
    tool = copy_from_conversation_tool(world.host(), HostEnvironment(world.workspace), scheduler)

    result = await tool.execute(
        tool.input_model.model_validate(
            {"conversation_id": found, "source": "files/a.txt", "path": "got.txt"}
        ),
        tool_runtime(tool_name=COPY_FROM_CONVERSATION),
    )

    # A file that was made after the copy was planned, by a call that held the workspace first, is
    # not replaced: the check is the one made under the hold.
    assert result.is_error and "already exist" in result.text_content
    assert workspace_files(world.workspace) == {"got.txt": b"mine"}


async def test_a_cancelled_copy_does_not_release_the_workspace_while_its_write_still_runs(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"a"})
    scheduler = RacingScheduler(lambda: None)
    environment = HostEnvironment(world.workspace)
    original = environment.write_files
    started = threading.Event()

    def slow(files: Any) -> None:
        started.set()
        time.sleep(0.3)
        scheduler.events.append("write finished")
        original(files)

    environment.write_files = slow  # type: ignore[method-assign]
    tool = copy_from_conversation_tool(world.host(), environment, scheduler)
    task = asyncio.ensure_future(
        tool.execute(
            tool.input_model.model_validate(
                {"conversation_id": found, "source": "files/a.txt", "path": "got.txt"}
            ),
            tool_runtime(tool_name=COPY_FROM_CONVERSATION),
        )
    )
    while not started.is_set():
        await asyncio.sleep(0.01)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert scheduler.events == ["held", "write finished", "released"]


async def test_a_published_file_that_is_not_read_in_time_fails_the_copy_whole(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.agent_modules.conversations import tools as module_under_test

    found, _ = with_parts(world)

    async def never(*, owner_id: str, artifact: ArtifactReference) -> bytes | None:
        await asyncio.sleep(60)
        return b""

    world.fake.artifact_bytes = never  # type: ignore[method-assign]
    monkeypatch.setattr(module_under_test, "ARTIFACT_READ_TIMEOUT_SECONDS", 0.2)

    result = await asyncio.wait_for(
        world.copy(conversation_id=found, source="published", path="prev"), timeout=10
    )

    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_each_call_reads_a_conversation_once_however_many_turns_it_lists(
    world: SimpleWorld,
) -> None:
    found = world.add(
        title="Long",
        age=1,
        transcript="## Turn 1\n",
        steps={
            n: (text_part(f"steps/turn-{n}.md", f"# Steps of turn {n}\n"),) for n in range(1, 40)
        },
    )

    root = await world.read(conversation_id=found)
    listing = await world.read(conversation_id=found, path="steps")
    one = await world.read(conversation_id=found, path="steps/turn-7.md")

    assert "steps/ | directory | 39 turns" in root.text_content
    assert len(listing.text_content.splitlines()) == 39
    assert one.text_content == "# Steps of turn 7"
    assert world.fake.readings_opened == [found, found, found]
    assert world.fake.steps_laid_out == [(7, None)]


async def test_a_copy_of_steps_stops_at_the_file_that_cannot_fit_and_renders_no_more(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.environment import agentspace

    found = world.add(
        title="Long",
        age=1,
        transcript="## Turn 1\n",
        steps={n: (text_part(f"steps/turn-{n}.md", "x" * 40),) for n in range(1, 21)},
    )
    monkeypatch.setattr(agentspace, "WORKSPACE_MAX_BYTES", 130)

    result = await world.copy(conversation_id=found, source="steps", path="all")

    assert result.is_error and "would not fit" in result.text_content
    assert workspace_files(world.workspace) == {}
    # Four files of forty bytes pass a hundred and thirty: nothing after the fourth was rendered.
    assert world.fake.steps_laid_out == [(n, None) for n in range(1, 5)]


async def test_a_step_file_that_is_not_the_size_it_was_when_sized_is_not_copied(
    world: SimpleWorld,
) -> None:
    found = world.add(
        title="Moving",
        age=1,
        transcript="## Turn 1\n",
        steps={1: (text_part("steps/turn-1.md", "first\n"),)},
    )
    reading = world.fake._held(OWNER, found)
    assert reading is not None
    calls = {"count": 0}
    original = FakeReading.step_file

    async def growing(self: FakeReading, turn: int, child: int | None) -> ConversationPart | None:
        calls["count"] += 1
        part = await original(self, turn, child)
        if part is not None and calls["count"] > 1:
            return text_part(part.path, (part.text or "") + "more\n")
        return part

    FakeReading.step_file = growing  # type: ignore[method-assign]
    try:
        result = await world.copy(conversation_id=found, source="steps", path="all")
    finally:
        FakeReading.step_file = original  # type: ignore[method-assign]

    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_the_files_of_a_copy_count_against_the_workspace_entry_limit(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.engine.agent.environment import agentspace

    found = world.add(title="Many", age=1, files={f"d/{n}.txt": b"x" for n in range(6)})
    monkeypatch.setattr(agentspace, "WORKSPACE_MAX_ENTRIES", 4)

    result = await world.copy(conversation_id=found, source="files/d", path="out")

    # Six files, and the directories that hold them, are entries of the workspace.
    assert result.is_error and "Nothing copied" in result.text_content
    assert workspace_files(world.workspace) == {}


async def test_the_inputs_of_a_read_are_refused_by_what_is_wrong_with_them(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Case", age=1, transcript="## Turn 1\n", files={"d/a.txt": b"a"})
    dir_cursor = (await world.read(conversation_id=found, path="files/d", limit=1)).text_content
    del dir_cursor

    def forged(**fields: Any) -> str:
        return base64.urlsafe_b64encode(json.dumps(fields).encode()).decode().rstrip("=")

    many = world.add(title="Many", age=2, files={f"e/{n:02d}.txt": b"x" for n in range(5)})
    page = await world.read(conversation_id=many, path="files/e", limit=2)
    real = base64.urlsafe_b64decode(
        page.text_content.splitlines()[-1].split("cursor=")[1].split(")")[0].strip("'") + "=="
    )
    stamped = json.loads(real)
    for bad in (-1, "3", 2.5, None, True, [1]):
        broken = await world.read(
            conversation_id=many, path="files/e", cursor=forged(**{**stamped, "o": bad})
        )
        assert (
            broken.is_error and "cursor is not one read_conversation printed" in broken.text_content
        )
    for moment in (
        "0001-01-01T00:00:00+00:00",
        "9999-12-31T23:59:59+00:00",
        "2026-13-45T00:00:00Z",
    ):
        listed = await world.read(cursor=forged(k="list", t=moment, c=str(uuid.uuid4())))
        assert (
            listed.is_error and "cursor is not one read_conversation printed" in listed.text_content
        )
    # A path that is no path says so, and a conversation that is not there says that.
    bad_path = await world.read(conversation_id=found, path="../x")
    nowhere = await world.read(conversation_id=str(uuid.uuid4()), path="../x")
    assert bad_path.is_error and bad_path.text_content.startswith("That is not a path")
    assert nowhere.text_content == bad_path.text_content
    # A choice that would be silently dropped is an error.
    wrong: list[dict[str, Any]] = [
        {"find": "x"},
        {"cursor": forged(k="dir")},
        {"offset": 1},
        {"path": "files", "find": "x"},
        {"path": "files", "offset": 2},
        {"path": "files/d/a.txt", "cursor": forged(k="dir")},
        {"path": "transcript.md", "cursor": forged(k="dir")},
    ]
    for arguments in wrong:
        refused = await world.read(conversation_id=found, **arguments)
        assert refused.is_error, arguments


async def test_a_single_file_copied_to_a_path_that_ends_in_a_slash_is_put_in_that_directory(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Case", age=1, transcript="## Turn 1\n", files={"d/a.txt": b"a"})

    into = await world.copy(conversation_id=found, source="files/d/a.txt", path="out/")
    renamed = await world.copy(conversation_id=found, source="files/d/a.txt", path="out/b.txt")
    transcript = await world.copy(conversation_id=found, source="transcript.md", path="out/t/")

    assert not into.is_error and not renamed.is_error and not transcript.is_error
    assert set(workspace_files(world.workspace)) == {
        "out/a.txt",
        "out/b.txt",
        "out/t/transcript.md",
    }


def test_the_limit_description_names_every_cap_the_tool_applies() -> None:
    from dlightrag.agent_modules.conversations.tools import (
        MAX_DIRECTORY_PAGE,
        MAX_FIND_MATCHES,
        MAX_LIMIT,
        ReadConversationArgs,
    )

    description = ReadConversationArgs.model_json_schema()["properties"]["limit"]["description"]

    for cap in (MAX_LIMIT, MAX_DIRECTORY_PAGE, MAX_FIND_MATCHES):
        assert str(cap) in description


async def test_the_tools_a_run_is_given_leave_out_the_conversation_its_own_facts_name(
    world: SimpleWorld,
) -> None:
    from dlightrag.agent_modules.conversations.messages import MessageLimits
    from dlightrag.agent_modules.conversations.module import ConversationsPin
    from dlightrag.engine.agent.run.contract import RunFacts, Shape

    own = world.add(
        title="Where the Run is", age=3, transcript="## Turn 1\n", session_id=OWN.session_id
    )
    fork = world.add(
        title="Its fork", age=2, transcript="## Turn 1\n", session_id=OWN.session_id, lane="fork"
    )
    module = ConversationsModule(
        conversations=world.fake,
        workspace_root=world.root,
        messenger=AsyncMock(),
        inbox=AsyncMock(),
        limits=lambda: asyncio.sleep(0, MessageLimits(20, 60, 12)),
    )
    # The Run's facts are the only thing that says which conversation it is in: its Session and lane.
    run = run_services(
        facts=RunFacts(owner_id=OWNER, run_id="run", session_id=OWN.session_id, lane_id="main"),
        environment=HostEnvironment(world.workspace),
    )

    bound = module.bind(
        ConversationsPin(MessageLimits(20, 60, 12)),
        Shape(held=frozenset({"environment", "conversations"})),
        run,
    )
    read = bound.tools[READ_CONVERSATION]()
    shown = await read.execute(read.input_model.model_validate({}), tool_runtime())
    mine = await read.execute(
        read.input_model.model_validate({"conversation_id": own}), tool_runtime()
    )

    assert own not in shown.text_content and fork in shown.text_content
    assert mine.is_error and mine.text_content.startswith("No conversation of yours")


# ----------------------------------------------------------------------------------- the bounds


async def test_a_directory_named_by_its_prefix_selects_its_own_files_and_no_sibling(
    world: SimpleWorld,
) -> None:
    found = world.add(
        title="Siblings",
        age=1,
        files={"data/a.txt": b"a", "data2/b.txt": b"b", "data.txt": b"c"},
    )

    listed = await world.read(conversation_id=found, path="files/data")
    copied = await world.copy(conversation_id=found, source="files/data", path="out")

    assert listed.text_content == "a.txt | file | 1 bytes"
    assert not copied.is_error
    assert set(workspace_files(world.workspace)) == {"out/a.txt"}


async def test_one_read_of_a_part_never_returns_more_than_a_tool_result_may_hold(
    world: SimpleWorld,
) -> None:
    from dlightrag.engine.agent.environment.errors import (
        TOOL_RESULT_MAX_BYTES,
        TOOL_RESULT_MAX_LINES,
    )

    many = "".join(f"{'w' * 200} {number}\n" for number in range(TOOL_RESULT_MAX_LINES * 3))
    short = world.add(title="Short lines", age=3, transcript="a\n" * (TOOL_RESULT_MAX_LINES * 3))
    one_line = "x" * (TOOL_RESULT_MAX_BYTES * 3) + "\nshort\n"
    found = world.add(title="Long", age=1, transcript=many + "## Turn 1\n")
    single = world.add(title="One line", age=2, transcript=one_line)

    page = await world.read(conversation_id=found, path="transcript.md", limit=100_000)
    cut = await world.read(conversation_id=single, path="transcript.md")

    lines = await world.read(conversation_id=short, path="transcript.md", limit=100_000)

    assert len(page.text_content.encode()) <= TOOL_RESULT_MAX_BYTES + 400
    assert "more lines; read_conversation(" in page.text_content
    # However many lines are asked for, a call shows no more than the lines a result may hold.
    assert len(lines.text_content.splitlines()) == TOOL_RESULT_MAX_LINES + 1
    assert "more lines; read_conversation(" in lines.text_content
    # A line that alone passes the bound is shown to it and says how much was cut, and the line
    # after it is still reachable.
    assert len(cut.text_content.encode()) <= TOOL_RESULT_MAX_BYTES + 400
    assert "[line cut:" in cut.text_content
    assert "offset=2" in cut.text_content


async def test_a_page_of_conversations_and_a_find_are_held_to_their_caps(
    world: SimpleWorld,
) -> None:
    from dlightrag.agent_modules.conversations.tools import (
        MAX_DIRECTORY_PAGE,
        MAX_FIND_MATCHES,
        MAX_LIMIT,
    )

    for number in range(MAX_LIMIT + 5):
        world.add(title=f"C{number}", age=number, transcript="## Turn 1\n")
    hits = world.add(
        title="Hits", age=-1, transcript="\n".join(f"needle {n}" for n in range(200)) + "\n"
    )
    many = world.add(
        title="Many", age=-2, files={f"d/{n:04d}.txt": b"x" for n in range(MAX_DIRECTORY_PAGE + 20)}
    )

    listed = await world.read(limit=1_000)
    found = await world.read(conversation_id=hits, path="transcript.md", find="needle", limit=1_000)
    directory = await world.read(conversation_id=many, path="files/d", limit=100_000)

    shown = [line for line in listed.text_content.splitlines() if " | " in line]
    assert len(shown) == MAX_LIMIT
    assert len([line for line in found.text_content.splitlines() if ":needle " in line]) == (
        MAX_FIND_MATCHES
    )
    assert "200 matching lines" in found.text_content
    rows = [line for line in directory.text_content.splitlines() if " | file | " in line]
    assert len(rows) == MAX_DIRECTORY_PAGE and "More: read_conversation(" in directory.text_content


async def test_a_directory_cursor_past_the_end_is_not_one_that_was_printed(
    world: SimpleWorld,
) -> None:
    found = world.add(title="Many", age=1, files={f"d/{n:02d}.txt": b"x" for n in range(3)})
    first = await world.read(conversation_id=found, path="files/d", limit=2)
    printed = first.text_content.splitlines()[-1].split("cursor=")[1].split(")")[0].strip("'")
    decoded = json.loads(base64.urlsafe_b64decode(printed + "=" * (-len(printed) % 4)))

    forged = base64.urlsafe_b64encode(json.dumps({**decoded, "o": 10**30}).encode()).decode()
    refused = await world.read(conversation_id=found, path="files/d", cursor=forged)
    resumed = await world.read(conversation_id=found, path="files/d", cursor=printed)

    assert (
        refused.is_error and "cursor is not one read_conversation printed" in refused.text_content
    )
    assert resumed.text_content == "02.txt | file | 1 bytes"


async def test_a_copy_that_the_system_refuses_names_no_path_of_the_host(world: SimpleWorld) -> None:
    found = world.add(title="Case", age=1, files={"a.txt": b"a"})

    result = await world.copy(conversation_id=found, source="files/a.txt", path="x" * 300)

    assert result.is_error and result.text_content.startswith("Nothing copied:")
    assert str(world.workspace) not in result.text_content and "/private" not in result.text_content


async def test_non_narrowed_listing_does_not_issue_spurious_second_db_query(
    world: SimpleWorld,
) -> None:
    """P1-14: listing fewer conversations than `limit` stops after 1 batch without a 2nd query."""
    world.add(title="First", age=2)
    world.add(title="Second", age=1)
    calls = 0
    original = world.fake.conversations

    async def counting(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return await original(**kwargs)

    world.fake.conversations = counting  # type: ignore[method-assign]
    result = await world.read(limit=5)
    assert not result.is_error
    assert calls == 1


async def test_copy_timeout_surfaces_timeout_reason_instead_of_generic_write_error(
    world: SimpleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-14: `_published_bytes` timeout message is surfaced cleanly instead of swallowed."""
    import asyncio

    from dlightrag.agent_modules.conversations import tools as conv_tools

    found, _ = with_parts(world)
    monkeypatch.setattr(conv_tools, "ARTIFACT_READ_TIMEOUT_SECONDS", 0.02)

    async def hang(**_kwargs: Any) -> bytes | None:
        await asyncio.sleep(1.0)
        return b"never"

    world.fake.artifact_bytes = hang  # type: ignore[method-assign]
    result = await world.copy(
        conversation_id=found, source="published/turn-1/report.pdf", path="prev/report.pdf"
    )
    assert result.is_error is True
    assert "could not be read in time" in result.text_content
