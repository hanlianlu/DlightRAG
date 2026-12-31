# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Reading another conversation of the owner's, and copying a part of it into the workspace (ADR 0019).

The tools are told the owner and the conversation the Run is in by the Run, never by the model: the
owner is the only one whose conversations they reach, and a conversation is reached by the
identifier ``read_conversation`` lists. A conversation is a tree of what its owner sees when they
open it: ``transcript.md`` (its record, as every reader is shown it), ``files/`` (the workspace it
carries), ``published/`` (the files its turns published), ``sources.md`` (the sources its answers
cite), ``notes/`` (its Session notes), ``goal.md`` (its goal and Schedule) and ``steps/`` (what each
turn did, as the owner's activity view of it shows). ``read_conversation`` lists and reads text; ``copy_from_conversation`` puts one part into the workspace as ordinary files.
Neither writes to the other conversation.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dlightrag.agent_modules.conversations.records import (
    GOAL,
    NOTES,
    PUBLISHED,
    SOURCES,
    STEPS,
    ArtifactReference,
    ConversationEntry,
    ConversationGone,
    ConversationHead,
    ConversationPart,
    ConversationPosition,
    ConversationReading,
    HeadFile,
    OwnConversation,
    OwnerConversations,
    StepTurn,
)
from dlightrag.engine.agent.environment import agentspace as workspace_limits
from dlightrag.engine.agent.environment.access import AccessScheduler, AgentspaceAccess
from dlightrag.engine.agent.environment.errors import (
    TOOL_RESULT_MAX_BYTES,
    TOOL_RESULT_MAX_LINES,
    AgentspaceQuotaExceeded,
    PathRejected,
)
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.environment.text import decode_agentspace_text, split_lines
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceIntegrityError,
    head_carries,
    read_head_file,
)
from dlightrag.engine.agent.run.resources.text import find_lines, folded_contains
from dlightrag.engine.agent.skill_withholding import under_skills_directory
from dlightrag.engine.agent.tools.contracts import (
    AgentspaceInventoryFacts,
    AgentspacePathFact,
    AgentTool,
    ToolDeclaration,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import agentspace_integrity_refusal
from dlightrag.engine.agent.tools.listing import escape_path

READ_CONVERSATION: Final = "read_conversation"
COPY_FROM_CONVERSATION: Final = "copy_from_conversation"
CONVERSATION_TOOL_NAMES: Final = (READ_CONVERSATION, COPY_FROM_CONVERSATION)

#: The parts of a conversation the tree names: its record, its workspace, and the parts the port
#: lists (``published/``, ``sources.md``, ``notes/``, ``goal.md``) and renders on request (``steps/``).
TRANSCRIPT: Final = "transcript.md"
FILES: Final = "files"
_LISTED_PARTS: Final = (PUBLISHED, SOURCES, NOTES, GOAL)
_ALL_PARTS: Final = (
    f"{TRANSCRIPT}, {FILES}/, {PUBLISHED}/, {SOURCES}, {NOTES}/, {GOAL} and {STEPS}/"
)
#: A file under ``steps/``: ``turn-<n>.md``, or ``turn-<n>/child-<k>.md``.
_STEP_TURN_FILE: Final = re.compile(r"^turn-(\d{1,9})\.md$")
_STEP_TURN_DIRECTORY: Final = re.compile(r"^turn-(\d{1,9})$")
_STEP_CHILD_FILE: Final = re.compile(r"^child-(\d{1,9})\.md$")

DEFAULT_LIMIT: Final = 20
#: Upper bound on direct text reads under ``files/`` before asking the caller to copy the file.
MAX_READ_FILE_BYTES: Final = 16 * 1024 * 1024
MAX_LIMIT: Final = 50
MAX_LINES_LIMIT: Final = 100_000
#: How many entries one page of a directory holds, and how many lines of matches a ``find`` shows.
MAX_DIRECTORY_PAGE: Final = 500
MAX_FIND_MATCHES: Final = 50
#: How many conversations a list looks through for a title, how many a search reads the record of
#: in one call, and how many lines of one record a search shows. A page that stops before the end
#: says where to resume.
TITLE_SCAN_LIMIT: Final = 500
SEARCH_SCAN_LIMIT: Final = 30
SEARCH_LINES_PER_CONVERSATION: Final = 5
_BATCH: Final = 100
_A_UUID: Final = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
#: How long a copy waits for the bytes of one Published Artifact, or the text of one step file, before it
#: gives the whole copy up.
ARTIFACT_READ_TIMEOUT_SECONDS: Final = 120.0
#: The times a list cursor may name: it is the time of a conversation, so none outside these exists.
_EARLIEST: Final = datetime(2000, 1, 1, tzinfo=UTC)
_LATEST: Final = datetime(2200, 1, 1, tzinfo=UTC)

NOT_FOUND = (
    "No conversation of yours that holds anything to read has that conversation_id: list them "
    "with read_conversation()."
)
BAD_PATH = (
    "That is not a path in a conversation: write it relative to the conversation, with no .. and "
    "no leading /, as read_conversation(conversation_id=...) lists it."
)
BAD_CURSOR = "cursor is not one read_conversation printed; call it again without a cursor."
_SKILLS_REFUSAL = ToolResult.text(
    "skills/ is the read-only copy of the Agent Skills, laid down by the runtime: copy to a path "
    "elsewhere in the workspace.",
    is_error=True,
)


class ReadConversationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    conversation_id: str | None = Field(
        default=None,
        pattern=_A_UUID,
        description="A conversation_id this tool listed. Omit it to list the conversations.",
    )
    path: str | None = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description="A part of that conversation: a directory lists, a text file reads. "
        "Omit it for the conversation's parts.",
    )
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Only conversations whose title holds this text, in any case; a full-width "
        "form matches its plain one.",
    )
    find: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="A literal to find, compared as read_resource's find is: in the part named "
        "by path, or, with no conversation_id, in the record of each conversation.",
    )
    offset: int | None = Field(default=None, ge=1, description="Line to start from in a part.")
    limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_LINES_LIMIT,
        description="How much to return. Of a text part: lines (at most "
        f"{TOOL_RESULT_MAX_LINES} lines and {TOOL_RESULT_MAX_BYTES} bytes a call). Of a list of "
        f"conversations: conversations a page (at most {MAX_LIMIT}). Of a directory: entries a page "
        f"(at most {MAX_DIRECTORY_PAGE}). Of a find: matching lines (at most {MAX_FIND_MATCHES}).",
    )
    cursor: str | None = Field(
        default=None,
        min_length=1,
        max_length=1024,
        description="The continuation a page of this tool printed.",
    )

    @model_validator(mode="after")
    def _one_kind_of_read(self) -> ReadConversationArgs:
        if self.conversation_id is None and (self.path is not None or self.offset is not None):
            raise ValueError("path and offset name a part of a conversation: give conversation_id")
        if self.conversation_id is not None and self.title is not None:
            raise ValueError("title narrows the list of conversations: omit conversation_id")
        if self.offset is not None and (self.find is not None or self.cursor is not None):
            raise ValueError("offset is a line to read from: it takes no find and no cursor")
        return self


class CopyFromConversationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    conversation_id: str = Field(
        pattern=_A_UUID, description="A conversation_id read_conversation listed."
    )
    source: str = Field(
        min_length=1,
        max_length=4096,
        description="A part of that conversation: a file or directory of its tree "
        "(transcript.md, files/, published/, sources.md, notes/, goal.md, steps/, or one under them).",
    )
    path: str = Field(
        min_length=1,
        max_length=4096,
        description="Workspace-relative destination: a file path, or a directory (existing or ending in '/') to copy into.",
    )
    overwrite: bool = Field(
        default=False, description="Replace a file that is already there; otherwise refuse."
    )


def read_conversation_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        name=READ_CONVERSATION,
        description="Read the user's other conversations, newest first. With no conversation_id "
        "it lists them (title narrows it); with find alone it finds a literal in the record of "
        "each. A conversation_id shows its parts, what the user sees when they open it: "
        "transcript.md (the turns), files/ (its workspace), published/ (files its turns "
        "published), sources.md (the sources its answers cite), notes/ (its Session notes), "
        "goal.md (its goal and Schedule) and steps/ (what each turn did, as the activity view of "
        "it shows, with a turn's child agents in a directory of their own). A text part reads by "
        "line with offset and limit or by find; a directory lists. Read-only: copy_from_conversation brings a part into your "
        "workspace.",
        input_model=ReadConversationArgs,
        replay_policy="replayable",
        read_only=True,
        contract_version=1,
    )


def copy_from_conversation_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        name=COPY_FROM_CONVERSATION,
        description="Copy a part of another conversation of the user's (transcript.md, a file or "
        "directory under files/, published/, notes/ or steps/, sources.md, goal.md) into your workspace, "
        "where it is an ordinary file that goes on with this conversation. It refuses to replace "
        "a file that is already there unless overwrite=true, and copies all of it or none.",
        input_model=CopyFromConversationArgs,
        replay_policy="never",
        contract_version=1,
    )


@dataclass(frozen=True, slots=True)
class ConversationsHost:
    """One Run's owner and place, which the model cannot name, and the ports that read for them."""

    conversations: OwnerConversations
    owner_id: str
    own: OwnConversation
    workspace_root: Path


# ----------------------------------------------------------------------------------------- cursors


def _encoded(**fields: object) -> str:
    raw = json.dumps(fields, separators=(",", ":"), default=str)
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _decoded(cursor: str) -> dict[str, Any]:
    try:
        raw = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    except binascii.Error, ValueError, RecursionError:
        raise ValueError("not a cursor") from None
    if not isinstance(raw, dict):
        raise ValueError("not a cursor")
    return cast(dict[str, Any], raw)


def _position_of(cursor: dict[str, Any]) -> ConversationPosition:
    try:
        moment = datetime.fromisoformat(str(cursor["t"]))
        if moment.tzinfo is None:
            raise ValueError("a cursor time names no zone")
        moment = moment.astimezone(UTC)
        if not _EARLIEST <= moment <= _LATEST:
            raise ValueError("a cursor time is not one a conversation has")
        return ConversationPosition(moment, str(uuid.UUID(str(cursor["c"]))))
    except KeyError, ValueError, OverflowError:
        raise ValueError("not a cursor") from None


def _offset_of(cursor: dict[str, Any]) -> int:
    """Where a directory page resumes: a whole number from zero, which is all a page prints."""
    offset = cursor.get("o")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("not a cursor")
    return offset


def _position_cursor(kind: str, position: ConversationPosition, **more: object) -> str:
    return _encoded(
        k=kind,
        t=position.updated_at.astimezone(UTC).isoformat(),
        c=position.conversation_id,
        **more,
    )


# ------------------------------------------------------------------------------------------- tree


def _parts(path: str | None) -> list[str] | None:
    """The names of a path in a conversation's tree, or ``None`` when it is not one."""
    if path is None:
        return []
    if path.startswith("/") or "\x00" in path:
        return None
    names = [name for name in path.split("/") if name not in {"", "."}]
    return None if ".." in names else names


def _moment(value: datetime) -> str:
    return f"{value.astimezone(UTC):%Y-%m-%d %H:%M}Z"


def _flat(text: str) -> str:
    """One line of what a title says: white space of any kind is one space, and no field divider."""
    return " ".join(text.split()).replace("|", "/")


def _parts_summary(entry: ConversationEntry) -> str:
    held: list[str] = []
    if entry.turns:
        held.append(f"transcript.md ({entry.turns} turn{'s' if entry.turns != 1 else ''})")
    if entry.files:
        saved = f", saved {_moment(entry.files_saved_at)}" if entry.files_saved_at else ""
        held.append(f"files/ ({entry.files} files, {entry.file_bytes} bytes{saved})")
    if entry.notes:
        held.append(f"notes/ ({entry.notes} note{'s' if entry.notes != 1 else ''})")
    if entry.purposeful:
        held.append(GOAL)
    return "; ".join(held)


def _entry_line(entry: ConversationEntry) -> str:
    return " | ".join(
        (
            entry.conversation_id,
            _flat(entry.title or "") or "(untitled)",
            f"updated {_moment(entry.updated_at)}",
            _parts_summary(entry),
        )
    )


def _carried(head: ConversationHead) -> list[HeadFile]:
    """The files of a head that are the conversation's own: never a path a workspace does not
    carry, whatever the port lists (an older head still names ``skills/``)."""
    return [file for file in head.files if head_carries(file.path)]


class _Sized(Protocol):
    """A file of a tree: a head's file, a part of a conversation, or a step file."""

    @property
    def path(self) -> str: ...

    @property
    def size(self) -> int: ...


def _directory(files: Sequence[_Sized], names: list[str]) -> list[tuple[str, int | None, int]]:
    """The entries directly below ``<names>``: a name, its size when a file, its file count."""
    prefix = "/".join(names) + "/" if names else ""
    found: dict[str, tuple[int | None, int]] = {}
    for file in files:
        if not file.path.startswith(prefix):
            continue
        name, _, rest = file.path[len(prefix) :].partition("/")
        if rest:
            _size, count = found.get(name + "/", (None, 0))
            found[name + "/"] = (None, count + 1)
        else:
            found[name] = (file.size, 1)
    return [(name, size, count) for name, (size, count) in sorted(found.items())]


def _selected[F: _Sized](files: Sequence[F], names: list[str]) -> list[F]:
    """The files of ``<names>``: the one file it names, or every file below the directory."""
    wanted = "/".join(names)
    return [
        file
        for file in files
        if not wanted or file.path == wanted or file.path.startswith(wanted + "/")
    ]


def _stamp(files: Sequence[_Sized]) -> str:
    """What a listing of these files is, so a cursor into it can tell the files changed."""
    return hashlib.sha256(
        "\n".join(f"{file.path}\0{file.size}" for file in files).encode()
    ).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class _StepRef:
    """A file under ``steps/`` that exists, which has no size until it is rendered."""

    path: str
    turn: int
    child: int | None
    size: int = 0


def _step_refs(turns: Sequence[StepTurn]) -> list[_StepRef]:
    """Every step file there is: a file for each turn that has begun, and one for each of its Children."""
    refs: list[_StepRef] = []
    for step in turns:
        refs.append(_StepRef(f"{STEPS}/turn-{step.turn}.md", step.turn, None))
        refs.extend(
            _StepRef(f"{STEPS}/turn-{step.turn}/child-{number}.md", step.turn, number)
            for number in range(1, step.children + 1)
        )
    return refs


def _step_file_of(names: list[str]) -> tuple[int, int | None] | None:
    """The turn and the Child a path under ``steps/`` names as one file; ``None`` for anything else."""
    if len(names) == 2 and (found := _STEP_TURN_FILE.match(names[1])):
        return int(found.group(1)), None
    if (
        len(names) == 3
        and (turn := _STEP_TURN_DIRECTORY.match(names[1]))
        and (child := _STEP_CHILD_FILE.match(names[2]))
    ):
        return int(turn.group(1)), int(child.group(1))
    return None


# ------------------------------------------------------------------------------------ the reading


def _fit(lines: list[str], start: int, limit: int | None) -> int:
    """Where the page of lines from ``start`` ends: the lines and bytes a tool result may hold."""
    end = min(len(lines), start + min(limit or TOOL_RESULT_MAX_LINES, TOOL_RESULT_MAX_LINES))
    size = 0
    for index in range(start, end):
        size += len(lines[index].encode()) + 1
        if size > TOOL_RESULT_MAX_BYTES and index > start:
            return index
    return end


def _cut(line: str) -> str:
    """A line that alone passes the result's bytes is shown to the bound, and says so."""
    encoded = line.encode()
    if len(encoded) <= TOOL_RESULT_MAX_BYTES:
        return line
    shown = encoded[: TOOL_RESULT_MAX_BYTES - 200].decode(errors="ignore")
    return f"{shown}… [line cut: {len(line) - len(shown)} more characters]"


def _read_lines(
    text: str, conversation_id: str, part: str, args: ReadConversationArgs
) -> ToolResult:
    lines = [line.removesuffix("\n") for line in split_lines(text)]
    if args.find is not None:
        found = find_lines(
            text, args.find, limit=min(args.limit or MAX_FIND_MATCHES, MAX_FIND_MATCHES)
        )
        if not found.total:
            return ToolResult.text(f"No line of {part} holds {args.find!r}.")
        shown = "\n".join(f"{number}:{line}" for number, line in found.shown)
        more = f"\n[{found.total} matching lines; read with offset to see around one]"
        return ToolResult.text(shown + (more if found.total > len(found.shown) else ""))
    start = (args.offset or 1) - 1
    if start >= len(lines):
        return ToolResult.text(
            f"[offset {args.offset} is past the end of {part}: it has {len(lines)} lines]",
            is_error=True,
        )
    end = _fit(lines, start, args.limit)
    body = "\n".join(_cut(line) for line in lines[start:end])
    if end < len(lines):
        body += (
            f"\n[{len(lines) - end} more lines; read_conversation(conversation_id="
            f"{conversation_id!r}, path={part!r}, offset={end + 1})]"
        )
    return ToolResult.text(body)


def read_conversation_tool(host: ConversationsHost) -> AgentTool:
    """Build ``read_conversation`` over one Run's host."""
    source = host.conversations

    async def conversation_list(args: ReadConversationArgs) -> ToolResult:
        """The conversations, or, with ``find``, those whose record holds the literal."""
        after: ConversationPosition | None = None
        if args.cursor is not None:
            decoded = _decoded(args.cursor)
            if decoded.get("k") not in {"list", "search"}:
                raise ValueError("not a cursor")
            after = _position_of(decoded)
        searching = args.find is not None
        wanted = min(args.limit or DEFAULT_LIMIT, MAX_LIMIT)
        lines: list[str] = []
        listed = looked = records = 0
        last = after
        more = False
        while not more:
            narrowed = searching or args.title is not None
            batch_limit = _BATCH if narrowed else wanted - listed + 1
            batch = await source.conversations(
                owner_id=host.owner_id,
                excluding=host.own,
                after=last,
                limit=batch_limit,
            )
            for entry in batch:
                # One more than the page is looked at to know there is more: a page that
                # ends where the list does says nothing of continuing.
                if listed >= wanted or looked >= TITLE_SCAN_LIMIT or records >= SEARCH_SCAN_LIMIT:
                    more = True
                    break
                looked += 1
                last = entry.position
                if args.title is not None and not folded_contains(entry.title or "", args.title):
                    continue
                if not searching:
                    lines.append(_entry_line(entry))
                    listed += 1
                    continue
                records += 1
                text = await source.transcript(
                    owner_id=host.owner_id, conversation_id=entry.conversation_id
                )
                if text is None:
                    continue
                found = find_lines(text, args.find or "", limit=SEARCH_LINES_PER_CONVERSATION)
                if found.total:
                    lines.append(_entry_line(entry))
                    lines.extend(f"  {TRANSCRIPT}:{number}:{line}" for number, line in found.shown)
                    if found.total > len(found.shown):
                        lines.append(f"  [{found.total} matching lines in all]")
                    listed += 1
            if len(batch) < batch_limit:
                break
        if more and last is not None:
            kind = "search" if searching else "list"
            narrowing = (f", find={args.find!r}" if searching else "") + (
                f", title={args.title!r}" if args.title is not None else ""
            )
            lines.append(
                f"More: read_conversation(cursor={_position_cursor(kind, last)!r}{narrowing}); "
                f"this page looked through {looked} conversations."
            )
        elif not lines:
            lines.append(
                "No other conversation of yours matches."
                if searching or args.title is not None
                else "You have no other conversation with anything to read."
            )
        return ToolResult.text("\n".join(lines))

    def listing(
        files: Sequence[_Sized],
        names: list[str],
        args: ReadConversationArgs,
        stamp: str,
        *,
        sized: bool = True,
    ) -> ToolResult:
        """A directory of a tree: its entries a page at a time, the continuation stamped. A file
        that has no size yet (a step file, rendered when it is read) is listed without one."""
        conversation_id = cast(str, args.conversation_id)
        below = "/".join(names)
        start = 0
        if args.cursor is not None:
            decoded = _decoded(args.cursor)
            if decoded.get("k") != "dir" or decoded.get("h") != stamp or decoded.get("p") != below:
                return ToolResult.text(
                    "that cursor is from another listing, or the files changed: list again.",
                    is_error=True,
                )
            start = _offset_of(decoded)
        entries = _directory(files, names)
        if start and start >= len(entries):
            # A page that was printed has more after it, so a cursor past the end is not one that was printed.
            raise ValueError("not a cursor")
        wanted = min(args.limit or MAX_DIRECTORY_PAGE, MAX_DIRECTORY_PAGE)
        rows = [
            f"{escape_path(name)} | {'directory' if size is None else 'file'}"
            + (f" | {count} files" if size is None else f" | {size} bytes" if sized else "")
            for name, size, count in entries[start : start + wanted]
        ]
        if start + wanted < len(entries):
            rows.append(
                f"More: read_conversation(conversation_id={conversation_id!r}, path={args.path!r}, "
                f"cursor={_encoded(k='dir', h=stamp, p=below, o=start + wanted)!r})"
            )
        return ToolResult.text("\n".join(rows))

    async def conversation_tree(args: ReadConversationArgs) -> ToolResult:
        conversation_id = cast(str, args.conversation_id)
        names = _parts(args.path)
        if names is None:
            return ToolResult.text(BAD_PATH, is_error=True)
        reading = await source.read(
            owner_id=host.owner_id, conversation_id=conversation_id, excluding=host.own
        )
        if reading is None:
            return ToolResult.text(NOT_FOUND, is_error=True)
        entry = reading.entry
        if not names:
            if args.find is not None or args.cursor is not None or args.offset is not None:
                return ToolResult.text(
                    "find, cursor and offset read one part: give its path", is_error=True
                )
            listed = await reading.parts()
            rows = [
                f"{TRANSCRIPT} | text | {entry.turns} turns" if entry.turns else "",
                f"{FILES}/ | directory | {entry.files} files, {entry.file_bytes} bytes"
                if entry.files
                else "",
            ]
            rows.extend(
                f"{name} | text | {size} bytes"
                if size is not None
                else f"{name} | directory | {count} files, "
                f"{sum(part.size for part in listed if part.path.startswith(name))} bytes"
                for name, size, count in _directory(listed, [])
            )
            if turns := await reading.step_turn_numbers():
                rows.append(f"{STEPS}/ | directory | {len(turns)} turns")
            title = _flat(entry.title or "") or "(untitled)"
            return ToolResult.text(
                "\n".join(
                    [
                        f"{conversation_id} | {title} | updated {_moment(entry.updated_at)}",
                        *filter(None, rows),
                    ]
                )
            )
        if names == [TRANSCRIPT]:
            if args.cursor is not None:
                return ToolResult.text(
                    "a text part is read by offset or find, not by cursor", is_error=True
                )
            return _read_lines(await reading.transcript(), conversation_id, TRANSCRIPT, args)
        if names[0] == STEPS:
            return await steps_tree(reading, names, args)
        if names[0] in _LISTED_PARTS:
            listed = await reading.parts()
            chosen = _selected(listed, names)
            if not chosen:
                return ToolResult.text(
                    f"No file or directory {args.path!r} in that conversation.", is_error=True
                )
            if len(chosen) == 1 and chosen[0].path == "/".join(names):
                part = chosen[0]
                if part.text is None:
                    why = (
                        "is not text: copy_from_conversation copies it into your workspace to open"
                        if part.artifact is not None
                        else "is not text and cannot be shown"
                    )
                    return ToolResult.text(f"{args.path!r} {why}.", is_error=True)
                if args.cursor is not None:
                    return ToolResult.text(
                        "a text part is read by offset or find, not by cursor", is_error=True
                    )
                return _read_lines(part.text, conversation_id, part.path, args)
            if args.find is not None or args.offset is not None:
                return ToolResult.text(
                    "find and offset read a text part: a directory is listed", is_error=True
                )
            return listing(listed, names, args, _stamp(listed))
        if names[0] != FILES:
            return ToolResult.text(
                f"{args.path!r} is not a part of the conversation: its parts are {_ALL_PARTS}.",
                is_error=True,
            )
        head = await source.head(owner_id=host.owner_id, conversation_id=conversation_id)
        if head is None:
            return ToolResult.text(NOT_FOUND, is_error=True)
        below = names[1:]
        carried = _carried(head)
        if not _selected(carried, below):
            return ToolResult.text(
                f"No file or directory {args.path!r} in that conversation.", is_error=True
            )
        exact = next((file for file in carried if file.path == "/".join(below)), None)
        if exact is not None:
            if args.cursor is not None:
                return ToolResult.text(
                    "a text part is read by offset or find, not by cursor", is_error=True
                )
            if exact.size > MAX_READ_FILE_BYTES:
                return ToolResult.text(
                    f"{args.path!r} is too large to read directly ({exact.size} bytes): "
                    "copy_from_conversation copies it into your workspace to inspect.",
                    is_error=True,
                )
            try:
                raw = await asyncio.to_thread(
                    read_head_file,
                    host.workspace_root,
                    host.owner_id,
                    head.session_id,
                    head.head_run_id,
                    exact.path,
                    size=exact.size,
                    digest=exact.digest,
                )
            except FileNotFoundError:
                return ToolResult.text(
                    "the conversation's files changed while they were read "
                    "(it was deleted, a file was removed, or its workspace reset); read it again.",
                    is_error=True,
                )
            except AgentspaceIntegrityError as exc:
                return ToolResult.text(f"Cannot read {args.path!r}: {exc}", is_error=True)
            is_utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
            if not is_utf16 and b"\x00" in raw:
                return ToolResult.text(
                    f"{args.path!r} is not text: copy_from_conversation copies it into your workspace to open.",
                    is_error=True,
                )
            try:
                decoded = decode_agentspace_text(raw)
            except ValueError:
                return ToolResult.text(
                    f"{args.path!r} is not text: copy_from_conversation copies it into your workspace to open.",
                    is_error=True,
                )
            return _read_lines(decoded.text, conversation_id, f"{FILES}/{exact.path}", args)
        if args.find is not None or args.offset is not None:
            return ToolResult.text(
                "find and offset read a text part: a directory is listed", is_error=True
            )
        return listing(carried, below, args, head.head_run_id)

    async def steps_tree(
        reading: ConversationReading, names: list[str], args: ReadConversationArgs
    ) -> ToolResult:
        """``steps/``: a turn's file is rendered when it is read and no other is; the listings name
        what exists (the turns, and how many Children each started) and render none."""
        conversation_id = cast(str, args.conversation_id)
        wanted = _step_file_of(names)
        if wanted is not None:
            part = await reading.step_file(*wanted)
            if part is None or part.text is None:
                return ToolResult.text(
                    f"No file or directory {args.path!r} in that conversation.", is_error=True
                )
            if args.cursor is not None:
                return ToolResult.text(
                    "a text part is read by offset or find, not by cursor", is_error=True
                )
            return _read_lines(part.text, conversation_id, part.path, args)
        refs = _step_refs(await reading.step_turns())
        if not _selected(refs, names):
            return ToolResult.text(
                f"No file or directory {args.path!r} in that conversation.", is_error=True
            )
        if args.find is not None or args.offset is not None:
            return ToolResult.text(
                "find and offset read a text part: a directory is listed", is_error=True
            )
        return listing(refs, names, args, _stamp(refs), sized=False)

    async def execute(args: BaseModel, runtime: ToolRuntime) -> ToolResult:
        found = cast(ReadConversationArgs, args)
        try:
            if found.conversation_id is None:
                return await conversation_list(found)
            return await conversation_tree(found)
        except ConversationGone:
            return ToolResult.text(NOT_FOUND, is_error=True)
        except ValueError as exc:
            if str(exc) == "not a cursor":
                return ToolResult.text(BAD_CURSOR, is_error=True)
            raise

    return read_conversation_declaration().bind(execute)


# ------------------------------------------------------------------------------------- the copying


class _ReadTimedOut(TimeoutError):
    """One artifact or step file did not arrive within the copy timeout."""


def _published_bytes(
    loop: asyncio.AbstractEventLoop,
    source: OwnerConversations,
    owner_id: str,
    part: ConversationPart,
) -> bytes:
    """A Published Artifact's bytes, read from the worker thread that writes the files.

    The write judges the workspace's quota on the sizes it was given before it asks for any bytes,
    so a copy that does not fit reads none. An Artifact that is gone by then fails the whole copy, and so
    does one that is not read in ``ARTIFACT_READ_TIMEOUT_SECONDS``: the copy never waits on it forever.
    """
    artifact = cast(ArtifactReference, part.artifact)
    future = asyncio.run_coroutine_threadsafe(
        source.artifact_bytes(owner_id=owner_id, artifact=artifact), loop
    )
    try:
        data = future.result(timeout=ARTIFACT_READ_TIMEOUT_SECONDS)
    except TimeoutError:
        future.cancel()
        raise _ReadTimedOut(f"{part.path} could not be read in time") from None
    if data is None:
        raise FileNotFoundError(part.path)
    return data


def _rendered_bytes(
    loop: asyncio.AbstractEventLoop, reading: ConversationReading, ref: _StepRef
) -> bytes:
    """One step file's text, rendered again from the worker thread that writes the files, one at a time."""
    future = asyncio.run_coroutine_threadsafe(reading.step_file(ref.turn, ref.child), loop)
    try:
        part = future.result(timeout=ARTIFACT_READ_TIMEOUT_SECONDS)
    except TimeoutError:
        future.cancel()
        raise _ReadTimedOut(f"{ref.path} could not be rendered in time") from None
    if part is None or part.text is None:
        raise FileNotFoundError(ref.path)
    return part.text.encode("utf-8")


def _step_bytes_producer(
    loop: asyncio.AbstractEventLoop, reading: ConversationReading, ref: _StepRef
) -> Callable[[], bytes]:
    def produce() -> bytes:
        return _rendered_bytes(loop, reading, ref)

    return produce


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


async def _written(write: asyncio.Future[None]) -> None:
    """Wait for a write that runs in a thread, which cannot be stopped: if this task is cancelled the
    thread is waited for all the same, so the workspace is not released while it is still writing."""
    cancelled: asyncio.CancelledError | None = None
    while not write.done():
        try:
            await asyncio.wait({write})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled
    write.result()


def copy_from_conversation_tool(
    host: ConversationsHost, environment: ExecutionEnvironment, scheduler: AccessScheduler
) -> AgentTool:
    """Build ``copy_from_conversation``: the workspace is written, the other conversation never."""
    source = host.conversations

    async def execute(args: BaseModel, runtime: ToolRuntime) -> ToolResult:
        found = cast(CopyFromConversationArgs, args)
        try:
            return await copy(found, runtime)
        except ConversationGone:
            return ToolResult.text(NOT_FOUND, is_error=True)

    async def copy(found: CopyFromConversationArgs, runtime: ToolRuntime) -> ToolResult:
        if blocked := agentspace_integrity_refusal(environment):
            return blocked
        names = _parts(found.source)
        if names is None:
            return ToolResult.text(BAD_PATH, is_error=True)
        if not names or (names[0] not in {FILES, STEPS, *_LISTED_PARTS} and names != [TRANSCRIPT]):
            return ToolResult.text(
                f"source is one of {_ALL_PARTS}, or a file or directory under a directory of them.",
                is_error=True,
            )
        # A path that ends in / names a directory, so a single file is put in it under its own name.
        into_directory = found.path.endswith("/")
        try:
            target = environment.resolve(found.path)
        except PathRejected as exc:
            return ToolResult.text(str(exc), is_error=True)
        root = environment.root
        canonical = target.relative_to(root).as_posix()
        if under_skills_directory(canonical):
            return _SKILLS_REFUSAL
        reading = await source.read(
            owner_id=host.owner_id, conversation_id=found.conversation_id, excluding=host.own
        )
        if reading is None:
            return ToolResult.text(NOT_FOUND, is_error=True)
        loop = asyncio.get_running_loop()
        # What is copied: one text, the files of the saved workspace the head's manifest names, the
        # parts the port lists, or the step files rendered as they are written. A file whose bytes
        # are read only when they are written has no digest to state until they are.
        plan: list[tuple[Path, int, Any, str | None]] = []

        single_target_name: str | None = None

        def destination_of(relative: str, *, single: bool, name: str) -> Path:
            nonlocal single_target_name
            if single:
                if not into_directory:
                    single_target_name = name
                return environment.resolve(f"{found.path}{name}" if into_directory else found.path)
            return environment.resolve(f"{found.path.rstrip('/')}/{relative}")

        try:
            if names == [TRANSCRIPT]:
                data = (await reading.transcript()).encode("utf-8")
                plan.append(
                    (
                        destination_of(TRANSCRIPT, single=True, name=TRANSCRIPT),
                        len(data),
                        lambda data=data: data,
                        hashlib.sha256(data).hexdigest(),
                    )
                )
            elif names[0] == STEPS:
                refused = await plan_steps(reading, names, destination_of, plan, loop)
                if refused is not None:
                    return refused
            elif names[0] in _LISTED_PARTS:
                chosen_parts = _selected(await reading.parts(), names)
                if not chosen_parts:
                    return ToolResult.text(
                        f"No file or directory {found.source!r} in that conversation.",
                        is_error=True,
                    )
                if unreadable := [
                    part.path
                    for part in chosen_parts
                    if part.text is None and part.artifact is None
                ]:
                    return ToolResult.text(
                        f"Nothing copied: "
                        f"{', '.join(escape_path(path) for path in unreadable[:5])} "
                        "is not text and cannot be shown.",
                        is_error=True,
                    )
                base = "/".join(names)
                single = len(chosen_parts) == 1 and chosen_parts[0].path == base
                for part in chosen_parts:
                    relative = part.path[len(base) :].lstrip("/") if base else part.path
                    destination = destination_of(
                        relative, single=single, name=part.path.rsplit("/", 1)[-1]
                    )
                    if part.text is not None:
                        data = part.text.encode("utf-8")
                        plan.append(
                            (
                                destination,
                                len(data),
                                lambda data=data: data,
                                hashlib.sha256(data).hexdigest(),
                            )
                        )
                    else:
                        plan.append(
                            (
                                destination,
                                part.size,
                                lambda part=part: _published_bytes(
                                    loop, source, host.owner_id, part
                                ),
                                None,
                            )
                        )
            else:
                head = await source.head(
                    owner_id=host.owner_id, conversation_id=found.conversation_id
                )
                if head is None:
                    return ToolResult.text(NOT_FOUND, is_error=True)
                below = names[1:]
                chosen = _selected(_carried(head), below)
                if not chosen:
                    return ToolResult.text(
                        f"No file or directory {found.source!r} in that conversation.",
                        is_error=True,
                    )
                base = "/".join(below)
                single = len(chosen) == 1 and chosen[0].path == base
                for file in chosen:
                    relative = file.path[len(base) :].lstrip("/") if base else file.path
                    plan.append(
                        (
                            destination_of(
                                relative, single=single, name=file.path.rsplit("/", 1)[-1]
                            ),
                            file.size,
                            lambda file=file, head=head: read_head_file(
                                host.workspace_root,
                                host.owner_id,
                                head.session_id,
                                head.head_run_id,
                                file.path,
                                size=file.size,
                                digest=file.digest,
                            ),
                            file.digest,
                        )
                    )
        except PathRejected as exc:
            return ToolResult.text(str(exc), is_error=True)
        # The target alone was judged against skills/ above; every file lands at its own path, and a
        # directory copied to "." brings a skills/ of its own to the one the runtime laid down.
        if any(
            under_skills_directory(destination.relative_to(root).as_posix())
            for destination, *_ in plan
        ):
            return _SKILLS_REFUSAL
        await runtime.emit_update(ToolResult.text("", subject=escape_path(canonical)))
        async with scheduler.hold(AgentspaceAccess()):
            if blocked := agentspace_integrity_refusal(environment):
                return blocked
            # POSIX cp semantics for a single file copied to an existing directory without a trailing '/':
            # place the file inside that directory under its own filename, judged under the lock.
            if (
                single_target_name is not None
                and len(plan) == 1
                and environment.stat_kind(plan[0][0]) == "directory"
            ):
                try:
                    landed = environment.resolve(f"{found.path.rstrip('/')}/{single_target_name}")
                except PathRejected as exc:
                    return ToolResult.text(str(exc), is_error=True)
                canonical = landed.relative_to(root).as_posix()
                if under_skills_directory(canonical):
                    return _SKILLS_REFUSAL
                _, size, produce, digest = plan[0]
                plan[0] = (landed, size, produce, digest)
            # What is there is judged while the workspace is held, as the write is: another call
            # that held it first has finished, and what it made is what this one finds.
            taken = [
                destination.relative_to(root).as_posix()
                for destination, _size, _produce, _digest in plan
                if environment.stat_kind(destination) != "missing"
            ]
            if any(environment.stat_kind(destination) == "directory" for destination, *_ in plan):
                return ToolResult.text("cannot overwrite a directory", is_error=True)
            if taken and not found.overwrite:
                shown = ", ".join(escape_path(path) for path in taken[:5])
                more = f" and {len(taken) - 5} more" if len(taken) > 5 else ""
                return ToolResult.text(
                    f"Nothing copied: {shown}{more} already exist{'s' if len(taken) == 1 else ''}. "
                    "Choose another path, or pass overwrite=true to replace them.",
                    is_error=True,
                )
            write = asyncio.ensure_future(
                asyncio.to_thread(
                    environment.write_files,
                    [(destination, size, produce) for destination, size, produce, _digest in plan],
                )
            )
            try:
                await _written(write)
            except AgentspaceQuotaExceeded as exc:
                return ToolResult.text(f"Nothing copied: {exc}", is_error=True)
            except FileNotFoundError:
                return ToolResult.text(
                    "Nothing copied: the conversation's files changed while they were copied "
                    "(it was deleted, a file was removed, or its workspace reset); read it again.",
                    is_error=True,
                )
            except (AgentspaceIntegrityError, PathRejected) as exc:
                return ToolResult.text(f"Nothing copied: {exc}", is_error=True)
            except _ReadTimedOut as exc:
                return ToolResult.text(f"Nothing copied: {exc}", is_error=True)
            except OSError as exc:
                # The system's own words name no path of the host: the call's own paths are the Run's to read.
                return ToolResult.text(
                    f"Nothing copied: {exc.strerror or 'the files could not be written'}",
                    is_error=True,
                )

            def inventory() -> tuple[AgentspacePathFact, ...]:
                return tuple(
                    AgentspacePathFact(
                        relative_path=destination.relative_to(root).as_posix(),
                        entry_type="file",
                        size_bytes=size,
                        mode=destination.stat().st_mode,
                        content_digest=digest or _file_digest(destination),
                    )
                    for destination, size, _produce, digest in plan
                )

            facts = await asyncio.to_thread(inventory)
        total = sum(size for _destination, size, _produce, _digest in plan)
        return ToolResult.text(
            f"copied {found.source} to {escape_path(canonical)} "
            f"({len(plan)} file{'s' if len(plan) != 1 else ''}, {total} bytes)",
            effects=ToolEffects(workspace_inventory=AgentspaceInventoryFacts(upserts=facts)),
        )

    async def plan_steps(
        reading: ConversationReading,
        names: list[str],
        destination_of: Any,
        plan: list[tuple[Path, int, Any, str | None]],
        loop: asyncio.AbstractEventLoop,
    ) -> ToolResult | None:
        """Plan the copy of step files: each is rendered to learn its size and let go, and rendered again
        as it is written, so the texts of a whole conversation are never held at once. A file that is
        not the size it had when sized is not copied, and a copy that cannot fit in an empty workspace
        stops at the file that passes it."""
        wanted = _step_file_of(names)
        refs = (
            [_StepRef("/".join(names), wanted[0], wanted[1])]
            if wanted is not None
            else _selected(_step_refs(await reading.step_turns()), names)
        )
        if not refs:
            return ToolResult.text(
                f"No file or directory {'/'.join(names)!r} in that conversation.", is_error=True
            )
        base = "/".join(names)
        single = wanted is not None
        total = 0
        for ref in refs:
            part = await reading.step_file(ref.turn, ref.child)
            if part is None or part.text is None:
                if single:
                    return ToolResult.text(
                        f"No file or directory {base!r} in that conversation.", is_error=True
                    )
                continue
            size = len(part.text.encode("utf-8"))
            total += size
            if total > workspace_limits.WORKSPACE_MAX_BYTES:
                return ToolResult.text(
                    f"Nothing copied: the files from {base} would not fit in a workspace.",
                    is_error=True,
                )
            relative = part.path[len(base) :].lstrip("/") if base else part.path
            plan.append(
                (
                    destination_of(relative, single=single, name=part.path.rsplit("/", 1)[-1]),
                    size,
                    _step_bytes_producer(loop, reading, ref),
                    None,
                )
            )
        if not plan:
            return ToolResult.text(
                f"No file or directory {base!r} in that conversation.", is_error=True
            )
        return None

    return copy_from_conversation_declaration().bind(execute)


__all__ = [
    "CONVERSATION_TOOL_NAMES",
    "COPY_FROM_CONVERSATION",
    "READ_CONVERSATION",
    "ConversationsHost",
    "CopyFromConversationArgs",
    "ReadConversationArgs",
    "copy_from_conversation_declaration",
    "copy_from_conversation_tool",
    "read_conversation_declaration",
    "read_conversation_tool",
]
