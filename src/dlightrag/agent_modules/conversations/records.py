# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an owner's other conversations hold, as a Run reads it (ADR 0019).

A conversation is read the way its owner reads it when they open it, and only the owner's: every
call names the owner, which is the Run's and never anything the model says, so another owner's
conversation is not there to be found whatever its identifier. Nothing here writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol

#: The names of a conversation's tree besides its record (``transcript.md``) and its workspace
#: (``files/``), which the parts the port lists are filed under.
PUBLISHED: Final = "published"
SOURCES: Final = "sources.md"
NOTES: Final = "notes"
GOAL: Final = "goal.md"
STEPS: Final = "steps"


@dataclass(frozen=True, slots=True)
class OwnConversation:
    """Where the Run is itself: the Session and the lane of the conversation it is a turn of."""

    session_id: str
    lane_id: str


@dataclass(frozen=True, slots=True)
class ConversationPosition:
    """Where one conversation stands in the newest-first list, and so where a page resumes."""

    updated_at: datetime
    conversation_id: str


@dataclass(frozen=True, slots=True)
class ConversationEntry:
    """One conversation of the owner and which parts of it there are to read."""

    conversation_id: str
    title: str | None
    updated_at: datetime
    """The last time anything happened in it: a turn, a rename."""
    turns: int
    """How many turns its record holds; a turn whose Run was pruned is not one."""
    files: int
    """How many files its workspace carries, leaving out what a workspace never carries."""
    file_bytes: int
    files_saved_at: datetime | None
    """When its workspace was last saved, when it carries one."""
    notes: int = 0
    """How many Session notes it holds."""
    purposeful: bool = False
    """Whether it has a goal, or a Schedule that opened it."""

    @property
    def position(self) -> ConversationPosition:
        return ConversationPosition(self.updated_at, self.conversation_id)


@dataclass(frozen=True, slots=True)
class HeadFile:
    """One file its manifest says a conversation's workspace carries."""

    path: str
    size: int
    digest: str


@dataclass(frozen=True, slots=True)
class ConversationHead:
    """The workspace one conversation carries now: the saved tree of its lane, and what it lists."""

    conversation_id: str
    session_id: str
    head_run_id: str
    saved_at: datetime
    files: tuple[HeadFile, ...]
    """Sorted by path; never a path a workspace does not carry."""


@dataclass(frozen=True, slots=True)
class ConversationNote:
    """One Session note of a conversation, as the Session holds it: a workspace-relative path
    below ``notes/`` and its bytes."""

    path: str
    content: bytes


@dataclass(frozen=True, slots=True)
class ConversationGoal:
    """The goal a conversation continues toward on its own."""

    objective: str
    phase: str
    max_rounds: int
    rounds_started: int
    blocked_reason: str | None


@dataclass(frozen=True, slots=True)
class ConversationSchedule:
    """The Schedule whose Fire opened a conversation, as its owner's list names it."""

    name: str
    cron: str | None
    run_at: datetime | None
    zone: str
    state: str
    pause_reason: str | None
    target: str


@dataclass(frozen=True, slots=True)
class ConversationPurpose:
    """What a conversation is for beyond its turns: a goal, a Schedule, or both."""

    goal: ConversationGoal | None
    schedule: ConversationSchedule | None


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    """Which Published Artifact a part is: the Run that published it and its resource."""

    run_id: str
    resource_id: str


@dataclass(frozen=True, slots=True)
class ConversationPart:
    """One file of a conversation's tree that is not its workspace: where it is, how large, and
    what it is made of.

    A text part carries the text as every reader is shown it. A published file carries the
    Artifact it is. A part with neither is a note that is not text, which is listed and not read.
    """

    path: str
    size: int
    text: str | None = None
    artifact: ArtifactReference | None = None


class ConversationDirectory(Protocol):
    """The owner's conversations other than the one the Run is in, and the workspace each carries,
    read for the owner alone."""

    async def conversations(
        self,
        *,
        owner_id: str,
        excluding: OwnConversation | None,
        after: ConversationPosition | None,
        limit: int,
    ) -> tuple[ConversationEntry, ...]:
        """Up to ``limit`` of the owner's conversations that hold something to read, newest first.

        ``after`` resumes after the conversation at that position. A conversation with no turn and
        no file is not listed. ``excluding`` is left out.
        """
        ...

    async def entry(
        self, *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> ConversationEntry | None:
        """One conversation, or ``None`` when the owner has none by that identifier, and when it is
        ``excluding``: the Run's own conversation is no other conversation, and is not found."""
        ...

    async def head(self, *, owner_id: str, conversation_id: str) -> ConversationHead | None:
        """The workspace it carries, or ``None`` when it carries none or the owner has no such
        conversation: the two are one answer."""
        ...

    async def notes(self, *, owner_id: str, conversation_id: str) -> tuple[ConversationNote, ...]:
        """The Session notes it holds, by path; none when it holds none or the owner has no such
        conversation."""
        ...

    async def purpose(self, *, owner_id: str, conversation_id: str) -> ConversationPurpose | None:
        """Its goal and the Schedule that opened it, or ``None`` when it has neither or the owner
        has no such conversation."""
        ...


@dataclass(frozen=True, slots=True)
class StepTurn:
    """A turn that has steps to read, and how many Children it started."""

    turn: int
    children: int


class ConversationGone(Exception):
    """The conversation a reading was opened on is no longer there: deleted, or its Run pruned."""


class ConversationReading(Protocol):
    """One conversation as one tool call reads it.

    The history behind a conversation's record, parts and steps is read once however much of it is
    asked of the reading, and a call opens one, so a listing that touches every turn is not one history
    read for each. A method raises ``ConversationGone`` where the conversation has vanished since.
    """

    @property
    def entry(self) -> ConversationEntry: ...

    async def transcript(self) -> str:
        """The record of the conversation as its owner reads it, in the form every reader is shown
        (a protected Skill's text is replaced)."""
        ...

    async def parts(self) -> tuple[ConversationPart, ...]:
        """The rest of what its owner sees when they open it, sorted by path: the files its turns
        published, its sources, its notes and its goal. Every text is in the form every reader is
        shown."""
        ...

    async def step_turn_numbers(self) -> tuple[int, ...]:
        """The numbers of the turns that have steps to read, oldest first: a turn whose Run has begun."""
        ...

    async def step_turns(self) -> tuple[StepTurn, ...]:
        """Those turns, each with the number of Children it started."""
        ...

    async def step_file(self, turn: int, child: int | None) -> ConversationPart | None:
        """One step file, with its text: ``steps/turn-<n>.md`` for the turn's own agent, or
        ``steps/turn-<n>/child-<k>.md`` for the ``child``-th Child it started (counting from one), in the
        form the owner's activity view of that turn shows them. Only that file is rendered. ``None``
        where there is no such file."""
        ...


class OwnerConversations(ConversationDirectory, Protocol):
    """A directory that also opens a conversation to read it."""

    async def transcript(self, *, owner_id: str, conversation_id: str) -> str | None:
        """The record of a conversation, or ``None`` when the owner has no such conversation: what a
        search reads of each conversation it looks through."""
        ...

    async def read(
        self, *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> ConversationReading | None:
        """Open one conversation to read, or ``None`` when the owner has none by that identifier or it
        is ``excluding``, the Run's own."""
        ...

    async def artifact_bytes(self, *, owner_id: str, artifact: ArtifactReference) -> bytes | None:
        """The bytes of a Published Artifact the owner can download now, or ``None`` when it is
        gone or never was the owner's."""
        ...


__all__ = [
    "ArtifactReference",
    "ConversationDirectory",
    "ConversationEntry",
    "ConversationGone",
    "ConversationGoal",
    "ConversationHead",
    "ConversationNote",
    "ConversationPart",
    "ConversationPosition",
    "ConversationPurpose",
    "ConversationReading",
    "ConversationSchedule",
    "GOAL",
    "NOTES",
    "PUBLISHED",
    "SOURCES",
    "STEPS",
    "HeadFile",
    "OwnConversation",
    "OwnerConversations",
    "StepTurn",
]
