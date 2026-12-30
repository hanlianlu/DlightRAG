# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The parts of a conversation beyond its record and its workspace, as a Run reads them (ADR 0019).

What the owner sees when they open a conversation besides its turns is the files its turns
published, the sources the answers cite, and what the conversation is for (a goal, a Schedule). The
Session's notes are the agent's own memory, which the owner never opens in the product but which
travel with the conversation. Each part is a file of the conversation's tree: ``published/``,
``sources.md``, ``goal.md`` and ``notes/``. Every text passes the reader's view (ADR 0046), the
masked one a Run always reads through, and every part is derived from rows the owner's own
conversation holds, so a part that was deleted, pruned or reset is not there to read.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from dlightrag.agent_modules.conversations.records import (
    GOAL,
    PUBLISHED,
    SOURCES,
    ArtifactReference,
    ConversationNote,
    ConversationPart,
    ConversationPurpose,
)
from dlightrag.application.answer.records.snapshots import load_answer_snapshot
from dlightrag.application.answer.views.artifacts import published_artifact_descriptor
from dlightrag.application.web_conversations.models import LinkedTurn
from dlightrag.engine.agent.skill_protection import ReaderView
from dlightrag.engine.evidence.access import Access, access_by_address
from dlightrag.engine.evidence.citations.contracts import SourceReference
from dlightrag.engine.evidence.model import ATTACHMENT_WORKSPACE, REQUEST_OWNED_WORKSPACES

_UNSAFE_NAME: Final = re.compile(r"[\x00-\x1f/\\]+")
_REACH: Final = {"read": "read in full", "copied": "copied", "excerpt": "excerpt only"}
_SOURCES_KEY: Final = (
    "Each line: title | address | kind | cited passages | reach. Reach is how far the Run went into a public "
    "web page: read in full, copied or excerpt only, or not recorded where the Run kept no record of it. "
    "A workspace document or an attachment is cited by its retrieved passages, and no read level applies."
)


def _moment(value: datetime.datetime) -> str:
    return f"{value.astimezone(datetime.UTC):%Y-%m-%d %H:%M}Z"


def one_line(text: str) -> str:
    """One line of what a field says: white space is one space, and no field divider."""
    return " ".join(text.split()).replace("|", "/")


def _file_name(filename: object) -> str:
    """The name an Artifact is listed under: never a path, never empty, never a dot name."""
    name = " ".join(_UNSAFE_NAME.sub(" ", str(filename or "")).split()).strip(" .")
    return name or "artifact"


def _numbered(name: str, taken: set[str]) -> str:
    """The name, or the name with a number before its suffix when the turn has one by that name."""
    if name not in taken:
        return name
    stem, dot, suffix = name.rpartition(".")
    if not dot or not stem:
        stem, suffix = name, ""
    else:
        suffix = f".{suffix}"
    number = 2
    while (candidate := f"{stem}-{number}{suffix}") in taken:
        number += 1
    return candidate


def published_parts(turns: Sequence[LinkedTurn]) -> list[ConversationPart]:
    """The Artifacts the conversation's turns published and that are still available to download.

    A file is listed under ``published/turn-<n>/``, ``n`` being the turn the transcript names, by the
    name the owner's download carries. One that is no longer available is not listed.
    """
    found: list[ConversationPart] = []
    for turn in turns:
        result = turn.run.result
        taken: set[str] = set()
        for item in (result or {}).get("artifacts") or ():
            if not isinstance(item, Mapping):
                continue
            resource_id = str(item.get("resource_id") or "")
            descriptor = published_artifact_descriptor(result, resource_id)
            if descriptor is None:
                continue
            name = _numbered(_file_name(descriptor.get("filename")), taken)
            taken.add(name)
            found.append(
                ConversationPart(
                    path=f"{PUBLISHED}/turn-{turn.turn_number}/{name}",
                    size=int(descriptor.get("byte_size") or 0),
                    artifact=ArtifactReference(run_id=turn.run.run_id, resource_id=resource_id),
                )
            )
    return found


def _reach(source: SourceReference, reached: Mapping[str, Access]) -> str:
    """The last cell of a source's line: how far the Run reached it, or why no level is stated."""
    if (way := reached.get(source.source_uri)) is not None:
        return _REACH[way]
    if source.workspace == ATTACHMENT_WORKSPACE:
        return "attachment (no read level)"
    if source.workspace not in REQUEST_OWNED_WORKSPACES:
        return "workspace document (retrieved passages; no read level)"
    return "not recorded"


def sources_part(turns: Sequence[LinkedTurn], reader: ReaderView) -> ConversationPart | None:
    """The sources each answer cites, a block for each turn that cited any, in the turns' order.

    Each line is the title, the address, the kind, how many passages of it the answer cites and its reach:
    how far the Run went into a public web page (it read the original, copied it, or saw an excerpt), which
    a result settled before that was kept says it has no record of. A workspace document and an attachment
    are cited by their retrieved passages and have no read level, and the line says so rather than that
    nothing was recorded. The cached text of a page is not here, and a protected Skill's text is replaced
    like everywhere else.
    """
    blocks: list[str] = []
    for turn in sorted(turns, key=lambda item: item.turn_number):
        stored = turn.run.result
        if not stored or not stored.get("sources"):
            continue
        lines = []
        reached = access_by_address(stored.get("source_access"))
        for source in load_answer_snapshot({"sources": stored["sources"]}):
            cited = len(source.cited_chunk_ids or source.chunks or ())
            lines.append(
                " | ".join(
                    (
                        one_line(reader(source.title or "")) or "(untitled)",
                        one_line(source.source_uri),
                        source.type or "source",
                        f"{cited} cited passage{'s' if cited != 1 else ''}",
                        _reach(source, reached),
                    )
                )
            )
        if lines:
            blocks.append(
                f"## Turn {turn.turn_number}\n\n" + "\n".join(f"- {row}" for row in lines)
            )
    if not blocks:
        return None
    text = f"# Sources\n\n{_SOURCES_KEY}\n\n" + "\n\n".join(blocks) + "\n"
    return ConversationPart(SOURCES, len(text.encode()), text=text)


def goal_part(purpose: ConversationPurpose | None, reader: ReaderView) -> ConversationPart | None:
    """What the conversation is for: its goal and the Schedule whose Fire opened it, in words."""
    if purpose is None:
        return None
    blocks: list[str] = []
    if (goal := purpose.goal) is not None:
        lines = [
            "# Goal",
            f"Objective: {reader(goal.objective)}",
            f"Status: {goal.phase}; {goal.rounds_started} of {goal.max_rounds} rounds started",
        ]
        if goal.blocked_reason:
            lines.append(f"Blocked because: {reader(goal.blocked_reason)}")
        blocks.append("\n".join(lines))
    if (schedule := purpose.schedule) is not None:
        when = (
            f'on cron "{schedule.cron}" ({schedule.zone})'
            if schedule.cron
            else f"once at {_moment(schedule.run_at)}"
            if schedule.run_at
            else "on no recorded cadence"
        )
        where = (
            "each Fire opens a new conversation"
            if schedule.target == "new_conversation"
            else "each Fire continues one conversation"
        )
        state = schedule.state + (
            f" ({reader(schedule.pause_reason)})" if schedule.pause_reason else ""
        )
        blocks.append(
            "\n".join(
                (
                    "# Schedule",
                    f"Name: {one_line(reader(schedule.name))}",
                    f"Runs: {when}; {where}",
                    f"State: {state}",
                )
            )
        )
    if not blocks:
        return None
    text = "\n\n".join(blocks) + "\n"
    return ConversationPart(GOAL, len(text.encode()), text=text)


def note_parts(notes: Sequence[ConversationNote], reader: ReaderView) -> list[ConversationPart]:
    """The Session's notes: a text note through the reader's view, a note that is not text listed."""
    found: list[ConversationPart] = []
    for note in notes:
        try:
            shown = reader(note.content.decode("utf-8"))
        except UnicodeDecodeError:
            found.append(ConversationPart(note.path, len(note.content)))
            continue
        found.append(ConversationPart(note.path, len(shown.encode()), text=shown))
    return found


def _stamped(value: object) -> str:
    """When a step was written, in the form the transcript gives its times; as the store gave it if it is no time."""
    try:
        return _moment(datetime.datetime.fromisoformat(str(value)))
    except ValueError:
        return str(value)


def _quoted(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines() or [""])


def _step(message: Mapping[str, Any], *, pointers: Mapping[str, str], reader: ReaderView) -> str:
    """One step of the activity view as text: who spoke, what it said and called, what a call returned.

    The message is the one the owner's activity page projects (a tool call is its name and a bounded
    subject, a result is the text the reader is shown, the thinking is bounded): nothing is read from
    the record beyond it. The card facts a result carries are for drawing the step and are left out.
    A call's subject, which that view states as it is stored (ADR 0046 names the limit: the command cut at
    64 characters), is passed through the reader's view here as well, as the words around it are.
    """
    role = str(message.get("role") or "")
    named = f" {message['name']}" if role == "tool" and message.get("name") else ""
    when = f" - {_stamped(message['at'])}" if message.get("at") else ""
    lines = [f"## Step {message.get('sequence', '?')} - {role}{named}{when}"]
    if role == "tool":
        facts = message.get("facts")
        is_review = isinstance(facts, Mapping) and facts.get("review_returned") is True
        suffix = " (review)" if is_review else (" (error)" if message.get("is_error") else "")
        lines.append(f"\nCall {message.get('tool_call_id') or '?'}{suffix}")
    if content := str(message.get("content") or "").strip():
        lines.append(f"\n{content}")
    if reasoning := str(message.get("reasoning") or "").strip():
        lines.append(f"\nThinking:\n{_quoted(reasoning)}")
    calls = [call for call in message.get("tool_calls") or () if isinstance(call, Mapping)]
    if calls:
        lines.append("\nCalls:")
        for call in calls:
            subject = f": {one_line(reader(str(call['subject'])))}" if call.get("subject") else ""
            lines.append(f"- {call.get('name') or '?'} ({call.get('id') or '?'}){subject}")
    for path in pointers.values():
        lines.append(f"\nChild agent: {path}")
    return "\n".join(lines)


def render_steps(
    heading: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    running: bool,
    reader: ReaderView,
    facts: Sequence[str] = (),
    pointers: Mapping[str, str] | None = None,
    children: Sequence[str] = (),
) -> str:
    """The steps of one agent of one turn, oldest first, as the owner's activity view states them.

    ``pointers`` names, by the id a step's result carries, the file of the Child that step started; each
    is pointed at from the first step that names it. ``children`` lists the turn's Children at the end.
    """
    blocks = [f"# {heading}"]
    blocks.extend(facts)
    if running:
        blocks.append("This agent is still working: these are the steps committed so far.")
    pending = dict(pointers or {})
    for message in messages:
        # A step that returns a Child's id is the one that started it; no other step points at a Child.
        here = {
            key: path
            for key, path in pending.items()
            if message.get("role") == "tool" and key in str(message.get("content") or "")
        }
        for key in here:
            del pending[key]
        blocks.append(_step(message, pointers=here, reader=reader))
    if children:
        blocks.append("## Child agents\n\n" + "\n".join(children))
    return "\n\n".join(blocks) + "\n"


__all__ = [
    "one_line",
    "render_steps",
    "goal_part",
    "note_parts",
    "published_parts",
    "sources_part",
]
