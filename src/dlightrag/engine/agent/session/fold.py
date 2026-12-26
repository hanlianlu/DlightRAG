# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Fold canonical session entries into one derived working context.

The durable agent rebuilds this projection from the selected session head before
every provider call. In-process callers without a Repository may append exchanges
to the same bounded projection directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    ControlMessageEntry,
    DeliveryWarningEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.ids import EntryId
from dlightrag.engine.agent.session.projection import ContextProjection, render_compaction_summary
from dlightrag.engine.agent.tool_content import (
    ToolResourceAttachmentPart,
    ToolTextPart,
    tool_content_message_fields,
)
from dlightrag.engine.ai.messages import tool_call_message as fold_tool_call
from dlightrag.engine.ai.replay import strip_thinking_blocks
from dlightrag.engine.ai.tokens import estimate_messages_tokens


class PriorTurns:
    """Earlier caller turns plus a bounded continuation for omitted pairs."""

    def __init__(
        self,
        messages: list[dict[str, Any]] | None = None,
        *,
        episodic_summary: str = "",
    ) -> None:
        self._messages = list(messages or [])
        self._episodic_summary = episodic_summary.strip()

    def __len__(self) -> int:
        return len(self._messages)

    @property
    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    @property
    def episodic_summary(self) -> str:
        return self._episodic_summary


def fold_assistant_message(
    entry: AssistantMessageEntry, *, strip_thinking: bool = False
) -> dict[str, Any]:
    """Project one complete assistant entry to its model-message shape.

    ``tool_calls`` is omitted when empty: OpenAI-compatible endpoints reject
    empty tool-call arrays, and no provider requires them. When ``strip_thinking``
    is true (because history preceding this turn was rewritten, elided, or
    ephemeral), Anthropic ``thinking_blocks`` are stripped while preserving all
    other provider replay state.
    """
    message: dict[str, Any] = {
        "role": "assistant",
        "content": entry.content,
    }
    if entry.tool_calls:
        message["tool_calls"] = [fold_tool_call(call) for call in entry.tool_calls]
    state = strip_thinking_blocks(entry.provider_state) if strip_thinking else entry.provider_state
    if state is not None:
        message["provider_state"] = _sorted_keys(state)
    return message


def _sorted_keys(value: Any) -> Any:
    """The same value with every mapping's keys sorted and every list kept in order.

    A Session read back from PostgreSQL returns provider state, such as reasoning
    details or thinking blocks, in jsonb's key order rather than the order the Run
    that made the turn still holds, so a replayed turn is the same bytes either way,
    as ``tool_call_message`` makes a call's arguments.
    """
    if isinstance(value, Mapping):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [_sorted_keys(item) for item in value]
    return value


def fold_tool_message(entry: ToolResultMessageEntry) -> dict[str, Any]:
    """Project one effect result entry to its model-message shape."""
    return {
        "role": "tool",
        "tool_call_id": entry.result.call_id,
        "name": entry.result.tool_name,
        **tool_content_message_fields(entry.result.parts),
        "is_error": entry.result.outcome != "succeeded",
    }


def _elided_tool_ref_hint(entry: ToolResultMessageEntry) -> str:
    """Short deterministic locator hint from structured tool facts, when available."""
    facts = entry.result.facts
    if not isinstance(facts, Mapping):
        return ""
    for key in ("path", "file_path", "url", "resource_id", "query", "command"):
        value = facts.get(key)
        if isinstance(value, str) and value.strip():
            trimmed = " ".join(value.strip().split())
            if len(trimmed) > 80:
                trimmed = f"{trimmed[:77]}..."
            return f", {key}={trimmed}"
    return ""


def fold_elided_tool_message(entry: ToolResultMessageEntry) -> dict[str, Any]:
    """Project one micro-compacted ToolResult entry as a compact deterministic stub.

    Preserves ``tool_call_id``, ``name``, and ``is_error`` so every provider's
    assistant-tool-call to tool-result pairing remains valid while freeing the
    large raw payload.
    """
    text_chars = sum(
        len(part.text) for part in entry.result.parts if isinstance(part, ToolTextPart)
    )
    attachments = sum(
        1 for part in entry.result.parts if isinstance(part, ToolResourceAttachmentPart)
    )
    size_bits = [f"{text_chars:,} chars"]
    if attachments:
        noun = "attachment" if attachments == 1 else "attachments"
        size_bits.append(f"{attachments} {noun}")
    hint = _elided_tool_ref_hint(entry)
    stub = (
        f"[Earlier {entry.result.tool_name} result elided to free context "
        f"({', '.join(size_bits)}, outcome={entry.result.outcome}{hint}). "
        "Re-invoke the tool if you need the raw payload again.]"
    )
    return {
        "role": "tool",
        "tool_call_id": entry.result.call_id,
        "name": entry.result.tool_name,
        "content": stub,
        "is_error": entry.result.outcome != "succeeded",
    }


def superseded_questions(entries: Sequence[SessionEntry]) -> frozenset[EntryId]:
    """The questions a fold leaves out because they were never answered and the user moved on.

    A question is unanswered when no Assistant Entry follows it before the next question: its
    turn failed, or was cancelled, before the model answered. The last question of the entries
    is the one being answered, or the newest asked, and is never left out. The unanswered
    question directly before it is the turn that one continues, so it stays; one that another
    question came after is left out. Every fold of a Session's history applies this one rule.
    """
    last_question = next(
        (entry for entry in reversed(entries) if isinstance(entry, UserMessageEntry)), None
    )
    superseded: set[EntryId] = set()
    pending: UserMessageEntry | None = None
    for entry in entries:
        if entry is last_question:
            break
        if isinstance(entry, UserMessageEntry):
            if pending is not None:
                superseded.add(pending.entry_id)
            pending = entry
        elif isinstance(entry, AssistantMessageEntry):
            pending = None
    return frozenset(superseded)


def _delivery_warning_invalidated_ids(entries: Sequence[SessionEntry]) -> set[EntryId]:
    """Assistant entries whose ``thinking_blocks`` are invalidated by a skipped DeliveryWarning.

    When a ``DeliveryWarningEntry`` is followed by a later ``AssistantMessageEntry``, the
    ephemeral repair envelope that stood between them is absent from subsequent folds:
    1. The immediately following assistant turn was generated over that now-absent envelope.
    2. The immediately preceding assistant turn (when no user/tool/control message separates
       them) now sits back-to-back with the revision assistant turn, so merging adjacent
       assistant turns would alter its content.
    A pending trailing warning (no following assistant yet) leaves earlier turns intact.
    """
    invalidated: set[EntryId] = set()
    last_emitted_assistant: EntryId | None = None
    for index, entry in enumerate(entries):
        if isinstance(entry, AssistantMessageEntry):
            last_emitted_assistant = entry.entry_id
        elif isinstance(entry, UserMessageEntry | ToolResultMessageEntry | ControlMessageEntry):
            last_emitted_assistant = None
        elif isinstance(entry, DeliveryWarningEntry):
            next_pair = next(
                (
                    (later_index, later)
                    for later_index, later in enumerate(entries[index + 1 :], start=index + 1)
                    if isinstance(later, AssistantMessageEntry)
                ),
                None,
            )
            if next_pair is None:
                continue
            next_index, next_assistant = next_pair
            invalidated.add(next_assistant.entry_id)
            if last_emitted_assistant is not None:
                # Only if nothing non-warning sits between this warning and next_assistant.
                intervening = any(
                    isinstance(
                        between,
                        UserMessageEntry | ToolResultMessageEntry | ControlMessageEntry,
                    )
                    for between in entries[index + 1 : next_index]
                )
                if not intervening:
                    invalidated.add(last_emitted_assistant)
    return invalidated


def _ephemeral_image_invalidated_ids(entries: Sequence[SessionEntry]) -> set[EntryId]:
    """Assistant entries from an earlier Run whose user turn carried ephemeral ``query_images``.

    While that Run is still active (no subsequent Run-starting ``UserMessageEntry`` has
    arrived), ``ContextAssembler`` still attaches ``query_images`` onto its user turn so
    thinking blocks stay valid. Once a follow-up Run begins (a later ``UserMessageEntry``
    with ``origin != "child_notification"``), the earlier user turn replays as plain text
    without pixels, invalidating every assistant turn produced during that earlier Run.
    """
    run_starts = [
        index
        for index, entry in enumerate(entries)
        if isinstance(entry, UserMessageEntry) and entry.origin != "child_notification"
    ]
    if len(run_starts) < 2:
        return set()
    invalidated: set[EntryId] = set()
    for pos, start_index in enumerate(run_starts[:-1]):
        user_entry = entries[start_index]
        if not (isinstance(user_entry, UserMessageEntry) and user_entry.has_ephemeral_images):
            continue
        end_index = run_starts[pos + 1]
        for entry in entries[start_index + 1 : end_index]:
            if isinstance(entry, AssistantMessageEntry):
                invalidated.add(entry.entry_id)
    return invalidated


def _superseded_invalidated_ids(
    entries: Sequence[SessionEntry], superseded: frozenset[EntryId]
) -> set[EntryId]:
    """Assistant entries whose preceding unanswered UserMessageEntry was later dropped."""
    if not superseded:
        return set()
    invalidated: set[EntryId] = set()
    saw_dropped_predecessor = False
    turn_lost_predecessor = False
    for entry in entries:
        if isinstance(entry, UserMessageEntry):
            if entry.entry_id in superseded:
                saw_dropped_predecessor = True
            else:
                turn_lost_predecessor = saw_dropped_predecessor
                saw_dropped_predecessor = False
        elif isinstance(entry, AssistantMessageEntry) and turn_lost_predecessor:
            invalidated.add(entry.entry_id)
    return invalidated


def _invalidated_thinking_entry_ids(
    entries: Sequence[SessionEntry],
    retained: Sequence[SessionEntry],
    projection: object | None,
) -> frozenset[EntryId]:
    """Retained assistant entries whose prefix was rewritten by ``projection``.

    - Tier-2 summary compaction (``projection.summary is not None``): every retained
      assistant entry that existed before the summary's ``CompactionEntry`` had its
      prefix replaced by the summary. Assistants generated after that ``CompactionEntry``
      already saw the summary and keep their thinking blocks.
    - Tier-1 micro-compaction (``projection.elided_entry_ids``): every retained assistant
      entry appearing strictly after the earliest elided ``ToolResultMessageEntry`` and
      before the active projection's ``CompactionEntry`` had an earlier tool result
      rewritten. Assistants before the earliest elision and assistants generated after the
      ``CompactionEntry`` keep their thinking blocks.
    """
    if not isinstance(projection, ContextProjection):
        return frozenset()
    invalidated: set[EntryId] = set()
    if projection.summary is not None:
        summary_cut = next(
            (
                index
                for index, entry in enumerate(entries)
                if isinstance(entry, CompactionEntry)
                and entry.summary is not None
                and entry.covered_through_sequence == projection.covered_through_sequence
            ),
            len(entries),
        )
        pre_summary_ids = {entry.entry_id for entry in entries[:summary_cut]}
        for entry in retained:
            if isinstance(entry, AssistantMessageEntry) and entry.entry_id in pre_summary_ids:
                invalidated.add(entry.entry_id)
        # When Tier-2 compaction covered the active Run's own UserMessageEntry (no retained
        # UserMessageEntry precedes ``summary_cut``), ``ContextAssembler._stating_the_question``
        # injected a synthetic restated question after the summary for the remainder of that
        # Run. Once a follow-up Run appends a post-summary UserMessageEntry, that synthetic
        # question disappears, invalidating every assistant turn strictly before it.
        has_pre_summary_user = any(
            isinstance(entry, UserMessageEntry)
            and entry.origin != "child_notification"
            and entry.entry_id in pre_summary_ids
            for entry in retained
        )
        if not has_pre_summary_user:
            first_post_summary_user = next(
                (
                    index
                    for index, entry in enumerate(retained)
                    if isinstance(entry, UserMessageEntry)
                    and entry.origin != "child_notification"
                    and entry.entry_id not in pre_summary_ids
                ),
                None,
            )
            if first_post_summary_user is not None:
                for entry in retained[:first_post_summary_user]:
                    if isinstance(entry, AssistantMessageEntry):
                        invalidated.add(entry.entry_id)
    elided = frozenset(projection.elided_entry_ids)
    if elided:
        elision_cut = next(
            (
                index
                for index, entry in enumerate(entries)
                if isinstance(entry, CompactionEntry)
                and entry.projection_id == projection.projection_id
            ),
            len(entries),
        )
        pre_elision_ids = {entry.entry_id for entry in entries[:elision_cut]}
        seen_elision = False
        for entry in retained:
            if isinstance(entry, ToolResultMessageEntry) and entry.entry_id in elided:
                seen_elision = True
            elif (
                seen_elision
                and isinstance(entry, AssistantMessageEntry)
                and entry.entry_id in pre_elision_ids
            ):
                invalidated.add(entry.entry_id)
    return frozenset(invalidated)


def fold_entries(
    entries: Sequence[SessionEntry],
    *,
    elided: frozenset[EntryId] = frozenset(),
    include_run_context: bool = True,
    strip_thinking_for: frozenset[EntryId] = frozenset(),
) -> list[dict[str, Any]]:
    """Fold ordered non-projection entries into model-context messages.

    Compaction entries are audit facts, not chronological messages. The active
    projection is materialized once by ``project_session_messages`` before its
    retained suffix. A question that was never answered and that a later question
    followed is not history (see ``superseded_questions``) and is left out.

    ``include_run_context`` defaults to ``True`` so live requests replay each Run's
    persisted ``<run_context>`` byte-for-byte for prefix caching. The compaction
    summarizer passes ``False`` so transient clocks, notes sizes, and recalled
    Profile Memory snapshots are never baked into permanent compaction summaries.
    """
    superseded = superseded_questions(entries)
    strip_ids = (
        set(strip_thinking_for)
        | _delivery_warning_invalidated_ids(entries)
        | _superseded_invalidated_ids(entries, superseded)
        | _ephemeral_image_invalidated_ids(entries)
    )
    messages: list[dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, UserMessageEntry):
            if entry.entry_id in superseded:
                continue
            content = (
                f"{entry.content}\n\n{entry.run_context}"
                if include_run_context and entry.run_context and isinstance(entry.content, str)
                else entry.content
            )
            messages.append({"role": "user", "content": content})
        elif isinstance(entry, AssistantMessageEntry):
            messages.append(
                fold_assistant_message(entry, strip_thinking=entry.entry_id in strip_ids)
            )
        elif isinstance(entry, ToolResultMessageEntry):
            if entry.entry_id in elided:
                messages.append(fold_elided_tool_message(entry))
            else:
                messages.append(fold_tool_message(entry))
        elif isinstance(entry, ControlMessageEntry):
            messages.append({"role": "user", "content": entry.content})
        elif isinstance(entry, DeliveryWarningEntry):
            # The warning is delivery/audit evidence, not a conversation turn. The next
            # request carries it as an append-only repair envelope (request-only).
            continue
        elif isinstance(entry, CompactionEntry):
            continue
    return messages


def project_session_messages(
    entries: Sequence[SessionEntry],
    projection: object | None,
    *,
    re_readable_handles: bool = True,
) -> list[dict[str, Any]]:
    """Materialize one active summary before its retained non-compaction suffix."""
    retained = retained_session_entries(entries, projection)
    messages: list[dict[str, Any]] = []
    if isinstance(projection, ContextProjection) and projection.summary is not None:
        messages.append(
            {
                "role": "user",
                "content": render_compaction_summary(
                    projection.summary, re_readable_handles=re_readable_handles
                ),
            }
        )
    elided = (
        frozenset(projection.elided_entry_ids)
        if isinstance(projection, ContextProjection) and projection.elided_entry_ids
        else frozenset()
    )
    strip_thinking_for = _invalidated_thinking_entry_ids(entries, retained, projection)
    messages.extend(fold_entries(retained, elided=elided, strip_thinking_for=strip_thinking_for))
    return messages


def retained_session_entries(
    entries: Sequence[SessionEntry], projection: object | None
) -> Sequence[SessionEntry]:
    """Select the exact immutable suffix used by the model-facing projection."""
    if projection is None:
        return entries
    from dlightrag.engine.agent.session.projection import (
        ContextProjection,
        projection_source_digest,
    )

    if not isinstance(projection, ContextProjection):
        raise TypeError("active projection must be a ContextProjection")
    branch_entries = [entry for entry in entries if not isinstance(entry, CompactionEntry)]
    if projection.covered_through_entry_id is not None:
        covered_index = next(
            (
                index
                for index, entry in enumerate(branch_entries)
                if entry.entry_id == projection.covered_through_entry_id
            ),
            None,
        )
        if covered_index is None:
            raise ValueError("active projection does not belong to this branch")
        digest = projection_source_digest(
            [entry.entry_id for entry in branch_entries[: covered_index + 1]]
        )
        if digest != projection.source_digest:
            raise ValueError("active projection source branch digest changed")
        if projection.first_retained_entry_id is None:
            retained = branch_entries[covered_index + 1 :]
        else:
            retained_index = next(
                (
                    index
                    for index, entry in enumerate(branch_entries)
                    if entry.entry_id == projection.first_retained_entry_id
                ),
                None,
            )
            if retained_index is None or retained_index <= covered_index:
                raise ValueError("active projection retained Head is not on this branch")
            retained = branch_entries[retained_index:]
    else:
        retained = [
            entry
            for entry in branch_entries
            if entry.sequence >= projection.first_retained_sequence
        ]
    return retained


def compaction_starts(entries: Sequence[SessionEntry]) -> tuple[int, ...]:
    """Return the entry indexes where a whole unit of history begins.

    A unit is a turn's question (a User or Control Entry that no tool call is open at) or an
    assistant's tool exchange, which starts at an assistant entry that carries tool calls and ends
    after the effect-result entries that answer them. Validation-result entries without an intent
    still belong to their preceding exchange, and a User Entry never falls inside a batch of
    calls: it is a boundary only where every call before it has its result.

    A conversation answered without tools has only the first kind of start, and a long Run
    inside one turn has only the second; a conversation of both is cut at either.
    """
    starts: list[int] = []
    open_calls = 0
    for index, entry in enumerate(entries):
        if isinstance(entry, AssistantMessageEntry):
            if entry.tool_calls:
                if open_calls == 0:
                    starts.append(index)
                open_calls += len(entry.tool_calls)
        elif isinstance(entry, ToolResultMessageEntry):
            open_calls = max(0, open_calls - 1)
        elif isinstance(entry, UserMessageEntry | ControlMessageEntry) and open_calls == 0:
            starts.append(index)
    return tuple(starts)


def select_compaction_boundary(
    entries: Sequence[SessionEntry],
    *,
    retained_tail_tokens: int,
    elided: frozenset[EntryId] = frozenset(),
) -> int:
    """Return the first retained entry index targeting the tail budget.

    Walks units newest-first (``compaction_starts``) and keeps whole ones: an assistant's tool
    calls are never split from their results. When the budget cannot keep any complete unit, only
    the single newest unit is retained, and when the tail already fits the budget the boundary is
    the first entry. The question still being answered is always retained and spends the budget.
    """
    if retained_tail_tokens < 0:
        raise ValueError("retained_tail_tokens cannot be negative")
    resolved_starts = compaction_starts(entries)
    if not resolved_starts:
        return 0
    boundaries = (*resolved_starts, len(entries))
    retained_start = resolved_starts[-1]
    newest = entries[resolved_starts[-1] :]
    remaining = retained_tail_tokens - estimate_messages_tokens(fold_entries(newest, elided=elided))
    if remaining < 0:
        return resolved_starts[-1]
    for position in reversed(range(len(resolved_starts) - 1)):
        exchange = entries[boundaries[position] : boundaries[position + 1]]
        remaining -= estimate_messages_tokens(fold_entries(exchange, elided=elided))
        if remaining < 0:
            break
        retained_start = resolved_starts[position]
    return retained_start


class WorkingContextProjection:
    """Every assistant/tool exchange one session produced, in order to replay.

    An exchange travels whole, provider-native state included. Reasoning is
    valid only as an unmodified replay: DeepSeek requires every previous turn's
    ``reasoning_content`` back on any request that carries tools and rejects a
    partial history with HTTP 400, and Gemini signs thoughts that must come back
    exactly as received. Bounding the request is the compaction boundary's
    job, where whole exchanges are replaced by one summary; stripping state from
    an exchange that is still replayed produces a history no provider ever sent.

    In the durable agent it is only a projection cache rebuilt from the active
    session graph before each provider call. In-process callers may append to it
    directly because they have no durable Session Repository.

    After a compaction the projection opens with the summary that replaced the
    covered prefix and whatever the harness puts back right after it, kept apart
    from the exchanges so a reader knows where that prefix ended.
    """

    def __init__(self) -> None:
        self._summary: dict[str, Any] | None = None
        self._put_back: list[dict[str, Any]] = []
        self._exchanges: list[list[dict[str, Any]]] = []

    @property
    def summary(self) -> dict[str, Any] | None:
        """The compaction summary this projection opens with, if one is active."""
        return self._summary

    @property
    def opening(self) -> list[dict[str, Any]]:
        """The summary and what follows it before the first exchange; empty without a summary."""
        return [] if self._summary is None else [self._summary, *self._put_back]

    def summarize(self, message: dict[str, Any], *put_back: dict[str, Any]) -> None:
        """Open the projection with the summary that replaced its covered prefix, then ``put_back``."""
        self._summary = message
        self._put_back = list(put_back)

    def record(self, exchange: list[dict[str, Any]]) -> None:
        self._exchanges.append(exchange)

    def canonical_json(self) -> dict[str, Any]:
        """Return the summary and every exchange, provider-native state included."""
        state: dict[str, Any] = {
            "exchanges": [[dict(message) for message in ex] for ex in self._exchanges]
        }
        if self._summary is not None:
            state["summary"] = dict(self._summary)
        if self._put_back:
            state["put_back"] = [dict(message) for message in self._put_back]
        return state

    @classmethod
    def from_canonical_json(cls, state: Mapping[str, Any]) -> WorkingContextProjection:
        """Rebuild a derived working projection from canonical exchanges."""
        exchanges = state.get("exchanges")
        if not isinstance(exchanges, Sequence):
            raise ValueError("working projection state has no exchanges")
        projection = cls()
        summary = state.get("summary")
        if isinstance(summary, Mapping):
            projection._summary = dict(cast(Mapping[str, Any], summary))
        projection._put_back = [
            dict(cast(Mapping[str, Any], message))
            for message in cast(Sequence[Any], state.get("put_back") or ())
        ]
        projection._exchanges = [
            [dict(cast(Mapping[str, Any], message)) for message in cast(Sequence[Any], exchange)]
            for exchange in exchanges
        ]
        return projection

    def messages(self) -> list[dict[str, Any]]:
        """Return the opening and every exchange verbatim, provider-native state included."""
        messages = self.opening
        for exchange in self._exchanges:
            messages.extend(exchange)
        return messages


__all__ = [
    "PriorTurns",
    "WorkingContextProjection",
    "compaction_starts",
    "fold_assistant_message",
    "fold_elided_tool_message",
    "fold_entries",
    "fold_tool_call",
    "fold_tool_message",
    "project_session_messages",
    "select_compaction_boundary",
    "superseded_questions",
]
