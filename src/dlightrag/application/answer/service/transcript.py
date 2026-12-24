# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a reader may read of a Run's transcript: the masking and projection of stored messages."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from dlightrag.application.answer.views.child_roster import stamp
from dlightrag.engine.agent.skill_protection import ReaderView, mask_reader_strings


def split_terms(text: str, *, loose: bool = False) -> tuple[str, ...]:
    """The words a search is for: a quoted phrase stays whole, and Han is read whole too.

    Chinese is written without spaces, so reading a run of Han as one word is what the reader
    typed; ``loose`` reads it per character instead, which asks for those characters in any order
    and is the second pass a reader gets when the words as written found nothing.
    """
    terms: list[str] = []
    for token in re.findall(r'"[^"]*"|\S+', text):
        phrase = token[1:-1].strip() if token.startswith('"') and token.endswith('"') else ""
        if phrase:
            terms.append(phrase)
        elif loose:
            terms.extend(re.findall(r"[0-9A-Za-z_]+|[\u3400-\u9fff]", token))
        else:
            terms.extend(re.findall(r"[0-9A-Za-z_]+|[\u3400-\u9fff]+", token))
    return tuple(dict.fromkeys(term for term in terms if term))[:8]


def _masked_argument_value(value: Any, reader: ReaderView) -> Any:
    """One stored Tool argument with every string inside it passed through the reader gate.

    An argument is the text the model itself wrote to a Tool — a ``write`` body, a heredoc, a
    document it asks a Tool to publish — so a protected document's words travel through
    arguments exactly as they travel through results. A JSON string is masked whole; a decoded
    object keeps its shape and only its string leaves change.
    """
    return mask_reader_strings(value, reader)


def _masked_tool_call(call: Mapping[str, Any], reader: ReaderView) -> dict[str, Any]:
    """One stored Tool call a reader may read: the call itself, its arguments masked."""
    projected = dict(call)
    for key in ("arguments", "argument_error"):
        if key in projected:
            projected[key] = _masked_argument_value(projected[key], reader)
    return projected


def masked_store_message(
    message: Mapping[str, Any],
    *,
    reader: ReaderView,
    mask_tool_arguments: bool = True,
) -> dict[str, Any]:
    """One store-projected message, shape untouched, with protected Skill text replaced.

    A tool result that came from a protected Skill's file carries the text a reader is shown in
    its place (``reader_text``, set where the Tool read the file): that replaces the whole result,
    so a card's short lines and table rows go with it (all but for an administrator's view, which
    is shown the result itself). Every other string goes through the
    fingerprint gate, which catches the same bytes arriving by any other road — a copy read
    back, a child agent's conclusion. A Tool call's arguments are text the Run wrote, so they are
    gated too: that is the road a heredoc or a ``publish_skill`` document takes to a reader.

    ``mask_tool_arguments=False`` is for the projections that never emit what a call was asked
    to do (they state its id, name and bounded subject alone): gating a field the reader cannot
    receive is work the reader pays for and never sees, and it is the largest share of a timeline
    page's masking. A projection that keeps the stored shape must leave this on.
    """
    projected = dict(message)
    shown = projected.pop("reader_text", None)
    # An administrator's view (``ReaderView.administrator``) is shown the result as the record
    # holds it; any other view is shown what the Tool marked.
    if isinstance(shown, str) and reader.withholds:
        projected["content"] = shown
    body = projected.get("content")
    if isinstance(body, str):
        projected["content"] = reader(body)
    calls = projected.get("tool_calls")
    if mask_tool_arguments and isinstance(calls, Sequence) and not isinstance(calls, (str, bytes)):
        projected["tool_calls"] = [
            _masked_tool_call(call, reader) if isinstance(call, Mapping) else call for call in calls
        ]
    facts = projected.get("facts")
    if facts is not None:
        projected["facts"] = mask_reader_strings(facts, reader)
    return projected


def without_reasoning(message: Mapping[str, Any]) -> dict[str, Any]:
    """One store-projected message with the private reasoning field left behind.

    The store projects an assistant entry's reasoning so the Inspector can draw it; a transcript
    tail is not that surface, and ``masked_store_message`` keeps a message's shape untouched, so
    the field is dropped here rather than travelling to a reader unmasked.
    """
    return {key: value for key, value in message.items() if key != "reasoning"}


def public_search_hit(hit: Mapping[str, Any], *, reader: ReaderView) -> dict[str, Any]:
    """One search hit as a reader sees it: the words in their neighbourhood.

    A result that is a protected Skill's text is searched by what a reader is shown in its place,
    so the neighbourhood is that and not the text; any other hit is masked where its words are a
    protected document's own text.
    """
    snippet = reader(str(hit["snippet"]))
    return {
        "sequence": int(hit["sequence"]),
        "role": str(hit["role"]),
        "snippet": snippet,
        # The words this message holds, so the pane that shows the matches has something to
        # show and something to mark. It is the neighbourhood the search already measured;
        # the whole message would be megabytes a Run.
        "content": snippet,
        **({"agent": str(hit["agent"])} if hit.get("agent") else {}),
        **({"agent_label": str(hit["agent_label"])} if hit.get("agent_label") else {}),
    }


#: The most reasoning text one public transcript message states.
#: The Inspector draws a step's thinking beside its words, not as a page of its own; a provider's
#: reasoning can run far longer than the answer it produces, so the reader edge bounds it. Slicing
#: is the bound: no marker is appended, because the reader is not told a truncation it cannot see.
PUBLIC_REASONING_MAX_CHARS = 4000


def public_transcript_message(
    message: Mapping[str, Any],
    *,
    tool_subjects: Mapping[str, str] | None = None,
    reader: ReaderView,
    include_reasoning: bool = False,
) -> dict[str, Any]:
    """Keep useful conversation/tool lineage; the model's reasoning only when asked for.

    A protected Skill's text reads as a placeholder: the trace says what the Run read without
    handing over its author's text (ADR 0046). The model's own transcript is untouched.

    ``include_reasoning`` is the Inspector activity page's surface alone: every other reader —
    child observation, the transcript tail, search, the step-search excerpt — states no reasoning.
    When it is asked for, the text is gated through the reader's masker (reasoning can quote a
    protected document the Run read) and bounded by ``PUBLIC_REASONING_MAX_CHARS``.
    """
    message = masked_store_message(
        message,
        reader=reader,
        # This projection states a call's id, name and bounded subject; what the call was asked
        # to do never leaves it, so gating the stored arguments would mask text no reader receives.
        mask_tool_arguments=False,
    )
    role = str(message.get("role") or "")
    projected: dict[str, Any] = {"role": role, "content": message.get("content") or ""}
    if message.get("agent") is not None:
        projected["agent"] = str(message["agent"])
    if message.get("agent_label") is not None:
        projected["agent_label"] = str(message["agent_label"])
    if "sequence" in message:
        projected["sequence"] = int(message["sequence"])
    # When the entry behind this message was written, which is what a client times a step by: a
    # tool's own time is the gap between the message that called it and the result's. A message
    # built from a request rather than a stored entry has no clock and says so by leaving it out.
    if message.get("at") is not None:
        projected["at"] = str(message["at"])
    if role == "assistant":
        tool_calls: list[dict[str, Any]] = []
        for call in message.get("tool_calls") or ():
            if not isinstance(call, Mapping):
                continue
            call_id = call.get("id")
            entry: dict[str, Any] = {
                "id": call_id,
                "name": call.get("name")
                or (
                    call.get("function", {}).get("name")
                    if isinstance(call.get("function"), Mapping)
                    else None
                ),
            }
            # The bounded label the Tool derived from one of its inputs (a command, query or path),
            # from the same event log; it is the Tool's own subject, never its raw argument or
            # result payload.
            subject = tool_subjects.get(str(call_id)) if tool_subjects and call_id else None
            if subject:
                entry["subject"] = subject
            tool_calls.append(entry)
        projected["tool_calls"] = tool_calls
        if include_reasoning:
            reasoning = str(message.get("reasoning") or "")
            if reasoning.strip():
                projected["reasoning"] = reader(reasoning)[:PUBLIC_REASONING_MAX_CHARS]
    if role == "tool":
        projected["tool_call_id"] = str(message.get("tool_call_id") or "")
        projected["name"] = str(message.get("name") or "")
        projected["is_error"] = bool(message.get("is_error"))
        # The facts a Tool reported are the bounded structure a step card states the call
        # with, so they travel beside the result text rather than inside it. Shape is kept
        # as stored: this projection only decides which message fields a reader sees.
        facts = message.get("facts")
        if isinstance(facts, Mapping):
            projected["facts"] = mask_reader_strings(dict(facts), reader)
    if role == "compaction":
        if isinstance(message.get("covered_through_sequence"), int):
            projected["covered_through_sequence"] = int(message["covered_through_sequence"])
        if isinstance(message.get("first_retained_sequence"), int):
            projected["first_retained_sequence"] = int(message["first_retained_sequence"])
    return projected


def public_transcript_entry_detail(
    message: Mapping[str, Any],
    *,
    reader: ReaderView,
) -> dict[str, Any]:
    """Full on-demand inspection view for one transcript entry, with ReaderView-masked tool arguments."""
    masked = masked_store_message(message, reader=reader, mask_tool_arguments=True)
    role = str(masked.get("role") or "")
    detail: dict[str, Any] = {
        "sequence": int(masked.get("sequence") or 0),
        "role": role,
        "content": str(masked.get("content") or ""),
    }
    if masked.get("at") is not None:
        detail["at"] = str(masked["at"])
    if role == "assistant":
        calls: list[dict[str, Any]] = []
        for call in masked.get("tool_calls") or ():
            if not isinstance(call, Mapping):
                continue
            fn = call.get("function") if isinstance(call.get("function"), Mapping) else None
            entry: dict[str, Any] = {
                "id": call.get("id"),
                "name": call.get("name") or (fn.get("name") if fn is not None else None),
                "arguments": call.get("arguments")
                if "arguments" in call
                else (fn.get("arguments") if fn is not None else None),
            }
            if call.get("argument_error") is not None:
                entry["argument_error"] = call["argument_error"]
            calls.append(entry)
        detail["tool_calls"] = calls
        reasoning = str(masked.get("reasoning") or "")
        if reasoning.strip():
            detail["reasoning"] = reader(reasoning)[:PUBLIC_REASONING_MAX_CHARS]
        if isinstance(masked.get("stop_reason"), str):
            detail["stop_reason"] = masked["stop_reason"]
        if isinstance(masked.get("usage"), Mapping):
            detail["usage"] = dict(masked["usage"])
        if masked.get("cost") is not None:
            detail["cost"] = masked["cost"]
    elif role == "tool":
        detail["tool_call_id"] = str(masked.get("tool_call_id") or "")
        detail["name"] = str(masked.get("name") or "")
        detail["is_error"] = bool(masked.get("is_error"))
        if isinstance(masked.get("facts"), Mapping):
            detail["facts"] = dict(masked["facts"])
    elif role == "compaction":
        if isinstance(masked.get("covered_through_sequence"), int):
            detail["covered_through_sequence"] = int(masked["covered_through_sequence"])
        if isinstance(masked.get("first_retained_sequence"), int):
            detail["first_retained_sequence"] = int(masked["first_retained_sequence"])
    return detail


def project_timeline_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    reader: ReaderView,
) -> dict[tuple[str, int], dict[str, Any]]:
    """One Run read's entries projected for the reader, keyed by ``(Session, sequence)``.

    The projection states the content a search row's excerpt and a finding's excerpt read, and no
    reasoning: the step search is the only step list a Run read draws, and a list states no
    reasoning (the Inspector activity page is that surface). A cold page's gate walks the loaded
    text, which is work the event loop must not carry while it also runs the Run being watched: the
    callers hand this to a thread. The projection itself is pure and touches no shared state beyond
    the masker's own thread-safe cache.
    """
    return {
        (str(message.get("session_id") or "").lower(), int(message.get("sequence") or 0)): (
            public_transcript_message(message, reader=reader)
        )
        for message in messages
    }


def project_activity_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tool_subjects: Mapping[str, str],
    reader: ReaderView,
) -> tuple[dict[str, Any], ...]:
    """One agent transcript page projected for the reader, oldest first.

    The activity page is the one transcript surface that states reasoning; it runs off the event
    loop for the same reason the Run read's projection does.
    """
    return tuple(
        public_transcript_message(
            message,
            tool_subjects=tool_subjects,
            reader=reader,
            include_reasoning=True,
        )
        for message in messages
    )


def tool_call_ids(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """The tool call ids one transcript page names, in order, deduped.

    Only ids the event log can answer for; the subjects join works on ids, so nothing else is needed.
    """
    ids: list[str] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or ():
            if isinstance(call, Mapping) and call.get("id"):
                call_id = str(call["id"])
                if call_id not in ids:
                    ids.append(call_id)
    return ids


def public_control_record(row: Mapping[str, Any], *, reader: ReaderView) -> dict[str, Any]:
    """One Child control a reader may read; its content is text a Run or a reader wrote."""
    content = reader(str(row.get("content") or ""))
    consumed_at = row.get("consumed_at")
    return {
        "control_sequence": int(row.get("control_sequence") or 0),
        "kind": str(row.get("kind") or ""),
        "content": content,
        "origin": str(row.get("origin") or ""),
        "consumed": bool(row.get("consumed") if "consumed" in row else consumed_at),
        "consumed_at": stamp(consumed_at),
        "created_at": stamp(row.get("created_at")),
        "operation_id": (str(row["operation_id"]) if row.get("operation_id") else None),
    }


def public_question_record(row: Mapping[str, Any], *, reader: ReaderView) -> dict[str, Any]:
    """One Child guidance question and its reply, gated like every other reader text."""
    question = reader(str(row.get("question") or ""))
    reply = row.get("reply")
    if isinstance(reply, str):
        reply = reader(reply)
    return {
        "request_id": str(row.get("request_id") or ""),
        "question": question,
        "status": str(row.get("status") or ""),
        "reply": reply,
        "reply_origin": row.get("reply_origin"),
        "expires_at": stamp(row.get("expires_at")),
        "created_at": stamp(row.get("created_at")),
    }
