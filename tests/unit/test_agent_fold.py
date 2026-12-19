# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Semantic Entry fold and complete exchange boundaries."""

import json
from datetime import UTC, datetime
from typing import Any

from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    ControlMessageEntry,
    DeliveryWarningEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import (
    WorkingContextProjection,
    compaction_starts,
    fold_assistant_message,
    fold_entries,
    project_session_messages,
    select_compaction_boundary,
    superseded_questions,
)
from dlightrag.engine.agent.session.ids import EntryId, IntentId, ProjectionId, SessionId
from dlightrag.engine.agent.session.projection import (
    CompactionSummary,
    ContextProjection,
    projection_source_digest,
)
from dlightrag.engine.ai.messages import ToolCall


def _now():
    return datetime.now(UTC)


def _result(session_id: SessionId, call_id: str, source: int) -> ToolResultMessageEntry:
    return ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        result=ToolResultEntry.text(
            tool_name="lookup", call_id=call_id, outcome="succeeded", text=f"result {source}"
        ),
        intent_id=IntentId.new(),
        source_index=source,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="never",
        attempt_id=None,
        effective_input_digest="b" * 64,
    )


def test_a_replayed_turn_carries_its_provider_state_in_one_key_order() -> None:
    """A Run holds provider state in the provider's order, a reload in jsonb's order."""
    session_id, entry_id = SessionId.new(), EntryId.new()

    def turn(provider_state: dict[str, object]) -> AssistantMessageEntry:
        return AssistantMessageEntry(
            entry_id=entry_id,
            session_id=session_id,
            timestamp=datetime(2026, 9, 30, tzinfo=UTC),
            content="answer",
            stop_reason="stop",
            provider_state=provider_state,
        )

    in_memory = turn(
        {"reasoning_details": [{"type": "reasoning.text", "text": "t", "format": "x"}], "a": 1}
    )
    reloaded = turn(
        {"a": 1, "reasoning_details": [{"text": "t", "type": "reasoning.text", "format": "x"}]}
    )

    assert json.dumps(fold_assistant_message(in_memory)) == json.dumps(
        fold_assistant_message(reloaded)
    )


def test_fold_projects_only_conversation_semantics_in_source_order() -> None:
    session_id = SessionId.new()
    entries = (
        UserMessageEntry(
            entry_id=EntryId.new(), session_id=session_id, timestamp=_now(), content="question"
        ),
        AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            content="",
            stop_reason="tool_use",
            tool_calls=(ToolCall("c1", "lookup", {"value": "x"}),),
        ),
        _result(session_id, "c1", 0),
        ControlMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            control_id="s1",
            content="correct",
        ),
        CompactionEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            projection_id=ProjectionId.new(),
            summary=None,
            covered_through_sequence=0,
            first_retained_sequence=1,
        ),
    )
    messages = fold_entries(entries)
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert messages[2]["tool_call_id"] == "c1"
    assert messages[3]["content"] == "correct"


_SESSION = SessionId.new()


def _asked(content: str) -> UserMessageEntry:
    return UserMessageEntry(
        entry_id=EntryId.new(), session_id=_SESSION, timestamp=_now(), content=content
    )


def _answered(content: str) -> AssistantMessageEntry:
    return AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=_SESSION,
        timestamp=_now(),
        content=content,
        stop_reason="stop",
    )


def _said(entries: list[Any]) -> list[str]:
    return [message["content"] for message in fold_entries(entries)]


def test_a_question_nothing_answered_is_left_out_once_another_turn_followed_it() -> None:
    lost, answered, answer, asked_again, current = (
        _asked("lost"),
        _asked("answered"),
        _answered("an answer"),
        _asked("asked again"),
        _asked("current"),
    )
    entries = [lost, answered, answer, asked_again, current]

    assert superseded_questions(entries) == {lost.entry_id}
    assert _said(entries) == ["answered", "an answer", "asked again", "current"]


def test_the_question_directly_before_the_current_one_is_the_turn_it_continues() -> None:
    answered, answer, continued, current = (
        _asked("answered"),
        _answered("an answer"),
        _asked("continued"),
        _asked("current"),
    )

    assert superseded_questions([answered, answer, continued, current]) == frozenset()
    assert _said([answered, answer, continued, current]) == [
        "answered",
        "an answer",
        "continued",
        "current",
    ]


def test_several_unanswered_questions_in_a_row_keep_only_the_last_before_the_current() -> None:
    first, second, third, current = _asked("1"), _asked("2"), _asked("3"), _asked("current")

    assert superseded_questions([first, second, third, current]) == {
        first.entry_id,
        second.entry_id,
    }
    assert _said([first, second, third, current]) == ["3", "current"]


def test_the_newest_question_is_never_left_out_whether_or_not_it_is_answered() -> None:
    """A fold before the next question is asked, as routing's is, keeps the turn it ends on."""
    answered, answer, failed = _asked("answered"), _answered("an answer"), _asked("failed")

    assert _said([answered, answer, failed]) == ["answered", "an answer", "failed"]
    assert _said([failed]) == ["failed"]


def test_work_after_the_current_question_does_not_make_an_earlier_one_current() -> None:
    """An Operation's own turns follow its question; the unanswered one before still goes."""
    lost, current = _asked("lost"), _asked("current")
    working = [lost, _asked("lost again"), current, _answered("calling a tool")]

    assert _said(working) == ["lost again", "current", "calling a tool"]
    assert superseded_questions([lost, current, _answered("done")]) == frozenset()


def test_a_failed_question_is_judged_over_what_an_active_projection_retains() -> None:
    first, answer = _asked("first"), _answered("first answer")
    lost, lost_again, current = _asked("lost"), _asked("lost again"), _asked("current")
    entries = [first, answer, lost, lost_again, current]
    summary = CompactionSummary(goal="Keep the decision.").canonical_json()

    def projection(through: Any, retained: Any) -> ContextProjection:
        return ContextProjection(
            projection_id=ProjectionId.new(),
            first_retained_sequence=2,
            covered_through_sequence=1,
            summary=summary,
            covered_through_entry_id=through.entry_id,
            first_retained_entry_id=retained.entry_id,
            source_digest=projection_source_digest(
                [entry.entry_id for entry in entries[: entries.index(through) + 1]]
            ),
        )

    covering_the_answer = project_session_messages(entries, projection(answer, lost))
    assert [message["content"] for message in covering_the_answer[1:]] == [
        "lost again",
        "current",
    ]
    covering_the_lost = project_session_messages(entries, projection(lost, lost_again))
    assert [message["content"] for message in covering_the_lost[1:]] == [
        "lost again",
        "current",
    ]
    assert covering_the_answer[0]["content"] == covering_the_lost[0]["content"]


def test_exchange_boundaries_never_split_assistant_from_ordered_results() -> None:
    session_id = SessionId.new()
    entries = (
        UserMessageEntry(
            entry_id=EntryId.new(), session_id=session_id, timestamp=_now(), content="question"
        ),
        AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            content="",
            stop_reason="tool_use",
            tool_calls=(
                ToolCall("c1", "lookup", {"value": "x"}),
                ToolCall("c2", "lookup", {"value": "y"}),
            ),
        ),
        _result(session_id, "c1", 0),
        _result(session_id, "c2", 1),
    )
    assert compaction_starts(entries) == (0, 1)
    assert select_compaction_boundary(entries, retained_tail_tokens=0) == 1


def _asked_at(session_id: SessionId, text: str) -> UserMessageEntry:
    return UserMessageEntry(
        entry_id=EntryId.new(), session_id=session_id, timestamp=_now(), content=text
    )


def _says_at(session_id: SessionId, text: str, *calls: ToolCall) -> AssistantMessageEntry:
    return AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        content=text,
        stop_reason="tool_use" if calls else "stop",
        tool_calls=tuple(calls),
    )


def test_a_conversation_answered_without_tools_is_cut_at_a_turns_question() -> None:
    """No assistant entry carries a call, yet the conversation has boundaries: each question."""
    sid = SessionId.new()
    words = "restated " * 400
    entries = (
        _asked_at(sid, "first"),
        _says_at(sid, words),
        _asked_at(sid, "second"),
        _says_at(sid, words),
        _asked_at(sid, "third"),
    )

    assert compaction_starts(entries) == (0, 2, 4)
    # Room for the last question and one turn before it: the first turn is what is summarized.
    assert select_compaction_boundary(entries, retained_tail_tokens=1_200) == 2
    # Room for all of it: nothing is covered. Room for none: only the question being answered stays.
    assert select_compaction_boundary(entries, retained_tail_tokens=100_000) == 0
    assert select_compaction_boundary(entries, retained_tail_tokens=0) == 4


def test_a_conversation_of_both_kinds_is_cut_at_a_question_or_at_an_exchange() -> None:
    sid = SessionId.new()
    words = "restated " * 400
    entries = (
        _asked_at(sid, "searches"),
        _says_at(sid, "", ToolCall("c1", "lookup", {"value": "x"})),
        _result(sid, "c1", 0),
        _says_at(sid, "found it"),
        _asked_at(sid, "restate"),
        _says_at(sid, words),
        _asked_at(sid, "searches again"),
        _says_at(sid, "", ToolCall("c2", "lookup", {"value": "y"})),
        _result(sid, "c2", 0),
    )

    assert compaction_starts(entries) == (0, 1, 4, 6, 7)
    # Whatever the budget, a tool call stays with its result.
    for budget in (0, 50, 500, 1_200, 100_000):
        boundary = select_compaction_boundary(entries, retained_tail_tokens=budget)
        assert boundary in compaction_starts(entries)
        assert not isinstance(entries[boundary], ToolResultMessageEntry)


def test_a_question_that_arrives_inside_a_batch_of_calls_is_not_a_boundary() -> None:
    """A steer or a follow-up can be stored between a call and its result; it does not split them."""
    sid = SessionId.new()
    entries = (
        _asked_at(sid, "question"),
        _says_at(
            sid,
            "",
            ToolCall("c1", "lookup", {"value": "x"}),
            ToolCall("c2", "lookup", {"value": "y"}),
        ),
        _result(sid, "c1", 0),
        _asked_at(sid, "while that ran"),
        _result(sid, "c2", 1),
        _asked_at(sid, "afterwards"),
    )

    assert compaction_starts(entries) == (0, 1, 5)


def test_projection_is_bound_to_physical_branch_entry_identity() -> None:
    session_id = SessionId.new()
    user = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        sequence=1,
        content="old",
    )
    assistant = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        sequence=2,
        content="new",
        stop_reason="stop",
    )
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        covered_through_sequence=1,
        first_retained_sequence=2,
        covered_through_entry_id=user.entry_id,
        first_retained_entry_id=assistant.entry_id,
        source_digest=projection_source_digest([user.entry_id]),
        summary=CompactionSummary(goal="summary").canonical_json(),
    )
    messages = project_session_messages((user, assistant), projection)
    assert messages[-1]["content"] == "new"


def test_working_projection_replays_signed_state_without_filtering() -> None:
    """Every exchange is replayed verbatim, however much history precedes it.

    DeepSeek requires every previous turn's ``reasoning_content`` back on a
    request that carries tools and rejects a partial history with HTTP 400, and
    Gemini signs its thoughts. A projection that drops either produces a
    history no provider ever sent, so bounding is the compaction boundary's job.
    """

    def signed_state(index: int) -> dict[str, object]:
        if index % 2:
            return {"reasoning_content": f"thinking {index}"}
        return {
            "interaction_steps": [
                {"signature": f"sig-{index}", "type": "thought"},
                {"arguments": {}, "id": f"c{index}", "name": "lookup", "type": "function_call"},
            ]
        }

    projection = WorkingContextProjection()
    for index in range(4):
        projection.record(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"c{index}",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                    "provider_state": signed_state(index),
                },
                {"role": "tool", "tool_call_id": f"c{index}", "content": "result"},
            ]
        )

    assistants = [
        message for message in projection.messages() if message.get("role") == "assistant"
    ]
    assert [message["provider_state"] for message in assistants] == [
        signed_state(index) for index in range(4)
    ]


def test_working_projection_round_trips_signed_state_through_canonical_json() -> None:
    state = {
        "exchanges": [
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function"}],
                    "provider_state": {
                        "interaction_steps": [{"signature": "sig", "type": "thought"}]
                    },
                }
            ]
        ]
    }
    projection = WorkingContextProjection.from_canonical_json(state)

    assert projection.messages() == state["exchanges"][0]
    assert projection.canonical_json() == state


def test_a_delivery_warning_is_not_folded_into_the_model_transcript() -> None:
    session_id = SessionId.new()
    answer = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        content="the answer",
        stop_reason="stop",
    )
    warning = DeliveryWarningEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        parent_entry_id=answer.entry_id,
        operation_id="op",
        attempt=1,
        findings=("not read: references/gate-audit.md (before delivery)",),
    )

    messages = fold_entries((answer, warning))

    assert [message["role"] for message in messages] == ["assistant"]
    assert messages[0]["content"] == "the answer"
