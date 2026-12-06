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
    decode_entry_payload,
)
from dlightrag.engine.agent.session.fold import (
    WorkingContextProjection,
    conversation_messages,
    exchange_starts,
    fold_assistant_message,
    fold_entries,
    host_turn_starts,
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
from dlightrag.engine.ai.tokens import estimate_messages_tokens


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


def test_conversation_messages_leave_out_the_work_between_turns() -> None:
    image_question = [
        {"type": "text", "text": "and this one?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    messages = [
        {"role": "user", "content": "find me a video"},
        {
            "role": "assistant",
            "content": "Searching.",
            "tool_calls": [{"id": "call-1", "type": "function"}],
            "provider_state": {"opaque": 1},
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "search_web", "content": "x" * 50_000},
        {"role": "assistant", "content": "Here are three videos.", "provider_state": {"opaque": 2}},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": image_question},
    ]

    assert conversation_messages(messages) == [
        {"role": "user", "content": "find me a video"},
        {"role": "assistant", "content": "Here are three videos."},
        {"role": "user", "content": image_question},
    ]


def test_conversation_messages_keep_what_a_turn_viewed_on_the_question_it_answered() -> None:
    """Once tool work left Fast's history, a Fast follow-up after a Research turn sent
    none of the pixels that turn viewed. They are what the earlier answer saw, so they
    stay, as attachments of the question it answered; the question's words do not
    change."""
    page = {"resource_id": "res-1", "media_type": "image/png", "content_digest": "a" * 64}
    overview = {**page, "resource_id": "res-2"}

    def view(call_id: str, attachment: dict[str, str]) -> list[dict[str, object]]:
        return [
            {"role": "assistant", "content": "", "tool_calls": [{"id": call_id}]},
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": "a page",
                "attachments": [attachment],
            },
        ]

    messages = [
        {"role": "user", "content": "what does page 3 show?"},
        *view("call-1", page),
        *view("call-2", overview),
        {"role": "assistant", "content": "A rising revenue chart."},
        {"role": "user", "content": "and page 4?"},
        *view("call-3", page),
    ]

    conversation = conversation_messages(messages)

    assert conversation == [
        {"role": "user", "content": "what does page 3 show?", "attachments": [page, overview]},
        {"role": "assistant", "content": "A rising revenue chart."},
        # A turn that stopped before its answer still keeps what it viewed.
        {"role": "user", "content": "and page 4?", "attachments": [page]},
    ]
    # The Run hydrates the view's own copies, not the projection it was read from.
    assert conversation[0]["attachments"][0] is not page


def test_viewed_images_join_the_latest_user_message_and_never_an_empty_one() -> None:
    page = {"resource_id": "res-1", "media_type": "image/png", "content_digest": "a" * 64}
    tool = {"role": "tool", "tool_call_id": "call-1", "content": "a page", "attachments": [page]}

    # Viewed after an answer's words, the images still join the message it answered.
    assert conversation_messages(
        [
            {"role": "user", "content": "what does page 3 show?"},
            {"role": "assistant", "content": "Looking."},
            tool,
        ]
    ) == [
        {"role": "user", "content": "what does page 3 show?", "attachments": [page]},
        {"role": "assistant", "content": "Looking."},
    ]
    # With no user message before them, no empty turn is made to carry them.
    assert conversation_messages([tool, {"role": "assistant", "content": "Done."}]) == [
        {"role": "assistant", "content": "Done."}
    ]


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
    """A Research Operation's own turns follow its question; the unanswered one before still goes."""
    lost, current = _asked("lost"), _asked("current")
    working = [lost, _asked("lost again"), current, _answered("calling a tool")]

    assert _said(working) == ["lost again", "current", "calling a tool"]
    assert superseded_questions([lost, current, _answered("done")]) == frozenset()


def test_what_a_session_of_the_earlier_release_stored_folds_by_the_same_rule() -> None:
    """Host turns written before the rule carry an ``acceptance_id`` the fold no longer reads."""
    stored = [
        (UserMessageEntry, "user_message", {"content": "q1", "acceptance_id": "run-1"}),
        (
            AssistantMessageEntry,
            "assistant_message",
            {"content": "a1", "stop_reason": "stop", "acceptance_id": "run-1"},
        ),
        (UserMessageEntry, "user_message", {"content": "why (failed)", "acceptance_id": "run-2"}),
        (UserMessageEntry, "user_message", {"content": "try that again", "acceptance_id": "run-3"}),
    ]
    entries = [
        decode_entry_payload(
            entry_type=entry_type,
            entry_id=EntryId.new(),
            session_id=_SESSION,
            sequence=index,
            timestamp=_now(),
            payload=payload,
        )
        for index, (_, entry_type, payload) in enumerate(stored, start=1)
    ]

    assert _said(entries) == ["q1", "a1", "why (failed)", "try that again"]
    assert "acceptance_id" not in entries[0].canonical_payload()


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


def test_the_question_being_answered_does_not_spend_the_retained_tail() -> None:
    """Fast compacts before it answers, and the request it sends accounts for its question."""
    old_question, old_answer = _asked("old question " * 50), _answered("old answer " * 50)
    recent_question, recent_answer = _asked("recent " * 20), _answered("recent answer " * 20)
    current = _asked("the question being answered " * 40)
    entries = [old_question, old_answer, recent_question, recent_answer, current]
    starts = host_turn_starts(entries)
    exchange = estimate_messages_tokens(fold_entries([recent_question, recent_answer]))
    budget = exchange + 5

    assert select_compaction_boundary(entries, retained_tail_tokens=budget, starts=starts) == 4
    assert (
        select_compaction_boundary(
            entries, retained_tail_tokens=budget, starts=starts, count_open_question=False
        )
        == 2
    )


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
    assert exchange_starts(entries) == (1,)
    assert select_compaction_boundary(entries, retained_tail_tokens=0) == 1


def test_direct_host_turns_are_complete_compaction_exchanges() -> None:
    session_id = SessionId.new()
    entries = (
        UserMessageEntry(
            entry_id=EntryId.new(), session_id=session_id, timestamp=_now(), content="old"
        ),
        AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            content="answer",
            stop_reason="stop",
        ),
        UserMessageEntry(
            entry_id=EntryId.new(), session_id=session_id, timestamp=_now(), content="current"
        ),
    )

    starts = host_turn_starts(entries)
    assert starts == (0, 2)
    assert select_compaction_boundary(entries, retained_tail_tokens=0, starts=starts) == 2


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
