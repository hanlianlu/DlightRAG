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


def _bound_anthropic_thinking(tag: str) -> dict[str, Any]:
    return {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": "claude-sonnet-5-6",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {
            "thinking_blocks": [
                {"type": "thinking", "thinking": f"thought-{tag}", "signature": f"sig-{tag}"}
            ]
        },
    }


def _thinking_assistant(
    session_id: SessionId,
    *,
    sequence: int,
    text: str,
    tag: str,
    calls: tuple[ToolCall, ...] = (),
    provider_state: dict[str, Any] | None = None,
) -> AssistantMessageEntry:
    return AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        sequence=sequence,
        content=text,
        stop_reason="tool_use" if calls else "stop",
        tool_calls=calls,
        provider_state=(
            _bound_anthropic_thinking(tag) if provider_state is None else provider_state
        ),
    )


def _seq_result(
    session_id: SessionId, call_id: str, sequence: int, text: str = "ok"
) -> ToolResultMessageEntry:
    return ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_now(),
        sequence=sequence,
        result=ToolResultEntry.text(
            tool_name="read", call_id=call_id, outcome="succeeded", text=text
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=None,
        effective_input_digest="b" * 64,
    )


def test_strip_thinking_blocks_preserves_non_anthropic_replay_state() -> None:
    from dlightrag.engine.ai.replay import strip_thinking_blocks

    assert strip_thinking_blocks(_bound_anthropic_thinking("a")) is None
    assert strip_thinking_blocks({"thinking_blocks": [{"type": "thinking"}]}) is None
    deepseek = {
        "_dlightrag_replay": {"v": 2, "provider": "openai", "model": "deepseek-flash"},
        "payload": {"reasoning_content": "step-by-step"},
    }
    assert strip_thinking_blocks(deepseek) == deepseek
    gemini = {"interaction_steps": [{"type": "thought", "signature": "g-sig"}]}
    assert strip_thinking_blocks(gemini) == gemini


def test_micro_compaction_strips_thinking_only_on_pre_compaction_turns_after_elision() -> None:
    """Tier-1 micro-compaction rewrites earlier ToolResult payloads, so pre-compaction
    assistant turns strictly after the earliest elided result must drop thinking_blocks,
    while turns before the elision and turns generated after CompactionEntry keep them."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q"
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="t1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "LARGE1" * 300)
    a2 = _thinking_assistant(
        sid, sequence=4, text="t2", tag="2", calls=(ToolCall("c2", "read", {"path": "2"}),)
    )
    tr2 = _seq_result(sid, "c2", 5, "LARGE2" * 300)
    a3 = _thinking_assistant(
        sid, sequence=6, text="t3", tag="3", calls=(ToolCall("c3", "read", {"path": "3"}),)
    )
    tr3 = _seq_result(sid, "c3", 7, "recent tail")
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=1,
        covered_through_sequence=0,
        summary=None,
        elided_entry_ids=(tr1.entry_id, tr2.entry_id),
    )
    compaction = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=8,
        projection_id=projection.projection_id,
        summary=None,
        covered_through_sequence=0,
        first_retained_sequence=1,
    )
    a4 = _thinking_assistant(sid, sequence=9, text="t4", tag="4")

    messages = project_session_messages((u1, a1, tr1, a2, tr2, a3, tr3, compaction, a4), projection)
    assistants = {m["content"]: m for m in messages if m["role"] == "assistant"}

    # a1 precedes the earliest elided entry -> prefix unchanged -> keeps thinking_blocks.
    assert "provider_state" in assistants["t1"]
    # a2 and a3 follow tr1 (elided) and precede CompactionEntry -> stripped!
    assert "provider_state" not in assistants["t2"]
    assert "provider_state" not in assistants["t3"]
    # a4 was generated AFTER CompactionEntry (already saw elided stubs) -> keeps thinking_blocks!
    assert "provider_state" in assistants["t4"]


def test_summary_compaction_strips_thinking_on_retained_pre_compaction_turns_only() -> None:
    """Tier-2 summary compaction replaces earlier turns with a summary, invalidating
    thinking_blocks on retained pre-compaction turns while preserving post-compaction turns."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q"
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="t1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "old data")
    a2 = _thinking_assistant(
        sid, sequence=4, text="t2", tag="2", calls=(ToolCall("c2", "read", {"path": "2"}),)
    )
    tr2 = _seq_result(sid, "c2", 5, "retained data")
    summary_json = CompactionSummary(goal="Keep going.").canonical_json()
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=4,
        covered_through_sequence=3,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=projection_source_digest([u1.entry_id, a1.entry_id, tr1.entry_id]),
        summary=summary_json,
    )
    compaction = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=6,
        projection_id=projection.projection_id,
        summary=summary_json,
        covered_through_sequence=3,
        first_retained_sequence=4,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=projection.source_digest,
    )
    a3 = _thinking_assistant(sid, sequence=7, text="t3", tag="3")

    messages = project_session_messages((u1, a1, tr1, a2, tr2, compaction, a3), projection)
    assistants = {m["content"]: m for m in messages if m["role"] == "assistant"}

    # a2 was generated before summary compaction -> prefix rewritten -> stripped!
    assert "provider_state" not in assistants["t2"]
    # a3 was generated after summary compaction -> prefix matches -> keeps thinking_blocks!
    assert "provider_state" in assistants["t3"]


def test_answered_delivery_warning_strips_thinking_on_adjacent_repair_turns_only() -> None:
    """When a DeliveryWarningEntry is followed by a repair turn, its ephemeral repair envelope
    disappears from later folds, so the adjacent pre-warning and repair turns strip thinking_blocks
    while earlier and subsequent turns keep them."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q"
    )
    a0 = _thinking_assistant(
        sid, sequence=2, text="t0", tag="0", calls=(ToolCall("c0", "read", {"path": "0"}),)
    )
    tr0 = _seq_result(sid, "c0", 3, "ok")
    a1 = _thinking_assistant(sid, sequence=4, text="draft", tag="1")
    warning = DeliveryWarningEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=5,
        parent_entry_id=a1.entry_id,
        operation_id="op-1",
        attempt=1,
        findings=("not read: references/gate-audit.md",),
    )
    # While the warning is still pending (no repair turn yet), a1 keeps its thinking_blocks.
    pending_msgs = fold_entries((u1, a0, tr0, a1, warning))
    pending_asst = {m["content"]: m for m in pending_msgs if m["role"] == "assistant"}
    assert "provider_state" in pending_asst["t0"]
    assert "provider_state" in pending_asst["draft"]

    # Once the repair turn a2 runs and calls a tool, a1 and a2 strip thinking_blocks while a0 and a3 keep them.
    a2 = _thinking_assistant(
        sid, sequence=6, text="repair", tag="2", calls=(ToolCall("c2", "read", {"path": "2"}),)
    )
    tr2 = _seq_result(sid, "c2", 7, "audit read")
    a3 = _thinking_assistant(sid, sequence=8, text="final", tag="3")
    after_msgs = fold_entries((u1, a0, tr0, a1, warning, a2, tr2, a3))
    after_asst = {m["content"]: m for m in after_msgs if m["role"] == "assistant"}
    assert "provider_state" in after_asst["t0"]
    assert "provider_state" not in after_asst["draft"]
    assert "provider_state" not in after_asst["repair"]
    assert "provider_state" in after_asst["final"]


def test_superseded_question_strips_thinking_on_turn_that_lost_its_predecessor() -> None:
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="unanswered"
    )
    u2 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=2, content="retry"
    )
    a2 = _thinking_assistant(sid, sequence=3, text="ans2", tag="2")
    u3 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=4, content="next"
    )
    a3 = _thinking_assistant(sid, sequence=5, text="ans3", tag="3")

    # While u2 is still the newest question, u1 is kept, so a2 keeps its thinking_blocks.
    before_u3 = {m["content"]: m for m in fold_entries((u1, u2, a2)) if m["role"] == "assistant"}
    assert "provider_state" in before_u3["ans2"]

    # Once u3 arrives, u1 is dropped, invalidating a2's prefix (while a3 keeps its thinking_blocks).
    after_u3 = {
        m["content"]: m for m in fold_entries((u1, u2, a2, u3, a3)) if m["role"] == "assistant"
    }
    assert "provider_state" not in after_u3["ans2"]
    assert "provider_state" in after_u3["ans3"]


def test_micro_compaction_on_top_of_summary_compaction_preserves_intermediate_valid_thinking() -> (
    None
):
    """When Tier-1 micro-compaction later elides tool results after an earlier Tier-2 summary,
    pre-summary turns stay stripped, turns between the summary and the earliest elided result
    keep their thinking_blocks, turns between the elision and micro-compaction strip them, and
    turns after micro-compaction keep them."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q"
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="t1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "covered")
    a2 = _thinking_assistant(
        sid, sequence=4, text="t2", tag="2", calls=(ToolCall("c2", "read", {"path": "2"}),)
    )
    tr2 = _seq_result(sid, "c2", 5, "retained")
    summary_json = CompactionSummary(goal="Keep going.").canonical_json()
    digest = projection_source_digest([u1.entry_id, a1.entry_id, tr1.entry_id])
    ce_summary = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=6,
        projection_id=ProjectionId.new(),
        summary=summary_json,
        covered_through_sequence=3,
        first_retained_sequence=4,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=digest,
    )
    a3 = _thinking_assistant(
        sid, sequence=7, text="t3", tag="3", calls=(ToolCall("c3", "read", {"path": "3"}),)
    )
    tr3 = _seq_result(sid, "c3", 8, "LARGE" * 400)
    a4 = _thinking_assistant(
        sid, sequence=9, text="t4", tag="4", calls=(ToolCall("c4", "read", {"path": "4"}),)
    )
    tr4 = _seq_result(sid, "c4", 10, "recent")
    micro_proj = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=4,
        covered_through_sequence=3,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=digest,
        summary=summary_json,
        elided_entry_ids=(tr3.entry_id,),
    )
    ce_micro = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=11,
        projection_id=micro_proj.projection_id,
        summary=summary_json,
        covered_through_sequence=3,
        first_retained_sequence=4,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=digest,
    )
    a5 = _thinking_assistant(sid, sequence=12, text="t5", tag="5")

    messages = project_session_messages(
        (u1, a1, tr1, a2, tr2, ce_summary, a3, tr3, a4, tr4, ce_micro, a5),
        micro_proj,
    )
    assistants = {m["content"]: m for m in messages if m["role"] == "assistant"}
    assert "provider_state" not in assistants["t2"]
    assert "provider_state" in assistants["t3"]
    assert "provider_state" not in assistants["t4"]
    assert "provider_state" in assistants["t5"]


def _bound_claude4_thinking(model: str = "claude-opus-4-6") -> dict[str, Any]:
    return {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": model,
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {
            "thinking_blocks": [{"type": "thinking", "thinking": "c4", "signature": "sig-c4"}]
        },
    }


def _bound_openrouter_claude5_thinking(model: str = "anthropic/claude-fable-5.2") -> dict[str, Any]:
    return {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": model,
            "endpoint_fingerprint": "https://openrouter.ai/api/v1",
            "api_family": "chat_completion",
        },
        "payload": {
            "reasoning_details": [
                {"type": "reasoning.text", "text": "or-thought", "signature": "or-sig"}
            ]
        },
    }


def test_strip_thinking_blocks_gates_on_claude_5_and_handles_openrouter_reasoning_details() -> None:
    from dlightrag.engine.ai.replay import (
        requires_thinking_prefix_integrity,
        strip_thinking_blocks,
    )

    assert requires_thinking_prefix_integrity("claude-opus-5-6") is True
    assert requires_thinking_prefix_integrity("claude-fable-5-2") is True
    assert requires_thinking_prefix_integrity("anthropic/claude-opus-5.6") is True
    assert requires_thinking_prefix_integrity("anthropic/claude-fable-5.2") is True
    assert requires_thinking_prefix_integrity("anthropic.claude-sonnet-5-6-v1:0") is True
    assert requires_thinking_prefix_integrity("claude-opus-4-6") is False
    assert requires_thinking_prefix_integrity("claude-3-7-sonnet-20250219") is False
    assert requires_thinking_prefix_integrity("anthropic/claude-opus-4.6") is False
    assert requires_thinking_prefix_integrity("deepseek-flash") is False
    assert requires_thinking_prefix_integrity(None) is False

    # Claude 3.7 / 4.x bound envelopes are NEVER stripped (manual extended thinking needs them).
    c4 = _bound_claude4_thinking("claude-opus-4-6")
    c37 = _bound_claude4_thinking("claude-3-7-sonnet-20250219")
    assert strip_thinking_blocks(c4) == c4
    assert strip_thinking_blocks(c37) == c37

    # OpenRouter Claude 5+ signed reasoning_details ARE stripped; DeepSeek reasoning_details stay!
    assert strip_thinking_blocks(_bound_openrouter_claude5_thinking()) is None
    deepseek_with_details = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": "deepseek/deepseek-v4.1-flash",
            "endpoint_fingerprint": "https://openrouter.ai/api/v1",
            "api_family": "chat_completion",
        },
        "payload": {
            "reasoning_content": "step by step",
            "reasoning_details": [{"type": "reasoning.text", "text": "step by step"}],
        },
    }
    assert strip_thinking_blocks(deepseek_with_details) == deepseek_with_details

    # A Responses turn holds its reasoning among its native items, which go as a whole for Claude
    # 5+ and stay for every other model.
    replay = {"response_replay": {"v": 1, "items": [{"id": "rs-1", "type": "reasoning"}]}}
    responses_claude = {
        "_dlightrag_replay": {"v": 2, "model": "anthropic/claude-opus-5.6"},
        "payload": replay,
    }
    responses_other = {"_dlightrag_replay": {"v": 2, "model": "gpt-5.4"}, "payload": replay}
    assert strip_thinking_blocks(responses_claude) is None
    assert strip_thinking_blocks(responses_other) == responses_other


def test_micro_compaction_preserves_claude_4_thinking_and_strips_openrouter_claude_5() -> None:
    """Claude 4.x thinking_blocks stay intact across micro-compaction, while OpenRouter Claude 5+
    reasoning_details are stripped on turns strictly after the earliest elided tool result."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q"
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="t1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "LARGE" * 400)
    a2_c4 = _thinking_assistant(
        sid,
        sequence=4,
        text="t2_c4",
        tag="2",
        calls=(ToolCall("c2", "read", {"path": "2"}),),
        provider_state=_bound_claude4_thinking("claude-opus-4-6"),
    )
    tr2 = _seq_result(sid, "c2", 5, "ok")
    a3_or5 = _thinking_assistant(
        sid,
        sequence=6,
        text="t3_or5",
        tag="3",
        calls=(ToolCall("c3", "read", {"path": "3"}),),
        provider_state=_bound_openrouter_claude5_thinking("anthropic/claude-opus-5.6"),
    )
    tr3 = _seq_result(sid, "c3", 7, "tail")
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=1,
        covered_through_sequence=0,
        summary=None,
        elided_entry_ids=(tr1.entry_id,),
    )
    compaction = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=8,
        projection_id=projection.projection_id,
        summary=None,
        covered_through_sequence=0,
        first_retained_sequence=1,
    )

    messages = project_session_messages(
        (u1, a1, tr1, a2_c4, tr2, a3_or5, tr3, compaction), projection
    )
    assistants = {m["content"]: m for m in messages if m["role"] == "assistant"}
    assert "provider_state" in assistants["t2_c4"]
    assert "provider_state" not in assistants["t3_or5"]


def test_post_tier2_compaction_restated_question_invalidates_run1_turns_on_followup_run() -> None:
    """When Tier-2 summary compaction covered Run 1's UserMessageEntry, ContextAssembler restated
    Run 1's question right after the summary. Post-compaction Run 1 turns keep thinking while
    Run 1 is active, then strip it once Run 2 appends a post-summary UserMessageEntry."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=1, content="q1"
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="t1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "old")
    a2 = _thinking_assistant(
        sid, sequence=4, text="t2", tag="2", calls=(ToolCall("c2", "read", {"path": "2"}),)
    )
    tr2 = _seq_result(sid, "c2", 5, "retained")
    summary_json = CompactionSummary(goal="Finish q1.").canonical_json()
    digest = projection_source_digest([u1.entry_id, a1.entry_id, tr1.entry_id])
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=4,
        covered_through_sequence=3,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=digest,
        summary=summary_json,
    )
    ce = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=6,
        projection_id=projection.projection_id,
        summary=summary_json,
        covered_through_sequence=3,
        first_retained_sequence=4,
        covered_through_entry_id=tr1.entry_id,
        first_retained_entry_id=a2.entry_id,
        source_digest=digest,
    )
    a3 = _thinking_assistant(sid, sequence=7, text="t3_run1", tag="3")
    u_notif = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=8,
        content="Child finished.",
        origin="child_notification",
    )
    a4 = _thinking_assistant(sid, sequence=9, text="t4_run1_after_child", tag="4")

    # Still in Run 1 (no post-summary Run-starting UserMessageEntry): a3 and a4 keep thinking.
    run1_msgs = project_session_messages((u1, a1, tr1, a2, tr2, ce, a3, u_notif, a4), projection)
    run1_asst = {m["content"]: m for m in run1_msgs if m["role"] == "assistant"}
    assert "provider_state" not in run1_asst["t2"]
    assert "provider_state" in run1_asst["t3_run1"]
    assert "provider_state" in run1_asst["t4_run1_after_child"]

    # Run 2 arrives (u2): synthetic restated Q1 disappears, so a3 and a4 strip thinking while a5 keeps it.
    u2 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=10, content="q2"
    )
    a5 = _thinking_assistant(sid, sequence=11, text="t5_run2", tag="5")
    run2_msgs = project_session_messages(
        (u1, a1, tr1, a2, tr2, ce, a3, u_notif, a4, u2, a5), projection
    )
    run2_asst = {m["content"]: m for m in run2_msgs if m["role"] == "assistant"}
    assert "provider_state" not in run2_asst["t2"]
    assert "provider_state" not in run2_asst["t3_run1"]
    assert "provider_state" not in run2_asst["t4_run1_after_child"]
    assert "provider_state" in run2_asst["t5_run2"]


def test_cross_run_ephemeral_query_images_invalidates_prior_run_claude_5_thinking() -> None:
    """A Run whose UserMessageEntry had ephemeral query_images keeps Claude 5+ thinking while
    active, then strips it once a follow-up Run begins and those pixels are no longer replayed."""
    sid = SessionId.new()
    u1 = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=1,
        content="analyze this chart",
        has_ephemeral_images=True,
    )
    a1 = _thinking_assistant(
        sid, sequence=2, text="r1_step1", tag="1", calls=(ToolCall("c1", "read", {"path": "1"}),)
    )
    tr1 = _seq_result(sid, "c1", 3, "ok")
    u_notif = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=sid,
        timestamp=_now(),
        sequence=4,
        content="child done",
        origin="child_notification",
    )
    a2 = _thinking_assistant(
        sid,
        sequence=5,
        text="r1_final_or5",
        tag="2",
        provider_state=_bound_openrouter_claude5_thinking(),
    )
    a2_c4 = _thinking_assistant(
        sid,
        sequence=6,
        text="r1_c4",
        tag="c4",
        provider_state=_bound_claude4_thinking(),
    )

    # While still inside Run 1, query_images are still attached -> all turns keep thinking.
    in_run1 = {
        m["content"]: m
        for m in fold_entries((u1, a1, tr1, u_notif, a2, a2_c4))
        if m["role"] == "assistant"
    }
    assert "provider_state" in in_run1["r1_step1"]
    assert "provider_state" in in_run1["r1_final_or5"]
    assert "provider_state" in in_run1["r1_c4"]

    # Once Run 2 begins (u2), u1 replays without pixels -> Run 1's Claude 5+ turns strip thinking,
    # Claude 4.x stays untouched, and Run 2's own Claude 5+ turn keeps its thinking.
    u2 = UserMessageEntry(
        entry_id=EntryId.new(), session_id=sid, timestamp=_now(), sequence=7, content="follow-up"
    )
    a3 = _thinking_assistant(sid, sequence=8, text="r2_ans", tag="3")
    in_run2 = {
        m["content"]: m
        for m in fold_entries((u1, a1, tr1, u_notif, a2, a2_c4, u2, a3))
        if m["role"] == "assistant"
    }
    assert "provider_state" not in in_run2["r1_step1"]
    assert "provider_state" not in in_run2["r1_final_or5"]
    assert "provider_state" in in_run2["r1_c4"]
    assert "provider_state" in in_run2["r2_ans"]
