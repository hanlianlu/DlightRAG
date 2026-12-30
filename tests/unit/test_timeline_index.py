# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for incremental O(delta) TimelineIndexCache merges and fallback invariants."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import Any

from dlightrag.application.answer.service.observation import AnswerObservation
from dlightrag.application.answer.views.timeline import (
    agent_identities,
    decision_marks,
    merge_steps,
)
from dlightrag.application.answer.views.timeline_index import RunTimelineToken, TimelineIndex
from dlightrag.engine.agent.skill_protection import ReaderView
from tests.support.answer_service import ANSWER_OWNER, FakeRunStore, run_record

_MAIN = "00000000-0000-7000-8000-000000000001"
_CHILD = "00000000-0000-7000-8000-000000000002"
_T0 = datetime.datetime(2026, 12, 26, 12, 0, 0, tzinfo=datetime.UTC)


def _at(seconds: float) -> str:
    return (_T0 + datetime.timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _row(
    *,
    session: str = _MAIN,
    is_main: bool = True,
    sequence: int,
    second: float,
    entry_type: str,
    tool_calls: int = 0,
    has_content: bool = False,
    has_reasoning: bool = False,
    call_id: str | None = None,
    tool_name: str | None = None,
    failed: bool = False,
    review_returned: bool = False,
    degraded: bool = False,
    tool_call_ids: tuple[str, ...] = (),
    tool_call_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session,
        "is_main": is_main,
        "sequence": sequence,
        "at": _at(second),
        "entry_type": entry_type,
        "tool_calls": tool_calls,
        "has_content": has_content,
        "has_reasoning": has_reasoning,
        "call_id": call_id,
        "tool_name": tool_name,
        "failed": failed,
        "review_returned": review_returned,
        "degraded": degraded,
        "tool_call_ids": tool_call_ids,
        "tool_call_fingerprints": dict(tool_call_fingerprints or {}),
    }


class _DeltaTrackingRunStore(FakeRunStore):
    """FakeRunStore that implements load_run_timeline_steps_delta and counts full vs delta calls."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.full_step_loads = 0
        self.delta_step_loads: list[dict[str, int]] = []
        self.subject_loads: list[tuple[str, ...]] = []

    async def load_run_timeline_steps(
        self, *, owner_id: str, run_id: str
    ) -> tuple[Mapping[str, Any], ...]:
        self.full_step_loads += 1
        return await super().load_run_timeline_steps(owner_id=owner_id, run_id=run_id)

    async def load_run_timeline_steps_delta(
        self,
        *,
        owner_id: str,
        run_id: str,
        after_sequences: Mapping[str, int],
        through_sequences: Mapping[str, int],
    ) -> tuple[Mapping[str, Any], ...]:
        self.delta_step_loads.append(dict(after_sequences))
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        normalized_after = {session.lower(): seq for session, seq in after_sequences.items()}
        normalized_through = {session.lower(): seq for session, seq in through_sequences.items()}
        return tuple(
            row
            for row in self.timeline_steps
            if str(row.get("session_id") or "").lower() in normalized_after
            and normalized_after[str(row.get("session_id") or "").lower()]
            < int(row.get("sequence") or 0)
            <= normalized_through.get(str(row.get("session_id") or "").lower(), 0)
        )

    async def load_tool_subjects(
        self, *, owner_id: str, run_id: str, call_ids: Sequence[str]
    ) -> Mapping[str, str]:
        self.subject_loads.append(tuple(call_ids))
        return await super().load_tool_subjects(owner_id=owner_id, run_id=run_id, call_ids=call_ids)


def _assert_matches_full_rebuild(
    index: TimelineIndex,
    *,
    rows: Sequence[Mapping[str, Any]],
    subjects: Mapping[str, str],
) -> None:
    expected_steps = merge_steps(agents=index.agents, rows=rows, subjects=subjects)
    expected_marks = decision_marks(expected_steps)
    assert index.steps == expected_steps
    assert dict(index.marks) == expected_marks


async def test_incremental_merge_matches_full_rebuild_across_polls() -> None:
    """Appended steps fetch only delta rows + new call subjects and preserve timing & marks."""
    store = _DeltaTrackingRunStore(
        run=run_record(status="running", accepted_input={"agent_session_id": _MAIN})
    )
    store.child_page_rows = (
        {"child_session_id": _CHILD, "status": "running", "objective": "Research filings"},
    )
    store.tool_subjects = {
        "call-1": "notes/a.md",
        "call-2": "notes/a.md",
        "call-edit": "notes/a.md",
        "call-3": "notes/a.md",
        "call-4": "notes/b.md",
    }
    observation = AnswerObservation(store=store, child_roster_cursor_secret=b"secret")

    # Poll 1: assistant invocation only (no tool_result yet) -> 1 full load.
    store.durable_progress_version = 1
    store.timeline_steps = (
        _row(
            sequence=1,
            second=0.0,
            entry_type="assistant_message",
            tool_calls=1,
            has_content=True,
            tool_call_ids=("call-1",),
            tool_call_fingerprints={"call-1": "fp-read-a"},
        ),
    )
    first = await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert first is not None
    assert store.full_step_loads == 1
    assert store.delta_step_loads == []

    # Poll 2: tool_result for call-1 arrives -> delta fetch ONLY sequence > 1; duration_ms uses
    # cached invocation from Poll 1!
    store.durable_progress_version = 2
    store.timeline_steps = (
        *store.timeline_steps,
        _row(
            sequence=2,
            second=2.5,
            entry_type="tool_result",
            call_id="call-1",
            tool_name="read",
        ),
    )
    second = await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert second is not None
    assert store.full_step_loads == 1
    assert store.delta_step_loads == [{_MAIN: 1}]
    assert store.subject_loads == [("call-1",)]
    assert second.totals.tool_time_ms == 2500

    # Poll 3: repeated read + child answer + redirect read + workspace edit + re-read (not repeated).
    store.durable_progress_version = 3
    store.timeline_steps = (
        *store.timeline_steps,
        _row(
            sequence=3,
            second=3.0,
            entry_type="assistant_message",
            tool_calls=1,
            tool_call_ids=("call-2",),
            tool_call_fingerprints={"call-2": "fp-read-a"},
        ),
        _row(
            sequence=4,
            second=4.0,
            entry_type="tool_result",
            call_id="call-2",
            tool_name="read",
        ),
        _row(
            session=_CHILD,
            is_main=False,
            sequence=1,
            second=5.0,
            entry_type="assistant_message",
            has_content=True,
        ),
        _row(
            sequence=5,
            second=6.0,
            entry_type="tool_result",
            call_id="call-4",
            tool_name="read",
        ),
        _row(
            sequence=6,
            second=7.0,
            entry_type="tool_result",
            call_id="call-edit",
            tool_name="edit_file",
        ),
        _row(
            sequence=7,
            second=8.0,
            entry_type="assistant_message",
            tool_calls=1,
            tool_call_ids=("call-3",),
            tool_call_fingerprints={"call-3": "fp-read-a"},
        ),
        _row(
            sequence=8,
            second=9.0,
            entry_type="tool_result",
            call_id="call-3",
            tool_name="read",
        ),
    )
    third = await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert third is not None
    assert store.full_step_loads == 1
    assert store.delta_step_loads[-1] == {_MAIN: 2, _CHILD: 0}
    cached = observation._timeline_indexes.peek(ANSWER_OWNER, "run-1")
    assert cached is not None
    _assert_matches_full_rebuild(cached, rows=store.timeline_steps, subjects=store.tool_subjects)
    assert third.totals.marks["repeated"] == 1
    assert third.totals.marks["redirect"] == 1

    # Poll 4: status transitions running -> succeeded with no new steps -> 0 step & 0 subject queries!
    store._run = run_record(status="succeeded", accepted_input={"agent_session_id": _MAIN})
    prev_deltas = len(store.delta_step_loads)
    prev_subjects = len(store.subject_loads)
    fourth = await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert fourth is not None
    assert fourth.version != third.version
    assert store.full_step_loads == 1
    assert len(store.delta_step_loads) == prev_deltas
    assert len(store.subject_loads) == prev_subjects


async def test_incremental_merge_handles_out_of_order_child_timestamp() -> None:
    """A newly appended child step stamped earlier than the tail merges and re-marks accurately."""
    agents = agent_identities(({"child_session_id": _CHILD, "objective": "Child"},))
    rows_v1 = (
        _row(sequence=1, second=1.0, entry_type="tool_result", call_id="c1", tool_name="read"),
        _row(sequence=2, second=5.0, entry_type="tool_result", call_id="c2", tool_name="read"),
    )
    subjects = {"c1": "a.md", "c2": "b.md"}
    token_v1 = RunTimelineToken(
        run_version=1,
        status="running",
        roster=((_CHILD, "Child"),),
        last_sequences=((_MAIN, 2),),
    )
    index_v1 = TimelineIndex.from_rows(
        token=token_v1, agents=agents, rows=rows_v1, subjects=subjects
    )

    # Child answer arrives later with timestamp second=3.0 (between main seq 1 and seq 2!),
    # which turns main seq 2 into a redirect!
    delta_rows = (
        _row(
            session=_CHILD,
            is_main=False,
            sequence=1,
            second=3.0,
            entry_type="assistant_message",
            has_content=True,
        ),
    )
    token_v2 = RunTimelineToken(
        run_version=2,
        status="running",
        roster=((_CHILD, "Child"),),
        last_sequences=((_MAIN, 2), (_CHILD, 1)),
    )
    assert index_v1.delta_cursors_for(token_v2) == {_CHILD: 0}
    index_v2 = index_v1.apply_delta(token=token_v2, delta_rows=delta_rows, delta_subjects={})
    assert index_v2 is not None
    _assert_matches_full_rebuild(index_v2, rows=(*rows_v1, *delta_rows), subjects=subjects)
    assert index_v2.marks[("main", 2)] == ("redirect",)


async def test_incremental_cache_falls_back_to_full_rebuild_on_roster_change_and_reset() -> None:
    """Roster additions and sequence resets fall back cleanly to full load_run_timeline_steps."""
    store = _DeltaTrackingRunStore(
        run=run_record(status="running", accepted_input={"agent_session_id": _MAIN})
    )
    store.timeline_steps = (
        _row(sequence=1, second=0.0, entry_type="user_message"),
        _row(sequence=2, second=1.0, entry_type="assistant_message", has_content=True),
    )
    observation = AnswerObservation(store=store, child_roster_cursor_secret=b"secret")

    await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert store.full_step_loads == 1

    # Roster grows with a new child -> full rebuild.
    store.child_page_rows = (
        {"child_session_id": _CHILD, "status": "running", "objective": "New child"},
    )
    await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert store.full_step_loads == 2

    # Sequence decreases (e.g. fork/reset) -> full rebuild.
    store.timeline_steps = (_row(sequence=1, second=0.0, entry_type="user_message"),)
    await observation.overview(
        owner_id=ANSWER_OWNER, run_id="run-1", reader=ReaderView.administrator()
    )
    assert store.full_step_loads == 3


async def test_from_rows_caps_to_token_upper_bound_and_apply_delta_rejects_duplicates() -> None:
    """Rows appended between token read and step read cannot duplicate steps across polls."""
    agents = agent_identities(())
    row1 = _row(sequence=1, second=0.0, entry_type="user_message")
    row2 = _row(sequence=2, second=1.0, entry_type="assistant_message", has_content=True)
    row3 = _row(sequence=3, second=2.0, entry_type="user_message")

    # Token only recorded up to sequence 1, but row2 arrived before rows were read:
    # from_rows MUST cap at token.last_sequences so sequence 2 is deferred to the next delta.
    token_v1 = RunTimelineToken(
        run_version=1,
        status="running",
        roster=(),
        last_sequences=((_MAIN, 1),),
    )
    index_v1 = TimelineIndex.from_rows(
        token=token_v1,
        agents=agents,
        rows=(row1, row2),
        subjects={},
    )
    assert [step.sequence for step in index_v1.steps] == [1]

    # Next poll advances to sequence 2 and supplies (1, 2] cleanly.
    token_v2 = RunTimelineToken(
        run_version=2,
        status="running",
        roster=(),
        last_sequences=((_MAIN, 2),),
    )
    index_v2 = index_v1.apply_delta(token=token_v2, delta_rows=(row2,), delta_subjects={})
    assert index_v2 is not None
    assert [step.sequence for step in index_v2.steps] == [1, 2]

    # Out-of-window row (sequence 3 > token_v2 upper bound 2) returns None -> forces full rebuild.
    assert index_v1.apply_delta(token=token_v2, delta_rows=(row2, row3), delta_subjects={}) is None

    # Duplicate row (sequence 1 <= prev_seq 1) also returns None -> forces full rebuild.
    assert index_v1.apply_delta(token=token_v2, delta_rows=(row1, row2), delta_subjects={}) is None

    # Duplicate step within delta_rows itself returns None -> forces full rebuild.
    assert index_v1.apply_delta(token=token_v2, delta_rows=(row2, row2), delta_subjects={}) is None


async def test_incremental_delta_marks_review_returned_without_repeating_follow_up() -> None:
    """Delta updates project review_returned as ``review`` and never flag the follow-up attach."""
    agents = agent_identities(())
    rows_v1 = (
        _row(
            sequence=1,
            second=1.0,
            entry_type="assistant_message",
            tool_calls=1,
            tool_call_ids=("c1",),
            tool_call_fingerprints={"c1": "fp-attach"},
        ),
        _row(
            sequence=2,
            second=2.0,
            entry_type="tool_result",
            call_id="c1",
            tool_name="attach_artifact",
            failed=True,
            review_returned=True,
        ),
    )
    subjects_v1 = {"c1": "report.html"}
    token_v1 = RunTimelineToken(
        run_version=1,
        status="running",
        roster=(),
        last_sequences=((_MAIN, 2),),
    )
    index_v1 = TimelineIndex.from_rows(
        token=token_v1, agents=agents, rows=rows_v1, subjects=subjects_v1
    )
    assert index_v1.marks == {("main", 2): ("review",)}

    delta_rows = (
        _row(
            sequence=3,
            second=3.0,
            entry_type="assistant_message",
            tool_calls=1,
            tool_call_ids=("c2",),
            tool_call_fingerprints={"c2": "fp-attach"},
        ),
        _row(
            sequence=4,
            second=4.0,
            entry_type="tool_result",
            call_id="c2",
            tool_name="attach_artifact",
            failed=False,
            review_returned=False,
        ),
    )
    token_v2 = RunTimelineToken(
        run_version=2,
        status="succeeded",
        roster=(),
        last_sequences=((_MAIN, 4),),
    )
    index_v2 = index_v1.apply_delta(
        token=token_v2, delta_rows=delta_rows, delta_subjects={"c2": "report.html"}
    )
    assert index_v2 is not None
    _assert_matches_full_rebuild(
        index_v2, rows=(*rows_v1, *delta_rows), subjects={**subjects_v1, "c2": "report.html"}
    )
    assert index_v2.marks == {("main", 2): ("review",)}
