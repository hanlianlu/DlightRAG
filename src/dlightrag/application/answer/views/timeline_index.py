# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Run timeline as a derived index, kept and incrementally extended across version tokens.

A Run's timeline is derived at Run grain and read a page at a time: the merged step order and
the whole Run's marks are the same facts for every page of the same Run and for its overview.
Reading the canonical entries once per page recomputed that whole derivation every time, which is
what made page k as expensive as page one.

During a live Run, new steps append to one or more Sessions every few seconds. Instead of
discarding the whole index and reloading every historical step on every poll, this module keeps
the incremental call and decision-mark state alongside the derived index so monotonic appends
fetch and merge only the delta rows (``sequence > cached_last_seq``), falling back cleanly to a
full rebuild on cache miss, eviction, roster change, or sequence reset/fork.

The cache is process-local, bounded, and disposable — it creates no durable second truth
([ADR 0002](../../../../docs/adr/0002-browser-wire-validation.md)), and losing it costs one
rebuild, never correctness.
"""

from __future__ import annotations

import datetime
import hashlib
import heapq
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .timeline import (
    MAIN_AGENT,
    AgentIdentity,
    RunTimelineStep,
    decision_marks,
    merge_steps,
    parse_instant,
    step_kinds,
)

#: How many Runs keep a derived index: the one on screen and the few a reader jumps between.
TIMELINE_INDEX_RUNS = 8

_TOKEN_VERSION_CHARS = 20
"""How much of the token hash a client and a cache validator see."""

_ROLE_BY_ENTRY_TYPE: Mapping[str, str] = {
    "user_message": "user",
    "control_message": "user",
    "delivery_warning": "delivery",
    "assistant_message": "assistant",
    "tool_result": "tool",
}

_STATE_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "write_file",
        "edit",
        "edit_file",
        "apply_patch",
        "delete",
        "delete_file",
        "remove",
        "remove_file",
        "move",
        "move_file",
        "rename",
        "copy",
        "copy_file",
    }
)
_EXECUTION_TOOLS: frozenset[str] = frozenset({"bash", "shell"})

type _CallRecord = tuple[int, datetime.datetime, str | None]
type _CallIndex = Mapping[tuple[str, str], tuple[_CallRecord, ...]]


def _session_key(value: Any) -> str:
    return str(value or "").lower()


def _call_identity(step: RunTimelineStep) -> str | None:
    if step.kind != "tool":
        return None
    if step.call_fingerprint:
        return step.call_fingerprint
    if step.name and step.subject:
        return f"{step.name}\u0000{step.subject}"
    return None


@dataclass(frozen=True, slots=True)
class _TimelineIncrementalState:
    """Compact state carried between polls so monotonic step appends merge in O(delta)."""

    calls: _CallIndex
    has_unnamed: bool
    seen_by_agent: Mapping[str, frozenset[str]]
    main_subjects: frozenset[str]
    child_answered: bool


def _collect_calls(
    rows: Sequence[Mapping[str, Any]],
    base: _CallIndex | None = None,
) -> dict[tuple[str, str], tuple[_CallRecord, ...]]:
    """Index assistant tool-call timestamps and argument fingerprints by ``(session, call_id)``."""
    updated: dict[tuple[str, str], list[_CallRecord]] = {}
    for row in rows:
        if row.get("entry_type") != "assistant_message":
            continue
        instant = parse_instant(row.get("at"))
        call_ids = row.get("tool_call_ids")
        if instant is None or not isinstance(call_ids, (list, tuple)):
            continue
        raw_fps = row.get("tool_call_fingerprints")
        fingerprints = raw_fps if isinstance(raw_fps, Mapping) else {}
        session = _session_key(row.get("session_id"))
        sequence = int(row.get("sequence") or 0)
        for call_id in call_ids:
            key = str(call_id or "")
            if key:
                fp_raw = fingerprints.get(key)
                fp = str(fp_raw) if isinstance(fp_raw, str) and fp_raw else None
                updated.setdefault((session, key), []).append((sequence, instant, fp))
    merged: dict[tuple[str, str], tuple[_CallRecord, ...]] = dict(base or {})
    for pair, additions in updated.items():
        existing = merged.get(pair, ())
        merged[pair] = (*existing, *additions)
    return merged


def _build_delta_steps(
    *,
    agents: Sequence[AgentIdentity],
    rows: Sequence[Mapping[str, Any]],
    subjects: Mapping[str, str],
    calls: _CallIndex,
) -> tuple[RunTimelineStep, ...] | None:
    """Project delta rows into sorted steps; returns None if an unnamed session appears."""
    if not agents:
        return ()
    by_session = {
        _session_key(agent.session_id): agent for agent in agents if agent.session_id is not None
    }
    steps: list[RunTimelineStep] = []
    for row in rows:
        entry_type = str(row.get("entry_type") or "")
        role = _ROLE_BY_ENTRY_TYPE.get(entry_type)
        if role is None:
            continue
        instant = parse_instant(row.get("at"))
        if instant is None:
            continue
        session = _session_key(row.get("session_id"))
        if row.get("is_main"):
            agent = agents[0]
        else:
            agent = by_session.get(session)
            if agent is None:
                # A session outside the named roster needs full unnamed-order resolution.
                return None
        sequence = int(row.get("sequence") or 0)
        tool_calls = int(row.get("tool_calls") or 0) if role == "assistant" else 0
        kinds = step_kinds(
            entry_type=entry_type,
            has_content=bool(row.get("has_content")),
            has_reasoning=bool(row.get("has_reasoning")),
            tool_calls=tool_calls,
        )
        if not kinds:
            continue
        tool = "tool" in kinds
        call_id = str(row.get("call_id") or "") if tool else ""
        call_instant = None
        call_fingerprint = None
        if tool and call_id:
            preceding = [
                (call_sequence, call_at, call_fp)
                for call_sequence, call_at, call_fp in calls.get((session, call_id), ())
                if call_sequence < sequence
            ]
            if preceding:
                _, call_instant, call_fingerprint = max(preceding, key=lambda call: call[0])
        duration_ms = (
            max(0, round((instant - call_instant).total_seconds() * 1000))
            if call_instant is not None
            else None
        )
        for kind in kinds:
            steps.append(
                RunTimelineStep(
                    agent=agent.key,
                    agent_label=agent.label,
                    agent_order=agent.order,
                    session_id=str(row.get("session_id") or ""),
                    sequence=sequence,
                    instant=instant,
                    at=str(row.get("at") or ""),
                    kind=kind,
                    name=(str(row.get("tool_name") or "") or None) if tool else None,
                    subject=(subjects.get(call_id) or None) if tool and call_id else None,
                    outcome=("failed" if row.get("failed") else "succeeded") if tool else None,
                    duration_ms=duration_ms if tool else None,
                    failed=bool(row.get("failed")) if tool else False,
                    degraded=bool(row.get("degraded")) if tool else False,
                    review_returned=bool(row.get("review_returned")) if tool else False,
                    call_fingerprint=call_fingerprint if tool else None,
                )
            )
    steps.sort(key=RunTimelineStep.key)
    return tuple(steps)


def _advance_decision_marks(
    steps: Sequence[RunTimelineStep],
    *,
    base_marks: Mapping[tuple[str, int], tuple[str, ...]] | None = None,
    seen_by_agent: Mapping[str, frozenset[str]] | None = None,
    main_subjects: frozenset[str] = frozenset(),
    child_answered: bool = False,
) -> tuple[
    dict[tuple[str, int], tuple[str, ...]],
    dict[str, frozenset[str]],
    frozenset[str],
    bool,
]:
    """Advance mechanical decision marks over ``steps`` from an existing prefix state."""
    held: dict[tuple[str, int], tuple[str, ...]] = dict(base_marks or {})
    mutable_seen: dict[str, set[str]] = {
        agent: set(identities) for agent, identities in (seen_by_agent or {}).items()
    }
    mutable_subjects = set(main_subjects)
    answered = child_answered

    def mark(step: RunTimelineStep, one: str) -> None:
        key = (step.agent, step.sequence)
        existing = held.get(key)
        if existing is None:
            held[key] = (one,)
        elif one not in existing:
            held[key] = (*existing, one)

    for step in steps:
        if step.kind == "thinking":
            continue
        if step.kind == "tool" and step.review_returned:
            mark(step, "review")
        elif step.kind == "tool" and step.failed:
            mark(step, "failed")
        if step.kind == "tool" and step.degraded:
            mark(step, "degraded")

        identity = _call_identity(step)
        if step.kind == "tool":
            agent_seen = mutable_seen.setdefault(step.agent, set())
            is_repeat = identity is not None and identity in agent_seen
            if is_repeat and not step.review_returned:
                mark(step, "repeated")
            tool_name = (step.name or "").lower()
            if tool_name in _STATE_MUTATING_TOOLS or (
                tool_name in _EXECUTION_TOOLS and not is_repeat
            ):
                agent_seen.clear()
            if step.review_returned:
                if identity is not None:
                    agent_seen.discard(identity)
            elif identity is not None:
                agent_seen.add(identity)

        if step.kind == "answer" and step.agent != MAIN_AGENT:
            answered = True
            continue
        if step.kind != "tool" or step.agent != MAIN_AGENT:
            continue
        subject = step.subject if step.subject not in (None, "") else None
        if answered:
            if subject is not None and mutable_subjects and subject not in mutable_subjects:
                mark(step, "redirect")
            answered = False
        if subject is not None:
            mutable_subjects.add(subject)

    frozen_seen = {agent: frozenset(identities) for agent, identities in mutable_seen.items()}
    return held, frozen_seen, frozenset(mutable_subjects), answered


@dataclass(frozen=True, slots=True)
class RunTimelineToken:
    """What a derived timeline index is valid for: the Run's version and the roster it merged.

    ``run_version`` is the Run's durable progress version, which its writers bump once per
    durable entry transaction and never for a token or reasoning batch. ``last_sequences`` is
    each Session's highest stored sequence: a recovery write can append an entry without moving
    the progress version, and a page must not miss it. ``roster`` names the Run's Children, in
    the order the roster states them, because a Child appearing changes the agent identities and
    order the merge uses without touching the Run's own version.
    """

    run_version: int
    status: str
    roster: tuple[tuple[str, str], ...]
    last_sequences: tuple[tuple[str, int], ...]

    @classmethod
    def from_store(cls, row: Mapping[str, Any]) -> RunTimelineToken:
        """One token from the store's row: counts as integers, pairs as tuples."""
        roster = tuple(
            (str(pair[0]), str(pair[1]))
            for pair in row.get("roster") or ()
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        )
        sequences = tuple(
            (str(pair[0]), int(pair[1]))
            for pair in row.get("sequences") or ()
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        )
        return cls(
            run_version=int(row.get("run_version") or 0),
            status=str(row.get("status") or ""),
            roster=roster,
            last_sequences=sequences,
        )

    @property
    def version(self) -> str:
        """The opaque version string this token states, stable across processes and restarts."""
        material = json.dumps(
            [self.run_version, self.status, self.roster, self.last_sequences],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
        return digest[:_TOKEN_VERSION_CHARS]


@dataclass(frozen=True, slots=True)
class TimelineIndex:
    """One Run's timeline, derived once and incrementally extended as new steps arrive."""

    token: RunTimelineToken
    agents: tuple[AgentIdentity, ...]
    steps: tuple[RunTimelineStep, ...]
    marks: Mapping[tuple[str, int], tuple[str, ...]]
    _state: _TimelineIncrementalState | None = None

    @property
    def version(self) -> str:
        """The token's version: what a search page and a cache validator state."""
        return self.token.version

    @classmethod
    def build(
        cls,
        *,
        token: RunTimelineToken,
        agents: tuple[AgentIdentity, ...],
        steps: tuple[RunTimelineStep, ...],
    ) -> TimelineIndex:
        """Derive one index from the merge and its marks."""
        marks = decision_marks(steps)
        return cls(
            token=token,
            agents=agents,
            steps=steps,
            marks=marks,
        )

    @classmethod
    def from_rows(
        cls,
        *,
        token: RunTimelineToken,
        agents: tuple[AgentIdentity, ...],
        rows: Sequence[Mapping[str, Any]],
        subjects: Mapping[str, str],
    ) -> TimelineIndex:
        """Build one index from full store step rows, retaining incremental merge state.

        Caps input rows to ``token.last_sequences`` so entries committed between reading
        ``token`` and reading the rows are deferred cleanly to the next poll's delta rather
        than duplicated across polls.
        """
        max_seq_by_session = {_session_key(s): seq for s, seq in token.last_sequences}
        capped_rows = tuple(
            row
            for row in rows
            if int(row.get("sequence") or 0)
            <= max_seq_by_session.get(_session_key(row.get("session_id")), -1)
        )
        steps = merge_steps(agents=agents, rows=capped_rows, subjects=subjects)
        named_sessions = {
            _session_key(agent.session_id) for agent in agents if agent.session_id is not None
        }
        has_unnamed = any(
            not row.get("is_main") and _session_key(row.get("session_id")) not in named_sessions
            for row in capped_rows
        )
        calls = _collect_calls(capped_rows)
        marks, seen_by_agent, main_subjects, child_answered = _advance_decision_marks(steps)
        return cls(
            token=token,
            agents=agents,
            steps=steps,
            marks=marks,
            _state=_TimelineIncrementalState(
                calls=calls,
                has_unnamed=has_unnamed,
                seen_by_agent=seen_by_agent,
                main_subjects=main_subjects,
                child_answered=child_answered,
            ),
        )

    def delta_cursors_for(self, next_token: RunTimelineToken) -> dict[str, int] | None:
        """Return ``{session_id: cached_last_seq}`` for Sessions that grew monotonically.

        Returns ``{}`` when only Run metadata (such as ``status`` or ``run_version``) moved
        with identical roster and sequences. Returns ``None`` when a full rebuild is required
        (roster change, unnamed sessions, sequence reset/fork, or missing incremental state).
        """
        if self._state is None or self._state.has_unnamed:
            return None
        if self.token.roster != next_token.roster:
            return None
        prev_seqs = {_session_key(s): seq for s, seq in self.token.last_sequences}
        curr_seqs = {_session_key(s): seq for s, seq in next_token.last_sequences}
        for session_key, prev_seq in prev_seqs.items():
            curr_seq = curr_seqs.get(session_key)
            if curr_seq is None or curr_seq < prev_seq:
                return None
        delta: dict[str, int] = {}
        for session_id, curr_seq in next_token.last_sequences:
            prev_seq = prev_seqs.get(_session_key(session_id), 0)
            if curr_seq > prev_seq:
                delta[session_id] = prev_seq
        return delta

    def with_token(self, token: RunTimelineToken) -> TimelineIndex:
        """Reuse this index under a newer token whose roster and step sequences are unchanged."""
        return replace(self, token=token)

    def apply_delta(
        self,
        *,
        token: RunTimelineToken,
        delta_rows: Sequence[Mapping[str, Any]],
        delta_subjects: Mapping[str, str],
    ) -> TimelineIndex | None:
        """Merge ``delta_rows`` into this cached index, or return None to request a full rebuild."""
        state = self._state
        if state is None:
            return None
        if not delta_rows:
            return self.with_token(token)
        prev_seqs = {_session_key(s): seq for s, seq in self.token.last_sequences}
        curr_seqs = {_session_key(s): seq for s, seq in token.last_sequences}
        for row in delta_rows:
            session = _session_key(row.get("session_id"))
            seq = int(row.get("sequence") or 0)
            upper = curr_seqs.get(session)
            lower = prev_seqs.get(session, 0)
            if upper is None or seq <= lower or seq > upper:
                return None
        calls = _collect_calls(delta_rows, base=state.calls)
        delta_steps = _build_delta_steps(
            agents=self.agents,
            rows=delta_rows,
            subjects=delta_subjects,
            calls=calls,
        )
        if delta_steps is None:
            return None
        if not delta_steps:
            return TimelineIndex(
                token=token,
                agents=self.agents,
                steps=self.steps,
                marks=self.marks,
                _state=replace(state, calls=calls),
            )
        existing_step_keys = {
            (_session_key(step.session_id), step.sequence, step.kind) for step in self.steps
        }
        seen_delta_keys: set[tuple[str, int, str]] = set()
        for step in delta_steps:
            step_key = (_session_key(step.session_id), step.sequence, step.kind)
            if step_key in existing_step_keys or step_key in seen_delta_keys:
                return None
            seen_delta_keys.add(step_key)
        if not self.steps or delta_steps[0].key() >= self.steps[-1].key():
            merged_steps = self.steps + delta_steps
            marks, seen_by_agent, main_subjects, child_answered = _advance_decision_marks(
                delta_steps,
                base_marks=self.marks,
                seen_by_agent=state.seen_by_agent,
                main_subjects=state.main_subjects,
                child_answered=state.child_answered,
            )
        else:
            merged_steps = tuple(heapq.merge(self.steps, delta_steps, key=RunTimelineStep.key))
            marks, seen_by_agent, main_subjects, child_answered = _advance_decision_marks(
                merged_steps
            )
        return TimelineIndex(
            token=token,
            agents=self.agents,
            steps=merged_steps,
            marks=marks,
            _state=_TimelineIncrementalState(
                calls=calls,
                has_unnamed=False,
                seen_by_agent=seen_by_agent,
                main_subjects=main_subjects,
                child_answered=child_answered,
            ),
        )


class TimelineIndexCache:
    """The last few Runs' derived indexes, keyed by the version token they were built under.

    One instance lives on the process's Answer service. Reads are single-threaded on the event
    loop, so no lock is needed; the byte cost of an index is the merge's Python objects, and
    :data:`TIMELINE_INDEX_RUNS` bounds how many of them are kept.
    """

    def __init__(self, limit: int = TIMELINE_INDEX_RUNS) -> None:
        self._limit = max(1, int(limit))
        self._held: OrderedDict[tuple[str, str], TimelineIndex] = OrderedDict()

    def peek(self, owner_id: str, run_id: str) -> TimelineIndex | None:
        """The currently cached index for this owner and Run regardless of token, or None."""
        return self._held.get((owner_id, run_id))

    def get(self, owner_id: str, run_id: str, token: RunTimelineToken) -> TimelineIndex | None:
        """The index for this owner, Run and token, or None when the Run moved since it was built."""
        key = (owner_id, run_id)
        held = self._held.get(key)
        if held is None or held.token != token:
            return None
        self._held.move_to_end(key)
        return held

    def put(self, owner_id: str, run_id: str, index: TimelineIndex) -> None:
        """Keep one index, evicting the Run read longest ago beyond the bound."""
        key = (owner_id, run_id)
        self._held[key] = index
        self._held.move_to_end(key)
        while len(self._held) > self._limit:
            self._held.popitem(last=False)

    def clear(self) -> None:
        """Drop every derived index."""
        self._held.clear()


__all__ = [
    "RunTimelineToken",
    "TIMELINE_INDEX_RUNS",
    "TimelineIndex",
    "TimelineIndexCache",
]
