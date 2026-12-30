# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the answer tests share to build an AnswerService over fakes: a run record, an in-memory run store, the capabilities and resources it asks, and the service itself."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

from dlightrag.application.answer.capabilities import AnswerCapabilities, RequestModelContext
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.executor import AnswerExecutor
from dlightrag.application.answer.execution.input import AnswerRunRequest
from dlightrag.application.answer.feedback import AnswerFeedback
from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.service import Answers, build_answers
from dlightrag.application.answer.service.contracts import AnswerRequest
from dlightrag.application.answer.views.child_roster import (
    ChildRosterPageRequest,
    ChildRosterRowPage,
)
from dlightrag.application.policies.service import RuntimePolicies
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.agentspace import RunAgentspace
from dlightrag.engine.agent.run.bindings import RunConnectionBinding
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile
from dlightrag.engine.ai.settings import (
    CHAT_MODEL_SELECTORS,
    MODEL_ROLE_NAMES,
    ChatModelSelector,
    ModelSettings,
)
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.runtime.records import (
    CancellationOutcome,
    PendingArtifact,
    PendingArtifactReference,
    PreparedRunEnvelope,
    RunAccessScope,
    RunArtifactReference,
    RunCreation,
    RunEvent,
    RunFetchedResource,
    RunRecord,
)
from tests.support.agent_browser import never_registers
from tests.support.host_sandbox import HostEnvironment, HostSandboxProvider
from tests.support.model_connections import static_source
from tests.support.modules import ACCEPTED, corpus_hosts, door_modules, registry_of
from tests.support.policy_store import InMemoryPolicyStore
from tests.support.tool_shapes import ToolShape
from tests.unit.conftest import answer_model_profile

ANSWER_OWNER = "owner-1"


ANSWER_NOW = datetime.datetime(2026, 8, 17, tzinfo=datetime.UTC)


PROFILE = ModelProfile(
    context_window_tokens=200_000,
    max_input_tokens=180_000,
    max_output_tokens=64_000,
    # An answering model always states an effort ladder: a catalogued profile names
    # its levels and an uncatalogued one resolves to best-effort mapping, so a fixture
    # without one would model a state no deployment can be in.
    reasoning=ReasoningProfile(
        "openai",
        ReasoningLevels(
            off="none",
            minimal=None,
            low="low",
            medium=None,
            high="high",
            xhigh=None,
            max="max",
        ),
    ),
)


def run_record(
    *,
    run_id: str = "run-1",
    run_kind: str = "answer",
    status: str = "queued",
    result: Mapping[str, Any] | None = None,
    error_kind: str | None = None,
    error_message: str | None = None,
    accepted_input: Mapping[str, Any] | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        run_kind=run_kind,  # type: ignore[arg-type]
        lane="query",
        submitted_by=ANSWER_OWNER,
        access_scope=RunAccessScope(kind="owner", scope_id=ANSWER_OWNER),
        submission_key=None or str(run_id),
        request_fingerprint="test-fingerprint",
        prepared_input={"query": "q"},
        status=status,  # type: ignore[arg-type]
        phase=None,
        stop_reason=None,
        cancel_requested_at=None,
        lease_owner=None,
        lease_expires_at=None,
        fencing_epoch=0,
        durable_progress_version=0,
        last_reclaim_progress_version=0,
        reclaims_without_progress=0,
        next_event_sequence=1,
        events_trimmed_at=None,
        result=result,
        error_kind=error_kind,
        error_message=error_message,
        created_at=ANSWER_NOW,
        updated_at=ANSWER_NOW,
        started_at=None,
        finished_at=None,
        accepted_input=accepted_input,
    )


class FakeRunStore:
    """The owner-scoped durable operations, recorded in memory."""

    def __init__(
        self,
        *,
        replay: RunCreation | None = None,
        run: RunRecord | None = None,
        references: tuple[RunArtifactReference, ...] = (),
        blobs: Mapping[str, bytes] | None = None,
    ) -> None:
        self._replay = replay
        self._run = run or run_record()
        self._references = references
        self._resources: tuple[RunFetchedResource, ...] = ()
        self._blobs = dict(blobs or {})
        self.created: list[dict[str, Any]] = []
        self.replay_calls = 0
        self.cancellations: list[tuple[str, str]] = []
        self.artifact_reads: list[tuple[str, str]] = []
        self.controls: list[dict[str, Any]] = []
        self.child_rows: tuple[Mapping[str, Any], ...] = ()
        self.child_page_rows: tuple[Mapping[str, Any], ...] = ()
        self.child_page_has_more = False
        self.transcript_rows: tuple[Mapping[str, Any], ...] = ()
        self.timeline_steps: tuple[Mapping[str, Any], ...] = ()
        self.timeline_entries: dict[tuple[str, int], Mapping[str, Any]] = {}
        self.timeline_entry_requests: list[tuple[str, int]] = []
        self.timeline_token_requests: list[str] = []
        # Bumped by a test that wants the derived timeline index to miss.
        self.durable_progress_version = 0
        self.child_page_requests: list[ChildRosterPageRequest] = []
        self.tool_subjects: dict[str, str] = {}
        self.child_session_rows: dict[str, Mapping[str, Any]] = {}
        self.transcript_sessions: list[str | None] = []
        self.child_control_rows: tuple[Mapping[str, Any], ...] = ()
        self.child_guidance_rows: tuple[Mapping[str, Any], ...] = ()
        self.judgements: list[dict[str, Any]] = []
        self.retractions: list[tuple[str, str, str, int]] = []
        self.feedback_rows: tuple[AnswerFeedback, ...] = ()

    async def accept_run(
        self,
        *,
        envelope: PreparedRunEnvelope,
        run_id: str,
        artifacts: Sequence[PendingArtifact] = (),
        references: Sequence[PendingArtifactReference] = (),
        routing: object | None = None,
        connection_bindings: tuple[RunConnectionBinding, ...] = (),
    ) -> RunCreation:
        self.created.append(
            {
                "owner_id": envelope.submitted_by,
                "run_id": run_id,
                "envelope": envelope,
                "prepared_input": dict(envelope.payload),
                "idempotency_fingerprint": envelope.request_fingerprint,
                "idempotency_key": envelope.submission_key,
                "artifacts": [artifact.content for artifact in artifacts],
                "references": list(references),
                "routing": routing,
                "connection_bindings": connection_bindings,
            }
        )
        return RunCreation(run=self._run, replayed=False)

    async def replay_run(
        self,
        *,
        owner_id: str,
        idempotency_key: str,
        idempotency_fingerprint: str,
        run_kind: str,
    ) -> RunCreation | None:
        del owner_id, idempotency_key, idempotency_fingerprint
        assert run_kind == "answer"
        self.replay_calls += 1
        return self._replay

    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        return self._run

    async def list_runs(
        self,
        *,
        owner_id: str,
        after_run_id: str | None = None,
        limit: int = 50,
        newest_first: bool = False,
    ) -> tuple[RunRecord, ...]:
        if owner_id != ANSWER_OWNER:
            return ()
        return (self._run,)

    async def request_cancellation(self, *, owner_id: str, run_id: str) -> CancellationOutcome:
        self.cancellations.append((owner_id, run_id))
        return CancellationOutcome(outcome="cancelled", run=self._run)

    async def enqueue_agent_control(
        self, *, owner_id: str, run_id: str, kind: str, content: str
    ) -> Mapping[str, Any] | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id or self._run.terminal:
            return None
        row = {
            "run_id": run_id,
            "control_sequence": len(self.controls) + 1,
            "kind": kind,
            "content": content,
        }
        self.controls.append(row)
        return row

    async def resolve_human_wait(
        self,
        *,
        owner_id: str,
        run_id: str,
        wait_id: str,
        action: str,
        selected_option: str | None = None,
        text: str | None = None,
        observation_text: str | None = None,
    ) -> Mapping[str, Any]:
        del selected_option, text, observation_text
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return {"status": "not_found"}
        resolved_ids = getattr(self, "_resolved_human_waits", None)
        if resolved_ids is None:
            resolved_ids = set()
            self._resolved_human_waits = resolved_ids
        if wait_id in resolved_ids:
            return {"status": "already_resolved", "run_id": run_id, "wait_id": wait_id}
        active_wait = (
            self._run.checkpoint.get("human_wait")
            if isinstance(self._run.checkpoint, Mapping)
            else None
        )
        if (
            self._run.phase == "waiting_for_human"
            and isinstance(active_wait, Mapping)
            and active_wait.get("wait_id") == wait_id
        ):
            expected = "reply" if active_wait.get("wait_kind") == "ask_user" else "hand_back"
            if action != expected:
                return {"status": "invalid_action", "detail": f"expected action {expected}"}
            resolved_ids.add(wait_id)
            return {"status": "resumed", "run_id": run_id, "wait_id": wait_id}
        return {"status": "conflict", "run_id": run_id, "wait_id": wait_id}

    async def list_child_sessions(
        self, *, owner_id: str, run_id: str
    ) -> tuple[Mapping[str, Any], ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self.child_rows

    async def list_child_sessions_page(
        self,
        *,
        owner_id: str,
        run_id: str,
        page: ChildRosterPageRequest,
    ) -> ChildRosterRowPage:
        self.child_page_requests.append(page)
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ChildRosterRowPage(children=(), has_more=False, fetched_rows=0)
        return ChildRosterRowPage(
            children=self.child_page_rows,
            has_more=self.child_page_has_more,
            fetched_rows=len(self.child_page_rows),
        )

    def _session_transcript_rows(self, session_id: str | None) -> tuple[Mapping[str, Any], ...]:
        del session_id
        return self.transcript_rows

    async def load_agent_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str | None,
        limit: int,
        before: int | None = None,
        scope: str = "run",
        since: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        self.transcript_sessions.append(session_id)
        del scope, since
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        all_rows = self._session_transcript_rows(session_id)
        rows = (
            all_rows
            if before is None
            else tuple(row for row in all_rows if row["sequence"] < before)
        )
        return rows[-limit:]

    async def load_agent_transcript_counts(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
    ) -> dict[str, int]:
        counts = {
            "tools": 0,
            "thinking": 0,
            "failed_results": 0,
            "tool_results": 0,
            "compaction": 0,
            "assistant_steps": 0,
            "other_steps": 0,
        }
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return counts
        for row in self._session_transcript_rows(session_id):
            role = str(row.get("role") or "")
            if role == "assistant":
                tcs = row.get("tool_calls") or ()
                counts["tools"] += len(tcs)
                has_reasoning = bool(str(row.get("reasoning") or "").strip())
                has_content = bool(str(row.get("content") or "").strip())
                if has_reasoning:
                    counts["thinking"] += 1
                if has_content or (has_reasoning and not tcs):
                    counts["assistant_steps"] += 1
            elif role == "tool":
                counts["tool_results"] += 1
                facts = row.get("facts")
                is_review = isinstance(facts, Mapping) and facts.get("review_returned") is True
                if row.get("is_error") and not is_review:
                    counts["failed_results"] += 1
            elif role == "compaction":
                counts["compaction"] += 1
            elif role == "user" and str(row.get("content") or "").strip():
                counts["other_steps"] += 1
        return counts

    async def load_agent_transcript_filtered(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        activity_filter: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[tuple[Mapping[str, Any], ...], int | None]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return (), None
        all_rows = self._session_transcript_rows(session_id)
        delta = since is not None

        def _window(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
            if before is not None:
                rows = [r for r in rows if int(r["sequence"]) < before]
            if since is not None:
                rows = [r for r in rows if int(r["sequence"]) > since]
            return list(rows)

        if activity_filter == "thinking":
            matched = _window(
                [
                    r
                    for r in all_rows
                    if r.get("role") == "assistant" and str(r.get("reasoning") or "").strip()
                ]
            )
            shortened = len(matched) > limit
            kept = matched[:limit] if delta else matched[-limit:]
            out = tuple({**r, "tool_calls": []} if r.get("tool_calls") else r for r in kept)
            next_before = None if delta or not shortened or not out else int(out[0]["sequence"])
            return out, next_before
        if activity_filter == "compaction":
            matched = _window([r for r in all_rows if r.get("role") == "compaction"])
            shortened = len(matched) > limit
            kept = matched[:limit] if delta else matched[-limit:]
            next_before = None if delta or not shortened or not kept else int(kept[0]["sequence"])
            return tuple(kept), next_before
        if activity_filter == "tools":
            callers = _window(
                [
                    r
                    for r in all_rows
                    if r.get("role") == "assistant" and (r.get("tool_calls") or ())
                ]
            )
            shortened = len(callers) > limit
            kept = callers[:limit] if delta else callers[-limit:]
            by_seq: dict[int, Mapping[str, Any]] = {int(r["sequence"]): r for r in kept}
            call_ids = {
                str(tc.get("id") or "")
                for r in kept
                for tc in (r.get("tool_calls") or ())
                if isinstance(tc, Mapping) and tc.get("id")
            }
            for r in all_rows:
                if r.get("role") == "tool" and str(r.get("tool_call_id") or "") in call_ids:
                    by_seq[int(r["sequence"])] = r
            ordered = tuple(by_seq[s] for s in sorted(by_seq))
            next_before = None if delta or not shortened or not kept else int(kept[0]["sequence"])
            return ordered, next_before
        if activity_filter == "failed":
            failed = _window(
                [
                    r
                    for r in all_rows
                    if r.get("role") == "tool"
                    and bool(r.get("is_error"))
                    and not (
                        isinstance(r.get("facts"), Mapping)
                        and r["facts"].get("review_returned") is True
                    )
                ]
            )
            shortened = len(failed) > limit
            kept = failed[:limit] if delta else failed[-limit:]
            by_seq = {int(r["sequence"]): r for r in kept}
            failed_ids = {str(r.get("tool_call_id") or "") for r in kept if r.get("tool_call_id")}
            for r in all_rows:
                if r.get("role") != "assistant":
                    continue
                trimmed = [
                    tc
                    for tc in (r.get("tool_calls") or ())
                    if isinstance(tc, Mapping) and str(tc.get("id") or "") in failed_ids
                ]
                if trimmed:
                    cleaned = {k: v for k, v in r.items() if k != "reasoning"}
                    by_seq[int(r["sequence"])] = {**cleaned, "content": "", "tool_calls": trimmed}
            ordered = tuple(by_seq[s] for s in sorted(by_seq))
            next_before = None if delta or not shortened or not kept else int(kept[0]["sequence"])
            return ordered, next_before
        return (), None

    async def load_agent_transcript_entry(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        sequence: int,
    ) -> Mapping[str, Any] | None:
        del session_id
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        return next((row for row in self.transcript_rows if row.get("sequence") == sequence), None)

    async def load_tool_subjects(
        self, *, owner_id: str, run_id: str, call_ids: Sequence[str]
    ) -> Mapping[str, str]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return {}
        return {
            call_id: self.tool_subjects[call_id]
            for call_id in call_ids
            if call_id in self.tool_subjects
        }

    async def load_run_timeline_steps(
        self, *, owner_id: str, run_id: str
    ) -> tuple[Mapping[str, Any], ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self.timeline_steps

    async def load_run_timeline_token(
        self, *, owner_id: str, run_id: str
    ) -> Mapping[str, Any] | None:
        self.timeline_token_requests.append(run_id)
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        sequences: dict[str, int] = {}
        for row in self.timeline_steps:
            session = str(row.get("session_id") or "")
            sequences[session] = max(sequences.get(session, 0), int(row.get("sequence") or 0))
        return {
            "run_version": self.durable_progress_version,
            "status": self._run.status,
            "roster": [
                [str(row.get("child_session_id") or ""), str(row.get("objective") or "")]
                for row in (self.child_page_rows or self.child_rows)
            ],
            "sequences": [[session, last] for session, last in sequences.items()],
        }

    async def load_timeline_entries(
        self, *, owner_id: str, run_id: str, keys: Sequence[tuple[str, int]]
    ) -> tuple[Mapping[str, Any], ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        self.timeline_entry_requests.extend(keys)
        return tuple(
            {
                "session_id": session,
                "sequence": sequence,
                **self.timeline_entries[(session, sequence)],
            }
            for session, sequence in keys
            if (session, sequence) in self.timeline_entries
        )

    async def search_run_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        terms: Sequence[str],
        require_all: bool,
        limit: int = 100,
    ) -> tuple[Mapping[str, Any], ...]:
        """The rows holding the words, each carrying the words in their neighbourhood."""
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id or not terms:
            return ()
        wanted = [term.strip().lower() for term in terms if term.strip()]
        if not wanted:
            return ()
        found: list[Mapping[str, Any]] = []
        for row in self.transcript_rows:
            body = str(row.get("content") or "")
            lowered = body.lower()
            present = [term for term in wanted if term in lowered]
            if (len(present) == len(wanted)) if require_all else bool(present):
                at = min(lowered.index(term) for term in present)
                found.append(
                    {
                        **row,
                        "agent": row.get("agent") or "main",
                        "snippet": body[max(0, at - 40) : at + 160],
                    }
                )
        return tuple(found[-limit:])

    async def put_answer_feedback(
        self,
        *,
        owner_id: str,
        run_id: str,
        agent: str,
        sequence: int,
        value: str,
        reasons: Sequence[str],
        note: str | None,
    ) -> AnswerFeedback | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        self.judgements.append(
            {
                "agent": agent,
                "sequence": sequence,
                "value": value,
                "reasons": tuple(reasons),
                "note": note,
            }
        )
        return AnswerFeedback(
            agent=agent,
            sequence=sequence,
            value=value,
            reasons=tuple(reasons),
            note=note,
            updated_at=ANSWER_NOW,
        )

    async def delete_answer_feedback(
        self, *, owner_id: str, run_id: str, agent: str, sequence: int
    ) -> None:
        self.retractions.append((owner_id, run_id, agent, sequence))

    async def list_answer_feedback(
        self, *, owner_id: str, run_id: str
    ) -> tuple[AnswerFeedback, ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self.feedback_rows

    async def load_child_session(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> Mapping[str, Any] | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        return self.child_session_rows.get(child_session_id)

    async def list_child_controls(
        self, *, owner_id: str, run_id: str, child_session_id: str, limit: int
    ) -> tuple[Mapping[str, Any], ...]:
        del child_session_id
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self.child_control_rows[:limit]

    async def list_child_guidance(
        self, *, owner_id: str, run_id: str, child_session_id: str, limit: int
    ) -> tuple[Mapping[str, Any], ...]:
        del child_session_id
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self.child_guidance_rows[:limit]

    async def enqueue_child_control(self, **kwargs: Any) -> Mapping[str, Any]:
        self.controls.append({"method": "enqueue_child_control", **kwargs})
        return {
            "outcome": "queued",
            "control_sequence": len(self.controls),
            "operation_id": "op-1",
            "consumed_at": None,
        }

    async def continue_child_session(self, **kwargs: Any) -> Mapping[str, Any]:
        self.controls.append({"method": "continue_child_session", **kwargs})
        return {"outcome": "accepted", "operation_id": "op-2", "operation_sequence": 2}

    async def cancel_child_session_by_owner(self, **kwargs: Any) -> Mapping[str, Any]:
        self.controls.append({"method": "cancel_child_session_by_owner", **kwargs})
        return {"outcome": "cancellation_requested", "operation_id": "op-1"}

    async def reply_child_guidance(self, **kwargs: Any) -> Mapping[str, Any]:
        self.controls.append({"method": "reply_child_guidance", **kwargs})
        return {
            "outcome": "replied",
            "request_id": kwargs["request_id"],
            "child_session_id": "child-1",
        }

    async def list_run_artifacts(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunArtifactReference, ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self._references

    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        return self._resources

    async def read_run_resource_row(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> RunFetchedResource | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        return next(
            (row for row in self._resources if row.resource_id == resource_id),
            None,
        )

    async def latest_run_attachment(
        self, *, owner_id: str, run_id: str, safe_name: str
    ) -> RunFetchedResource | None:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return None
        return next(
            (
                row
                for row in reversed(self._resources)
                if row.filename == safe_name
                and row.capabilities.get("resource_kind") == "tool_attachment"
                and row.mime_type.startswith("image/")
            ),
            None,
        )

    async def stream(
        self,
        *,
        owner_id: str,
        digest: str,
        offset: int = 0,
        length: int | None = None,
    ) -> AsyncIterator[bytes]:
        self.artifact_reads.append((owner_id, digest))
        if owner_id != ANSWER_OWNER:
            return
        blob = self._blobs.get(digest)
        if blob is not None:
            yield blob[max(0, offset) :]

    async def size(self, *, owner_id: str, digest: str) -> int | None:
        if owner_id != ANSWER_OWNER:
            return None
        blob = self._blobs.get(digest)
        return None if blob is None else len(blob)


class Coordinator:
    """The started coordinator, replaying a scripted event stream."""

    def __init__(self, events: Sequence[RunEvent] = (), *, block: bool = False) -> None:
        self._events = tuple(events)
        self._block = block
        self.is_started = True
        self._admission_lock = asyncio.Lock()
        self.wakes = 0
        self.cancelled_local: list[str] = []
        self.subscriptions: list[tuple[str, str, int]] = []
        self.attached = asyncio.Event()

    def cancel_local(self, owner_id: str, run_id: str) -> None:
        self.cancelled_local.append(run_id)

    @contextlib.asynccontextmanager
    async def admission(self) -> AsyncIterator[bool]:
        async with self._admission_lock:
            yield self.is_started

    async def stop(self) -> None:
        async with self._admission_lock:
            self.is_started = False

    def wake(self) -> None:
        self.wakes += 1

    def subscribe(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> AsyncGenerator[RunEvent]:
        self.subscriptions.append((owner_id, run_id, after_sequence))

        async def _events() -> AsyncGenerator[RunEvent]:
            for event in self._events:
                yield event
            self.attached.set()
            if self._block:
                await asyncio.Event().wait()

        return _events()


class FakeCapabilities:
    def __init__(self) -> None:
        self.vlm_refreshes = 0

    async def refresh_vlm(self, bindings: Any) -> AnswerCapabilities:
        self.vlm_refreshes += 1
        return AnswerCapabilities(answer=None, vlm_status="unknown")

    def current_profiles(self, bindings: Any) -> dict[ChatModelSelector, ModelProfile]:
        return {role: PROFILE for role in CHAT_MODEL_SELECTORS}

    def request_model_context(
        self, bindings: Any, pinned: Mapping[ChatModelSelector, ModelProfile] | None, /
    ) -> RequestModelContext:
        profiles = pinned or self.current_profiles(bindings)
        return RequestModelContext(
            extract=profiles["extract"],
            query=profiles["query"],
            vlm=profiles["vlm"],
        )

    def answer_image_policy(self, profile: ModelProfile, /) -> Any:
        del profile
        return MagicMock()

    async def confirmed_live_answer_context(
        self, bindings: Any, models: RequestModelContext, /
    ) -> tuple[RequestModelContext, Any]:
        return models, None


class Registry:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakeResources:
    """Link pinning and resolution, recording the order acceptance ran in."""

    def __init__(self, *, registry: Registry | None = None, calls: list[str] | None = None) -> None:
        self._registry = registry
        self.calls = calls if calls is not None else []
        self.identities: list[str | None] = []

    async def pin_current_image_links(
        self, bindings: Any, request: AnswerRunRequest, attachment_bytes: Sequence[bytes], /
    ) -> tuple[AnswerRunRequest, list[bytes]]:
        self.calls.append("pin_current_image_links")
        return request, list(attachment_bytes)

    async def resolve(
        self,
        resources: list[ResourceInput] | None,
        /,
        *,
        bindings: Any,
        models: RequestModelContext,
        confirm_image_context: Any,
        resource_identity: str | None = None,
    ) -> Any:
        del resources, bindings, confirm_image_context
        self.calls.append("resolve")
        self.identities.append(resource_identity)
        return MagicMock(
            models=models,
            registry=self._registry,
            current_images=[],
            resource_manifest=(),
            web_sources=None,
            image_budget=None,
            query_images=None,
        )


def _planner() -> Any:
    planner = MagicMock()
    planner.history_input_measure.return_value = lambda messages, _summary="": 10 * len(messages)
    return planner


class FakeRetrieval:
    def __init__(self, calls: list[str] | None = None) -> None:
        self.calls = calls if calls is not None else []
        self.warmed: list[list[str]] = []

    def planner_for(self, bindings: Any, model_profile: ModelProfile | None = None) -> Any:
        del bindings, model_profile
        return _planner()

    def warm(self, workspaces: Sequence[str]) -> None:
        self.warmed.append(list(workspaces))

    async def schema_for(self, workspaces: Sequence[str]) -> dict[str, Any]:
        del workspaces
        self.calls.append("schema_for")
        return {}


class CapabilityView:
    def __init__(self, snapshot: AnswerCapabilities) -> None:
        self._snapshot = snapshot
        self.reads = 0

    async def read(self, bindings: Any) -> AnswerCapabilities:
        self.reads += 1
        return self._snapshot


def build_answer_service(
    *,
    store: Any = None,
    coordinator: Any = None,
    retrieval: Any = None,
    capabilities: Any = None,
    capability_view: Any = None,
    resources: Any = None,
    memory_capability: Any = None,
    agent_may_register: Any = never_registers,
    modules: Any = None,
    record_caller: Any = None,
    bind_run: Any = None,
    models: Any = None,
    policies: RuntimePolicies | None = None,
    bindings: Any = None,
    access: Any = None,
) -> Answers:
    selected_store = store or FakeRunStore()
    policies = policies or RuntimePolicies(store=InMemoryPolicyStore())
    return build_answers(
        store=selected_store,
        blob_store=selected_store,
        coordinator=coordinator or Coordinator(),
        retrieval=retrieval or FakeRetrieval(),
        capabilities=capabilities or FakeCapabilities(),
        capability_view=capability_view or CapabilityView(AnswerCapabilities(None, "unknown")),
        models=models or MagicMock(query_image_describer=MagicMock(return_value=MagicMock())),
        resources=resources or FakeResources(),
        bindings=bindings or static_source(),
        policies=policies,
        modules=modules
        or door_modules(
            policies=policies,
            memory_capability=memory_capability,
            agent_may_register=agent_may_register,
            record_caller=record_caller,
            bind_run=bind_run,
        ),
        access=access,
        child_roster_cursor_secret=b"answer-service-child-roster-test",
    )


def answer_run_request(**overrides: Any) -> AnswerRequest:
    values: dict[str, Any] = {"query": "why?", "workspaces": ("finance",)}
    values.update(overrides)
    return AnswerRequest(**values)


def pinned_roles() -> dict[str, Any]:
    """The models `_pinned_models` states, role by role."""
    return {role: ModelSettings(model=f"test-{role}") for role in MODEL_ROLE_NAMES}


def build_answer_executor(**overrides: Any) -> AnswerExecutor:
    executor = AnswerExecutor(
        **{
            "store": MagicMock(),
            "blob_store": MagicMock(),
            "warm": Mock(),
            "retrieve": AsyncMock(),
            "models": MagicMock(),
            "capabilities": MagicMock(),
            "resources": MagicMock(),
            "settings": AnswerExecutorSettings(
                default_top_k=10,
                default_chunk_top_k=20,
                semantic_highlights=SemanticHighlightSettings(
                    enabled=True,
                    timeout=10.0,
                    max_concurrency=8,
                    batch_size=8,
                    max_input_chars=4096,
                    cache_size=500,
                ),
            ),
            "telemetry": NOOP_TELEMETRY,
            # The models `_pinned_models` pins, on the revision the inputs these tests build name.
            "bindings": static_source(ModelSettings(model="test-default"), **pinned_roles()),
            "agent_layers": DeclaredLayers(),
            "sandbox": HostSandboxProvider(),
            "modules": registry_of(ToolShape(environment=True), Path()),
            **overrides,
        }
    )

    # These unit doubles replace execution; dedicated model-contract tests exercise preflight.
    executor.validate_active_prepared_input = Mock()
    return executor


def build_orchestrator(*, model=None, retrieve=None, **options):

    profile = answer_model_profile()

    async def default_retrieve(_query: str):
        return MagicMock(contexts={"chunks": [], "entities": [], "relationships": []}, trace={})

    return RunOrchestrator(
        hosts=corpus_hosts(retrieve or default_retrieve),
        context_factory=ContextAssembler,
        model_func=model,
        stream_model_func=None,
        model_profile=profile,
        telemetry=NOOP_TELEMETRY,
        **{"modules": registry_of(ToolShape(), Path()), "accepted": ACCEPTED, **options},
    )


def owner_with_subagents(tmp_path: Path, **options):
    """A parent that can compose path tools, so capability and authority both exist."""
    from dlightrag.engine.agent.run.children.subagents import SubagentHost

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model, **options)
    orchestrator.bind_agentspace(
        RunAgentspace(
            epoch=1,
            workspace=tmp_path,
            spill_dir=tmp_path / "spill",
            environment=HostEnvironment(tmp_path),
        )
    )
    orchestrator._subagent_host = SubagentHost()
    return orchestrator


def prepared_child(orchestrator, **request_kwargs):
    from dlightrag.engine.agent.run.children.subagents import ChildContextSnapshot, ChildRequest
    from dlightrag.engine.agent.session.ids import EntryId, SessionId

    return orchestrator.prepare_child_session(
        ChildRequest(objective="investigate", **request_kwargs),
        context_snapshot=ChildContextSnapshot.from_values(
            parent_session_id=SessionId.new(),
            parent_entry_id=EntryId.new(),
            depth=0,
            messages=[],
        ),
    )
