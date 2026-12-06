# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Fast's Answer under the shared runtime (ADR 0124, decision 3).

Fast is an Answer with no tools and one model call. The kernel persists the request before it
calls the provider, so Fast's retrieval belongs to assembling that request: compaction is decided
first, against Fast's own targets and through the kernel's compaction states, so retrieval plans
from the history the model will receive; then retrieval runs, the evidence is packed under Fast's
rules, and the Request Snapshot commits in one transaction with the packed evidence it was built
from. A crash before that commit repeats an assembly that only reads, and a crash after it sends the
same request again and finalizes against the same evidence. The packed evidence lives in that
record and in the Run's result, never in the Session, whose User Entry stays the question.

Every failure leaves this module typed: a kernel exception carries its own meaning (cancelled,
fenced, deferred), and anything else ends the Operation with the public kind and message the Answer
fails with, never as a runtime fault that would stop the Session from accepting its next turn.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, NoReturn, Protocol

from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.application.answer.errors import ANSWER_STREAM_FAILED, public_answer_failure
from dlightrag.application.answer.fast.composer import NO_CONTEXT_DISCLAIMER, FastComposer
from dlightrag.engine.agent.run.compaction import CompactionCoordinator, CompactionUnavailable
from dlightrag.engine.agent.run.continuation_handles import compose_session_notes
from dlightrag.engine.agent.run.history import HistoryProjectionTarget
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.session.effects import canonical_json
from dlightrag.engine.agent.session.entries import (
    CompactionEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import (
    PriorTurns,
    conversation_messages,
    project_session_messages,
)
from dlightrag.engine.agent.session.ids import EntryId, IntentId, LaneId, SessionId
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.projection import ContextProjection
from dlightrag.engine.agent.session.registers import RequestSnapshot
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AssembledRequest,
    CompactionRequired,
    CompactionResult,
    OperationEffectFailed,
    ProviderAttemptFailed,
    ProviderContextOverflow,
    RuntimeContext,
    SessionLeaseLostError,
    ToolEffectResult,
)
from dlightrag.engine.agent.session.transactions import HostDeltaSettlement
from dlightrag.engine.ai.bindings import MODEL_CONNECTION_REVOKED, ConnectionRevokedError
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.providers.base import is_provider_context_overflow
from dlightrag.engine.ai.telemetry import safe_log_text
from dlightrag.engine.dependencies import TransientDependencyError, classify_transient_dependency
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.citations.parser import clean_invalid_citations
from dlightrag.engine.evidence.citations.streaming import aclose_answer_stream
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.runtime.agentspace import AgentspaceStore
from dlightrag.engine.runtime.blob_chunks import blob_digest
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.settlements import EffectHostUpdate, OpaqueEvidenceWrite

#: How the effects ask retrieval for what the question needs: the question and the history the
#: model will receive, planned as Fast plans it (the question is rewritten against the history).
type Retrieve = Callable[[str, Sequence[Mapping[str, Any]]], Awaitable[RetrievalResult]]


class EvidenceReader(Protocol):
    """Where a Run's last packed evidence is read back from, once its request is committed."""

    async def load_latest_evidence(self, session_id: SessionId) -> OpaqueEvidenceWrite | None: ...


@dataclass(frozen=True, slots=True)
class FastAnswer:
    """What a Run resolved to Fast needs to answer: its collaborators, resolved once."""

    composer: FastComposer
    #: The answer model's streaming completion, which leases its client for each call.
    complete: Callable[..., Awaitable[Any]]
    retrieve: Retrieve
    #: The model calls Fast reaches, each with the exact serializer of its zero-evidence request.
    targets: tuple[HistoryProjectionTarget, ...]
    model_profile: ModelProfile
    #: The pictures that came with the question, and the budget they and the evidence share.
    query_images: list[dict[str, Any]] | None
    image_budget: RunImageBudget | None


@dataclass(frozen=True, slots=True)
class PackedEvidence:
    """What retrieval returned, as the request Fast sent states it: the ledger and its traces."""

    ledger: EvidenceLedger
    #: What retrieval and packing report of themselves, which the Answer's trace carries.
    trace: dict[str, Any]

    def record(self) -> bytes:
        return canonical_json(
            {**self.ledger.durable_state(), "fast": {"trace": self.trace}}
        ).encode("utf-8")

    @classmethod
    def restored(cls, content: bytes) -> PackedEvidence:
        state = json.loads(content.decode("utf-8"))
        ledger = EvidenceLedger()
        ledger.restore_ledger_state(state)
        return cls(ledger, dict(state["fast"]["trace"]))


class FastRuntimeEffects:
    """The effects of one Fast Operation: assemble its request, call its model once, compact."""

    def __init__(
        self,
        *,
        query: str,
        session: RunSession,
        answer: FastAnswer,
        lane_id: LaneId,
        evidence: EvidenceReader,
        caller_history: PriorTurns | None,
        memory_text: str,
        hydrate: Callable[[list[dict[str, Any]]], None],
        compaction: CompactionCoordinator,
        workspace_store: AgentspaceStore | None,
        compaction_profile: ModelProfile,
    ) -> None:
        self._query = query
        self._session = session
        self._answer = answer
        self._lane_id = lane_id
        self._evidence_reader = evidence
        self._caller_history = caller_history
        self._memory_text = memory_text
        self._hydrate = hydrate
        self._compaction = compaction
        self._workspace_store = workspace_store
        self._compaction_profile = compaction_profile
        self._packed: PackedEvidence | None = None
        #: Set once a model call has begun to stream, so a later assembly knows what the client
        #: was shown, and the context overflow that last sent the kernel to compact.
        self._streamed = False
        self._overflow: Exception | None = None
        #: What compacting the history reported, across the attempts this Run made at it.
        self.compaction_trace: dict[str, Any] = {}
        self._compaction_failures: list[dict[str, Any]] = []

    async def packed_evidence(self, session_id: SessionId) -> PackedEvidence:
        """The evidence the Run's request was built from: this attempt's, or the last committed."""
        if self._packed is None:
            latest = await self._evidence_reader.load_latest_evidence(session_id)
            if latest is None:
                # The request was committed without the evidence it was built from: the Answer
                # cannot be finalized, and nothing about the Session is wrong.
                raise OperationEffectFailed(
                    "answer_failed",
                    json.dumps({"kind": ANSWER_STREAM_FAILED, "message": "Answer run failed."}),
                )
            self._packed = PackedEvidence.restored(latest.content)
        return self._packed

    # ------------------------------------------------------------------
    # Assembling the request
    # ------------------------------------------------------------------

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest[EffectHostUpdate] | CompactionRequired:
        try:
            await self._session.check_cancelled()
            history = self._history(context.snapshot, context.snapshot.active_projection)
            if (
                self._caller_history is None
                and not compaction_declined
                and not _targets_fit(measure_targets(history, self._answer.targets))
            ):
                return CompactionRequired()
            if self._streamed:
                # An earlier request began to answer and the kernel is assembling another (it
                # compacted after an overflow): what the client was shown is not this Answer.
                await self._session.reset_output()
                self._streamed = False
            await self._session.enter_phase("searching")
            retrieval = await self._answer.retrieve(self._query, history.messages)
            await self._session.check_cancelled()
            self._hydrate(history.messages)
            request = await asyncio.to_thread(
                self._answer.composer.compose,
                self._query,
                corpus_evidence(retrieval.contexts),
                conversation_history=history,
                memory_text=self._memory_text,
                current_images=self._answer.query_images,
                image_budget=self._answer.image_budget,
            )
            packed = PackedEvidence(request.ledger, {**retrieval.trace, **request.trace})
            snapshot = RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=getattr(context.state, "turn_count", 0) + 1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=request.messages,
                tools=[],
                tool_choice="none",
                max_tokens=request.max_output_tokens,
            )
            content = packed.record()
        except Exception as exc:
            self._fail(exc, context)
        intent = IntentId.new()
        self._packed = packed
        return AssembledRequest(
            snapshot,
            HostDeltaSettlement(
                intent,
                EffectHostUpdate(
                    evidence=(
                        OpaqueEvidenceWrite(
                            session_id=context.session_id.value,
                            intent_id=intent.value,
                            result_ordinal=0,
                            content_digest=blob_digest(content),
                            locator_digest=blob_digest(b"{}"),
                            content=content,
                            locator=b"{}",
                        ),
                    )
                ),
            ),
        )

    def _history(
        self, snapshot: AgentSessionSnapshot, projection: ContextProjection | None
    ) -> PriorTurns:
        """The conversation the model receives before this turn's question.

        A Session that holds no history yet is answered from the history its caller was accepted
        with; one that does is answered from what it holds, folded as Fast folds it: the
        questions and answers alone, with no handle to re-read a call Fast never made.
        """
        if self._caller_history is not None:
            return self._caller_history
        return fast_history(snapshot, self._lane_id, projection)

    # ------------------------------------------------------------------
    # The one model call
    # ------------------------------------------------------------------

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: Any,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        del attempt_id, emit_ephemeral
        stream: Any = None
        try:
            await self._session.check_cancelled()
            packed = await self.packed_evidence(context.session_id)
            await self._session.enter_phase("generating")
            usage: dict[str, Any] = {}
            holder: dict[str, Any] = {}
            options: dict[str, Any] = {
                "messages": request.messages,
                "stream": True,
                "usage_holder": usage,
                "call_holder": holder,
                "model_profile": self._answer.model_profile,
            }
            if request.max_tokens is not None:
                options["max_tokens"] = request.max_tokens
            stream = await self._answer.complete(**options)
            parts: list[str] = []
            if not packed.ledger.items:
                # Nothing admitted: the answer is general knowledge, and says so first.
                parts.append(f"{NO_CONTEXT_DISCLAIMER}\n\n")
                self._streamed = True
                await self._session.emit_token(parts[0])
            async for chunk in stream:
                parts.append(chunk)
                self._streamed = True
                await self._session.emit_token(chunk)
            indexer = CitationIndexer()
            indexer.build_index(packed.ledger.passages)
            cleaned = clean_invalid_citations(indexer, "".join(parts))
            # The Session keeps the answer as the Run settles it: citations the evidence cannot
            # back removed, and the rest resolved, so a later turn is shown what the reader was.
            answer = finalize_answer(cleaned, packed.ledger.items).answer
        except Exception as exc:
            if is_provider_context_overflow(exc):
                self._overflow = exc
                raise ProviderContextOverflow from exc
            self._fail(exc, context, provider=True)
        finally:
            await aclose_answer_stream(stream)
        return AssistantTurn(
            text=answer,
            tool_calls=(),
            stop_reason="stop",
            usage_details=usage.get("usage_details"),
            cost_details=usage.get("cost_details"),
            call=holder.get("call"),
        )

    async def execute_tool(self, *_args: Any, **_kwargs: Any) -> ToolEffectResult[EffectHostUpdate]:
        raise AssertionError("a Fast Answer composes no tools")

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------

    async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
        """Prepare one projection that satisfies every call Fast reaches, or fail the attempt.

        A summary that still leaves a call over its target is a failed attempt, and the kernel
        asks again with a shorter tail, as it does when nothing is left to summarize.
        """
        snapshot = context.snapshot
        targets = self._answer.targets
        before = measure_targets(self._history(snapshot, snapshot.active_projection), targets)
        tail = CONTEXT_POLICY.retained_tail_target(self._compaction_profile) // (
            2 ** max(0, attempt - 1)
        )
        notes = (
            compose_session_notes(await self._workspace_store.load_inventory())
            if self._workspace_store is not None
            else []
        )
        trace: dict[str, Any] = {}
        try:
            projection, outcome = await self._compaction.prepare(
                snapshot,
                tail_target_tokens=tail,
                accounted_before=max(item["input_tokens"] for item in before.values()),
                # Fast has no ledger at compaction (it happens before retrieval), and naming
                # citation numbers the model never saw is worse than naming none.
                run_notes=notes,
                trace=trace,
            )
            after = measure_targets(self._history(snapshot, projection), targets)
            if not _targets_fit(after):
                overflowing = ", ".join(name for name, item in after.items() if _overflows(item))
                raise ValueError(f"prepared Fast projection still exceeds targets: {overflowing}")
        except SessionLeaseLostError:
            raise
        except Exception as exc:
            if isinstance(exc, CompactionUnavailable) and attempt >= _attempt_limit(context):
                # No tail the policy could pick leaves anything to summarize.
                if self._overflow is None:
                    # Over the trigger with no complete exchange to summarize is a property of
                    # the Session, so the Run goes on against the history it holds, and a
                    # request that cannot fit still fails on the hard input limit, by name.
                    return CompactionResult(declined=str(exc))
                # The provider refused the request and nothing can make it shorter: the Answer
                # ends as the overflow it could not help.
                kind, message = public_answer_failure(self._overflow)
                raise OperationEffectFailed(
                    "answer_failed", json.dumps({"kind": kind, "message": message})
                ) from exc
            self._compaction_failures.append(
                {
                    "attempt": attempt,
                    "stage": "prepare",
                    "error_type": type(exc).__name__,
                    "detail": safe_log_text(exc),
                }
            )
            # The kernel keeps what the last attempt raised, so it carries every attempt's reason.
            raise RuntimeError(
                "; ".join(
                    f"attempt {failure['attempt']} ({failure['error_type']}): {failure['detail']}"
                    for failure in self._compaction_failures
                )
            ) from exc
        self.compaction_trace = {
            **trace,
            "fast_compaction_attempt": attempt,
            **(
                {"fast_compaction_retries": list(self._compaction_failures)}
                if self._compaction_failures
                else {}
            ),
            "fast_compaction_targets": {
                name: {
                    "input_tokens_before": before[name]["input_tokens"],
                    "input_tokens_after": after[name]["input_tokens"],
                    "input_limit_tokens": after[name]["input_limit_tokens"],
                }
                for name in before
            },
        }
        return CompactionResult(
            projection=projection,
            entry=CompactionEntry(
                entry_id=EntryId.new(),
                session_id=context.session_id,
                timestamp=datetime.now(UTC),
                projection_id=projection.projection_id,
                summary=projection.summary,
                covered_through_sequence=projection.covered_through_sequence,
                first_retained_sequence=projection.first_retained_sequence,
                covered_through_entry_id=projection.covered_through_entry_id,
                first_retained_entry_id=projection.first_retained_entry_id,
                source_digest=projection.source_digest,
                call=(
                    # Fast summarizes on the query role, as it answers on it.
                    outcome.call.payload(
                        role="query",
                        plan_digest=context.meta.plan_digest,
                        answer_shape=context.meta.answer_shape,
                    )
                    if outcome.call is not None
                    else None
                ),
            ),
        )

    # ------------------------------------------------------------------
    # Failures
    # ------------------------------------------------------------------

    def _fail(self, exc: Exception, context: RuntimeContext, *, provider: bool = False) -> NoReturn:
        """Raise the kernel's own exception for ``exc``, chained to it unless it is that one."""
        typed = self._typed(exc, context, provider=provider)
        if typed is exc:
            raise exc
        raise typed from exc

    def _typed(
        self, exc: Exception, context: RuntimeContext, *, provider: bool = False
    ) -> Exception:
        """The kernel's own exception for this one, so it never reaches the runtime as a fault.

        Cancellation, fencing and a dependency outage keep the meaning the kernel gives them; a
        revoked Connection says so; and anything else ends the Operation with the public kind and
        message the Answer fails with. A model call that failed for a transient reason defers the
        Run, since Fast asks its model once and a retry here would ask twice.
        """
        if isinstance(
            exc,
            AgentOperationCancelled
            | SessionLeaseLostError
            | TransientDependencyError
            | OperationEffectFailed
            | ProviderAttemptFailed
            | ProviderContextOverflow,
        ):
            return exc
        if isinstance(exc, RunCancellationObserved):
            return AgentOperationCancelled(exc)
        if isinstance(exc, LeaseLostError):
            return SessionLeaseLostError(context.session_id.value)
        if isinstance(exc, ConnectionRevokedError):
            return OperationEffectFailed(MODEL_CONNECTION_REVOKED, str(exc))
        component = classify_transient_dependency(exc, component_hint="providers")
        if component == "providers" and provider:
            return ProviderAttemptFailed(
                "Model provider is temporarily unavailable", retryable=True
            )
        if component is not None:
            return TransientDependencyError(component, str(exc))
        kind, message = public_answer_failure(exc)
        return OperationEffectFailed(
            "answer_failed", json.dumps({"kind": kind, "message": message})
        )


# ----------------------------------------------------------------------
# The conversation Fast is answering inside
# ----------------------------------------------------------------------


def fast_history(
    snapshot: AgentSessionSnapshot, lane_id: LaneId, projection: ContextProjection | None
) -> PriorTurns:
    """The Lane's conversation before the question this turn answers, as Fast folds it.

    Fast is shown what was asked and answered and nothing of the work in between, so a tool call
    or a handle to re-read one is left out. A question that was never answered is carried by the
    fold only while it is the one directly before this turn's, which then continues it.
    """
    ancestry = replace(snapshot, selected_lane_id=lane_id).graph.ancestry()
    semantic = [entry for entry in ancestry if not isinstance(entry, CompactionEntry)]
    if not semantic or not isinstance(semantic[-1], UserMessageEntry):
        raise ValueError("Fast lost the current accepted User Entry")
    messages = project_session_messages(
        ancestry,
        projection,
        # Fast composes no tools, so its history must not name re-read calls.
        re_readable_handles=False,
    )
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("Fast compaction projection did not retain the current User query")
    return PriorTurns(conversation_messages(messages[:-1]))


def measure_targets(
    history: PriorTurns, targets: Sequence[HistoryProjectionTarget]
) -> dict[str, dict[str, int]]:
    """Measure the history with the exact serializer of every call Fast reaches."""
    measured: dict[str, dict[str, int]] = {}
    for target in targets:
        if target.name in measured:
            raise ValueError(f"duplicate Fast history target: {target.name}")
        measured[target.name] = {
            "input_tokens": target.measure_input(history.messages, history.episodic_summary),
            "input_limit_tokens": target.acceptance_limit(CONTEXT_POLICY),
        }
    return measured


def _attempt_limit(context: RuntimeContext) -> int:
    """How many attempts at compaction the Run's Plan allows the kernel."""
    return AgentRunPlan.from_payload(json.loads(context.meta.plan_json)).compaction_attempt_limit


def _overflows(item: Mapping[str, int]) -> bool:
    return item["input_tokens"] > item["input_limit_tokens"]


def _targets_fit(measured: Mapping[str, Mapping[str, int]]) -> bool:
    return not any(_overflows(item) for item in measured.values())


__all__ = [
    "EvidenceReader",
    "FastAnswer",
    "FastRuntimeEffects",
    "PackedEvidence",
    "fast_history",
    "measure_targets",
]
