# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The effects a Run gives the Agent Runtime: assembling its request, calling its provider,
executing its tools and compacting its context, and the settlement each leaves."""

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

from dlightrag.engine.agent.run.children.persistence import (
    PersistChild,
)
from dlightrag.engine.agent.run.children.subagents import (
    SpawnAgentInput,
)
from dlightrag.engine.agent.run.errors import (
    RunInputError,
)
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator, fresh_prompt_cache
from dlightrag.engine.agent.run.phases import GENERATING, WORKING
from dlightrag.engine.agent.run.resource_settlement import attached_resource_update
from dlightrag.engine.agent.run.resources.registry import (
    FetchedResourceBytes,
    ResourceEffectOwner,
)
from dlightrag.engine.agent.run.session_notes import (
    SESSION_NOTES_DEGRADED_KEY,
    SessionNotesPlane,
)
from dlightrag.engine.agent.session.effects import EffectIntent, ToolResultEntry, canonical_json
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    ToolResultMessageEntry,
)
from dlightrag.engine.agent.session.ids import AttemptId, IntentId, SessionId
from dlightrag.engine.agent.session.operation import (
    ToolBatchItem,
)
from dlightrag.engine.agent.session.provider_failures import provider_failure
from dlightrag.engine.agent.session.registers import (
    RequestSnapshot,
)
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AgentSessionEvent,
    AssembledRequest,
    CompactionRequired,
    CompletionGate,
    CompletionGateDecision,
    OperationConflictError,
    OperationEffectFailed,
    RuntimeContext,
    SessionLeaseLostError,
    ToolEffectResult,
    ToolWaitRequested,
)
from dlightrag.engine.agent.skill_delivery import DeliveryFindings, label_unsealed
from dlightrag.engine.agent.tool_content import ToolTextPart, tool_content_attachments
from dlightrag.engine.agent.tools.capacity import fit_tool_result
from dlightrag.engine.agent.tools.contracts import (
    SourceOrder,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.bindings import MODEL_CONNECTION_REVOKED, ConnectionRevokedError
from dlightrag.engine.ai.capacity import CONTEXT_POLICY
from dlightrag.engine.ai.messages import AssistantTurn, carries_pixels
from dlightrag.engine.ai.providers.base import (
    provider_cache_hit_tokens,
    provider_cache_lifetime,
    provider_cache_write_tokens,
    provider_input_tokens,
    usage_counters,
)
from dlightrag.engine.ai.telemetry import Telemetry, bounded_telemetry_text, safe_log_text
from dlightrag.engine.ai.tokens import estimate_messages_tokens, estimate_tokens
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.ledger import (
    EvidenceLedger,
    has_unrepresentable_text,
)
from dlightrag.engine.runtime.blob_chunks import blob_digest, plan_blob
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.errors import (
    IncompatibleActiveRunError,
)
from dlightrag.engine.runtime.settlements import (
    AgentspaceInventoryUpdate,
    ArtifactAttachmentUpdate,
    CommittedSpillUpdate,
    CompleteBlobDescriptor,
    EffectHostUpdate,
    FetchedResourceSettlementUpdate,
    InventoryPathRecord,
    MemoryOperationSettlement,
    OpaqueEvidenceWrite,
    OpaqueFetchedResourceWrite,
)

logger = logging.getLogger(__name__)


def _elapsed_ms(started: float) -> int:
    """Whole milliseconds since one monotonic start mark, never negative."""
    return max(0, round((time.perf_counter() - started) * 1000))


#: Per-row framing the render budget does not charge as passage content: a label
#: line, a document heading, and a metadata line.
_ROW_FRAMING_TOKENS = 64


def _evidence_render_budget(
    *,
    capacity_tokens: int,
    result: ToolResult,
    pending_rows: int,
) -> int:
    """Return how many tokens one Tool may add as frozen evidence text.

    One absolute, model-aware capacity holds the Tool's own result plus the framing
    the renderer adds around passages. It is deliberately not shared out across the
    Tools of a batch and deliberately not derived from the compaction trigger:
    freezing is what keeps a passage reusable, so shrinking it to stay under a
    trigger would trade a permanent prefix for a turn that compaction can bound
    anyway. Both reference harnesses bound tool output only when pressure forces it.
    """
    usable = max(
        0,
        capacity_tokens - estimate_tokens(result.text_content) - _ROW_FRAMING_TOKENS * pending_rows,
    )
    return min(usable, max(0, capacity_tokens))


#: A reusable prefix below this size is cache-breakpoint noise, not a regression.
_CACHE_NOTICE_MIN_PROMPT_TOKENS = 8_192


def _ancestry(snapshot: Any) -> list[Any]:
    graph = getattr(snapshot, "graph", None)
    return list(graph.ancestry() if graph is not None else snapshot.entries)


def _reusable_prompt_tokens(
    snapshot: Any,
    request: RequestSnapshot,
    *,
    requested_at: datetime,
) -> int | None:
    """Return what this request can reuse: what the previous Agent request billed of its prefix.

    That request may belong to this Run or to an earlier one: the transcript only
    appends, so the part of its billed prompt that precedes what that Run composed for it alone
    bounds what a prefix cache can reuse now. What follows the transcript (the notes, memory and
    references a Run holds, its date and time) stands after a longer transcript each time and is
    read again, so this request's own tail is taken out of the billed prompt as the best measure
    of the previous one's: the same words within a Run, close to them across Runs. There is no
    measure when that request began longer ago than the lifetime its own usage says its writes
    were given (an hour where it asked for one and was granted it, otherwise the five minutes
    every provider keeps at least), when a compaction started a new prefix on purpose, or when the
    Session has none. Nor is there one when this request re-renders pixels after its transcript:
    they are never reusable, and nothing counts them before the provider does, which is also why
    the estimator anchor skips them.
    """
    for entry in reversed(_ancestry(snapshot)):
        if isinstance(entry, CompactionEntry):
            return None
        if isinstance(entry, AssistantMessageEntry):
            counts = usage_counters(entry.usage)
            lifetime = provider_cache_lifetime(counts).total_seconds()
            if _seconds_since_began(entry, requested_at) > lifetime or carries_pixels(
                request.messages
            ):
                return None
            billed = provider_input_tokens(counts)
            if billed is None:
                return None
            return max(0, billed - _tail_tokens(request))
    return None


def _seconds_since_began(entry: AssistantMessageEntry, requested_at: datetime) -> float:
    """How long before ``requested_at`` the request that ``entry`` answers began.

    A provider writes or refreshes a cache entry as it takes a request, and the entry lives from
    there, not from the end of the response: a response that took two minutes and a Tool that took
    three are five minutes of a five-minute life. The start is read back from when the response was
    recorded and how long the call took, which a call that left no record counts as nothing.
    """
    took_ms = entry.call.get("duration_ms") if isinstance(entry.call, Mapping) else None
    began = entry.timestamp - timedelta(
        milliseconds=took_ms if isinstance(took_ms, int | float) else 0
    )
    return max(0.0, (requested_at - began).total_seconds())


def _seconds_since_previous_request_began(snapshot: Any, requested_at: datetime) -> float | None:
    """Return how long before this request the lane's previous Agent request began, or None when
    the Session has none: the interval a cache entry's lifetime is spent against.

    A compaction between the two does not change it: the system and Tool prefix it leaves alone
    outlives the transcript beneath it.
    """
    entry = next(
        (
            entry
            for entry in reversed(_ancestry(snapshot))
            if isinstance(entry, AssistantMessageEntry)
        ),
        None,
    )
    if entry is None:
        return None
    return round(_seconds_since_began(entry, requested_at), 1)


def _tail_tokens(request: RequestSnapshot) -> int:
    """What a request holds after its transcript, which its provider cannot read from a cache the
    request before it wrote: the Run's own tail, counted as the estimator counts a message."""
    stable = getattr(request, "stable_prefix", None)
    if stable is None:
        return 0
    return estimate_messages_tokens(request.messages[stable:])


def _record_prompt_cache(
    trace: dict[str, Any],
    assistant: AssistantTurn,
    *,
    reusable_prompt_tokens: int | None = None,
    interval_seconds: float | None = None,
) -> None:
    """Aggregate one turn's prefix-cache hit against what the provider billed.

    A prefix cache is invisible until it breaks, and it breaks silently: this
    deployment ran nine consecutive turns at 0% hits while every turn looked
    healthy from the inside. The counters ride in the Run trace so a hit ratio is
    readable per Run, and a cold turn warns once so a regression reaches logs
    instead of only the provider's bill.

    A turn is cold when the provider reused less than half of what the previous
    request on its lane already billed. That reference is the Session's, not the
    Run's, so a follow-up Run's first turn is measured like any other: those turns
    were exempt, and a zero-hit rule would not have caught them anyway, because a
    question block in front of the transcript still let the system prompt and the
    Tool definitions hit (0.8k-7.8k of 70k-244k tokens).

    Each request also leaves one record of its own, the numbers beside the interval since the
    lane's previous request began, so that the cost of a cache that lapsed between two requests
    can be set against what a longer-lived one would cost (ADR 0015): the interval and the
    tokens the request read and wrote are the two columns that question needs, and nothing else
    in a Run's telemetry carries the first.
    """
    usage = assistant.usage_details if isinstance(assistant.usage_details, Mapping) else None
    counts = usage_counters(usage) or {}
    billed = provider_input_tokens(counts)
    if billed is None:
        return
    hit = provider_cache_hit_tokens(counts)
    written = provider_cache_write_tokens(counts)
    cache = trace.setdefault("prompt_cache", fresh_prompt_cache())
    cache["turns"] = int(cache["turns"]) + 1
    cache["prompt_tokens"] = int(cache["prompt_tokens"]) + billed
    cache["cache_hit_tokens"] = int(cache["cache_hit_tokens"]) + (hit or 0)
    cache["cache_write_tokens"] = int(cache["cache_write_tokens"]) + (written or 0)
    logger.info(
        "prompt cache of one model request",
        extra={
            "turn": cache["turns"],
            "prompt_tokens": billed,
            **({} if hit is None else {"cache_hit_tokens": hit}),
            **({} if written is None else {"cache_write_tokens": written}),
            **({} if interval_seconds is None else {"interval_seconds": interval_seconds}),
        },
    )
    reusable = min(billed, reusable_prompt_tokens or 0)
    if hit is not None and reusable >= _CACHE_NOTICE_MIN_PROMPT_TOKENS and hit * 2 < reusable:
        cache["cold_turns"] = int(cache["cold_turns"]) + 1
        logger.warning(
            "prompt cache reused %d of %d reusable tokens in a %d-token prompt",
            hit,
            reusable,
            billed,
            extra={
                "prompt_tokens": billed,
                "reusable_prompt_tokens": reusable,
                "turn": cache["turns"],
                "cache_hit_tokens": hit,
            },
        )


def _with_admitted_evidence(
    result: ToolResult,
    *,
    evidence: EvidenceLedger,
    budget_tokens: int,
    intent_key: str,
) -> ToolResult:
    """Freeze the evidence this Tool call admitted into its own model-visible text.

    Evidence reaches the model exactly once, inside the Tool result that produced
    it, and every later request replays those identical bytes. A per-request pack
    could not be reused by a provider prefix cache: it was re-rendered after the
    growing Session fold, so each turn re-billed the whole accumulated corpus at
    the full input rate while the fold itself stayed cached.

    Three shapes meet here, and the order between them is the Citation Contract's
    "label directly above the excerpt": the labels of passages this Tool's own result
    already carries, that result, then the passages it does not carry. A continuation
    stays last: ``fit_tool_result`` recognizes that suffix by identity, so nothing
    is spliced after it.

    A failed call admits nothing and returns unchanged, and a result the durable
    store cannot keep retracts the freeze so those rows render with a later Tool
    result instead of disappearing with the refused one.
    """
    if result.is_error:
        return result
    labels, rendered = evidence.take_admitted_text(
        budget_tokens=budget_tokens,
        intent_key=intent_key,
    )
    if not labels and not rendered:
        return result
    merged = _spliced_tool_text(result, labels=labels, rendered=rendered)
    if has_unrepresentable_text(merged):
        evidence.rollback_show(intent_key)
        return result
    return replace(
        result,
        parts=(ToolTextPart(merged), *tool_content_attachments(result.parts)),
    )


def _spliced_tool_text(
    result: ToolResult, *, labels: Sequence[tuple[str, str]], rendered: str
) -> str:
    """Splice evidence into a Tool's own text, keeping any continuation last.

    Each label goes directly above the passage it names. A passage the text does not hold
    verbatim, such as the pixels of a viewed image, has its label above the whole text.
    """
    text = result.text_content
    protected = result.protected_text
    if protected and text.endswith(protected):
        body, tail = text[: -len(protected)], protected
    else:
        body, tail = text, ""
    pieces: list[str] = []
    unplaced: list[str] = []
    emitted = searched = 0
    for passage, label in labels:
        at = body.find(passage, searched)
        if at < 0:
            unplaced.append(label)
            continue
        opens = at + len(passage) - len(passage.lstrip())
        pieces += (body[emitted:opens], f"{label}\n")
        emitted, searched = opens, at + len(passage)
    pieces.append(body[emitted:])
    spliced = "".join(pieces).strip()
    return "\n\n".join(part for part in ("\n".join(unplaced), spliced, rendered, tail) if part)


class FetchedResourceBuffer:
    """Fetched bytes partitioned by explicit Session and model tool call.

    :meth:`persist` is the buffer as a :data:`FetchedBytesSink`: bytes wait here until the intent that owns them
    settles, and :meth:`drain` hands them over then."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], dict[str, FetchedResourceBytes]] = {}

    async def persist(
        self,
        fetched: FetchedResourceBytes,
        owner: ResourceEffectOwner | None,
    ) -> None:
        key = (owner.execution_scope, owner.intent_id.value) if owner is not None else ("", "")
        self._items.setdefault(key, {})[fetched.resource_id] = fetched

    def drain(self, *, scope: str, intent_id: IntentId) -> tuple[FetchedResourceBytes, ...]:
        fetched = list(self._items.pop((scope, intent_id.value), {}).values())
        # Acceptance-time fetches happen before a tool task has a scope. Bind
        # them to the first durable settlement rather than sharing a live list.
        fetched.extend(self._items.pop(("", ""), {}).values())
        return tuple(fetched)


def _memory_operation_settlement(
    details: Mapping[str, Any] | None,
) -> MemoryOperationSettlement | None:
    """Decode the product-owned Memory receipt envelope; never infer from text."""
    if not isinstance(details, Mapping):
        return None
    raw = details.get("memory_operation")
    if not isinstance(raw, Mapping):
        return None
    operation = str(raw.get("operation") or "")
    outcome = str(raw.get("outcome") or "")
    if operation not in {"remember", "forget", "undo"}:
        return None
    if outcome not in {"changed", "unchanged", "rejected", "conflict"}:
        return None
    memory_ids = raw.get("memory_ids")
    return MemoryOperationSettlement(
        operation=operation,  # type: ignore[arg-type]
        outcome=outcome,  # type: ignore[arg-type]
        change_id=str(raw["change_id"]) if raw.get("change_id") else None,
        memory_ids=(
            tuple(str(memory_id) for memory_id in memory_ids)
            if isinstance(memory_ids, list | tuple)
            else ()
        ),
        kind=str(raw["kind"]) if raw.get("kind") else None,
        body=str(raw.get("body") or ""),
        supersedes_id=str(raw["supersedes_id"]) if raw.get("supersedes_id") else None,
        target_change_id=(str(raw["target_change_id"]) if raw.get("target_change_id") else None),
    )


def _artifact_attachment_update(
    details: Mapping[str, Any] | None,
    *,
    session_id: SessionId,
    intent_id: IntentId,
) -> ArtifactAttachmentUpdate | None:
    """Decode the product-owned attachment receipt; never infer it from text."""
    if not isinstance(details, Mapping):
        return None
    raw = details.get("artifact_attachment")
    if not isinstance(raw, Mapping):
        return None
    sources = raw.get("sources") or ()
    if not isinstance(sources, (list, tuple)) or not all(isinstance(item, str) for item in sources):
        raise ValueError("invalid Artifact attachment receipt")
    try:
        return ArtifactAttachmentUpdate(
            relative_path=str(raw["relative_path"]),
            label=str(raw.get("label") or ""),
            content_digest=str(raw["content_digest"]),
            size_bytes=int(raw["size_bytes"]),
            presentation=str(raw["presentation"]),
            session_id=session_id.value,
            intent_id=intent_id.value,
            sources=tuple(sources),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid Artifact attachment receipt") from exc


def _build_effect_host_update(
    *,
    session_id: SessionId,
    intent: EffectIntent,
    ledger_state: Callable[[], str] | None,
    fetched_buffer: FetchedResourceBuffer,
    execution_scope: str,
    tool_effects: ToolEffects,
    details: Mapping[str, Any] | None = None,
) -> EffectHostUpdate:
    """Convert one product Tool result into its typed atomic HostDelta."""
    evidence: tuple[OpaqueEvidenceWrite, ...] = ()
    if ledger_state is not None:
        encoded_ledger = ledger_state()
        if encoded_ledger != "{}":
            content = encoded_ledger.encode("utf-8")
            evidence = (
                OpaqueEvidenceWrite(
                    session_id=session_id.value,
                    intent_id=intent.intent_id.value,
                    result_ordinal=0,
                    content_digest=blob_digest(content),
                    locator_digest=blob_digest(b"{}"),
                    content=content,
                    locator=b"{}",
                ),
            )
    fetched_updates: list[FetchedResourceSettlementUpdate] = []
    fetched_digests: dict[str, str] = {}
    for fetched in fetched_buffer.drain(
        scope=execution_scope,
        intent_id=intent.intent_id,
    ):
        digest = blob_digest(fetched.content)
        fetched_digests[fetched.resource_id] = digest
        plan = plan_blob(fetched.content)
        fetched_updates.append(
            FetchedResourceSettlementUpdate(
                resource=OpaqueFetchedResourceWrite(
                    resource_id=fetched.resource_id,
                    ordinal=fetched.ordinal,
                    safe_name=fetched.filename,
                    media_type=fetched.mime_type,
                    capabilities={
                        "resource_kind": "web",
                        "admission_origin": fetched.admission_origin,
                        "acquisition": fetched.acquisition,
                        "resource_aliases": list(fetched.aliases),
                    },
                    blob_digest=plan.digest,
                    source_locator_digest=blob_digest(fetched.url.encode("utf-8")),
                    source_locator=fetched.url.encode("utf-8"),
                    session_id=session_id.value,
                    intent_id=intent.intent_id.value,
                ),
                complete_blob=CompleteBlobDescriptor(
                    digest=plan.digest,
                    total_bytes=plan.total_bytes,
                    chunks=tuple(
                        plan.chunk(fetched.content, index) for index in range(plan.chunk_count)
                    ),
                ),
            )
        )
    inventory = tool_effects.workspace_inventory
    attached_updates: list[FetchedResourceSettlementUpdate] = []
    for attached in tool_effects.attached_resources:
        fetched_digest = fetched_digests.get(attached.resource_id)
        if fetched_digest is not None:
            if fetched_digest != blob_digest(attached.content):
                raise ValueError("Web snapshot and tool attachment bytes disagree")
            continue
        attached_updates.append(
            attached_resource_update(
                attached, session_id=session_id.value, intent_id=intent.intent_id.value
            )
        )
    return EffectHostUpdate(
        evidence=evidence,
        fetched=(*fetched_updates, *attached_updates),
        committed_outputs=tuple(
            CommittedSpillUpdate(
                resource_id=output.resource_id,
                content_digest=output.content_digest,
                size_bytes=output.size_bytes,
                session_id=session_id.value,
                intent_id=intent.intent_id.value,
            )
            for output in tool_effects.committed_outputs
        ),
        workspace_inventory=(
            None
            if inventory is None
            else AgentspaceInventoryUpdate(
                upserts=tuple(
                    InventoryPathRecord(
                        relative_path=record.relative_path,
                        entry_type=record.entry_type,
                        size_bytes=record.size_bytes,
                        mode=record.mode,
                        content_digest=record.content_digest,
                    )
                    for record in inventory.upserts
                ),
                deletes=inventory.deletes,
                replace_all=inventory.replace_all,
            )
        ),
        artifact_attachment=(
            _artifact_attachment_update(
                details,
                session_id=session_id,
                intent_id=intent.intent_id,
            )
            if intent.tool_name == "attach_artifact"
            else None
        ),
        memory_operation=_memory_operation_settlement(details),
    )


class RunRuntimeEffects:
    """Answer Host adapters for the product-neutral AgentSessionRuntime effects."""

    def __init__(
        self,
        *,
        orchestrator: RunOrchestrator,
        telemetry: Telemetry,
        prepared: Any,
        session: RunSession,
        session_id: SessionId,
        fetched_buffer: FetchedResourceBuffer,
        persist_child_intent: PersistChild | None,
        validate_pins: Callable[[], None] | None = None,
        publish_provider_text: bool = False,
        session_fencing_epoch: int | None = None,
        session_notes: SessionNotesPlane | None = None,
        child_session_id: str = "",
    ) -> None:
        self._orchestrator = orchestrator
        self._child_session_id = child_session_id
        self._prepared = prepared
        self._session = session
        self._session_id = session_id
        self._session_fencing_epoch = (
            session.fencing_epoch if session_fencing_epoch is None else session_fencing_epoch
        )
        self._fetched_buffer = fetched_buffer
        self._persist_child_intent = persist_child_intent
        self._validate_pins = validate_pins
        self._publish_provider_text = publish_provider_text
        self._tools = {tool.name: tool for tool in prepared.tools}
        self._telemetry = telemetry
        self._session_notes = session_notes
        #: What each attempt at compacting this Run's history raised, in order.
        self._compaction_failures: list[str] = []
        #: Tracks the last EvidenceLedger generation serialized into an EffectHostUpdate so
        #: untouched tool calls skip full JSON serialization and SHA-256 hashing.
        prepared_evidence = getattr(prepared, "evidence", None)
        self._last_evidence_generation: int | None = (
            prepared_evidence.generation
            if isinstance(prepared_evidence, EvidenceLedger) and prepared_evidence.is_empty
            else None
        )
        self._last_evidence_intent_id: IntentId | None = None

    async def delivery_findings(self, context: RuntimeContext) -> DeliveryFindings:
        """The pre-delivery evidence for this Run, from the attempt's current ledger."""
        del context
        host = self._orchestrator.subagent_host
        if host is not None and await host.has_running_children():
            # Ending the turn while children are running parks the Run to wait for their
            # reactive wake notification rather than delivering the final answer.
            return DeliveryFindings()
        return self._orchestrator.delivery_findings()

    def completion_gate(self) -> CompletionGate:
        """Return a :class:`CompletionGate` applying this Run's Skill delivery checks and labels."""
        return _DeliveryCompletionGate(self.delivery_findings)

    async def assemble_request(
        self,
        context: RuntimeContext,
        *,
        compaction_declined: bool = False,
    ) -> AssembledRequest | CompactionRequired:
        await self._check_cancelled()
        self._check_pins()
        try:
            assembled = await self._orchestrator.assemble_runtime_request(
                self._prepared, context, compaction_declined=compaction_declined
            )
        except RunInputError as exc:
            raise OperationEffectFailed("context_overflow", str(exc)) from exc
        return (
            assembled if isinstance(assembled, CompactionRequired) else AssembledRequest(assembled)
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        await self._check_cancelled()
        self._check_pins()
        if self._prepared.streamed_terminal_text is not None:
            # The Session went on past a completion it streamed, after a steer, a
            # follow-up, a Child result or a correction: that draft is not the answer.
            await self._session.reset_output()
            self._prepared.streamed_terminal_text = None
            await self._session.enter_phase(WORKING)
        await emit_ephemeral(
            AgentSessionEvent(
                kind="model_start",
                session_id=context.session_id,
                lane_id=context.lane_id,
                operation_id=context.operation_id,
                commit_sequence=None,
                data={"attempt_id": attempt_id.value},
                ephemeral=True,
            )
        )
        emitted: list[str] = []
        reasoning_emitted = False

        async def emit_text(text: str) -> None:
            if not text:
                return
            if not emitted:
                await self._session.enter_phase(GENERATING)
            emitted.append(text)
            await self._session.emit_token(text)
            await emit_ephemeral(
                AgentSessionEvent(
                    kind="provider_delta",
                    session_id=context.session_id,
                    lane_id=context.lane_id,
                    operation_id=context.operation_id,
                    commit_sequence=None,
                    data={"text": text},
                    ephemeral=True,
                )
            )

        async def emit_reasoning(text: str) -> None:
            nonlocal reasoning_emitted
            if not text:
                return
            reasoning_emitted = True
            await self._session.emit_reasoning(text)

        requested_at = datetime.now(UTC)
        selected_model = self._prepared.model_func or getattr(
            self._orchestrator, "_model_func", None
        )
        provider_call_kwargs: dict[str, Any] = {
            "model_profile": self._prepared.model_profile,
            "model_func": self._prepared.model_func,
            "emit_text": emit_text if self._publish_provider_text else None,
            "emit_reasoning": emit_reasoning if self._publish_provider_text else None,
        }
        if getattr(selected_model, "supports_prompt_cache_key", False) is True:
            model_role = getattr(request, "model_role", "") or ""
            provider_call_kwargs["prompt_cache_key"] = (
                "dl-"
                + hashlib.sha256(
                    f"{context.session_id.value}:{context.lane_id.value}:{model_role}".encode()
                ).hexdigest()[:32]
            )
        try:
            assistant = await self._orchestrator.call_runtime_provider(
                request,
                **provider_call_kwargs,
            )
        except asyncio.CancelledError:
            raise
        except RunCancellationObserved as exc:
            if emitted or reasoning_emitted:
                await self._session.reset_output()
            raise AgentOperationCancelled(exc) from exc
        except Exception as exc:
            if emitted or reasoning_emitted:
                await self._session.reset_output()
            if isinstance(exc, ConnectionRevokedError):
                # The Connection was revoked since the last call: the Run fails with that kind,
                # and is not a provider failure to retry.
                raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, str(exc)) from exc
            raise provider_failure(exc) from exc

        streamed_text = "".join(emitted)
        # The Run's own model calls, not every Assistant Entry of its Session.
        self._prepared.agent_turn_count += 1
        self._prepared.trace["agent_turns"] = self._prepared.agent_turn_count
        _record_prompt_cache(
            self._prepared.trace,
            assistant,
            reusable_prompt_tokens=_reusable_prompt_tokens(
                context.snapshot,
                request,
                requested_at=requested_at,
            ),
            interval_seconds=_seconds_since_previous_request_began(context.snapshot, requested_at),
        )
        if assistant.tool_calls or streamed_text != assistant.text:
            if emitted:
                await self._session.reset_output()
            if assistant.tool_calls and emitted:
                await self._session.enter_phase(WORKING)
            self._prepared.streamed_terminal_text = None
        elif emitted:
            self._prepared.streamed_terminal_text = streamed_text

        await emit_ephemeral(
            AgentSessionEvent(
                kind="model_end",
                session_id=context.session_id,
                lane_id=context.lane_id,
                operation_id=context.operation_id,
                commit_sequence=None,
                data={
                    "attempt_id": attempt_id.value,
                    "stop_reason": assistant.stop_reason,
                    "tool_calls": len(assistant.tool_calls),
                },
                ephemeral=True,
            )
        )
        return assistant

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[EffectHostUpdate] | ToolWaitRequested:
        await self._check_cancelled()
        self._check_pins()
        spawn_request: SpawnAgentInput | None = None
        if item.tool_name == "spawn_agent":
            if isinstance(arguments.get("children"), list):
                spawn_request = SpawnAgentInput.model_validate(arguments)
                # Only capture parent transcript/evidence when at least one child requests
                # context="parent"; isolated children receive a zero-transcript snapshot.
                self._orchestrator.bind_child_context(
                    self._prepared,
                    context,
                    include_parent_context=any(
                        child.context == "parent" for child in spawn_request.children
                    ),
                )
            else:
                self._orchestrator.bind_child_context(self._prepared, context)
        if item.intent_id is None:
            raise RuntimeError("executable Tool item lost its IntentId")
        tool = self._tools.get(item.tool_name)
        if tool is None:
            raise RuntimeError(f"Tool contract unavailable: {item.tool_name}")
        await self._bind_subagent_intent(item, arguments, spawn=spawn_request)
        validated = (
            spawn_request
            if spawn_request is not None
            else tool.input_model.model_validate(arguments)
        )
        # The first subject the Tool itself reports for this call; the trace row names what the call
        # acted on without reading its arguments, and the value stays the Tool's own bounded line.
        subject: str | None = None

        async def update(result: ToolResult) -> None:
            nonlocal subject
            if subject is None and result.subject:
                subject = result.subject
            await emit_ephemeral(
                AgentSessionEvent(
                    kind="tool_update",
                    session_id=context.session_id,
                    lane_id=context.lane_id,
                    operation_id=context.operation_id,
                    commit_sequence=None,
                    data={
                        "tool_name": item.tool_name,
                        "call_id": item.call_id,
                        "source_index": item.source_index,
                        "text_chars": len(result.text_content),
                        **({"object_label": result.subject} if result.subject else {}),
                        # The facts a Tool reports about the call it is answering (the files
                        # attach_artifact checked), and nothing else in details.
                        **result.progress_facts,
                    },
                    ephemeral=True,
                )
            )

        started = time.perf_counter()
        await emit_ephemeral(
            AgentSessionEvent(
                kind="tool_start",
                session_id=context.session_id,
                lane_id=context.lane_id,
                operation_id=context.operation_id,
                commit_sequence=None,
                data={
                    "tool_name": item.tool_name,
                    "call_id": item.call_id,
                    "source_index": item.source_index,
                    "attempt_id": attempt_id.value,
                },
                ephemeral=True,
            )
        )
        runtime = ToolRuntime(
            call_id=item.call_id,
            tool_name=item.tool_name,
            intent_id=item.intent_id,
            execution_scope=self._session_id.value,
            fencing_epoch=self._session_fencing_epoch,
            _update_sink=update,
            _in_source_order=in_source_order,
        )
        async with self._telemetry.observe(
            "execute-agent-tool",
            input={
                "tool": item.tool_name,
                "arguments": bounded_telemetry_text(validated, max_length=2000),
            },
            metadata={"call_id": item.call_id, "intent_id": item.intent_id.value},
            # Required on an execute_tool span, and what HyperDX's tool column
            # reads. The name the model chose is what the transcript calls it, so
            # the tool's own name is the right value rather than the call id.
            tool=item.tool_name,
        ) as tool_trace:
            try:
                result = await tool.execute(validated, runtime)
            except RunCancellationObserved as exc:
                raise AgentOperationCancelled(exc) from exc
            except LeaseLostError as exc:
                raise SessionLeaseLostError(self._session_id.value) from exc
            except ConnectionRevokedError as exc:
                # A Connection the tool needed was revoked: the Run fails with that kind, as on the
                # provider path, and no other model answers in its place.
                raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, str(exc)) from exc
            tool_trace.update(
                output={
                    # What the call reports about itself first, then the Runtime's own facts, which
                    # no tool may state for it: a dashboard reads these to group a tool's calls by
                    # what they say about themselves.
                    **(result.telemetry or {}),
                    "is_error": result.is_error,
                    "cached": result.cached,
                }
            )
        # Everything below reads or writes what the batch shares: the evidence
        # freeze, the trace, the fetched-bytes buffer, and the Session notes.
        await in_source_order()
        if result.human_wait is not None:
            wait = result.human_wait
            return ToolWaitRequested(
                wait_id=wait.wait_id or item.intent_id.value,
                wait_kind=wait.wait_kind,
                prompt_payload=dict(wait.prompt_payload),
                expires_at=datetime.now(UTC) + timedelta(seconds=wait.ttl_seconds),
            )
        observation_capacity = CONTEXT_POLICY.observation_capacity(self._prepared.model_profile)
        # The passages the result may add are budgeted against the observation capacity, the
        # room one result is guaranteed. The ceiling the whole result is cut at is that same
        # figure (the policy holds one result to its guarantee), so the result and the evidence
        # added to it share one budget, and what does not fit below is re-rendered as handles.
        result_ceiling = CONTEXT_POLICY.tool_result_ceiling(self._prepared.model_profile)
        evidence = self._prepared.evidence
        if item.intent_id is None:
            raise RuntimeError("executable Tool item lost its IntentId")
        # The freeze is keyed by the Intent so re-executing it renders the same
        # bytes rather than committing a Tool result without its citation labels.
        intent_key = item.intent_id.value
        render_budget = _evidence_render_budget(
            capacity_tokens=observation_capacity,
            result=result,
            pending_rows=evidence.pending_row_count(),
        )
        result = _with_admitted_evidence(
            result,
            evidence=evidence,
            budget_tokens=render_budget,
            intent_key=intent_key,
        )
        fitted = fit_tool_result(
            result,
            max_tokens=result_ceiling,
        )
        if fitted.text_content != result.text_content:
            # The passages did not fit after all. Re-render them as their
            # re-readable handles rather than let `fit_tool_result` cut the tail:
            # a truncated excerpt is a passage the model was shown and cannot cite.
            evidence.rollback_show(intent_key)
            result = _with_admitted_evidence(
                result,
                evidence=evidence,
                budget_tokens=0,
                intent_key=intent_key,
            )
            fitted = fit_tool_result(result, max_tokens=result_ceiling)
        outcome = "failed" if fitted.is_error else "succeeded"
        # What the call states of Skills and reads is recorded once the Runtime has fitted it: a page
        # it cut is no read, and a SKILL.md page it cut was not handed over.
        self._orchestrator.record_settlement(
            item.tool_name,
            facts=fitted.facts,
            failed=fitted.is_error,
            truncated=fitted.observed_truncated,
            child=bool(self._child_session_id),
        )
        durable = ToolResultEntry(
            tool_name=item.tool_name,
            call_id=item.call_id,
            outcome=outcome,
            parts=fitted.parts,
            details=fitted.details,
            cached=fitted.cached,
            reader_text=fitted.reader_text,
            facts=fitted.facts,
        )
        self._prepared.trace["tool_observations"].append(
            {
                "tool": item.tool_name,
                "call_id": item.call_id,
                "outcome": outcome,
                "cached": fitted.cached,
                "is_error": fitted.is_error,
                "content_chars": len(fitted.text_content),
                "capacity_tokens": observation_capacity,
                "ceiling_tokens": result_ceiling,
                # The Runtime's own cut, readable from the event stream: a result that
                # describes work it did not finish is the defect this records against.
                "observed_truncated": fitted.observed_truncated,
                # The Tool's own one-line subject (search query, URL read, command, action), bounded
                # where ToolResult is constructed; absent when the Tool reports none.
                **({"subject": subject} if subject else {}),
            }
        )
        intent = EffectIntent(
            intent_id=item.intent_id,
            tool_name=item.tool_name,
            replay_policy=item.replay_policy,
            contract_version=item.contract_version,
            input_schema_digest=item.input_schema_digest,
            canonical_input=canonical_json(arguments),
            source_call_id=item.call_id,
        )
        for attachment in tool_content_attachments(durable.parts):
            if attachment.data:
                self._prepared.attachment_snapshots[attachment.resource_id] = attachment.data
                admissions = self._prepared.attachment_admissions
                admissions[attachment.resource_id] = admissions.get(attachment.resource_id, 0) + 1
        if self._last_evidence_intent_id is not None and _intent_fell_back_unrepresentable(
            context, self._last_evidence_intent_id
        ):
            self._last_evidence_generation = None
            self._last_evidence_intent_id = None
        current_gen = evidence.generation
        evidence_dirty = self._last_evidence_generation != current_gen
        delta = _build_effect_host_update(
            session_id=self._session_id,
            intent=intent,
            ledger_state=(lambda: _ledger_state_json(evidence)) if evidence_dirty else None,
            fetched_buffer=self._fetched_buffer,
            execution_scope=self._session_id.value,
            tool_effects=fitted.effects,
            details=fitted.details,
        )
        if evidence_dirty:
            self._last_evidence_generation = current_gen
            self._last_evidence_intent_id = item.intent_id if delta.evidence else None
        await self._promote_session_notes()
        return ToolEffectResult(durable, delta, _elapsed_ms(started))

    async def _promote_session_notes(self) -> None:
        """Promote the Session notes this Tool batch changed, and never fail the Run.

        Memory is best effort (ADR 0019): a Run that cannot promote a note keeps the
        working copy for its own turns and loses it with the Run, and the reason is
        stated on the Run's trace rather than raised.
        """
        plane = self._session_notes
        if plane is None:
            return
        reason = await plane.reconcile()
        if reason is not None:
            self._prepared.trace[SESSION_NOTES_DEGRADED_KEY] = reason

    async def compact(self, context: RuntimeContext, attempt: int) -> Any:
        try:
            result = await self._orchestrator.compact_runtime_context(
                self._prepared,
                context,
                attempt,
            )
            # A later compaction of this Run starts its own list of attempts.
            self._compaction_failures.clear()
            return result
        except asyncio.CancelledError:
            raise
        except RunCancellationObserved as exc:
            raise AgentOperationCancelled(exc) from exc
        except LeaseLostError as exc:
            raise SessionLeaseLostError(self._session_id.value) from exc
        except ConnectionRevokedError as exc:
            raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, str(exc)) from exc
        except (
            AgentOperationCancelled,
            SessionLeaseLostError,
            TransientDependencyError,
            OperationConflictError,
            OperationEffectFailed,
        ):
            raise
        except Exception as exc:
            self._compaction_failures.append(
                f"attempt {attempt} ({type(exc).__name__}): {safe_log_text(exc)}"
            )
            # The kernel keeps what the last attempt raised, so it carries every attempt's reason.
            raise RuntimeError("; ".join(self._compaction_failures)) from exc

    async def _bind_subagent_intent(
        self,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        *,
        spawn: SpawnAgentInput | None = None,
    ) -> None:
        if (
            self._persist_child_intent is None
            or item.tool_name != "spawn_agent"
            or item.intent_id is None
        ):
            return
        from dlightrag.engine.agent.run.children.subagents import child_session_id

        parsed = spawn if spawn is not None else SpawnAgentInput.model_validate(arguments)
        for position, request in enumerate(parsed.children):
            child_id = child_session_id(
                run_id=self._session.run_id,
                parent_session_id=self._session_id,
                parent_intent_id=item.intent_id,
                position=position,
            )
            await self._persist_child_intent(
                owner_id=self._session.owner_id,
                run_id=self._session.run_id,
                child_session_id=child_id.value,
                parent_session_id=self._session_id.value,
                parent_call_id=item.call_id,
                parent_intent_id=item.intent_id.value,
                objective=request.objective,
                context_mode=request.context,
                model_role=request.model_role,
                tools=request.tools,
            )

    def _check_pins(self) -> None:
        if self._validate_pins is None:
            return
        try:
            self._validate_pins()
        except IncompatibleActiveRunError as exc:
            raise OperationEffectFailed("plan_unavailable", str(exc)) from exc
        except ConnectionRevokedError as exc:
            raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, str(exc)) from exc

    async def _check_cancelled(self) -> None:
        try:
            await self._session.check_cancelled()
        except RunCancellationObserved as exc:
            raise AgentOperationCancelled(exc) from exc


def _intent_fell_back_unrepresentable(context: RuntimeContext, intent_id: IntentId) -> bool:
    """Detect whether the previous evidence-bearing Tool intent settled via synthetic fallback."""
    snapshot = getattr(context, "snapshot", None)
    entries = getattr(snapshot, "entries", ()) if snapshot is not None else ()
    for entry in reversed(entries[-8:]):
        if isinstance(entry, ToolResultMessageEntry) and entry.intent_id == intent_id:
            return (
                entry.result.outcome == "failed"
                and "returned content the durable store cannot keep" in entry.result.text_content
            )
    return False


class _DeliveryCompletionGate:
    """Host CompletionGate bridging Skill delivery findings and unsealed-answer labelling."""

    def __init__(self, check: Callable[[RuntimeContext], Any]) -> None:
        self._check = check

    async def evaluate(
        self,
        context: RuntimeContext,
        entry: AssistantMessageEntry,
    ) -> CompletionGateDecision:
        findings = await self._check(context)
        rewritten = label_unsealed(entry.content, findings.unsealed_labels)
        return CompletionGateDecision(
            warning_findings=findings.lines,
            rewritten_content=rewritten if rewritten != entry.content else None,
        )


def _ledger_state_json(evidence: EvidenceLedger) -> str:
    """The canonical durable Evidence state for Session settlement.

    An empty ledger serializes as ``{}`` so settlement can skip a no-op write.
    """
    return canonical_json({} if evidence.is_empty else evidence.durable_state())
