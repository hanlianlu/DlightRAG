# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Child Sessions of a Run: what a Child is dispatched with, how it is driven under the lease
its parent holds, and the fenced writes it makes."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
from functools import partial
from typing import Any, Literal, cast, overload

from dlightrag.engine.agent.run.children.persistence import (
    ChildStore,
    ClaimChild,
    ControlAcknowledger,
    ControlReader,
    ListChildren,
    LoadChild,
    PersistChild,
    RenewChild,
)
from dlightrag.engine.agent.run.children.subagents import (
    CHILD_SAFETY_MAX_TURNS,
    ChildContextSnapshot,
    ChildOutcome,
    ChildRequest,
)
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer, RunRuntimeEffects
from dlightrag.engine.agent.run.execution.operations import (
    RunRuntimeControls,
    restore_durable_evidence,
    run_tool_event_sink,
    usage_from_snapshot_entries,
)
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.session_notes import (
    SessionNotesPlane,
)
from dlightrag.engine.agent.session.entries import AssistantMessageEntry
from dlightrag.engine.agent.session.ids import LaneId, OperationId, SessionId
from dlightrag.engine.agent.session.operation import (
    OperationCancelled,
    OperationCompleted,
    OperationFailed,
    WrapUpCause,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.provider_failures import (
    public_provider_rejection_message,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionRepository,
)
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AgentSessionRuntime,
    SessionLeaseLostError,
)
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.evidence.ledger import (
    EvidenceDelta,
    EvidenceLedger,
)
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.errors import (
    IncompatibleActiveRunError,
    RunExecutionError,
)
from dlightrag.engine.runtime.policy import RUN_LEASE_SECONDS
from dlightrag.engine.runtime.settlements import (
    EffectHostUpdate,
)

logger = logging.getLogger(__name__)
_CHILD_LEASE_HEARTBEAT_SECONDS = RUN_LEASE_SECONDS / 3
_CHILD_LEASE_RETRY_INITIAL_SECONDS = 1.0


def _child_agent_plan(prepared: Any, request: ChildRequest) -> AgentRunPlan:
    return AgentRunPlan.from_tools(
        prepared.tools,
        model_role=request.model_role,
        context_policy_revision=CONTEXT_POLICY_REVISION,
        model_identity=prepared.model_identity or {"role": request.model_role, "scope": "child"},
        model_profile=asdict(prepared.model_profile),
    )


def bound_child_dispatch_preparer(
    orchestrator: RunOrchestrator,
) -> Callable[[SessionId, ChildRequest, ChildContextSnapshot], Mapping[str, Any]]:
    """Freeze the reconstructible Child plan and budget before handle return."""

    def prepare(
        child_id: SessionId,
        request: ChildRequest,
        context_snapshot: ChildContextSnapshot,
    ) -> Mapping[str, Any]:
        prepared = orchestrator.prepare_child_session(
            request,
            context_snapshot=context_snapshot,
            child_session_id=child_id.value,
            # Planning must not reserve image budget; execution admits once.
            admit_images=False,
        )
        plan = _child_agent_plan(prepared, request)
        return {
            "plan": plan.canonical_payload(),
            "budget": {
                "provider_attempt_limit": plan.provider_attempt_limit,
                "compaction_attempt_limit": plan.compaction_attempt_limit,
                "model_profile": asdict(prepared.model_profile),
            },
            "host_state": {
                "inherits_parent_evidence": bool(context_snapshot.evidence_state),
                **({"max_turns": request.max_turns} if request.max_turns is not None else {}),
            },
        }

    return prepare


def bound_child_runner(
    *,
    orchestrator: RunOrchestrator,
    telemetry: Telemetry,
    repository: AgentSessionRepository[EffectHostUpdate],
    session: RunSession,
    fetched_buffer: FetchedResourceBuffer,
    parent_session_id: SessionId,
    child_store: ChildStore | None = None,
    persist_child_runtime: PersistChild | None = None,
    claim_child: ClaimChild | None = None,
    renew_child: RenewChild | None = None,
    load_child: LoadChild | None = None,
    load_child_status: LoadChild | None = None,
    restore_child_attachments: Callable[
        [SessionId, ChildContextSnapshot], Awaitable[Mapping[str, bytes]]
    ]
    | None = None,
    control_reader: ControlReader | None = None,
    control_ack: ControlAcknowledger | None = None,
    is_detaching: Callable[[], bool] | None = None,
    session_notes: SessionNotesPlane | None = None,
    close_agent_page: Callable[[str], Awaitable[None]] | None = None,
    validate_child_pins: Callable[[str], None] | None = None,
) -> Callable[[SessionId, ChildRequest, str, ChildContextSnapshot], Awaitable[ChildOutcome]]:
    async def run_child(
        child_id: SessionId,
        request: ChildRequest,
        parent_call_id: str,
        context_snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        return await run_child_session(
            orchestrator=orchestrator,
            telemetry=telemetry,
            repository=repository,
            session=session,
            fetched_buffer=fetched_buffer,
            child_id=child_id,
            request=request,
            parent_call_id=parent_call_id,
            parent_session_id=parent_session_id,
            context_snapshot=context_snapshot,
            child_store=child_store,
            persist_child_runtime=persist_child_runtime,
            claim_child=claim_child,
            renew_child=renew_child,
            load_child=load_child,
            load_child_status=load_child_status,
            restore_child_attachments=restore_child_attachments,
            control_reader=control_reader,
            control_ack=control_ack,
            is_detaching=is_detaching,
            session_notes=session_notes,
            close_agent_page=close_agent_page,
            # Each effect of a Child checks the Connection of the Child's own role.
            validate_pins=(
                partial(validate_child_pins, request.model_role)
                if validate_child_pins is not None
                else None
            ),
        )

    return run_child


async def run_child_session(
    *,
    orchestrator: RunOrchestrator,
    telemetry: Telemetry,
    repository: AgentSessionRepository[EffectHostUpdate],
    session: RunSession,
    fetched_buffer: FetchedResourceBuffer,
    child_id: SessionId,
    request: ChildRequest,
    parent_call_id: str,
    parent_session_id: SessionId,
    context_snapshot: ChildContextSnapshot,
    child_store: ChildStore | None = None,
    persist_child_runtime: PersistChild | None = None,
    claim_child: ClaimChild | None = None,
    renew_child: RenewChild | None = None,
    load_child: LoadChild | None = None,
    load_child_status: LoadChild | None = None,
    restore_child_attachments: Callable[
        [SessionId, ChildContextSnapshot], Awaitable[Mapping[str, bytes]]
    ]
    | None = None,
    control_reader: ControlReader | None = None,
    control_ack: ControlAcknowledger | None = None,
    is_detaching: Callable[[], bool] | None = None,
    session_notes: SessionNotesPlane | None = None,
    close_agent_page: Callable[[str], Awaitable[None]] | None = None,
    validate_pins: Callable[[], None] | None = None,
) -> ChildOutcome:
    """Run or restore one Child through the same deep AgentSessionRuntime.

    A Child shares its parent Run's working copy, so it promotes the Session's notes
    under the same lease: a note a Child writes must reach memory at the Child's own
    Tool settlement, not only if the parent happens to settle another one. The page it
    drove in the Run's Agent Browser closes when its drive ends, however it ends, so a
    Child that is continued starts without one.
    """
    persist_fn = child_store.persist_child if child_store is not None else persist_child_runtime
    claim_fn = child_store.claim_child if child_store is not None else claim_child
    renew_fn = child_store.renew_child if child_store is not None else renew_child
    load_full_fn = child_store.load_child if child_store is not None else load_child
    load_status_fn = (
        child_store.load_child_status
        if child_store is not None
        else (load_child_status or load_child)
    )
    if persist_fn is None or claim_fn is None:
        raise ValueError("Child session execution requires ChildStore or persist/claim callbacks")
    if context_snapshot.parent_session_id != parent_session_id:
        raise RunExecutionError(
            "run_execution_failed",
            "Child ContextSnapshot parent identity changed.",
        )
    if request.context == "parent" and context_snapshot.attachment_occurrences:
        if restore_child_attachments is None:
            raise ValueError("Child attachment recovery requires the accepted occurrence pins")
        orchestrator.restore_child_attachment_snapshots(
            await restore_child_attachments(child_id, context_snapshot)
        )
    prepared = orchestrator.prepare_child_session(
        request,
        context_snapshot=context_snapshot,
        child_session_id=child_id.value,
    )
    plan = _child_agent_plan(prepared, request)
    accepted_dispatch: dict[str, Any] | None = None
    if load_full_fn is not None:
        accepted_dispatch = await load_full_fn(
            owner_id=session.owner_id,
            run_id=session.run_id,
            child_session_id=child_id.value,
        )
    already_persisted = (
        isinstance(accepted_dispatch, Mapping)
        and isinstance(accepted_dispatch.get("plan"), Mapping)
        and isinstance(accepted_dispatch.get("context_snapshot"), Mapping)
        and bool(accepted_dispatch["context_snapshot"].get("parent_entry_id"))
    )
    if not already_persisted:
        await persist_fn(
            owner_id=session.owner_id,
            run_id=session.run_id,
            child_session_id=child_id.value,
            parent_session_id=parent_session_id.value,
            parent_call_id=parent_call_id,
            objective=request.objective,
            context_mode=request.context,
            model_role=request.model_role,
            tools=request.tools,
            depth=context_snapshot.depth + 1,
            context_snapshot=context_snapshot.canonical_payload(),
            plan=plan.canonical_payload(),
            budget={
                "provider_attempt_limit": plan.provider_attempt_limit,
                "compaction_attempt_limit": plan.compaction_attempt_limit,
                "model_profile": asdict(prepared.model_profile),
            },
            host_state={
                "inherits_parent_evidence": bool(context_snapshot.evidence_state),
                **({"max_turns": request.max_turns} if request.max_turns is not None else {}),
            },
        )
        if load_full_fn is not None:
            accepted_dispatch = await load_full_fn(
                owner_id=session.owner_id,
                run_id=session.run_id,
                child_session_id=child_id.value,
            )
    accepted_operation_key = f"child-session:{child_id.value}"
    accepted_operation_id: str | None = None
    if load_full_fn is not None:
        persisted_plan_payload = (
            accepted_dispatch.get("plan") if accepted_dispatch is not None else None
        )
        if not isinstance(persisted_plan_payload, Mapping) or not isinstance(
            accepted_dispatch, Mapping
        ):
            raise IncompatibleActiveRunError(
                "Accepted Child Session is missing its pinned Agent Plan"
            )
        persisted_plan = AgentRunPlan.from_payload(cast(Mapping[str, Any], persisted_plan_payload))
        if persisted_plan.canonical_payload() != plan.canonical_payload():
            raise IncompatibleActiveRunError(
                "Child Session Agent Plan differs from its accepted tool contracts"
            )
        plan = persisted_plan
        accepted_operation_key = str(
            accepted_dispatch.get("operation_key") or accepted_operation_key
        )
        accepted_operation_id = str(accepted_dispatch.get("operation_id") or "") or None
    claimed = await _claim_child_epoch(
        session=session,
        child_id=child_id,
        claim_fn=claim_fn,
        load_status_fn=load_status_fn,
    )
    if isinstance(claimed, ChildOutcome):
        return claimed
    child_epoch = claimed
    child_repository = repository
    bind_child = getattr(repository, "for_child", None)
    if callable(bind_child):
        child_repository = cast(
            AgentSessionRepository[EffectHostUpdate],
            bind_child(child_id, fencing_epoch=child_epoch),
        )
    existing_snapshot = await child_repository.load(child_id)
    if existing_snapshot.commit_sequence > 0:
        from dlightrag.engine.agent.session.fold import project_session_messages

        messages = project_session_messages(
            existing_snapshot.graph.ancestry(), existing_snapshot.active_projection
        )
        orchestrator.admit_child_history(prepared, messages)
        orchestrator.restore_runtime_snapshot(prepared, existing_snapshot)
        await restore_durable_evidence(prepared, child_repository, child_id)
    effects = RunRuntimeEffects(
        orchestrator=orchestrator,
        telemetry=telemetry,
        prepared=prepared,
        session=session,
        session_id=child_id,
        session_fencing_epoch=child_epoch,
        fetched_buffer=fetched_buffer,
        persist_child_intent=None,
        validate_pins=validate_pins,
        session_notes=session_notes,
        child_session_id=child_id.value,
    )

    controls = _build_child_controls(
        control_reader=control_reader,
        control_ack=control_ack,
        session=session,
        child_id=child_id,
        get_operation_id=lambda: accepted_operation_id,
        child_epoch=child_epoch,
        load_status_fn=load_status_fn,
    )
    runtime = AgentSessionRuntime(
        repository=child_repository,
        effects=effects,
        tools=prepared.tools,
        fencing_epoch=child_epoch,
        holder=session.run_id,
        provider_attempt_limit=plan.provider_attempt_limit,
        event_sink=run_tool_event_sink(session, child_session_id=child_id.value),
        controls=controls,
        # A Child returns research to its parent; it never attaches the Skill's deliverable.
        # Running the parent's completion gate here makes every Child wait on a verifier it
        # cannot satisfy (the observed 3-child failure), so the Child settlement is clean.
        completion_gate=None,
        max_turns=request.max_turns or CHILD_SAFETY_MAX_TURNS,
    )
    accepted = await runtime.accept(
        session_id=child_id,
        lane_id=LaneId.main(),
        idempotency_key=accepted_operation_key,
        content=request.objective,
        plan=plan,
        run_context=prepared.context.run_context_block(),
    )
    if accepted_operation_id is not None and accepted.operation_id.value != accepted_operation_id:
        raise IncompatibleActiveRunError(
            "Child Operation identity differs from its durable dispatch envelope"
        )
    accepted_operation_id = accepted.operation_id.value
    try:
        cancellation_requested = False
        if load_status_fn is not None:
            current = await load_status_fn(
                owner_id=session.owner_id,
                run_id=session.run_id,
                child_session_id=child_id.value,
            )
            cancellation_requested = bool(
                current is not None and current.get("cancel_requested_at") is not None
            )
        if cancellation_requested:
            await runtime.cancel(
                session_id=child_id,
                operation_id=accepted.operation_id,
            )
        operation = await _drive_child_with_lease_renewal(
            runtime,
            owner_id=session.owner_id,
            run_id=session.run_id,
            session_id=child_id,
            operation_id=accepted.operation_id,
            child_fencing_epoch=child_epoch,
            renew_child=renew_fn,
        )
    except asyncio.CancelledError:
        if is_detaching is not None and is_detaching():
            raise
        await runtime.cancel(session_id=child_id, operation_id=accepted.operation_id)
        operation = await runtime.close(session_id=child_id, operation_id=accepted.operation_id)
    except (RunCancellationObserved, AgentOperationCancelled) as exc:
        await runtime.cancel(session_id=child_id, operation_id=accepted.operation_id)
        await runtime.close(session_id=child_id, operation_id=accepted.operation_id)
        if isinstance(exc, AgentOperationCancelled):
            raise exc.reason from exc
        raise
    except SessionLeaseLostError as exc:
        raise LeaseLostError from exc
    finally:
        if close_agent_page is not None:
            await close_agent_page(child_id.value)
    snapshot = await child_repository.load(child_id)
    orchestrator.restore_runtime_snapshot(prepared, snapshot, ended=operation.state)
    await restore_durable_evidence(prepared, child_repository, child_id)
    status, summary = _child_terminal_status_and_summary(
        prepared=prepared,
        request=request,
        state=operation.state,
    )
    return ChildOutcome(
        status=status,
        summary=summary,
        handles=tuple(prepared.evidence.citation_handles()),
        usage=_usage_from_operation(snapshot=snapshot, operation=operation.state),
        delta=_delta_from_ledger(prepared.evidence),
        child_session_id=child_id.value,
        evidence_state=prepared.evidence.durable_state(),
        operation_id=accepted.operation_id.value,
        fencing_epoch=child_epoch,
    )


def _build_child_controls(
    *,
    control_reader: ControlReader | None,
    control_ack: ControlAcknowledger | None,
    session: RunSession,
    child_id: SessionId,
    get_operation_id: Callable[[], str | None],
    child_epoch: int,
    load_status_fn: LoadChild | None,
) -> RunRuntimeControls | None:
    if control_reader is None or control_ack is None:
        return None

    async def check_child_cancelled() -> None:
        if load_status_fn is None:
            return
        current = await load_status_fn(
            owner_id=session.owner_id,
            run_id=session.run_id,
            child_session_id=child_id.value,
        )
        if current is None:
            raise LeaseLostError
        if current.get("cancel_requested_at") is not None:
            raise asyncio.CancelledError

    async def read_child_controls() -> tuple[Mapping[str, Any], ...]:
        rows = await control_reader(
            target_session_id=child_id.value,
            target_operation_id=get_operation_id(),
            child_fencing_epoch=child_epoch,
        )
        return tuple(rows)

    async def acknowledge_child_controls(sequences: tuple[int, ...]) -> bool:
        return bool(
            await control_ack(
                sequences,
                target_session_id=child_id.value,
                target_operation_id=get_operation_id(),
                child_fencing_epoch=child_epoch,
            )
        )

    return RunRuntimeControls(
        reader=read_child_controls,
        acknowledge=acknowledge_child_controls,
        run_id=session.run_id,
        check_cancelled=check_child_cancelled,
        expose_origin=True,
    )


async def _claim_child_epoch(
    *,
    session: RunSession,
    child_id: SessionId,
    claim_fn: ClaimChild,
    load_status_fn: LoadChild | None,
) -> int | ChildOutcome:
    while True:
        child_epoch = await claim_fn(
            owner_id=session.owner_id,
            run_id=session.run_id,
            child_session_id=child_id.value,
        )
        if isinstance(child_epoch, int):
            return child_epoch
        await session.check_cancelled()
        if bool(getattr(session, "lease_lost", False)):
            raise LeaseLostError
        if load_status_fn is not None:
            current = await load_status_fn(
                owner_id=session.owner_id,
                run_id=session.run_id,
                child_session_id=child_id.value,
            )
            if current is None:
                raise LeaseLostError
            if str(current.get("status")) != "running":
                host_state = current.get("host_state")
                payload: Any = (
                    cast(Mapping[str, Any], host_state).get("terminal_outcome")
                    if isinstance(host_state, Mapping)
                    else None
                )
                if not isinstance(payload, Mapping):
                    raise RunExecutionError(
                        "run_execution_failed",
                        "Terminal Child Session lost its durable outcome.",
                    )
                return ChildOutcome.from_durable_payload(cast(Mapping[str, Any], payload))
        # Parent and Child leases can expire at slightly different instants.
        # Park rather than treating a still-live older Child fence as failure.
        await asyncio.sleep(1)


def _child_terminal_status_and_summary(
    *,
    prepared: Any,
    request: ChildRequest,
    state: Any,
) -> tuple[Literal["succeeded", "failed", "cancelled"], str]:
    if isinstance(state, OperationCompleted):
        status: Literal["succeeded", "failed", "cancelled"] = "succeeded"
    elif isinstance(state, OperationCancelled):
        status = "cancelled"
    elif isinstance(state, OperationFailed):
        status = "failed"
    else:
        raise RunExecutionError(
            "run_execution_failed",
            "Child Agent Runtime returned a non-terminal operation.",
        )
    cut_short = _cut_short(state)
    if cut_short is None:
        if status == "succeeded":
            summary = _child_summary(prepared, status)
        elif (
            isinstance(state, OperationFailed)
            and state.kind == "provider_unavailable"
            and (provider_rejection := public_provider_rejection_message(state.detail)) is not None
        ):
            summary = f"Child session failed: {provider_rejection}"
        else:
            summary = f"Child session {status}."
    else:
        stopped = (
            f"at its {request.max_turns or CHILD_SAFETY_MAX_TURNS}-turn ceiling"
            if cut_short == "turn_budget_exhausted"
            else "for repeating the same calls"
        )
        note = f"[Child stopped {stopped}; collected evidence handles remain attached.]"
        partial = (
            prepared.last_turn.assistant.text.strip() if prepared.last_turn is not None else ""
        )
        summary = f"{partial}\n\n{note}" if partial else note
    return status, summary


async def _drive_child_with_lease_renewal(
    runtime: AgentSessionRuntime[EffectHostUpdate],
    *,
    owner_id: str,
    run_id: str,
    session_id: SessionId,
    operation_id: OperationId,
    child_fencing_epoch: int,
    renew_child: RenewChild | None,
) -> Any:
    if renew_child is None:
        return await runtime.drive(session_id=session_id, operation_id=operation_id)

    async def renew_forever() -> None:
        retry_delay: float | None = None
        while True:
            await asyncio.sleep(
                _CHILD_LEASE_HEARTBEAT_SECONDS if retry_delay is None else retry_delay
            )
            try:
                renewed = await renew_child(
                    owner_id=owner_id,
                    run_id=run_id,
                    child_session_id=session_id.value,
                    child_fencing_epoch=child_fencing_epoch,
                )
            except LeaseLostError:
                raise
            except Exception:
                # Retry promptly with bounded exponential backoff rather than sleeping
                # a full heartbeat interval and risking lease expiry.
                if retry_delay is None:
                    retry_delay = min(
                        _CHILD_LEASE_RETRY_INITIAL_SECONDS,
                        _CHILD_LEASE_HEARTBEAT_SECONDS / 2,
                    )
                else:
                    retry_delay = min(retry_delay * 2, _CHILD_LEASE_HEARTBEAT_SECONDS)
                logger.warning(
                    "Child Session %s lease heartbeat failed; retrying in %.2fs",
                    session_id.value,
                    retry_delay,
                    exc_info=True,
                )
                continue
            if renewed is not True:
                raise LeaseLostError
            retry_delay = None

    drive_task = asyncio.create_task(
        runtime.drive(session_id=session_id, operation_id=operation_id)
    )
    heartbeat_task = asyncio.create_task(renew_forever())
    try:
        done, _pending = await asyncio.wait(
            (drive_task, heartbeat_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if drive_task in done:
            return await drive_task
        drive_task.cancel()
        await asyncio.gather(drive_task, return_exceptions=True)
        exception = heartbeat_task.exception()
        if exception is not None:
            raise exception
        raise LeaseLostError
    finally:
        if not drive_task.done():
            drive_task.cancel()
        heartbeat_task.cancel()
        await asyncio.gather(drive_task, heartbeat_task, return_exceptions=True)


def _cut_short(state: object) -> WrapUpCause | None:
    """Why a settled Child's report did not end by its own choice, or ``None``.

    A Child made to answer reports it on its completed state; one whose wrap-up turn still gave
    no answer failed under the same name.
    """
    if isinstance(state, OperationCompleted):
        return None if state.wrap_up is None else state.wrap_up.cause
    if isinstance(state, OperationFailed) and state.kind in (
        "turn_budget_exhausted",
        "repeated_call_loop",
    ):
        return state.kind
    return None


def _child_summary(prepared: Any, status: str) -> str:
    text = prepared.last_turn.assistant.text if prepared.last_turn is not None else ""
    return text.strip() or f"Child session {status}."


def _usage_from_operation(*, snapshot: Any, operation: Any) -> dict[str, int] | None:
    """Attribute only settled Assistant turns of the current Child Operation.

    Failed/cancelled states also pin their completed turn count. An immediate
    rejection has zero turns, never the preceding Operation's Session usage.
    """
    if operation.turn_count < 1:
        return None
    terminal_sequence = next(
        (
            entry.sequence
            for entry in snapshot.entries
            if entry.entry_id == getattr(operation, "assistant_entry_id", None)
        ),
        snapshot.last_entry_sequence if not isinstance(operation, OperationCompleted) else None,
    )
    if terminal_sequence is None:
        return None
    assistants = [
        entry
        for entry in snapshot.entries
        if isinstance(entry, AssistantMessageEntry) and entry.sequence <= terminal_sequence
    ]
    return usage_from_snapshot_entries(snapshot_entries=assistants[-operation.turn_count :])


def _delta_from_ledger(evidence: EvidenceLedger) -> EvidenceDelta:
    return EvidenceDelta(
        new_chunks=len(evidence.passages),
        new_entities=len(evidence.entities),
        new_relationships=len(evidence.relationships),
    )


async def durable_child_usage(
    list_children: ListChildren,
    *,
    owner_id: str,
    run_id: str,
) -> dict[str, int]:
    """Aggregate settled child usage so recovery matches uninterrupted execution."""
    rows = await list_children(owner_id=owner_id, run_id=run_id)
    aggregate: dict[str, int] = {}
    for raw_row in rows or ():
        row: Any = raw_row
        if not isinstance(row, Mapping):
            continue
        row_map = cast(Mapping[str, Any], row)
        operation_usage = row_map.get("operation_usage")
        usages: list[Any] = (
            cast(list[Any], operation_usage)
            if isinstance(operation_usage, list) and operation_usage
            else [row_map.get("usage")]
        )
        for usage in usages:
            if not isinstance(usage, Mapping):
                continue
            usage_map = cast(Mapping[Any, Any], usage)
            for key, value in usage_map.items():
                if isinstance(value, int) and not isinstance(value, bool):
                    name = str(key)
                    aggregate[name] = aggregate.get(name, 0) + value
    return aggregate


@overload
def check_child_write[**P](
    method: Callable[P, Awaitable[dict[str, Any] | Literal[False]]],
    *,
    false_is_lease_loss: Literal[True] = True,
) -> Callable[P, Awaitable[dict[str, Any]]]: ...


@overload
def check_child_write[**P, R](
    method: Callable[P, Awaitable[R]],
    *,
    false_is_lease_loss: bool = True,
) -> Callable[P, Awaitable[R]]: ...


def check_child_write[**P, R](
    method: Callable[P, Awaitable[R]],
    *,
    false_is_lease_loss: bool = True,
) -> Callable[P, Awaitable[R]]:
    """Check a lease-bound write without erasing its arguments or result type.

    The caller binds the parent fence with partial. Reject overrides so a late
    payload cannot replace that authority, including on unchecked Python calls.
    False is an operation-specific outcome for finish/expiry; None from claim
    means another child worker owns the lease and must pass through unchanged.
    """

    async def write(*args: P.args, **kwargs: P.kwargs) -> R:
        if "worker_id" in kwargs or "fencing_epoch" in kwargs:
            raise TypeError("Child writes cannot override their parent Run fence")
        held = await method(*args, **kwargs)
        if held is False and false_is_lease_loss:
            raise LeaseLostError
        return cast(R, held)

    return write
