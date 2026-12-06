# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Run does to drive its Agent Operations: driving one to its end, taking the next input,
reading and acknowledging the controls a caller sent it, reporting its tool events, summing what it
used, and saying what an Operation that did not complete means for the Run.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from dlightrag.engine.agent.run.children.persistence import (
    ControlAcknowledger,
    ControlReader,
    ResearchRunStore,
)
from dlightrag.engine.agent.session.ids import LaneId, OperationId, SessionId
from dlightrag.engine.agent.session.operation import OperationFailed
from dlightrag.engine.agent.session.plan import RunShape
from dlightrag.engine.agent.session.registers import (
    LaneState,
    OperationMetaRegister,
    PendingInput,
)
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AgentSessionEvent,
    AgentSessionRuntime,
    FollowUpCommand,
    RuntimeContext,
    SessionLeaseLostError,
    SteerCommand,
)
from dlightrag.engine.agent.tools.contracts import TOOL_PROGRESS_FACT_KEYS
from dlightrag.engine.ai.bindings import MODEL_CONNECTION_REVOKED
from dlightrag.engine.ai.providers.base import usage_counters
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.settlements import EffectHostUpdate

CONNECTION_REVOKED_MESSAGE = (
    "A Model Connection this Run needs was revoked. An administrator enters its key again in "
    "Settings; then start a new Run."
)


def incomplete_operation_error(
    operation: Any, *, message: str, shape: RunShape = "research"
) -> RunExecutionError:
    """Classify a terminal Agent Operation failure into a public Run failure.

    A refused payload describes the *value*, not the stored Session, so it gets
    its own kind: the Run failed, but the conversation survives and can be used
    again. Generic messages stay as they were for every other terminal state.

    A Fast Answer fails with the public kind and message it always has: it ends its Operation
    with them in its detail, and a compaction that could not fit its model says so in its own
    words. Research keeps the one generic failure it has for every other cause.
    """
    if shape == "fast" and isinstance(operation.state, OperationFailed):
        if operation.state.kind == "answer_failed":
            failure = json.loads(operation.state.detail)
            return RunExecutionError(failure["kind"], failure["message"])
        if operation.state.kind == "compaction_failed":
            return RunExecutionError(
                "compaction_failed",
                "Fast Answer could not compact the conversation within model capacity.",
            )
    if isinstance(operation.state, OperationFailed) and (
        operation.state.kind == "payload_unrepresentable"
    ):
        return RunExecutionError(
            "payload_unrepresentable",
            f"The {'answer' if shape == 'fast' else 'research context'} could not be stored: it "
            "contained a character the durable store cannot keep.",
        )
    if isinstance(operation.state, OperationFailed) and (
        operation.state.kind == MODEL_CONNECTION_REVOKED
    ):
        return RunExecutionError(MODEL_CONNECTION_REVOKED, CONNECTION_REVOKED_MESSAGE)
    return RunExecutionError("run_execution_failed", message)


class RunRuntimeControls:
    """Translate ordered Answer control rows into typed Runtime controls.

    Control sequences count from one in every Run, so a command identity, which can
    become an Operation key in a Session other Runs share, names its Run.
    """

    def __init__(
        self,
        *,
        reader: Callable[[], Awaitable[tuple[Mapping[str, Any], ...]]],
        acknowledge: Callable[[tuple[int, ...]], Awaitable[bool]],
        run_id: str,
        check_cancelled: Callable[[], Awaitable[None]] | None = None,
        expose_origin: bool = False,
    ) -> None:
        self._reader = reader
        self._acknowledge = acknowledge
        self._run_id = run_id
        self._check_cancelled = check_cancelled
        self._expose_origin = expose_origin
        self._sequences: dict[str, int] = {}

    async def poll(self, context: RuntimeContext) -> tuple[Any, ...]:
        del context
        if self._check_cancelled is not None:
            await self._check_cancelled()
        commands: list[Any] = []
        for row in await self._reader():
            sequence = int(row.get("control_sequence") or 0)
            kind = str(row.get("kind") or "steer")
            content = str(row.get("content") or "")
            if self._expose_origin:
                content = f"{str(row.get('origin') or 'unknown').capitalize()} steer: {content}"
            command_id = f"answer-control:{self._run_id}:{sequence}"
            self._sequences[command_id] = sequence
            if kind == "follow_up":
                commands.append(
                    FollowUpCommand(
                        command_id=command_id,
                        input_id=command_id,
                        idempotency_key=command_id,
                        content=content,
                    )
                )
            else:
                commands.append(SteerCommand(command_id=command_id, content=content))
        return tuple(commands)

    async def acknowledge(self, command_ids: tuple[str, ...]) -> bool:
        sequences = tuple(self._sequences[command_id] for command_id in command_ids)
        return await self._acknowledge(sequences)


def run_tool_event_sink(
    session: RunSession,
) -> Callable[[AgentSessionEvent], Awaitable[None]]:
    async def publish(event: AgentSessionEvent) -> None:
        event_type = {
            "tool_start": "tool_start",
            "tool_update": "tool_progress",
            "tool_result_committed": "tool_end",
        }.get(event.kind)
        if event_type is None:
            return
        allowed = {
            "tool_name",
            "call_id",
            "source_index",
            "outcome",
            "duration_ms",
            "text_chars",
            "attempt_id",
            "object_label",
            # Set on a settlement only where the Runtime cut the result to the model's residual.
            "observed_truncated",
            *TOOL_PROGRESS_FACT_KEYS,
        }
        payload: dict[str, Any] = {
            key: value
            for key, value in event.data.items()
            if key in allowed and isinstance(value, (str, int, float, bool))
        }
        # A result's facts are a bounded structure rather than a scalar, so they pass the
        # metadata filter whole; the Tool already normalized them where it reported them.
        reported_facts = event.data.get("facts")
        if isinstance(reported_facts, Mapping):
            payload["facts"] = dict(reported_facts)
        if event.commit_sequence is not None:
            payload["session_commit_sequence"] = event.commit_sequence
        await session.emit_tool_event(event_type, payload)

    return publish


async def drive_run_operation(
    runtime: AgentSessionRuntime[EffectHostUpdate],
    *,
    session: RunSession,
    session_id: SessionId,
    operation_id: OperationId,
) -> Any:
    try:
        return await runtime.drive(session_id=session_id, operation_id=operation_id)
    except asyncio.CancelledError:
        if not session.cancel_requested:
            # Graceful process detach leaves the durable Operation resumable;
            # user cancellation marks the RunSession before interruption.
            raise
        await runtime.cancel(session_id=session_id, operation_id=operation_id)
        await runtime.close(session_id=session_id, operation_id=operation_id)
        raise
    except (RunCancellationObserved, AgentOperationCancelled) as exc:
        await runtime.cancel(session_id=session_id, operation_id=operation_id)
        await runtime.close(session_id=session_id, operation_id=operation_id)
        if isinstance(exc, AgentOperationCancelled):
            raise exc.reason from exc
        raise
    except SessionLeaseLostError as exc:
        raise LeaseLostError from exc


def oldest_pending_input(snapshot: Any, lane_id: LaneId) -> tuple[str, Any] | None:
    for record in snapshot.registers:
        if isinstance(record.value, PendingInput) and record.value.lane_id == lane_id:
            if not record.value.items:
                return None
            item = record.value.items[0]
            return item.idempotency_key, item.content
    return None


def held_operation(
    snapshot: AgentSessionSnapshot, lane_id: LaneId, *, holder: str
) -> OperationId | None:
    """Return the active Operation ``holder`` accepted on this Lane, if it has one."""
    state = snapshot.tree.lane(lane_id).state.value
    if not isinstance(state, LaneState):
        raise TypeError("Lane State register has the wrong value type")
    if state.holder != holder or state.active_operation_id is None:
        return None
    return OperationId(state.active_operation_id)


def accepted_operation_keys(snapshot: AgentSessionSnapshot) -> set[str]:
    """Return the key of every Operation the Session has accepted, so none is taken twice."""
    return {
        record.value.meta.idempotency_key
        for record in snapshot.registers
        if isinstance(record.value, OperationMetaRegister)
    }


def usage_from_snapshot_entries(*, snapshot_entries: Any) -> dict[str, int] | None:
    total: dict[str, int] = {}
    for entry in snapshot_entries or ():
        # An Entry records whichever usage shape its writer had; a Fast turn's record
        # is unwrapped rather than dropped, so its tokens still count here.
        for key, value in (usage_counters(getattr(entry, "usage", None)) or {}).items():
            total[key] = total.get(key, 0) + value
    return total or None


def fenced_control_reader(store: ResearchRunStore, session: RunSession) -> ControlReader:
    async def read(
        *,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        controls = await store.load_pending_agent_controls(
            owner_id=session.owner_id,
            run_id=session.run_id,
            worker_id=session.worker_id,
            fencing_epoch=session.fencing_epoch,
            target_session_id=target_session_id,
            target_operation_id=target_operation_id,
            child_fencing_epoch=child_fencing_epoch,
        )
        if controls is None:
            raise LeaseLostError
        return tuple(controls)

    return read


def fenced_control_ack(store: ResearchRunStore, session: RunSession) -> ControlAcknowledger:
    async def acknowledge(
        sequences: tuple[int, ...],
        *,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool:
        return await store.acknowledge_agent_controls(
            owner_id=session.owner_id,
            run_id=session.run_id,
            control_sequences=sequences,
            worker_id=session.worker_id,
            fencing_epoch=session.fencing_epoch,
            target_session_id=target_session_id,
            target_operation_id=target_operation_id,
            child_fencing_epoch=child_fencing_epoch,
        )

    return acknowledge


async def restore_durable_evidence(prepared: Any, repository: Any, session_id: SessionId) -> None:
    """Restore the latest durable Evidence state into the live ledger."""
    loader = getattr(repository, "load_latest_evidence", None)
    if loader is None or prepared is None:
        return
    latest = await loader(session_id)
    if latest is None:
        return
    import json as _json

    prepared.evidence.restore_ledger_state(_json.loads(latest.content.decode("utf-8")))
