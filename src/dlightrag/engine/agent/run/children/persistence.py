# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Agent persistence contracts and the callbacks bound to a parent Run lease.

The PostgreSQL adapter satisfies AgentRunStore at composition. Tool-definition
Hosts may remain unbound; a live Run binds every callback through this contract.
JSON documents remain opaque here; method names, arguments and outcomes do not.
"""

import inspect
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, cast

from dlightrag.engine.runtime.coordinator import LeaseLostError


class PersistChild(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        parent_session_id: str,
        parent_call_id: str,
        parent_intent_id: str | None = None,
        objective: str | None = None,
        context_mode: str | None = None,
        model_role: str | None = None,
        tools: Sequence[str] | None = None,
        depth: int = 1,
        context_snapshot: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        host_state: Mapping[str, Any] | None = None,
    ) -> Awaitable[object]: ...


class ClaimChild(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> Awaitable[int | None]: ...


class RenewChild(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, child_session_id: str, child_fencing_epoch: int
    ) -> Awaitable[bool]: ...


class LoadChild(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> Awaitable[dict[str, Any] | None]: ...


class ListChildren(Protocol):
    def __call__(self, *, owner_id: str, run_id: str) -> Awaitable[tuple[dict[str, Any], ...]]: ...


class LoadChildTranscript(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> Awaitable[tuple[dict[str, Any], ...]]: ...


class FinishChild(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        usage: Mapping[str, int] | None = None,
        child_fencing_epoch: int | None = None,
    ) -> Awaitable[bool]: ...


class CancelChild(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        cancellation_origin: str = "parent",
    ) -> Awaitable[bool]: ...


class ReleaseChildren(Protocol):
    def __call__(self, *, owner_id: str, run_id: str) -> Awaitable[bool]: ...


class SteerChild(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> Awaitable[dict[str, Any]]: ...


class ContinueChild(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
    ) -> Awaitable[dict[str, Any]]: ...


class ReplyChildGuidance(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> Awaitable[dict[str, Any]]: ...


class CreateChildGuidance(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        parent_session_id: str,
        question: str,
        expires_after_seconds: int,
        child_fencing_epoch: int,
    ) -> Awaitable[dict[str, Any] | None]: ...


class LoadChildGuidance(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, request_id: str
    ) -> Awaitable[dict[str, Any] | None]: ...


class WaitChildGuidance(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, request_id: str, timeout_seconds: float
    ) -> Awaitable[dict[str, Any] | None]: ...


class ExpireChildGuidance(Protocol):
    def __call__(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        child_fencing_epoch: int,
    ) -> Awaitable[bool]: ...


class ListChildGuidance(Protocol):
    def __call__(
        self, *, owner_id: str, run_id: str, parent_session_id: str
    ) -> Awaitable[tuple[dict[str, Any], ...]]: ...


class AgentRunStore(Protocol):
    """Required persistence for the agent, distinct from generic RunStore."""

    async def upsert_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        parent_session_id: str,
        parent_call_id: str,
        worker_id: str,
        fencing_epoch: int,
        parent_intent_id: str | None = None,
        objective: str | None = None,
        context_mode: str | None = None,
        model_role: str | None = None,
        tools: Sequence[str] | None = None,
        depth: int = 1,
        context_snapshot: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        host_state: Mapping[str, Any] | None = None,
    ) -> bool: ...

    async def claim_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        worker_id: str,
        fencing_epoch: int,
    ) -> int | None: ...

    async def heartbeat_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        worker_id: str,
        fencing_epoch: int,
        child_fencing_epoch: int,
    ) -> bool: ...

    async def load_child_session(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None: ...

    async def list_child_sessions(
        self, *, owner_id: str, run_id: str
    ) -> tuple[dict[str, Any], ...]: ...

    async def load_agent_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[dict[str, Any], ...]: ...

    async def finish_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        worker_id: str,
        fencing_epoch: int,
        usage: Mapping[str, int] | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool: ...

    async def request_child_cancellation(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        worker_id: str,
        fencing_epoch: int,
        cancellation_origin: str = "parent",
    ) -> bool: ...

    async def release_child_sessions(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int
    ) -> bool: ...

    async def enqueue_child_control(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> dict[str, Any] | Literal[False]: ...

    async def continue_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> dict[str, Any] | Literal[False]: ...

    async def reply_child_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> dict[str, Any] | Literal[False]: ...

    async def create_child_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        parent_session_id: str,
        question: str,
        expires_after_seconds: int,
        worker_id: str,
        fencing_epoch: int,
        child_fencing_epoch: int,
    ) -> dict[str, Any] | None: ...

    async def load_child_guidance(
        self, *, owner_id: str, run_id: str, request_id: str
    ) -> dict[str, Any] | None: ...

    async def wait_for_child_guidance(
        self, *, owner_id: str, run_id: str, request_id: str, timeout_seconds: float
    ) -> dict[str, Any] | None: ...

    async def expire_child_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        worker_id: str,
        fencing_epoch: int,
        child_fencing_epoch: int,
    ) -> bool: ...

    async def list_pending_child_guidance(
        self, *, owner_id: str, run_id: str, parent_session_id: str
    ) -> tuple[dict[str, Any], ...]: ...

    async def load_pending_agent_controls(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> tuple[dict[str, Any], ...] | None: ...

    async def acknowledge_agent_controls(
        self,
        *,
        owner_id: str,
        run_id: str,
        control_sequences: Sequence[int],
        worker_id: str,
        fencing_epoch: int,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool: ...


class ControlReader(Protocol):
    def __call__(
        self,
        *,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> Awaitable[tuple[Mapping[str, Any], ...]]: ...


class ControlAcknowledger(Protocol):
    def __call__(
        self,
        sequences: tuple[int, ...],
        *,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> Awaitable[bool]: ...


class ChildStore(Protocol):
    """Typed lease-fenced persistence contract for Child Sessions and guidance.

    Implementations bind the parent Run's worker identity and fencing epoch internally
    and raise ``LeaseLostError`` whenever a fenced write loses the parent lease.
    """

    async def persist_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        parent_session_id: str,
        parent_call_id: str,
        parent_intent_id: str | None = None,
        objective: str | None = None,
        context_mode: str | None = None,
        model_role: str | None = None,
        tools: Sequence[str] | None = None,
        depth: int = 1,
        context_snapshot: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        host_state: Mapping[str, Any] | None = None,
    ) -> object: ...

    async def claim_child(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> int | None: ...

    async def renew_child(
        self, *, owner_id: str, run_id: str, child_session_id: str, child_fencing_epoch: int
    ) -> bool: ...

    async def load_child(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None: ...

    async def load_child_status(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None: ...

    async def list_children(self, *, owner_id: str, run_id: str) -> tuple[dict[str, Any], ...]: ...

    async def list_child_statuses(
        self, *, owner_id: str, run_id: str
    ) -> tuple[dict[str, Any], ...]: ...

    async def load_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[dict[str, Any], ...]: ...

    async def finish_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        usage: Mapping[str, int] | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool: ...

    async def request_cancel(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        cancellation_origin: str = "parent",
    ) -> bool: ...

    async def release_children(self, *, owner_id: str, run_id: str) -> bool: ...

    async def steer_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def continue_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
    ) -> dict[str, Any]: ...

    async def reply_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def create_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        parent_session_id: str,
        question: str,
        expires_after_seconds: int,
        child_fencing_epoch: int,
    ) -> dict[str, Any] | None: ...

    async def load_guidance(
        self, *, owner_id: str, run_id: str, request_id: str
    ) -> dict[str, Any] | None: ...

    async def wait_guidance(
        self, *, owner_id: str, run_id: str, request_id: str, timeout_seconds: float
    ) -> dict[str, Any] | None: ...

    async def expire_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        child_fencing_epoch: int,
    ) -> bool: ...

    async def list_guidance(
        self, *, owner_id: str, run_id: str, parent_session_id: str
    ) -> tuple[dict[str, Any], ...]: ...


class FencedChildStore:
    """``ChildStore`` adapter binding one parent Run's lease onto an ``AgentRunStore``."""

    def __init__(
        self,
        store: AgentRunStore,
        *,
        worker_id: str,
        fencing_epoch: int,
    ) -> None:
        self._store = store
        self._worker_id = worker_id
        self._fencing_epoch = fencing_epoch

    async def persist_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        parent_session_id: str,
        parent_call_id: str,
        parent_intent_id: str | None = None,
        objective: str | None = None,
        context_mode: str | None = None,
        model_role: str | None = None,
        tools: Sequence[str] | None = None,
        depth: int = 1,
        context_snapshot: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        host_state: Mapping[str, Any] | None = None,
    ) -> bool:
        held = await self._store.upsert_child_session(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            parent_session_id=parent_session_id,
            parent_call_id=parent_call_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            parent_intent_id=parent_intent_id,
            objective=objective,
            context_mode=context_mode,
            model_role=model_role,
            tools=tools,
            depth=depth,
            context_snapshot=context_snapshot,
            plan=plan,
            budget=budget,
            host_state=host_state,
        )
        if held is False:
            raise LeaseLostError
        return held

    async def claim_child(self, *, owner_id: str, run_id: str, child_session_id: str) -> int | None:
        return await self._store.claim_child_session(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
        )

    async def renew_child(
        self, *, owner_id: str, run_id: str, child_session_id: str, child_fencing_epoch: int
    ) -> bool:
        held = await self._store.heartbeat_child_session(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            child_fencing_epoch=child_fencing_epoch,
        )
        if held is False:
            raise LeaseLostError
        return held

    async def load_child(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None:
        return await self._store.load_child_session(
            owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
        )

    async def load_child_status(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None:
        slim = getattr(self._store, "load_child_status", None)
        if inspect.iscoroutinefunction(slim):
            return await cast(LoadChild, slim)(
                owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
            )
        return await self._store.load_child_session(
            owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
        )

    async def list_children(self, *, owner_id: str, run_id: str) -> tuple[dict[str, Any], ...]:
        return await self._store.list_child_sessions(owner_id=owner_id, run_id=run_id)

    async def list_child_statuses(
        self, *, owner_id: str, run_id: str
    ) -> tuple[dict[str, Any], ...]:
        slim = getattr(self._store, "list_child_statuses", None)
        if inspect.iscoroutinefunction(slim):
            return await cast(ListChildren, slim)(owner_id=owner_id, run_id=run_id)
        return await self._store.list_child_sessions(owner_id=owner_id, run_id=run_id)

    async def load_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        return await self._store.load_agent_transcript(
            owner_id=owner_id,
            run_id=run_id,
            session_id=session_id,
            limit=limit,
            before=before,
            since=since,
        )

    async def finish_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        usage: Mapping[str, int] | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool:
        # False here is an operation-specific outcome (already terminal or lease moved),
        # so the caller checks the terminal row before raising LeaseLostError.
        return await self._store.finish_child_session(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            status=status,
            summary=summary,
            outcome=outcome,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            usage=usage,
            child_fencing_epoch=child_fencing_epoch,
        )

    async def request_cancel(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        cancellation_origin: str = "parent",
    ) -> bool:
        held = await self._store.request_child_cancellation(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            cancellation_origin=cancellation_origin,
        )
        if held is False:
            raise LeaseLostError
        return held

    async def release_children(self, *, owner_id: str, run_id: str) -> bool:
        held = await self._store.release_child_sessions(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
        )
        if held is False:
            raise LeaseLostError
        return held

    async def steer_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        outcome = await self._store.enqueue_child_control(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            content=content,
            submission_key=submission_key,
            origin=origin,
            parent_session_id=parent_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
        )
        if outcome is False:
            raise LeaseLostError
        return outcome

    async def continue_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
    ) -> dict[str, Any]:
        outcome = await self._store.continue_child_session(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            content=content,
            submission_key=submission_key,
            origin=origin,
            parent_session_id=parent_session_id,
            reauthorize_user_cancelled=reauthorize_user_cancelled,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
        )
        if outcome is False:
            raise LeaseLostError
        return outcome

    async def reply_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        outcome = await self._store.reply_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            request_id=request_id,
            content=content,
            submission_key=submission_key,
            origin=origin,
            parent_session_id=parent_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
        )
        if outcome is False:
            raise LeaseLostError
        return outcome

    async def create_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        parent_session_id: str,
        question: str,
        expires_after_seconds: int,
        child_fencing_epoch: int,
    ) -> dict[str, Any] | None:
        return await self._store.create_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            request_id=request_id,
            child_session_id=child_session_id,
            child_operation_id=child_operation_id,
            parent_session_id=parent_session_id,
            question=question,
            expires_after_seconds=expires_after_seconds,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            child_fencing_epoch=child_fencing_epoch,
        )

    async def load_guidance(
        self, *, owner_id: str, run_id: str, request_id: str
    ) -> dict[str, Any] | None:
        return await self._store.load_child_guidance(
            owner_id=owner_id, run_id=run_id, request_id=request_id
        )

    async def wait_guidance(
        self, *, owner_id: str, run_id: str, request_id: str, timeout_seconds: float
    ) -> dict[str, Any] | None:
        return await self._store.wait_for_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            request_id=request_id,
            timeout_seconds=timeout_seconds,
        )

    async def expire_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        child_fencing_epoch: int,
    ) -> bool:
        return await self._store.expire_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            request_id=request_id,
            child_session_id=child_session_id,
            child_operation_id=child_operation_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            child_fencing_epoch=child_fencing_epoch,
        )

    async def list_guidance(
        self, *, owner_id: str, run_id: str, parent_session_id: str
    ) -> tuple[dict[str, Any], ...]:
        return await self._store.list_pending_child_guidance(
            owner_id=owner_id, run_id=run_id, parent_session_id=parent_session_id
        )


@dataclass
class InMemoryChildStore:
    """Lightweight in-memory ``ChildStore`` with optional per-method overrides for unit tests."""

    children: dict[str, dict[str, Any]] = field(default_factory=dict)
    transcripts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    guidance: dict[str, dict[str, Any]] = field(default_factory=dict)
    controls: list[dict[str, Any]] = field(default_factory=list)
    on_persist: PersistChild | None = None
    on_claim: ClaimChild | None = None
    on_renew: RenewChild | None = None
    on_load_child: LoadChild | None = None
    on_load_child_status: LoadChild | None = None
    on_list_children: ListChildren | None = None
    on_list_child_statuses: ListChildren | None = None
    on_load_transcript: LoadChildTranscript | None = None
    on_finish_child: FinishChild | None = None
    on_request_cancel: CancelChild | None = None
    on_release_children: ReleaseChildren | None = None
    on_steer_child: SteerChild | None = None
    on_continue_child: ContinueChild | None = None
    on_reply_guidance: ReplyChildGuidance | None = None
    on_create_guidance: CreateChildGuidance | None = None
    on_load_guidance: LoadChildGuidance | None = None
    on_wait_guidance: WaitChildGuidance | None = None
    on_expire_guidance: ExpireChildGuidance | None = None
    on_list_guidance: ListChildGuidance | None = None

    async def persist_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        parent_session_id: str,
        parent_call_id: str,
        parent_intent_id: str | None = None,
        objective: str | None = None,
        context_mode: str | None = None,
        model_role: str | None = None,
        tools: Sequence[str] | None = None,
        depth: int = 1,
        context_snapshot: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        budget: Mapping[str, Any] | None = None,
        host_state: Mapping[str, Any] | None = None,
    ) -> object:
        if self.on_persist is not None:
            return await self.on_persist(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                parent_session_id=parent_session_id,
                parent_call_id=parent_call_id,
                parent_intent_id=parent_intent_id,
                objective=objective,
                context_mode=context_mode,
                model_role=model_role,
                tools=tools,
                depth=depth,
                context_snapshot=context_snapshot,
                plan=plan,
                budget=budget,
                host_state=host_state,
            )
        row = self.children.get(child_session_id)
        if row is None:
            row = {
                "child_session_id": child_session_id,
                "parent_session_id": parent_session_id,
                "parent_call_id": parent_call_id,
                "parent_intent_id": parent_intent_id,
                "status": "running",
                "cancel_requested_at": None,
                "summary": None,
                "objective": objective,
                "context": context_mode,
                "model_role": model_role,
                "tools": list(tools) if tools is not None else None,
                "usage": None,
                "depth": depth,
                "context_snapshot": dict(context_snapshot or {}),
                "plan": dict(plan) if plan is not None else None,
                "budget": dict(budget) if budget is not None else None,
                "host_state": dict(host_state or {}),
                "fencing_epoch": 0,
            }
            self.children[child_session_id] = row
        else:
            if row.get("parent_intent_id") is None and parent_intent_id is not None:
                row["parent_intent_id"] = parent_intent_id
            if row.get("objective") is None and objective is not None:
                row["objective"] = objective
            if row.get("context") is None and context_mode is not None:
                row["context"] = context_mode
            if row.get("model_role") is None and model_role is not None:
                row["model_role"] = model_role
            if row.get("tools") is None and tools is not None:
                row["tools"] = list(tools)
            if not row.get("context_snapshot") and context_snapshot:
                row["depth"] = depth
                row["context_snapshot"] = dict(context_snapshot)
            if row.get("plan") is None and plan is not None:
                row["plan"] = dict(plan)
            if row.get("budget") is None and budget is not None:
                row["budget"] = dict(budget)
            if host_state:
                row["host_state"] = {**(row.get("host_state") or {}), **dict(host_state)}
        return True

    async def claim_child(self, *, owner_id: str, run_id: str, child_session_id: str) -> int | None:
        if self.on_claim is not None:
            return await self.on_claim(
                owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
            )
        row = self.children.get(child_session_id)
        if row is None or str(row.get("status")) != "running":
            return None
        epoch = int(row.get("fencing_epoch") or 0) + 1
        row["fencing_epoch"] = epoch
        return epoch

    async def renew_child(
        self, *, owner_id: str, run_id: str, child_session_id: str, child_fencing_epoch: int
    ) -> bool:
        if self.on_renew is not None:
            return await self.on_renew(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                child_fencing_epoch=child_fencing_epoch,
            )
        row = self.children.get(child_session_id)
        return (
            row is not None
            and str(row.get("status")) == "running"
            and int(row.get("fencing_epoch") or 0) == child_fencing_epoch
        )

    async def load_child(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None:
        if self.on_load_child is not None:
            return await self.on_load_child(
                owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
            )
        row = self.children.get(child_session_id)
        return dict(row) if row is not None else None

    async def load_child_status(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> dict[str, Any] | None:
        if self.on_load_child_status is not None:
            return await self.on_load_child_status(
                owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
            )
        return await self.load_child(
            owner_id=owner_id, run_id=run_id, child_session_id=child_session_id
        )

    async def list_children(self, *, owner_id: str, run_id: str) -> tuple[dict[str, Any], ...]:
        if self.on_list_children is not None:
            return await self.on_list_children(owner_id=owner_id, run_id=run_id)
        return tuple(dict(row) for row in self.children.values())

    async def list_child_statuses(
        self, *, owner_id: str, run_id: str
    ) -> tuple[dict[str, Any], ...]:
        if self.on_list_child_statuses is not None:
            return await self.on_list_child_statuses(owner_id=owner_id, run_id=run_id)
        return await self.list_children(owner_id=owner_id, run_id=run_id)

    async def load_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        if self.on_load_transcript is not None:
            return await self.on_load_transcript(
                owner_id=owner_id,
                run_id=run_id,
                session_id=session_id,
                limit=limit,
                before=before,
                since=since,
            )
        entries = list(self.transcripts.get(session_id, ()))
        if since is not None:
            entries = [e for e in entries if int(e.get("sequence") or 0) > since]
            return tuple(entries[:limit])
        if before is not None:
            entries = [e for e in entries if int(e.get("sequence") or 0) < before]
        return tuple(entries[-limit:])

    async def finish_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        usage: Mapping[str, int] | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool:
        if self.on_finish_child is not None:
            return await self.on_finish_child(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                status=status,
                summary=summary,
                outcome=outcome,
                usage=usage,
                child_fencing_epoch=child_fencing_epoch,
            )
        row = self.children.get(child_session_id)
        if row is None:
            return self.on_persist is not None
        if str(row.get("status")) != "running":
            return False
        if (
            child_fencing_epoch is not None
            and int(row.get("fencing_epoch") or 0) != child_fencing_epoch
        ):
            return False
        row["status"] = status
        row["summary"] = summary
        row["usage"] = dict(usage) if usage is not None else None
        host_state = dict(row.get("host_state") or {})
        host_state["terminal_outcome"] = dict(outcome)
        row["host_state"] = host_state
        return True

    async def request_cancel(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        cancellation_origin: str = "parent",
    ) -> bool:
        if self.on_request_cancel is not None:
            return await self.on_request_cancel(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                cancellation_origin=cancellation_origin,
            )
        row = self.children.get(child_session_id)
        if row is None:
            return self.on_persist is not None
        if str(row.get("status")) != "running":
            return False
        row["cancel_requested_at"] = datetime.now(UTC)
        return True

    async def release_children(self, *, owner_id: str, run_id: str) -> bool:
        if self.on_release_children is not None:
            return await self.on_release_children(owner_id=owner_id, run_id=run_id)
        return True

    async def steer_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        if self.on_steer_child is not None:
            return await self.on_steer_child(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                content=content,
                submission_key=submission_key,
                origin=origin,
                parent_session_id=parent_session_id,
            )
        row = self.children.get(child_session_id)
        if row is None:
            return (
                {"outcome": "terminal_child"}
                if self.on_continue_child is not None
                else {"outcome": "unknown_child"}
            )
        if str(row.get("status")) != "running":
            return {"outcome": "terminal_child"}
        seq = len(self.controls) + 1
        self.controls.append(
            {
                "control_sequence": seq,
                "child_session_id": child_session_id,
                "content": content,
                "submission_key": submission_key,
                "origin": origin,
            }
        )
        return {"outcome": "queued", "control_sequence": seq}

    async def continue_child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
    ) -> dict[str, Any]:
        if self.on_continue_child is not None:
            return await self.on_continue_child(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                content=content,
                submission_key=submission_key,
                origin=origin,
                parent_session_id=parent_session_id,
                reauthorize_user_cancelled=reauthorize_user_cancelled,
            )
        row = self.children.get(child_session_id)
        if row is None:
            return {"outcome": "unknown_child"}
        if str(row.get("status")) == "running":
            return {"outcome": "child_running"}
        row["status"] = "running"
        row["operation_input"] = content
        row["operation_key"] = submission_key
        return {"outcome": "accepted", "status": "running"}

    async def reply_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
    ) -> dict[str, Any]:
        if self.on_reply_guidance is not None:
            return await self.on_reply_guidance(
                owner_id=owner_id,
                run_id=run_id,
                request_id=request_id,
                content=content,
                submission_key=submission_key,
                origin=origin,
                parent_session_id=parent_session_id,
            )
        item = self.guidance.get(request_id)
        if item is None:
            return {"outcome": "unknown_request"}
        if str(item.get("status")) != "pending":
            return {"outcome": str(item.get("status")), "request_id": request_id}
        item["status"] = "replied"
        item["reply"] = content
        item["reply_origin"] = origin
        return {
            "outcome": "replied",
            "request_id": request_id,
            "child_session_id": str(item.get("child_session_id") or ""),
        }

    async def create_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        parent_session_id: str,
        question: str,
        expires_after_seconds: int,
        child_fencing_epoch: int,
    ) -> dict[str, Any] | None:
        if self.on_create_guidance is not None:
            return await self.on_create_guidance(
                owner_id=owner_id,
                run_id=run_id,
                request_id=request_id,
                child_session_id=child_session_id,
                child_operation_id=child_operation_id,
                parent_session_id=parent_session_id,
                question=question,
                expires_after_seconds=expires_after_seconds,
                child_fencing_epoch=child_fencing_epoch,
            )
        now = datetime.now(UTC)
        row = self.guidance.setdefault(
            request_id,
            {
                "request_id": request_id,
                "child_session_id": child_session_id,
                "child_operation_id": child_operation_id,
                "parent_session_id": parent_session_id,
                "question": question,
                "status": "pending",
                "reply": None,
                "reply_origin": None,
                "expires_at": now + timedelta(seconds=expires_after_seconds),
                "created_at": now,
            },
        )
        return dict(row)

    async def load_guidance(
        self, *, owner_id: str, run_id: str, request_id: str
    ) -> dict[str, Any] | None:
        if self.on_load_guidance is not None:
            return await self.on_load_guidance(
                owner_id=owner_id, run_id=run_id, request_id=request_id
            )
        item = self.guidance.get(request_id)
        return dict(item) if item is not None else None

    async def wait_guidance(
        self, *, owner_id: str, run_id: str, request_id: str, timeout_seconds: float
    ) -> dict[str, Any] | None:
        if self.on_wait_guidance is not None:
            return await self.on_wait_guidance(
                owner_id=owner_id,
                run_id=run_id,
                request_id=request_id,
                timeout_seconds=timeout_seconds,
            )
        return await self.load_guidance(owner_id=owner_id, run_id=run_id, request_id=request_id)

    async def expire_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        child_session_id: str,
        child_operation_id: str,
        child_fencing_epoch: int,
    ) -> bool:
        if self.on_expire_guidance is not None:
            return await self.on_expire_guidance(
                owner_id=owner_id,
                run_id=run_id,
                request_id=request_id,
                child_session_id=child_session_id,
                child_operation_id=child_operation_id,
                child_fencing_epoch=child_fencing_epoch,
            )
        item = self.guidance.get(request_id)
        if item is None or str(item.get("status")) != "pending":
            return False
        item["status"] = "expired"
        return True

    async def list_guidance(
        self, *, owner_id: str, run_id: str, parent_session_id: str
    ) -> tuple[dict[str, Any], ...]:
        if self.on_list_guidance is not None:
            return await self.on_list_guidance(
                owner_id=owner_id, run_id=run_id, parent_session_id=parent_session_id
            )
        now = datetime.now(UTC)
        return tuple(
            dict(item)
            for item in self.guidance.values()
            if str(item.get("parent_session_id") or "") == parent_session_id
            and str(item.get("status") or "") == "pending"
            and (item.get("expires_at") is None or item["expires_at"] > now)
        )
