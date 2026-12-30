# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Agent persistence contracts and the callbacks bound to a parent Run lease.

The PostgreSQL adapter satisfies AgentRunStore at composition. Tool-definition
Hosts may remain unbound; a live Run binds every callback through this contract.
JSON documents remain opaque here; method names, arguments and outcomes do not.
"""

import inspect
from collections.abc import Awaitable, Mapping, Sequence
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
        # False here is an operation-specific outcome (already terminal or lease moved),
        # so the caller checks the terminal row before raising LeaseLostError.
        return await self._store.request_child_cancellation(
            owner_id=owner_id,
            run_id=run_id,
            child_session_id=child_session_id,
            worker_id=self._worker_id,
            fencing_epoch=self._fencing_epoch,
            cancellation_origin=cancellation_origin,
        )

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
