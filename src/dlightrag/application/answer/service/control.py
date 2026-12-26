# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Steering one owned Answer and its Child Sessions."""

from collections.abc import Mapping
from typing import Literal

from dlightrag.application.answer.human_wait_notices import HumanWaitNotifier
from dlightrag.application.answer.service.contracts import (
    AGENT_CONTROL_CONTENT_LIMIT,
    AgentControlReceipt,
    AnswerRequestError,
    AnswerRunRepository,
    ChildControlReceipt,
    HumanWaitResponseReceipt,
    RunScheduler,
)
from dlightrag.application.answer.service.lookup import get_answer_run


class AnswerControl:
    """Steer a live Answer and its Child Sessions, as their owner."""

    def __init__(
        self,
        *,
        store: AnswerRunRepository,
        coordinator: RunScheduler,
        human_wait_notifier: HumanWaitNotifier | None = None,
    ) -> None:
        self._store = store
        self._coordinator = coordinator
        self._human_wait_notifier = human_wait_notifier

    async def steer(
        self, *, owner_id: str, run_id: str, instruction: str
    ) -> AgentControlReceipt | None:
        """Queue one ordered steering instruction for a live Run."""
        text = instruction.strip()
        if not text:
            raise AnswerRequestError("steer instruction cannot be empty")
        if len(text) > AGENT_CONTROL_CONTENT_LIMIT:
            raise AnswerRequestError("steer instruction exceeds 20000 characters")
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        row = await self._store.enqueue_agent_control(
            owner_id=owner_id,
            run_id=run_id,
            kind="steer",
            content=text,
        )
        if row is None:
            return None
        self._coordinator.wake()
        notify_local = getattr(self._coordinator, "notify_local", None)
        if callable(notify_local):
            notify_local(owner_id, run_id)
        return AgentControlReceipt(
            run_id=run_id,
            control_sequence=int(row["control_sequence"]),
            kind=str(row["kind"]),
        )

    async def child(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        action: str,
        content: str = "",
        idempotency_key: str = "",
        reauthorize_user_cancelled: bool = False,
    ) -> ChildControlReceipt | None:
        """Apply one owner-scoped durable steer, continuation, or cancellation."""
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        parent_session_id = str(record.request_input().get("agent_session_id") or "") or None
        key = idempotency_key.strip()
        if not key or len(key) > 200:
            raise AnswerRequestError(
                "Child control idempotency key must be between 1 and 200 characters"
            )
        if action == "cancel":
            row = await self._store.cancel_child_session_by_owner(
                owner_id=owner_id,
                run_id=run_id,
                child_session_id=child_session_id,
                submission_key=key,
                parent_session_id=parent_session_id,
            )
        else:
            text = content.strip()
            if not text or len(text) > AGENT_CONTROL_CONTENT_LIMIT:
                raise AnswerRequestError(
                    "Child control content must be non-empty and at most 20000 characters"
                )
            if action == "steer":
                row = await self._store.enqueue_child_control(
                    owner_id=owner_id,
                    run_id=run_id,
                    child_session_id=child_session_id,
                    parent_session_id=parent_session_id,
                    content=text,
                    submission_key=key,
                    origin="user",
                )
            elif action == "continue":
                row = await self._store.continue_child_session(
                    owner_id=owner_id,
                    run_id=run_id,
                    child_session_id=child_session_id,
                    parent_session_id=parent_session_id,
                    content=text,
                    submission_key=key,
                    origin="user",
                    reauthorize_user_cancelled=reauthorize_user_cancelled,
                )
            else:
                raise AnswerRequestError("unknown Child control action")
        if not isinstance(row, Mapping):
            return None
        outcome = str(row.get("outcome") or "unknown_child")
        if outcome == "unknown_child":
            return None
        if outcome in {"queued", "accepted", "cancellation_requested"}:
            self._coordinator.wake()
            if action == "cancel" and outcome == "cancellation_requested":
                cancel_child = getattr(self._coordinator, "cancel_local_child", None)
                if callable(cancel_child):
                    cancel_child(owner_id, run_id, child_session_id)
            else:
                notify_local = getattr(self._coordinator, "notify_local", None)
                if callable(notify_local):
                    notify_local(owner_id, run_id)
        return ChildControlReceipt(
            run_id=run_id,
            action=action,
            outcome=outcome,
            status=(str(row["status"]) if action == "cancel" and row.get("status") else None),
            child_session_id=child_session_id or None,
            operation_id=(str(row["operation_id"]) if row.get("operation_id") else None),
            operation_sequence=(
                int(row["operation_sequence"])
                if row.get("operation_sequence") is not None
                else None
            ),
            control_sequence=(
                int(row["control_sequence"]) if row.get("control_sequence") is not None else None
            ),
            consumed_at=row.get("consumed_at"),
        )

    async def reply(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        idempotency_key: str,
    ) -> ChildControlReceipt | None:
        """Reply to one owned correlated Child guidance request."""
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        parent_session_id = str(record.request_input().get("agent_session_id") or "") or None
        row = await self._store.reply_child_guidance(
            owner_id=owner_id,
            run_id=run_id,
            request_id=request_id,
            parent_session_id=parent_session_id,
            content=content,
            submission_key=idempotency_key,
            origin="user",
        )
        if not isinstance(row, Mapping):
            return None
        outcome = str(row.get("outcome") or "unknown_request")
        if outcome == "unknown_request":
            return None
        if outcome == "replied":
            self._coordinator.wake()
            notify_local = getattr(self._coordinator, "notify_local", None)
            if callable(notify_local):
                notify_local(owner_id, run_id)
        child_id = str(row.get("child_session_id") or "") or None
        return ChildControlReceipt(
            run_id=run_id,
            action="reply",
            outcome=outcome,
            child_session_id=child_id,
            request_id=request_id,
        )

    async def respond_human_wait(
        self,
        *,
        owner_id: str,
        run_id: str,
        wait_id: str,
        action: Literal["reply", "hand_back"],
        selected_option: str | None = None,
        text: str | None = None,
    ) -> HumanWaitResponseReceipt | None:
        """Respond to or hand back an active ``WaitingForHuman`` pause (ADR 0136)."""
        clean_wait_id = wait_id.strip()
        if not clean_wait_id or len(clean_wait_id) > 200:
            raise AnswerRequestError("wait_id must be between 1 and 200 characters")
        clean_option = selected_option.strip() if isinstance(selected_option, str) else None
        clean_option = clean_option or None
        clean_text = text.strip() if isinstance(text, str) else None
        clean_text = clean_text or None
        if clean_text is not None and len(clean_text) > AGENT_CONTROL_CONTENT_LIMIT:
            raise AnswerRequestError("human response text exceeds 20000 characters")
        if clean_option is not None and len(clean_option) > 500:
            raise AnswerRequestError("selected_option exceeds 500 characters")
        if action == "reply" and clean_option is None and clean_text is None:
            raise AnswerRequestError("reply requires either selected_option or text")
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        outcome = await self._store.resolve_human_wait(
            owner_id=owner_id,
            run_id=run_id,
            wait_id=clean_wait_id,
            action=action,
            selected_option=clean_option,
            text=clean_text,
        )
        status = str(outcome.get("status") or "conflict")
        if status == "not_found":
            return None
        if status in {"invalid_action", "invalid_reply"}:
            raise AnswerRequestError(str(outcome.get("detail") or "invalid human response"))
        if status == "resumed":
            notify_event = getattr(self._coordinator, "notify_event", None)
            if callable(notify_event):
                notify_event(owner_id, run_id)
            self._coordinator.wake()
            notify_local = getattr(self._coordinator, "notify_local", None)
            if callable(notify_local):
                notify_local(owner_id, run_id)
            if self._human_wait_notifier is not None:
                await self._human_wait_notifier.wait_resolved(owner_id=owner_id, run_id=run_id)
            return HumanWaitResponseReceipt(
                status="resumed",
                run_id=run_id,
                wait_id=clean_wait_id,
            )
        if status == "already_resolved":
            if self._human_wait_notifier is not None:
                await self._human_wait_notifier.wait_resolved(owner_id=owner_id, run_id=run_id)
            return HumanWaitResponseReceipt(
                status="already_resolved",
                run_id=run_id,
                wait_id=clean_wait_id,
            )
        return HumanWaitResponseReceipt(
            status="conflict",
            run_id=run_id,
            wait_id=clean_wait_id,
            detail=str(outcome.get("detail") or "Run is not waiting on this wait_id"),
        )
