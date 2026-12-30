# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Child Session rows of one Run, in memory, as the PostgreSQL run store keeps them.

Only what a Child that is spawned, runs and settles reads and writes is here: its row and
its one Operation. Controls, guidance and transcripts are answered empty, because a Run that
never asks its Children a question or steers them has none.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dlightrag.engine.agent.session.ids import OperationId


class InMemoryChildSessions:
    """``AgentRunStore``'s Child methods over a dict, with the claim and fence of one process."""

    def __init__(self, fencing_epoch: Callable[[], int]) -> None:
        self._fencing_epoch = fencing_epoch
        self.rows: dict[str, dict[str, Any]] = {}

    async def upsert_child_session(
        self,
        *,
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
        **_claim: Any,
    ) -> bool:
        """Insert the row, or fill what the first writer left empty, as the SQL's COALESCEs do."""
        row = self.rows.setdefault(
            child_session_id,
            {
                "child_session_id": child_session_id,
                "parent_session_id": parent_session_id,
                "parent_call_id": parent_call_id,
                "status": "running",
                "cancel_requested_at": None,
                "summary": None,
                "usage": None,
                "operation_usage": [],
                "context_snapshot": {},
                "host_state": {},
                "fencing_epoch": 0,
                "pending_questions": 0,
            },
        )
        fresh = {
            "parent_intent_id": parent_intent_id,
            "objective": objective,
            "context": context_mode,
            "model_role": model_role,
            "tools": list(tools) if tools is not None else None,
            "plan": dict(plan) if plan is not None else None,
            "budget": dict(budget) if budget is not None else None,
        }
        for name, value in fresh.items():
            if row.get(name) is None:
                row[name] = value
        if not row["context_snapshot"] and context_snapshot:
            row["context_snapshot"] = dict(context_snapshot)
            row["depth"] = depth
        row.setdefault("depth", depth)
        row["host_state"] = {**row["host_state"], **dict(host_state or {})}
        if objective and plan is not None and (context_snapshot or {}).get("parent_entry_id"):
            key = f"child-session:{child_session_id}"
            row.update(
                operation_key=key,
                operation_id=OperationId.deterministic(idempotency_key=key).value,
                operation_input=objective,
                operation_status="running",
                request_fingerprint=hashlib.sha256(f"{key}\0{objective}".encode()).hexdigest(),
            )
        return True

    async def claim_child_session(self, *, child_session_id: str, **_claim: Any) -> int | None:
        row = self.rows.get(child_session_id)
        if row is None or row["status"] != "running":
            return None
        row["fencing_epoch"] += 1
        # The in-memory Session repository fences by one epoch, so a Child writes under it.
        return self._fencing_epoch()

    async def heartbeat_child_session(self, **_claim: Any) -> bool:
        return True

    async def load_child_session(
        self, *, child_session_id: str, **_scope: Any
    ) -> dict[str, Any] | None:
        row = self.rows.get(child_session_id)
        return None if row is None else dict(row)

    async def list_child_sessions(self, **_scope: Any) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self.rows.values())

    async def finish_child_session(
        self,
        *,
        child_session_id: str,
        status: str,
        summary: str,
        outcome: Mapping[str, Any],
        usage: Mapping[str, int] | None = None,
        **_claim: Any,
    ) -> bool:
        row = self.rows.get(child_session_id)
        if row is None or row["status"] != "running":
            return False
        row.update(status=status, summary=summary, usage=dict(usage or {}), operation_status=status)
        row["operation_usage"] = [dict(usage or {})]
        row["host_state"] = {**row["host_state"], "terminal_outcome": dict(outcome)}
        return True

    async def request_child_cancellation(self, *, child_session_id: str, **_claim: Any) -> bool:
        row = self.rows.get(child_session_id)
        if row is None or row["status"] != "running":
            return False
        row["cancel_requested_at"] = row["cancel_requested_at"] or "requested"
        return True

    async def release_child_sessions(self, **_claim: Any) -> bool:
        return True

    async def load_agent_transcript(self, **_scope: Any) -> tuple[()]:
        return ()

    async def load_agent_transcript_counts(self, **_scope: Any) -> dict[str, int]:
        return {
            "tools": 0,
            "thinking": 0,
            "failed_results": 0,
            "tool_results": 0,
            "compaction": 0,
            "assistant_steps": 0,
            "other_steps": 0,
        }

    async def load_agent_transcript_filtered(self, **_scope: Any) -> tuple[tuple[()], None]:
        return (), None

    async def load_agent_transcript_entry(self, **_scope: Any) -> None:
        return None

    async def load_pending_agent_controls(self, **_scope: Any) -> list[Any]:
        return []

    async def list_pending_child_guidance(self, **_scope: Any) -> tuple[()]:
        return ()

    async def load_child_guidance(self, **_scope: Any) -> None:
        return None

    async def wait_for_child_guidance(self, **_scope: Any) -> None:
        return None

    async def create_child_guidance(self, **_scope: Any) -> None:
        return None

    async def expire_child_guidance(self, **_scope: Any) -> bool:
        return False

    async def enqueue_child_control(self, **_scope: Any) -> bool:
        return False

    async def continue_child_session(self, **_scope: Any) -> bool:
        return False

    async def reply_child_guidance(self, **_scope: Any) -> bool:
        return False

    async def acknowledge_agent_controls(self, **_scope: Any) -> bool:
        return True
