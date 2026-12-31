# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Storage-neutral Profile Memory persistence and atomic operation settlement."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Collection
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable
from uuid import NAMESPACE_URL, uuid5

from dlightrag_memory.models import (
    MemoryKind,
    MemoryOperation,
    MemoryOperationOutcome,
    MemoryOperationReceipt,
    MemoryOriginKind,
    MemoryRecord,
    MemoryRunChange,
)
from dlightrag_memory.policy import MEMORY_SUPERSEDE_RETENTION_DAYS
from dlightrag_memory.ports import SearchCandidate

# The adapter passes its opaque transaction context (or ``None``) so a host can
# validate an external capability in the same atomic settlement without the
# package importing or knowing that capability's schema.
OperationGuard = Callable[[object | None], Awaitable[None]]


class MemoryStore(Protocol):
    """Deep storage seam: atomic mutations plus owner-scoped recall reads."""

    async def apply_operation(
        self,
        operation: MemoryOperation,
        *,
        guard: OperationGuard | None = None,
    ) -> MemoryOperationReceipt: ...

    async def clear_owner(
        self,
        *,
        owner_id: str,
        guard: OperationGuard | None = None,
    ) -> int: ...

    async def count_active(self, *, owner_id: str) -> int: ...

    async def get(self, *, owner_id: str, memory_id: str) -> MemoryRecord | None: ...

    async def list_standing(
        self, *, owner_id: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[tuple[MemoryRecord, ...], int]:
        """The newest active standing records in ``scopes``, and how many there are.

        ``scopes`` is what the caller says is in effect: a record with no scope is always
        admitted and one with a scope only if it is named. ``None`` admits every scope, ``()``
        only the records with none.
        """
        ...

    async def search(
        self, *, owner_id: str, query: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[SearchCandidate, ...]:
        """Active records of every kind, in ``scopes`` (as ``list_standing``), each leg has
        evidence for, in per-leg rank order; a record outside them is left out before the limit."""
        ...

    async def list_session_records(
        self, *, owner_id: str, session_id: str, origin_kind: MemoryOriginKind
    ) -> tuple[MemoryRecord, ...]:
        """The active records one origin wrote for one Session, newest first."""
        ...

    async def list_run_changes(self, *, owner_id: str, run_id: str) -> tuple[MemoryRunChange, ...]:
        """The active records one Run's writers left, oldest first, each with its change."""
        ...

    async def list_active_page(
        self,
        *,
        owner_id: str,
        after: tuple[datetime, str] | None = None,
        limit: int = 50,
    ) -> tuple[tuple[MemoryRecord, ...], tuple[datetime, str] | None]: ...

    async def purge_superseded(self, *, older_than: datetime) -> int: ...


@runtime_checkable
class ConsolidationStore(Protocol):
    """Optional durable consolidation and fact-listing capabilities on a ``MemoryStore``."""

    async def list_facts(self, *, owner_id: str, limit: int = 40) -> tuple[MemoryRecord, ...]: ...

    async def consolidation_counts(self, *, owner_id: str) -> tuple[int, int]: ...

    async def list_consolidation_records(
        self, *, owner_id: str, limit: int = 1000
    ) -> tuple[tuple[MemoryRecord, ...], frozenset[str]]: ...

    async def mark_consolidated(self, *, owner_id: str, memory_ids: Collection[str]) -> int: ...

    async def renew_consolidation_lease(
        self, *, owner_id: str, holder: str, lease_seconds: float = 300.0
    ) -> bool: ...

    def consolidation_lock(
        self,
        *,
        owner_id: str,
        holder: str | None = None,
        lease_seconds: float = 300.0,
    ) -> AbstractAsyncContextManager[bool]: ...


def operation_change_id(operation: MemoryOperation) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            f"dlightrag-memory-operation:{operation.owner_id}:{operation.idempotency_key}",
        )
    )


def operation_record_id(owner_id: str, change_id: str, *, index: int = 0) -> str:
    return str(uuid5(NAMESPACE_URL, f"dlightrag-memory-record:{owner_id}:{change_id}:{index}"))


def operation_fingerprint(operation: MemoryOperation) -> str:
    payload: dict[str, object] = {
        "action": operation.action,
        "body": operation.body.strip(),
        "kind": operation.kind,
        "memory_id": operation.memory_id,
        "mutation_limit": operation.mutation_limit,
        "mutation_scope": operation.mutation_scope,
        "origin_id": operation.provenance.origin_id,
        "origin_kind": operation.provenance.origin_kind,
        "owner_id": operation.owner_id,
        "run_id": operation.provenance.run_id,
        "session_id": operation.provenance.session_id,
        "supersedes_id": operation.supersedes_id,
        "target_change_id": operation.target_change_id,
    }
    # Added only when present, so every fingerprint journaled before fuse, quotes or scopes
    # existed still matches its own replay.
    if operation.source_ids:
        payload["source_ids"] = list(operation.source_ids)
    if operation.quote is not None:
        payload["quote"] = operation.quote
    if operation.scope is not None:
        payload["scope"] = operation.scope
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def operation_receipt(
    operation: MemoryOperation,
    change_id: str,
    outcome: MemoryOperationOutcome,
    *,
    memory_ids: tuple[str, ...] = (),
    kind: MemoryKind | None = None,
    body: str = "",
    supersedes_id: str | None = None,
    target_change_id: str | None = None,
    now: datetime,
) -> MemoryOperationReceipt:
    return MemoryOperationReceipt(
        change_id=change_id,
        action=operation.action,
        outcome=outcome,
        memory_ids=memory_ids,
        provenance=operation.provenance,
        kind=kind,
        body=body,
        supersedes_id=supersedes_id if supersedes_id is not None else operation.supersedes_id,
        target_change_id=(
            target_change_id if target_change_id is not None else operation.target_change_id
        ),
        mutation_scope=operation.mutation_scope,
        created_at=now,
    )


def default_purge_cutoff(days: int = MEMORY_SUPERSEDE_RETENTION_DAYS) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


__all__ = [
    "ConsolidationStore",
    "MemoryStore",
    "OperationGuard",
    "default_purge_cutoff",
    "operation_change_id",
    "operation_fingerprint",
    "operation_receipt",
    "operation_record_id",
]
