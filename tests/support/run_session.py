# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The session a test hands an executor: a real ``RunSession``, made as the coordinator makes one.

A stand-in answers whatever it is asked, so a test on one goes on passing, or fails for a
reason of its own, when the code under it starts to read a member the stand-in never stated.
This session is the production class over ``MemoryRunStore``: what a Run emits through it is
committed to the store's event log, and a write of a claim no longer in force is refused.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import Any

from dlightrag.engine.runtime.agentspace import AgentspaceStore
from dlightrag.engine.runtime.coordinator import DurableWrites, RunSession
from dlightrag.engine.runtime.records import RunEvent, SessionRepository
from dlightrag.engine.runtime.subscription import RunEventBroker
from tests.support.run_store import MemoryRunStore


def run_session(
    store: MemoryRunStore | None = None,
    *,
    owner_id: str = "owner",
    run_id: str = "run-1",
    worker_id: str = "worker-1",
    fencing_epoch: int = 1,
    prepared_input: Mapping[str, Any] | None = None,
    checkpoint: Mapping[str, Any] | None = None,
    workspace_epoch: int | None = None,
    cancel_requested: bool = False,
    started_at: datetime.datetime | None = None,
    session_repository: SessionRepository | None = None,
    workspace_store: AgentspaceStore | None = None,
) -> RunSession:
    """The session of one claim on the Run ``run_id``.

    A test that reads what the Run emitted, or that claims the Run again, passes ``store``. A row
    the store already holds keeps what earlier claims committed to it (its events, and its
    checkpoint and workspace epoch unless given here), as a claim of a durable Run does.
    """
    store = store if store is not None else MemoryRunStore()
    if run_id not in store.runs:
        store.add_run(run_id)
    row = store.runs[run_id]
    row["owner_id"] = owner_id
    row["cancel_requested"] = cancel_requested
    given = {
        "prepared_input": prepared_input,
        "checkpoint": checkpoint,
        "workspace_epoch": workspace_epoch,
        "started_at": started_at,
    }
    row.update({name: value for name, value in given.items() if value is not None})
    claimed = store.claim(
        run_id,
        worker_id=worker_id,
        fencing_epoch=fencing_epoch,
        session_repository=session_repository,
        workspace_store=workspace_store,
    )
    return RunSession(store, claimed, broker=RunEventBroker(), writes=DurableWrites())


def emitted(store: MemoryRunStore, run_id: str, event_type: str | None = None) -> list[RunEvent]:
    """The events committed for ``run_id``, in order; those of one type when it is named."""
    return [
        event
        for event in store.events.get(run_id, [])
        if event_type is None or event.event_type == event_type
    ]
