# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a test needs of the in-memory Session repository beyond the repository itself."""

from dataclasses import dataclass

from dlightrag.engine.agent.session.ids import IntentId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.transactions import (
    SessionTransaction,
    TransactionCommit,
    TransactionOutcome,
)


class RecordingAgentSessionRepository[HostDeltaT](MemoryAgentSessionRepository[HostDeltaT]):
    """Keeps the Host deltas a test reads back and moves the lease as a test says."""

    def __init__(self, *, fencing_epoch: int = 1) -> None:
        super().__init__(fencing_epoch=fencing_epoch)
        self._host_deltas: dict[SessionId, list[tuple[IntentId, HostDeltaT]]] = {}

    def applied_host_deltas(self, session_id: SessionId) -> tuple[tuple[IntentId, HostDeltaT], ...]:
        """Return the HostDelta settlements of the committed transactions."""
        return tuple(self._host_deltas.get(session_id, ()))

    def transfer_lease(self, fencing_epoch: int) -> None:
        """Fence prior writers just as a durable lease transfer would."""
        if fencing_epoch <= self._fencing_epoch:
            raise ValueError("a transferred fencing epoch must increase")
        self._fencing_epoch = fencing_epoch

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[HostDeltaT],
    ) -> TransactionOutcome:
        outcome = await super().transact(
            session_id=session_id, fencing_epoch=fencing_epoch, transaction=transaction
        )
        if isinstance(outcome, TransactionCommit):
            self._host_deltas.setdefault(session_id, []).extend(
                (settlement.intent_id, settlement.value) for settlement in transaction.settlements
            )
        return outcome


@dataclass(frozen=True, slots=True)
class NoHostUpdate:
    """Session settlement mutates no external Host state."""


__all__ = ["NoHostUpdate", "RecordingAgentSessionRepository"]
