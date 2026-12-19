# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Fire a Run belongs to (ADR 0103 Decisions 14 and 15).

A Run a Fire started tells its owner something, or changes its own Schedule's clock, and both need
the Fire: its Schedule, its slot, its conversation. A round of a goal a Fire made says which Fire it
is for by its goal's name, which the Module hands over. A Fire's plain Run is found by the Run, which
the Fire records a moment after the Run is accepted, so a call made that early waits for the record.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from dlightrag.application.schedules.model import Fire
from dlightrag.application.schedules.store import ScheduleStore

#: How long a call that comes before the Fire has recorded its Run waits for it, in seconds: a
#: Run reaches its first tool call after a model call, and the record follows the Run's
#: acceptance by a few database round trips.
RECORD_WAITS = (0.0, 0.25, 0.5, 1.0, 2.0)


class RunFires:
    """Which Fire a Run of an owner is the Run of."""

    def __init__(
        self, *, store: ScheduleStore, record_waits: Sequence[float] = RECORD_WAITS
    ) -> None:
        self._store = store
        self._record_waits = tuple(record_waits)

    async def of(self, owner_id: str, run_id: str, fire_id: str | None) -> Fire | None:
        """The owner's Fire this Run belongs to, or ``None`` for a Run no Fire of theirs started."""
        if fire_id is not None:
            return await self._store.get_fire(owner_id, fire_id)
        for wait in self._record_waits:
            await asyncio.sleep(wait)
            fire = await self._store.fire_for_run(owner_id, run_id)
            if fire is not None:
                return fire
        return None


__all__ = ["RECORD_WAITS", "RunFires"]
