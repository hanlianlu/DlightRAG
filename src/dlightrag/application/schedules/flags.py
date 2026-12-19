# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run a Fire started tells its owner something (ADR 0103 Decision 14, ADR 0131 Decision 16).

The Schedules Module's ``flag_for_owner`` names no Schedule and takes one line of text. This is what
stands behind it: it finds the Fire the Run belongs to, keeps the line on it, reads the Schedule's
name and the slot from what is stored, and raises the one Notice type for it through the
``NoticeSink``. Nothing here can fail the Run: a Fire or Schedule that is gone, a conversation that
cannot be found, and a sink that raises all leave the Run's call a success.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from dlightrag.application.notices.sink import NoticeSink
from dlightrag.application.schedules.model import Fire
from dlightrag.application.schedules.notices import flagged_draft
from dlightrag.application.schedules.run_fires import RunFires
from dlightrag.application.schedules.store import ScheduleStore

logger = logging.getLogger(__name__)

#: The conversation a Run belongs to, by owner and Run; ``None`` when it has none.
type ConversationOfRun = Callable[[str, str], Awaitable[str | None]]


class ScheduleFlags:
    """The owner's way to be told that a Run of their Schedule found what they asked about."""

    def __init__(
        self,
        *,
        store: ScheduleStore,
        fires: RunFires,
        notices: NoticeSink,
        conversation_of_run: ConversationOfRun,
    ) -> None:
        self._store = store
        self._fires = fires
        self._notices = notices
        self._conversation_of_run = conversation_of_run

    async def flag(self, *, owner_id: str, run_id: str, fire_id: str | None, message: str) -> None:
        """Keep the line on the Run's Fire and raise the Notice for its Schedule; tell nobody of a failure.

        The Fire keeps the line first, so the Schedule's history and the conversation can say that
        this run told its owner something even if the Notice cannot be raised."""
        try:
            fire = await self._fires.of(owner_id, run_id, fire_id)
            if fire is None:
                logger.warning("Run %s told its owner something and has no Fire", run_id)
                return
            await self._store.record_flag(owner_id, fire.fire_id, message)
            schedule = await self._store.get(owner_id, fire.schedule_id)
            if schedule is None:
                return  # deleted while the Run worked: there is nothing left to point at
            conversation_id = await self._conversation_of(fire, owner_id, run_id)
            await self._notices.raise_notice(
                flagged_draft(schedule, fire, conversation_id, message)
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Could not tell the owner that run %s found something", run_id, exc_info=True
            )

    async def _conversation_of(self, fire: Fire, owner_id: str, run_id: str) -> str | None:
        """Where the Run ran: its own conversation, else the one its Fire recorded."""
        try:
            conversation_id = await self._conversation_of_run(owner_id, run_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Could not find the conversation of run %s", run_id, exc_info=True)
            conversation_id = None
        return conversation_id or fire.conversation_id


__all__ = ["ConversationOfRun", "ScheduleFlags"]
