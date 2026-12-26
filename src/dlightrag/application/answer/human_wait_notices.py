# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Owner Notice emission & resolution for durable human waits (ADR 0136 & ADR 0042)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from dlightrag.application.notices.core_types import (
    RUN_WAITING_FOR_HUMAN,
    HumanWaitParams,
)
from dlightrag.application.notices.model import Audience, Target
from dlightrag.application.notices.sink import NoticeSink

logger = logging.getLogger(__name__)

type ConversationOfRun = Callable[[str, str], Awaitable[str | None]]


class HumanWaitNotifier:
    """Emit one Owner Notice when a Run pauses for human input and resolve it once settled."""

    def __init__(
        self,
        *,
        notices: NoticeSink,
        conversation_of_run: ConversationOfRun,
    ) -> None:
        self._notices = notices
        self._conversation_of_run = conversation_of_run

    async def wait_started(
        self,
        *,
        owner_id: str,
        run_id: str,
        wait_kind: Literal["ask_user", "browser_takeover"],
    ) -> None:
        try:
            conversation_id = await self._conversation_of_run(owner_id, run_id)
            if not conversation_id:
                return
            draft = RUN_WAITING_FOR_HUMAN.draft(
                Audience.owned_by(owner_id),
                run_id,
                HumanWaitParams(wait_kind=wait_kind),
                target=Target.conversation(conversation_id),
            )
            await self._notices.raise_notice(draft)
        except Exception:
            logger.warning("Could not emit human-wait notice for run %s", run_id, exc_info=True)

    async def wait_resolved(self, *, owner_id: str, run_id: str) -> None:
        try:
            await self._notices.resolve_notice(
                Audience.owned_by(owner_id),
                RUN_WAITING_FOR_HUMAN.key(run_id),
            )
        except Exception:
            logger.warning("Could not resolve human-wait notice for run %s", run_id, exc_info=True)


__all__ = ["ConversationOfRun", "HumanWaitNotifier"]
