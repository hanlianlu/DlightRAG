# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A writer's upkeep of Notices: reconcile each producer from durable state, then sweep (ADR 0042).

A producer raises after its own state change has committed, so a crash in between loses that one
raise, and a lost resolve would leave a Notice nobody can end. Each producer therefore also says,
from the durable state alone, what its Notices should be; a writer does that at its start and
every hour, and sweeps what retention no longer keeps. Every pass is idempotent, so replicas
running it at once only repeat each other.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING

from dlightrag.application.notices.service import Notices

if TYPE_CHECKING:
    from dlightrag.application.notices.push import PushService

logger = logging.getLogger(__name__)

type Reconcile = Callable[[], Awaitable[None]]


class NoticeUpkeep:
    def __init__(
        self,
        *,
        notices: Notices,
        producers: Mapping[str, Reconcile],
        push: PushService | None = None,
    ) -> None:
        self._notices = notices
        self._producers = producers
        self._push = push

    async def run(self) -> None:
        """One pass. A producer that cannot read its state costs its own reconciliation only."""
        for name, reconcile in self._producers.items():
            try:
                await reconcile()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("The %s notices could not be reconciled", name, exc_info=True)
        try:
            await self._notices.sweep()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Notices could not be swept", exc_info=True)
        if self._push is not None:
            try:
                await self._push.sweep()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Stale push subscriptions could not be swept", exc_info=True)


__all__ = ["NoticeUpkeep", "Reconcile"]
