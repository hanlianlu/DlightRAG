# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A writer's upkeep of everything the deployment key ring seals.

A deployment rotates its key ring by adding a key and making it active (ADR 0012); every envelope
still sealed under an older key is opened with that key and sealed again under the new one, so
the old key can go. Connection Grants, Agent Accounts (ADR 0032), Model Connections (ADR 0127),
the Web Push VAPID key and the sealed push subscriptions (ADR 0042), and whatever a deployment's
data source layer seals are all consumers of the ring, and one loop walks them all.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.credential_reseal import SealedStore, reseal_page

logger = logging.getLogger(__name__)

#: How often a writer looks for envelopes under a retired key.
_MAINTENANCE_SECONDS = 60.0
#: How many envelopes of one consumer a round re-seals at most, which bounds the writes, and the
#: wake-ups a Grant's re-seal sends, of any round.
_PAGE_SIZE = 100


class KeyRingMaintenance:
    """Re-seals every consumer's envelopes under the active key, a page of each once a minute."""

    def __init__(
        self,
        *,
        stores: Sequence[SealedStore[Any]],
        cipher: CredentialCipher,
        page_size: int = _PAGE_SIZE,
    ) -> None:
        self._stores = tuple(stores)
        self._cipher = cipher
        self._page_size = page_size
        #: Where each store's next page starts: a rotation is walked store by store, a page a
        #: round, and begins again from the first record once a store has been walked to its end.
        self._resume: list[tuple[str, ...] | None] = [None] * len(self._stores)
        self._task: asyncio.Task[None] | None = None

    async def maintain(self) -> int:
        """One round: at most one page of each consumer; how many envelopes it re-sealed.

        A consumer whose store fails does not keep the others from being re-sealed: its failure
        is raised once the rest have had their page.
        """
        resealed = 0
        failure: Exception | None = None
        for index, store in enumerate(self._stores):
            try:
                page = await reseal_page(
                    store, self._cipher, after=self._resume[index], limit=self._page_size
                )
            except Exception as exc:  # noqa: BLE001 - raised once every store has had its page
                failure = failure or exc
                continue
            self._resume[index] = page.resume
            resealed += page.resealed
        if failure is not None:
            raise failure
        return resealed

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._maintain_forever(), name="key-ring-maintenance")

    async def aclose(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _maintain_forever(self) -> None:
        while True:
            try:
                await self.maintain()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the upkeep loop outlives any one pass
                # A store that is down says only what kind of failure it was, never its text.
                logger.warning("Key ring maintenance failed (%s)", type(exc).__name__)
            await asyncio.sleep(_MAINTENANCE_SECONDS)


__all__ = ["KeyRingMaintenance"]
