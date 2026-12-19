# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The sweeper: kill the sandboxes whose Run no longer holds them.

A Run's executor kills its sandbox when the Run settles, and the sandbox's TTL ends one the
executor never got to. This is the mechanism between them: it lists the sandboxes this
application created, by metadata, and kills any whose Run is not running with a live lease at the
epoch the sandbox was made for. A recovered attempt holds a newer epoch, so its predecessor's
sandbox is an orphan the moment it claims. The kill goes through the service, which removes the
sandbox and its egress sidecar together.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Protocol

from opensandbox.exceptions import SandboxException
from opensandbox.models.sandboxes import SandboxFilter, SandboxInfo

from dlightrag.adapters.opensandbox.provider import HOLDER_METADATA, OpenSandboxProvider
from dlightrag.engine.runtime.records import RunRecord

logger = logging.getLogger(__name__)

#: Whether a Run is running with a live lease at this fencing epoch.
type RunHoldsSandbox = Callable[[str, int], Awaitable[bool]]

_PAGE_SIZE = 100


class RunReader(Protocol):
    """The one read the sweeper makes of the Run store: a Run by its globally unique id."""

    async def get_run_global(self, *, run_id: str) -> RunRecord | None: ...


def run_holds_sandbox(
    runs: RunReader,
    *,
    now: Callable[[], datetime.datetime] = lambda: datetime.datetime.now(datetime.UTC),
) -> RunHoldsSandbox:
    """The predicate the sweeper asks: is the Run running with a live lease at this epoch?"""

    async def holds(run_id: str, fencing_epoch: int) -> bool:
        record = await runs.get_run_global(run_id=run_id)
        return (
            record is not None
            and record.status == "running"
            and record.fencing_epoch == fencing_epoch
            and record.lease_expires_at is not None
            and record.lease_expires_at > now()
        )

    return holds


async def orphans(infos: Iterable[SandboxInfo], holds: RunHoldsSandbox) -> list[str]:
    """The ids of the sandboxes nothing holds.

    A sandbox whose metadata cannot name its Run and epoch is no Run's, so it is an orphan too.
    """
    found: list[str] = []
    for info in infos:
        metadata = info.metadata or {}
        if metadata.get(HOLDER_METADATA) == "check":
            # A check holds no lease for a Run to lose: its sandbox is ended by the check that made it,
            # and by the service's TTL when that check never got to.
            continue
        run_id = metadata.get("run_id", "")
        try:
            epoch = int(metadata.get("fencing_epoch", ""))
        except ValueError:
            found.append(info.id)
            continue
        if not run_id or not await holds(run_id, epoch):
            found.append(info.id)
    return found


class SandboxSweeper:
    """Periodically kill the sandboxes of Runs that no longer hold one."""

    def __init__(
        self,
        provider: OpenSandboxProvider,
        holds: RunHoldsSandbox,
        *,
        interval_seconds: float = 60.0,
    ) -> None:
        self._provider = provider
        self._holds = holds
        self._interval = interval_seconds
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._sweep_forever())

    async def aclose(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def sweep_once(self) -> int:
        """Kill every orphaned sandbox; return how many were killed."""
        killed = 0
        manager = await self._provider.manager()
        async with manager:
            page = 1
            while True:
                listed = await manager.list_sandbox_infos(
                    SandboxFilter(
                        metadata=self._provider.settings.role_metadata,
                        states=["Pending", "Running", "Paused", "Failed"],
                        page_size=_PAGE_SIZE,
                        page=page,
                    )
                )
                for sandbox_id in await orphans(listed.sandbox_infos, self._holds):
                    try:
                        await manager.kill_sandbox(sandbox_id)
                    except SandboxException:
                        logger.warning(
                            "Could not kill orphaned sandbox %s", sandbox_id, exc_info=True
                        )
                    else:
                        killed += 1
                if not listed.pagination.has_next_page:
                    return killed
                page += 1

    async def _sweep_forever(self) -> None:
        while True:
            try:
                if killed := await self.sweep_once():
                    logger.info("Killed %d orphaned Agent sandbox(es)", killed)
            except asyncio.CancelledError:
                raise
            except Exception:
                # The service being down is the Runs' own outage to report; the next pass retries.
                logger.warning("Agent sandbox sweep failed", exc_info=True)
            await asyncio.sleep(self._interval)


__all__ = ["RunHoldsSandbox", "RunReader", "SandboxSweeper", "orphans", "run_holds_sandbox"]
