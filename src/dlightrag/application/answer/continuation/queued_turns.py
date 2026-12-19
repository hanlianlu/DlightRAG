# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Deliver the messages a reader queued while a Run was working (S0.3).

The settlement observer used to be the goal round driver, so a settlement could start a goal
round while the reader's queued messages were still waiting. This driver makes the order
explicit instead of racing two observers: it offers the queue first, then hands the same
settlement to the goal round driver, and only then, if nothing else took the Session, starts a turn
for a message that asked for one. A goal round cannot start on top of the queued turn, because the
goal driver's own session-busy check sees the Run this driver just accepted, and a message's wake
never starts ahead of the goal's next round, which only exists once the goal driver has reserved it.

Delivery is best-effort in the same sense as the goal round driver: a failure here never
reaches the Run it is about, the queue rows are left where they are, and the next settlement
( or a new send) tries again. The queue rows are removed only after the accept succeeds, so a
crash between the accept and the remove replays the same turn instead of duplicating it.

What the owner's limit of working Answers refuses is held back, not lost, and it waits on a place, not
on its own conversation: the Run that frees the place is often another conversation's. So a settlement
also looks, last, at every conversation of the owner whose turn is held back, and starts the one that
has waited longest; and the recovery sweep looks at every owner, so a settlement that no process was
left to observe does not leave a turn waiting for a person.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from dlightrag.application.runs import RunService, RunView
from dlightrag.engine.runtime.coordinator import SettledRun

logger = logging.getLogger(__name__)

#: The Run kind whose settlement can deliver queued conversation work.
_ANSWER = "answer"


class QueuedTurnTurns(Protocol):
    """The conversation surface that accepts a coalesced queued turn."""

    async def accept_queued_turn(
        self,
        owner_id: str,
        *,
        parent_run_id: str,
        workspaces: tuple[str, ...],
    ) -> bool: ...

    async def wake_after_settlement(self, owner_id: str, *, parent_run_id: str) -> bool: ...

    async def start_waiting_turns(self, owner_id: str, *, at_most: int | None = None) -> int: ...

    async def owners_with_waiting_turns(self) -> tuple[str, ...]: ...


class QueuedTurnContinuation(Protocol):
    """The goal round driver, called after the queue had its chance."""

    async def settle(self, settled: SettledRun) -> None: ...

    async def run_cancelled(self, view: RunView) -> None: ...

    async def resume_after_restart(self) -> None: ...


class QueuedTurnDriver:
    """The one settlement observer: human queued work first, then the goal round."""

    def __init__(
        self,
        *,
        turns: QueuedTurnTurns,
        runs: RunService,
        goal_rounds: QueuedTurnContinuation | None = None,
    ) -> None:
        self._turns = turns
        self._runs = runs
        self._goal_rounds = goal_rounds
        self._tasks: set[asyncio.Task[None]] = set()

    def run_settled(self, settled: SettledRun) -> None:
        """The coordinator's synchronous, schedule-only callback."""
        if settled.run_kind != _ANSWER:
            return
        try:
            task = asyncio.get_running_loop().create_task(self.settle(settled))
        except RuntimeError:  # no loop: the composition is shutting down
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def settle(self, settled: SettledRun) -> None:
        """Deliver queued work for a settled answer Run, then let the goal continue, then wake.

        Human queued words are delivered first. The goal driver then requests its next-turn
        continuation, and the second delivery attempt admits it if nothing else took the
        Session. A message that asked for a turn is started last, if the Session is still free:
        at most one new turn for the conversation of the Run that settled. What another
        conversation of the owner had waiting on a place is looked at after that.
        """
        view = None
        try:
            view = await self._runs.get(owner_id=settled.owner_id, run_id=settled.run_id)
            if view is not None and view.run_kind == _ANSWER:
                await self._deliver(settled.owner_id, view)
        except Exception:
            logger.warning(
                "Queued turn delivery failed after run %s settled",
                settled.run_id,
                exc_info=True,
            )
        if self._goal_rounds is not None:
            await self._goal_rounds.settle(settled)
        if view is not None and view.run_kind == _ANSWER:
            try:
                await self._deliver(settled.owner_id, view)
            except Exception:
                logger.warning(
                    "Goal continuation delivery failed after run %s settled",
                    settled.run_id,
                    exc_info=True,
                )
            await self._wake(settled.owner_id, settled.run_id)
        await self._start_waiting(settled.owner_id, settled.run_id)

    async def resume_after_restart(self) -> None:
        """The recovery sweep: an active goal continues, then the owners' held-back turns start.

        A settlement starts at most one turn for the place it frees, and only if a process observed
        it; the sweep does not depend on either, so a turn held back at a restart, or by a limit
        nothing has changed since, is not left for a person to touch. It takes up every owner that
        has a turn waiting and starts what the limit lets in. An owner's failure costs that owner's
        pass, not the others'.
        """
        if self._goal_rounds is not None:
            await self._goal_rounds.resume_after_restart()
        try:
            owners = await self._turns.owners_with_waiting_turns()
        except Exception:
            logger.warning("Could not read which owners have a turn waiting", exc_info=True)
            return
        for owner_id in owners:
            try:
                started = await self._turns.start_waiting_turns(owner_id)
            except Exception:
                logger.warning("Could not start the waiting turns of an owner", exc_info=True)
                continue
            if started:
                logger.info("The recovery sweep started %s waiting turn(s)", started)

    async def deliver_pending_goal_round(self, owner_id: str, parent_run_id: str) -> bool:
        """Admit a goal continuation requested for a settled parent Run, if the Session is free."""
        view = await self._runs.get(owner_id=owner_id, run_id=parent_run_id)
        if view is None or view.run_kind != _ANSWER:
            return False
        return await self._deliver(owner_id, view)

    async def run_cancelled(self, view: RunView) -> None:
        """A queued Run cancelled before execution still releases the reader's queue."""
        if view.run_kind == _ANSWER:
            try:
                await self._deliver(view.submitted_by, view)
            except Exception:
                logger.warning(
                    "Queued turn delivery failed after run %s was cancelled",
                    view.run_id,
                    exc_info=True,
                )
        if self._goal_rounds is not None:
            await self._goal_rounds.run_cancelled(view)
        if view.run_kind == _ANSWER:
            await self._wake(view.submitted_by, view.run_id)
            await self._start_waiting(view.submitted_by, view.run_id)

    async def _start_waiting(self, owner_id: str, run_id: str) -> None:
        """The place the Run held is free: start the turn the owner's limit held back the longest.

        One place is one turn. The Run that ended continued its own conversation first, above; what
        the limit refused until now (another conversation's queued words, a goal's round, a message's
        wake) waits oldest first for what is left. Nothing here reaches the Run it follows.
        """
        try:
            await self._turns.start_waiting_turns(owner_id, at_most=1)
        except Exception:
            logger.warning(
                "Starting a waiting turn failed after run %s ended", run_id, exc_info=True
            )

    async def _wake(self, owner_id: str, run_id: str) -> None:
        """Start the turn a message asked for, once the Session has been offered to everything
        that outranks it; a failure here reaches no Run, as the other deliveries' do not."""
        try:
            await self._turns.wake_after_settlement(owner_id, parent_run_id=run_id)
        except Exception:
            logger.warning("Message wake failed after run %s ended", run_id, exc_info=True)

    async def _deliver(self, owner_id: str, view: RunView) -> bool:
        workspaces = tuple(str(item) for item in (view.request.get("workspaces") or ()))
        delivered = await self._turns.accept_queued_turn(
            owner_id,
            parent_run_id=view.run_id,
            workspaces=workspaces or ("default",),
        )
        if delivered:
            logger.info("Delivered the next queued turn that followed run %s", view.run_id)
        return delivered


__all__ = ["QueuedTurnContinuation", "QueuedTurnDriver", "QueuedTurnTurns"]
