# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a blocked goal tells its owner through Notices (ADR 0042 §4).

Every goal write goes through the one ``GoalStore``, whichever caller made it (a Run's tool, the
round driver, the Web's goal command, a Schedule), so this wraps that store: after a write has
committed it raises the Notice of a goal the write left ``blocked`` and resolves the Notice of one
it moved out of ``blocked``. The engine's goal state and tools raise nothing and know nothing of
this module.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from dlightrag.agent_modules.goals.goal import Goal, GoalPhase
from dlightrag.agent_modules.goals.goal_service import ActiveGoal, GoalStore
from dlightrag.application.notices.core_types import (
    GOAL_BLOCKED,
    GOAL_COMPLETED,
    GoalBlockedParams,
    GoalCompletedParams,
)
from dlightrag.application.notices.model import Audience, NoticeDraft, Target
from dlightrag.application.notices.sink import NoticeSink

logger = logging.getLogger(__name__)

#: The conversation that owns a Session, by owner and Session; ``None`` when there is none.
type ConversationOfSession = Callable[[str, str], Awaitable[str | None]]


@dataclass(frozen=True, slots=True)
class BlockedGoal:
    """One goal the database records as blocked, with the Session that carries it."""

    owner_id: str
    session_id: str
    goal: Goal


class BlockedGoalLister(Protocol):
    async def list_blocked(self) -> tuple[BlockedGoal, ...]:
        """Every owner's blocked goals."""
        ...


class NoticingGoalStore:
    """A ``GoalStore`` that tells the owner of a goal its writes leave blocked.

    A Notice that cannot be raised never changes the write's outcome: the sink isolates its own
    failures, and the conversation lookup is guarded here.
    """

    def __init__(
        self,
        store: GoalStore,
        *,
        blocked: BlockedGoalLister,
        notices: NoticeSink,
        conversation_of: ConversationOfSession,
    ) -> None:
        self._store = store
        self._blocked = blocked
        self._notices = notices
        self._conversation_of = conversation_of

    async def load(self, *, owner_id: str, session_id: str) -> Goal | None:
        return await self._store.load(owner_id=owner_id, session_id=session_id)

    async def load_written_by(self, *, owner_id: str, session_id: str, run_id: str) -> Goal | None:
        return await self._store.load_written_by(
            owner_id=owner_id, session_id=session_id, run_id=run_id
        )

    async def list_active(self) -> tuple[ActiveGoal, ...]:
        return await self._store.list_active()

    async def insert(
        self, *, owner_id: str, session_id: str, goal: Goal, run_id: str
    ) -> Goal | None:
        written = await self._store.insert(
            owner_id=owner_id, session_id=session_id, goal=goal, run_id=run_id
        )
        if written is not None:
            await self._tell(owner_id, session_id, previous=None, current=written)
        return written

    async def replace(
        self, *, owner_id: str, session_id: str, previous: Goal, goal: Goal, run_id: str
    ) -> Goal | None:
        written = await self._store.replace(
            owner_id=owner_id, session_id=session_id, previous=previous, goal=goal, run_id=run_id
        )
        if written is not None:
            await self._tell(owner_id, session_id, previous=previous, current=written)
        return written

    async def replace_completed(
        self, *, owner_id: str, session_id: str, previous: Goal, goal: Goal, run_id: str
    ) -> Goal | None:
        written = await self._store.replace_completed(
            owner_id=owner_id, session_id=session_id, previous=previous, goal=goal, run_id=run_id
        )
        if written is not None:
            await self._tell(owner_id, session_id, previous=previous, current=written)
        return written

    async def delete(self, *, owner_id: str, session_id: str, previous: Goal) -> bool:
        deleted = await self._store.delete(
            owner_id=owner_id, session_id=session_id, previous=previous
        )
        if deleted:
            await self._tell(owner_id, session_id, previous=previous, current=None)
        return deleted

    async def reconcile_notices(self) -> None:
        """Make the Notices say which goals are blocked, and no others: run at a writer's start
        and every hour."""
        await self._notices.reconcile(GOAL_BLOCKED.name, self._blocked_drafts)

    async def _blocked_drafts(self) -> list[NoticeDraft]:
        drafts: list[NoticeDraft] = []
        for item in await self._blocked.list_blocked():
            draft = await self._draft(item.owner_id, item.session_id, item.goal)
            if draft is not None:
                drafts.append(draft)
        return drafts

    async def _tell(
        self, owner_id: str, session_id: str, *, previous: Goal | None, current: Goal | None
    ) -> None:
        """Move the Notices from the goal a write replaced to the goal it left."""
        try:
            if (
                previous is not None
                and previous.phase is GoalPhase.BLOCKED
                and (
                    current is None
                    or current.id != previous.id
                    or current.phase is not GoalPhase.BLOCKED
                )
            ):
                await self._notices.resolve_notice(
                    Audience.owned_by(owner_id), GOAL_BLOCKED.key(previous.id)
                )
            if current is not None and current.phase is GoalPhase.BLOCKED:
                draft = await self._draft(owner_id, session_id, current)
                if draft is not None:
                    await self._notices.raise_notice(draft)
            elif (
                current is not None
                and current.phase is GoalPhase.COMPLETE
                and (
                    previous is None
                    or previous.id != current.id
                    or previous.phase is not GoalPhase.COMPLETE
                )
            ):
                draft = await self._completed_draft(owner_id, session_id, current)
                if draft is not None:
                    await self._notices.raise_notice(draft)
        except Exception:
            logger.warning("Could not tell the owner about goal %s", session_id, exc_info=True)

    async def _draft(self, owner_id: str, session_id: str, goal: Goal) -> NoticeDraft | None:
        conversation_id = await self._conversation_of(owner_id, session_id)
        if conversation_id is None:
            return None
        return GOAL_BLOCKED.draft(
            Audience.owned_by(owner_id),
            goal.id,
            GoalBlockedParams(rounds=goal.rounds_started, max_rounds=goal.max_rounds),
            target=Target.conversation(conversation_id),
        )

    async def _completed_draft(
        self, owner_id: str, session_id: str, goal: Goal
    ) -> NoticeDraft | None:
        conversation_id = await self._conversation_of(owner_id, session_id)
        if conversation_id is None:
            return None
        return GOAL_COMPLETED.draft(
            Audience.owned_by(owner_id),
            goal.id,
            GoalCompletedParams(rounds=goal.rounds_started, max_rounds=goal.max_rounds),
            target=Target.conversation(conversation_id),
        )


__all__ = ["BlockedGoal", "BlockedGoalLister", "ConversationOfSession", "NoticingGoalStore"]
