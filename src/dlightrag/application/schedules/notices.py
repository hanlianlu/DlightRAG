# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Schedule tells its owner through Notices (ADR 0131 Decision 9).

A Schedule the platform paused waits on its owner, and a Fire that failed or was refused is worth
knowing about. The drafts are built here, once, for the look that ends a Fire, the service that
resumes or deletes the Schedule, and the reconciliation at a writer's start.
"""

from __future__ import annotations

import logging

from dlightrag.application.notices.core_types import (
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_PAUSED,
    ScheduleFireParams,
    ScheduleParams,
)
from dlightrag.application.notices.model import Audience, NoticeDraft, Severity, Target
from dlightrag.application.notices.sink import NoticeSink
from dlightrag.application.schedules.model import Fire, Schedule

logger = logging.getLogger(__name__)


def paused_draft(schedule: Schedule) -> NoticeDraft:
    """The Schedule the platform paused: the owner resumes it, or deletes it."""
    return SCHEDULE_PAUSED.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleParams(name=schedule.name),
        target=Target.schedule(schedule.schedule_id),
    )


def fire_failed_draft(schedule: Schedule, fire: Fire, error_kind: str) -> NoticeDraft:
    """A Fire that failed or was refused without pausing its Schedule. A one-time Schedule will
    not fire again, so for it the owner is waited on."""
    return SCHEDULE_FIRE_FAILED.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleFireParams(name=schedule.name, error_kind=error_kind, slot=fire.slot),
        severity=Severity.ACTION if schedule.cadence.expression is None else Severity.INFO,
        target=Target.schedule(schedule.schedule_id),
    )


async def resolve_paused(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    await _resolve(sink, owner_id, SCHEDULE_PAUSED.key(schedule_id))


async def resolve_fire_failed(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    await _resolve(sink, owner_id, SCHEDULE_FIRE_FAILED.key(schedule_id))


async def _resolve(sink: NoticeSink, owner_id: str, key: str) -> None:
    """Resolve the owner's Notice, which a Notice that cannot be resolved never turns into a
    failure of the Schedule command or the Fire that asked."""
    try:
        await sink.resolve_notice(Audience.owned_by(owner_id), key)
    except Exception:
        logger.warning("Could not resolve the %s notice", key.split(":", 1)[0], exc_info=True)


__all__ = ["fire_failed_draft", "paused_draft", "resolve_fire_failed", "resolve_paused"]
