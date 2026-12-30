# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Schedule tells its owner through Notices (ADR 0042 §4).

A Schedule the platform paused waits on its owner, and a Fire that failed or was refused is worth
knowing about; so is a run that found what its owner asked to be told. The drafts are built here,
once, for the look that ends a Fire, the service that resumes or deletes the Schedule, the
reconciliation at a writer's start, and the run's own mark (``flags``).
"""

from __future__ import annotations

import logging

from dlightrag.application.notices.core_types import (
    SCHEDULE_CHECK_CAPPED,
    SCHEDULE_CHECK_PAUSED,
    SCHEDULE_CHECK_SET,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_FLAGGED,
    SCHEDULE_PAUSED,
    SCHEDULE_UNCONFIRMED,
    ScheduleCappedParams,
    ScheduleCheckSetParams,
    ScheduleFireParams,
    ScheduleFlaggedParams,
    ScheduleParams,
)
from dlightrag.application.notices.model import (
    Audience,
    NoticeDraft,
    Severity,
    Target,
    TargetKind,
)
from dlightrag.application.notices.sink import NoticeSink
from dlightrag.application.schedules.model import Fire, Schedule

logger = logging.getLogger(__name__)


def paused_draft(schedule: Schedule) -> NoticeDraft:
    """The Schedule the platform paused: the owner resumes it, or deletes it.

    It says which failures stopped it: a Schedule whose checks failed one after another is not one
    whose runs failed or were refused.
    """
    notice_type = SCHEDULE_CHECK_PAUSED if schedule.log.paused else SCHEDULE_PAUSED
    return notice_type.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleParams(name=schedule.name),
        target=Target.schedule(schedule.schedule_id),
    )


def unconfirmed_draft(schedule: Schedule) -> NoticeDraft:
    """The Schedule whose identity nobody has confirmed in too long: its Fires are skipped until its owner confirms it.

    It pauses nothing, and the owner is told when the skipping begins, not for each slot it goes on.
    """
    return SCHEDULE_UNCONFIRMED.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleParams(name=schedule.name),
        target=Target.schedule(schedule.schedule_id),
    )


def check_set_draft(schedule: Schedule, command: str) -> NoticeDraft:
    """A run of the Schedule set the command its checks run: the owner is told what it is, as text.

    One open per Schedule, ended when the owner has looked, so the next command it sets tells them
    again.
    """
    return SCHEDULE_CHECK_SET.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleCheckSetParams(
            name=schedule.name,
            command=command,
            cron=schedule.cadence.cron or "",
            zone=schedule.cadence.zone_name,
        ),
        target=Target.schedule(schedule.schedule_id),
    )


def capped_draft(schedule: Schedule, minutes: int) -> NoticeDraft:
    """The Schedule's checks used the day's sandbox time: they start again tomorrow."""
    return SCHEDULE_CHECK_CAPPED.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleCappedParams(name=schedule.name, minutes=minutes),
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


def flagged_draft(
    schedule: Schedule, fire: Fire, conversation_id: str | None, message: str
) -> NoticeDraft:
    """A run of the Schedule that told its owner something, pointing at the conversation it ran in.
    The Notice holds the Schedule's name, the slot and the one line the run wrote (ADR 0042
    §4): the line is held to one line of plain text, and the words around it are the type's."""
    return SCHEDULE_FLAGGED.draft(
        Audience.owned_by(schedule.owner_id),
        schedule.schedule_id,
        ScheduleFlaggedParams(name=schedule.name, slot=fire.slot, message=message),
        target=None if conversation_id is None else Target.conversation(conversation_id),
    )


async def resolve_paused(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    """Resolve the Schedule's pause Notice, whichever of the two kinds (runs or checks) it was."""
    await _resolve(sink, owner_id, SCHEDULE_PAUSED.key(schedule_id))
    await _resolve(sink, owner_id, SCHEDULE_CHECK_PAUSED.key(schedule_id))


async def resolve_fire_failed(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    await _resolve(sink, owner_id, SCHEDULE_FIRE_FAILED.key(schedule_id))


async def resolve_unconfirmed(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    await _resolve(sink, owner_id, SCHEDULE_UNCONFIRMED.key(schedule_id))


async def resolve_check_notices(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    """Resolve what a Schedule's check command told: a Schedule that is gone has nothing left to look at."""
    await _resolve(sink, owner_id, SCHEDULE_CHECK_SET.key(schedule_id))
    await _resolve(sink, owner_id, SCHEDULE_CHECK_CAPPED.key(schedule_id))


async def resolve_schedule_target(sink: NoticeSink, owner_id: str, schedule_id: str) -> None:
    """Resolve any remaining Notice targeting a deleted Schedule and clear dead target pointers."""
    try:
        await sink.resolve_target(Audience.owned_by(owner_id), TargetKind.SCHEDULE, (schedule_id,))
    except Exception:
        logger.warning(
            "Could not resolve notices for deleted Schedule %s", schedule_id, exc_info=True
        )


async def _resolve(sink: NoticeSink, owner_id: str, key: str) -> None:
    """Resolve the owner's Notice, which a Notice that cannot be resolved never turns into a
    failure of the Schedule command or the Fire that asked."""
    try:
        await sink.resolve_notice(Audience.owned_by(owner_id), key)
    except Exception:
        logger.warning("Could not resolve the %s notice", key.split(":", 1)[0], exc_info=True)


__all__ = [
    "capped_draft",
    "check_set_draft",
    "fire_failed_draft",
    "flagged_draft",
    "paused_draft",
    "resolve_check_notices",
    "resolve_fire_failed",
    "resolve_paused",
    "resolve_schedule_target",
    "resolve_unconfirmed",
    "unconfirmed_draft",
]
