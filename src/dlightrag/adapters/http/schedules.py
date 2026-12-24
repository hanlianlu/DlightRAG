# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the REST and Web surfaces say about Schedules (ADR 0007): one request vocabulary, one
projection, and the two reads the service does not make for them.

The routes of each surface authorize the workspaces a caller names, pass the authenticated caller
to the owner-scoped service, and answer through the functions here, so a Schedule is spelled one
way on both. Times are UTC ISO 8601 with a ``Z``; ``zone`` is the IANA zone the owner thinks of
the cadence in.
"""

from datetime import datetime, timedelta
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from dlightrag.adapters.http.errors import invalid_request
from dlightrag.application.access.principal import UserContext
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.opaque_cursor import format_utc_timestamp, parse_utc_timestamp
from dlightrag.application.schedules.cadence import Cadence
from dlightrag.application.schedules.model import (
    EXTERNAL_TEXT_MAX_CHARS,
    NAME_MAX_CHARS,
    PROMPT_MAX_CHARS,
    Fire,
    Schedule,
    Target,
    preview_line,
)
from dlightrag.application.schedules.service import (
    FIRES_PAGE_DEFAULT,
    FIRES_PAGE_MAX,
    ScheduleService,
)

#: How many upcoming slots a preview names.
PREVIEW_SLOTS = 5


class CadenceInput(BaseModel):
    """A recurrence (``cron``, five fields) or one instant (``at``), read in ``zone``."""

    model_config = ConfigDict(extra="forbid")

    zone: str = Field(min_length=1, max_length=64)
    cron: str | None = Field(default=None, max_length=256)
    at: AwareDatetime | None = None


class PreviewInput(CadenceInput):
    """A cadence to read, and whether it is the cadence of a Schedule that runs a check command: such
    a Schedule spends no tokens at a slot, so its slots may be closer than a Run's."""

    check: bool = False


class ScheduleInput(CadenceInput):
    """A new Schedule. Without ``max_tokens_per_day`` it starts with the deployment's default."""

    name: str = Field(min_length=1, max_length=NAME_MAX_CHARS)
    prompt: str = Field(min_length=1, max_length=PROMPT_MAX_CHARS)
    workspaces: list[str] = Field(min_length=1)
    target: Target = Target.NEW_CONVERSATION
    conversation_id: str | None = Field(
        default=None,
        description="An existing owned conversation to continue in (target same_conversation only).",
    )
    max_tokens_per_day: int | None = Field(default=None, ge=1)
    goal_max_rounds: int | None = Field(default=None, ge=1)
    independent: bool = Field(
        default=False,
        description="Every Run it starts has no way to read, copy from or message the owner's other "
        "conversations and reads no message sent to its conversation. Fixed when the Schedule is made.",
    )


class ScheduleEdit(BaseModel):
    """The parts of a Schedule to change; what is not named stays.

    Naming ``cron`` or ``at`` replaces the cadence, and naming only ``zone`` moves its recurrence
    to the new zone. Whether a Schedule starts a goal, where its fires go and whether its Runs are
    independent are fixed when it is made.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=NAME_MAX_CHARS)
    prompt: str | None = Field(default=None, min_length=1, max_length=PROMPT_MAX_CHARS)
    workspaces: list[str] | None = Field(default=None, min_length=1)
    zone: str | None = Field(default=None, min_length=1, max_length=64)
    cron: str | None = Field(default=None, max_length=256)
    at: AwareDatetime | None = None
    max_tokens_per_day: int | None = Field(default=None, ge=1)
    goal_max_rounds: int | None = Field(default=None, ge=1)


class ScheduleTrigger(BaseModel):
    """What a call that triggers a Schedule may carry: text the Run is given as data, never as an instruction."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, max_length=EXTERNAL_TEXT_MAX_CHARS)


def _utc(value: datetime | None) -> str | None:
    return None if value is None else format_utc_timestamp(value)


def _check_payload(
    schedule: Schedule, now: datetime, settings: SchedulesSettings
) -> dict[str, Any] | None:
    """What a Schedule's check command and its checks have done, or ``None`` when it has no command.

    The command is shown whole and cannot be changed here. ``checks_today`` counts the checks run on
    the day it is on the Schedule's own clock and ``seconds_today`` the sandbox time they used of the
    ``limit_seconds`` a day allows; ``held`` says some output waits for a Run to be allowed.
    """
    if schedule.check is None:
        return None
    log = schedule.log
    day = now.astimezone(schedule.cadence.zone).date()
    return {
        "command": schedule.check,
        "last_at": _utc(log.last_at),
        "last_result": None if log.last_result is None else log.last_result.value,
        "last_note": log.last_note,
        "checks_today": log.checks_on(day),
        "seconds_today": log.seconds_on(day),
        "limit_seconds": settings.max_check_minutes_per_day * 60,
        "failures": log.failures,
        "held": log.held is not None,
    }


def schedule_payload(
    schedule: Schedule, now: datetime, settings: SchedulesSettings
) -> dict[str, Any]:
    """One Schedule as a client reads it, as of ``now`` (the Schedules' clock); the principal it acts
    as stays on the server."""
    cadence = schedule.cadence
    return {
        "schedule_id": schedule.schedule_id,
        "name": schedule.name,
        "prompt": schedule.prompt,
        "workspaces": list(schedule.workspaces),
        "target": schedule.target.value,
        "conversation_id": schedule.conversation_id,
        "zone": cadence.zone_name,
        "cron": cadence.cron,
        "at": _utc(cadence.at),
        "max_tokens_per_day": schedule.max_tokens_per_day,
        "goal_max_rounds": schedule.goal_max_rounds,
        "independent": schedule.independent,
        "state": schedule.state.value,
        "pause_reason": schedule.pause_reason,
        "next_fire_at": _utc(schedule.next_fire_at),
        "created_at": _utc(schedule.created_at),
        "updated_at": _utc(schedule.updated_at),
        "changed_by": schedule.changed_by,
        "change_reason": schedule.change_reason,
        "check": _check_payload(schedule, now, settings),
    }


def schedules_payload(
    schedules: tuple[Schedule, ...], settings: SchedulesSettings, now: datetime
) -> dict[str, Any]:
    """The owner's Schedules, and the ceiling a new one starts with."""
    return {
        "schedules": [schedule_payload(schedule, now, settings) for schedule in schedules],
        "default_max_tokens_per_day": settings.default_max_tokens_per_day,
    }


def fire_payload(fire: Fire) -> dict[str, Any]:
    """One Fire: the slot's state, why it started nothing when it did not, and the Run it began."""
    return {
        "fire_id": fire.fire_id,
        "schedule_id": fire.schedule_id,
        "slot": _utc(fire.slot),
        "state": fire.state.value,
        "reason": fire.reason,
        "run_id": fire.run_id,
        "conversation_id": fire.conversation_id,
        "missed_count": fire.missed_count,
        "last_slot": _utc(fire.last_slot),
        "origin": fire.origin.value,
        "input_preview": preview_line(fire.input_text),
        "last_error": fire.last_error,
        "flag_message": fire.flag_message,
        "plan": (
            None
            if fire.plan is None
            else {
                "kind": fire.plan.kind,
                "at": _utc(fire.plan.at),
                "reason": fire.plan.reason,
            }
        ),
        "created_at": _utc(fire.created_at),
        "updated_at": _utc(fire.updated_at),
    }


def preview_payload(
    settings: SchedulesSettings, body: PreviewInput, now: datetime
) -> dict[str, Any]:
    """The next ``PREVIEW_SLOTS`` slots of a cadence after ``now``, in UTC and on the zone's own clock.

    ``now`` is the Schedules' clock (``ScheduleService.now``), so a preview names the slots that
    saving it now would. The cadence is held to every rule saving it would be, so a refusal here
    is the one the owner would meet there; nothing is stored.
    """
    cadence = Cadence.create(
        zone_name=body.zone,
        cron=body.cron,
        at=body.at,
        now=now,
        min_interval=timedelta(
            minutes=settings.min_check_interval_minutes
            if body.check
            else settings.min_interval_minutes
        ),
    )
    slots: list[dict[str, str]] = []
    slot = cadence.first_slot(now)
    while slot is not None and len(slots) < PREVIEW_SLOTS:
        slots.append(
            {
                "at": format_utc_timestamp(slot),
                "local": slot.astimezone(cadence.zone).isoformat(),
            }
        )
        slot = cadence.next_slot(slot)
    return {"zone": cadence.zone_name, "slots": slots}


async def fires_page_payload(
    service: ScheduleService,
    user: UserContext,
    schedule_id: str,
    *,
    limit: int,
    cursor: str | None,
) -> dict[str, Any] | None:
    """One page of a Schedule's Fires, newest slot first; ``None`` when it is not this owner's.

    The history is bounded (``schedules.fires_kept``, which may be more than a page) and a slot is
    unique within a Schedule, so the cursor is the last slot the page ended on and the next page is
    read from before it: Fires that arrive while the reader pages never shift a page.
    """
    after = None
    if cursor is not None:
        try:
            after = parse_utc_timestamp(cursor)
        except ValueError:
            raise invalid_request("is not a cursor this API issued", "query", "cursor") from None
    page = await service.list_fires(user, schedule_id, limit=limit, before=after)
    if page is None:
        return None
    return {
        "fires": [fire_payload(fire) for fire in page.fires],
        "next_cursor": format_utc_timestamp(page.fires[-1].slot) if page.more else None,
    }


__all__ = [
    "FIRES_PAGE_DEFAULT",
    "FIRES_PAGE_MAX",
    "PREVIEW_SLOTS",
    "CadenceInput",
    "ScheduleEdit",
    "ScheduleInput",
    "ScheduleTrigger",
    "fire_payload",
    "fires_page_payload",
    "PreviewInput",
    "preview_payload",
    "schedule_payload",
    "schedules_payload",
]
