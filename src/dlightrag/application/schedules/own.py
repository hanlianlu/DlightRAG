# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run a Fire started changes its own Schedule's clock, and says why (ADR 0103 Decision 15).

The Schedules Module's own-Schedule ``update_schedule`` names no Schedule: the Schedule is the one
whose Fire this Run belongs to, found here, so a Run cannot reach another. What it may do is the
least that lets a Run pace itself, and what an owner's rules say about a cadence still binds it:

- ``at`` moves the *next* look to that instant and leaves the recurrence as it was, so a Run that
  forgets to decide leaves the recurrence as its fallback; for a Schedule of one time it moves that
  time. It must be at least the minimum interval away, and no more than 400 days.
- ``cron`` replaces the recurrence, held to the same rules as an owner's (valid, never closer than
  the minimum interval), and the next look is its first slot.
- ``pause`` stops it until the owner resumes it, and ``end`` completes it.
- ``check`` sets or replaces the command each slot runs in place of a Run, and an empty one removes
  it (Decision 17). A Schedule with a command is held to the check interval, and one whose command is
  taken away to the Run interval again, so a command comes off a Schedule that recurs closer than
  that only after a recurrence that does not.

It never renews the identity the Schedule acts as: an unattended Run is not the owner confirming it,
so the identity keeps its age and a Schedule whose sign-in has gone stale still pauses, as before.
It leaves a goal Schedule's clock, its prompt, its workspaces and its spend ceiling alone, and a
Schedule that is done takes no change. The change is kept on the Schedule as ``change_reason`` and
on the Run's Fire as its plan, in the Run's own line.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta

from dlightrag.agent_modules.schedules.own import OwnChange
from dlightrag.agent_modules.schedules.tools import (
    SCHEDULE_INVALID,
    SCHEDULE_NOT_FOUND,
    SCHEDULE_STATE,
    ScheduleRefusal,
)
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.notices.sink import NO_NOTICES, NoticeSink
from dlightrag.application.schedules.agent import schedule_record
from dlightrag.application.schedules.cadence import Cadence, CadenceError, zone_of
from dlightrag.application.schedules.errors import ScheduleInputError
from dlightrag.application.schedules.model import FirePlan, PlanKind, Schedule, ScheduleState
from dlightrag.application.schedules.notices import check_set_draft
from dlightrag.application.schedules.run_fires import RunFires
from dlightrag.application.schedules.store import ScheduleStore

logger = logging.getLogger(__name__)

#: How far ahead a Run may put its next look: the horizon a recurrence is checked over.
MAX_LOOK_AHEAD = timedelta(days=400)

_NOT_A_FIRES_RUN = "this run was not started by one of the user's Schedules"
_GONE = "the Schedule that started this run no longer exists"
_DONE = (
    "this Schedule is done and takes no change; to keep watching, the user makes a recurring one"
)
_PAUSED = "this Schedule is paused: only the user resumes it"
_GOAL = "this Schedule starts a goal, so its clock is the owner's; you can pause or end it"
_MOVED = "this Schedule was changed while you worked; read its state in the Scheduled list"
_NO_EXECUTION = (
    "this deployment has no execution environment, so a Schedule cannot run a check command"
)
_CHECK_LOOKS_EVERY_SLOT = (
    "a Schedule that runs a check command looks at every slot, so its next look cannot be put "
    "later with `when.at`; change `when.cron` to look less often"
)


class OwnSchedule:
    """What a Fire's Run may do to the Schedule that started it."""

    def __init__(
        self,
        *,
        store: ScheduleStore,
        fires: RunFires,
        settings: SchedulesSettings,
        checks_available: bool = False,
        notices: NoticeSink = NO_NOTICES,
    ) -> None:
        self._store = store
        self._fires = fires
        self._settings = settings
        self._checks_available = checks_available
        self._notices = notices

    async def change(
        self,
        *,
        owner_id: str,
        run_id: str,
        fire_id: str | None,
        at: datetime | None,
        cron: str | None,
        zone: str | None,
        pause: bool,
        end: bool,
        reason: str,
        check: str | None = None,
    ) -> OwnChange:
        """Apply the one change, keep it on the Schedule and the Fire, and say how it now stands."""
        fire = await self._fires.of(owner_id, run_id, fire_id)
        if fire is None:
            raise ScheduleRefusal(SCHEDULE_NOT_FOUND, _NOT_A_FIRES_RUN)
        schedule = await self._store.get(owner_id, fire.schedule_id)
        if schedule is None:
            raise ScheduleRefusal(SCHEDULE_NOT_FOUND, _GONE)
        if schedule.state is ScheduleState.COMPLETED:
            raise ScheduleRefusal(SCHEDULE_STATE, _DONE)
        if end:
            changed = await self._store.end(owner_id, schedule.schedule_id, note=reason)
            plan = FirePlan("ended", None, reason)
        elif pause:
            if schedule.state is not ScheduleState.ACTIVE:
                raise ScheduleRefusal(SCHEDULE_STATE, _PAUSED)
            changed = await self._store.pause(
                owner_id, schedule.schedule_id, reason=None, note=reason
            )
            plan = FirePlan("paused", None, reason)
        else:
            changed, plan = await self._edit(
                schedule, at=at, cron=cron, zone=zone, check=check, reason=reason
            )
        if changed is None:
            raise ScheduleRefusal(SCHEDULE_STATE, _MOVED)
        await self._store.record_plan(owner_id, fire.fire_id, plan)
        if check is not None and check.strip() and changed.check is not None:
            await self._tell(changed, changed.check)
        return OwnChange(schedule_record(changed), plan.kind, plan.at)

    async def _edit(
        self,
        schedule: Schedule,
        *,
        at: datetime | None,
        cron: str | None,
        zone: str | None,
        check: str | None,
        reason: str,
    ) -> tuple[Schedule | None, FirePlan]:
        """Move the Schedule's next look or recurrence, and set or remove its check command, in one change.

        The one change is one line of the Run's own words on the Schedule and on the Fire, so a
        recurrence and a command named together are one, which is how a watch is made in a single
        call: ``cron`` for how often it checks, ``check`` for what it runs.
        """
        if schedule.state is not ScheduleState.ACTIVE:
            raise ScheduleRefusal(SCHEDULE_STATE, _PAUSED)
        moves = at is not None or cron is not None
        if moves and schedule.goal_max_rounds is not None:
            raise ScheduleRefusal(SCHEDULE_STATE, _GOAL)
        if check is not None and check.strip() and not self._checks_available:
            raise ScheduleRefusal(SCHEDULE_INVALID, _NO_EXECUTION)
        after = schedule.check if check is None else (check.strip() or None)
        if after is not None and at is not None:
            # A Schedule that checks looks at every slot: a later next look would put its checks
            # off too, for as long as the Run said, and a Run has no business doing that.
            raise ScheduleRefusal(SCHEDULE_INVALID, _CHECK_LOOKS_EVERY_SLOT)
        now = await self._store.now()
        minutes = (
            self._settings.min_interval_minutes
            if after is None
            else self._settings.min_check_interval_minutes
        )
        minimum = timedelta(minutes=minutes)
        next_at: datetime | None = None
        kind: PlanKind = "check"
        try:
            edited = schedule if check is None else schedule.with_check(check)
            zone_name = zone or schedule.cadence.zone_name
            cadence = schedule.cadence
            if cron is not None:
                cadence = Cadence.create(
                    zone_name=zone_name, cron=cron, at=None, now=now, min_interval=minimum
                )
                next_at = cadence.first_slot(now)
                kind = "recurrence"
            elif at is not None:
                instant = at if at.tzinfo is not None else at.replace(tzinfo=zone_of(zone_name))
                next_at = instant.astimezone(now.tzinfo)
                if next_at < now + minimum:
                    raise CadenceError(f"the next look must be at least {minutes} minutes from now")
                if next_at > now + MAX_LOOK_AHEAD:
                    raise CadenceError("the next look must be within 400 days")
                # A recurrence carries on after it; a Schedule of one time has only this time to move.
                if schedule.cadence.expression is None:
                    cadence = Cadence(zone_name, None, next_at)
                kind = "next"
            elif after is None and schedule.check is not None:
                # Without a command a slot is a Run again, and a Run has the larger interval.
                Cadence.create(
                    zone_name=schedule.cadence.zone_name,
                    cron=schedule.cadence.cron,
                    at=None,
                    now=now,
                    min_interval=minimum,
                )
        except (CadenceError, ScheduleInputError) as error:
            raise ScheduleRefusal(SCHEDULE_INVALID, str(error)) from error
        edited = replace(
            edited,
            cadence=cadence,
            next_fire_at=schedule.next_fire_at if next_at is None else next_at,
            updated_at=now,
            changed_by="agent",
            change_reason=reason,
        )
        changed = await self._store.edit(edited, reschedule=next_at is not None)
        # A command named is what the Fire's plan says it did, the recurrence it came with beside it.
        planned: PlanKind = kind
        if check is not None:
            planned = "watch" if next_at is not None and after is not None else "check"
        return changed, FirePlan(planned, next_at, reason)

    async def _tell(self, schedule: Schedule, command: str) -> None:
        """Tell the owner what a Run set their Schedule's checks to run, as the command's own text.

        A command is code that runs again and again with nobody watching, set by a Run that has
        read whatever it has read: the owner is told each time, whatever the command, and
        a Notice that cannot be raised never undoes the change.
        """
        try:
            await self._notices.raise_notice(check_set_draft(schedule, command))
        except Exception:
            logger.warning(
                "Could not tell the owner of Schedule %s that its command was set",
                schedule.schedule_id,
                exc_info=True,
            )


__all__ = ["MAX_LOOK_AHEAD", "OwnSchedule"]
