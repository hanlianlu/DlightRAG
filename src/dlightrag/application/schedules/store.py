# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the Schedule service and the look need from durable storage (ADR 0103).

A narrow port, like the goal store: the PostgreSQL adapter and the unit fake are interchangeable.
The port is where the queue lives. ``claim_due`` is the one transaction that turns a due Schedule
into its Fires, and ``finish_fire`` is the one that ends a Fire and decides, from what is stored,
whether its Schedule has now failed often enough to pause.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Final, Protocol

from dlightrag.application.access.principal import UserContext
from dlightrag.application.schedules.model import (
    ChangedBy,
    CheckResult,
    ConfirmedIdentity,
    DuePlan,
    Fire,
    FireOrigin,
    FirePlan,
    FireState,
    Schedule,
)

#: How long the identity of an owner's latest human turn is the one the Agent's Schedule tools and the
#: deployment's own Schedules act under. It is not a setting: it says whose latest turn it was, which is
#: someone who has just written, and it is shorter than any age an identity may be trusted for with no one
#: present (the Runtime Policy ``standing``). Read and written by one rule, so the record is as old when
#: it is dropped as when it stops being read.
OWNER_IDENTITY_FRESH_FOR: Final = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class DueFire:
    """A pending Fire with the Schedule it belongs to, as the look starts it."""

    schedule: Schedule
    fire: Fire


@dataclass(frozen=True, slots=True)
class Claim:
    """What one claim transaction found: how many due Schedules, the Fires to start, and the
    Schedules that carry a check command, whose slot is a check and no Fire."""

    schedules: int
    due: tuple[DueFire, ...]
    checks: tuple[Schedule, ...] = ()


@dataclass(frozen=True, slots=True)
class TriggerRate:
    """How many times a Schedule may be triggered from outside within a window."""

    limit: int
    window: timedelta


@dataclass(frozen=True, slots=True)
class CheckEntry:
    """What one check did, as the store keeps it with the Schedule it belongs to.

    ``counted`` is whether the command ran (a check that was not run because a Run was working did
    not). ``held`` is what is left waiting for a Run after this check, ``None`` when nothing is.
    ``event`` is the output that starts a Run now: the Schedule's pending Fire for it is written
    with this entry, so the output is never in neither place. ``day`` is the date, in the Schedule's
    own zone, that ``at`` falls on. ``seconds`` is the sandbox time the check took, counted toward
    the day's limit when it ran, and ``capped`` says the owner is being told, on ``day``, that the
    limit was reached. Only a check that holds output (``held``) or starts a Run changes what waits
    for a Run: any other leaves it as it is.
    """

    command: str
    result: CheckResult
    at: datetime
    day: date
    note: str | None = None
    counted: bool = True
    held: str | None = None
    event: str | None = None
    seconds: int = 0
    capped: bool = False


@dataclass(frozen=True, slots=True)
class CheckRecorded:
    """The Schedule as a check left it, and the Fire it wrote: the pending one for an event, or the
    ``check_failed`` one for a failure. ``paused`` says the failure was the one that paused it."""

    schedule: Schedule
    fire: Fire | None = None
    paused: bool = False


class ScheduleStore(Protocol):
    """Schedules and their Fires. Every owner-facing method is scoped to one owner."""

    async def now(self) -> datetime:
        """The instant the store's clock reads, as an aware UTC time.

        Every decision the Schedules make by time reads this one clock, so processes whose own
        clocks differ still agree on what is due.
        """
        ...

    async def create(self, schedule: Schedule, *, max_active: int) -> Schedule:
        """Store a new active Schedule; raises ``ScheduleLimitError`` at ``max_active``."""
        ...

    async def remember_principal(self, owner_id: str, principal: UserContext) -> None:
        """Keep ``principal`` as the identity of the owner's latest human turn: one record per owner."""
        ...

    async def principal_of(self, owner_id: str) -> ConfirmedIdentity | None:
        """The identity the owner's latest human turn kept and when that turn presented it, or ``None``
        when none was or it is older than ``OWNER_IDENTITY_FRESH_FOR``."""
        ...

    async def get(self, owner_id: str, schedule_id: str) -> Schedule | None: ...

    async def list(self, owner_id: str) -> tuple[Schedule, ...]: ...

    async def edit(self, schedule: Schedule, *, reschedule: bool) -> Schedule | None:
        """Write the owner-editable parts; ``next_fire_at`` moves only when ``reschedule``."""
        ...

    async def pause(
        self, owner_id: str, schedule_id: str, *, reason: str | None, note: str | None = None
    ) -> Schedule | None:
        """Pause an active Schedule; ``None`` when it is missing or not active.

        ``reason`` says why the look paused it; an owner's own pause has none to give. ``note`` is
        the line its own Run gave when it paused itself (the Schedule keeps it as ``change_reason``).
        """
        ...

    async def end(self, owner_id: str, schedule_id: str, *, note: str) -> Schedule | None:
        """Complete an active or paused Schedule, which then fires no more; ``None`` when it is
        missing or already complete. ``note`` is the line its own Run gave."""
        ...

    async def resume(
        self,
        owner_id: str,
        schedule_id: str,
        *,
        principal: UserContext,
        max_active: int,
        changed_by: ChangedBy = "owner",
        confirmed_at: datetime | None = None,
    ) -> Schedule | None:
        """Resume a paused Schedule as ``principal``; ``None`` when missing or not paused.

        The identity is stamped confirmed now, or at ``confirmed_at`` when it was taken from a turn
        that presented it earlier."""
        ...

    async def delete(self, owner_id: str, schedule_id: str) -> bool: ...

    async def platform_paused(self) -> tuple[Schedule, ...]:
        """Every owner's Schedules that are paused with a reason: the ones the platform paused."""
        ...

    async def claim_due(
        self,
        now: datetime,
        *,
        limit: int,
        check_slots: int,
        fires_kept: int,
        check_lease: timedelta,
        plan: Callable[[Schedule], DuePlan],
    ) -> Claim:
        """Lock up to ``limit`` due Schedules, write the Fires ``plan`` names, and advance them.

        Besides them, up to ``check_slots`` due Schedules that carry a check command are claimed for
        a check: no Fire is written, and for ``check_lease`` no other look claims them. A Schedule
        whose last check is still inside its lease is not claimed at all, and none is claimed
        beyond the room the caller has to run a check in."""
        ...

    async def renew_check_lease(
        self, owner_id: str, schedule_id: str, held: datetime, until: datetime
    ) -> bool:
        """Hold the Schedule until ``until`` instead of ``held`` (the lease its claim took), only if
        it is still held until ``held``: a lease that ran out and was taken again is not renewed."""
        ...

    async def claim_pending(
        self, now: datetime, *, lease: timedelta, limit: int
    ) -> tuple[DueFire, ...]:
        """Take pending Fires nobody has touched for ``lease``, so one process retries each."""
        ...

    async def insert_fire(
        self,
        schedule: Schedule,
        slot: datetime,
        *,
        origin: FireOrigin,
        input_text: str | None,
        fires_kept: int,
        rate: TriggerRate | None = None,
    ) -> DueFire | None:
        """A pending Fire of ``origin`` carrying ``input_text`` for ``slot``, trimming to ``fires_kept``;
        ``None`` if the slot has one. With ``rate``, a Fire the Schedule already has that many of in
        the window raises ``ScheduleTriggerLimitError`` and none is written: the count and the write
        are one step, so two calls at once cannot both take the last place."""
        ...

    async def record_check(
        self,
        owner_id: str,
        schedule_id: str,
        entry: CheckEntry,
        *,
        fires_kept: int,
        failure_streak: int,
    ) -> CheckRecorded | None:
        """Keep what one check did, and let the Schedule be claimed for the next.

        A failed check writes a ``check_failed`` Fire and counts toward the streak, which pauses the
        Schedule when it reaches ``failure_streak``; any other that ran ends the streak. An ``event``
        writes the pending Fire its Run is started from. ``None`` when the Schedule is gone."""
        ...

    async def hold_event(self, owner_id: str, schedule_id: str, text: str, *, at: datetime) -> None:
        """Put back what a check printed and no Run could take, to go with the next that may."""
        ...

    async def has_open_fire(self, owner_id: str, schedule_id: str) -> bool:
        """Whether any Fire of the Schedule is still ``pending`` or ``started``."""
        ...

    async def earlier_pending_fire(
        self, owner_id: str, schedule_id: str, before: datetime, *, exclude: str
    ) -> Fire | None:
        """A Fire of the Schedule that is still ``pending`` with a slot before ``before``."""
        ...

    async def record_error(self, owner_id: str, fire_id: str, error: str) -> None:
        """Remember what stopped the latest attempt to start a pending Fire."""
        ...

    async def touch_fire(self, owner_id: str, fire_id: str) -> None:
        """Say a started Fire was just looked at, so the sweep reads others before it again."""
        ...

    async def finish_fire(
        self,
        owner_id: str,
        fire_id: str,
        *,
        expected: Sequence[FireState],
        state: FireState,
        reason: str | None = None,
        run_id: str | None = None,
        conversation_id: str | None = None,
        pause_reason: str | None = None,
        failure_streak: int,
    ) -> Fire | None:
        """Move a Fire from one of ``expected`` states to ``state``; ``None`` when it was elsewhere.

        A Fire that ends ``failed`` or ``refused`` pauses its active Schedule at once when
        ``pause_reason`` is given, and otherwise when the Schedule's newest ``failure_streak``
        Fires that ran or were refused all ended that way.
        """
        ...

    async def fire_for_run(self, owner_id: str, run_id: str) -> Fire | None: ...

    async def get_fire(self, owner_id: str, fire_id: str) -> Fire | None:
        """One Fire of the owner's by its id, or ``None`` when it is not theirs or is gone."""
        ...

    async def record_flag(self, owner_id: str, fire_id: str, message: str) -> None:
        """Keep the line a Fire's Run told its owner on the Fire, the newest over an older one."""
        ...

    async def record_plan(self, owner_id: str, fire_id: str, plan: FirePlan) -> None:
        """Keep what a Fire's Run decided about its Schedule's clock, the newest over an older one."""
        ...

    async def previous_fire(self, owner_id: str, schedule_id: str, before: datetime) -> Fire | None:
        """The newest Fire before ``before`` that started a Run."""
        ...

    async def unsettled_fires(self, *, older_than: datetime, limit: int) -> tuple[Fire, ...]:
        """Fires still ``started`` that nothing has touched since ``older_than``."""
        ...

    async def list_fires(
        self, owner_id: str, schedule_id: str, *, limit: int, before: datetime | None = None
    ) -> tuple[Fire, ...] | None:
        """The Schedule's newest Fires first, at most ``limit``, only those whose slot is before ``before`` when
        given; ``None`` when it is not this owner's."""
        ...

    async def spent_tokens(self, owner_id: str, schedule_id: str, *, since: datetime) -> int:
        """Tokens spent since ``since`` by the Runs this Schedule's Fires started."""
        ...


__all__ = [
    "OWNER_IDENTITY_FRESH_FOR",
    "CheckEntry",
    "CheckRecorded",
    "Claim",
    "DueFire",
    "ScheduleStore",
    "TriggerRate",
]
