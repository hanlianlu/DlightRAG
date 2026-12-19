# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Schedule store stand-in that keeps the PostgreSQL adapter's claim, fence and streak rules."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

from dlightrag.application.access.principal import UserContext
from dlightrag.application.schedules.errors import (
    ScheduleLimitError,
    ScheduleTriggerLimitError,
)
from dlightrag.application.schedules.model import (
    STREAK_STATES,
    ChangedBy,
    CheckLog,
    CheckResult,
    ConfirmedIdentity,
    DuePlan,
    Fire,
    FireOrigin,
    FirePlan,
    FireState,
    Schedule,
    ScheduleState,
    Target,
    failure_streak_reached,
)
from dlightrag.application.schedules.store import (
    OWNER_IDENTITY_FRESH_FOR,
    CheckEntry,
    CheckRecorded,
    Claim,
    DueFire,
    TriggerRate,
)


async def manual_fire(
    store: FakeScheduleStore | Any, schedule: Schedule, slot: datetime, *, fires_kept: int
) -> DueFire | None:
    """The pending Fire Run now writes: manual, for ``slot``, carrying nothing."""
    return await store.insert_fire(
        schedule, slot, origin=FireOrigin.MANUAL, input_text=None, fires_kept=fires_kept
    )


class Clock:
    """A settable instant, so a test moves time instead of waiting for it."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    async def __call__(self) -> datetime:
        return self.now

    def advance(self, **span: float) -> None:
        self.now += timedelta(**span)


@dataclass
class _Held:
    fire: Fire
    claimed_at: datetime


class FakeScheduleStore:
    """In-memory Schedules and Fires, with the transactions of the real store as plain methods."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.schedules: dict[str, Schedule] = {}
        self.held: dict[str, _Held] = {}
        #: What the Runs of any Schedule's Fires are said to have spent; the real store reads it.
        self.spent = 0
        #: The identity of each owner's latest human turn, one per owner, and when it was presented.
        self.principals: dict[str, UserContext] = {}
        self.presented: dict[str, datetime] = {}
        #: Until when each Schedule claimed for a check is held, so no look claims it again.
        self.leases: dict[str, datetime] = {}
        #: When each Schedule was last triggered from outside, as the Schedule's own row keeps it.
        self.triggers: dict[str, list[datetime]] = {}

    async def now(self) -> datetime:
        return self.clock.now

    @property
    def fires(self) -> list[Fire]:
        return sorted((held.fire for held in self.held.values()), key=lambda fire: fire.slot)

    def fires_of(self, schedule_id: str) -> list[Fire]:
        return [fire for fire in self.fires if fire.schedule_id == schedule_id]

    async def create(self, schedule: Schedule, *, max_active: int) -> Schedule:
        active = [
            item
            for item in self.schedules.values()
            if item.owner_id == schedule.owner_id and item.state is ScheduleState.ACTIVE
        ]
        if len(active) >= max_active:
            raise ScheduleLimitError(max_active)
        self.schedules[schedule.schedule_id] = schedule
        return schedule

    async def remember_principal(self, owner_id: str, principal: UserContext) -> None:
        self.principals[owner_id] = principal
        self.presented[owner_id] = self.clock.now

    async def principal_of(self, owner_id: str) -> ConfirmedIdentity | None:
        user = self.principals.get(owner_id)
        if user is None:
            return None
        confirmed_at = self.presented.get(owner_id, self.clock.now)
        if self.clock.now - confirmed_at >= OWNER_IDENTITY_FRESH_FOR:
            return None  # no one's latest turn any more
        return ConfirmedIdentity(user=user, confirmed_at=confirmed_at)

    async def get(self, owner_id: str, schedule_id: str) -> Schedule | None:
        found = self.schedules.get(schedule_id)
        return found if found is not None and found.owner_id == owner_id else None

    async def list(self, owner_id: str) -> tuple[Schedule, ...]:
        return tuple(item for item in self.schedules.values() if item.owner_id == owner_id)

    async def platform_paused(self) -> tuple[Schedule, ...]:
        return tuple(
            item
            for item in self.schedules.values()
            if item.state is ScheduleState.PAUSED and item.pause_reason is not None
        )

    async def edit(self, schedule: Schedule, *, reschedule: bool) -> Schedule | None:
        current = await self.get(schedule.owner_id, schedule.schedule_id)
        if current is None or current.state is ScheduleState.COMPLETED:
            return None
        kept = schedule if reschedule else replace(schedule, next_fire_at=current.next_fire_at)
        # The record of the checks is the command's: a different command starts it again.
        kept = replace(kept, log=CheckLog() if kept.check != current.check else current.log)
        self.schedules[schedule.schedule_id] = kept
        return kept

    async def pause(
        self, owner_id: str, schedule_id: str, *, reason: str | None, note: str | None = None
    ) -> Schedule | None:
        current = await self.get(owner_id, schedule_id)
        if current is None or current.state is not ScheduleState.ACTIVE:
            return None
        paused = replace(
            current,
            state=ScheduleState.PAUSED,
            pause_reason=reason,
            change_reason=note,
            log=replace(current.log, paused=False),
        )
        return self._put(paused if note is None else replace(paused, changed_by="agent"))

    async def end(self, owner_id: str, schedule_id: str, *, note: str) -> Schedule | None:
        current = await self.get(owner_id, schedule_id)
        if current is None or current.state is ScheduleState.COMPLETED:
            return None
        return self._put(
            replace(
                current,
                state=ScheduleState.COMPLETED,
                pause_reason=None,
                next_fire_at=None,
                change_reason=note,
                changed_by="agent",
            )
        )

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
        current = await self.get(owner_id, schedule_id)
        if current is None or current.state is not ScheduleState.PAUSED:
            return None
        active = [
            item
            for item in self.schedules.values()
            if item.owner_id == owner_id and item.state is ScheduleState.ACTIVE
        ]
        if len(active) >= max_active:
            raise ScheduleLimitError(max_active)
        now = self.clock.now
        return self._put(
            replace(
                current,
                state=ScheduleState.ACTIVE,
                pause_reason=None,
                change_reason=None,
                principal=principal,
                principal_stamped_at=now if confirmed_at is None else confirmed_at,
                resumed_at=now,
                changed_by=changed_by,
                log=replace(current.log, failures=0, paused=False),
            )
        )

    async def delete(self, owner_id: str, schedule_id: str) -> bool:
        if await self.get(owner_id, schedule_id) is None:
            return False
        del self.schedules[schedule_id]
        for fire_id in [
            key for key, held in self.held.items() if held.fire.schedule_id == schedule_id
        ]:
            del self.held[fire_id]
        return True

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
        waiting = sorted(
            (
                item
                for item in self.schedules.values()
                if item.state is ScheduleState.ACTIVE
                and item.next_fire_at is not None
                and item.next_fire_at <= now
                and self.leases.get(item.schedule_id, now) <= now
            ),
            key=lambda item: item.next_fire_at or now,
        )
        due = [item for item in waiting if item.check is None][:limit] + [
            item for item in waiting if item.check is not None
        ][: max(check_slots, 0)]
        pending: list[DueFire] = []
        checks: list[Schedule] = []
        for schedule in due:
            decision = plan(schedule)
            written: list[Fire] = []
            for draft in decision.fires:
                if any(f.slot == draft.slot for f in self.fires_of(schedule.schedule_id)):
                    continue
                fire = self._new_fire(
                    schedule,
                    draft.slot,
                    draft.state,
                    reason=draft.reason,
                    missed_count=draft.missed_count,
                    last_slot=draft.last_slot,
                )
                if draft.state is FireState.PENDING:
                    written.append(fire)
            moved = self._put(replace(schedule, next_fire_at=decision.next_fire_at))
            self._trim(schedule.schedule_id, fires_kept)
            if schedule.check is not None:
                self.leases[schedule.schedule_id] = now + check_lease
                moved = self._put(
                    replace(moved, log=replace(moved.log, lease_until=now + check_lease))
                )
                checks.append(moved)
            if decision.next_fire_at is None and not written:
                moved = self._put(
                    replace(
                        moved,
                        state=ScheduleState.PAUSED,
                        pause_reason=decision.fires[-1].reason or "its time passed without a start",
                    )
                )
            pending.extend(DueFire(moved, fire) for fire in written)
        return Claim(len(due), tuple(pending), tuple(checks))

    async def claim_pending(
        self, now: datetime, *, lease: timedelta, limit: int
    ) -> tuple[DueFire, ...]:
        taken = [
            held
            for held in sorted(self.held.values(), key=lambda held: held.fire.slot)
            if held.fire.state is FireState.PENDING and held.claimed_at < now - lease
        ][:limit]
        for held in taken:
            held.claimed_at = now
        return tuple(DueFire(self.schedules[held.fire.schedule_id], held.fire) for held in taken)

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
        if rate is not None:
            # Counted off the Schedule's own list, not off the Fires it keeps, as the real store does.
            recent = sorted(
                instant
                for instant in self.triggers.get(schedule.schedule_id, [])
                if instant > slot - rate.window
            )
            if len(recent) >= rate.limit:
                raise ScheduleTriggerLimitError(rate.limit, recent[0] + rate.window - slot)
            self.triggers[schedule.schedule_id] = [*recent, slot]
        if any(fire.slot == slot for fire in self.fires_of(schedule.schedule_id)):
            return None
        fire = self._new_fire(
            schedule, slot, FireState.PENDING, origin=origin, input_text=input_text
        )
        self._trim(schedule.schedule_id, fires_kept)
        return DueFire(schedule, fire)

    async def record_check(
        self,
        owner_id: str,
        schedule_id: str,
        entry: CheckEntry,
        *,
        fires_kept: int,
        failure_streak: int,
    ) -> CheckRecorded | None:
        current = await self.get(owner_id, schedule_id)
        if current is None or current.check != entry.command:
            return None
        log = current.log
        failed = entry.result is CheckResult.FAILED
        same_day = log.day == entry.day
        held, held_at = log.held, log.held_at
        if entry.result is CheckResult.HELD:
            held, held_at = entry.held, log.held_at or entry.at
        elif entry.result is CheckResult.STARTED:
            held, held_at = None, None
        kept = replace(
            log,
            failures=(
                log.failures + 1
                if failed
                else log.failures
                if entry.result is CheckResult.SKIPPED
                else 0
            ),
            last_at=entry.at,
            last_result=entry.result,
            last_note=entry.note,
            day=entry.day if entry.counted else log.day,
            count=((log.count + 1 if same_day else 1) if entry.counted else log.count),
            seconds=(
                (log.seconds + entry.seconds if same_day else entry.seconds)
                if entry.counted
                else log.seconds
            ),
            held=held,
            held_at=held_at,
            capped_day=entry.day if entry.capped else log.capped_day,
            lease_until=None,
        )
        schedule = self._put(replace(current, log=kept))
        self.leases.pop(schedule_id, None)
        fire: Fire | None = None
        if entry.event is not None:
            fire = self._new_fire(
                schedule,
                entry.at,
                FireState.PENDING,
                origin=FireOrigin.CHECK,
                input_text=entry.event,
            )
        paused = False
        if failed:
            fire = self._new_fire(
                schedule,
                entry.at,
                FireState.CHECK_FAILED,
                reason=entry.note,
                origin=FireOrigin.CHECK,
            )
            if schedule.state is ScheduleState.ACTIVE and kept.failures >= failure_streak:
                schedule = self._put(
                    replace(
                        schedule,
                        state=ScheduleState.PAUSED,
                        pause_reason=(
                            f"its check command failed {kept.failures} times in a row; "
                            f"the latest: {entry.note}"
                        )[:500],
                        log=replace(kept, paused=True),
                    )
                )
                paused = True
        if fire is not None:
            self._trim(schedule_id, fires_kept)
        return CheckRecorded(schedule, fire, paused)

    async def renew_check_lease(
        self, owner_id: str, schedule_id: str, held: datetime, until: datetime
    ) -> bool:
        current = await self.get(owner_id, schedule_id)
        if current is None or current.check is None or self.leases.get(schedule_id) != held:
            return False
        self.leases[schedule_id] = until
        self._put(replace(current, log=replace(current.log, lease_until=until)))
        return True

    async def hold_event(self, owner_id: str, schedule_id: str, text: str, *, at: datetime) -> None:
        current = await self.get(owner_id, schedule_id)
        if current is None or current.check is None:
            return
        held = text if current.log.held is None else f"{current.log.held}\n\n{text}"
        self._put(
            replace(
                current,
                log=replace(
                    current.log,
                    held=held,
                    held_at=current.log.held_at or at,
                    last_result=CheckResult.HELD,
                ),
            )
        )

    async def has_open_fire(self, owner_id: str, schedule_id: str) -> bool:
        return any(
            fire.owner_id == owner_id and fire.state in (FireState.PENDING, FireState.STARTED)
            for fire in self.fires_of(schedule_id)
        )

    async def earlier_pending_fire(
        self, owner_id: str, schedule_id: str, before: datetime, *, exclude: str
    ) -> Fire | None:
        return next(
            (
                fire
                for fire in self.fires_of(schedule_id)
                if fire.owner_id == owner_id
                and fire.state is FireState.PENDING
                and fire.slot < before
                and fire.fire_id != exclude
            ),
            None,
        )

    async def record_error(self, owner_id: str, fire_id: str, error: str) -> None:
        held = self.held.get(fire_id)
        if held is not None and held.fire.owner_id == owner_id:
            held.fire = replace(held.fire, last_error=error)

    async def touch_fire(self, owner_id: str, fire_id: str) -> None:
        held = self.held.get(fire_id)
        if held is not None and held.fire.owner_id == owner_id:
            held.fire = replace(held.fire, updated_at=self.clock.now)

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
        held = self.held.get(fire_id)
        if held is None or held.fire.owner_id != owner_id or held.fire.state not in expected:
            return None
        fire = replace(
            held.fire,
            state=state,
            reason=reason,
            run_id=run_id or held.fire.run_id,
            conversation_id=conversation_id or held.fire.conversation_id,
            updated_at=self.clock.now,
        )
        held.fire = fire
        schedule = self.schedules[fire.schedule_id]
        if (
            conversation_id is not None
            and schedule.target is Target.SAME_CONVERSATION
            and schedule.conversation_id is None
        ):
            schedule = self._put(replace(schedule, conversation_id=conversation_id))
        active = schedule.state is ScheduleState.ACTIVE
        if (
            active
            and schedule.cadence.expression is None
            and schedule.next_fire_at is None
            and not fire.manual
            and FireState.PENDING in expected
        ):
            if state is FireState.STARTED:
                schedule = self._put(replace(schedule, state=ScheduleState.COMPLETED))
            else:
                schedule = self._put(
                    replace(
                        schedule,
                        state=ScheduleState.PAUSED,
                        pause_reason=fire.reason or str(state),
                    )
                )
            active = False
        bad = state in (FireState.FAILED, FireState.REFUSED) or (
            state is FireState.MISSED and fire.last_error is not None
        )
        if active and bad:
            why = pause_reason
            if why is None:
                since = schedule.resumed_at
                outcomes = [
                    FireState.FAILED if other.state is FireState.MISSED else other.state
                    for other in reversed(self.fires_of(fire.schedule_id))
                    if (since is None or other.created_at >= since)
                    and (
                        other.state in STREAK_STATES
                        or (other.state is FireState.MISSED and other.last_error is not None)
                    )
                ][:failure_streak]
                if failure_streak_reached(outcomes, failure_streak):
                    why = f"the last {failure_streak} fires failed or were refused: {reason}"
            if why is not None:
                self._put(replace(schedule, state=ScheduleState.PAUSED, pause_reason=why))
        return fire

    async def fire_for_run(self, owner_id: str, run_id: str) -> Fire | None:
        return next((f for f in self.fires if f.owner_id == owner_id and f.run_id == run_id), None)

    async def get_fire(self, owner_id: str, fire_id: str) -> Fire | None:
        return next(
            (f for f in self.fires if f.owner_id == owner_id and f.fire_id == fire_id), None
        )

    async def record_flag(self, owner_id: str, fire_id: str, message: str) -> None:
        held = self.held.get(fire_id)
        if held is not None and held.fire.owner_id == owner_id:
            held.fire = replace(held.fire, flag_message=message)

    async def record_plan(self, owner_id: str, fire_id: str, plan: FirePlan) -> None:
        held = self.held.get(fire_id)
        if held is not None and held.fire.owner_id == owner_id:
            held.fire = replace(held.fire, plan=plan)

    async def previous_fire(self, owner_id: str, schedule_id: str, before: datetime) -> Fire | None:
        earlier = [
            f
            for f in self.fires_of(schedule_id)
            if f.owner_id == owner_id and f.run_id is not None and f.slot < before
        ]
        return earlier[-1] if earlier else None

    async def unsettled_fires(self, *, older_than: datetime, limit: int) -> tuple[Fire, ...]:
        return tuple(
            f for f in self.fires if f.state is FireState.STARTED and f.updated_at < older_than
        )[:limit]

    async def list_fires(
        self, owner_id: str, schedule_id: str, *, limit: int, before: datetime | None = None
    ) -> tuple[Fire, ...] | None:
        if await self.get(owner_id, schedule_id) is None:
            return None
        newest = reversed(self.fires_of(schedule_id))
        return tuple(fire for fire in newest if before is None or fire.slot < before)[:limit]

    async def spent_tokens(self, owner_id: str, schedule_id: str, *, since: datetime) -> int:
        del owner_id, schedule_id, since
        return self.spent

    def _put(self, schedule: Schedule) -> Schedule:
        self.schedules[schedule.schedule_id] = schedule
        return schedule

    def _new_fire(
        self,
        schedule: Schedule,
        slot: datetime,
        state: FireState,
        *,
        reason: str | None = None,
        missed_count: int | None = None,
        last_slot: datetime | None = None,
        origin: FireOrigin = FireOrigin.CLOCK,
        input_text: str | None = None,
    ) -> Fire:
        now = self.clock.now
        fire = Fire(
            fire_id=str(uuid.uuid4()),
            schedule_id=schedule.schedule_id,
            owner_id=schedule.owner_id,
            slot=slot,
            state=state,
            reason=reason,
            run_id=None,
            conversation_id=None,
            missed_count=missed_count,
            last_slot=last_slot,
            created_at=now,
            updated_at=now,
            origin=origin,
            input_text=input_text,
        )
        self.held[fire.fire_id] = _Held(fire, now)
        return fire

    def _trim(self, schedule_id: str, fires_kept: int) -> None:
        for old in self.fires_of(schedule_id)[:-fires_kept]:
            del self.held[old.fire_id]
