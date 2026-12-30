# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an owner does with a Schedule (ADR 0007 §3).

Every method is scoped to the caller's owner: a Schedule that is not theirs is the same miss as
one that does not exist, as a conversation is. Creating, editing and resuming record the caller as
the identity the Schedule acts as from then on; the Agent reaches this service only through
``AgentSchedules``, as the owner's latest human turn. The workspaces a caller names are the ones
the transport already authorized for them. The firing rules read access again at every fire, so what
was readable when the Schedule was written is not trusted.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from functools import partial

from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.notices.core_types import SCHEDULE_CHECK_PAUSED, SCHEDULE_PAUSED
from dlightrag.application.notices.model import NoticeDraft
from dlightrag.application.notices.sink import NO_NOTICES, NoticeSink
from dlightrag.application.schedules.cadence import Cadence
from dlightrag.application.schedules.errors import ScheduleInputError, ScheduleStateError
from dlightrag.application.schedules.firing import ScheduleFirer
from dlightrag.application.schedules.model import (
    EXTERNAL_TEXT_MAX_CHARS,
    ChangedBy,
    Clock,
    ConfirmedIdentity,
    Fire,
    FireOrigin,
    Schedule,
    ScheduleState,
    Target,
)
from dlightrag.application.schedules.notices import (
    paused_draft,
    resolve_check_notices,
    resolve_fire_failed,
    resolve_paused,
    resolve_schedule_target,
    resolve_unconfirmed,
)
from dlightrag.application.schedules.store import DueFire, ScheduleStore, TriggerRate

FIRES_PAGE_DEFAULT = 50
FIRES_PAGE_MAX = 200


@dataclass(frozen=True, slots=True)
class FiresPage:
    "One page of a Schedule's Fires, newest slot first, and whether older ones remain."

    fires: tuple[Fire, ...]
    more: bool


class ScheduleService:
    """Create, edit, pause, resume, run and delete one owner's Schedules, and read their Fires."""

    def __init__(
        self,
        *,
        store: ScheduleStore,
        firer: ScheduleFirer,
        settings: SchedulesSettings,
        checks_available: bool = False,
        clock: Clock | None = None,
        notices: NoticeSink = NO_NOTICES,
        conversation_exists: Callable[[str, str], Awaitable[bool]] | None = None,
    ) -> None:
        self._store = store
        self._firer = firer
        self._settings = settings
        self._checks_available = checks_available
        self._clock = store.now if clock is None else clock
        self._notices = notices
        self._conversation_exists = conversation_exists

    async def create(
        self,
        user: UserContext,
        *,
        name: str,
        prompt: str,
        workspaces: Sequence[str],
        zone: str,
        target: Target = Target.NEW_CONVERSATION,
        conversation_id: str | None = None,
        cron: str | None = None,
        at: datetime | None = None,
        max_tokens_per_day: int | None = None,
        goal_max_rounds: int | None = None,
        check: str | None = None,
        changed_by: ChangedBy = "owner",
        independent: bool = False,
        confirmed_at: datetime | None = None,
    ) -> Schedule:
        """Save a new active Schedule: a recurrence (``cron``) or a single time (``at``).

        ``user`` is confirmed now unless ``confirmed_at`` says when its person last presented it: the
        Agent and the deployment act under the identity of the owner's latest turn, and a Schedule made
        on it is no newer than it (its ``principal_stamped_at``).

        With ``independent`` every Run it starts is accepted independent of the owner's other
        conversations; that is its to say when it is made, and no edit changes it.

        With ``conversation_id`` (``same_conversation`` only), the Schedule continues in that owned
        conversation from its first slot, so carried workspace files and check scripts are present
        immediately.

        With ``goal_max_rounds`` each fire starts a Goal whose objective is ``prompt`` and which
        runs at most that many rounds; the fire's Run is round 1. With ``check`` each slot runs that
        command instead, and a Run starts only when it prints something.

        Refused when the cadence is invalid or recurs closer than the minimum interval, and when
        the owner already holds the most active Schedules the deployment allows.
        """
        now = await self._clock()
        self._require_checks(check)
        cadence = Cadence.create(
            zone_name=zone, cron=cron, at=at, now=now, min_interval=self._min_interval(check)
        )
        owner_id = owner_id_from_user(user)
        schedule = Schedule.create(
            owner_id=owner_id,
            principal=user,
            name=name,
            prompt=prompt,
            workspaces=workspaces,
            target=target,
            conversation_id=conversation_id,
            cadence=cadence,
            max_tokens_per_day=(
                self._settings.default_max_tokens_per_day
                if max_tokens_per_day is None
                else max_tokens_per_day
            ),
            now=now,
            goal_max_rounds=goal_max_rounds,
            check=check,
            changed_by=changed_by,
            independent=independent,
            confirmed_at=confirmed_at,
        )
        if schedule.conversation_id is not None and self._conversation_exists is not None:
            if not await self._conversation_exists(owner_id, schedule.conversation_id):
                raise ScheduleInputError("the conversation named for this Schedule does not exist")
        return await self._store.create(schedule, max_active=self._settings.max_active_per_owner)

    async def now(self) -> datetime:
        """The instant Schedules are decided by: the database's, the same for every process."""
        return await self._clock()

    async def principal_of(self, owner_id: str) -> ConfirmedIdentity | None:
        """The identity the owner's latest human turn kept and when it was presented, or ``None`` when there
        is none from the last day.

        What a Schedule the deployment makes for the owner acts as (ADR 0126): the owner, as they last signed in.
        """
        return await self._store.principal_of(owner_id)

    async def remember_principal(self, owner_id: str, user: UserContext) -> None:
        """Record an authenticated owner's current identity so deployment-initiated Schedules can act for them."""
        await self._store.remember_principal(owner_id, user)

    async def get(self, user: UserContext, schedule_id: str) -> Schedule | None:
        return await self._store.get(owner_id_from_user(user), schedule_id)

    async def list(self, user: UserContext) -> tuple[Schedule, ...]:
        return await self._store.list(owner_id_from_user(user))

    async def update(
        self,
        user: UserContext,
        schedule_id: str,
        *,
        name: str | None = None,
        prompt: str | None = None,
        workspaces: Sequence[str] | None = None,
        zone: str | None = None,
        cron: str | None = None,
        at: datetime | None = None,
        max_tokens_per_day: int | None = None,
        goal_max_rounds: int | None = None,
        check: str | None = None,
        changed_by: ChangedBy = "owner",
        confirmed_at: datetime | None = None,
    ) -> Schedule | None:
        """Change the parts that are named; ``None`` when the Schedule is not this owner's.

        ``confirmed_at`` is when ``user`` was last presented by its person, where that is not now.

        Naming ``cron`` or ``at`` replaces the cadence, and naming only ``zone`` keeps its
        recurrence, or its single time, in the new zone. A cadence that differs from the current
        one recomputes the next slot from now; one that is the same changes nothing. A ``check``
        sets or replaces the check command, and an empty one removes it; a Schedule with no
        command is held to the Run interval again, so one that recurs closer than that is refused
        until its cadence is changed too. A completed Schedule takes no edit.
        """
        owner_id = owner_id_from_user(user)
        current = await self._store.get(owner_id, schedule_id)
        if current is None:
            return None
        if current.state is ScheduleState.COMPLETED:
            raise ScheduleStateError("a completed Schedule cannot be edited; create a new one")
        now = await self._clock()
        self._require_checks(check)
        after = current.check if check is None else (check.strip() or None)
        minimum = self._min_interval(after)
        cadence = None
        if cron is not None or at is not None:
            cadence = Cadence.create(
                zone_name=zone or current.cadence.zone_name,
                cron=cron,
                at=at,
                now=now,
                min_interval=minimum,
            )
        elif zone is not None and current.cadence.expression is None:
            cadence = current.cadence.in_zone(zone)
        elif zone is not None or (current.check is not None and after is None):
            # A zone moves the slots, and a command taken away leaves slots that were only held to
            # the check interval: either way the recurrence is measured again.
            cadence = Cadence.create(
                zone_name=zone or current.cadence.zone_name,
                cron=current.cadence.cron,
                at=None,
                now=now,
                min_interval=minimum,
            )
        edited = current.edit(
            principal=user,
            now=now,
            name=name,
            prompt=prompt,
            workspaces=workspaces,
            cadence=cadence,
            max_tokens_per_day=max_tokens_per_day,
            goal_max_rounds=goal_max_rounds,
            check=check,
            changed_by=changed_by,
            confirmed_at=confirmed_at,
        )
        stored = await self._store.edit(
            edited, reschedule=not edited.cadence.same_slots(current.cadence)
        )
        # Its owner has just confirmed the identity it acts as: what asked them to is over.
        await resolve_unconfirmed(self._notices, owner_id, schedule_id)
        return stored

    async def pause(self, user: UserContext, schedule_id: str) -> Schedule | None:
        """Stop a Schedule firing until the owner resumes it; pausing a paused one is a no-op."""
        owner_id = owner_id_from_user(user)
        current = await self._store.get(owner_id, schedule_id)
        if current is None or current.state is ScheduleState.PAUSED:
            return current
        if current.state is ScheduleState.COMPLETED:
            raise ScheduleStateError("a completed Schedule has nothing left to pause")
        paused = await self._store.pause(owner_id, schedule_id, reason=None)
        return paused or await self._store.get(owner_id, schedule_id)

    async def resume(
        self,
        user: UserContext,
        schedule_id: str,
        *,
        changed_by: ChangedBy = "owner",
        confirmed_at: datetime | None = None,
    ) -> Schedule | None:
        """Let a paused Schedule fire again, acting as the caller from now on.

        ``confirmed_at`` is when the caller was last presented by their person, where that is not now.

        Slots it slept through are not replayed beyond the one late fire the grace window allows.
        """
        owner_id = owner_id_from_user(user)
        current = await self._store.get(owner_id, schedule_id)
        if current is None or current.state is ScheduleState.ACTIVE:
            return current
        if current.state is ScheduleState.COMPLETED:
            raise ScheduleStateError("a completed Schedule has fired its time; create a new one")
        if current.next_fire_at is None:
            raise ScheduleStateError("this Schedule has no time to wait for; edit it to name one")
        resumed = await self._store.resume(
            owner_id,
            schedule_id,
            principal=user,
            max_active=self._settings.max_active_per_owner,
            changed_by=changed_by,
            confirmed_at=confirmed_at,
        )
        if resumed is not None:
            canonical_id = _canonical_schedule_id(schedule_id)
            await resolve_paused(self._notices, owner_id, canonical_id)
            await resolve_unconfirmed(self._notices, owner_id, canonical_id)
        return resumed or await self._store.get(owner_id, schedule_id)

    async def delete(self, user: UserContext, schedule_id: str) -> bool:
        """Remove a Schedule and its Fires. The conversations its Runs wrote stay."""
        owner_id = owner_id_from_user(user)
        deleted = await self._store.delete(owner_id, schedule_id)
        if deleted:
            canonical_id = _canonical_schedule_id(schedule_id)
            await resolve_paused(self._notices, owner_id, canonical_id)
            await resolve_fire_failed(self._notices, owner_id, canonical_id)
            await resolve_unconfirmed(self._notices, owner_id, canonical_id)
            await resolve_check_notices(self._notices, owner_id, canonical_id)
            await resolve_schedule_target(self._notices, owner_id, canonical_id)
        return deleted

    async def reconcile_notices(self) -> None:
        """Make the Notices say what the database says: the Schedules the platform paused, and no
        other. Run at a writer's start and every hour, so a pause whose raise was lost with its
        process is told."""
        for notice_type in (SCHEDULE_PAUSED, SCHEDULE_CHECK_PAUSED):
            await self._notices.reconcile(
                notice_type.name, partial(self._paused_drafts, notice_type.name)
            )

    async def _paused_drafts(self, notice_type: str) -> list[NoticeDraft]:
        drafts = [paused_draft(item) for item in await self._store.platform_paused()]
        return [draft for draft in drafts if draft.type == notice_type]

    async def run_now(
        self,
        user: UserContext,
        schedule_id: str,
        *,
        text: str | None = None,
        external: bool = False,
    ) -> Fire | None:
        """Fire once now, under every rule a clock fire meets, as the caller.

        The Fire's slot is this moment, and it is manual: the owner's own request runs a Schedule that
        is paused or completed and leaves it as it was. A call from outside does not: a Schedule
        that is not active was stopped by its owner or by the platform, and a token a script holds
        does not undo that. Refused while the Schedule has a Fire still starting or working, since
        a second Run beside it is what the rules exist to prevent. ``None`` when the Schedule is
        not this owner's, or when another process moved the Fire first.

        ``external`` is a call from outside the product (the REST route, under its authentication):
        the Fire says so, it may carry ``text`` that the Run is given as data and never as an
        instruction (ADR 0007 §3), and a Schedule takes only
        ``schedules.external_triggers_per_hour`` of them an hour, counted on the Schedule itself so
        that how many Fires it keeps does not change it.
        """
        owner_id = owner_id_from_user(user)
        schedule = await self._store.get(owner_id, schedule_id)
        if schedule is None:
            return None
        carried = _external_text(text) if external else None
        if external and schedule.state is not ScheduleState.ACTIVE:
            raise ScheduleStateError(
                f"this Schedule is {schedule.state.value}: only its owner runs it, from the app"
            )
        if await self._store.has_open_fire(owner_id, schedule_id):
            raise ScheduleStateError("this Schedule already has a fire starting or working")
        now = await self._clock()
        due = await self._store.insert_fire(
            schedule,
            now,
            origin=FireOrigin.EXTERNAL if external else FireOrigin.MANUAL,
            input_text=carried,
            fires_kept=self._settings.fires_kept,
            rate=(
                TriggerRate(self._settings.external_triggers_per_hour, timedelta(hours=1))
                if external
                else None
            ),
        )
        if due is None:
            raise ScheduleStateError("a run was requested at this very moment; try again")
        asked = replace(schedule, principal=user, principal_stamped_at=now)
        return await self._firer.start(DueFire(asked, due.fire))

    async def list_fires(
        self,
        user: UserContext,
        schedule_id: str,
        *,
        limit: int = FIRES_PAGE_DEFAULT,
        before: datetime | None = None,
    ) -> FiresPage | None:
        """One page of the Schedule's Fires, newest slot first, those with a slot before ``before`` when given;
        ``None`` when it is not this owner's. The store keeps ``fires_kept`` Fires, which may be more than a page, so
        a reader reaches the older ones by asking again before the last slot of the page it has."""
        size = max(1, min(limit, FIRES_PAGE_MAX))
        read = await self._store.list_fires(
            owner_id_from_user(user), schedule_id, limit=size + 1, before=before
        )
        return None if read is None else FiresPage(fires=read[:size], more=len(read) > size)

    def _min_interval(self, check: str | None) -> timedelta:
        """How close two slots may be: a Schedule that runs a check command spends no tokens at a
        slot, so it is held to the check interval, and any other to the Run interval."""
        minutes = (
            self._settings.min_interval_minutes
            if check is None
            else self._settings.min_check_interval_minutes
        )
        return timedelta(minutes=minutes)

    def _require_checks(self, check: str | None) -> None:
        if check is not None and check.strip() and not self._checks_available:
            raise ScheduleInputError(
                "this deployment has no execution environment, so a Schedule cannot run a check "
                "command; the Schedule's run can do the checking itself"
            )


def _external_text(text: str | None) -> str | None:
    """The text an external call carries, or ``None`` for one that carries none; too long is refused."""
    if text is None or not text.strip():
        return None
    if "\x00" in text:
        raise ScheduleInputError("the text cannot hold a NUL character")
    if len(text) > EXTERNAL_TEXT_MAX_CHARS:
        raise ScheduleInputError(f"the text is at most {EXTERNAL_TEXT_MAX_CHARS} characters")
    return text


def _canonical_schedule_id(schedule_id: str) -> str:
    try:
        return str(uuid.UUID(schedule_id))
    except ValueError:
        return schedule_id


__all__ = ["FIRES_PAGE_DEFAULT", "FIRES_PAGE_MAX", "FiresPage", "ScheduleService"]
