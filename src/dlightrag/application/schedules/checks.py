"""A Schedule's check: a command the Agent wrote, run at each slot in place of a Run (ADR 0103 Decision 17).

The look claims a Schedule that carries a check command and hands it here with no Fire. A check
spends no model tokens, so it may come as often as ``schedules.min_check_interval_minutes`` allows;
what it costs is a sandbox for as long as the command runs, which ``schedules.max_check_minutes_per_day``
bounds for a Schedule. It goes through these steps, and the first that does not hold ends it:

1. the claim's lease is taken again by the check that was handed it, or the check is not made: a
   lease that ran out and was claimed by another is not worked on twice;
2. a Schedule whose conversation does not exist yet has no workspace to check in, so its slot is an
   ordinary Run (which can write the script and then attach the command to the Schedule);
3. the Schedule must still act as its owner and its owner must still read a workspace, as for a
   Run: unattended code does not run under a stale identity;
4. its checks must not have used the day's sandbox time;
5. no Run of the Schedule, and nothing else in its conversation, may be working: a check that finds
   one working is skipped, not queued;
6. the command runs in the conversation's carried workspace, in the sandbox a Run's ``bash`` runs
   in, under the egress the owner's Runtime Policy says now (``engine/agent/run/agentspace_check``),
   its output held to the protection a ``bash`` result is;
7. when it ended, the conversation must still be where it was: a head that moved or a Run that
   began voids the check, which keeps nothing and is tried again at the next slot.

What the command printed is the event. Nothing printed is a quiet check: no Fire, no Run, no
tokens, only the Schedule's record. Something printed starts the Schedule's Run through the look's
own rules, with the text as an event block it is told is data; if a Run started too lately for
``schedules.min_interval_minutes``, the text is held on the Schedule and goes, with whatever came
after it, to the Run the next check may start. A start that is refused (a Run beat it to the
conversation, a limit, the daily ceiling) puts the text back with what waits. A command that failed,
or timed out, writes a Fire of its own and counts toward the failure streak, which pauses the
Schedule at ``schedules.failure_streak``, as it does for a Run.

The command's own files are kept after the record of the check is made, never before: a check
whose record could not be written leaves its state where it was, so that what it printed is printed
again and not lost.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Protocol

from dlightrag.application.access.principal import Principal
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.errors import ApplicationNotFoundError
from dlightrag.application.notices.sink import NO_NOTICES, NoticeSink
from dlightrag.application.schedules.firing import (
    CHECK_LEASE_MARGIN,
    ScheduledTurns,
    ScheduleFirer,
)
from dlightrag.application.schedules.model import (
    CHECK_NOTE_MAX_CHARS,
    EVENT_MAX_CHARS,
    HELD_MAX_CHARS,
    CheckResult,
    Clock,
    FireOrigin,
    FireState,
    Schedule,
    ScheduleState,
)
from dlightrag.application.schedules.notices import capped_draft, paused_draft
from dlightrag.application.schedules.store import (
    CheckEntry,
    CheckRecorded,
    DueFire,
    ScheduleStore,
)
from dlightrag.engine.agent.environment.sandbox import EgressProfile
from dlightrag.engine.agent.run.agentspace_check import (
    CheckOutcome,
    CheckTarget,
    OutputProtection,
)
from dlightrag.engine.dependencies import TransientDependencyError

logger = logging.getLogger(__name__)

_NO_EXECUTION = (
    "this deployment has no execution environment, so a check command cannot run; "
    "the Schedule's run can do the checking itself"
)

#: What starts a Run again when a start was refused or skipped: the text goes back to wait.
_NOT_STARTED = (
    FireState.SKIPPED_BUSY,
    FireState.SKIPPED_LIMIT,
    FireState.SKIPPED_STANDING,
    FireState.REFUSED,
    FireState.CANCELLED,
)


class CheckExecutor(Protocol):
    """Runs one command in a conversation's carried workspace, and keeps what it changed.

    See ``AgentspaceChecker``: ``keep`` is asked once the record of the check is made.
    """

    async def run(
        self,
        target: CheckTarget,
        command: str,
        *,
        egress: EgressProfile,
        timeout_seconds: float,
        still_current: Callable[[], Awaitable[bool]],
        protection: OutputProtection | None = None,
    ) -> CheckOutcome: ...

    async def keep(
        self,
        target: CheckTarget,
        outcome: CheckOutcome,
        *,
        still_current: Callable[[], Awaitable[bool]],
    ) -> bool: ...


class SessionWork(Protocol):
    """What a check reads of a conversation's Session: whether anyone works in it, and its head."""

    async def active_run(self, owner_id: str, session_id: str) -> str | None:
        """The Run working in the Session, or ``None`` when none is."""
        ...

    async def head(self, owner_id: str, session_id: str, lane_id: str) -> tuple[str, str] | None:
        """The (Run id, manifest digest) of the head the lane has committed, or ``None``."""
        ...


class ScheduleChecker:
    """Runs the checks of the Schedules the look hands it, and starts the Runs their output asks for."""

    def __init__(
        self,
        *,
        store: ScheduleStore,
        firer: ScheduleFirer,
        turns: ScheduledTurns,
        work: SessionWork,
        executor: CheckExecutor | None,
        egress: Callable[[Principal], Awaitable[EgressProfile]],
        settings: SchedulesSettings,
        protection: Callable[[str], OutputProtection] | None = None,
        clock: Clock | None = None,
        notices: NoticeSink = NO_NOTICES,
    ) -> None:
        self._store = store
        self._firer = firer
        self._turns = turns
        self._work = work
        self._executor = executor
        self._egress = egress
        self._settings = settings
        self._protection = protection
        self._clock = store.now if clock is None else clock
        self._notices = notices

    async def check(self, schedule: Schedule) -> None:
        """Make one check of a claimed Schedule, and keep what it did."""
        command = schedule.check
        if command is None:
            return
        now = await self._clock()
        lease = schedule.log.lease_until
        if lease is not None and not await self._store.renew_check_lease(
            schedule.owner_id,
            schedule.schedule_id,
            lease,
            now + timedelta(seconds=self._settings.check_timeout_seconds) + CHECK_LEASE_MARGIN,
        ):
            logger.info(
                "The claim of Schedule %s's check ran out; it is left", schedule.schedule_id
            )
            return
        if schedule.conversation_id is None:
            await self._ordinary_run(schedule, now)
            return
        authority = await self._firer.authority(schedule, now)
        if authority.refusal is not None:
            await self._refused(schedule, now, authority.refusal)
            return
        if authority.unconfirmed is not None:
            await self._unconfirmed(schedule, now, authority.unconfirmed)
            return
        try:
            conversation = await self._turns.ensure_scheduled_conversation(
                caller=schedule.principal,
                idempotency_key=f"check:{schedule.schedule_id}",
                conversation_id=schedule.conversation_id,
            )
        except ApplicationNotFoundError:
            # Its conversation is gone: an ordinary Run is what finds that out and pauses it.
            await self._ordinary_run(schedule, now)
            return
        if self._executor is None:
            await self._record(schedule, now, CheckResult.FAILED, note=_NO_EXECUTION)
            return
        used = schedule.log.seconds_on(self._day(schedule, now))
        limit = self._settings.max_check_minutes_per_day * 60
        if used >= limit:
            await self._capped(schedule, now, limit)
            return
        busy = await self._firer.previous_work(schedule, now)
        if busy is None and await self._work.active_run(schedule.owner_id, conversation.session_id):
            busy = "its conversation is working on a run"
        if busy is not None:
            await self._record(schedule, now, CheckResult.SKIPPED, note=busy, counted=False)
            return
        head = await self._work.head(
            schedule.owner_id, conversation.session_id, conversation.lane_id
        )

        async def still_current() -> bool:
            """The conversation has the head the check ran on, nobody works in it, and the Schedule
            is the one that was claimed: only then is what the check saw and wrote worth keeping."""
            if await self._work.active_run(schedule.owner_id, conversation.session_id):
                return False
            if (
                await self._work.head(
                    schedule.owner_id, conversation.session_id, conversation.lane_id
                )
                != head
            ):
                return False
            stored = await self._store.get(schedule.owner_id, schedule.schedule_id)
            return (
                stored is not None
                and stored.state is ScheduleState.ACTIVE
                and stored.check == command
            )

        target = CheckTarget(
            owner_id=schedule.owner_id,
            session_id=conversation.session_id,
            lane_id=conversation.lane_id,
            head_run_id=None if head is None else head[0],
            head_manifest_digest=None if head is None else head[1],
        )
        started = time.monotonic()
        try:
            outcome = await self._executor.run(
                target,
                command,
                egress=await self._egress(schedule.principal),
                timeout_seconds=self._settings.check_timeout_seconds,
                still_current=still_current,
                protection=(
                    None if self._protection is None else self._protection(schedule.owner_id)
                ),
            )
        except TransientDependencyError as outage:
            # The sandbox service or the volume is out: that is nobody's failure, and the next slot tries again.
            await self._record(
                schedule, await self._clock(), CheckResult.SKIPPED, note=str(outage), counted=False
            )
            return
        except Exception as error:
            # What cannot run is a failed check, so a command that never can does not fail silently for ever.
            logger.warning(
                "The check of Schedule %s could not be run", schedule.schedule_id, exc_info=True
            )
            await self._record(
                schedule,
                await self._clock(),
                CheckResult.FAILED,
                note=f"it could not be run: {type(error).__name__}",
            )
            return
        seconds = max(1, math.ceil(time.monotonic() - started))
        # The clock is read again: a check that ran for minutes did not end when it began, and the
        # Fire an event writes, and the Run interval, are measured from the moment it ended.
        at = await self._clock()
        settled = await self._settle(schedule, at, outcome, seconds)
        if settled is None or settled.recorded is None:
            # It failed, or was void, or the Schedule's command was replaced while it ran: nothing
            # it changed is kept.
            return
        if not await self._executor.keep(target, outcome, still_current=still_current):
            logger.warning(
                "The state of the check of Schedule %s was not kept; what it printed may come again",
                schedule.schedule_id,
            )
        await self._start(schedule, at, settled)

    async def _settle(
        self, schedule: Schedule, at: datetime, outcome: CheckOutcome, seconds: int
    ) -> _Settled | None:
        """Make the record of the check, and say what Run, if any, it asks for."""
        if outcome.voided:
            await self._record(
                schedule,
                at,
                CheckResult.SKIPPED,
                note="its conversation changed while the check ran, so the check is made again",
                counted=False,
            )
            return None
        if outcome.failure is not None:
            note = outcome.failure
            if outcome.stderr:
                note = f"{note}: {outcome.stderr}"
            await self._record(schedule, at, CheckResult.FAILED, note=note, seconds=seconds)
            return None
        printed = _event_text(outcome.stdout, outcome.stdout_truncated)
        held = schedule.log.held
        note = outcome.stderr or None
        if printed is None and held is None:
            recorded = await self._record(
                schedule, at, CheckResult.QUIET, note=note, seconds=seconds
            )
            return _Settled(recorded, None)
        if not await self._may_start(schedule, at):
            if printed is None:
                # Nothing new, and what waits may not go yet: the check was quiet.
                recorded = await self._record(
                    schedule, at, CheckResult.QUIET, note=note, seconds=seconds
                )
                return _Settled(recorded, None)
            recorded = await self._record(
                schedule,
                at,
                CheckResult.HELD,
                note=note,
                held=_cap(_waiting(schedule, at, held, printed), HELD_MAX_CHARS),
                seconds=seconds,
            )
            return _Settled(recorded, None)
        # What a Run is given: this check's output alone, or, with what waited for it, each with the
        # time it was printed.
        text = _cap(
            printed
            if held is None and printed is not None
            else _waiting(schedule, at, held, printed),
            HELD_MAX_CHARS,
        )
        recorded = await self._record(
            schedule, at, CheckResult.STARTED, note=note, event=text, seconds=seconds
        )
        return _Settled(recorded, text)

    async def _start(self, schedule: Schedule, at: datetime, settled: _Settled) -> None:
        """Start the Run an event asks for; one that is not started puts its text back to wait."""
        recorded = settled.recorded
        if settled.text is None or recorded is None or recorded.fire is None:
            return
        started = await self._firer.start(DueFire(recorded.schedule, recorded.fire))
        if started is not None and started.state in _NOT_STARTED:
            # A Run beat this one to the conversation, a limit or the ceiling was reached, or the
            # Schedule was paused: the text is not lost, and goes with the next Run that may start.
            await self._store.hold_event(
                schedule.owner_id, schedule.schedule_id, settled.text, at=at
            )

    async def _may_start(self, schedule: Schedule, now: datetime) -> bool:
        """Whether a Run may start now: the last one started at least the Run interval ago.

        A check may come every few minutes and costs nothing; a Run costs tokens, and its spacing
        is the Schedule's guard on them, whatever started it.
        """
        previous = await self._store.previous_fire(
            schedule.owner_id, schedule.schedule_id, now + timedelta(microseconds=1)
        )
        interval = timedelta(minutes=self._settings.min_interval_minutes)
        return previous is None or now - previous.slot >= interval

    def _day(self, schedule: Schedule, at: datetime) -> date:
        return at.astimezone(schedule.cadence.zone).date()

    async def _capped(self, schedule: Schedule, now: datetime, limit: int) -> None:
        """The day's sandbox time is used: the check is skipped, and the owner told once that day."""
        day = self._day(schedule, now)
        first = schedule.log.capped_day != day
        await self._record(
            schedule,
            now,
            CheckResult.SKIPPED,
            note=(
                f"its checks used {limit // 60} minutes of sandbox time today, "
                "the daily limit; they start again tomorrow"
            ),
            counted=False,
            capped=first,
        )
        if first:
            try:
                await self._notices.raise_notice(capped_draft(schedule, limit // 60))
            except Exception:
                logger.warning(
                    "Could not tell the owner that the checks of Schedule %s are capped",
                    schedule.schedule_id,
                    exc_info=True,
                )

    async def _record(
        self,
        schedule: Schedule,
        at: datetime,
        result: CheckResult,
        *,
        note: str | None,
        counted: bool = True,
        held: str | None = None,
        event: str | None = None,
        seconds: int = 0,
        capped: bool = False,
    ) -> CheckRecorded | None:
        """Make the record of a check. A record that cannot be made is an error and not a quiet
        check: the caller keeps nothing the check changed, and the next slot makes it again."""
        try:
            recorded = await self._store.record_check(
                schedule.owner_id,
                schedule.schedule_id,
                CheckEntry(
                    command=schedule.check or "",
                    result=result,
                    at=at,
                    day=self._day(schedule, at),
                    note=None if note is None else _clean(note)[:CHECK_NOTE_MAX_CHARS],
                    counted=counted,
                    held=None if held is None else _clean(held),
                    event=None if event is None else _clean(event),
                    seconds=seconds if counted else 0,
                    capped=capped,
                ),
                fires_kept=self._settings.fires_kept,
                failure_streak=self._settings.failure_streak,
            )
        except Exception:
            logger.exception(
                "The record of a check of Schedule %s could not be made", schedule.schedule_id
            )
            raise
        if recorded is not None and recorded.paused:
            try:
                await self._notices.raise_notice(paused_draft(recorded.schedule))
            except Exception:
                logger.warning(
                    "Could not tell the owner that Schedule %s paused",
                    schedule.schedule_id,
                    exc_info=True,
                )
        return recorded

    async def _ordinary_run(self, schedule: Schedule, now: datetime) -> None:
        """Start the Schedule's Run for this slot, as it would without a command."""
        due = await self._store.insert_fire(
            schedule,
            now,
            origin=FireOrigin.CLOCK,
            input_text=None,
            fires_kept=self._settings.fires_kept,
        )
        if due is not None:
            await self._firer.start(due)

    async def _unconfirmed(self, schedule: Schedule, now: datetime, reason: str) -> None:
        """End the slot as a Run's would end for the same reason: skipped, the Schedule not paused."""
        due = await self._store.insert_fire(
            schedule,
            now,
            origin=FireOrigin.CHECK,
            input_text=None,
            fires_kept=self._settings.fires_kept,
        )
        if due is not None:
            await self._firer.skip_unconfirmed(due.fire, reason)

    async def _refused(self, schedule: Schedule, now: datetime, reason: str) -> None:
        """End the slot the way a Run's would end for the same reason: refused, and the Schedule paused."""
        due = await self._store.insert_fire(
            schedule,
            now,
            origin=FireOrigin.CHECK,
            input_text=None,
            fires_kept=self._settings.fires_kept,
        )
        if due is not None:
            await self._firer.refuse(due.fire, reason)


@dataclass(frozen=True, slots=True)
class _Settled:
    """What the record of a check made, and the text of the Run it asks for, when it asks for one."""

    recorded: CheckRecorded | None
    text: str | None


def _clean(text: str) -> str:
    """Text a column of TEXT can hold: a NUL is replaced."""
    return text.replace("\x00", "\ufffd")


def _event_text(stdout: str, truncated: bool) -> str | None:
    """What a check printed as the text a Run is given, or ``None`` when it printed nothing."""
    text = _clean(stdout).strip()
    if not text:
        return None
    if truncated or len(text) > EVENT_MAX_CHARS:
        text = (
            text[:EVENT_MAX_CHARS]
            + f"\n[the output was cut: only its first {EVENT_MAX_CHARS} characters are shown]"
        )
    return text


def _waiting(schedule: Schedule, now: datetime, held: str | None, printed: str | None) -> str:
    """What waits for a Run: what was held, and what this check printed, each with its time."""
    if printed is None:
        return held or ""
    stamped = _stamped(schedule, now, printed)
    return stamped if held is None else f"{held}\n\n{stamped}"


def _stamped(schedule: Schedule, at: datetime, text: str) -> str:
    local = at.astimezone(schedule.cadence.zone)
    return f"[checked {local:%Y-%m-%d %H:%M} {schedule.cadence.zone_name}]\n{text}"


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    note = "\n[the rest was cut]"
    return text[: limit - len(note)] + note


__all__ = ["CheckExecutor", "ScheduleChecker", "SessionWork"]
