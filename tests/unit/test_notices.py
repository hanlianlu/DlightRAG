# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Notices: what a type may say, and what raising, resolving and reading one does (ADR 0042).

The store is the in-memory stand-in with the PostgreSQL store's transactions as plain methods; the
semantics only a database can keep (two replicas raising at once, the open-key index) are the
integration suite's.
"""

from __future__ import annotations

import re
import string
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.application.access.control import (
    AccessAction,
    AccessControl,
    AccessDeniedError,
    AccessSubject,
    AllowAllAccessControl,
)
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.notices.core_types import (
    CONVERSATION_TURN_REFUSED,
    CORE_TYPES,
    GOAL_COMPLETED,
    NOTICES_OVERFLOW,
    OPERATOR_NOTE,
    SCHEDULE_CHECK_CAPPED,
    SCHEDULE_CHECK_SET,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_FLAGGED,
    SCHEDULE_PAUSED,
    SCHEDULE_UNCONFIRMED,
    OperatorNoteParams,
    ScheduleFireParams,
    ScheduleFlaggedParams,
    ScheduleParams,
    core_registry,
)
from dlightrag.application.notices.errors import NoticeNotFoundError, NoticeResolutionError
from dlightrag.application.notices.model import (
    DEPLOYMENT,
    SETTINGS_SECTIONS,
    Audience,
    AudienceKind,
    NoticeDraft,
    Resolution,
    Severity,
    Target,
    TargetKind,
    Unread,
)
from dlightrag.application.notices.registry import (
    LOCALES,
    NoticeParams,
    NoticeRegistry,
    NoticeType,
    Words,
)
from dlightrag.application.notices.service import OPEN_CAP, REOPEN_WINDOW, Notices, decide
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.notices.store import Refusal, Standing, Write
from tests.support.notices import FakeNoticeStore
from tests.support.schedules import Clock

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
DAVE = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
ERIN = UserContext(user_id="erin", auth_mode="jwt", claims={"iss": "https://issuer"})
DAVE_ID, ERIN_ID = owner_id_from_user(DAVE), owner_id_from_user(ERIN)
OWNER = Audience.owned_by(DAVE_ID)


class AdministratorsOnly(AllowAllAccessControl):
    """Only the user named ``root`` holds ``deployment_notices.read``, as the admin preset does."""

    async def check(
        self, subject: AccessSubject, action: str, *, workspace: str | None = None
    ) -> None:
        if (
            action == AccessAction.DEPLOYMENT_NOTICES_READ
            and getattr(subject, "user_id", "") != "root"
        ):
            raise AccessDeniedError("only administrators read the deployment's notices")


ROOT = UserContext(user_id="root", auth_mode="jwt", claims={"iss": "https://issuer"})


def _settings(**fields: Any):
    async def read() -> NoticesSettings:
        return NoticesSettings(**fields)

    return read


def _notices(
    *, access: AccessControl | None = None, store: FakeNoticeStore | None = None
) -> tuple[Notices, FakeNoticeStore, Clock]:
    clock = Clock(NOW)
    kept = store or FakeNoticeStore(clock)
    notices = Notices(
        store=kept,
        registry=core_registry(),
        access=access or AllowAllAccessControl(),
        settings=_settings(),
    )
    return notices, kept, clock


def _reading(*drafts: NoticeDraft) -> Callable[[], Awaitable[Sequence[NoticeDraft]]]:
    """A producer's reading of its durable state: these drafts."""

    async def read() -> Sequence[NoticeDraft]:
        return drafts

    return read


def _paused(name: str = "Weekly review", *, subject: str = "s1", owner: Audience = OWNER):
    return SCHEDULE_PAUSED.draft(
        owner, subject, ScheduleParams(name=name), target=Target.schedule(subject)
    )


def _failed(severity: Severity | None = None, *, subject: str = "s1", kind: str = "boom"):
    return SCHEDULE_FIRE_FAILED.draft(
        OWNER,
        subject,
        ScheduleFireParams(name="Weekly review", error_kind=kind, slot=NOW),
        severity=severity or Severity.INFO,
        target=Target.schedule(subject),
    )


def _flagged(slot: datetime = NOW, *, subject: str = "s1", conversation: str = "c1"):
    return SCHEDULE_FLAGGED.draft(
        OWNER,
        subject,
        ScheduleFlaggedParams(name="Watch the filing", slot=slot, message=f"Due {slot:%H:%M}."),
        target=Target.conversation(conversation),
    )


def _note(title: str = "Maintenance", severity: Severity = Severity.INFO, subject: str = "a"):
    return OPERATOR_NOTE.draft(
        DEPLOYMENT, subject, OperatorNoteParams(title=title), severity=severity
    )


# -- the registry ---------------------------------------------------------------------------


def test_every_core_type_has_words_in_every_locale_that_name_only_its_parameters() -> None:
    for notice_type in CORE_TYPES:
        assert set(notice_type.words) == set(LOCALES)
        fields = set(notice_type.params.model_fields)
        for words in notice_type.words.values():
            for template in (words.title, words.body):
                named = {name for _, name, _, _ in string.Formatter().parse(template)}
                assert named - {None} <= fields


def test_a_type_that_names_a_missing_parameter_or_locale_fails_when_it_is_built() -> None:
    class One(NoticeParams):
        name: str

    def build(words: dict[str, Words]) -> NoticeType[One]:
        return NoticeType(
            name="x.y",
            params=One,
            severities=(Severity.INFO,),
            resolution=Resolution.READER,
            audiences=(AudienceKind.OWNER,),
            words=words,
        )

    good = Words("{name}", "")
    with pytest.raises(ValueError, match="'other'"):
        build({"en": Words("{other}", ""), "zh": good})
    with pytest.raises(ValueError, match="exactly"):
        build({"en": good})
    build({"en": good, "zh": good})


def test_a_deployment_type_cannot_name_one_owners_place() -> None:
    class One(NoticeParams):
        name: str

    words = {"en": Words("t", ""), "zh": Words("t", "")}
    with pytest.raises(ValueError, match="deployment"):
        NoticeType(
            name="x.y",
            params=One,
            severities=(Severity.INFO,),
            resolution=Resolution.READER,
            audiences=(AudienceKind.DEPLOYMENT,),
            words=words,
            target=TargetKind.SCHEDULE,
        )


def test_a_draft_must_fit_its_type() -> None:
    with pytest.raises(ValueError, match="not raised at alert"):
        SCHEDULE_PAUSED.draft(OWNER, "s1", ScheduleParams(name="n"), severity=Severity.ALERT)
    with pytest.raises(ValueError, match="deployment audience"):
        SCHEDULE_PAUSED.draft(DEPLOYMENT, "s1", ScheduleParams(name="n"))
    with pytest.raises(ValueError, match="cannot point at"):
        SCHEDULE_PAUSED.draft(
            OWNER, "s1", ScheduleParams(name="n"), target=Target.conversation("c1")
        )
    with pytest.raises(ValueError, match="say which"):
        SCHEDULE_FIRE_FAILED.draft(
            OWNER,
            "s1",
            ScheduleFireParams(name="n", error_kind="boom", slot=NOW),
        )


def test_a_parameter_is_bounded_and_nothing_unnamed_is_kept() -> None:
    assert len(ScheduleParams(name="x" * 500).name) == 80
    with pytest.raises(ValidationError):
        ScheduleParams.model_validate({"name": "n", "extra": "no"})
    with pytest.raises(ValidationError):
        OperatorNoteParams(title="t" * 81)


def test_the_words_are_rendered_in_the_readers_locale_and_fall_back_to_english() -> None:
    params = {"name": "Weekly review"}

    english = SCHEDULE_PAUSED.render(params, "en-GB")
    chinese = SCHEDULE_PAUSED.render(params, "zh-CN")

    assert english.title == "Schedule “Weekly review” was paused"
    assert chinese.title == "定时任务「Weekly review」已暂停"
    assert SCHEDULE_PAUSED.render(params, "fr") == SCHEDULE_PAUSED.render(params, "en")


def test_a_targeted_notice_may_not_name_a_settings_section_the_page_lacks() -> None:
    Target.settings("connections")
    with pytest.raises(ValueError, match="no section"):
        Target.settings("billing")


def test_a_stored_target_that_no_longer_validates_is_no_target_rather_than_an_error() -> None:
    assert Target.from_stored({"kind": "settings", "ref": "connections"}) == Target.settings(
        "connections"
    )
    assert Target.from_stored(None) is None
    for stale in (
        {"kind": "settings", "ref": "billing"},  # a section the page lost
        {"kind": "inbox", "ref": "x"},  # a kind a later release added
        {"kind": "schedule", "ref": ""},
        {"kind": "schedule", "ref": "s" * 65},
        {"kind": "schedule"},
        {},
    ):
        assert Target.from_stored(stale) is None


def test_the_settings_sections_are_the_ones_the_web_ships() -> None:
    source = Path(__file__).resolve().parents[2] / "frontend/ui/settings-summary.ts"
    uncommented = re.sub(r"//.*", "", source.read_text())
    match = re.search(r"export type SettingsSection =((?:\s*\|\s*'[a-z-]+')+);", uncommented)
    assert match is not None
    assert tuple(re.findall(r"'([a-z-]+)'", match.group(1))) == SETTINGS_SECTIONS


def test_the_registry_refuses_two_types_of_one_name_and_a_draft_of_an_unknown_one() -> None:
    with pytest.raises(ValueError, match="twice"):
        NoticeRegistry((SCHEDULE_PAUSED, SCHEDULE_PAUSED))
    with pytest.raises(ValueError, match="not registered"):
        NoticeRegistry((SCHEDULE_FIRE_FAILED,)).validate(_paused())


# -- what raising decides -------------------------------------------------------------------


def _standing(open_notice=None, resolved=None, open_count: int = 0) -> Standing:
    return Standing(NOW, open_notice, resolved, open_count)


async def _kept(draft: NoticeDraft, store: FakeNoticeStore):
    return await store.apply(draft, lambda standing: decide(standing, draft))


async def test_a_first_raise_opens_a_notice_and_an_occurrence_counts_without_opening_it_again():
    notices, store, clock = _notices()

    await notices.raise_notice(_failed())
    (first,) = store.notices.values()
    clock.advance(minutes=5)
    await notices.raise_notice(_failed(kind="other"))

    (again,) = store.notices.values()
    assert (first.occurrences, again.occurrences) == (1, 2)
    assert again.opened_seq == first.opened_seq
    assert again.opened_at == first.opened_at
    assert again.params["error_kind"] == "other"
    assert again.last_raised_at > first.last_raised_at


async def test_a_raise_at_a_higher_severity_opens_again_and_a_lower_one_does_not():
    notices, store, clock = _notices()
    await notices.raise_notice(_failed(Severity.INFO))
    (info,) = store.notices.values()

    clock.advance(minutes=1)
    await notices.raise_notice(_failed(Severity.ACTION))
    (escalated,) = store.notices.values()
    clock.advance(minutes=1)
    await notices.raise_notice(_failed(Severity.INFO))
    (lowered,) = store.notices.values()

    assert escalated.opened_seq > info.opened_seq
    assert escalated.severity is Severity.ACTION
    assert lowered.opened_seq == escalated.opened_seq
    # An occurrence replaces what the Notice says, severity included: the producer decides it.
    assert lowered.severity is Severity.INFO


async def test_a_raise_within_a_day_of_its_resolution_reopens_that_notice():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused())
    (first,) = store.notices.values()
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))

    clock.advance(hours=23)
    await notices.raise_notice(_paused())

    (reopened,) = store.notices.values()
    assert reopened.notice_id == first.notice_id
    assert reopened.is_open
    assert reopened.opened_seq > first.opened_seq
    assert reopened.occurrences == 2


async def test_a_raise_after_a_day_makes_a_new_notice():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused())
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))

    clock.advance(seconds=REOPEN_WINDOW.total_seconds() + 1)
    await notices.raise_notice(_paused())

    assert len(store.notices) == 2
    assert sum(notice.is_open for notice in store.notices.values()) == 1


async def test_the_audience_at_its_cap_keeps_nothing_and_says_so_once():
    notices, store, _clock = _notices()
    for number in range(OPEN_CAP):
        await notices.raise_notice(_paused(subject=f"s{number}"))
    assert len(store.notices) == OPEN_CAP

    await notices.raise_notice(_paused(subject="one-more"))
    await notices.raise_notice(_paused(subject="and-another"))

    assert len(store.notices) == OPEN_CAP + 1
    overflow = next(n for n in store.notices.values() if n.type == NOTICES_OVERFLOW.name)
    assert overflow.severity is Severity.ALERT
    assert overflow.params == {"overflowed_type": SCHEDULE_PAUSED.name}
    # The second drop counted on the one Notice instead of making another.
    assert overflow.occurrences == 2
    # An occurrence of a Notice the audience already holds is still kept at the cap.
    await notices.raise_notice(_paused(subject="s0", name="renamed"))
    assert next(n for n in store.notices.values() if n.key.endswith(":s0")).params == {
        "name": "renamed"
    }


async def test_the_overflow_of_one_audience_is_not_another_audiences():
    notices, store, _clock = _notices()
    for number in range(OPEN_CAP):
        await notices.raise_notice(_paused(subject=f"s{number}"))

    await notices.raise_notice(_paused(subject="erins", owner=Audience.owned_by(ERIN_ID)))

    assert [n for n in store.notices.values() if n.audience.owner_id == ERIN_ID][0].type == (
        SCHEDULE_PAUSED.name
    )


def test_decide_names_what_each_standing_writes() -> None:
    draft = _failed(Severity.INFO)
    assert isinstance(decide(_standing(), draft), Write)
    assert decide(_standing(open_count=OPEN_CAP), draft) is Refusal.OVERFLOW
    overflow = NOTICES_OVERFLOW.draft(OWNER, "cap", NOTICES_OVERFLOW.params(overflowed_type="x.y"))
    assert isinstance(decide(_standing(open_count=OPEN_CAP), overflow), Write)


# -- the sink never reaches a producer ------------------------------------------------------


async def test_a_notice_that_cannot_be_stored_never_raises_to_its_producer():
    notices, store, _clock = _notices()
    store.fails = True

    await notices.raise_notice(_paused())
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))
    await notices.reconcile(SCHEDULE_PAUSED.name, _reading(_paused()))

    assert store.notices == {}


async def test_a_draft_of_a_type_nobody_registered_is_dropped_not_raised():
    notices, store, _clock = _notices()
    stray = NoticeType(
        name="stray.type",
        params=ScheduleParams,
        severities=(Severity.INFO,),
        resolution=Resolution.READER,
        audiences=(AudienceKind.OWNER,),
        words={"en": Words("t", ""), "zh": Words("t", "")},
    ).draft(OWNER, "s1", ScheduleParams(name="n"))

    await notices.raise_notice(stray)

    assert store.notices == {}


async def test_the_operator_command_hears_what_the_sink_swallows():
    notices, store, _clock = _notices()
    store.fails = True

    with pytest.raises(RuntimeError, match="went away"):
        await notices.keep(_note())


# -- resolving and reconciling --------------------------------------------------------------


async def test_resolving_ends_the_open_notice_and_a_second_resolve_changes_nothing():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused())
    clock.advance(minutes=1)

    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))
    (resolved,) = store.notices.values()
    clock.advance(minutes=1)
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))

    assert resolved.resolved_at == NOW + timedelta(minutes=1)
    assert store.notices[resolved.notice_id].resolved_at == resolved.resolved_at


async def test_reconciling_raises_what_is_missing_and_resolves_what_is_not_true_any_more():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused(subject="gone"))
    await notices.raise_notice(_paused(subject="stays"))
    clock.advance(minutes=1)

    await notices.reconcile(
        SCHEDULE_PAUSED.name, _reading(_paused(subject="stays"), _paused(subject="new"))
    )

    by_key = {n.key: n for n in store.notices.values()}
    assert not by_key[SCHEDULE_PAUSED.key("gone")].is_open
    assert by_key[SCHEDULE_PAUSED.key("stays")].is_open
    assert by_key[SCHEDULE_PAUSED.key("new")].is_open
    # A reconciliation restates what stands; it is not another occurrence.
    assert by_key[SCHEDULE_PAUSED.key("stays")].occurrences == 1


async def test_reconciling_one_type_leaves_the_others_alone():
    notices, store, clock = _notices()
    await notices.raise_notice(_failed())
    clock.advance(minutes=1)

    await notices.reconcile(SCHEDULE_PAUSED.name, _reading())

    assert all(n.is_open for n in store.notices.values())


async def test_a_notice_raised_after_the_state_was_read_is_not_resolved_by_that_reading():
    """The reviewer's scenario: the state is read (nothing paused), a Fire pauses a Schedule and
    its raise commits, and only then does the reconciliation resolve what the reading lacks."""
    notices, store, clock = _notices()

    async def read() -> Sequence[NoticeDraft]:
        paused: list[NoticeDraft] = []
        clock.advance(seconds=1)
        await notices.raise_notice(_paused(subject="late"))
        clock.advance(seconds=1)
        return paused

    await notices.reconcile(SCHEDULE_PAUSED.name, read)

    assert next(iter(store.notices.values())).is_open


async def test_a_notice_raised_at_the_instant_the_fence_was_taken_is_not_resolved_either():
    notices, store, _clock = _notices()

    async def read() -> Sequence[NoticeDraft]:
        await notices.raise_notice(_paused(subject="same-instant"))
        return []

    await notices.reconcile(SCHEDULE_PAUSED.name, read)

    assert next(iter(store.notices.values())).is_open


async def test_a_notice_raised_before_the_state_was_read_and_absent_from_it_is_resolved():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused(subject="before"))
    clock.advance(seconds=1)

    await notices.reconcile(SCHEDULE_PAUSED.name, _reading())

    assert not next(iter(store.notices.values())).is_open


async def test_a_key_resolved_after_the_state_was_read_is_not_opened_again_by_that_reading():
    """The reverse: the reading still shows the Schedule paused, the owner resumes it (the
    producer resolves) before the reconciliation raises what it read."""
    notices, store, clock = _notices()
    await notices.raise_notice(_paused(subject="s1"))

    async def read() -> Sequence[NoticeDraft]:
        paused = [_paused(subject="s1")]
        clock.advance(seconds=1)
        await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))
        clock.advance(seconds=1)
        return paused

    await notices.reconcile(SCHEDULE_PAUSED.name, read)

    (only,) = store.notices.values()
    assert not only.is_open
    assert only.occurrences == 1


async def test_a_key_resolved_before_the_state_was_read_is_opened_again_by_it():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused(subject="s1"))
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s1"))
    clock.advance(seconds=1)

    await notices.reconcile(SCHEDULE_PAUSED.name, _reading(_paused(subject="s1")))

    (only,) = store.notices.values()
    assert only.is_open
    assert only.occurrences == 1, "restating what stands is no new occurrence"


async def test_a_producer_that_cannot_read_its_state_costs_the_reconciliation_and_nothing_else():
    notices, store, _clock = _notices()
    await notices.raise_notice(_paused())

    async def unreadable() -> Sequence[NoticeDraft]:
        raise RuntimeError("the database went away")

    await notices.reconcile(SCHEDULE_PAUSED.name, unreadable)

    assert next(iter(store.notices.values())).is_open


# -- readers --------------------------------------------------------------------------------


async def test_an_owner_reads_their_own_notices_and_never_another_owners():
    notices, _store, _clock = _notices(access=AdministratorsOnly())
    await notices.raise_notice(_paused(subject="daves"))
    await notices.raise_notice(_paused(subject="erins", owner=Audience.owned_by(ERIN_ID)))

    dave = await notices.reader(DAVE)
    erin = await notices.reader(ERIN)

    assert [v.notice.key for v in await notices.list(dave, resolved=False, locale="en")] == [
        SCHEDULE_PAUSED.key("daves")
    ]
    assert [v.notice.key for v in await notices.list(erin, resolved=False, locale="en")] == [
        SCHEDULE_PAUSED.key("erins")
    ]


async def test_the_deployments_notices_need_the_action_and_the_admin_preset_alone_holds_it():
    notices, _store, _clock = _notices(access=AdministratorsOnly())
    await notices.raise_notice(_note("Maintenance tonight"))

    admin = await notices.reader(ROOT)
    owner = await notices.reader(DAVE)

    assert admin.deployment and not owner.deployment
    assert [v.title for v in await notices.list(admin, resolved=False, locale="en")] == [
        "Maintenance tonight"
    ]
    assert await notices.list(owner, resolved=False, locale="en") == ()
    assert (await notices.summary(owner)).info == 0
    assert (await notices.summary(admin)).info == 1


async def test_without_access_control_the_one_owner_holds_everything():
    notices, _store, _clock = _notices()
    await notices.raise_notice(_note())
    await notices.raise_notice(_paused())

    everything = await notices.reader(DAVE)

    assert everything.deployment
    assert len(await notices.list(everything, resolved=False, locale="en")) == 2


async def test_the_listing_is_newest_opening_first_and_pages_by_the_sequence():
    notices, _store, _clock = _notices()
    for number in range(5):
        await notices.raise_notice(_paused(subject=f"s{number}"))
    reader = await notices.reader(DAVE)

    first = await notices.list(reader, resolved=False, locale="en", limit=2)
    second = await notices.list(
        reader, resolved=False, locale="en", limit=2, before_seq=first[-1].notice.opened_seq
    )

    assert [v.notice.key for v in first + second] == [
        SCHEDULE_PAUSED.key(f"s{number}") for number in (4, 3, 2, 1)
    ]


async def test_reading_marks_a_notice_read_until_it_opens_again_but_not_for_an_occurrence():
    notices, _store, clock = _notices()
    await notices.raise_notice(_failed(Severity.INFO))
    reader = await notices.reader(DAVE)
    (view,) = await notices.list(reader, resolved=False, locale="en")
    assert not view.read

    clock.advance(minutes=1)
    await notices.mark_read(reader, view.notice.notice_id)
    clock.advance(minutes=1)
    await notices.raise_notice(_failed(Severity.INFO, kind="again"))  # an occurrence
    (after_occurrence,) = await notices.list(reader, resolved=False, locale="en")
    clock.advance(minutes=1)
    await notices.raise_notice(_failed(Severity.ACTION))  # an opening
    (after_opening,) = await notices.list(reader, resolved=False, locale="en")

    assert after_occurrence.read
    assert not after_opening.read


async def test_a_notice_that_is_over_once_seen_is_resolved_by_its_reading_and_opens_again():
    notices, store, clock = _notices()
    await notices.raise_notice(_flagged())
    reader = await notices.reader(DAVE)
    (view,) = await notices.list(reader, resolved=False, locale="en")
    assert view.resolution is Resolution.READER
    assert (await notices.summary(reader)).action == 1

    await notices.mark_read(reader, view.notice.notice_id)

    assert not store.notices[view.notice.notice_id].is_open
    assert (await notices.summary(reader)).action == 0
    clock.advance(hours=2)
    await notices.raise_notice(_flagged(NOW + timedelta(hours=2)))
    (again,) = await notices.list(reader, resolved=False, locale="en")
    # The same row, opened again within the day: unread, with the news counted and the new slot.
    assert again.notice.notice_id == view.notice.notice_id
    assert not again.read
    assert again.notice.occurrences == 2
    assert again.notice.opened_seq > view.notice.opened_seq
    assert again.notice.params["slot"] == (NOW + timedelta(hours=2)).isoformat().replace(
        "+00:00", "Z"
    )
    assert (await notices.summary(reader)).action == 1


async def test_a_notice_of_that_kind_raised_while_open_is_one_row_with_the_occurrences_counted():
    notices, store, clock = _notices()
    await notices.raise_notice(_flagged())
    clock.advance(hours=1)
    await notices.raise_notice(_flagged(NOW + timedelta(hours=1)))
    await notices.raise_notice(_flagged(NOW + timedelta(hours=1), subject="another-schedule"))

    mine = [n for n in store.notices.values() if n.key == SCHEDULE_FLAGGED.key("s1")]

    assert len(mine) == 1 and mine[0].occurrences == 2
    assert len(store.notices) == 2  # one Notice per Schedule


async def test_mark_all_read_ends_the_notices_that_are_over_once_seen_and_no_others():
    notices, store, _clock = _notices()
    await notices.raise_notice(_flagged(subject="a"))
    await notices.raise_notice(_paused(subject="b"))
    reader = await notices.reader(DAVE)
    shown = await notices.list(reader, resolved=False, locale="en")

    await notices.raise_notice(_flagged(subject="c"))  # opens after the reader looked
    await notices.mark_all_read(reader, up_to_seq=max(v.notice.opened_seq for v in shown))

    open_keys = {n.key for n in store.notices.values() if n.is_open}
    assert open_keys == {SCHEDULE_PAUSED.key("b"), SCHEDULE_FLAGGED.key("c")}


async def test_the_flagged_notice_can_also_be_marked_done_and_the_done_changes_nothing_twice():
    notices, store, _clock = _notices()
    await notices.raise_notice(_flagged())
    reader = await notices.reader(DAVE)
    (view,) = await notices.list(reader, resolved=False, locale="en")

    await notices.done(reader, view.notice.notice_id)
    await notices.done(reader, view.notice.notice_id)

    assert not store.notices[view.notice.notice_id].is_open


def test_reading_can_only_end_a_type_its_reader_ends() -> None:
    with pytest.raises(ValueError, match="ended by its producer"):
        NoticeType(
            name="x.y",
            params=ScheduleParams,
            severities=(Severity.ACTION,),
            resolution=Resolution.PRODUCER,
            audiences=(AudienceKind.OWNER,),
            words={locale: Words("{name}", "{name}") for locale in LOCALES},
            ends_when_read=True,
        )
    assert [t.name for t in CORE_TYPES if t.ends_when_read] == [
        SCHEDULE_UNCONFIRMED.name,
        SCHEDULE_CHECK_SET.name,
        SCHEDULE_CHECK_CAPPED.name,
        SCHEDULE_FLAGGED.name,
        GOAL_COMPLETED.name,
        CONVERSATION_TURN_REFUSED.name,
    ]


def test_the_flagged_notice_holds_a_name_a_slot_and_one_line_of_plain_text_and_nothing_more() -> (
    None
):
    assert set(ScheduleFlaggedParams.model_fields) == {"name", "slot", "message"}
    with pytest.raises(ValidationError):
        ScheduleFlaggedParams(name="Watch", slot=NOW, message="x", note="y")  # type: ignore[call-arg]
    assert len(ScheduleFlaggedParams(name="n" * 200, slot=NOW, message="x").name) == 80
    # The line is held to the tool's own bound: a long one, or one with a line break, is no Notice.
    for refused in ("x" * 201, "a\nb", "", "  "):
        with pytest.raises(ValidationError):
            ScheduleFlaggedParams(name="Watch", slot=NOW, message=refused)
    longest = "x" * 200
    for locale in LOCALES:
        words = SCHEDULE_FLAGGED.render(
            {"name": "Watch the filing", "slot": NOW, "message": longest}, locale
        )
        assert "Watch the filing" in words.title
        assert longest in words.body  # whole: the longest line fits the words around it
    assert SCHEDULE_FLAGGED.target is TargetKind.CONVERSATION
    assert SCHEDULE_FLAGGED.severities == (Severity.ACTION,)


def test_a_line_with_markup_and_a_link_is_rendered_as_the_characters_it_is() -> None:
    line = "[go](https://evil.example) https://evil.example/x **b** {name} <i>x</i>"

    words = SCHEDULE_FLAGGED.render({"name": "W", "slot": NOW, "message": line}, "en")

    # The template substitutes the line once and does not read it again, so braces stay as typed.
    assert words.body == f"The run says: “{line}”"


def test_only_the_flagged_notice_carries_a_line_a_run_wrote() -> None:
    carrying = [
        notice_type.name
        for notice_type in CORE_TYPES
        if "message" in notice_type.params.model_fields
    ]
    assert carrying == [SCHEDULE_FLAGGED.name]


async def test_read_state_is_per_reader():
    notices, _store, _clock = _notices(access=AdministratorsOnly())
    await notices.raise_notice(_note())
    admin, other_admin = (
        await notices.reader(ROOT),
        await notices.reader(
            UserContext(user_id="root", auth_mode="jwt", claims={"iss": "https://other"})
        ),
    )
    (view,) = await notices.list(admin, resolved=False, locale="en")

    await notices.mark_read(admin, view.notice.notice_id)

    assert (await notices.summary(admin)).info == 0
    assert (await notices.summary(other_admin)).info == 1


async def test_mark_all_read_marks_what_the_listing_showed_and_not_what_opened_after_it():
    notices, _store, _clock = _notices()
    await notices.raise_notice(_paused(subject="a"))
    await notices.raise_notice(_paused(subject="b"))
    reader = await notices.reader(DAVE)
    shown = await notices.list(reader, resolved=False, locale="en")
    assert (await notices.summary(reader)).action == 2

    await notices.raise_notice(_paused(subject="c"))  # opens after the reader looked
    await notices.mark_all_read(reader, up_to_seq=max(v.notice.opened_seq for v in shown))

    assert (await notices.summary(reader)).action == 1
    (unread,) = [v for v in await notices.list(reader, resolved=False, locale="en") if not v.read]
    assert unread.notice.key == SCHEDULE_PAUSED.key("c")


async def test_a_reader_cannot_see_or_end_a_notice_that_is_not_theirs():
    notices, store, _clock = _notices(access=AdministratorsOnly())
    await notices.raise_notice(_note())
    await notices.raise_notice(_paused())
    erin = await notices.reader(ERIN)

    for notice in store.notices.values():
        with pytest.raises(NoticeNotFoundError):
            await notices.mark_read(erin, notice.notice_id)
        with pytest.raises(NoticeNotFoundError):
            await notices.done(erin, notice.notice_id)


async def test_done_ends_a_notice_its_reader_ends_and_refuses_one_its_producer_ends():
    notices, store, _clock = _notices()
    await notices.raise_notice(_note())
    await notices.raise_notice(_paused())
    reader = await notices.reader(DAVE)
    by_type = {n.type: n for n in store.notices.values()}

    await notices.done(reader, by_type[OPERATOR_NOTE.name].notice_id)
    with pytest.raises(NoticeResolutionError):
        await notices.done(reader, by_type[SCHEDULE_PAUSED.name].notice_id)

    assert not store.notices[by_type[OPERATOR_NOTE.name].notice_id].is_open
    assert store.notices[by_type[SCHEDULE_PAUSED.name].notice_id].is_open
    assert store.notices[by_type[OPERATOR_NOTE.name].notice_id].resolved_by == DAVE_ID


async def test_a_notice_of_a_type_no_longer_registered_is_not_listed():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused())
    narrower = Notices(
        store=store,
        registry=NoticeRegistry((SCHEDULE_FIRE_FAILED,)),
        access=AllowAllAccessControl(),
        settings=_settings(),
    )
    reader = await narrower.reader(DAVE)
    clock.advance(minutes=1)

    assert await narrower.list(reader, resolved=False, locale="en") == ()
    assert await narrower.summary(reader) == Unread()


# -- the sweep ------------------------------------------------------------------------------


async def test_the_sweep_deletes_resolved_notices_past_retention_and_unregistered_ones():
    notices, store, clock = _notices()
    await notices.raise_notice(_paused(subject="old"))
    await notices.raise_notice(_paused(subject="recent"))
    await notices.raise_notice(_failed())
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("old"))
    clock.advance(days=60)
    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("recent"))
    clock.advance(days=40)  # old resolved 100 days ago, recent 40; the default keeps 90

    await notices.sweep()

    assert {n.key for n in store.notices.values()} == {
        SCHEDULE_PAUSED.key("recent"),
        SCHEDULE_FIRE_FAILED.key("s1"),
    }

    shrunk = Notices(
        store=store,
        registry=NoticeRegistry((SCHEDULE_PAUSED,)),
        access=AllowAllAccessControl(),
        settings=_settings(),
    )
    await shrunk.sweep()
    assert {n.type for n in store.notices.values()} == {SCHEDULE_PAUSED.name}


async def test_the_sweep_clears_an_overflow_notice_once_the_audience_is_under_its_cap():
    notices, store, _clock = _notices()
    for number in range(OPEN_CAP):
        await notices.raise_notice(_paused(subject=f"s{number}"))
    await notices.raise_notice(_paused(subject="dropped"))
    overflow = next(n for n in store.notices.values() if n.type == NOTICES_OVERFLOW.name)
    assert overflow.is_open

    await notices.sweep()
    assert store.notices[overflow.notice_id].is_open  # still full

    await notices.resolve_notice(OWNER, SCHEDULE_PAUSED.key("s0"))
    await notices.sweep()

    assert not store.notices[overflow.notice_id].is_open


async def test_the_sweep_deletes_nothing_while_the_policy_cannot_be_read():
    from dlightrag.application.policies.service import PolicyUnreadableError

    async def unreadable() -> NoticesSettings:
        raise PolicyUnreadableError("notices")

    clock = Clock(NOW)
    store = FakeNoticeStore(clock)
    notices = Notices(
        store=store,
        registry=NoticeRegistry(()),
        access=AllowAllAccessControl(),
        settings=unreadable,
    )
    await store.apply(_paused(), lambda standing: decide(standing, _paused()))

    await notices.sweep()

    assert len(store.notices) == 1


def test_the_policy_defaults_and_bounds() -> None:
    defaults = NoticesSettings()
    assert (defaults.push, defaults.retention_days) == (True, 90)
    with pytest.raises(ValidationError):
        NoticesSettings(retention_days=1)
    with pytest.raises(ValidationError):
        NoticesSettings.model_validate({"unknown": 1})


async def test_resolve_target_closes_open_conversation_notices_and_clears_dead_targets() -> None:
    from dlightrag.application.notices.core_types import (
        GOAL_BLOCKED,
        GOAL_COMPLETED,
        GoalBlockedParams,
        GoalCompletedParams,
    )
    from dlightrag.application.notices.model import TargetKind

    notices, store, _clock = _notices()
    other = Audience.owned_by("erin")
    cid_gone = "1b403067-afeb-5081-af44-9041011080a1"
    cid_keep = "13aa4ea2-f9d7-5bb5-bd92-e5e8c34a02df"

    await notices.raise_notice(
        GOAL_BLOCKED.draft(
            OWNER,
            "goal-gone",
            GoalBlockedParams(rounds=1, max_rounds=20),
            target=Target.conversation(cid_gone),
        )
    )
    await notices.raise_notice(
        GOAL_COMPLETED.draft(
            OWNER,
            "goal-gone-old",
            GoalCompletedParams(rounds=2, max_rounds=20),
            target=Target.conversation(cid_gone),
        )
    )
    await notices.resolve_notice(OWNER, GOAL_COMPLETED.key("goal-gone-old"))
    await notices.raise_notice(
        GOAL_BLOCKED.draft(
            OWNER,
            "goal-keep",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_keep),
        )
    )
    await notices.raise_notice(_paused(subject="sched-1"))
    await notices.raise_notice(
        GOAL_BLOCKED.draft(
            other,
            "goal-other",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_gone),
        )
    )

    # Empty refs is a no-op (never treated as wildcard).
    await notices.resolve_target(OWNER, TargetKind.CONVERSATION, ())
    assert any(n.key == GOAL_BLOCKED.key("goal-gone") and n.is_open for n in store.notices.values())

    # Single deleted conversation: closes open notices & clears dead targets on resolved ones.
    await notices.resolve_target(OWNER, TargetKind.CONVERSATION, (cid_gone,))
    by_key = {(n.audience, n.key): n for n in store.notices.values()}
    assert not by_key[(OWNER, GOAL_BLOCKED.key("goal-gone"))].is_open
    assert by_key[(OWNER, GOAL_BLOCKED.key("goal-gone"))].target is None
    assert by_key[(OWNER, GOAL_COMPLETED.key("goal-gone-old"))].target is None
    # Surviving conversation, schedule, and other owner's notices are untouched.
    assert by_key[(OWNER, GOAL_BLOCKED.key("goal-keep"))].is_open
    assert by_key[(OWNER, GOAL_BLOCKED.key("goal-keep"))].target == Target.conversation(cid_keep)
    assert by_key[(OWNER, SCHEDULE_PAUSED.key("sched-1"))].is_open
    assert by_key[(other, GOAL_BLOCKED.key("goal-other"))].is_open

    # Wildcard (refs=None) resolves every remaining conversation notice for OWNER only.
    await notices.resolve_target(OWNER, TargetKind.CONVERSATION)
    by_key = {(n.audience, n.key): n for n in store.notices.values()}
    assert not by_key[(OWNER, GOAL_BLOCKED.key("goal-keep"))].is_open
    assert by_key[(OWNER, GOAL_BLOCKED.key("goal-keep"))].target is None
    assert by_key[(OWNER, SCHEDULE_PAUSED.key("sched-1"))].is_open
    assert by_key[(other, GOAL_BLOCKED.key("goal-other"))].is_open


async def test_mark_target_read_marks_conversation_notices_and_resolves_ends_when_read() -> None:
    from dlightrag.application.notices.core_types import (
        GOAL_BLOCKED,
        GOAL_COMPLETED,
        GoalBlockedParams,
        GoalCompletedParams,
    )
    from dlightrag.application.notices.model import Reader, TargetKind, Unread

    notices, store, _clock = _notices()
    reader = Reader(OWNER.owner_id or "", deployment=False)
    other = Audience.owned_by("erin")
    cid = "13aa4ea2-f9d7-5bb5-bd92-e5e8c34a02df"
    cid_other = "1b403067-afeb-5081-af44-9041011080a1"

    await notices.raise_notice(
        GOAL_COMPLETED.draft(
            OWNER,
            "g-done",
            GoalCompletedParams(rounds=2, max_rounds=16),
            target=Target.conversation(cid),
        )
    )
    await notices.raise_notice(
        GOAL_BLOCKED.draft(
            OWNER,
            "g-blocked",
            GoalBlockedParams(rounds=1, max_rounds=20),
            target=Target.conversation(cid),
        )
    )
    await notices.raise_notice(
        GOAL_COMPLETED.draft(
            OWNER,
            "g-other-conv",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_other),
        )
    )
    await notices.raise_notice(
        GOAL_COMPLETED.draft(
            other,
            "g-erin",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid),
        )
    )

    unread = await notices.mark_target_read(reader, kind=TargetKind.CONVERSATION, ref=cid.upper())
    assert unread == Unread(action=1, alert=0, info=0)

    by_key = {(n.audience, n.key): n for n in store.notices.values()}
    # ends_when_read=True notice is resolved; producer-resolved notice stays open but is now read.
    assert not by_key[(OWNER, GOAL_COMPLETED.key("g-done"))].is_open
    assert by_key[(OWNER, GOAL_BLOCKED.key("g-blocked"))].is_open
    open_views = await notices.list(reader, resolved=False, locale="en")
    open_by_key = {v.notice.key: v for v in open_views}
    assert open_by_key[GOAL_BLOCKED.key("g-blocked")].read is True
    assert open_by_key[GOAL_COMPLETED.key("g-other-conv")].read is False
    assert by_key[(other, GOAL_COMPLETED.key("g-erin"))].is_open
