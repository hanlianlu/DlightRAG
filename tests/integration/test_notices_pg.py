# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Integration tests for Notices on PostgreSQL (ADR 0042).

What only a database can keep: that replicas raising the same key at once leave one open Notice
with every occurrence counted, that the open-key index holds even for the deployment's Notices
(which have no owner), that the 24-hour reopen window is read from the store's clock, and that the
sweep, the receipts and erasure agree with the service's rules. Every test runs in a throwaway
database; skipped if PostgreSQL is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.notices import _LOCK, PGNoticeStore, _lock_name
from dlightrag.adapters.postgres.owner_data import _delete_owner_rows, owner_planes
from dlightrag.application.access.control import AllowAllAccessControl
from dlightrag.application.notices.core_types import (
    NOTICES_OVERFLOW,
    OPERATOR_NOTE,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_FLAGGED,
    SCHEDULE_PAUSED,
    OperatorNoteParams,
    ScheduleFireParams,
    ScheduleFlaggedParams,
    ScheduleParams,
    core_registry,
)
from dlightrag.application.notices.errors import NoticesSchemaError
from dlightrag.application.notices.model import (
    DEPLOYMENT,
    Audience,
    NoticeDraft,
    Reader,
    Severity,
    Target,
)
from dlightrag.application.notices.service import OPEN_CAP, Notices
from dlightrag.application.notices.settings import NoticesSettings
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

DAVE = Audience.owned_by("dave")
ERIN = Audience.owned_by("erin")


@pytest.fixture
async def db_name() -> AsyncIterator[str]:
    await skip_without_postgres()
    name = f"dlightrag_notices_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    try:
        yield name
    finally:
        await drop_database(name)


@pytest.fixture
async def pool(db_name: str) -> AsyncIterator[Any]:
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": db_name}, min_size=1, max_size=12
    )
    try:
        yield created
    finally:
        await created.close()


@pytest.fixture
async def store(pool: Any) -> PGNoticeStore:
    kept = PGNoticeStore(pool=pool)
    await kept.initialize(validate_only=False)
    return kept


def _service(store: PGNoticeStore, **settings: Any) -> Notices:
    async def read() -> NoticesSettings:
        return NoticesSettings(**settings)

    return Notices(
        store=store,
        registry=core_registry(),
        access=AllowAllAccessControl(),
        settings=read,
    )


def _reading(*drafts: NoticeDraft) -> Callable[[], Awaitable[Sequence[NoticeDraft]]]:
    async def read() -> Sequence[NoticeDraft]:
        return drafts

    return read


def _paused(subject: str = "s1", *, owner: Audience = DAVE, name: str = "Weekly review"):
    return SCHEDULE_PAUSED.draft(
        owner, subject, ScheduleParams(name=name), target=Target.schedule(subject)
    )


def _failed(severity: Severity = Severity.INFO, *, kind: str = "boom"):
    return SCHEDULE_FIRE_FAILED.draft(
        DAVE,
        "s1",
        ScheduleFireParams(
            name="Weekly review", error_kind=kind, slot=datetime(2026, 12, 7, 11, tzinfo=UTC)
        ),
        severity=severity,
        target=Target.schedule("s1"),
    )


def _note(subject: str = "a", severity: Severity = Severity.INFO):
    return OPERATOR_NOTE.draft(
        DEPLOYMENT, subject, OperatorNoteParams(title="Maintenance"), severity=severity
    )


async def _rows(pool: Any, where: str = "TRUE") -> list[Any]:
    async with pool.acquire() as conn:
        return await conn.fetch(
            f"SELECT * FROM dlightrag_notices WHERE {where} ORDER BY opened_seq"
        )


# -- the schema -----------------------------------------------------------------------------


async def test_a_writer_makes_the_schema_and_a_reader_verifies_it(pool: Any) -> None:
    writer = PGNoticeStore(pool=pool)
    reader = PGNoticeStore(pool=pool)

    with pytest.raises(NoticesSchemaError):
        await reader.initialize(validate_only=True)
    await writer.initialize(validate_only=False)
    await writer.initialize(validate_only=False)
    await reader.initialize(validate_only=True)

    async with pool.acquire() as conn:
        ledger = await conn.fetchval(
            "SELECT count(*) FROM dlightrag_schema_migrations WHERE scope = 'notices'"
        )
    assert ledger == 1


async def test_a_reader_refuses_a_database_that_lost_the_open_key_index(
    pool: Any, store: PGNoticeStore
) -> None:
    async with pool.acquire() as conn:
        await conn.execute("DROP INDEX idx_dlightrag_notices_open_key")

    with pytest.raises(NoticesSchemaError):
        await PGNoticeStore(pool=pool).initialize(validate_only=True)


async def test_the_open_key_index_refuses_a_second_open_notice_even_with_no_owner(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_note("one"))
    await service.raise_notice(_paused())

    async with pool.acquire() as conn:
        for audience, owner, key in (
            ("deployment", None, OPERATOR_NOTE.key("one")),
            ("owner", "dave", SCHEDULE_PAUSED.key("s1")),
        ):
            with pytest.raises(asyncpg.UniqueViolationError):
                await conn.execute(
                    """
                    INSERT INTO dlightrag_notices
                        (notice_id, audience, owner_id, type, key, severity, params, opened_seq,
                         opened_at, first_raised_at, last_raised_at)
                    VALUES ($1, $2, $3, 'x.y', $4, 'info', '{}'::jsonb,
                            nextval('dlightrag_notices_opened_seq'), now(), now(), now())
                    """,
                    uuid.uuid4(),
                    audience,
                    owner,
                    key,
                )


# -- raising --------------------------------------------------------------------------------


async def test_replicas_raising_the_same_key_at_once_leave_one_open_notice_with_every_occurrence(
    pool: Any, store: PGNoticeStore
) -> None:
    replicas = [_service(PGNoticeStore(pool=pool)) for _ in range(12)]

    await asyncio.gather(
        *(
            replica.raise_notice(_failed(kind=f"kind-{number}"))
            for number, replica in enumerate(replicas)
        ),
        *(replica.raise_notice(_note("shared")) for replica in replicas),
    )

    owner_rows = await _rows(pool, "audience = 'owner'")
    deployment_rows = await _rows(pool, "audience = 'deployment'")
    assert [row["occurrences"] for row in owner_rows] == [12]
    assert [row["occurrences"] for row in deployment_rows] == [12]
    assert all(row["resolved_at"] is None for row in owner_rows + deployment_rows)


async def test_an_occurrence_replaces_what_the_notice_says_and_does_not_open_it_again(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_failed(kind="first"))
    (first,) = await _rows(pool)

    await service.raise_notice(_failed(kind="second"))
    (second,) = await _rows(pool)

    assert json.loads(second["params"])["error_kind"] == "second"
    assert second["occurrences"] == 2
    assert (second["opened_seq"], second["opened_at"]) == (first["opened_seq"], first["opened_at"])
    assert second["last_raised_at"] > first["last_raised_at"]


async def test_a_raise_at_a_higher_severity_opens_the_notice_again(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_failed(Severity.INFO))
    (first,) = await _rows(pool)

    await service.raise_notice(_failed(Severity.ACTION))
    (escalated,) = await _rows(pool)

    assert escalated["severity"] == "action"
    assert escalated["opened_seq"] > first["opened_seq"]
    assert escalated["opened_at"] > first["opened_at"]


async def test_a_reconciliation_restates_a_notice_without_counting_another_occurrence(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused(name="old name"))

    await service.reconcile(SCHEDULE_PAUSED.name, _reading(_paused(name="new name")))

    (row,) = await _rows(pool)
    assert row["occurrences"] == 1
    assert json.loads(row["params"]) == {"name": "new name"}


# -- resolving and reopening ----------------------------------------------------------------


async def test_a_raise_within_a_day_of_a_resolution_reopens_that_row_and_after_a_day_makes_one(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused())
    (first,) = await _rows(pool)
    await service.resolve_notice(DAVE, SCHEDULE_PAUSED.key("s1"))
    assert (await _rows(pool))[0]["resolved_at"] is not None

    await service.raise_notice(_paused())
    (reopened,) = await _rows(pool)
    assert reopened["notice_id"] == first["notice_id"]
    assert reopened["resolved_at"] is None
    assert reopened["opened_seq"] > first["opened_seq"]

    await service.resolve_notice(DAVE, SCHEDULE_PAUSED.key("s1"))
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_notices SET resolved_at = resolved_at - interval '25 hours'"
        )
    await service.raise_notice(_paused())

    rows = await _rows(pool)
    assert len(rows) == 2
    assert [row["resolved_at"] is None for row in rows] == [False, True]


async def test_reconciling_resolves_only_what_no_longer_holds_and_spares_a_late_raise(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused("gone"))
    await service.raise_notice(_paused("stays"))
    await service.raise_notice(_paused("erins", owner=ERIN))
    started = await store.clock()

    # Raised after the reconciler read the world, so the reconciler must not undo it.
    await service.raise_notice(_paused("late"))
    resolved = await store.resolve_absent(
        SCHEDULE_PAUSED.name, {(DAVE, SCHEDULE_PAUSED.key("stays"))}, raised_before=started
    )

    by_key = {row["key"]: row for row in await _rows(pool)}
    # "gone" and Erin's are not in the kept set, and were raised before: both are over. A
    # reconciliation is of a type across every audience, so each producer states them all.
    assert resolved == 2
    assert by_key[SCHEDULE_PAUSED.key("gone")]["resolved_at"] is not None
    assert by_key[SCHEDULE_PAUSED.key("erins")]["resolved_at"] is not None
    assert by_key[SCHEDULE_PAUSED.key("stays")]["resolved_at"] is None
    assert by_key[SCHEDULE_PAUSED.key("late")]["resolved_at"] is None


async def test_a_raise_that_commits_after_the_state_was_read_survives_the_reconciliation(
    pool: Any, store: PGNoticeStore
) -> None:
    """The reviewer's scenario on the real stamps: nothing is paused when the state is read, a
    Fire pauses a Schedule and its raise commits, and then the reconciliation closes the rest."""
    service = _service(store)

    async def read() -> Sequence[NoticeDraft]:
        paused: list[NoticeDraft] = []
        await service.raise_notice(_paused("late"))
        return paused

    await service.reconcile(SCHEDULE_PAUSED.name, read)

    (row,) = await _rows(pool)
    assert row["resolved_at"] is None


async def test_a_key_resolved_after_the_state_was_read_is_not_opened_again_by_the_reading(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused("s1"))

    async def read() -> Sequence[NoticeDraft]:
        paused = [_paused("s1")]
        await service.resolve_notice(DAVE, SCHEDULE_PAUSED.key("s1"))
        return paused

    await service.reconcile(SCHEDULE_PAUSED.name, read)

    (row,) = await _rows(pool)
    assert row["resolved_at"] is not None
    assert row["occurrences"] == 1


async def test_a_resolution_waits_for_a_raise_in_flight_on_its_key(
    pool: Any, store: PGNoticeStore
) -> None:
    """A raise and a resolution of one key take effect in the order their stamps give, because
    both hold the key's lock: a resolution that began while a raise was open waits for it."""
    service = _service(store)
    await service.raise_notice(_paused("s1"))
    key = SCHEDULE_PAUSED.key("s1")

    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(_LOCK, _lock_name(DAVE, key))
        resolving = asyncio.create_task(store.resolve(DAVE, key))
        await asyncio.sleep(0.3)
        assert not resolving.done(), "it took the key while a raise held it"
    assert await resolving

    (row,) = await _rows(pool)
    assert row["resolved_at"] is not None


async def test_a_reconciliation_waits_for_a_raise_in_flight_and_spares_it(
    pool: Any, store: PGNoticeStore
) -> None:
    """A raise whose transaction straddles the fence is not lost: it has stamped after the fence
    and not committed, and the reconciliation, finding the key held, waits and then reads that
    stamp."""
    service = _service(store)
    await service.raise_notice(_paused("s1"))
    key = SCHEDULE_PAUSED.key("s1")
    fence = await store.clock()

    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(_LOCK, _lock_name(DAVE, key))
        await conn.execute(
            "UPDATE dlightrag_notices SET last_raised_at = clock_timestamp() WHERE key = $1", key
        )
        closing = asyncio.create_task(
            store.resolve_absent(SCHEDULE_PAUSED.name, set(), raised_before=fence)
        )
        await asyncio.sleep(0.3)
        assert not closing.done(), "it closed the key while a raise held it"
    assert await closing == 0

    (row,) = await _rows(pool)
    assert row["resolved_at"] is None


# -- the cap --------------------------------------------------------------------------------


async def test_an_audience_at_its_cap_keeps_nothing_more_and_holds_one_overflow_notice(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    for number in range(OPEN_CAP):
        await service.raise_notice(_paused(f"s{number}"))

    await service.raise_notice(_paused("one-more"))
    await service.raise_notice(_paused("and-another"))
    await service.raise_notice(_paused("erins", owner=ERIN))

    assert len(await _rows(pool, "owner_id = 'dave' AND type <> 'notices.overflow'")) == OPEN_CAP
    (overflow,) = await _rows(pool, "type = 'notices.overflow'")
    assert (overflow["owner_id"], overflow["severity"], overflow["occurrences"]) == (
        "dave",
        "alert",
        2,
    )
    assert len(await _rows(pool, "owner_id = 'erin'")) == 1
    assert overflow["key"] == NOTICES_OVERFLOW.key("cap")


# -- readers --------------------------------------------------------------------------------


async def test_a_reader_sees_their_own_notices_and_the_deployments_only_with_the_action(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused("daves"))
    await service.raise_notice(_paused("erins", owner=ERIN))
    await service.raise_notice(_note())
    types = core_registry().names

    async def keys(reader: Reader) -> list[str]:
        return [
            item.notice.key
            for item in await store.list(
                reader, types=types, resolved=False, limit=50, before_seq=None
            )
        ]

    assert await keys(Reader("dave", deployment=False)) == [SCHEDULE_PAUSED.key("daves")]
    assert await keys(Reader("dave", deployment=True)) == [
        OPERATOR_NOTE.key("a"),
        SCHEDULE_PAUSED.key("daves"),
    ]
    assert await keys(Reader("erin", deployment=False)) == [SCHEDULE_PAUSED.key("erins")]
    assert await keys(Reader("nobody", deployment=True)) == [OPERATOR_NOTE.key("a")]


async def test_a_notice_is_read_until_it_opens_again_and_read_state_is_per_reader(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_failed(Severity.INFO))
    (row,) = await _rows(pool)
    dave, admin = Reader("dave", deployment=False), Reader("admin", deployment=True)
    types = core_registry().names

    await store.mark_read(dave, str(row["notice_id"]))
    await service.raise_notice(_failed(Severity.INFO, kind="again"))
    after_occurrence = await store.unread(dave, types=types)
    await service.raise_notice(_failed(Severity.ACTION))
    after_opening = await store.unread(dave, types=types)
    await service.raise_notice(_note())

    assert (after_occurrence.info, after_occurrence.action) == (0, 0)
    assert (after_opening.info, after_opening.action) == (0, 1)
    assert (await store.unread(admin, types=types)).info == 1
    assert (await store.unread(dave, types=types)).info == 0

    shown = await store.list(dave, types=types, resolved=False, limit=50, before_seq=None)
    await service.raise_notice(_paused("after-the-listing"))
    await store.mark_all_read(
        dave, types=types, up_to_seq=max(item.notice.opened_seq for item in shown)
    )
    assert (await store.unread(dave, types=types)).action == 1, (
        "a Notice opened after the listing is still unread"
    )
    await store.mark_all_read(dave, types=types, up_to_seq=2**62)
    assert (await store.unread(dave, types=types)).action == 0


async def test_a_notice_that_is_over_once_seen_ends_with_its_reading_and_opens_again_on_the_next_raise(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    dave = Reader("dave", deployment=False)
    types = core_registry().names

    def flagged(slot_hour: int):
        return SCHEDULE_FLAGGED.draft(
            DAVE,
            "s1",
            ScheduleFlaggedParams(
                name="Watch",
                slot=datetime(2026, 12, 7, slot_hour, tzinfo=UTC),
                message=f"News at {slot_hour}.",
            ),
            target=Target.conversation("c1"),
        )

    await service.raise_notice(flagged(11))
    await service.raise_notice(flagged(12))  # an occurrence: one row, counted, nobody told twice
    (row,) = await _rows(pool)
    assert row["occurrences"] == 2 and row["resolved_at"] is None
    assert (await store.unread(dave, types=types)).action == 1

    await service.mark_read(dave, str(row["notice_id"]))  # the owner opened it

    (ended,) = await _rows(pool)
    assert ended["resolved_at"] is not None and ended["resolved_by"] == "dave"
    assert (await store.unread(dave, types=types)).action == 0
    await service.raise_notice(flagged(13))  # the next Fire that flags: the same row, news again
    (again,) = await _rows(pool)
    assert again["notice_id"] == row["notice_id"]
    assert again["resolved_at"] is None and again["opened_seq"] > row["opened_seq"]
    assert (await store.unread(dave, types=types)).action == 1
    assert json.loads(again["params"])["slot"].startswith("2026-12-07T13:00")

    await service.mark_all_read(dave, up_to_seq=2**62)  # "Mark all read" ends it the same way

    (last,) = await _rows(pool)
    assert last["resolved_at"] is not None


async def test_done_resolves_one_open_notice_once_and_records_who(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_note())
    (row,) = await _rows(pool)
    admin = Reader("admin", deployment=True)

    assert await store.resolve_by(str(row["notice_id"]), admin)
    assert not await store.resolve_by(str(row["notice_id"]), admin)

    (done,) = await _rows(pool)
    assert (done["resolved_by"], done["resolved_at"] is not None) == ("admin", True)


async def test_the_listing_pages_newest_opening_first(pool: Any, store: PGNoticeStore) -> None:
    service = _service(store)
    for number in range(5):
        await service.raise_notice(_paused(f"s{number}"))
    dave = Reader("dave", deployment=False)
    types = core_registry().names

    first = await store.list(dave, types=types, resolved=False, limit=2, before_seq=None)
    second = await store.list(
        dave, types=types, resolved=False, limit=2, before_seq=first[-1].notice.opened_seq
    )

    assert [item.notice.key for item in (*first, *second)] == [
        SCHEDULE_PAUSED.key(f"s{number}") for number in (4, 3, 2, 1)
    ]


async def test_a_stored_target_that_no_longer_validates_lists_without_one_and_fails_nothing(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused("section-gone"))
    await service.raise_notice(_paused("kind-unknown"))
    await service.raise_notice(_paused("fine"))
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_notices SET target = $2::jsonb WHERE key = $1",
            SCHEDULE_PAUSED.key("section-gone"),
            json.dumps({"kind": "settings", "ref": "a-section-a-release-removed"}),
        )
        await conn.execute(
            "UPDATE dlightrag_notices SET target = $2::jsonb WHERE key = $1",
            SCHEDULE_PAUSED.key("kind-unknown"),
            json.dumps({"kind": "inbox", "ref": "x"}),
        )
    dave = Reader("dave", deployment=False)

    listed = await store.list(
        dave, types=core_registry().names, resolved=False, limit=50, before_seq=None
    )

    assert {item.notice.key: item.notice.target for item in listed} == {
        SCHEDULE_PAUSED.key("section-gone"): None,
        SCHEDULE_PAUSED.key("kind-unknown"): None,
        SCHEDULE_PAUSED.key("fine"): Target.schedule("fine"),
    }


# -- the sweep and erasure ------------------------------------------------------------------


async def test_the_sweep_deletes_the_resolved_past_retention_the_unknown_and_their_receipts(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store, retention_days=30)
    for subject in ("old", "recent", "open"):
        await service.raise_notice(_paused(subject))
    await service.raise_notice(_failed())
    for subject in ("old", "recent"):
        await service.resolve_notice(DAVE, SCHEDULE_PAUSED.key(subject))
    dave = Reader("dave", deployment=False)
    for row in await _rows(pool):
        await store.mark_read(dave, str(row["notice_id"]))
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_notices SET resolved_at = now() - interval '31 days' WHERE key = $1",
            SCHEDULE_PAUSED.key("old"),
        )
        await conn.execute(
            "UPDATE dlightrag_notices SET resolved_at = now() - interval '29 days' WHERE key = $1",
            SCHEDULE_PAUSED.key("recent"),
        )
        await conn.execute(
            "UPDATE dlightrag_notices SET type = 'retired.type' WHERE type = $1",
            SCHEDULE_FIRE_FAILED.name,
        )

    await service.sweep()

    assert {row["key"] for row in await _rows(pool)} == {
        SCHEDULE_PAUSED.key("recent"),
        SCHEDULE_PAUSED.key("open"),
    }
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM dlightrag_notice_reads") == 2


async def test_the_sweep_resolves_an_overflow_notice_once_the_audience_is_under_its_cap(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    for number in range(OPEN_CAP):
        await service.raise_notice(_paused(f"s{number}"))
    await service.raise_notice(_paused("dropped"))
    await service.sweep()
    (overflow,) = await _rows(pool, "type = 'notices.overflow'")
    assert overflow["resolved_at"] is None

    await service.resolve_notice(DAVE, SCHEDULE_PAUSED.key("s0"))
    await service.sweep()

    (overflow,) = await _rows(pool, "type = 'notices.overflow'")
    assert overflow["resolved_at"] is not None


async def test_an_owners_erasure_covers_their_notices_and_their_receipts_on_the_deployments(
    pool: Any, store: PGNoticeStore
) -> None:
    service = _service(store)
    await service.raise_notice(_paused("daves"))
    await service.raise_notice(_paused("erins", owner=ERIN))
    for subject in ("a", "by-dave", "by-erin"):
        await service.raise_notice(_note(subject))
    types = core_registry().names
    ids = {row["key"]: str(row["notice_id"]) for row in await _rows(pool)}
    # Two of the deployment's notes were marked Done, by the person erased and by another.
    assert await store.resolve_by(ids[OPERATOR_NOTE.key("by-dave")], Reader("dave", True))
    assert await store.resolve_by(ids[OPERATOR_NOTE.key("by-erin")], Reader("erin", True))
    for notice_id in ids.values():
        await store.mark_read(Reader("dave", deployment=True), notice_id)
        await store.mark_read(Reader("erin", deployment=False), notice_id)
    async with pool.acquire() as conn:
        planes = {plane.table: plane.column for plane in await owner_planes(conn)}
    assert planes["dlightrag_notices"] == "owner_id"
    assert planes["dlightrag_notice_reads"] == "reader_owner_id"

    async with pool.acquire() as conn:
        await _delete_owner_rows(conn, owner_id="dave")

    remaining = {row["key"]: row for row in await _rows(pool)}
    assert set(remaining) == {
        SCHEDULE_PAUSED.key("erins"),
        OPERATOR_NOTE.key("a"),
        OPERATOR_NOTE.key("by-dave"),
        OPERATOR_NOTE.key("by-erin"),
    }
    # The deployment's note stays resolved, and no longer says by whom; another's still does.
    done_by_dave = remaining[OPERATOR_NOTE.key("by-dave")]
    assert (done_by_dave["resolved_at"] is not None, done_by_dave["resolved_by"]) == (True, None)
    assert remaining[OPERATOR_NOTE.key("by-erin")]["resolved_by"] == "erin"
    async with pool.acquire() as conn:
        receipts = await conn.fetch("SELECT reader_owner_id FROM dlightrag_notice_reads")
    assert sorted(row["reader_owner_id"] for row in receipts) == ["erin"] * 4
    assert (await store.unread(Reader("erin", deployment=False), types=types)).action == 0


async def test_push_subscription_store_claims_due_subscriptions(
    pool: Any, store: PGNoticeStore
) -> None:
    from dlightrag.adapters.postgres.notices_push import PGPushSubscriptionStore
    from dlightrag.application.access.principal import UserContext

    push_store = PGPushSubscriptionStore(pool=pool)

    sub_id = str(uuid.uuid7())
    await push_store.upsert(
        subscription_id=sub_id,
        owner_id="dave",
        endpoint_hash="hash-dave-1",
        key_id="kid-1",
        envelope="sealed-payload",
        principal=UserContext(user_id="dave", auth_mode="disabled"),
        locale="en",
        origin="https://example.test",
    )
    service = _service(store)
    await service.raise_notice(_paused("due-push"))

    claimed = await push_store.claim_due(limit=10, lease_seconds=60)
    assert [sub.subscription_id for sub in claimed.subscriptions] == [sub_id]
    assert claimed.max_seq >= 1


async def test_a_push_endpoint_leaves_its_former_owner_when_another_registers_it(
    pool: Any, store: PGNoticeStore
) -> None:
    from dlightrag.adapters.postgres.notices_push import PGPushSubscriptionStore
    from dlightrag.application.access.principal import UserContext

    push_store = PGPushSubscriptionStore(pool=pool)

    async def register(owner_id: str, endpoint_hash: str) -> str:
        return await push_store.upsert(
            subscription_id=str(uuid.uuid7()),
            owner_id=owner_id,
            endpoint_hash=endpoint_hash,
            key_id="kid-1",
            envelope="sealed-payload",
            principal=UserContext(user_id=owner_id, auth_mode="disabled"),
            locale="en",
            origin="https://example.test",
        )

    await register("dave", "browser-1")
    daves_other = await register("dave", "browser-2")
    erins = await register("erin", "browser-1")

    assert await push_store.find_subscription_id(owner_id="dave", endpoint_hash="browser-1") is None
    assert (
        await push_store.find_subscription_id(owner_id="erin", endpoint_hash="browser-1") == erins
    )
    # Another browser of the former owner is still theirs.
    assert (
        await push_store.find_subscription_id(owner_id="dave", endpoint_hash="browser-2")
        == daves_other
    )


async def test_pg_resolve_target_closes_open_conversation_notices_and_clears_dead_targets(
    pool: Any, store: PGNoticeStore
) -> None:
    from dlightrag.application.notices.core_types import (
        GOAL_BLOCKED,
        GOAL_COMPLETED,
        GoalBlockedParams,
        GoalCompletedParams,
    )
    from dlightrag.application.notices.model import TargetKind

    service = _service(store)
    cid_deleted = str(uuid.uuid7())
    cid_other = str(uuid.uuid7())

    await service.raise_notice(
        GOAL_BLOCKED.draft(
            DAVE,
            "g-deleted",
            GoalBlockedParams(rounds=1, max_rounds=20),
            target=Target.conversation(cid_deleted),
        )
    )
    await service.raise_notice(
        GOAL_COMPLETED.draft(
            DAVE,
            "g-deleted-old",
            GoalCompletedParams(rounds=3, max_rounds=20),
            target=Target.conversation(cid_deleted),
        )
    )
    await service.resolve_notice(DAVE, GOAL_COMPLETED.key("g-deleted-old"))
    await service.raise_notice(
        GOAL_BLOCKED.draft(
            DAVE,
            "g-keep",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_other),
        )
    )
    await service.raise_notice(_paused("s-keep"))
    await service.raise_notice(_note("deployment-note"))
    await service.raise_notice(
        GOAL_BLOCKED.draft(
            ERIN,
            "g-erin",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_deleted),
        )
    )

    assert await store.resolve_target(DAVE, TargetKind.CONVERSATION, ()) == 0
    assert await store.resolve_target(DAVE, TargetKind.CONVERSATION, (cid_deleted,)) == 1

    rows = {(row["owner_id"], row["key"]): row for row in await _rows(pool)}
    assert rows[("dave", GOAL_BLOCKED.key("g-deleted"))]["resolved_at"] is not None
    assert rows[("dave", GOAL_BLOCKED.key("g-deleted"))]["target"] is None
    assert rows[("dave", GOAL_COMPLETED.key("g-deleted-old"))]["target"] is None
    assert rows[("dave", GOAL_BLOCKED.key("g-keep"))]["resolved_at"] is None
    assert rows[("dave", SCHEDULE_PAUSED.key("s-keep"))]["resolved_at"] is None
    assert rows[(None, OPERATOR_NOTE.key("deployment-note"))]["resolved_at"] is None
    assert rows[("erin", GOAL_BLOCKED.key("g-erin"))]["resolved_at"] is None

    assert await store.resolve_target(DAVE, TargetKind.CONVERSATION) == 1
    rows = {(row["owner_id"], row["key"]): row for row in await _rows(pool)}
    assert rows[("dave", GOAL_BLOCKED.key("g-keep"))]["resolved_at"] is not None
    assert rows[("dave", GOAL_BLOCKED.key("g-keep"))]["target"] is None
    assert rows[("dave", SCHEDULE_PAUSED.key("s-keep"))]["resolved_at"] is None
    assert rows[(None, OPERATOR_NOTE.key("deployment-note"))]["resolved_at"] is None
    assert rows[("erin", GOAL_BLOCKED.key("g-erin"))]["resolved_at"] is None


async def test_pg_mark_target_read_marks_receipts_and_resolves_ends_when_read(
    pool: Any, store: PGNoticeStore
) -> None:
    from dlightrag.application.notices.core_types import (
        GOAL_BLOCKED,
        GOAL_COMPLETED,
        GoalBlockedParams,
        GoalCompletedParams,
    )
    from dlightrag.application.notices.model import TargetKind, Unread

    service = _service(store)
    reader = Reader("dave", deployment=False)
    cid = str(uuid.uuid7())
    cid_other = str(uuid.uuid7())

    await service.raise_notice(
        GOAL_COMPLETED.draft(
            DAVE,
            "g-done-pg",
            GoalCompletedParams(rounds=2, max_rounds=10),
            target=Target.conversation(cid),
        )
    )
    await service.raise_notice(
        GOAL_BLOCKED.draft(
            DAVE,
            "g-blocked-pg",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid),
        )
    )
    await service.raise_notice(
        GOAL_COMPLETED.draft(
            DAVE,
            "g-other-pg",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_other),
        )
    )
    await service.raise_notice(
        GOAL_COMPLETED.draft(
            ERIN,
            "g-erin-pg",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid),
        )
    )

    unread = await service.mark_target_read(reader, kind=TargetKind.CONVERSATION, ref=cid.upper())
    assert unread == Unread(action=1, alert=0, info=0)

    rows = {(row["owner_id"], row["key"]): row for row in await _rows(pool)}
    assert rows[("dave", GOAL_COMPLETED.key("g-done-pg"))]["resolved_at"] is not None
    assert rows[("dave", GOAL_COMPLETED.key("g-done-pg"))]["resolved_by"] == "dave"
    assert rows[("dave", GOAL_BLOCKED.key("g-blocked-pg"))]["resolved_at"] is None
    assert rows[("dave", GOAL_COMPLETED.key("g-other-pg"))]["resolved_at"] is None
    assert rows[("erin", GOAL_COMPLETED.key("g-erin-pg"))]["resolved_at"] is None

    open_views = await service.list(reader, resolved=False, locale="en")
    by_key = {v.notice.key: v for v in open_views}
    assert by_key[GOAL_BLOCKED.key("g-blocked-pg")].read is True
    assert by_key[GOAL_COMPLETED.key("g-other-pg")].read is False
