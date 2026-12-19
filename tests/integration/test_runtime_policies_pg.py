# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Runtime Policies on PostgreSQL: what the store keeps, that every process reads what was last
written, and that a database made before the table gains it.

A policy is one row read by its key whenever a request needs it, so these tests hold the store to
what makes that correct across several API processes at once: no process remembers a document,
two writers never leave a mixture of two, and the table keeps only what is a document at all.

Every test runs in a throwaway database created and dropped per test; skipped without PostgreSQL.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime import _policies
from dlightrag.adapters.postgres.runtime.run_store import (
    PGRunStore,
)
from dlightrag.application.access.principal import UserContext
from dlightrag.application.policies.service import (
    ANSWER_FEEDBACK,
    UNWRITTEN,
    PolicyConflictError,
    RuntimePolicies,
)
from dlightrag.engine.runtime.errors import RunSchemaError
from tests.support.pg import (
    PG_CONN_KWARGS,
    drop_database,
    skip_without_postgres,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_TABLE = "dlightrag_runtime_policies"


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    database = f"dlightrag_policies_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=10
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(database)


@pytest.fixture
async def store(pool: Any) -> PGRunStore:
    created = PGRunStore(pool=pool)
    await created.initialize()
    return created


def _off_for(person: str) -> dict[str, Any]:
    return {"default": True, "rules": [{"claim": "email", "value": person, "then": False}]}


def _signed_in(email: str) -> UserContext:
    return UserContext(user_id=email, auth_mode="jwt", claims={"email": email})


async def _rows(pool: Any) -> int:
    async with pool.acquire() as conn:
        return int(await conn.fetchval(f"SELECT count(*) FROM {_TABLE}"))


async def test_a_policy_nobody_wrote_has_no_row_and_reads_as_its_code_default(
    store: PGRunStore, pool: Any
) -> None:
    state = await RuntimePolicies(store=store).read(ANSWER_FEEDBACK)

    assert await store.read_runtime_policy(ANSWER_FEEDBACK) is None
    assert await _rows(pool) == 0
    assert state.document.model_dump(mode="json") == {"default": True, "rules": []}
    assert (state.updated_at, state.updated_by) == (None, None)


async def test_a_write_replaces_the_document_whole_and_stamps_who_wrote_it_and_when(
    store: PGRunStore, pool: Any
) -> None:
    policies = RuntimePolicies(store=store)
    # A person whose identifier is not ASCII is kept and read back as it was written.
    first = await policies.write(ANSWER_FEEDBACK, _off_for("张伟@example.com"), "alice")

    second = await policies.write(ANSWER_FEEDBACK, {"default": False}, "bob")

    assert first.document.model_dump(mode="json") == _off_for("张伟@example.com")
    assert first.updated_at is not None and second.updated_at is not None
    assert (first.updated_by, second.updated_by) == ("alice", "bob")
    assert second.updated_at > first.updated_at
    stored = await store.read_runtime_policy(ANSWER_FEEDBACK)
    assert stored is not None
    assert stored.value == {"default": False, "rules": []}, "nothing of the first document stays"
    assert (stored.updated_by, stored.updated_at) == ("bob", second.updated_at)
    assert await _rows(pool) == 1


async def test_a_change_one_process_makes_is_read_by_another_at_its_next_request(
    store: PGRunStore, pool: Any
) -> None:
    """Nothing is cached, so two processes sharing the database never disagree for long."""
    writer = RuntimePolicies(store=store)
    reader = RuntimePolicies(store=PGRunStore(pool=pool))
    intern = _signed_in("intern@example.com")
    assert await reader.value_for(ANSWER_FEEDBACK, intern) is True

    await writer.write(ANSWER_FEEDBACK, _off_for("intern@example.com"), "admin")
    assert await reader.value_for(ANSWER_FEEDBACK, intern) is False

    await writer.write(ANSWER_FEEDBACK, {"default": True}, "admin")
    assert await reader.value_for(ANSWER_FEEDBACK, intern) is True


async def test_writers_at_once_leave_one_whole_document_and_none_of_them_fails(
    store: PGRunStore, pool: Any
) -> None:
    """Two administrators saving the same new policy at once both succeed; the later write wins."""
    documents = [_off_for(f"person-{number}@example.com") for number in range(8)]

    states = await asyncio.gather(
        *(
            RuntimePolicies(store=PGRunStore(pool=pool)).write(ANSWER_FEEDBACK, document, "admin")
            for document in documents
        )
    )

    assert len(states) == len(documents)
    stored = await store.read_runtime_policy(ANSWER_FEEDBACK)
    assert stored is not None and stored.value in documents, "one document as written, never a mix"
    assert await _rows(pool) == 1


async def test_the_table_keeps_only_documents_under_a_key_of_a_sensible_length(
    store: PGRunStore, pool: Any
) -> None:
    """The application decides what a policy holds; the table is the last word on its shape."""
    insert = f"INSERT INTO {_TABLE} (key, value, updated_by) VALUES ($1, $2::jsonb, 'admin')"
    cannot_be = [
        ("key_check", "", "{}"),
        ("key_check", "k" * 65, "{}"),
        ("value_check", ANSWER_FEEDBACK, "[]"),
        ("value_check", ANSWER_FEEDBACK, "true"),
        ("value_check", ANSWER_FEEDBACK, "null"),
    ]

    async with pool.acquire() as conn:
        for constraint, key, value in cannot_be:
            with pytest.raises(asyncpg.CheckViolationError, match=f"{_TABLE}_{constraint}"):
                await conn.execute(insert, key, value)
        await conn.execute(insert, "k" * 64, '{"default": true}')

    assert await _rows(pool) == 1


# ---------------------------------------------------------------------------
# What the administrator's page rests on: writes on the version read, and a history of every write
# ---------------------------------------------------------------------------

_CHANGES = "dlightrag_runtime_policy_changes"
_STANDING = "standing"


async def _changes(pool: Any, key: str = _STANDING) -> list[Any]:
    async with pool.acquire() as conn:
        return list(
            await conn.fetch(
                f"SELECT changed_by, previous::text AS previous, value::text AS value "
                f"FROM {_CHANGES} WHERE key = $1 ORDER BY change_id",
                key,
            )
        )


async def test_a_version_names_one_state_even_for_writes_in_the_same_instant(
    store: PGRunStore,
) -> None:
    policies = RuntimePolicies(store=store)

    versions = [
        (await policies.write(_STANDING, {"max_age_days": days}, "admin")).version
        for days in range(1, 41)
    ]

    assert len(set(versions)) == 40, "no two states of a policy share a version"
    assert versions == sorted(versions), "and a later state sorts after an earlier"


async def test_a_write_is_later_than_the_state_it_replaces_even_where_the_clock_went_back(
    store: PGRunStore, pool: Any
) -> None:
    """A version names one state: a write whose clock reads earlier than the row it replaces still gets a later one."""
    policies = RuntimePolicies(store=store)
    await policies.write(_STANDING, {"max_age_days": 7}, "admin")
    async with pool.acquire() as conn:
        await conn.execute(
            f"UPDATE {_TABLE} SET updated_at = clock_timestamp() + INTERVAL '1 day' WHERE key = $1",
            _STANDING,
        )
    ahead = await RuntimePolicies(store=store).read(_STANDING)

    written = await policies.write(_STANDING, {"max_age_days": 8}, "admin")

    assert ahead.updated_at is not None and written.updated_at is not None
    assert written.updated_at > ahead.updated_at
    assert written.version != ahead.version


async def test_of_writers_who_read_the_same_version_exactly_one_writes_a_policy_nobody_wrote(
    store: PGRunStore, pool: Any
) -> None:
    results = await asyncio.gather(
        *(
            RuntimePolicies(store=PGRunStore(pool=pool)).write(
                _STANDING, {"max_age_days": days}, f"admin-{days}", expected_version=UNWRITTEN
            )
            for days in range(1, 9)
        ),
        return_exceptions=True,
    )

    won = [result for result in results if not isinstance(result, BaseException)]
    refused = [result for result in results if isinstance(result, PolicyConflictError)]
    assert (len(won), len(refused)) == (1, 7), "the other seven are refused, none lost silently"
    stored = await store.read_runtime_policy(_STANDING)
    assert stored is not None and stored.updated_by == won[0].updated_by
    assert len(await _changes(pool)) == 1, "the refused wrote no history"


async def test_of_writers_who_read_the_same_version_exactly_one_replaces_a_policy_somebody_wrote(
    store: PGRunStore, pool: Any
) -> None:
    read = await RuntimePolicies(store=store).write(_STANDING, {"max_age_days": 30}, "admin")

    results = await asyncio.gather(
        *(
            RuntimePolicies(store=PGRunStore(pool=pool)).write(
                _STANDING, {"max_age_days": days}, f"admin-{days}", expected_version=read.version
            )
            for days in range(1, 9)
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(result, BaseException) for result in results) == 1
    assert sum(isinstance(result, PolicyConflictError) for result in results) == 7
    assert len(await _changes(pool)) == 2


async def test_a_refused_write_names_what_the_policy_holds_now(store: PGRunStore) -> None:
    policies = RuntimePolicies(store=store)
    read = await policies.write(_STANDING, {"max_age_days": 30}, "alice")
    await policies.write(_STANDING, {"max_age_days": 7}, "bob", expected_version=read.version)

    with pytest.raises(PolicyConflictError) as raised:
        await policies.write(
            _STANDING, {"max_age_days": 90}, "alice", expected_version=read.version
        )

    assert raised.value.current is not None
    assert (raised.value.current.updated_by, dict(raised.value.current.value)) == (
        "bob",
        {"max_age_days": 7},
    )
    assert "bob" in str(raised.value)


async def test_every_write_is_kept_in_its_history_with_the_document_it_replaced(
    store: PGRunStore, pool: Any
) -> None:
    policies = RuntimePolicies(store=store)
    await policies.write(_STANDING, {"max_age_days": 7}, "alice")
    await policies.write(_STANDING, {"max_age_days": 14}, "bob")

    newest_first = (await policies.changes(_STANDING)).changes

    assert [(c.changed_by, c.previous, c.value) for c in newest_first] == [
        ("bob", {"max_age_days": 7}, {"max_age_days": 14}),
        ("alice", {"max_age_days": 30}, {"max_age_days": 7}),  # the code default held before
    ]
    assert newest_first[0].changed_at > newest_first[1].changed_at
    stored = await store.read_runtime_policy(_STANDING)
    assert stored is not None and newest_first[0].changed_at == stored.updated_at
    assert [row["changed_by"] for row in await _changes(pool)] == ["alice", "bob"]


async def test_the_change_and_the_document_it_records_are_stored_together_or_not_at_all(
    store: PGRunStore, pool: Any
) -> None:
    """A write whose history cannot be kept leaves the policy as it was."""
    policies = RuntimePolicies(store=store)
    await policies.write(_STANDING, {"max_age_days": 7}, "alice")
    async with pool.acquire() as conn:
        await conn.execute(
            "CREATE FUNCTION refuse_change() RETURNS trigger LANGUAGE plpgsql AS "
            "$$ BEGIN RAISE EXCEPTION 'no history'; END $$"
        )
        await conn.execute(
            f"CREATE TRIGGER refuse BEFORE INSERT ON {_CHANGES} "
            "FOR EACH ROW EXECUTE FUNCTION refuse_change()"
        )

    with pytest.raises(asyncpg.PostgresError, match="no history"):
        await policies.write(_STANDING, {"max_age_days": 99}, "bob")

    stored = await store.read_runtime_policy(_STANDING)
    assert stored is not None
    assert (dict(stored.value), stored.updated_by) == ({"max_age_days": 7}, "alice")
    assert len(await _changes(pool)) == 1


async def test_a_policys_history_keeps_its_newest_changes_and_no_other_policys_are_touched(
    store: PGRunStore, pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_policies, "HISTORY_KEEP", 3)
    policies = RuntimePolicies(store=store)
    await policies.write(ANSWER_FEEDBACK, {"default": False}, "admin")

    for days in range(1, 7):
        await policies.write(_STANDING, {"max_age_days": days}, "admin")

    kept = await _changes(pool)
    assert [json.loads(row["value"])["max_age_days"] for row in kept] == [4, 5, 6]
    assert len(await _changes(pool, ANSWER_FEEDBACK)) == 1


async def test_a_change_older_than_a_year_goes_with_the_next_write(
    store: PGRunStore, pool: Any
) -> None:
    policies = RuntimePolicies(store=store)
    async with pool.acquire() as conn:
        await conn.executemany(
            f"INSERT INTO {_CHANGES} (key, changed_at, changed_by, previous, value) "
            "VALUES ($1, clock_timestamp() - make_interval(days => $2), $3, NULL, "
            "'{\"max_age_days\": 5}'::jsonb)",
            [(_STANDING, 366, "long-ago"), (_STANDING, 364, "last-year")],
        )

    await policies.write(_STANDING, {"max_age_days": 9}, "today")

    assert [row["changed_by"] for row in await _changes(pool)] == ["last-year", "today"]


async def test_the_history_answers_no_more_than_asked_for(store: PGRunStore) -> None:
    policies = RuntimePolicies(store=store)
    for days in range(1, 6):
        await policies.write(_STANDING, {"max_age_days": days}, "admin")

    newest = (await policies.changes(_STANDING, 2)).changes

    assert [(change.value or {})["max_age_days"] for change in newest] == [5, 4]


async def test_the_history_table_keeps_only_documents_under_a_key_of_a_sensible_length(
    store: PGRunStore, pool: Any
) -> None:
    insert = (
        f"INSERT INTO {_CHANGES} (key, changed_at, changed_by, previous, value) "
        "VALUES ($1, NOW(), 'admin', $2::jsonb, $3::jsonb)"
    )
    cannot_be = [
        ("key_check", "", None, "{}"),
        ("key_check", "k" * 65, None, "{}"),
        ("value_check", _STANDING, None, "[]"),
        ("previous_check", _STANDING, "[]", "{}"),
    ]

    async with pool.acquire() as conn:
        for constraint, key, previous, value in cannot_be:
            with pytest.raises(asyncpg.CheckViolationError, match=f"{_CHANGES}_{constraint}"):
                await conn.execute(insert, key, previous, value)
        await conn.execute(insert, "k" * 64, None, "{}")


async def test_a_reader_refuses_a_database_without_the_history_table(
    store: PGRunStore, pool: Any
) -> None:
    await PGRunStore(pool=pool).initialize(validate_only=True)
    async with pool.acquire() as conn:
        await conn.execute(f"DROP TABLE {_CHANGES}")

    with pytest.raises(RunSchemaError, match=_CHANGES):
        await PGRunStore(pool=pool).initialize(validate_only=True)


async def test_the_history_is_the_deployments_record_and_an_owners_export_and_erase_do_not_reach_it(
    store: PGRunStore, pool: Any
) -> None:
    """It names an administrator and the people a rule targets, and is bounded by its own retention: it is no
    owner's data, so owner discovery (by an `owner_id` column) never finds it."""
    from dlightrag.adapters.postgres.owner_data import owner_planes

    await RuntimePolicies(store=store).write(_STANDING, {"max_age_days": 7}, "admin")

    async with pool.acquire() as conn:
        planes = {plane.table for plane in await owner_planes(conn)}
        columns = {
            row["column_name"]
            for row in await conn.fetch(
                "SELECT column_name FROM information_schema.columns WHERE table_name = $1", _CHANGES
            )
        }

    assert _CHANGES not in planes
    assert "owner_id" not in columns


async def test_the_history_is_walked_by_cursor_and_a_write_between_pages_shifts_neither(
    store: PGRunStore,
) -> None:
    policies = RuntimePolicies(store=store)
    for days in range(1, 8):
        await policies.write(_STANDING, {"max_age_days": days}, "admin")

    first = await policies.changes(_STANDING, 3)
    await policies.write(_STANDING, {"max_age_days": 99}, "admin")
    second = await policies.changes(_STANDING, 3, first.next_before)
    third = await policies.changes(_STANDING, 3, second.next_before)

    seen = [
        (c.value or {})["max_age_days"] for page in (first, second, third) for c in page.changes
    ]
    assert seen == [7, 6, 5, 4, 3, 2, 1], (
        "every change once, newest first, though one landed meanwhile"
    )
    assert (first.next_before, second.next_before, third.next_before) == (
        first.changes[-1].change_id,
        second.changes[-1].change_id,
        None,
    )


async def test_a_history_that_fits_one_page_names_no_next(store: PGRunStore) -> None:
    policies = RuntimePolicies(store=store)
    await policies.write(_STANDING, {"max_age_days": 7}, "admin")

    page = await policies.changes(_STANDING, 1)

    assert len(page.changes) == 1 and page.next_before is None


async def test_a_policy_restored_to_its_default_holds_no_row_and_the_history_says_what_it_replaced(
    store: PGRunStore, pool: Any
) -> None:
    policies = RuntimePolicies(store=store)
    written = await policies.write(_STANDING, {"max_age_days": 7}, "admin")

    state = await policies.restore(_STANDING, "operator", expected_version=written.version)

    assert state.version == "0" and state.updated_at is None
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM dlightrag_runtime_policies") == 0
    # It follows the code: read again, it is the default, and the next write replaces that.
    assert (await policies.read(_STANDING)).document.model_dump() == {"max_age_days": 30}
    newest = (await policies.changes(_STANDING, 1)).changes[0]
    assert (newest.changed_by, newest.previous, newest.value) == (
        "operator",
        {"max_age_days": 7},
        None,
    )
    await policies.write(_STANDING, {"max_age_days": 9}, "admin")
    again = (await policies.changes(_STANDING, 1)).changes[0]
    assert again.previous == {"max_age_days": 30}, (
        "what it replaced was the code default it followed"
    )


async def test_a_restore_is_refused_on_a_version_written_since_and_one_of_nothing_is_not_kept(
    store: PGRunStore,
) -> None:
    policies = RuntimePolicies(store=store)
    first = await policies.write(_STANDING, {"max_age_days": 7}, "admin")
    await policies.write(_STANDING, {"max_age_days": 8}, "operator")

    with pytest.raises(PolicyConflictError):
        await policies.restore(_STANDING, "late", expected_version=first.version)
    assert (await policies.read(_STANDING)).document.model_dump() == {"max_age_days": 8}

    await policies.restore(_STANDING, "admin")
    await policies.restore(
        _STANDING, "admin"
    )  # nothing stored: nothing to restore, nothing recorded
    kept = (await policies.changes(_STANDING, 10)).changes
    assert [change.value for change in kept] == [None, {"max_age_days": 8}, {"max_age_days": 7}]
