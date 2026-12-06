# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A head's publication runs caller statements in its own transaction, under the shared lock."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.core._locks import MODEL_CONFIGURATION_LOCK_KEY
from dlightrag.adapters.postgres.revisioned_head import RevisionedHeadStore
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_REVISION_A = "sha256:" + "a" * 64
_REVISION_B = "sha256:" + "b" * 64
_REVISION_C = "sha256:" + "c" * 64


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    database = f"dlightrag_head_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=4
    )
    try:
        async with created.acquire() as conn:
            await conn.execute(
                """
                CREATE TABLE test_head (
                    singleton  BOOLEAN     PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                    revision   TEXT        NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_by TEXT        NOT NULL
                );
                CREATE TABLE test_revisions (revision TEXT PRIMARY KEY);
                """
            )
        yield created
    finally:
        await created.close()
        await drop_database(database)


def _store(pool: Any) -> RevisionedHeadStore:
    return RevisionedHeadStore(
        table="test_head", channel="test_head_changed", listener_name="Test head", pool=pool
    )


async def _revisions(pool: Any) -> set[str]:
    async with pool.acquire() as conn:
        return {row["revision"] for row in await conn.fetch("SELECT revision FROM test_revisions")}


async def test_statements_run_with_the_head_move_and_a_stale_publication_leaves_no_trace(
    pool: Any,
) -> None:
    store = _store(pool)
    await store.seed(revision=_REVISION_A)

    async def insert_revision(conn: Any) -> None:
        await conn.execute("INSERT INTO test_revisions VALUES ($1)", _REVISION_B)

    assert not await store.publish(
        expected_revision=_REVISION_C,
        revision=_REVISION_B,
        actor="stale",
        in_transaction=insert_revision,
    )
    assert await _revisions(pool) == set()

    assert await store.publish(
        expected_revision=_REVISION_A,
        revision=_REVISION_B,
        actor="writer",
        in_transaction=insert_revision,
    )
    head = await store.load()
    assert head is not None
    assert (head.revision, head.payload_json) == (_REVISION_B, None)
    assert await _revisions(pool) == {_REVISION_B}


async def test_publication_waits_for_the_model_configuration_lock(pool: Any) -> None:
    store = _store(pool)
    await store.seed(revision=_REVISION_A)

    async with pool.acquire() as holder:
        async with holder.transaction():
            await holder.execute("SELECT pg_advisory_xact_lock($1)", MODEL_CONFIGURATION_LOCK_KEY)
            publishing = asyncio.create_task(
                store.publish(expected_revision=_REVISION_A, revision=_REVISION_B, actor="writer")
            )
            done, _ = await asyncio.wait({publishing}, timeout=0.5)
            assert not done
        assert await asyncio.wait_for(publishing, timeout=5)


async def test_a_publication_that_expects_no_head_creates_it_and_loses_to_one_that_exists(
    pool: Any,
) -> None:
    store = _store(pool)
    assert await store.load() is None

    assert await store.publish(expected_revision=None, revision=_REVISION_A, actor="first")
    assert not await store.publish(expected_revision=None, revision=_REVISION_B, actor="second")

    head = await store.load()
    assert head is not None and head.revision == _REVISION_A
