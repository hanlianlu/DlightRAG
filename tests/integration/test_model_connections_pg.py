# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Connections in PostgreSQL: sealed secrets, compare-and-set changes, audit, and NOTIFY."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import asyncpg
import pytest
from pydantic import SecretStr

from dlightrag.adapters.postgres.core._channels import MODEL_CONNECTIONS_CHANNEL
from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
from dlightrag.adapters.postgres.model_connections import PGModelConnectionsStore
from dlightrag.application.key_ring_maintenance import KeyRingMaintenance
from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.checks import ConnectionChecker
from dlightrag.application.model_connections.models import (
    ConnectionAccess,
    ModelConnectionsSchemaError,
)
from dlightrag.application.model_connections.secret import (
    MODEL_CONNECTION_LABEL,
    ConnectionSecret,
    SealedSecret,
)
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.application.model_connections.uses import WebUse
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.endpoint_policy import EndpointPolicy
from tests.support.dns import public_dns
from tests.support.model_connections import fake_providers, ring, until
from tests.support.pg import PG_CONN_KWARGS, drop_database, notification_hub, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

KEY = "sk-test-0123456789"
NEW_KEY = "sk-rotated-9876543210"


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    database = f"dlightrag_model_connections_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=6
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(database)


@pytest.fixture(autouse=True)
def public_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)


def secret(key: str = KEY) -> ConnectionSecret:
    return ConnectionSecret(keys=(SecretStr(key),))


async def service(
    pool: Any, cipher: CredentialCipher | None = None, *, read_only: bool = False
) -> ModelConnections:
    connections = ModelConnections(
        store=PGModelConnectionsStore(pool=pool),
        cipher=cipher or ring("old", "old"),
        endpoint_policy=EndpointPolicy(),
        checker=ConnectionChecker(scheduler=ModelScheduler(max_concurrency=4)),
        head_uses=lambda _connection_id: (),
        read_only=read_only,
    )
    await connections.start(validate_only=read_only)
    if not read_only:
        # Retiring is judged against the Model Bindings head.
        await PGModelBindingsStore(pool=pool).initialize(validate_only=False)
    return connections


async def row(pool: Any, connection_id: str) -> asyncpg.Record:
    async with pool.acquire() as conn:
        found = await conn.fetchrow(
            "SELECT * FROM dlightrag_model_connections WHERE connection_id = $1::uuid",
            connection_id,
        )
    assert found is not None
    return found


async def test_a_reader_attaches_only_to_the_schema_a_writer_made(pool: Any) -> None:
    with pytest.raises(ModelConnectionsSchemaError):
        await service(pool, read_only=True)

    await service(pool)
    reader = await service(pool, read_only=True)

    assert await reader.list_connections() == ()


async def test_a_connection_is_stored_sealed_and_read_back_without_its_secret(pool: Any) -> None:
    connections = await service(pool)

    view = await connections.create(
        name="DeepSeek", base_url="https://api.deepseek.com", secret=secret(), actor="admin"
    )

    stored = await row(pool, view.connection_id)
    assert KEY not in json.dumps({name: str(value) for name, value in stored.items()})
    opened = ring("old", "old").open(
        stored["envelope"], label=MODEL_CONNECTION_LABEL, binding=(view.connection_id, "1")
    )
    assert json.loads(opened.get_secret_value())["keys"] == [KEY]
    assert (stored["key_id"], stored["state"], stored["secret_version"]) == ("old", "active", 1)
    assert await connections.read(view.connection_id) == view
    assert [item.connection_id for item in await connections.list_connections()] == [
        view.connection_id
    ]


async def test_of_two_rotations_from_the_same_version_exactly_one_wins(
    pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    connections = await service(pool)
    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    # Both administrators read the Connection before either one writes.
    both_read = asyncio.Barrier(2)
    read = PGModelConnectionsStore.connection

    async def read_then_wait(store: PGModelConnectionsStore, connection_id: str) -> Any:
        found = await read(store, connection_id)
        await both_read.wait()
        return found

    monkeypatch.setattr(PGModelConnectionsStore, "connection", read_then_wait)

    outcomes = await asyncio.gather(
        *(
            connections.rotate(view.connection_id, secret=secret(key), use=None, actor="admin")
            for key in ("sk-rotated-aaaaaaaa", "sk-rotated-bbbbbbbb")
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(outcome, BaseException) for outcome in outcomes) == 1
    stored = await row(pool, view.connection_id)
    assert stored["secret_version"] == 2
    winner = ring("old", "old").open(
        stored["envelope"], label=MODEL_CONNECTION_LABEL, binding=(view.connection_id, "2")
    )
    assert json.loads(winner.get_secret_value())["keys"] == [
        key
        for key, outcome in zip(
            ("sk-rotated-aaaaaaaa", "sk-rotated-bbbbbbbb"), outcomes, strict=True
        )
        if not isinstance(outcome, BaseException)
    ]


async def test_revocation_erases_the_secret_in_the_database_and_moves_the_version(
    pool: Any,
) -> None:
    connections = await service(pool)
    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")

    await connections.revoke(view.connection_id, actor="admin")

    stored = await row(pool, view.connection_id)
    assert (stored["envelope"], stored["key_id"], stored["key_tag"]) == (None, None, None)
    assert (stored["state"], stored["secret_version"]) == ("revoked", 2)
    assert (await connections.read(view.connection_id)).state == "revoked"


async def test_every_change_writes_its_audit_row_in_its_own_transaction_and_a_refused_one_writes_none(
    pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    connections = await service(pool)

    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="alice")
    await connections.rename(view.connection_id, name="Exa team", actor="bob")
    await connections.check(view.connection_id, use=WebUse(adapter="exa"), actor="alice")
    await connections.rotate(view.connection_id, secret=secret(NEW_KEY), use=None, actor="bob")
    await connections.retire(view.connection_id, actor="alice")
    await connections.revoke(view.connection_id, actor="bob")
    with pytest.raises(Exception, match="already revoked"):
        await connections.revoke(view.connection_id, actor="bob")

    async with pool.acquire() as conn:
        audit = await conn.fetch(
            "SELECT actor, action, subject, secret_version, check_result::text AS check_json "
            "FROM dlightrag_model_config_audit ORDER BY audit_id"
        )
    assert [(item["action"], item["actor"], item["secret_version"]) for item in audit] == [
        ("create", "alice", 1),
        ("rename", "bob", None),
        ("check", "alice", 1),
        ("rotate", "bob", 2),
        ("retire", "alice", None),
        ("revoke", "bob", 3),
    ]
    assert {item["subject"] for item in audit} == {view.connection_id}
    checked = json.loads(audit[2]["check_json"])
    assert set(checked) == {"outcome", "latency_ms", "error_class"}
    text = json.dumps([dict(item) for item in audit], default=str)
    assert KEY not in text and NEW_KEY not in text
    assert view.key_tag is not None and view.key_tag not in text


async def test_every_change_to_a_connection_wakes_every_process(
    pool: Any,
) -> None:
    connections = await service(pool)
    woken: list[str | None] = []
    async with notification_hub(pool) as hub:
        hub.subscribe(MODEL_CONNECTIONS_CHANNEL, woken.append)
        await until(lambda: woken == [None])

        view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")
        await connections.rename(view.connection_id, name="Exa team", actor="admin")
        await connections.rotate(
            view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"
        )
        await connections.retire(view.connection_id, actor="admin")
        await connections.revoke(view.connection_id, actor="admin")
        await until(lambda: len(woken) == 6)

    assert woken == [None, *[view.connection_id] * 5]


async def test_a_writer_re_seals_secrets_under_the_active_ring_key_without_moving_their_version(
    pool: Any,
) -> None:
    old_ring, rotated = ring("old", "old"), ring("new", "old", "new")
    first = await service(pool, old_ring)
    view = await first.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    revoked = await first.create(name="Gone", base_url=None, secret=secret(), actor="admin")
    await first.revoke(revoked.connection_id, actor="admin")
    store = PGModelConnectionsStore(pool=pool)
    before = await row(pool, view.connection_id)

    upkeep = KeyRingMaintenance(stores=(store,), cipher=rotated)
    assert await upkeep.maintain() == 1
    assert await upkeep.maintain() == 0

    after = await row(pool, view.connection_id)
    assert (after["key_id"], after["secret_version"]) == ("new", 1)
    assert after["envelope"] != before["envelope"]
    assert (after["updated_at"], after["last_check"]) == (
        before["updated_at"],
        before["last_check"],
    )
    only_new = ring("new", "new")
    opened = only_new.open(
        after["envelope"], label=MODEL_CONNECTION_LABEL, binding=(view.connection_id, "1")
    )
    assert json.loads(opened.get_secret_value())["keys"] == [KEY]


async def test_a_re_seal_that_lost_to_a_rotation_changes_nothing(pool: Any) -> None:
    old_ring, rotated = ring("old", "old"), ring("new", "old", "new")
    connections = await service(pool, old_ring)
    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    store = PGModelConnectionsStore(pool=pool)
    (read,) = await store.sealed_under(key_ids=rotated.retired_key_ids, after=None, limit=10)

    await (await service(pool, rotated)).rotate(
        view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"
    )
    key_id, envelope = rotated.seal(
        old_ring.open(read.envelope, label=read.label, binding=read.binding),
        label=read.label,
        binding=read.binding,
    )

    assert not await store.reseal(read, key_id=key_id, envelope=envelope)
    current = await row(pool, view.connection_id)
    assert (current["key_id"], current["secret_version"]) == ("new", 2)


async def audit_rows(pool: Any) -> list[Any]:
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT * FROM dlightrag_model_config_audit")


async def test_a_change_that_lost_its_compare_and_set_leaves_no_audit_row(pool: Any) -> None:
    connections = await service(pool)
    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    store = PGModelConnectionsStore(pool=pool)
    sealed = await store.sealed(view.connection_id)
    assert sealed is not None
    entry = AuditEntry(
        at=datetime.now(UTC), actor="late", action="rotate", subject=view.connection_id
    )

    lost = await store.rotate(
        view.connection_id,
        expected_version=sealed.secret_version + 1,
        secret=SealedSecret(sealed.key_id, sealed.envelope),
        key_tag="abcdef",
        actor="late",
        at=entry.at,
        audit=entry,
    )

    assert lost is None
    assert [row["action"] for row in await audit_rows(pool)] == ["create"]
    assert (await row(pool, view.connection_id))["secret_version"] == 1


async def test_a_change_and_its_audit_row_commit_or_roll_back_together(pool: Any) -> None:
    connections = await service(pool)
    view = await connections.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    store = PGModelConnectionsStore(pool=pool)
    # A bigint the audit row cannot hold: its insert fails after the rename was written.
    unwritable = AuditEntry(
        at=datetime.now(UTC),
        actor="admin",
        action="rename",
        subject=view.connection_id,
        secret_version=2**70,
    )

    with pytest.raises(asyncpg.DataError):
        await store.rename(
            view.connection_id, name="Renamed", actor="admin", at=unwritable.at, audit=unwritable
        )

    assert (await row(pool, view.connection_id))["name"] == "Exa"
    assert [item["action"] for item in await audit_rows(pool)] == ["create"]


async def test_what_a_call_needs_of_several_connections_is_read_by_one_statement(
    pool: Any,
) -> None:
    connections = await service(pool)
    active = await connections.create(
        name="a", base_url="https://a.example", secret=secret(), actor="admin"
    )
    revoked = await connections.create(name="b", base_url=None, secret=secret(), actor="admin")
    await connections.revoke(revoked.connection_id, actor="admin")
    # A last check in a shape this release cannot read, as a newer release in a rolling deploy writes.
    async with pool.acquire() as conn:
        await conn.execute(
            """UPDATE dlightrag_model_connections SET last_check = '{"outcome": "later"}'
            WHERE connection_id = $1::uuid""",
            active.connection_id,
        )
    kept = await row(pool, active.connection_id)

    found = await PGModelConnectionsStore(pool=pool).access(
        (active.connection_id, revoked.connection_id, "00000000-0000-4000-8000-000000000000")
    )

    assert found == {
        active.connection_id: ConnectionAccess(
            active.connection_id, "https://a.example", "active", 1, kept["envelope"]
        ),
        revoked.connection_id: ConnectionAccess(revoked.connection_id, None, "revoked", 2, None),
    }
