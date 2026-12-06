# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A writer re-seals every consumer's envelopes after a key rotation, a bounded page of each
round, and a failing store never stops it."""

import asyncio
import logging
from collections.abc import Sequence

import pytest

from dlightrag.application import key_ring_maintenance
from dlightrag.application.key_ring_maintenance import KeyRingMaintenance
from dlightrag.engine.agent.run.agent_browser.accounts import (
    ACCOUNT_LABEL,
    StoredAgentAccount,
    generate_password,
)
from tests.support.agent_browser import MemoryAccountStore
from tests.support.model_connections import ring, until

ROTATED = ("new", "old", "new")


@pytest.fixture(autouse=True)
def _a_pass_every_few_milliseconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_ring_maintenance, "_MAINTENANCE_SECONDS", 0.01)


def account(owner: str = "owner") -> StoredAgentAccount:
    key_id, envelope = ring("old", "old").seal(
        generate_password(), label=ACCOUNT_LABEL, binding=(owner, "shop.example", "id")
    )
    return StoredAgentAccount(owner, "shop.example", "id", "a@x.example", None, key_id, envelope)


def store_of(*accounts: StoredAgentAccount) -> MemoryAccountStore:
    store = MemoryAccountStore()
    for item in accounts:
        store.rows[(item.owner_id, item.site)] = item
    return store


async def test_the_loop_passes_now_and_again_and_stops_when_closed() -> None:
    store = store_of(account())
    asked = 0
    original = store.sealed_under

    async def counting(
        *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> tuple[StoredAgentAccount, ...]:
        nonlocal asked
        asked += 1
        return await original(key_ids=key_ids, after=after, limit=limit)

    store.sealed_under = counting  # type: ignore[method-assign]
    maintenance = KeyRingMaintenance(stores=(store,), cipher=ring(*ROTATED))

    maintenance.start()
    maintenance.start()
    await until(lambda: asked >= 3 and store.rows[("owner", "shop.example")].key_id == "new")
    await maintenance.aclose()
    after_close = asked
    await asyncio.sleep(0.1)

    assert asked == after_close
    await maintenance.aclose()


async def test_a_store_that_fails_is_retried_and_only_the_kind_of_failure_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = store_of(account())
    failures = 0
    original = store.sealed_under

    async def down(
        *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> tuple[StoredAgentAccount, ...]:
        nonlocal failures
        failures += 1
        if failures <= 2:
            raise ConnectionError("password authentication failed for user dlightrag at db:5432")
        return await original(key_ids=key_ids, after=after, limit=limit)

    store.sealed_under = down  # type: ignore[method-assign]
    caplog.set_level(logging.DEBUG)
    maintenance = KeyRingMaintenance(stores=(store,), cipher=ring(*ROTATED))

    maintenance.start()
    await until(lambda: store.rows[("owner", "shop.example")].key_id == "new")
    await maintenance.aclose()

    assert failures >= 3
    assert "Key ring maintenance failed (ConnectionError)" in caplog.text
    assert "authentication" not in caplog.text and "db:5432" not in caplog.text


async def test_a_store_that_fails_does_not_keep_the_others_from_being_re_sealed() -> None:
    broken, healthy = store_of(account()), store_of(account())

    async def down(
        *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> tuple[StoredAgentAccount, ...]:
        raise ConnectionError("the database is down")

    broken.sealed_under = down  # type: ignore[method-assign]
    maintenance = KeyRingMaintenance(stores=(broken, healthy), cipher=ring(*ROTATED))

    with pytest.raises(ConnectionError):
        await maintenance.maintain()

    assert healthy.rows[("owner", "shop.example")].key_id == "new"


async def test_a_round_re_seals_one_page_and_a_rotation_drains_over_rounds() -> None:
    owners = [f"owner-{number}" for number in range(5)]
    store = store_of(*(account(owner) for owner in owners))
    maintenance = KeyRingMaintenance(stores=(store,), cipher=ring(*ROTATED), page_size=2)

    resealed = [await maintenance.maintain() for _ in range(4)]

    assert resealed == [2, 2, 1, 0]
    assert {row.key_id for row in store.rows.values()} == {"new"}
    assert await maintenance.maintain() == 0


async def test_envelopes_no_key_opens_never_keep_a_later_one_from_being_read() -> None:
    unreadable = [account(f"a-{number}") for number in range(3)]
    bound_elsewhere = [
        StoredAgentAccount(
            row.owner_id, row.site, "someone-else", None, "u", row.key_id, row.envelope
        )
        for row in unreadable
    ]
    readable = account("z-last")
    store = store_of(*bound_elsewhere, readable)
    maintenance = KeyRingMaintenance(stores=(store,), cipher=ring(*ROTATED), page_size=2)

    resealed = sum([await maintenance.maintain() for _ in range(3)])

    assert resealed == 1
    assert store.rows[("z-last", "shop.example")].key_id == "new"
    assert {row.key_id for key, row in store.rows.items() if key[0] != "z-last"} == {"old"}
