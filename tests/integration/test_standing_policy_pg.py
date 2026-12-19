# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How long an identity kept with no one present is trusted is a Runtime Policy, read where it is judged (ADR 0042).

The three places that judge such an identity (a Schedule's Fire, a Run nobody submits in a conversation, and a Web
Push subscription) ask the policy for the age at the moment they judge, so an administrator who writes it holds it
for the next judgement of every process: no restart, and no value held between two judgements. These tests run
over PostgreSQL, so what is read is what the store kept, as a second process would read it.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.application.access.control import AllowAllAccessControl
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.access.standing import STANDING, StandingAge
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.notices.core_types import CORE_TYPES
from dlightrag.application.notices.push import PushService, StoredPushSubscription
from dlightrag.application.notices.registry import NoticeRegistry
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.policies.service import (
    PolicyDocumentError,
    PolicyUnreadableError,
    RuntimePolicies,
)
from dlightrag.application.schedules.cadence import Cadence, CronExpression
from dlightrag.application.schedules.firing import ScheduleFirer
from dlightrag.application.schedules.model import Schedule, Target
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres
from tests.support.schedules import Clock, FakeScheduleStore

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

CONFIRMED = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
PERSON = UserContext(user_id="rita", auth_mode="jwt", claims={"iss": "https://issuer"})
OWNER = owner_id_from_user(PERSON)


def later(days: float) -> datetime:
    return CONFIRMED + timedelta(days=days)


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_standing_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": name}, min_size=1, max_size=4
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(name)


@pytest.fixture
async def policies(pool: Any) -> RuntimePolicies:
    store = PGRunStore(pool=pool)
    await store.initialize()
    return RuntimePolicies(store=store)


async def test_the_age_is_thirty_days_until_an_administrator_writes_it_and_the_next_read_of_any_process_finds_it(
    pool: Any, policies: RuntimePolicies
) -> None:
    assert await policies.standing_age() == StandingAge(
        days=30
    )  # nobody wrote it: the code default

    await policies.write(STANDING, {"max_age_days": 7}, "admin")

    # Another process over the same database holds nothing from before.
    other_process = RuntimePolicies(store=PGRunStore(pool=pool))
    assert await other_process.standing_age() == StandingAge(days=7)
    state = await other_process.read(STANDING)
    assert state.updated_by == "admin" and state.updated_at is not None


@pytest.mark.parametrize(
    "document",
    [
        {"max_age_days": 7, "rules": []},
        {"default": 7, "rules": []},
        {"max_age_days": 0},
        {"max_age_days": 3_651},
        {"max_age_days": "7"},
        {"max_age_days": True},
        {"max_age_days": 7, "days": 7},
    ],
)
async def test_a_document_that_is_not_one_value_for_the_deployment_is_refused_and_keeps_what_was_kept(
    policies: RuntimePolicies, document: dict[str, Any]
) -> None:
    await policies.write(STANDING, {"max_age_days": 14}, "admin")

    with pytest.raises(PolicyDocumentError) as refused:
        await policies.write(STANDING, document, "admin")

    if "rules" in document:
        assert "takes no rules" in str(refused.value)
    assert await policies.standing_age() == StandingAge(days=14)


async def test_an_empty_document_is_the_default_written_down(policies: RuntimePolicies) -> None:
    written = await policies.write(STANDING, {}, "admin")

    assert written.document.model_dump() == {"max_age_days": 30}
    assert await policies.standing_age() == StandingAge(days=30)


async def test_a_document_that_no_longer_fits_is_never_read_as_the_default(
    pool: Any, policies: RuntimePolicies
) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_runtime_policies (key, value, updated_by) VALUES ($1, $2::jsonb, 'x')",
            STANDING,
            json.dumps({"max_age_days": -5}),
        )

    # What it says cannot be known, and a default would trust an identity the administrator meant to
    # stop trusting: the three places that judge one fail closed until it is replaced.
    with pytest.raises(PolicyUnreadableError):
        await policies.standing_age()


# -- a Schedule's Fire ---------------------------------------------------------------------------------------


def a_firer(policies: RuntimePolicies) -> tuple[ScheduleFirer, Schedule]:
    clock = Clock(later(0))
    firer = ScheduleFirer(
        store=FakeScheduleStore(clock),
        turns=cast(Any, None),
        runs=cast(Any, None),
        goals=cast(Any, None),
        access=AllowAllAccessControl(),
        settings=SchedulesSettings(),
        standing_age=policies.standing_age,
        clock=clock,
    )
    schedule = Schedule.create(
        owner_id=OWNER,
        principal=PERSON,
        name="Weekly review",
        prompt="Summarize the week.",
        workspaces=("alpha",),
        target=Target.NEW_CONVERSATION,
        cadence=Cadence("UTC", CronExpression.parse("0 * * * *"), None),
        max_tokens_per_day=1_000,
        now=CONFIRMED,
    )
    return firer, schedule


async def test_a_fire_is_judged_by_the_age_as_it_is_set_at_that_moment(
    policies: RuntimePolicies,
) -> None:
    firer, schedule = a_firer(policies)
    ten_days = later(10)

    first = await firer.authority(schedule, ten_days)  # 10 days, under the 30 of the default
    assert first.refusal is None and first.unconfirmed is None

    await policies.write(STANDING, {"max_age_days": 7}, "admin")  # lowered while it runs
    lowered = await firer.authority(schedule, ten_days)
    # Not refused (which pauses): kept from starting until its owner confirms it or the age is raised.
    assert lowered.refusal is None
    assert lowered.unconfirmed is not None and "more than 7 days ago" in lowered.unconfirmed
    assert "edit it, or pause and resume it" in lowered.unconfirmed

    await policies.write(STANDING, {"max_age_days": 90}, "admin")  # raised: trusted again
    trusted = await firer.authority(schedule, ten_days)
    assert trusted.refusal is None and trusted.unconfirmed is None


async def test_a_fire_the_policy_cannot_be_read_for_is_not_judged_trusted(
    pool: Any, policies: RuntimePolicies
) -> None:
    firer, schedule = a_firer(policies)
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_runtime_policies (key, value, updated_by) VALUES ($1, '{\"max_age_days\": 0}', 'x')",
            STANDING,
        )

    with pytest.raises(PolicyUnreadableError):
        await firer.authority(schedule, later(1))  # the look keeps the Fire pending and tries again


# -- a Web Push subscription ---------------------------------------------------------------------------------


def a_push_service(policies: RuntimePolicies) -> PushService:
    async def settings() -> NoticesSettings:
        return NoticesSettings()

    return PushService(
        keys=cast(Any, None),
        subscriptions=cast(Any, None),
        registry=NoticeRegistry(CORE_TYPES),
        access=AllowAllAccessControl(),
        settings=settings,
        cipher=None,
        transport=cast(Any, None),
        key_generator=cast(Any, None),
        allowed_hosts=(),
        standing_age=policies.standing_age,
    )


def a_subscription(renewed_at: datetime) -> StoredPushSubscription:
    return StoredPushSubscription(
        subscription_id="sub-1",
        owner_id=OWNER,
        endpoint_hash="h",
        key_id="k",
        envelope="e",
        principal=PERSON,
        locale="en",
        origin="https://app.example.com",
        created_at=CONFIRMED,
        renewed_at=renewed_at,
        delivered_seq=0,
        window_started_at=None,
        sent_in_window=0,
        failures=0,
    )


async def test_a_subscription_is_judged_by_the_age_as_it_is_set_at_that_moment(
    policies: RuntimePolicies,
) -> None:
    service = a_push_service(policies)
    subscription = a_subscription(CONFIRMED)

    async def judged() -> bool:
        # What a look does: it reads the age once, and judges each subscription by it.
        age = await service._standing_age()  # noqa: SLF001
        return await service._can_receive_deployment(subscription, later(10), age)  # noqa: SLF001

    assert await judged()

    await policies.write(STANDING, {"max_age_days": 7}, "admin")
    assert not await judged()

    await policies.write(STANDING, {"max_age_days": 90}, "admin")
    assert await judged()


async def test_a_subscription_the_policy_cannot_be_read_for_receives_no_deployment_notices(
    pool: Any, policies: RuntimePolicies
) -> None:
    service = a_push_service(policies)
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_runtime_policies (key, value, updated_by) VALUES ($1, '{\"max_age_days\": 0}', 'x')",
            STANDING,
        )

    # The look reads the age once and finds it unreadable: no subscription is judged trusted by it.
    with pytest.raises(PolicyUnreadableError):
        await service._standing_age()  # noqa: SLF001
    assert not await service._can_receive_deployment(a_subscription(CONFIRMED), later(1), None)  # noqa: SLF001
