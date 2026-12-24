# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL storage for Web Push VAPID keys and subscriptions (ADR 0042 §5).

Both tables live inside the ``notices`` migration scope so every writer applies them alongside
``dlightrag_notices``. Both stores implement ``SealedStore`` so key ring maintenance re-seals
their envelopes automatically when a deployment rotates its credential ring.
``dlightrag_push_subscriptions`` carries ``owner_id`` and an ``envelope`` column, so ADR 0010
export withholds the sealed capability and erasure deletes the owner's rows without a special case.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from dlightrag.adapters.postgres.core._migrations import (
    IndexRequirement,
    Migration,
    TableRequirement,
)
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.application.access.principal import UserContext
from dlightrag.application.notices.model import Audience, NoticeRecord, Severity, Target
from dlightrag.application.notices.push import (
    ClaimedSubscriptions,
    StoredPushSubscription,
    StoredVapidKey,
)

_CREATE_VAPID_KEY = """
CREATE TABLE IF NOT EXISTS dlightrag_push_vapid_key (
    singleton   BOOLEAN     NOT NULL DEFAULT TRUE,
    key_id      TEXT        NOT NULL,
    envelope    TEXT        NOT NULL,
    public_key  TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (singleton),
    CONSTRAINT dlightrag_push_vapid_key_singleton_check CHECK (singleton)
)
"""

_CREATE_PUSH_SUBSCRIPTIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_push_subscriptions (
    subscription_id   UUID        NOT NULL,
    owner_id          TEXT        NOT NULL,
    endpoint_hash     TEXT        NOT NULL,
    key_id            TEXT        NOT NULL,
    envelope          TEXT        NOT NULL,
    principal         JSONB       NOT NULL,
    locale            TEXT        NOT NULL,
    origin            TEXT        NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL,
    renewed_at        TIMESTAMPTZ NOT NULL,
    delivered_seq     BIGINT      NOT NULL DEFAULT 0,
    window_started_at TIMESTAMPTZ,
    sent_in_window    INTEGER     NOT NULL DEFAULT 0,
    failures          INTEGER     NOT NULL DEFAULT 0,
    next_attempt_at   TIMESTAMPTZ,
    PRIMARY KEY (subscription_id),
    CONSTRAINT dlightrag_push_subscriptions_principal_check CHECK (jsonb_typeof(principal) = 'object'),
    CONSTRAINT dlightrag_push_subscriptions_sent_check CHECK (sent_in_window >= 0),
    CONSTRAINT dlightrag_push_subscriptions_failures_check CHECK (failures >= 0)
)
"""

_ENDPOINT_HASH_INDEX = IndexRequirement(
    "idx_dlightrag_push_subscriptions_owner_endpoint_hash",
    "dlightrag_push_subscriptions",
    "(owner_id, endpoint_hash)",
    unique=True,
)
_OWNER_INDEX = IndexRequirement(
    "idx_dlightrag_push_subscriptions_owner",
    "dlightrag_push_subscriptions",
    "(owner_id)",
)
_RENEWED_INDEX = IndexRequirement(
    "idx_dlightrag_push_subscriptions_renewed",
    "dlightrag_push_subscriptions",
    "(renewed_at)",
)
_KEY_ID_INDEX = IndexRequirement(
    "idx_dlightrag_push_subscriptions_key_id",
    "dlightrag_push_subscriptions",
    "(key_id, subscription_id)",
)
_PUSH_INDEXES = (_ENDPOINT_HASH_INDEX, _OWNER_INDEX, _RENEWED_INDEX, _KEY_ID_INDEX)

PUSH_MIGRATION = Migration(
    "web-push",
    "Create the Web Push VAPID key and subscription tables",
    (
        _CREATE_VAPID_KEY,
        _CREATE_PUSH_SUBSCRIPTIONS,
        *(index.ddl for index in _PUSH_INDEXES),
    ),
)

PUSH_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_push_vapid_key",
        columns=("singleton", "key_id", "envelope", "public_key", "created_at", "updated_at"),
        primary_key=("singleton",),
        checks=("dlightrag_push_vapid_key_singleton_check",),
    ),
    TableRequirement(
        name="dlightrag_push_subscriptions",
        columns=(
            "subscription_id",
            "owner_id",
            "endpoint_hash",
            "key_id",
            "envelope",
            "principal",
            "locale",
            "origin",
            "created_at",
            "renewed_at",
            "delivered_seq",
            "window_started_at",
            "sent_in_window",
            "failures",
            "next_attempt_at",
        ),
        primary_key=("subscription_id",),
        checks=(
            "dlightrag_push_subscriptions_principal_check",
            "dlightrag_push_subscriptions_sent_check",
            "dlightrag_push_subscriptions_failures_check",
        ),
    ).with_indexes(_PUSH_INDEXES),
)

# -- VAPID key SQL ---------------------------------------------------------------------------

_SELECT_VAPID = """
SELECT key_id, envelope, public_key
FROM dlightrag_push_vapid_key
WHERE singleton = TRUE
"""

_ENSURE_VAPID = """
INSERT INTO dlightrag_push_vapid_key (singleton, key_id, envelope, public_key, created_at, updated_at)
VALUES (TRUE, $1, $2, $3, clock_timestamp(), clock_timestamp())
ON CONFLICT (singleton) DO NOTHING
"""

_REPLACE_VAPID = """
INSERT INTO dlightrag_push_vapid_key (singleton, key_id, envelope, public_key, created_at, updated_at)
VALUES (TRUE, $1, $2, $3, clock_timestamp(), clock_timestamp())
ON CONFLICT (singleton) DO UPDATE
SET key_id = EXCLUDED.key_id,
    envelope = EXCLUDED.envelope,
    public_key = EXCLUDED.public_key,
    updated_at = EXCLUDED.updated_at
RETURNING key_id, envelope, public_key
"""

_SELECT_VAPID_SEALED_UNDER = """
SELECT key_id, envelope, public_key
FROM dlightrag_push_vapid_key
WHERE singleton = TRUE AND key_id = ANY($1::text[])
LIMIT $2
"""

_RESEAL_VAPID = """
UPDATE dlightrag_push_vapid_key
SET key_id = $1, envelope = $2, updated_at = clock_timestamp()
WHERE singleton = TRUE AND envelope = $3
RETURNING 1
"""

# -- Subscription SQL ------------------------------------------------------------------------

_SUB_COLUMNS = (
    "subscription_id, owner_id, endpoint_hash, key_id, envelope, principal, locale, origin, "
    "created_at, renewed_at, delivered_seq, window_started_at, sent_in_window, failures, next_attempt_at"
)
_SUB_COLUMNS_S = ", ".join(f"s.{col.strip()}" for col in _SUB_COLUMNS.split(","))

_SELECT_SUB_ID_BY_OWNER_HASH = """
SELECT subscription_id
FROM dlightrag_push_subscriptions
WHERE owner_id = $1 AND endpoint_hash = $2
"""

# An endpoint is one browser, and belongs to whoever is signed in on it now.
_RELEASE_ENDPOINT_FROM_OTHERS = """
DELETE FROM dlightrag_push_subscriptions
WHERE endpoint_hash = $2 AND owner_id <> $1
"""

_UPSERT_SUB = """
INSERT INTO dlightrag_push_subscriptions (
    subscription_id, owner_id, endpoint_hash, key_id, envelope, principal, locale, origin,
    created_at, renewed_at, delivered_seq, window_started_at, sent_in_window, failures, next_attempt_at
)
VALUES (
    $1::uuid, $2, $3, $4, $5, $6::jsonb, $7, $8,
    clock_timestamp(), clock_timestamp(),
    COALESCE((SELECT max(opened_seq) FROM dlightrag_notices), 0),
    NULL, 0, 0, NULL
)
ON CONFLICT (owner_id, endpoint_hash) DO UPDATE
SET key_id = EXCLUDED.key_id,
    envelope = EXCLUDED.envelope,
    principal = EXCLUDED.principal,
    locale = EXCLUDED.locale,
    origin = EXCLUDED.origin,
    renewed_at = EXCLUDED.renewed_at,
    failures = 0
RETURNING subscription_id
"""

_DELETE_SUB_BY_HASH = """
DELETE FROM dlightrag_push_subscriptions
WHERE owner_id = $1 AND endpoint_hash = $2
RETURNING 1
"""

_DELETE_SUB_BY_ID = """
DELETE FROM dlightrag_push_subscriptions
WHERE subscription_id = $1::uuid
"""

_DELETE_ALL_SUBS = """
DELETE FROM dlightrag_push_subscriptions
RETURNING 1
"""

_SWEEP_STALE_SUBS = """
DELETE FROM dlightrag_push_subscriptions
WHERE renewed_at < clock_timestamp() - make_interval(secs => $1)
RETURNING 1
"""

_CLAIM_DUE_SUBS = f"""
WITH due AS (
    SELECT s.subscription_id
    FROM dlightrag_push_subscriptions s
    WHERE (s.next_attempt_at IS NULL OR s.next_attempt_at <= clock_timestamp())
      AND EXISTS (
          SELECT 1
          FROM dlightrag_notices n
          WHERE n.opened_seq > s.delivered_seq
            AND n.resolved_at IS NULL
            AND n.severity IN ('action', 'alert')
            AND (
                (n.audience = 'owner' AND n.owner_id = s.owner_id)
                OR n.audience = 'deployment'
            )
      )
    ORDER BY s.delivered_seq ASC
    LIMIT $1
    FOR UPDATE SKIP LOCKED
)
UPDATE dlightrag_push_subscriptions s
SET next_attempt_at = clock_timestamp() + make_interval(secs => $2)
FROM due
WHERE s.subscription_id = due.subscription_id
RETURNING {_SUB_COLUMNS_S}, clock_timestamp() AS claimed_at,
          COALESCE((SELECT max(opened_seq) FROM dlightrag_notices), 0) AS current_max_seq
"""  # noqa: S608 - only constants are spliced in

_PENDING_OPENINGS = """
SELECT n.notice_id, n.audience, n.owner_id, n.type, n.key, n.severity, n.params, n.target,
       n.opened_seq, n.opened_at, n.first_raised_at, n.last_raised_at, n.occurrences,
       n.resolved_at, n.resolved_by
FROM dlightrag_notices n
WHERE n.opened_seq > $3
  AND n.type = ANY($4::text[])
  AND ((n.audience = 'owner' AND n.owner_id = $1) OR (n.audience = 'deployment' AND $2::boolean))
ORDER BY n.opened_seq ASC
"""

_RECORD_DELIVERY = """
UPDATE dlightrag_push_subscriptions
SET delivered_seq = COALESCE($2, delivered_seq),
    window_started_at = $3,
    sent_in_window = $4,
    failures = $5,
    next_attempt_at = $6
WHERE subscription_id = $1::uuid
"""

_SELECT_SUBS_SEALED_UNDER = f"""
SELECT {_SUB_COLUMNS}
FROM dlightrag_push_subscriptions
WHERE key_id = ANY($1::text[])
  AND ($2::uuid IS NULL OR subscription_id > $2::uuid)
ORDER BY subscription_id ASC
LIMIT $3
"""  # noqa: S608 - only constants are spliced in

_RESEAL_SUB = """
UPDATE dlightrag_push_subscriptions
SET key_id = $1, envelope = $2
WHERE subscription_id = $3::uuid AND envelope = $4
RETURNING 1
"""


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _principal_to_json(principal: UserContext) -> str:
    return json.dumps(
        {
            "user_id": principal.user_id,
            "auth_mode": principal.auth_mode,
            "claims": dict(principal.claims),
        },
        default=str,
        sort_keys=True,
    )


def _principal_from_stored(raw: Any) -> UserContext:
    data = _json(raw) or {}
    claims = data.get("claims")
    return UserContext(
        user_id=str(data.get("user_id", "anonymous")),
        auth_mode=str(data.get("auth_mode", "none")),
        claims=dict(claims) if isinstance(claims, dict) else {},
    )


def _vapid_from_row(row: Any) -> StoredVapidKey:
    return StoredVapidKey(
        key_id=row["key_id"],
        envelope=row["envelope"],
        public_key=row["public_key"],
    )


def _sub_from_row(row: Any) -> StoredPushSubscription:
    return StoredPushSubscription(
        subscription_id=str(row["subscription_id"]),
        owner_id=row["owner_id"],
        endpoint_hash=row["endpoint_hash"],
        key_id=row["key_id"],
        envelope=row["envelope"],
        principal=_principal_from_stored(row["principal"]),
        locale=row["locale"],
        origin=row["origin"],
        created_at=row["created_at"],
        renewed_at=row["renewed_at"],
        delivered_seq=row["delivered_seq"],
        window_started_at=row["window_started_at"],
        sent_in_window=row["sent_in_window"],
        failures=row["failures"],
        next_attempt_at=row["next_attempt_at"],
    )


def _notice_from_row(row: Any) -> NoticeRecord:
    return NoticeRecord(
        notice_id=str(row["notice_id"]),
        type=row["type"],
        audience=Audience(row["owner_id"]),
        key=row["key"],
        severity=Severity(row["severity"]),
        params=_json(row["params"]),
        target=Target.from_stored(_json(row["target"])),
        opened_seq=row["opened_seq"],
        opened_at=row["opened_at"],
        first_raised_at=row["first_raised_at"],
        last_raised_at=row["last_raised_at"],
        occurrences=row["occurrences"],
        resolved_at=row["resolved_at"],
        resolved_by=row["resolved_by"],
    )


class PGPushKeyStore(PostgresOperationRunner):
    """One-row VAPID key store in PostgreSQL; implements ``PushKeyStore`` and ``SealedStore``."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def get(self) -> StoredVapidKey | None:
        async def operation(conn: Any) -> StoredVapidKey | None:
            row = await conn.fetchrow(_SELECT_VAPID)
            return None if row is None else _vapid_from_row(row)

        return await self._run(operation)

    async def ensure(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        async def operation(conn: Any) -> StoredVapidKey:
            await conn.execute(_ENSURE_VAPID, key_id, envelope, public_key)
            row = await conn.fetchrow(_SELECT_VAPID)
            if row is None:
                raise RuntimeError("VAPID key row missing after insert")
            return _vapid_from_row(row)

        return await self._run(operation)

    async def replace(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        async def operation(conn: Any) -> StoredVapidKey:
            row = await conn.fetchrow(_REPLACE_VAPID, key_id, envelope, public_key)
            if row is None:
                raise RuntimeError("VAPID key row missing after replace")
            return _vapid_from_row(row)

        return await self._run(operation)

    async def replace_and_drop_subscriptions(
        self, *, key_id: str, envelope: str, public_key: str
    ) -> int:
        """Atomically rotate the VAPID key and delete all existing subscriptions."""

        async def operation(conn: Any) -> int:
            async with conn.transaction():
                row = await conn.fetchrow(_REPLACE_VAPID, key_id, envelope, public_key)
                if row is None:
                    raise RuntimeError("VAPID key row missing after replace")
                dropped = await conn.fetch(_DELETE_ALL_SUBS)
                return len(dropped)

        return await self._run(operation)

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> Sequence[StoredVapidKey]:
        if after is not None or limit <= 0 or not key_ids:
            return ()

        async def operation(conn: Any) -> tuple[StoredVapidKey, ...]:
            rows = await conn.fetch(_SELECT_VAPID_SEALED_UNDER, list(key_ids), limit)
            return tuple(_vapid_from_row(row) for row in rows)

        return await self._run(operation)

    async def reseal(self, record: StoredVapidKey, /, *, key_id: str, envelope: str) -> bool:
        async def operation(conn: Any) -> bool:
            return (
                await conn.fetchval(_RESEAL_VAPID, key_id, envelope, record.envelope)
            ) is not None

        return await self._run(operation)


class PGPushSubscriptionStore(PostgresOperationRunner):
    """Push subscriptions in PostgreSQL; implements ``PushSubscriptionStore`` and ``SealedStore``."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def find_subscription_id(self, *, owner_id: str, endpoint_hash: str) -> str | None:
        async def operation(conn: Any) -> str | None:
            row = await conn.fetchval(_SELECT_SUB_ID_BY_OWNER_HASH, owner_id, endpoint_hash)
            return None if row is None else str(row)

        return await self._run(operation)

    async def upsert(
        self,
        *,
        subscription_id: str,
        owner_id: str,
        endpoint_hash: str,
        key_id: str,
        envelope: str,
        principal: UserContext,
        locale: str,
        origin: str,
    ) -> str:
        async def operation(conn: Any) -> str:
            async with conn.transaction():
                await conn.execute(_RELEASE_ENDPOINT_FROM_OTHERS, owner_id, endpoint_hash)
                stored_id = await conn.fetchval(
                    _UPSERT_SUB,
                    subscription_id,
                    owner_id,
                    endpoint_hash,
                    key_id,
                    envelope,
                    _principal_to_json(principal),
                    locale,
                    origin,
                )
            return str(stored_id)

        return await self._run(operation)

    async def delete_by_endpoint_hash(self, *, owner_id: str, endpoint_hash: str) -> bool:
        async def operation(conn: Any) -> bool:
            return (await conn.fetchval(_DELETE_SUB_BY_HASH, owner_id, endpoint_hash)) is not None

        return await self._run(operation)

    async def delete_by_id(self, subscription_id: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_DELETE_SUB_BY_ID, subscription_id)

        await self._run(operation)

    async def delete_all(self) -> int:
        async def operation(conn: Any) -> int:
            rows = await conn.fetch(_DELETE_ALL_SUBS)
            return len(rows)

        return await self._run(operation)

    async def sweep_stale(self, *, max_age: timedelta) -> int:
        async def operation(conn: Any) -> int:
            rows = await conn.fetch(_SWEEP_STALE_SUBS, max_age.total_seconds())
            return len(rows)

        return await self._run(operation)

    async def claim_due(self, *, limit: int, lease_seconds: int) -> ClaimedSubscriptions:
        async def operation(conn: Any) -> ClaimedSubscriptions:
            async with conn.transaction():
                rows = await conn.fetch(_CLAIM_DUE_SUBS, limit, float(lease_seconds))
                if not rows:
                    now = await conn.fetchval("SELECT clock_timestamp()")
                    return ClaimedSubscriptions(now=now, max_seq=0, subscriptions=())
                return ClaimedSubscriptions(
                    now=rows[0]["claimed_at"],
                    max_seq=int(rows[0]["current_max_seq"]),
                    subscriptions=tuple(_sub_from_row(row) for row in rows),
                )

        return await self._run(operation)

    async def pending_openings(
        self,
        *,
        owner_id: str,
        include_deployment: bool,
        after_seq: int,
        types: Sequence[str],
    ) -> tuple[NoticeRecord, ...]:
        async def operation(conn: Any) -> tuple[NoticeRecord, ...]:
            rows = await conn.fetch(
                _PENDING_OPENINGS, owner_id, include_deployment, after_seq, list(types)
            )
            return tuple(_notice_from_row(row) for row in rows)

        return await self._run(operation)

    async def record_delivery(
        self,
        subscription_id: str,
        *,
        delivered_seq: int | None,
        window_started_at: datetime | None,
        sent_in_window: int,
        failures: int,
        next_attempt_at: datetime | None,
    ) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(
                _RECORD_DELIVERY,
                subscription_id,
                delivered_seq,
                window_started_at,
                sent_in_window,
                failures,
                next_attempt_at,
            )

        await self._run(operation)

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> Sequence[StoredPushSubscription]:
        if limit <= 0 or not key_ids:
            return ()
        cursor = after[0] if after else None

        async def operation(conn: Any) -> tuple[StoredPushSubscription, ...]:
            rows = await conn.fetch(_SELECT_SUBS_SEALED_UNDER, list(key_ids), cursor, limit)
            return tuple(_sub_from_row(row) for row in rows)

        return await self._run(operation)

    async def reseal(
        self, record: StoredPushSubscription, /, *, key_id: str, envelope: str
    ) -> bool:
        async def operation(conn: Any) -> bool:
            return (
                await conn.fetchval(
                    _RESEAL_SUB, key_id, envelope, record.subscription_id, record.envelope
                )
            ) is not None

        return await self._run(operation)


__all__ = [
    "PGPushKeyStore",
    "PGPushSubscriptionStore",
    "PUSH_MIGRATION",
    "PUSH_SCHEMA_TABLES",
]
