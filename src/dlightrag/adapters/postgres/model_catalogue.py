# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL active-overlay store and NOTIFY wake adapter."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from dlightrag.adapters.postgres.core._channels import MODEL_CATALOGUE_CHANNEL
from dlightrag.adapters.postgres.core._migrations import (
    Migration,
    TableRequirement,
    apply_migrations,
    verify_migrations,
)
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.model_configuration import (
    committed_bound_models,
    record_audit,
)
from dlightrag.adapters.postgres.revisioned_head import RevisionedHeadStore
from dlightrag.application.model_catalogue.service import (
    ModelCatalogueSchemaError,
    StoredModelCatalogue,
)
from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.engine.ai.settings import ModelSettings

MODEL_CATALOGUE_MIGRATION_SCOPE = "model_catalogue"

_CREATE_MODEL_CATALOGUE = """
CREATE TABLE IF NOT EXISTS dlightrag_model_catalogue (
    singleton  BOOLEAN     NOT NULL DEFAULT TRUE,
    revision   TEXT        NOT NULL,
    overlay    JSONB       NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_by TEXT        NOT NULL,
    PRIMARY KEY (singleton),
    CONSTRAINT dlightrag_model_catalogue_singleton_check CHECK (singleton),
    CONSTRAINT dlightrag_model_catalogue_revision_check
        CHECK (revision ~ '^sha256:[0-9a-f]{64}$'),
    CONSTRAINT dlightrag_model_catalogue_overlay_check
        CHECK (jsonb_typeof(overlay) = 'array')
)
"""

MODEL_CATALOGUE_MIGRATIONS = (
    Migration(
        "baseline",
        "Create the active runtime model catalogue overlay",
        (_CREATE_MODEL_CATALOGUE,),
    ),
)

MODEL_CATALOGUE_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_model_catalogue",
        columns=(
            "singleton",
            "revision",
            "overlay",
            "updated_at",
            "updated_by",
        ),
        primary_key=("singleton",),
        checks=(
            "dlightrag_model_catalogue_singleton_check",
            "dlightrag_model_catalogue_revision_check",
            "dlightrag_model_catalogue_overlay_check",
        ),
    ),
)


class PGModelCatalogueStore(PostgresOperationRunner):
    """Persist one active overlay and wake every process after publication."""

    def __init__(
        self,
        *,
        initial_revision: str,
        pool: ConnectionPool | None = None,
        notifications: PGNotificationHub | None = None,
    ) -> None:
        super().__init__(pool=pool, notifications=notifications)
        self._initial_revision = initial_revision
        self._head = RevisionedHeadStore(
            table="dlightrag_model_catalogue",
            payload_column="overlay",
            channel=MODEL_CATALOGUE_CHANNEL,
            listener_name="Model catalogue reload",
            pool=pool,
            notifications=notifications,
        )

    async def initialize(self, *, validate_only: bool) -> None:
        async def migrate(conn: Any) -> None:
            await (verify_migrations if validate_only else apply_migrations)(
                conn,
                scope=MODEL_CATALOGUE_MIGRATION_SCOPE,
                migrations=MODEL_CATALOGUE_MIGRATIONS,
                tables=MODEL_CATALOGUE_SCHEMA_TABLES,
                schema_error=ModelCatalogueSchemaError,
            )

        await self._run(migrate)
        if not validate_only:
            await self._head.seed(revision=self._initial_revision, payload_json="[]")
        if await self._head.load() is None:
            raise ModelCatalogueSchemaError(
                "runtime model catalogue row is missing; initialize it on a writer"
            )

    async def load(self) -> StoredModelCatalogue:
        head = await self._head.load()
        if head is None:
            raise ModelCatalogueSchemaError("runtime model catalogue row is missing")
        try:
            overlay = json.loads(str(head.payload_json))
        except json.JSONDecodeError as exc:
            raise ModelCatalogueSchemaError(
                "runtime model catalogue overlay is not valid JSON"
            ) from exc
        return StoredModelCatalogue(revision=head.revision, overlay=overlay)

    async def publish(
        self,
        *,
        expected_revision: str,
        revision: str,
        overlay: object,
        audit: AuditEntry,
        check_bound_models: Callable[[Sequence[ModelSettings]], None],
    ) -> bool:
        encoded = json.dumps(
            overlay,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        async def in_transaction(conn: Any) -> None:
            check_bound_models(await committed_bound_models(conn))
            await record_audit(conn, audit)

        return await self._head.publish(
            expected_revision=expected_revision,
            revision=revision,
            actor=audit.actor,
            payload_json=encoded,
            in_transaction=in_transaction,
        )

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        """Reload after every publication, and whenever the hub resynchronizes."""
        await self._head.start_listener(on_change)

    async def aclose(self) -> None:
        await self._head.aclose()


__all__ = [
    "MODEL_CATALOGUE_MIGRATION_SCOPE",
    "MODEL_CATALOGUE_MIGRATIONS",
    "MODEL_CATALOGUE_SCHEMA_TABLES",
    "PGModelCatalogueStore",
]
