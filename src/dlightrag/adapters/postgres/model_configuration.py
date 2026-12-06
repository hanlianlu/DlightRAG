# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the stores of model configuration share: the audit row, and each other's committed head.

A publication of the Model Bindings or of the catalogue holds the model-configuration advisory
lock, so what it reads of the other's head inside its own transaction is that head as committed,
and no publication of the other can land between the check and the move (ADR 0127, Decision 2).
These are the only places one store reads the other's tables.
"""

import json
from collections.abc import Sequence
from typing import Any

from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.bindings import (
    ModelBindings,
    ModelBindingsSchemaError,
)
from dlightrag.engine.ai.settings import ModelSettings

_INSERT_AUDIT = """
INSERT INTO dlightrag_model_config_audit
    (at, actor, action, subject, from_revision, to_revision, secret_version, check_result)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
"""

_SELECT_COMMITTED_OVERLAY = "SELECT overlay::text FROM dlightrag_model_catalogue WHERE singleton"

_SELECT_COMMITTED_BINDINGS = """
SELECT revision.revision, revision.document::text AS document
FROM dlightrag_model_bindings_head AS head
JOIN dlightrag_model_bindings_revisions AS revision USING (revision)
WHERE head.singleton
"""

# Every string of the head's document is searched: a Connection's id is unique, so one that is
# found names it.
_HEAD_NAMES_CONNECTION = """
SELECT EXISTS (
    SELECT 1
    FROM dlightrag_model_bindings_head AS head
    JOIN dlightrag_model_bindings_revisions AS revision USING (revision)
    WHERE head.singleton
      AND jsonb_path_exists(revision.document, '$.** ? (@ == $id)', jsonb_build_object('id', $1::text))
)
"""

# FOR SHARE: a Connection that the publication relies on is not retired or revoked before it commits.
_SELECT_STATES = """
SELECT connection_id, state FROM dlightrag_model_connections
WHERE connection_id = ANY($1::uuid[])
FOR SHARE
"""

_SELECT_ENDPOINTS = """
SELECT connection_id, base_url FROM dlightrag_model_connections
WHERE connection_id = ANY($1::uuid[])
"""


async def record_audit(conn: Any, entry: AuditEntry) -> None:
    """Write one audit row on ``conn``, so the change it records commits or rolls back with it."""
    check = entry.check_outcome()
    await conn.execute(
        _INSERT_AUDIT,
        entry.at,
        entry.actor,
        entry.action,
        entry.subject,
        entry.from_revision,
        entry.to_revision,
        entry.secret_version,
        None if check is None else json.dumps(check, separators=(",", ":")),
    )


async def head_calls_connection(conn: Any, connection_id: str) -> bool:
    """Whether the Model Bindings head names this Connection."""
    return bool(await conn.fetchval(_HEAD_NAMES_CONNECTION, connection_id))


async def locked_connection_states(conn: Any, connection_ids: Sequence[str]) -> dict[str, str]:
    """The state of each of these Connections, held as it is until the transaction ends."""
    return {
        str(row["connection_id"]): row["state"]
        for row in await conn.fetch(_SELECT_STATES, list(connection_ids))
    }


async def committed_catalogue_overlay(conn: Any) -> object:
    """The runtime catalogue overlay the catalogue head names, as stored."""
    return json.loads(await conn.fetchval(_SELECT_COMMITTED_OVERLAY))


async def committed_bound_models(conn: Any) -> tuple[ModelSettings, ...]:
    """Every chat model the Model Bindings head states, at the endpoint of its Connection.

    These carry no key: they are what a catalogue is checked against, not what a call is made
    with. A fresh deployment has no head, and so no model.
    """
    row = await conn.fetchrow(_SELECT_COMMITTED_BINDINGS)
    if row is None:
        return ()
    try:
        document = ModelBindings.from_stored(row["revision"], row["document"])
    except ModelBindingsSchemaError:
        # A head this release cannot read calls no model that a catalogue could break, and a
        # catalogue that waits for it would leave nothing to recover with.
        return ()
    endpoints = {
        str(found["connection_id"]): found["base_url"]
        for found in await conn.fetch(_SELECT_ENDPOINTS, list(document.connection_ids()))
    }
    return tuple(
        assignment.settings(base_url=endpoints[str(assignment.connection)], secret=None)
        for _, assignment in document.chat_assignments()
    )


__all__ = [
    "committed_bound_models",
    "committed_catalogue_overlay",
    "head_calls_connection",
    "locked_connection_states",
    "record_audit",
]
