# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Artifacts, fetched resources, lineage, attachment replay, and Agentspace head mixin."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from dlightrag.adapters.postgres.runtime._records import (
    _ADOPTABLE_LINEAGE_KINDS,
    _json_object,
    _parse_uuid,
    _reference_record,
    _require_owner,
)
from dlightrag.engine.agent.run.attachment_replay import AttachmentReplaySelection
from dlightrag.engine.runtime.agentspace import AgentspaceHeadCommit
from dlightrag.engine.runtime.records import (
    RunArtifactReference,
    RunFetchedResource,
    parse_run_id,
)
from dlightrag.engine.runtime.settlements import (
    ArtifactAttachmentUpdate,
    FetchedResourceSettlementUpdate,
)

logger = logging.getLogger(__name__)

#: Every settled Run keeps a restorable tree of what it left; the head pointer
#: then names one of these snapshots. Written in the same terminal transaction.
_INSERT_WORKSPACE_SNAPSHOT = """
INSERT INTO dlightrag_session_workspace_snapshots
    (owner_id, session_id, run_id, parent_run_id, manifest_digest, manifest_json)
VALUES ($1, $2::uuid, $3::uuid, $4::uuid, $5, $6::jsonb)
ON CONFLICT (owner_id, session_id, run_id) DO NOTHING
"""

#: One succeeded Run's staged tree becomes the Session's head only if the head is the
#: one this Run read: a missing row is the first head, and a row that moved on is a CAS
#: miss. The terminal transaction that settles the Run runs this, so a failed or
#: cancelled Run can never move the pointer.
_COMMIT_WORKSPACE_HEAD = """
INSERT INTO dlightrag_session_workspace_heads AS heads (
    owner_id, session_id, lane_id, head_run_id, manifest_digest, revision, committed_at
)
VALUES ($1, $2::uuid, $4, $3::uuid, $5, 1, NOW())
ON CONFLICT (owner_id, session_id, lane_id) DO UPDATE SET
    head_run_id = EXCLUDED.head_run_id,
    manifest_digest = EXCLUDED.manifest_digest,
    revision = heads.revision + 1,
    committed_at = NOW()
WHERE heads.head_run_id = $6::uuid
RETURNING revision
"""

#: A Session keeps the newest snapshots up to this bound, and the one each lane's head names: history
#: enough to fork from, not a backup. The terminal transaction that adds a snapshot drops the older
#: ones, and the next claim of the Session collects their trees. The bound is a product constant like
#: the Run tree clock.
_WORKSPACE_SNAPSHOT_HISTORY = 32

_PRUNE_WORKSPACE_SNAPSHOTS = """
DELETE FROM dlightrag_session_workspace_snapshots AS snapshot
WHERE snapshot.owner_id = $1
  AND snapshot.session_id = $2::uuid
  AND snapshot.run_id NOT IN (
      SELECT run_id
      FROM dlightrag_session_workspace_snapshots
      WHERE owner_id = $1 AND session_id = $2::uuid
      ORDER BY created_at DESC, run_id DESC
      LIMIT $3
  )
  AND NOT EXISTS (
      SELECT 1
      FROM dlightrag_session_workspace_heads AS heads
      WHERE heads.owner_id = snapshot.owner_id
        AND heads.session_id = snapshot.session_id
        AND heads.head_run_id = snapshot.run_id
  )
"""

_INSERT_RESOURCE = """
INSERT INTO dlightrag_answer_resources (
    owner_id, run_id, resource_id, kind, safe_name, media_type, capabilities,
    ordinal, blob_digest, locator_digest, source_locator,
    session_id, intent_id, result_ordinal
)
VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10, $11, $12, $13, $14)
ON CONFLICT (owner_id, run_id, resource_id) DO NOTHING
"""

_INSERT_RUN_ARTIFACT = """
INSERT INTO dlightrag_answer_run_artifacts (
    owner_id, run_id, resource_id, reference_kind, ordinal, digest,
    filename, mime_type, transform_locator
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb)
ON CONFLICT (owner_id, run_id, resource_id) DO NOTHING
"""

_SELECT_RUN_ARTIFACTS = """
SELECT resource_id, reference_kind, ordinal, digest, filename, mime_type,
       transform_locator, created_at
FROM dlightrag_answer_run_artifacts
WHERE owner_id = $1 AND run_id = $2
ORDER BY reference_kind, ordinal
"""

_SELECT_LINEAGE_RESOURCE = """
SELECT run_id, resource_id, ordinal, blob_digest, safe_name, media_type, source_locator, capabilities
FROM dlightrag_answer_resources
WHERE owner_id = $1 AND session_id = $2 AND blob_digest IS NOT NULL
  AND (
      (resource_id = $3
       AND (kind, capabilities->>'resource_kind') IN (
           SELECT * FROM unnest($5::text[], $6::text[])
       ))
      OR (source_locator = $4::bytea AND kind = 'fetched_blob'
          AND capabilities->>'resource_kind' = ANY(ARRAY['conversion_snapshot', 'conversion_asset']))
  )
ORDER BY (resource_id = $3) DESC, created_at DESC, run_id DESC, resource_id
FOR SHARE
"""

_SELECT_RUN_FETCHED_RESOURCES = """
SELECT resource_id, ordinal, blob_digest, safe_name, media_type, source_locator, capabilities
FROM dlightrag_answer_resources
WHERE owner_id = $1 AND run_id = $2 AND kind = 'fetched_blob'
  AND capabilities->>'resource_kind' IN (
      'web', 'web_render', 'tool_attachment', 'conversion_snapshot', 'conversion_asset',
      'lineage_adoption'
  )
  AND ordinal IS NOT NULL AND source_locator IS NOT NULL
ORDER BY ordinal, resource_id
"""

_SELECT_RUN_RESOURCE_BY_ID = """
SELECT resource_id, ordinal, blob_digest, safe_name, media_type, source_locator, capabilities
FROM dlightrag_answer_resources
WHERE owner_id = $1 AND run_id = $2 AND resource_id = $3
"""

# The newest attachment a tool stored under one name: what a reader is shown when the
# Run's browser has nothing live to show any more. Only an image can be shown.
_SELECT_LATEST_RUN_ATTACHMENT = """
SELECT resource_id, ordinal, blob_digest, safe_name, media_type, source_locator, capabilities
FROM dlightrag_answer_resources
WHERE owner_id = $1 AND run_id = $2 AND kind = 'fetched_blob'
  AND capabilities->>'resource_kind' = 'tool_attachment'
  AND safe_name = $3 AND media_type LIKE 'image/%'
ORDER BY created_at DESC, resource_id DESC
LIMIT 1
"""

_SELECT_ARTIFACT_ATTACHMENTS = """
SELECT relative_path, label, content_digest, size_bytes, presentation,
       session_id::text, intent_id::text, sources
FROM dlightrag_answer_artifact_attachments
WHERE owner_id = $1 AND run_id = $2
ORDER BY attachment_order
"""


class ArtifactRunStoreMixin:
    """Artifacts, fetched resources, lineage, attachment replay, and Agentspace head methods."""

    _run: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _run_read: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _run_write: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]

    async def _commit_agentspace_head(
        self,
        conn: Any,
        owner: str,
        head: AgentspaceHeadCommit,
        *,
        snapshot_history: int = _WORKSPACE_SNAPSHOT_HISTORY,
    ) -> None:
        """Apply one staged head pointer inside the Run's terminal transaction."""
        try:
            session_uuid = uuid.UUID(head.session_id)
            run_uuid = uuid.UUID(head.head_run_id)
            expected = (
                uuid.UUID(head.expected_head_run_id)
                if head.expected_head_run_id is not None
                else None
            )
        except ValueError:
            logger.warning("Workspace head commit named a malformed id; it was skipped")
            return
        manifest = [
            {
                "path": file.relative_path,
                "digest": file.content_digest,
                "size": file.size_bytes,
            }
            for file in head.manifest
        ]
        await conn.execute(
            _INSERT_WORKSPACE_SNAPSHOT,
            owner,
            session_uuid,
            run_uuid,
            (uuid.UUID(head.parent_run_id) if head.parent_run_id is not None else None),
            head.manifest_digest,
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        )
        revision = await conn.fetchval(
            _COMMIT_WORKSPACE_HEAD,
            owner,
            session_uuid,
            run_uuid,
            head.lane_id,
            head.manifest_digest,
            expected,
        )
        if revision is None:
            logger.warning(
                "Workspace head commit for Session %s was refused: head moved on",
                head.session_id,
            )
        await conn.execute(
            _PRUNE_WORKSPACE_SNAPSHOTS, owner, session_uuid, max(1, int(snapshot_history))
        )

    async def list_run_artifacts(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunArtifactReference, ...]:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[RunArtifactReference, ...]:
            rows = await conn.fetch(_SELECT_RUN_ARTIFACTS, owner, run_uuid)
            return tuple(_reference_record(row) for row in rows)

        return await self._run_read(_operation)

    async def lineage_resource_rows(
        self, *, owner_id: str, session_id: str, resource_id: str
    ) -> tuple[RunFetchedResource, ...]:
        """Read one earlier Run Resource this Session may adopt, with its view.

        The Session stamp decides admission: a row another owner or another Agent
        Session registered is not returned at all, so the caller cannot adopt it by
        naming its handle.
        """
        owner = _require_owner(owner_id)
        session_uuid = _parse_uuid(session_id)
        if session_uuid is None or not resource_id:
            return ()

        async def _operation(conn: Any) -> tuple[RunFetchedResource, ...]:
            rows = await conn.fetch(
                _SELECT_LINEAGE_RESOURCE,
                owner,
                session_uuid,
                resource_id,
                resource_id.encode("utf-8"),
                [table_kind for _capability, table_kind in _ADOPTABLE_LINEAGE_KINDS],
                [capability for capability, _table_kind in _ADOPTABLE_LINEAGE_KINDS],
            )
            return tuple(
                RunFetchedResource(
                    resource_id=str(row["resource_id"]),
                    ordinal=int(row["ordinal"] or 0),
                    digest=str(row["blob_digest"]),
                    filename=str(row["safe_name"] or row["resource_id"]),
                    mime_type=str(row["media_type"] or "application/octet-stream"),
                    source_locator=bytes(row["source_locator"] or b""),
                    # The origin Run is the row's own run_id; surface it the way
                    # occurrence rows record theirs, so one loader reads both.
                    capabilities={
                        **_json_object(row["capabilities"]),
                        "origin_run_id": str(row["run_id"]),
                    },
                )
                for row in rows
            )

        return await self._run(_operation)

    async def read_run_resource_row(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> RunFetchedResource | None:
        """Read one registered Row of a Run by the id it recorded.

        The read surface accepts every kind a run registered, including an adopted
        entry attachment whose locator is a digest rather than a URL, so this
        lookup never filters by kind; the URL-bearing catalog keeps its own query.
        """
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None or not resource_id:
            return None

        async def _operation(conn: Any) -> RunFetchedResource | None:
            row = await conn.fetchrow(_SELECT_RUN_RESOURCE_BY_ID, owner, run_uuid, resource_id)
            if row is None:
                return None
            return RunFetchedResource(
                resource_id=str(row["resource_id"]),
                ordinal=int(row["ordinal"] or 0),
                digest=str(row["blob_digest"]),
                filename=str(row["safe_name"] or row["resource_id"]),
                mime_type=str(row["media_type"] or "application/octet-stream"),
                source_locator=bytes(row["source_locator"] or b""),
                capabilities=_json_object(row["capabilities"]),
            )

        return await self._run_read(_operation)

    async def latest_run_attachment(
        self, *, owner_id: str, run_id: str, safe_name: str
    ) -> RunFetchedResource | None:
        """Read the newest image attachment a Run stored under ``safe_name``.

        Recency is the row's own ``created_at``: an attachment is inserted once, when the
        tool that made it settled, so the newest row is the last picture the Run took.
        """
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None or not safe_name:
            return None

        async def _operation(conn: Any) -> RunFetchedResource | None:
            row = await conn.fetchrow(_SELECT_LATEST_RUN_ATTACHMENT, owner, run_uuid, safe_name)
            if row is None:
                return None
            return RunFetchedResource(
                resource_id=str(row["resource_id"]),
                ordinal=int(row["ordinal"] or 0),
                digest=str(row["blob_digest"]),
                filename=str(row["safe_name"] or row["resource_id"]),
                mime_type=str(row["media_type"] or "application/octet-stream"),
                source_locator=bytes(row["source_locator"] or b""),
                capabilities=_json_object(row["capabilities"]),
            )

        return await self._run_read(_operation)

    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[RunFetchedResource, ...]:
            rows = await conn.fetch(_SELECT_RUN_FETCHED_RESOURCES, owner, run_uuid)
            return tuple(
                RunFetchedResource(
                    resource_id=str(row["resource_id"]),
                    ordinal=int(row["ordinal"]),
                    digest=str(row["blob_digest"]),
                    filename=str(row["safe_name"]),
                    mime_type=str(row["media_type"]),
                    source_locator=bytes(row["source_locator"]),
                    capabilities=_json_object(row["capabilities"]),
                )
                for row in rows
            )

        return await self._run_read(_operation)

    async def load_child_attachment_occurrences(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        child_session_id: str,
        context_snapshot: dict[str, Any],
    ) -> tuple[RunFetchedResource, ...]:
        from dlightrag.adapters.postgres.answer.attachment_replay import (
            load_child_attachment_occurrences,
        )

        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        child_uuid = parse_run_id(child_session_id)
        if run_uuid is None or child_uuid is None:
            raise ValueError("invalid Child attachment replay identity")

        async def operation(conn: Any) -> tuple[RunFetchedResource, ...]:
            return await load_child_attachment_occurrences(
                conn,
                owner_id=owner,
                run_id=run_uuid,
                worker_id=worker_id,
                fencing_epoch=fencing_epoch,
                child_session_id=child_uuid,
                context_snapshot=context_snapshot,
            )

        return await self._run_read(operation)

    async def retain_attachment_occurrences(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        selection: AttachmentReplaySelection,
    ) -> tuple[RunFetchedResource, ...]:
        from dlightrag.adapters.postgres.answer.attachment_replay import (
            retain_attachment_occurrences,
        )

        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            raise ValueError("invalid attachment replay Run")

        async def operation(conn: Any) -> tuple[RunFetchedResource, ...]:
            return await retain_attachment_occurrences(
                conn,
                owner_id=owner,
                run_id=run_uuid,
                worker_id=worker_id,
                fencing_epoch=fencing_epoch,
                selection=selection,
            )

        return await self._run_write(operation)

    async def record_lineage_adoption(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        resources: tuple[FetchedResourceSettlementUpdate, ...],
    ) -> None:
        """Record one adopted Resource as this Run's own rows, fenced by its lease."""
        from dlightrag.adapters.postgres.answer.session_repository import record_lineage_adoption

        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            raise ValueError("invalid lineage adoption Run")

        async def operation(conn: Any) -> None:
            await record_lineage_adoption(
                conn,
                owner_id=owner,
                run_id=run_uuid,
                worker_id=worker_id,
                fencing_epoch=fencing_epoch,
                resources=resources,
            )

        await self._run_write(operation)

    async def list_artifact_attachments(
        self, *, owner_id: str, run_id: str
    ) -> tuple[ArtifactAttachmentUpdate, ...]:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[ArtifactAttachmentUpdate, ...]:
            rows = await conn.fetch(_SELECT_ARTIFACT_ATTACHMENTS, owner, run_uuid)
            return tuple(
                ArtifactAttachmentUpdate(
                    relative_path=str(row["relative_path"]),
                    label=str(row["label"]),
                    content_digest=str(row["content_digest"]),
                    size_bytes=int(row["size_bytes"]),
                    presentation=str(row["presentation"]),
                    session_id=str(row["session_id"]),
                    intent_id=str(row["intent_id"]),
                    sources=tuple(str(source) for source in (row["sources"] or ())),
                )
                for row in rows
            )

        return await self._run_read(_operation)
