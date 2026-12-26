# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Private PostgreSQL persistence for complete owner-scoped blobs."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.engine.runtime.blob_chunks import BLOB_CHUNK_BYTES, plan_blob

#: Maximum chunks fetched per short pooled read while streaming a blob over HTTP, so the
#: database connection is released between batches instead of pinned for the whole response.
_BLOB_STREAM_BATCH_CHUNKS = 2

_INSERT_BLOB_METADATA = """
INSERT INTO dlightrag_blobs (owner_id, digest, byte_size)
VALUES ($1, $2, $3)
ON CONFLICT (owner_id, digest) DO NOTHING
"""

_SELECT_BLOB_SIZE = """
SELECT byte_size FROM dlightrag_blobs WHERE owner_id = $1 AND digest = $2
"""

_SELECT_BLOB_STREAM_HEAD = """
SELECT b.byte_size,
       octet_length(c.content) AS first_chunk_bytes
FROM dlightrag_blobs b
LEFT JOIN dlightrag_blob_chunks c
  ON c.owner_id = b.owner_id AND c.digest = b.digest AND c.chunk_index = 0
WHERE b.owner_id = $1 AND b.digest = $2
"""

_SELECT_BLOB_CHUNKS = """
SELECT content
FROM dlightrag_blob_chunks
WHERE owner_id = $1 AND digest = $2
ORDER BY chunk_index
"""

_SELECT_BLOB_CHUNK_BATCH = """
SELECT chunk_index, content
FROM dlightrag_blob_chunks
WHERE owner_id = $1 AND digest = $2 AND chunk_index >= $3
ORDER BY chunk_index
LIMIT $4
"""

_INSERT_BLOB_CHUNKS = """
WITH authoritative AS (
    SELECT byte_size
    FROM dlightrag_blobs
    WHERE owner_id = $1 AND digest = $2
), inserted AS (
    INSERT INTO dlightrag_blob_chunks (owner_id, digest, chunk_index, content)
    SELECT $1, $2, chunks.ordinality - 1, chunks.content
    FROM unnest($3::bytea[]) WITH ORDINALITY AS chunks(content, ordinality)
    CROSS JOIN authoritative
    WHERE authoritative.byte_size = $4
    ON CONFLICT (owner_id, digest, chunk_index) DO NOTHING
    RETURNING 1
)
SELECT byte_size FROM authoritative
"""


class BlobSizeConflict(Exception):
    """The owner already has this digest with a different authoritative size."""


class PGRunBlobStore(PostgresOperationRunner):
    """Owner-scoped RunBlobStore backed by PostgreSQL chunked ``BYTEA`` rows."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def _read[T](self, operation: Callable[[Any], Awaitable[T]]) -> T:
        return await self._run(operation)

    async def stream(
        self,
        *,
        owner_id: str,
        digest: str,
        offset: int = 0,
        length: int | None = None,
    ) -> AsyncIterator[bytes]:
        offset = max(0, offset)
        if length is not None and length <= 0:
            return

        async def _load_head(conn: Any) -> Any:
            return await conn.fetchrow(_SELECT_BLOB_STREAM_HEAD, owner_id, digest)

        head = await self._read(_load_head)
        if head is None:
            return
        size = int(head["byte_size"])
        if offset >= size:
            return

        first_chunk_bytes = head["first_chunk_bytes"]
        if offset > 0 and first_chunk_bytes == BLOB_CHUNK_BYTES:
            # Standard plan_blob layout: every non-final chunk is exactly BLOB_CHUNK_BYTES,
            # so seek directly to the starting chunk via the primary key index.
            next_chunk_index = offset // BLOB_CHUNK_BYTES
            skipped = next_chunk_index * BLOB_CHUNK_BYTES
        else:
            next_chunk_index = 0
            skipped = 0

        remaining = length
        while True:

            async def _fetch_batch(conn: Any, start_index: int = next_chunk_index) -> list[Any]:
                return list(
                    await conn.fetch(
                        _SELECT_BLOB_CHUNK_BATCH,
                        owner_id,
                        digest,
                        start_index,
                        _BLOB_STREAM_BATCH_CHUNKS,
                    )
                )

            rows = await self._read(_fetch_batch)
            if not rows:
                return
            for row in rows:
                next_chunk_index = int(row["chunk_index"]) + 1
                content = bytes(row["content"])
                end = skipped + len(content)
                if end <= offset:
                    skipped = end
                    continue
                start = max(0, offset - skipped)
                piece = content[start:]
                if remaining is not None:
                    piece = piece[:remaining]
                    remaining -= len(piece)
                skipped = end
                if piece:
                    yield piece
                if remaining is not None and remaining <= 0:
                    return
            if skipped >= size or len(rows) < _BLOB_STREAM_BATCH_CHUNKS:
                return

    async def read(self, *, owner_id: str, digest: str) -> bytes | None:
        async def _operation(conn: Any) -> bytes | None:
            if await conn.fetchval(_SELECT_BLOB_SIZE, owner_id, digest) is None:
                return None
            rows = await conn.fetch(_SELECT_BLOB_CHUNKS, owner_id, digest)
            return b"".join(bytes(row["content"]) for row in rows)

        return await self._read(_operation)

    async def size(self, *, owner_id: str, digest: str) -> int | None:
        async def _operation(conn: Any) -> int | None:
            value = await conn.fetchval(_SELECT_BLOB_SIZE, owner_id, digest)
            return None if value is None else int(value)

        return await self._read(_operation)


async def write_blob_content(
    conn: Any,
    *,
    owner_id: str,
    digest: str,
    content: bytes,
) -> None:
    """Persist complete contiguous content without copying every chunk in Python.

    The caller's digest is this blob's content address, so it is bound to the bytes
    here rather than trusted: a caller that names content it did not compute would
    otherwise store a blob nothing can look up.
    """
    plan = plan_blob(content)
    if plan.digest != digest:
        raise ValueError("blob content does not match its declared digest")
    view = memoryview(content)
    chunks = tuple(view[start:end] for start, end in plan.chunk_ranges)
    await write_complete_blob(
        conn,
        owner_id=owner_id,
        digest=digest,
        total_bytes=plan.total_bytes,
        chunks=chunks,
    )


async def write_complete_blob(
    conn: Any,
    *,
    owner_id: str,
    digest: str,
    total_bytes: int,
    chunks: Sequence[bytes | memoryview],
) -> None:
    """Persist one complete blob in two set-based statements.

    ``DO NOTHING`` avoids holding update locks on deduplicated metadata rows.
    It also waits for a concurrent insert of the same identity to settle. The
    following statement receives a fresh Read Committed snapshot, gates every
    chunk on the authoritative size, and returns that size for conflict
    detection without a third round trip.
    """
    await conn.execute(
        _INSERT_BLOB_METADATA,
        owner_id,
        digest,
        total_bytes,
    )
    authoritative_size = await conn.fetchval(
        _INSERT_BLOB_CHUNKS,
        owner_id,
        digest,
        chunks,
        total_bytes,
    )
    if authoritative_size != total_bytes:
        raise BlobSizeConflict("blob digest collision with a different byte size")
