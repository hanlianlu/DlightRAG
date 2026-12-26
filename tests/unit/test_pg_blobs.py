# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Recording-connection tests for set-based PostgreSQL blob persistence."""

from typing import Any

import pytest

from dlightrag.adapters.postgres.runtime.run_blob_store import (
    BlobSizeConflict,
    write_blob_content,
    write_complete_blob,
)
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.engine.runtime.blob_chunks import blob_digest
from dlightrag.engine.runtime.records import PendingArtifact


class _RecordingConnection:
    def __init__(self, authoritative_size: int | None) -> None:
        self.authoritative_size = authoritative_size
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []

    async def fetchval(self, sql: str, *args: Any) -> int | None:
        self.calls.append(("fetchval", sql, args))
        return self.authoritative_size

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append(("execute", sql, args))
        return "INSERT 0 1"

    async def executemany(self, sql: str, args: Any) -> None:
        self.calls.append(("executemany", sql, tuple(args)))


@pytest.mark.parametrize(
    "chunks",
    [
        (),
        (b"only",),
        (b"zero", b"one", b"two", b"three"),
    ],
    ids=["empty", "one-chunk", "many-chunks"],
)
async def test_complete_blob_uses_two_set_based_statements_for_every_chunk_count(
    chunks: tuple[bytes, ...],
) -> None:
    total_bytes = sum(len(chunk) for chunk in chunks)
    conn = _RecordingConnection(total_bytes)

    await write_complete_blob(
        conn,
        owner_id="owner-a",
        digest="d" * 64,
        total_bytes=total_bytes,
        chunks=chunks,
    )

    assert [kind for kind, _sql, _args in conn.calls] == ["execute", "fetchval"]
    metadata_sql = conn.calls[0][1]
    assert "ON CONFLICT (owner_id, digest) DO NOTHING" in metadata_sql
    assert "DO UPDATE" not in metadata_sql

    chunk_sql = conn.calls[1][1]
    assert "WITH authoritative AS" in chunk_sql
    assert "WHERE authoritative.byte_size = $4" in chunk_sql
    assert "SELECT byte_size FROM authoritative" in chunk_sql
    assert "unnest($3::bytea[])" in chunk_sql
    assert "WITH ORDINALITY" in chunk_sql
    assert "ordinality - 1" in chunk_sql
    assert conn.calls[1][2] == ("owner-a", "d" * 64, chunks, total_bytes)
    assert all(kind != "executemany" for kind, _sql, _args in conn.calls)


async def test_write_blob_content_binds_the_declared_digest_to_the_bytes() -> None:
    content = b"abc"
    conn = _RecordingConnection(len(content))

    await write_blob_content(conn, owner_id="owner", digest=blob_digest(content), content=content)

    assert conn.calls, "a verified blob still reaches the set-based statements"


async def test_write_blob_content_refuses_a_digest_that_is_not_its_content_address() -> None:
    content = b"abc"
    conn = _RecordingConnection(len(content))

    with pytest.raises(ValueError, match="declared digest"):
        await write_blob_content(conn, owner_id="owner", digest="a" * 64, content=content)

    assert conn.calls == [], "the refusal must happen before any row is written"


async def test_run_store_acquires_blob_identities_in_digest_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[str] = []

    async def record_blob(
        _self: PGRunStore,
        _conn: Any,
        _owner: str,
        blob: PendingArtifact,
    ) -> None:
        observed.append(blob.digest)

    monkeypatch.setattr(PGRunStore, "_write_blob", record_blob)
    store = object.__new__(PGRunStore)
    blobs = (
        PendingArtifact(content=b"canonical-b"),
        PendingArtifact(content=b"canonical-a"),
    )

    await store._write_blobs(object(), "owner-a", tuple(reversed(blobs)))

    assert observed == sorted(blob.digest for blob in blobs)


async def test_metadata_size_mismatch_raises_the_module_conflict_before_chunks() -> None:
    conn = _RecordingConnection(None)

    with pytest.raises(BlobSizeConflict):
        await write_complete_blob(
            conn,
            owner_id="owner-a",
            digest="d" * 64,
            total_bytes=3,
            chunks=(b"bad",),
        )

    assert [kind for kind, _sql, _args in conn.calls] == ["execute", "fetchval"]


async def test_pg_blob_stream_releases_connection_between_batches_and_seeks_range_offset() -> None:
    """Streaming never holds a pool connection across yields and seeks directly to range chunks."""
    from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
    from dlightrag.engine.runtime.blob_chunks import BLOB_CHUNK_BYTES

    chunks = {
        0: b"a" * BLOB_CHUNK_BYTES,
        1: b"b" * BLOB_CHUNK_BYTES,
        2: b"c" * BLOB_CHUNK_BYTES,
        3: b"d" * 128,
    }
    total_size = sum(len(c) for c in chunks.values())
    queried_start_indices: list[int] = []

    class _StreamConn:
        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            assert "dlightrag_blobs" in sql
            return {"byte_size": total_size, "first_chunk_bytes": BLOB_CHUNK_BYTES}

        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            assert "chunk_index >= $3" in sql
            start_idx, limit = int(args[2]), int(args[3])
            queried_start_indices.append(start_idx)
            return [
                {"chunk_index": idx, "content": chunks[idx]}
                for idx in sorted(chunks)
                if idx >= start_idx
            ][:limit]

    class _TrackingPool:
        def __init__(self) -> None:
            self.in_use = 0
            self.conn = _StreamConn()

        def acquire(self) -> Any:
            pool = self

            class _Ctx:
                async def __aenter__(self) -> _StreamConn:
                    pool.in_use += 1
                    return pool.conn

                async def __aexit__(self, *_exc: object) -> None:
                    pool.in_use -= 1

            return _Ctx()

    pool = _TrackingPool()
    store = PGRunBlobStore(pool=pool)  # type: ignore[arg-type]

    # Full stream: connection must be released (in_use == 0) at every single yield.
    collected = bytearray()
    async for piece in store.stream(owner_id="owner-a", digest="d" * 64):
        assert pool.in_use == 0
        collected.extend(piece)
    assert len(collected) == total_size
    assert queried_start_indices == [0, 2]

    # Range request starting inside chunk 2 seeks straight to chunk_index >= 2 (never 0!).
    queried_start_indices.clear()
    range_offset = 2 * BLOB_CHUNK_BYTES + 10
    range_len = BLOB_CHUNK_BYTES + 5
    ranged = bytearray()
    async for piece in store.stream(
        owner_id="owner-a", digest="d" * 64, offset=range_offset, length=range_len
    ):
        assert pool.in_use == 0
        ranged.extend(piece)
    assert queried_start_indices == [2]
    assert bytes(ranged) == b"c" * (BLOB_CHUNK_BYTES - 10) + b"d" * 15
