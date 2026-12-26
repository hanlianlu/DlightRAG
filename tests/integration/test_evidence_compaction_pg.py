# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Evidence compaction: a finished Run's log keeps its identities, not its uncited text."""

from __future__ import annotations

import json
import uuid
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.agent_modules.web_search.tools import web_evidence
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION, Admission, PassageItem
from dlightrag.engine.web_sources.contracts import WebSearchHit
from tests.support.evidence import admission
from tests.support.pg import drop_database, skip_without_postgres

_CITED = "chunk-cited"
_UNCITED = "chunk-uncited"
_OWNER = "owner-evidence-compaction"
_TEST_DATABASE = "dlightrag_evidence_compaction_test"


#: What a Run that cited ``_CITED`` stores: the source's own id is the ledger's number for it,
#: which is no part of the passage's identity, and the chunk ids it cited are.
_RESULT: dict[str, Any] = {"sources": [{"id": "1", "cited_chunk_ids": [_CITED]}]}


def _target() -> dict[str, Any]:
    from tests.support.pg import PG_CONN_KWARGS

    return dict(PG_CONN_KWARGS)


@pytest.fixture
async def pool() -> Any:
    await skip_without_postgres()
    admin = await asyncpg.connect(**_target())
    try:
        await admin.execute(f'CREATE DATABASE "{_TEST_DATABASE}"')
    except asyncpg.DuplicateDatabaseError:
        pass
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**_target(), "database": _TEST_DATABASE}, min_size=1, max_size=4
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(_TEST_DATABASE)


async def _store(pool: Any) -> PGRunStore:
    store = PGRunStore(pool=pool)
    await store.initialize()
    return store


def _passage(
    chunk_id: str, *, reference_id: str, text: str, file: str = "doc.pdf"
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "reference_id": reference_id,
        "file_path": file,
        "content": text,
        "metadata": {"title": file, "source_uri": f"https://example.com/{file}"},
    }


def _document(admission_: Admission, *, revision: str = EVIDENCE_SCHEMA_REVISION) -> bytes:
    """What a real ledger writes for what it admitted, as the bytes a row holds."""
    ledger = EvidenceLedger()
    ledger.add(admission_)
    return json.dumps({**ledger.durable_state(), "revision": revision}).encode("utf-8")


def _payload(*, revision: str = EVIDENCE_SCHEMA_REVISION) -> bytes:
    """A ledger document as a real ledger writes it: one cited passage, one the answer never cited."""
    return _document(
        admission(
            [
                _passage(
                    _CITED,
                    reference_id="9",
                    text="the passage the answer stands on",
                    file="cited.pdf",
                ),
                _passage(
                    _UNCITED,
                    reference_id="8",
                    text="a passage the answer never cited",
                    file="other.pdf",
                ),
            ]
        ),
        revision=revision,
    )


def _graph_only_payload() -> bytes:
    """A ledger that holds a graph and no passage: its passages are an empty list."""
    ledger = EvidenceLedger()
    ledger.add(admission(entities=[{"entity_name": "Ann", "_workspace": "docs"}]))
    return json.dumps(ledger.durable_state()).encode("utf-8")


async def _insert_running_run(pool: Any, run_id: uuid.UUID) -> None:
    """A Run of the same conversation that has not finished: never a compaction candidate."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO dlightrag_runs (
                owner_id, run_id, run_kind, lane, submitted_by, access_scope_kind,
                submission_key, prepared_input_json, accepted_input_json,
                request_fingerprint, status, phase, fencing_epoch,
                durable_progress_version, last_reclaim_progress_version,
                reclaims_without_progress, next_event_sequence, retention_seconds
            ) VALUES (
                $1, $2, 'answer', 'query', $1, 'owner', $3, '{}'::jsonb, '{}'::jsonb,
                $4, 'running', 'answering', 0, 0, 0, 0, 1, 86400
            )
            """,
            _OWNER,
            run_id,
            str(run_id),
            "e" * 64,
        )


async def _insert_run(
    pool: Any,
    run_id: uuid.UUID,
    *,
    finished_minutes_ago: int,
    result_json: dict[str, Any] | None = None,
) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO dlightrag_runs (
                owner_id, run_id, run_kind, lane, submitted_by, access_scope_kind,
                submission_key, accepted_input_json, request_fingerprint, status, phase,
                result_json, fencing_epoch, durable_progress_version,
                last_reclaim_progress_version, reclaims_without_progress,
                next_event_sequence, retention_seconds, finished_at
            ) VALUES (
                $1, $2, 'answer', 'query', $1, 'owner', $3, '{}'::jsonb, $4, 'succeeded',
                'done', $5::jsonb, 0, 0, 0, 0, 1, 86400,
                NOW() - make_interval(mins => $6::int)
            )
            """,
            _OWNER,
            run_id,
            str(run_id),
            "f" * 64,
            json.dumps(result_json or _RESULT),
            finished_minutes_ago,
        )


async def _insert_evidence(
    pool: Any,
    run_id: uuid.UUID,
    session_id: uuid.UUID,
    ordinal: int,
    *,
    minutes_ago: int,
    revision: str = EVIDENCE_SCHEMA_REVISION,
    payload: bytes | None = None,
) -> None:
    payload = _payload(revision=revision) if payload is None else payload
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO dlightrag_answer_evidence (
                owner_id, run_id, session_id, intent_id, result_ordinal,
                content_digest, locator_digest, content, locator, created_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, '{}'::bytea,
                      NOW() - make_interval(mins => $9::int))
            """,
            _OWNER,
            run_id,
            session_id,
            uuid.uuid7(),
            ordinal,
            "a" * 64,
            "b" * 64,
            payload,
            minutes_ago,
        )


async def _rows(pool: Any, run_id: uuid.UUID) -> list[Any]:
    async with pool.acquire() as conn:
        return list(
            await conn.fetch(
                "SELECT result_ordinal, content, content_slimmed"
                " FROM dlightrag_answer_evidence"
                " WHERE owner_id = $1 AND run_id = $2 ORDER BY created_at",
                _OWNER,
                run_id,
            )
        )


async def test_a_finished_run_keeps_the_newest_row_and_the_cited_passage(pool: Any) -> None:
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, run_id, session_id, ordinal, minutes_ago=minutes_ago)

    assert await store.compact_evidence_logs() == 1

    rows = await _rows(pool, run_id)
    newest = rows[-1]
    assert newest["content_slimmed"] is False
    for row in rows[:-1]:
        assert row["content_slimmed"] is True
        cited, uncited = json.loads(bytes(row["content"]))["passages"]
        assert cited["text"] == "the passage the answer stands on"
        assert uncited["text"] == ""
        assert uncited["source"]["metadata"] == {
            "title": "other.pdf",
            "source_uri": "https://example.com/other.pdf",
        }
        assert uncited["chunk_id"] == "chunk-uncited"

    # A compacted Run is no longer a candidate, so draining is finite.
    assert await store.compact_evidence_logs() == 0


async def test_a_run_inside_the_grace_period_is_left_whole(pool: Any) -> None:
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=1)
    await _insert_evidence(pool, run_id, session_id, 0, minutes_ago=30)
    await _insert_evidence(pool, run_id, session_id, 1, minutes_ago=20)

    assert await store.compact_evidence_logs() == 0

    assert all(not row["content_slimmed"] for row in await _rows(pool, run_id))


async def test_a_run_that_cited_nothing_keeps_only_its_newest_row_whole(pool: Any) -> None:
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    async with pool.acquire() as conn:
        await conn.execute(
            'UPDATE dlightrag_runs SET result_json = \'{"status": "cancelled"}\'::jsonb'
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            run_id,
        )
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, run_id, session_id, ordinal, minutes_ago=minutes_ago)

    assert await store.compact_evidence_logs() == 1

    rows = await _rows(pool, run_id)
    assert rows[-1]["content_slimmed"] is False
    for row in rows[:-1]:
        document = json.loads(bytes(row["content"]))
        assert all(passage["text"] == "" for passage in document["passages"])


async def _compact_and_read(
    pool: Any,
    store: PGRunStore,
    run_id: uuid.UUID,
    *sessions: tuple[uuid.UUID, bytes],
) -> dict[uuid.UUID, dict[str, str]]:
    """Write two rows for each session (the older one is compacted), compact, and read back what
    each older row kept: the text of every passage by chunk id."""
    for session_id, payload in sessions:
        for ordinal, minutes_ago in enumerate((30, 10)):
            await _insert_evidence(
                pool, run_id, session_id, ordinal, minutes_ago=minutes_ago, payload=payload
            )
    assert await store.compact_evidence_logs() == 1
    kept: dict[uuid.UUID, dict[str, str]] = {}
    async with pool.acquire() as conn:
        for session_id, _ in sessions:
            row = await conn.fetchrow(
                "SELECT content FROM dlightrag_answer_evidence WHERE owner_id = $1 AND run_id = $2"
                " AND session_id = $3 AND content_slimmed",
                _OWNER,
                run_id,
                session_id,
            )
            document = json.loads(bytes(row["content"]))
            kept[session_id] = {p["chunk_id"]: p["text"] for p in document["passages"]}
    return kept


async def test_a_cited_web_passage_keeps_its_text(pool: Any) -> None:
    """A web passage's producer id is a hash of its address, and no Run's source id is that."""
    hits = [
        WebSearchHit(url="https://example.com/a", title="A", text="the page the answer cites"),
        WebSearchHit(url="https://example.com/b", title="B", text="a page it never cites"),
    ]
    web = web_evidence(hits)
    cited, other = (item.chunk_id for item in web.items if isinstance(item, PassageItem))
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(
        pool,
        run_id,
        finished_minutes_ago=60,
        result_json={"sources": [{"id": "1", "cited_chunk_ids": [cited]}]},
    )

    kept = await _compact_and_read(pool, store, run_id, (session_id, _document(web)))

    assert kept[session_id] == {cited: "the page the answer cites", other: ""}


async def test_corpus_text_is_kept_by_what_was_cited_not_by_the_order_retrieval_numbered_it_in(
    pool: Any,
) -> None:
    """Retrieval numbers documents by frequency and the ledger by first appearance, so the document
    the answer cites as ``[1]`` is the one retrieval called ``2``."""
    corpus = admission(
        [
            _passage("chunk-x", reference_id="2", text="the document cited as [1]", file="x.pdf"),
            _passage("chunk-y", reference_id="1", text="the document never cited", file="y.pdf"),
        ]
    )
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(
        pool,
        run_id,
        finished_minutes_ago=60,
        result_json={"sources": [{"id": "1", "cited_chunk_ids": ["chunk-x"]}]},
    )

    kept = await _compact_and_read(pool, store, run_id, (session_id, _document(corpus)))

    assert kept[session_id] == {"chunk-x": "the document cited as [1]", "chunk-y": ""}


async def test_a_childs_rows_are_judged_by_what_the_parent_cited(pool: Any) -> None:
    """A Child numbers its documents on its own, and its source ids are no part of the parent's."""
    child = admission(
        [
            _passage("chunk-found", reference_id="1", text="what the Child found", file="a.pdf"),
            _passage(
                "chunk-dropped", reference_id="2", text="what the Child set aside", file="b.pdf"
            ),
        ]
    )
    parent = admission(
        [_passage("chunk-found", reference_id="7", text="what the Child found", file="a.pdf")]
    )
    store = await _store(pool)
    run_id, parent_session, child_session = uuid.uuid7(), uuid.uuid7(), uuid.uuid7()
    await _insert_run(
        pool,
        run_id,
        finished_minutes_ago=60,
        result_json={"sources": [{"id": "3", "cited_chunk_ids": ["chunk-found"]}]},
    )

    kept = await _compact_and_read(
        pool, store, run_id, (parent_session, _document(parent)), (child_session, _document(child))
    )

    assert kept[parent_session] == {"chunk-found": "what the Child found"}
    assert kept[child_session] == {"chunk-found": "what the Child found", "chunk-dropped": ""}


async def test_a_passage_only_a_published_artifact_cites_keeps_its_text(pool: Any) -> None:
    corpus = admission(
        [
            _passage("chunk-in-answer", reference_id="1", text="cited by the answer", file="a.pdf"),
            _passage("chunk-in-file", reference_id="2", text="cited by the Artifact", file="b.pdf"),
            _passage("chunk-neither", reference_id="3", text="cited by neither", file="c.pdf"),
        ]
    )
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(
        pool,
        run_id,
        finished_minutes_ago=60,
        result_json={
            "sources": [{"id": "1", "cited_chunk_ids": ["chunk-in-answer"]}],
            "artifact_sources": {"artifact-1": [{"id": "1", "cited_chunk_ids": ["chunk-in-file"]}]},
        },
    )

    kept = await _compact_and_read(pool, store, run_id, (session_id, _document(corpus)))

    assert kept[session_id] == {
        "chunk-in-answer": "cited by the answer",
        "chunk-in-file": "cited by the Artifact",
        "chunk-neither": "",
    }


async def test_a_slimmed_row_is_still_a_document_of_its_revision(pool: Any) -> None:
    """The text is emptied, not removed, so the codec that wrote the row can still read it."""
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, run_id, session_id, ordinal, minutes_ago=minutes_ago)

    assert await store.compact_evidence_logs() == 1

    older = (await _rows(pool, run_id))[0]
    assert older["content_slimmed"] is True
    restored = EvidenceLedger()
    restored.restore_ledger_state(json.loads(bytes(older["content"])))
    assert [passage.text for passage in restored.passages] == [
        "the passage the answer stands on",
        "",
    ]


async def test_a_ledger_with_a_graph_and_no_passage_is_compacted_without_failing_the_sweep(
    pool: Any,
) -> None:
    """An aggregate over no passages is NULL; written back as the row's content it would fail the
    statement and, with it, every later sweep."""
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 10)):
        await _insert_evidence(
            pool,
            run_id,
            session_id,
            ordinal,
            minutes_ago=minutes_ago,
            payload=_graph_only_payload(),
        )

    assert await store.compact_evidence_logs() == 1

    older, newest = await _rows(pool, run_id)
    assert older["content_slimmed"] is True and newest["content_slimmed"] is False
    document = json.loads(bytes(older["content"]))
    assert document["passages"] == []
    assert [item["row"]["entity_name"] for item in document["graph"]] == ["Ann"]
    assert await store.compact_evidence_logs() == 0


async def test_a_run_whose_evidence_is_of_another_revision_is_never_a_candidate(
    pool: Any,
) -> None:
    """Its rows are not ones this code can slim, and picking it first on every sweep would starve
    the Runs behind it; it is left whole and goes with its Run when retention deletes that."""
    store = await _store(pool)
    stale, current = uuid.uuid7(), uuid.uuid7()
    session_id = uuid.uuid7()
    await _insert_run(pool, stale, finished_minutes_ago=120)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(
            pool, stale, session_id, ordinal, minutes_ago=minutes_ago, revision="evidence-v0"
        )
    await _insert_run(pool, current, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, current, session_id, ordinal, minutes_ago=minutes_ago)

    assert await store.compact_evidence_logs() == 1
    assert await store.compact_evidence_logs() == 0

    assert all(not row["content_slimmed"] for row in await _rows(pool, stale))
    assert [row["content_slimmed"] for row in await _rows(pool, current)] == [True, True, False]


async def test_a_new_run_of_the_same_session_is_untouched_by_compaction(pool: Any) -> None:
    """Compaction is run-scoped: a conversation that is answering right now keeps its rows."""
    store = await _store(pool)
    finished, running = uuid.uuid7(), uuid.uuid7()
    session_id = uuid.uuid7()
    await _insert_run(pool, finished, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, finished, session_id, ordinal, minutes_ago=minutes_ago)
    # The live Run writes newer rows of the same Agent Session while compaction runs.
    await _insert_running_run(pool, running)
    for ordinal, minutes_ago in enumerate((1, 0)):
        await _insert_evidence(pool, running, session_id, ordinal, minutes_ago=minutes_ago)
    live_before = [bytes(row["content"]) for row in await _rows(pool, running)]

    assert await store.compact_evidence_logs() == 1

    # The finished Run's log compacted, newest row excepted, without regard to the live
    # Run's newer rows: reads are run-scoped, so each Run keeps what its own reader needs.
    own_rows = await _rows(pool, finished)
    assert own_rows[-1]["content_slimmed"] is False
    assert all(row["content_slimmed"] for row in own_rows[:-1])
    # The live Run's ledger is byte-for-byte what it wrote.
    assert [bytes(row["content"]) for row in await _rows(pool, running)] == live_before
    assert all(not row["content_slimmed"] for row in await _rows(pool, running))
    # A Run in progress is never a candidate, so it cannot be compacted mid-answer.
    assert await store.compact_evidence_logs() == 0


async def test_the_column_says_which_rows_lost_text_and_the_payload_is_the_document(
    pool: Any,
) -> None:
    """A SQL reader loads the payload straight from the row; the column marks its state."""
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    for ordinal, minutes_ago in enumerate((30, 20, 10)):
        await _insert_evidence(pool, run_id, session_id, ordinal, minutes_ago=minutes_ago)

    assert await store.compact_evidence_logs() == 1

    rows = await _rows(pool, run_id)
    newest, older = rows[-1], rows[0]
    assert newest["content_slimmed"] is False
    assert (
        json.loads(bytes(newest["content"]))["passages"][0]["text"]
        == "the passage the answer stands on"
    )
    assert older["content_slimmed"] is True
    cited, uncited = json.loads(bytes(older["content"]))["passages"]
    assert cited["text"] == "the passage the answer stands on"
    assert uncited["text"] == ""


async def _insert_child(pool: Any, run_id: uuid.UUID, child_session_id: uuid.UUID) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO dlightrag_answer_child_sessions (
                owner_id, run_id, child_session_id, parent_session_id, parent_call_id,
                status, depth, context_snapshot_json, host_state_json, fencing_epoch
            ) VALUES ($1, $2, $3, $4, $5, 'succeeded', 1, '{}'::jsonb, $6::jsonb, 0)
            """,
            _OWNER,
            run_id,
            child_session_id,
            uuid.uuid7(),
            "call-1",
            json.dumps({"sandbox": "live", "browser": {"page": "http://shop.example/details"}}),
        )
        await conn.execute(
            """
            INSERT INTO dlightrag_answer_child_operations (
                owner_id, run_id, child_session_id, operation_sequence, operation_id,
                idempotency_key, request_fingerprint, content, origin, status, outcome_json
            ) VALUES ($1, $2, $3, 1, $4, 'idem-1', $5, 'continue', 'user', 'succeeded',
                      $6::jsonb)
            """,
            _OWNER,
            run_id,
            child_session_id,
            uuid.uuid7(),
            "f" * 64,
            json.dumps({"receipt": "x" * 5000}),
        )


async def _child_state(pool: Any, run_id: uuid.UUID) -> tuple[Any, Any, Any]:
    async with pool.acquire() as conn:
        child = await conn.fetchrow(
            "SELECT host_state_json, status, usage_json"
            " FROM dlightrag_answer_child_sessions"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            run_id,
        )
        operation = await conn.fetchrow(
            "SELECT outcome_json, status, summary"
            " FROM dlightrag_answer_child_operations"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            run_id,
        )
    return child, operation, None


async def test_a_finished_run_gives_up_the_state_its_children_ran_on(pool: Any) -> None:
    """What a live Run's controls need is gone once no control can reach them again."""
    store = await _store(pool)
    run_id, child_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    await _insert_child(pool, run_id, child_id)

    assert await store.clear_finished_run_working_state() == 1

    child, operation, _ = await _child_state(pool, run_id)
    assert json.loads(child["host_state_json"]) == {}
    assert json.loads(operation["outcome_json"]) == {}
    # What a reader surfaces stays.
    assert child["status"] == "succeeded"
    assert operation["status"] == "succeeded"
    assert await store.clear_finished_run_working_state() == 0


async def test_a_live_run_keeps_the_state_its_children_run_on(pool: Any) -> None:
    store = await _store(pool)
    run_id, child_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    await _insert_child(pool, run_id, child_id)
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'running', finished_at = NULL,"
            " prepared_input_json = '{}'::jsonb"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            run_id,
        )

    assert await store.clear_finished_run_working_state() == 0

    child, operation, _ = await _child_state(pool, run_id)
    assert json.loads(child["host_state_json"]) != {}
    assert json.loads(operation["outcome_json"]) != {}


async def test_single_row_finished_runs_are_stamped_compacted_so_sweeps_do_not_rescan_forever(
    pool: Any,
) -> None:
    """A finished Run with only 1 evidence row leaves the unchecked compaction index after 1 pass."""
    store = await _store(pool)
    run_id, session_id = uuid.uuid7(), uuid.uuid7()
    await _insert_run(pool, run_id, finished_minutes_ago=60)
    await _insert_evidence(pool, run_id, session_id, 0, minutes_ago=30)

    # No rows were slimmed (the single row is newest and stays whole), so return count is 0,
    # yet evidence_compacted_at is stamped so future hourly sweeps skip this Run in O(1).
    assert await store.compact_evidence_logs() == 0
    async with pool.acquire() as conn:
        stamped = await conn.fetchval(
            "SELECT evidence_compacted_at FROM dlightrag_runs WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            run_id,
        )
    assert stamped is not None
    rows = await _rows(pool, run_id)
    assert len(rows) == 1 and rows[0]["content_slimmed"] is False
