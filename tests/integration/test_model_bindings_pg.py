# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Bindings in PostgreSQL: revisions that never change, a head created and moved by compare-
and-set, and the catalogue and the bindings each judged against the other's committed head."""

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import asyncpg
import pytest

from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
from dlightrag.adapters.postgres.model_catalogue import PGModelCatalogueStore
from dlightrag.adapters.postgres.model_connections import PGModelConnectionsStore
from dlightrag.application.model_catalogue.service import (
    ModelCatalogueAdmin,
    ModelCatalogueValidationError,
)
from dlightrag.application.model_connections.apply import ModelsApplier
from dlightrag.application.model_connections.audit import BINDINGS_SUBJECT, AuditEntry
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.checks import ConnectionChecker
from dlightrag.application.model_connections.embedding import EmbeddingGuard
from dlightrag.application.model_connections.models import ModelConnectionInUseError
from dlightrag.application.model_connections.publication import (
    ModelBindingsAdmin,
    ModelBindingsRejected,
)
from dlightrag.application.model_connections.registry import ModelBindingsRegistry
from dlightrag.application.model_connections.seed import SEED_FILE, ModelSeed
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.engine.ai.catalog import (
    ModelCatalogue,
    catalogue_overlay_revision,
)
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.endpoint_policy import EndpointPolicy
from tests.support.model_connections import (
    MemoryHeldEmbeddings,
    bindings_document,
    fake_providers,
    ring,
    secret,
    seed_text,
    until,
)
from tests.support.pg import PG_CONN_KWARGS, drop_database, notification_hub, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

CHAT, VOYAGE, EXA = (f"5f0d6f4e-8c0d-4a38-9b0e-3a1f2c0c9c{n}" for n in (11, 12, 13))


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    database = f"dlightrag_model_bindings_{uuid.uuid4().hex[:12]}"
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


@pytest.fixture
async def hub(pool: Any) -> AsyncIterator[PGNotificationHub]:
    async with notification_hub(pool) as notifications:
        yield notifications


def document(**default_options: Any) -> ModelBindings:
    stated = bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA)
    stated["chat"]["default"].update(default_options)
    return ModelBindings.model_validate(stated)


def audit(
    bindings: ModelBindings,
    *,
    expected: str | None,
    actor: str,
    action: Literal["publish", "restore"] = "publish",
) -> AuditEntry:
    return AuditEntry(
        at=datetime.now(UTC),
        actor=actor,
        action=action,
        subject=BINDINGS_SUBJECT,
        from_revision=expected,
        to_revision=bindings.revision,
    )


async def publish(
    store: PGModelBindingsStore,
    bindings: ModelBindings,
    *,
    expected: str | None,
    actor: str,
    **kwargs: Any,
) -> bool:
    return await store.publish(
        expected_revision=expected,
        document=bindings,
        audit=audit(bindings, expected=expected, actor=actor, **kwargs),
        check_committed=lambda _committed: None,
    )


async def store_of(pool: Any) -> PGModelBindingsStore:
    # A publication is audited and judged against the catalogue's head, so both scopes exist.
    await PGModelConnectionsStore(pool=pool).initialize(validate_only=False)
    catalogue = PGModelCatalogueStore(initial_revision=catalogue_overlay_revision(()), pool=pool)
    await catalogue.initialize(validate_only=False)
    store = PGModelBindingsStore(pool=pool)
    await store.initialize(validate_only=False)
    return store


async def count(pool: Any, table: str) -> int:
    async with pool.acquire() as conn:
        return await conn.fetchval(f"SELECT count(*) FROM {table}")  # noqa: S608 - a fixed table name


async def test_the_first_publication_creates_the_head_and_a_stale_one_changes_nothing(
    pool: Any,
) -> None:
    store = await store_of(pool)
    first, second, third = document(), document(temperature=0.5), document(temperature=0.7)
    assert await store.head_revision() is None

    assert await publish(store, first, expected=None, actor="a")
    assert not await publish(store, second, expected=None, actor="b")
    assert await publish(store, second, expected=first.revision, actor="c")
    assert not await publish(store, third, expected=first.revision, actor="d")

    assert await store.head_revision() == second.revision
    assert await store.revision(third.revision) is None
    stored = await store.revision(second.revision)
    assert stored is not None and stored.document == second
    assert (stored.parent_revision, stored.published_by) == (first.revision, "c")
    assert await count(pool, "dlightrag_model_config_audit") == 2
    assert [item.revision for item in await store.revisions(limit=10)] == [
        second.revision,
        first.revision,
    ]


async def test_a_restored_revision_keeps_the_row_it_was_first_written_with(pool: Any) -> None:
    store = await store_of(pool)
    first, second = document(), document(temperature=0.5)
    await publish(store, first, expected=None, actor="first-admin")
    written = await store.revision(first.revision)
    await publish(store, second, expected=first.revision, actor="admin")

    assert await publish(store, first, expected=second.revision, actor="restorer", action="restore")

    assert await store.head_revision() == first.revision
    assert await store.revision(first.revision) == written
    assert await count(pool, "dlightrag_model_bindings_revisions") == 2


async def test_a_refused_publication_rolls_back_its_revision_and_its_audit_row(pool: Any) -> None:
    store = await store_of(pool)
    bindings = document()

    def refuse(_committed: object) -> None:
        raise RuntimeError("the catalogue says no")

    with pytest.raises(RuntimeError, match="says no"):
        await store.publish(
            expected_revision=None,
            document=bindings,
            audit=audit(bindings, expected=None, actor="a"),
            check_committed=refuse,
        )

    assert await store.head_revision() is None
    assert await count(pool, "dlightrag_model_bindings_revisions") == 0
    assert await count(pool, "dlightrag_model_config_audit") == 0


class Stack:
    """Every store on one database, and the services of two processes that disagree about the
    catalogue: ``seen`` is the one the bindings' publisher has in memory."""

    def __init__(self, pool: Any, notifications: PGNotificationHub) -> None:
        self.connections_store = PGModelConnectionsStore(pool=pool, notifications=notifications)
        self.bindings_store = PGModelBindingsStore(pool=pool, notifications=notifications)
        self.registry = ModelBindingsRegistry(
            bindings=self.bindings_store,
            connections=self.connections_store,
            cipher=ring("old", "old"),
        )
        checker = ConnectionChecker(scheduler=ModelScheduler(max_concurrency=4))
        self.service = ModelConnections(
            store=self.connections_store,
            cipher=ring("old", "old"),
            endpoint_policy=EndpointPolicy(),
            checker=checker,
            head_uses=self.registry.uses_of,
        )
        empty = (catalogue_overlay_revision(()), ())
        self.seen = ModelCatalogue(builtin_revision=empty[0], builtin_entries=empty[1])
        self.admin = ModelBindingsAdmin(
            store=self.bindings_store,
            registry=self.registry,
            connections=self.service,
            checker=checker,
            catalogue=self.seen,
            embedding_guard=EmbeddingGuard(MemoryHeldEmbeddings()),
            browser_enabled=lambda: True,
        )
        self.applier = ModelsApplier(
            connections=self.service, registry=self.registry, bindings=self.admin
        )
        self.catalogue = ModelCatalogueAdmin(
            store=PGModelCatalogueStore(
                initial_revision=catalogue_overlay_revision(()),
                pool=pool,
                notifications=notifications,
            ),
            configured_models=lambda: (),
            catalogue=ModelCatalogue(builtin_revision=empty[0], builtin_entries=empty[1]),
        )

    async def start(self) -> Stack:
        await self.catalogue.start()
        await self.service.start()
        await self.registry.start()
        return self

    def seed(self, path: Path) -> ModelSeed:
        return ModelSeed(
            path=path, store=self.bindings_store, registry=self.registry, applier=self.applier
        )

    async def create_connections(self) -> ModelBindings:
        ids: dict[str, str] = {}
        for name, key in (("chat", "sk-chat"), ("voyage", "sk-voyage"), ("exa", "sk-exa")):
            view = await self.service.create(
                name=name, base_url=None, secret=secret(key), actor="a"
            )
            ids[name] = view.connection_id
        stated = bindings_document(chat=ids["chat"], voyage=ids["voyage"], exa=ids["exa"])
        stated["chat"]["default"]["reasoning"] = "off"
        return ModelBindings.model_validate(stated)


def entry_without_off() -> dict[str, Any]:
    levels = {"off": None, "minimal": None, "low": "low", "medium": None}
    levels |= {"high": "high", "xhigh": None, "max": None}
    return {
        "provider": "openai",
        "model": "chat-model",
        "base_url": None,
        "profile": {
            "context_window_tokens": 100_000,
            "max_input_tokens": None,
            "max_output_tokens": 10_000,
            "supports_images": False,
            "reasoning": {"format": "openrouter", "levels": levels},
        },
    }


async def test_a_catalogue_that_would_break_the_published_bindings_is_refused(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    stack = await Stack(pool, hub).start()
    await stack.admin.publish(await stack.create_connections(), expected_revision=None, actor="a")
    before = stack.catalogue.revision

    with pytest.raises(ModelCatalogueValidationError, match="would break configured model"):
        await stack.catalogue.upsert(entry_without_off(), expected_revision=before, actor="a")

    assert stack.catalogue.revision == before
    async with pool.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_model_config_audit WHERE action = 'catalogue'"
            )
            == 0
        )


async def test_bindings_that_the_catalogue_committed_meanwhile_would_break_are_refused(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    stack = await Stack(pool, hub).start()
    bindings = await stack.create_connections()
    # Another process published this overlay; this one has not heard of it yet.
    await stack.catalogue.upsert(
        entry_without_off(), expected_revision=stack.catalogue.revision, actor="other"
    )

    with pytest.raises(ModelBindingsRejected) as refused:
        await stack.admin.publish(bindings, expected_revision=None, actor="a")

    assert [(item.where, item.step) for item in refused.value.items] == [
        ("chat.default", "catalogue")
    ]
    assert await stack.bindings_store.head_revision() is None
    assert await count(pool, "dlightrag_model_bindings_revisions") == 0


async def test_a_publication_and_a_rotation_reach_another_processes_registry(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    writer = await Stack(pool, hub).start()
    bindings = await writer.create_connections()
    other = await Stack(pool, hub).start()
    assert other.registry.head() is None

    await writer.admin.publish(bindings, expected_revision=None, actor="a")
    await until(lambda: other.registry.head() is not None)
    chat = str(bindings.chat.default.connection)
    before = (await other.registry.open_connection(chat)).secret.keys[0]
    await writer.service.rotate(chat, secret=secret("sk-rotated"), use=None, actor="a")

    async with asyncio.timeout(5):
        while (await other.registry.open_connection(chat)).secret.keys[0] == before:
            await asyncio.sleep(0.01)
    await other.registry.aclose()


@pytest.mark.parametrize(
    "option", [{"temperature": -0.0}, {"model_kwargs": {"extra_body": {"limit": 1e22}}}]
)
async def test_a_number_postgresql_would_read_back_as_another_never_moves_the_head(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch, option: dict[str, Any]
) -> None:
    fake_providers(monkeypatch)
    stack = await Stack(pool, hub).start()
    stated = (await stack.create_connections()).model_dump(mode="json")
    stated["chat"]["default"].update(option)

    with pytest.raises(ModelBindingsRejected) as refused:
        await stack.admin.publish(
            ModelBindings.model_validate(stated), expected_revision=None, actor="a"
        )

    assert [item.where for item in refused.value.items] == ["document"]
    assert await stack.bindings_store.head_revision() is None
    assert await count(pool, "dlightrag_model_bindings_revisions") == 0


async def test_a_connection_the_head_calls_is_not_retired_even_by_a_process_that_has_not_heard(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    stack = await Stack(pool, hub).start()
    bindings = await stack.create_connections()
    await stack.admin.publish(bindings, expected_revision=None, actor="a")
    chat = str(bindings.chat.default.connection)
    uninformed = ModelConnections(
        store=stack.connections_store,
        cipher=ring("old", "old"),
        endpoint_policy=EndpointPolicy(),
        checker=ConnectionChecker(scheduler=ModelScheduler(max_concurrency=4)),
        head_uses=lambda _connection_id: (),
    )

    with pytest.raises(ModelConnectionInUseError):
        await uninformed.retire(chat, actor="a")

    assert (await stack.service.read(chat)).state == "active"


async def test_a_retirement_reaches_another_processes_registry(
    pool: Any, hub: PGNotificationHub
) -> None:
    writer = await Stack(pool, hub).start()
    other = await Stack(pool, hub).start()
    spare = (
        await writer.service.create(name="spare", base_url=None, secret=secret("sk"), actor="a")
    ).connection_id
    assert (await other.registry.open_connection(spare)).stored.state == "active"

    await writer.service.retire(spare, actor="a")

    async with asyncio.timeout(5):
        while (await other.registry.open_connection(spare)).stored.state != "retired":
            await asyncio.sleep(0.01)


async def test_a_last_check_this_release_cannot_read_does_not_keep_the_other_keys_from_landing(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    stack = await Stack(pool, hub).start()
    bindings = await stack.create_connections()
    await stack.admin.publish(bindings, expected_revision=None, actor="a")
    resolved = await stack.registry.at(bindings.revision)
    chat, exa = str(bindings.chat.default.connection), str(bindings.web.search[0].connection)
    # An older process in a rolling deploy meets a last check that a newer release wrote.
    async with pool.acquire() as conn:
        await conn.execute(
            """UPDATE dlightrag_model_connections SET last_check = '{"outcome": "later"}'
            WHERE connection_id = $1::uuid""",
            exa,
        )

    await stack.service.rotate(chat, secret=secret("sk-rotated"), use=None, actor="a")

    await until(lambda: resolved.chat("default").api_key == "sk-rotated")
    assert [item.account().keys for item in resolved.web_search()] == [("sk-exa",)]
    await stack.registry.aclose()


async def plant_head(
    pool: Any, bindings: ModelBindings, edit: Callable[[dict[str, Any]], object]
) -> str:
    """Store the published text as an older release wrote it, edited, as its own revision and the
    head: what a release that adds or removes an option meets on upgrade."""
    stored = json.loads(bindings.canonical_json())
    edit(stored)
    text = json.dumps(stored, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    revision = f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_model_bindings_revisions VALUES ($1, $2::jsonb, NULL, now(), 'old')",
            revision,
            text,
        )
        await conn.execute(
            "INSERT INTO dlightrag_model_bindings_head (singleton, revision, updated_by) "
            "VALUES (TRUE, $1, 'old') ON CONFLICT (singleton) DO UPDATE SET revision = $1",
            revision,
        )
    return revision


async def test_a_head_that_lacks_an_option_added_since_is_read_with_its_default_under_its_own_revision(
    pool: Any, hub: PGNotificationHub
) -> None:
    first = await Stack(pool, hub).start()
    bindings = await first.create_connections()
    revision = await plant_head(
        pool, bindings, lambda stored: stored["chat"]["default"].pop("timeout")
    )

    restarted = await Stack(pool, hub).start()

    head = restarted.registry.head()
    assert restarted.registry.head_state == "ready" and head is not None
    assert head.revision == revision and head.document.chat.default.timeout == 240.0


async def test_a_head_that_carries_an_option_removed_since_does_not_stop_the_deployment_or_its_recovery(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_providers(monkeypatch)
    first = await Stack(pool, hub).start()
    bindings = await first.create_connections()
    revision = await plant_head(
        pool, bindings, lambda stored: stored["chat"]["default"].update(removed_option=1)
    )

    restarted = await Stack(pool, hub).start()

    assert (restarted.registry.head_state, restarted.registry.head_revision) == (
        "unreadable",
        revision,
    )
    # Neither a catalogue edit nor a publication over the head waits for it to be readable.
    await restarted.catalogue.upsert(
        {**entry_without_off(), "model": "unrelated-model"},
        expected_revision=restarted.catalogue.revision,
        actor="a",
    )
    await restarted.admin.publish(bindings, expected_revision=revision, actor="a")
    assert restarted.registry.head_state == "ready"
    assert await restarted.bindings_store.head_revision() == bindings.revision


async def test_of_writers_starting_together_one_applies_the_seed(
    pool: Any, hub: PGNotificationHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_providers(monkeypatch)
    first, second = await Stack(pool, hub).start(), await Stack(pool, hub).start()
    path = tmp_path / SEED_FILE
    path.write_text(seed_text(), encoding="utf-8")

    results = await asyncio.gather(first.seed(path).apply(), second.seed(path).apply())

    assert results == [(), ()] and not path.exists()
    assert await count(pool, "dlightrag_model_connections") == 3
    assert await count(pool, "dlightrag_model_bindings_revisions") == 1
    async with pool.acquire() as conn:
        published = await conn.fetch(
            "SELECT actor FROM dlightrag_model_config_audit WHERE action = 'publish'"
        )
    assert [row["actor"] for row in published] == ["seed"]


async def test_delete_and_prune_protect_head_and_in_flight_runs_in_postgresql(pool: Any) -> None:
    store = await store_of(pool)
    first, second, third = document(), document(temperature=0.5), document(temperature=0.7)
    assert await publish(store, first, expected=None, actor="a")
    assert await publish(store, second, expected=first.revision, actor="a")
    assert await publish(store, third, expected=second.revision, actor="a")

    # Install a minimal dlightrag_runs table with one running Run pinning `second`
    # and one succeeded Run (prepared_input_json NULL) to prove only active Runs block removal.
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE dlightrag_runs (
                run_id UUID PRIMARY KEY,
                status TEXT NOT NULL,
                prepared_input_json JSONB
            )
            """
        )
        await conn.execute(
            "INSERT INTO dlightrag_runs (run_id, status, prepared_input_json) VALUES ($1, 'running', $2::jsonb)",
            uuid.uuid4(),
            json.dumps({"model_bindings_revision": second.revision}),
        )
        await conn.execute(
            "INSERT INTO dlightrag_runs (run_id, status, prepared_input_json) VALUES ($1, 'succeeded', NULL)",
            uuid.uuid4(),
        )

    now = datetime.now(UTC)
    assert await store.delete_revision(third.revision, actor="admin", at=now) == (
        "active_head",
        third.revision,
    )
    assert await store.delete_revision(second.revision, actor="admin", at=now) == (
        "pinned_by_run",
        third.revision,
    )

    pruned, head = await store.prune_revisions(actor="admin", at=now)
    assert head == third.revision
    assert pruned.deleted == (first.revision,)
    assert pruned.kept_in_use == 1
    assert [item.revision for item in await store.revisions(limit=10)] == [
        third.revision,
        second.revision,
    ]

    # Once the in-flight Run settles, `second` can be deleted cleanly.
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'succeeded', prepared_input_json = NULL"
        )
    assert await store.delete_revision(second.revision, actor="admin", at=now) == (
        "deleted",
        third.revision,
    )
    assert [item.revision for item in await store.revisions(limit=10)] == [third.revision]
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT action, from_revision, to_revision FROM dlightrag_model_config_audit "
            "WHERE action IN ('delete', 'prune') ORDER BY audit_id"
        )
    assert [(r["action"], r["from_revision"], r["to_revision"]) for r in rows] == [
        ("prune", first.revision, third.revision),
        ("delete", second.revision, third.revision),
    ]
