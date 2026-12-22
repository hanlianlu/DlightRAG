# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Connections without a database or a provider: the store in memory, and fake adapters.

The store keeps the contract the PostgreSQL one does, which its integration tests pin: a change
that is compared with what the caller read answers ``None`` when it no longer holds, a rotation
and a revocation move the version, and every change leaves an audit entry.
"""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from dlightrag.application.model_connections import checks
from dlightrag.application.model_connections.audit import BINDINGS_SUBJECT, AuditEntry
from dlightrag.application.model_connections.bindings import (
    ModelBindings,
    ModelBindingsSchemaError,
)
from dlightrag.application.model_connections.bindings_store import (
    CommittedState,
    DeleteRevisionOutcome,
    PruneRevisionsResult,
    PublishedBindings,
    RevisionSummary,
)
from dlightrag.application.model_connections.checks import (
    CHECK_TIMEOUT_SECONDS,
    ConnectionChecker,
)
from dlightrag.application.model_connections.embedding import CorpusEmbedding, EmbeddingGuard
from dlightrag.application.model_connections.models import (
    ConnectionAccess,
    LastCheck,
    SealedModelConnection,
    StoredModelConnection,
)
from dlightrag.application.model_connections.publication import ModelBindingsAdmin
from dlightrag.application.model_connections.registry import ModelBindingsRegistry
from dlightrag.application.model_connections.secret import ConnectionSecret, SealedSecret
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.engine.ai.bindings import BindingsSource, WebAccount, WebPosition, WebStep
from dlightrag.engine.ai.catalog import MODEL_CATALOGUE, ModelCatalogue
from dlightrag.engine.ai.embedding import create_embedding_model
from dlightrag.engine.ai.embedding_clients import EmbeddingClients
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import (
    ChatModelSelector,
    EmbeddingSettings,
    ModelSettings,
    RerankSettings,
)
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.credential_cipher import KEYRING_FILE, CredentialCipher
from dlightrag.engine.endpoint_policy import EndpointPolicy
from dlightrag.engine.rag.lightrag.models import LightRagModels
from dlightrag.engine.web_sources.contracts import (
    WebExtractResult,
    WebSearchRequest,
    WebSearchResult,
)
from dlightrag.engine.web_sources.providers import WebProvider

KEYS = {
    "old": "YWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWFhYWE=",
    "new": "YmJiYmJiYmJiYmJiYmJiYmJiYmJiYmJiYmJiYmJiYmI=",
    "gone": "Y2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2M=",
}


def ring(active: str, *keys: str) -> CredentialCipher:
    """A deployment key ring holding ``keys``, sealing under ``active``."""
    return CredentialCipher(
        SecretStr(json.dumps({"active": active, "keys": {key: KEYS[key] for key in keys}}))
    )


async def until(condition: Callable[[], bool], seconds: float = 5) -> None:
    """Wait for ``condition``, which something in the background is to make true."""
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


class MemoryModelConnectionsStore:
    def __init__(self) -> None:
        self.rows: dict[str, StoredModelConnection] = {}
        self.secrets: dict[str, SealedSecret] = {}
        self.audit: list[AuditEntry] = []
        self.notified: list[str] = []
        self.listener: Callable[[], Awaitable[None]] | None = None

    async def initialize(self, *, validate_only: bool) -> None:
        del validate_only

    async def connections(self) -> tuple[StoredModelConnection, ...]:
        return tuple(sorted(self.rows.values(), key=lambda row: row.created_at))

    async def connection(self, connection_id: str) -> StoredModelConnection | None:
        return self.rows.get(connection_id)

    async def sealed(self, connection_id: str) -> SealedModelConnection | None:
        row, secret = self.rows.get(connection_id), self.secrets.get(connection_id)
        if row is None or secret is None:
            return None
        return SealedModelConnection(
            connection_id, row.secret_version, secret.key_id, secret.envelope
        )

    async def access(self, connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        found: dict[str, ConnectionAccess] = {}
        for connection_id in connection_ids:
            row, secret = self.rows.get(connection_id), self.secrets.get(connection_id)
            if row is not None:
                envelope = None if secret is None else secret.envelope
                found[connection_id] = ConnectionAccess(
                    connection_id, row.base_url, row.state, row.secret_version, envelope
                )
        return found

    async def create(
        self, connection: StoredModelConnection, secret: SealedSecret, *, audit: AuditEntry
    ) -> None:
        self.rows[connection.connection_id] = connection
        self.secrets[connection.connection_id] = secret
        self.audit.append(audit)
        self.notified.append(connection.connection_id)

    async def rename(
        self, connection_id: str, *, name: str, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None:
        return self._change(connection_id, audit, name=name, updated_at=at, updated_by=actor)

    async def rotate(
        self,
        connection_id: str,
        *,
        expected_version: int,
        secret: SealedSecret,
        key_tag: str,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        row = self.rows.get(connection_id)
        if row is None or row.state != "active" or row.secret_version != expected_version:
            return None
        self.secrets[connection_id] = secret
        self.notified.append(connection_id)
        return self._change(
            connection_id,
            audit,
            secret_version=expected_version + 1,
            key_tag=key_tag,
            last_check=None,
            updated_at=at,
            updated_by=actor,
        )

    async def retire(
        self, connection_id: str, *, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None:
        row = self.rows.get(connection_id)
        if row is None or row.state != "active":
            return None
        return self._change(connection_id, audit, state="retired", updated_at=at, updated_by=actor)

    async def revoke(
        self,
        connection_id: str,
        *,
        expected_version: int,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        row = self.rows.get(connection_id)
        if row is None or row.state == "revoked" or row.secret_version != expected_version:
            return None
        del self.secrets[connection_id]
        self.notified.append(connection_id)
        return self._change(
            connection_id,
            audit,
            state="revoked",
            secret_version=expected_version + 1,
            key_tag=None,
            last_check=None,
            updated_at=at,
            updated_by=actor,
        )

    async def record_check(
        self, connection_id: str, *, secret_version: int, check: LastCheck, audit: AuditEntry
    ) -> StoredModelConnection | None:
        row = self.rows.get(connection_id)
        if row is None or row.state != "active" or row.secret_version != secret_version:
            return None
        return self._change(connection_id, audit, last_check=check)

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> tuple[SealedModelConnection, ...]:
        found = [
            SealedModelConnection(
                connection_id,
                self.rows[connection_id].secret_version,
                secret.key_id,
                secret.envelope,
            )
            for connection_id, secret in sorted(self.secrets.items())
            if secret.key_id in key_ids and (after is None or (connection_id,) > after)
        ]
        return tuple(found[:limit])

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        self.listener = on_change

    async def aclose(self) -> None:
        self.listener = None

    async def reseal(self, record: SealedModelConnection, /, *, key_id: str, envelope: str) -> bool:
        secret = self.secrets.get(record.connection_id)
        row = self.rows.get(record.connection_id)
        if (
            secret is None
            or row is None
            or row.secret_version != record.secret_version
            or secret.envelope != record.envelope
        ):
            return False
        self.secrets[record.connection_id] = SealedSecret(key_id, envelope)
        return True

    def _change(
        self, connection_id: str, audit: AuditEntry, **changes: Any
    ) -> StoredModelConnection | None:
        row = self.rows.get(connection_id)
        if row is None:
            return None
        self.rows[connection_id] = replace(row, **changes)
        self.audit.append(audit)
        return self.rows[connection_id]


@dataclass
class ProviderCalls:
    """What the production adapters were built with and asked, and how the fake provider answers."""

    chat: list[tuple[Any, dict[str, Any]]]
    embeddings: list[Any]
    reranks: list[Any]
    web: list[tuple[str, str]]
    #: What the provider does to the next call: raise it, or answer.
    fail_with: BaseException | None = None
    embedding_size: int | None = None
    rerank_scores: int = 2
    #: When set, every Web call waits at it, so a check that asks one key at a time never passes.
    web_gate: asyncio.Barrier | None = None


def fake_providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    """Answer every adapter a check builds, recording how it was built and called."""
    calls = ProviderCalls(chat=[], embeddings=[], reranks=[], web=[])

    class FakeCompletion:
        def __init__(self, settings: Any, **_: Any) -> None:
            self.settings = settings

        async def __call__(self, messages: Any, **kwargs: Any) -> str:
            calls.chat.append((self.settings, kwargs))
            if calls.fail_with is not None:
                raise calls.fail_with
            return "{}"

        async def aclose(self) -> None:
            return None

    class FakeEmbedder:
        def __init__(self, settings: Any) -> None:
            self.settings = settings

        async def embed_text(self, text: str) -> list[float]:
            calls.embeddings.append(self.settings)
            if calls.fail_with is not None:
                raise calls.fail_with
            return [0.0] * (calls.embedding_size or self.settings.dim)

        async def aclose(self) -> None:
            return None

    class FakeReranker:
        def __init__(self, settings: Any) -> None:
            self.settings = settings

        async def score(self, query: str, documents: list[Any], *, top_n: int) -> list[Any]:
            calls.reranks.append(self.settings)
            if calls.fail_with is not None:
                raise calls.fail_with
            return [
                {"index": index, "relevance_score": 0.5} for index in range(calls.rerank_scores)
            ]

        async def aclose(self) -> None:
            return None

    class FakeWebSource:
        def __init__(self, adapter: str, key: str) -> None:
            self.adapter, self.key = adapter, key

        async def search(self, request: WebSearchRequest) -> WebSearchResult:
            calls.web.append((self.adapter, self.key))
            if calls.web_gate is not None:
                await calls.web_gate.wait()
            if calls.fail_with is not None:
                raise calls.fail_with
            return WebSearchResult(hits=())

        async def extract(self, url: str) -> WebExtractResult:
            raise NotImplementedError

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(checks, "CompletionModel", FakeCompletion)
    monkeypatch.setattr(
        checks, "create_embedding_model", lambda settings, **_: FakeEmbedder(settings)
    )
    monkeypatch.setattr(checks, "create_rerank_model", lambda settings, **_: FakeReranker(settings))
    monkeypatch.setattr(
        checks,
        "WEB_PROVIDERS",
        {
            name: WebProvider(lambda key, name=name: FakeWebSource(name, key), provider.host)
            for name, provider in checks.WEB_PROVIDERS.items()
        },
    )
    return calls


class MemoryModelBindingsStore:
    """Model Bindings revisions in memory, with the contract the PostgreSQL store's tests pin: a
    publication that does not find the head where it was read changes nothing, and the catalogue is
    judged inside it."""

    def __init__(self, connections: MemoryModelConnectionsStore) -> None:
        self.connections = connections
        self.published: dict[str, PublishedBindings] = {}
        #: Revisions this release cannot read, as the PostgreSQL store reports one that no longer fits.
        self.unreadable: set[str] = set()
        #: Revisions pinned by simulated in-flight Runs, which cannot be deleted or pruned.
        self.pinned_revisions: set[str] = set()
        self.head: str | None = None
        self.audit: list[AuditEntry] = []
        #: The catalogue overlay as committed, which a publication is checked against.
        self.overlay: object = []
        self.listener: Callable[[], Awaitable[None]] | None = None
        self.seed_lock = asyncio.Lock()

    async def initialize(self, *, validate_only: bool) -> None:
        del validate_only

    async def head_revision(self) -> str | None:
        return self.head

    async def revision(self, revision: str) -> PublishedBindings | None:
        if revision in self.unreadable:
            raise ModelBindingsSchemaError(f"Model Bindings {revision} cannot be read")
        return self.published.get(revision)

    async def revisions(self, *, limit: int) -> tuple[RevisionSummary, ...]:
        found = sorted(self.published.values(), key=lambda item: item.published_at, reverse=True)
        return tuple(
            RevisionSummary(
                item.revision, item.parent_revision, item.published_at, item.published_by
            )
            for item in found[:limit]
        )

    async def publish(
        self,
        *,
        expected_revision: str | None,
        document: ModelBindings,
        audit: AuditEntry,
        check_committed: Callable[[CommittedState], None],
    ) -> bool:
        if expected_revision != self.head:
            return False
        states = {
            connection_id: self.connections.rows[connection_id].state
            for connection_id in document.connection_ids()
            if connection_id in self.connections.rows
        }
        check_committed(CommittedState(self.overlay, states))
        self.published.setdefault(
            document.revision,
            PublishedBindings(
                document.revision, document, expected_revision, audit.at, audit.actor
            ),
        )
        self.head = document.revision
        self.audit.append(audit)
        return True

    async def delete_revision(
        self, revision: str, *, actor: str, at: datetime
    ) -> tuple[DeleteRevisionOutcome, str | None]:
        if revision not in self.published:
            return "not_found", self.head
        if revision == self.head:
            return "active_head", self.head
        if revision in self.pinned_revisions:
            return "pinned_by_run", self.head
        del self.published[revision]
        self.audit.append(
            AuditEntry(
                at=at,
                actor=actor,
                action="delete",
                subject=BINDINGS_SUBJECT,
                from_revision=revision,
                to_revision=self.head,
            )
        )
        return "deleted", self.head

    async def prune_revisions(
        self, *, actor: str, at: datetime
    ) -> tuple[PruneRevisionsResult, str | None]:
        found = sorted(self.published.values(), key=lambda item: item.published_at, reverse=True)
        candidates = [item.revision for item in found if item.revision != self.head]
        removable = [rev for rev in candidates if rev not in self.pinned_revisions]
        kept_in_use = len(candidates) - len(removable)
        for rev in removable:
            del self.published[rev]
            self.audit.append(
                AuditEntry(
                    at=at,
                    actor=actor,
                    action="prune",
                    subject=BINDINGS_SUBJECT,
                    from_revision=rev,
                    to_revision=self.head,
                )
            )
        return PruneRevisionsResult(deleted=tuple(removable), kept_in_use=kept_in_use), self.head

    async def exclusive_seed[T](self, apply: Callable[[], Awaitable[T]]) -> T:
        async with self.seed_lock:
            return await apply()

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        self.listener = on_change

    async def aclose(self) -> None:
        self.listener = None


class MemoryHeldEmbeddings:
    """What the stored vectors say they were made with, as a test states it."""

    def __init__(self) -> None:
        self.baselines: list[CorpusEmbedding] = []
        self.memory: int | None = None

    async def corpus(self) -> tuple[CorpusEmbedding, ...]:
        return tuple(self.baselines)

    async def memory_dimension(self) -> int | None:
        return self.memory


def bindings_document(*, chat: str, voyage: str, exa: str) -> dict[str, Any]:
    """A Model Bindings document as an administrator writes it: the options it leaves out are the
    engine's defaults, and ``inherit`` is said out loud."""
    return {
        "chat": {
            "default": {"connection": chat, "provider": "openai", "model": "chat-model"},
            "roles": {
                "extract": {
                    "connection": chat,
                    "provider": "openai",
                    "model": "chat-model",
                    "structured_output": "json_object",
                },
                "keyword": "inherit",
                "query": "inherit",
                "vlm": "inherit",
            },
        },
        "embedding": {"connection": voyage, "provider": "voyage", "model": "embed-model", "dim": 8},
        "rerank": {
            "enabled": True,
            "strategy": "voyage_reranker",
            "connection": voyage,
            "model": "rerank-model",
        },
        "web": {
            "search": [{"adapter": "exa", "connection": exa}],
            "extract": [{"adapter": "exa", "connection": exa}, {"adapter": "browser"}],
        },
    }


def seed_text(**secrets: Any) -> str:
    """The file the setup wizard writes: the document of `models apply`, with the keys inline."""
    return json.dumps(
        {
            "connections": [{"name": "chat", "headers": ["Authorization"]}, {"name": "voyage"}]
            + [{"name": "exa"}],
            "bindings": bindings_document(chat="chat", voyage="voyage", exa="exa"),
            "secrets": {
                "chat": {"keys": ["sk-chat"], "headers": {"Authorization": "Bearer gateway"}},
                "voyage": "sk-voyage",
                "exa": ["sk-exa-1", "sk-exa-2"],
                **secrets,
            },
        }
    )


NOW = datetime(2026, 12, 4, tzinfo=UTC)


def secret(*keys: str, **headers: str) -> ConnectionSecret:
    return ConnectionSecret(
        keys=tuple(SecretStr(key) for key in keys),
        headers={name: SecretStr(value) for name, value in headers.items()},
    )


class Deployment:
    """Three Connections, a registry, and the services an administrator uses."""

    def __init__(
        self,
        cipher: CredentialCipher | None = None,
        *,
        catalogue: ModelCatalogue = MODEL_CATALOGUE,
        read_only: bool = False,
        check_timeout: float = CHECK_TIMEOUT_SECONDS,
        browser_enabled: bool = True,
    ) -> None:
        self.connections_store = MemoryModelConnectionsStore()
        self.bindings_store = MemoryModelBindingsStore(self.connections_store)
        self.held = MemoryHeldEmbeddings()
        self.registry = ModelBindingsRegistry(
            bindings=self.bindings_store,
            connections=self.connections_store,
            cipher=cipher or ring("old", "old"),
        )
        checker = ConnectionChecker(
            scheduler=ModelScheduler(max_concurrency=4), timeout=check_timeout
        )
        self.service = ModelConnections(
            store=self.connections_store,
            cipher=ring("old", "old"),
            endpoint_policy=EndpointPolicy(),
            checker=checker,
            head_uses=self.registry.uses_of,
        )
        self.admin = ModelBindingsAdmin(
            store=self.bindings_store,
            registry=self.registry,
            connections=self.service,
            checker=checker,
            catalogue=catalogue,
            embedding_guard=EmbeddingGuard(self.held),
            browser_enabled=lambda: browser_enabled,
            read_only=read_only,
        )
        self.ids: dict[str, str] = {}

    async def start(self) -> Deployment:
        for name, key in (
            ("chat", secret("sk-chat-1", Authorization="Bearer gw")),
            ("voyage", secret("sk-voyage")),
        ):
            view = await self.service.create(name=name, base_url=None, secret=key, actor="admin")
            self.ids[name] = view.connection_id
        pool = secret("sk-exa-1", "sk-exa-2")
        self.ids["exa"] = (
            await self.service.create(name="exa", base_url=None, secret=pool, actor="admin")
        ).connection_id
        await self.registry.start()
        return self

    def document(self) -> ModelBindings:
        return ModelBindings.model_validate(
            bindings_document(chat=self.ids["chat"], voyage=self.ids["voyage"], exa=self.ids["exa"])
        )

    async def publish_embedding(self, **embedding: Any) -> None:
        """Publish the fixture document with the embedding assignment's fields changed."""
        document = bindings_document(
            chat=self.ids["chat"], voyage=self.ids["voyage"], exa=self.ids["exa"]
        )
        document["embedding"] = {**document["embedding"], **embedding}
        await self.publish_directly(ModelBindings.model_validate(document))

    async def publish_directly(self, document: ModelBindings) -> None:
        self.bindings_store.published[document.revision] = PublishedBindings(
            document.revision, document, self.bindings_store.head, NOW, "admin"
        )
        self.bindings_store.head = document.revision
        assert self.bindings_store.listener is not None
        await self.bindings_store.listener()


@dataclass
class StaticPosition:
    """One Web chain position whose account a test states outright: set ``keys`` to rotate it, and
    ``fail_with`` to revoke it or leave its keys unreadable."""

    adapter: str
    keys: tuple[str, ...] = ("key",)
    connection_id: str = ""
    fail_with: BaseException | None = None
    #: How many times the walk opened this position's account.
    opened: int = 0

    def __post_init__(self) -> None:
        self.connection_id = self.connection_id or self.adapter

    def account(self) -> WebAccount:
        self.opened += 1
        if self.fail_with is not None:
            raise self.fail_with
        tag = hashlib.sha256(self.keys[0].encode()).hexdigest()[:6]
        return WebAccount(self.connection_id, tag, self.keys)


class StaticBindings:
    """One Model Bindings revision whose uses are stated outright, for a test that wants models,
    Web chains or a reranker without a database or a Connection. A selector with no setting of its
    own answers the default, as an administrator's ``inherit`` does."""

    def __init__(
        self,
        default: ModelSettings | None = None,
        *,
        revision: str = "sha256:test",
        **roles: Any,
    ) -> None:
        self.revision = revision
        self.default = default or ModelSettings(model="test-model")
        self.roles = roles
        self._search: tuple[WebPosition, ...] = ()
        self._extract: tuple[WebStep, ...] = ()
        self._rerank, self._scorer = RerankSettings(enabled=False), None
        self._embedding = EmbeddingSettings()
        #: Raised by a call to ``chat``: a Connection revoked, an unreadable key ring; for the
        #: selectors in ``fail_roles`` alone when it names any. ``options`` never raises.
        self.fail_with: BaseException | None = None
        self.fail_roles: frozenset[str] | None = None
        #: Raised by a call to ``embedding``: the embedding's Connection revoked. Its options, which
        #: name no key, still read.
        self.fail_embedding: BaseException | None = None
        #: Raised by a call to ``rerank`` or ``rerank_scorer``: the reranker's Connection revoked.
        self.fail_rerank: BaseException | None = None

    def with_uses(
        self,
        *,
        web_search: Sequence[WebPosition] = (),
        web_extract: Sequence[WebStep] = (),
        rerank: RerankSettings | None = None,
        scorer: ModelSettings | None = None,
        embedding: EmbeddingSettings | None = None,
    ) -> StaticBindings:
        """The Web chains, the reranker and the embedding of this revision, which has none until
        they are stated."""
        self._search, self._extract = tuple(web_search), tuple(web_extract)
        self._rerank, self._scorer = rerank or RerankSettings(enabled=False), scorer
        self._embedding = embedding or EmbeddingSettings()
        return self

    def options(self, selector: ChatModelSelector) -> ModelSettings:
        return self.roles.get(selector, self.default)

    def chat(self, selector: ChatModelSelector) -> ModelSettings:
        if self.fail_with is not None and (self.fail_roles is None or selector in self.fail_roles):
            raise self.fail_with
        return self.options(selector)

    def embedding_options(self) -> EmbeddingSettings:
        return self._embedding.model_copy(update={"api_key": None})

    def embedding(self) -> EmbeddingSettings:
        if self.fail_embedding is not None:
            raise self.fail_embedding
        return self._embedding

    def rerank(self) -> RerankSettings:
        if self.fail_rerank is not None:
            raise self.fail_rerank
        return self._rerank

    def rerank_scorer(self) -> ModelSettings | None:
        if self.fail_rerank is not None:
            raise self.fail_rerank
        return self._scorer

    def web_search(self) -> tuple[WebPosition, ...]:
        return self._search

    def web_extract(self) -> tuple[WebStep, ...]:
        return self._extract


class StaticBindingsSource:
    """The head and the revisions a test publishes, as the registry answers for them."""

    def __init__(self, head: StaticBindings | None = None) -> None:
        self._head = head
        self.revisions: dict[str, StaticBindings] = {}
        if head is not None:
            self.revisions[head.revision] = head

    def publish(self, bindings: StaticBindings) -> None:
        self.revisions[bindings.revision] = self._head = bindings

    def unconfigure(self) -> None:
        self._head = None

    def head(self) -> StaticBindings | None:
        return self._head

    async def at(self, revision: str) -> StaticBindings:
        return self.revisions[revision]


class StaticRerankers:
    """The rerankers a retrieval resolves, as a test states them: ``reranker`` for every revision,
    or none; ``fail_with`` is raised by the next resolution, once."""

    def __init__(self, reranker: Any = None) -> None:
        self.reranker = reranker
        self.fail_with: BaseException | None = None
        self.resolved: list[str] = []

    async def resolve(self, bindings: Any) -> Any:
        self.resolved.append(bindings.revision)
        if self.fail_with is not None:
            failure, self.fail_with = self.fail_with, None
            raise failure
        return (
            None
            if self.reranker is None
            else SimpleNamespace(client=self.reranker, release=lambda: None)
        )

    async def aclose(self) -> None:
        return None


def static_source(default: ModelSettings | None = None, **roles: Any) -> StaticBindingsSource:
    """A source with one head of these models, which is all most tests need."""
    return StaticBindingsSource(StaticBindings(default, **roles))


def embedding_clients(
    build: Callable[[EmbeddingSettings], Any] | None = None,
) -> EmbeddingClients:
    """The process's embedding clients: real ones, which open no connection until they are asked
    to embed, unless a test says how to build them."""
    return EmbeddingClients(
        build=build
        or partial(
            create_embedding_model,
            scheduler=ModelScheduler(max_concurrency=1),
            telemetry=NOOP_TELEMETRY,
        )
    )


def lightrag_models(
    source: BindingsSource | None = None,
    *,
    scheduler: ModelScheduler | None = None,
    embeddings: EmbeddingClients | None = None,
) -> LightRagModels:
    """The dispatchers a workspace's LightRAG is handed, over a source with one head by default."""
    return LightRagModels(
        bindings=source if source is not None else static_source(),
        scheduler=scheduler or ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
        embeddings=embeddings or embedding_clients(),
    )


class RecordingPool:
    """The pool of a command line, which a test binds and closes without a database."""

    def __init__(self) -> None:
        self.bound: object = None
        self.closed = 0

    def bind(self, config: object) -> None:
        self.bound = config

    async def close(self) -> None:
        self.closed += 1


def standalone_models(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Deployment,
    working_dir: Path,
    *,
    keyring: bool = True,
) -> RecordingPool:
    """Let ``standalone_registry`` read ``deployment``'s stores, and the key ring in ``working_dir``
    (the deployment's, unless ``keyring`` is off), as a command line with no Application does."""
    from dlightrag.adapters.postgres import standalone_registry as module

    pool = RecordingPool()
    monkeypatch.setattr(module, "pg_pool", pool)
    monkeypatch.setattr(module, "PGModelBindingsStore", lambda: deployment.bindings_store)
    monkeypatch.setattr(module, "PGModelConnectionsStore", lambda: deployment.connections_store)
    if keyring:
        ring_file = {"active": "old", "keys": {"old": KEYS["old"]}}
        (working_dir / KEYRING_FILE).write_text(json.dumps(ring_file), encoding="utf-8")
    return pool
