# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Every process holds the Model Bindings head and can resolve any revision (ADR 0127 §3).

The registry follows the head through the bindings channel, and the Connections' secrets through
the connections channel; a lost wake heals at the next resynchronization. A revision never
changes, so it is read once and kept, together with the keys of the Connections it names. A
secret does change: the keys the process holds are read again at every change to a Connection,
by one statement that reads no more of a Connection than a call needs, so a rotation reaches the
next call and a revocation fails it, and a revision resolves its uses from those keys with no I/O.
Keys the ring could not open are tried again whenever a revision is asked for. What a Run pins is
the revision, never a key.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
    DependencyUnavailableError,
)
from dlightrag.application.health import HeadState
from dlightrag.application.model_connections.bindings import (
    BoundUse,
    ModelBindings,
    ModelBindingsSchemaError,
    WebEntry,
)
from dlightrag.application.model_connections.bindings_store import (
    ModelBindingsStore,
    PublishedBindings,
)
from dlightrag.application.model_connections.models import ConnectionAccess
from dlightrag.application.model_connections.secret import ConnectionSecret, SecretSealer
from dlightrag.application.model_connections.service import ModelConnectionsStore
from dlightrag.engine.ai.bindings import (
    BrowserStep,
    ConnectionRevokedError,
    ModelCredentialsUnreadableError,
    WebAccount,
    WebStep,
)
from dlightrag.engine.ai.settings import (
    ChatModelSelector,
    EmbeddingSettings,
    ModelSettings,
    RerankSettings,
)
from dlightrag.engine.credential_cipher import CredentialCipher

logger = logging.getLogger(__name__)


class ModelConnectionRevoked(ApplicationConflictError, ConnectionRevokedError):
    """The Connection a call needs was revoked, and its keys are gone: the call fails, and no
    other model answers in its place. A Run that was executing it fails with the engine's kind."""

    def __init__(self, connection_id: str) -> None:
        self.connection_id = connection_id
        super().__init__(f"model_connection_revoked: Model Connection {connection_id} was revoked")


class ModelSecretsUnreadable(DependencyUnavailableError, ModelCredentialsUnreadableError):
    """The deployment's key ring cannot open the Connection's keys, which an administrator who
    restores the ring or enters the keys again repairs: an outage, not a verdict on the call."""

    def __init__(self) -> None:
        super().__init__("providers", "Model credentials cannot be opened with the key ring")


@dataclass(frozen=True, slots=True)
class OpenConnection:
    """A Connection as a call needs it, and its keys opened. ``stored`` is the row the keys were
    opened from, so the secret version it states is the version of these keys."""

    stored: ConnectionAccess
    secret: ConnectionSecret = field(repr=False)


@dataclass(frozen=True, slots=True)
class WebChainPosition:
    """One keyed position of a Web chain: the adapter, and the Connection whose interchangeable
    keys rotate in it, opened when the chain reaches the position and not before, so a revoked
    account fails its own position and no other."""

    adapter: str
    connection_id: str
    _open: Callable[[str], OpenConnection] = field(repr=False)

    def account(self) -> WebAccount:
        secret = self._open(self.connection_id).secret
        return WebAccount(
            self.connection_id,
            secret.key_tag,
            tuple(key.get_secret_value() for key in secret.keys),
        )


@dataclass(frozen=True, slots=True)
class ClosedConnection:
    """A Connection the process holds no keys of, and why: it was revoked, or the key ring cannot
    open them. Its row is held all the same, so the options of a model that calls it still have
    its endpoint."""

    stored: ConnectionAccess
    reason: Literal["revoked", "unreadable"]


#: Called after the head this process holds moves, or after it gains or loses the keys it needs.
type HeadSubscriber = Callable[[], Awaitable[None]]
#: What the process holds of a Connection: its keys opened for a call, or why a call cannot have
#: them.
type _Held = OpenConnection | ClosedConnection


class ResolvedBindings:
    """One revision, resolved use by use into the settings the engine's adapters take.

    Nothing here waits: the revision and the keys of its Connections were read when the registry
    loaded it, and a key is taken from what the process holds at the moment of the call, so a
    rotation reaches the next call. A use opens only its own Connection, so a revoked Web account
    fails Web calls and nothing else.
    """

    def __init__(
        self,
        published: PublishedBindings,
        connection: Callable[[str], OpenConnection],
        access: Callable[[str], ConnectionAccess],
    ) -> None:
        self._published = published
        self._connection = connection
        self._access = access

    @property
    def published(self) -> PublishedBindings:
        return self._published

    @property
    def revision(self) -> str:
        return self._published.revision

    @property
    def document(self) -> ModelBindings:
        return self._published.document

    def options(self, selector: ChatModelSelector) -> ModelSettings:
        """What a chat use is configured to, with no key: the Connection's endpoint is all of it
        that is read, so a revoked Connection or unreadable keys leave this working."""
        assignment = self.document.chat_assignment(selector)
        stored = self._access(str(assignment.connection))
        return assignment.settings(base_url=stored.base_url, secret=None)

    def chat(self, selector: ChatModelSelector) -> ModelSettings:
        assignment = self.document.chat_assignment(selector)
        opened = self._connection(str(assignment.connection))
        return assignment.settings(base_url=opened.stored.base_url, secret=opened.secret)

    def embedding_options(self) -> EmbeddingSettings:
        """What the embedding is configured to, with no key, like :meth:`options`."""
        assignment = self.document.embedding
        stored = self._access(str(assignment.connection))
        return assignment.settings(base_url=stored.base_url, secret=None)

    def embedding(self) -> EmbeddingSettings:
        assignment = self.document.embedding
        opened = self._connection(str(assignment.connection))
        return assignment.settings(base_url=opened.stored.base_url, secret=opened.secret)

    def rerank(self) -> RerankSettings:
        rerank = self.document.rerank
        if not rerank.enabled or rerank.connection is None:
            return rerank.settings(base_url=None, secret=None)
        opened = self._connection(str(rerank.connection))
        return rerank.settings(base_url=opened.stored.base_url, secret=opened.secret)

    def rerank_scorer(self) -> ModelSettings | None:
        """The chat model that scores, or ``None`` where a hosted wire reranks."""
        rerank = self.document.rerank
        scorer = rerank.scorer
        if not rerank.enabled or scorer is None:
            return None
        if scorer == "inherit":
            return self.chat("default")
        opened = self._connection(str(scorer.connection))
        return scorer.settings(base_url=opened.stored.base_url, secret=opened.secret)

    def web_search(self) -> tuple[WebChainPosition, ...]:
        return tuple(
            WebChainPosition(entry.adapter, str(entry.connection), self._connection)
            for entry in self.document.web.search
        )

    def web_extract(self) -> tuple[WebStep, ...]:
        return tuple(
            WebChainPosition(entry.adapter, str(entry.connection), self._connection)
            if isinstance(entry, WebEntry)
            else BrowserStep()
            for entry in self.document.web.extract
        )


class ModelBindingsRegistry:
    """One per process: the head, any revision, and the Connections' secrets, kept current."""

    def __init__(
        self,
        *,
        bindings: ModelBindingsStore,
        connections: ModelConnectionsStore,
        cipher: CredentialCipher,
    ) -> None:
        self._bindings = bindings
        self._connections = connections
        self._sealer = SecretSealer(cipher)
        self._head: ResolvedBindings | None = None
        self._head_revision: str | None = None
        self._revisions: dict[str, ResolvedBindings] = {}
        self._subscribers: list[HeadSubscriber] = []
        # The keys of every Connection a loaded revision names, or why there are none; read
        # again at every change to a Connection.
        self._held: dict[str, _Held] = {}
        # Bumped by every change to a Connection, so a secret read before one is not kept after.
        self._generation = 0
        # What the subscribers were last told, so they hear of a change and not of every pass.
        self._announced: tuple[HeadState, str | None] = ("unconfigured", None)
        self._head_lock = asyncio.Lock()

    async def start(self, *, validate_only: bool = False) -> None:
        await self._bindings.initialize(validate_only=validate_only)
        await self.reload_head()
        await self._bindings.start_listener(self.reload_head)
        await self._connections.start_listener(self._connections_changed)

    async def aclose(self) -> None:
        await self._bindings.aclose()
        await self._connections.aclose()

    def on_head_change(self, subscriber: HeadSubscriber) -> None:
        """Run ``subscriber`` after the head this process holds moves, or the keys it needs become
        unreadable or readable again, with the new head already readable here. It runs inside the
        reload, so it is quick and never reloads the head itself; one that fails is logged, and
        neither the subscribers after it nor the reload notice."""
        self._subscribers.append(subscriber)

    def head(self) -> ResolvedBindings | None:
        """The revision new work pins, or ``None`` where it is unconfigured or unreadable."""
        return self._head

    @property
    def head_revision(self) -> str | None:
        """The head's revision, which names it whether or not this release can read it."""
        return self._head_revision

    @property
    def head_state(self) -> HeadState:
        """How far the head serves: ``sealed_unreadable`` is a head this release reads, one of
        whose Connections the key ring cannot open. No I/O: it reads what the process holds."""
        if self._head_revision is None:
            return "unconfigured"
        if self._head is None:
            return "unreadable"
        return "sealed_unreadable" if self._head_keys_unreadable(self._head) else "ready"

    def _head_keys_unreadable(self, head: ResolvedBindings) -> bool:
        held = (self._held.get(connection_id) for connection_id in head.document.connection_ids())
        return any(isinstance(it, ClosedConnection) and it.reason == "unreadable" for it in held)

    async def at(self, revision: str) -> ResolvedBindings:
        """Any revision ever published, with the keys of its Connections, so that its uses resolve
        without waiting. It is read once: a revision never changes. Its keys the ring could not
        open are tried again here, so that a repair reaches the next Run or attempt that asks for
        the revision, a lost wake notwithstanding; a Connection that opened costs nothing."""
        resolved = self._revisions.get(revision)
        if resolved is None:
            published = await self._bindings.revision(revision)
            if published is None:
                raise ApplicationNotFoundError("Model Bindings revision not found")
            resolved = ResolvedBindings(published, self._current, self._stored)
        for connection_id in resolved.document.connection_ids():
            held = self._held.get(connection_id)
            if held is None or (isinstance(held, ClosedConnection) and held.reason == "unreadable"):
                await self._hold(connection_id)
        return self._revisions.setdefault(revision, resolved)

    def evict(self, revisions: Iterable[str]) -> None:
        """Drop deleted historical revisions from this process's cache, never the current head."""
        for revision in revisions:
            if revision != self._head_revision:
                self._revisions.pop(revision, None)

    async def reload_head(self) -> None:
        """Follow the head as PostgreSQL has it; a periodic resynchronization costs one row read."""
        async with self._head_lock:
            revision = await self._bindings.head_revision()
            if revision == self._head_revision:
                # The resynchronization also hears whether the head's keys have healed.
                await self._announce()
                return
            head = None
            if revision is not None:
                try:
                    head = await self.at(revision)
                except ModelBindingsSchemaError:
                    logger.error("Model Bindings head %s cannot be read", revision, exc_info=True)
            self._head, self._head_revision = head, revision
            await self._announce()

    async def _announce(self) -> None:
        """Run the subscribers if the head, or whether its keys can be opened, moved since they
        last ran."""
        state = (self.head_state, self._head_revision)
        if state == self._announced:
            return
        self._announced = state
        for subscriber in tuple(self._subscribers):
            try:
                await subscriber()
            except Exception:
                logger.warning("A Model Bindings head subscriber failed", exc_info=True)

    def uses_of(self, connection_id: str) -> tuple[BoundUse, ...]:
        """Every place the head calls one Connection, with the wire it calls it over."""
        if self._head is None:
            return ()
        uses = self._head.document.bound_uses()
        return tuple(use for use in uses if use.connection_id == connection_id)

    async def open_connection(self, connection_id: str) -> OpenConnection:
        """The Connection's current keys: a rotation reaches the next call, a revocation fails it."""
        return _opened(connection_id, await self._hold(connection_id))

    async def _hold(self, connection_id: str) -> _Held:
        """The Connection's keys: the ones held, or a read that no change interrupted. A
        Connection that could not be opened is read again, so that a repair is seen at once."""
        while not isinstance(held := self._held.get(connection_id), OpenConnection):
            generation = self._generation
            read = await self._read(connection_id)
            if generation == self._generation:
                self._held[connection_id] = held = read
                break
        return held

    async def _read(self, connection_id: str) -> _Held:
        found = (await self._connections.access((connection_id,))).get(connection_id)
        if found is None:
            raise ApplicationNotFoundError("Model Connection not found")
        return self._unseal(found)

    def _unseal(self, found: ConnectionAccess) -> _Held:
        if found.envelope is None:
            return ClosedConnection(found, "revoked")
        try:
            secret = self._sealer.open(
                found.envelope,
                connection_id=found.connection_id,
                secret_version=found.secret_version,
            )
        except ApplicationConflictError, ApplicationUnavailableError:
            return ClosedConnection(found, "unreadable")
        return OpenConnection(found, secret)

    def _current(self, connection_id: str) -> OpenConnection:
        """The Connection's keys as the process holds them now, with no I/O."""
        held = self._held.get(connection_id)
        if held is None:
            raise ApplicationNotFoundError("Model Connection not found")
        return _opened(connection_id, held)

    def _stored(self, connection_id: str) -> ConnectionAccess:
        """The Connection's row as the process holds it, in whatever state, with no I/O."""
        held = self._held.get(connection_id)
        if held is None:
            raise ApplicationNotFoundError("Model Connection not found")
        return held.stored

    async def _connections_changed(self) -> None:
        """Read the held Connections again, all by one statement, and apply each as it opens. What
        was held answers until then, so no call meanwhile finds a gap. A Connection that cannot be
        read keeps what it held and is logged, and the others still land; once all are applied
        this raises, so that the watcher reads again. The watcher runs this one wake at a time."""
        self._generation += 1
        before = dict(self._held)
        if not before:
            return
        rows = await self._connections.access(tuple(before))
        failed: list[Exception] = []
        for connection_id, was in before.items():
            try:
                found = rows.get(connection_id)
                if found is None:
                    raise ApplicationNotFoundError("Model Connection not found")
                read = self._unseal(found)
            except Exception as error:  # noqa: BLE001 - one unreadable Connection keeps its keys
                logger.warning(
                    "Model Connection %s could not be read again (%s); the keys held stay",
                    connection_id,
                    type(error).__name__,
                )
                failed.append(error)
                continue
            # A call that read this Connection after the change wrote what it found, which stands.
            if self._held.get(connection_id) is was:
                self._held[connection_id] = read
        await self._announce()
        if failed:
            raise ExceptionGroup("Model Connections could not be read again", failed)


def _opened(connection_id: str, held: _Held) -> OpenConnection:
    if isinstance(held, OpenConnection):
        return held
    if held.reason == "revoked":
        raise ModelConnectionRevoked(connection_id)
    raise ModelSecretsUnreadable


__all__ = [
    "ClosedConnection",
    "HeadState",
    "HeadSubscriber",
    "ModelBindingsRegistry",
    "ModelConnectionRevoked",
    "ModelSecretsUnreadable",
    "OpenConnection",
    "ResolvedBindings",
    "WebChainPosition",
]
