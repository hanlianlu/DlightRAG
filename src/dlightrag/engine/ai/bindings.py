# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Model Bindings revision a call resolves through (ADR 0127, Decision 4).

A Run pins the revision it was accepted with and resolves every chat, rerank and Web use through
it, so a publication moves what later Runs use and never what a Run in flight uses. The
application's registry satisfies these protocols; the engine states what it needs of a revision
and imports nothing from the application.
"""

import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

from dlightrag.engine.ai.fingerprints import (
    ModelInvocationFingerprint,
    model_invocation_fingerprint,
)
from dlightrag.engine.ai.settings import (
    ChatModelSelector,
    EmbeddingSettings,
    ModelSettings,
    RerankSettings,
)
from dlightrag.engine.dependencies import TransientDependencyError

logger = logging.getLogger(__name__)

#: The error kind of a Run whose Model Connection was revoked.
MODEL_CONNECTION_REVOKED = "model_connection_revoked"
#: The error kind of a submission refused because the deployment has no model it can read.
NO_MODEL_CONFIGURED = "no_model_configured"


class ConnectionRevokedError(RuntimeError):
    """The Model Connection a call needs was revoked: that Run fails, and no other model answers
    in its place."""

    kind = MODEL_CONNECTION_REVOKED


class NoModelConfiguredError(TransientDependencyError):
    """The deployment has no Model Bindings it can read: no model is asked for work that needs
    one, and a Run that meets this later defers like any dependency outage."""

    kind = NO_MODEL_CONFIGURED

    def __init__(self) -> None:
        super().__init__(
            "providers", "no model is configured; an administrator sets one in Settings"
        )


class ModelCredentialsUnreadableError(TransientDependencyError):
    """The key ring cannot open the keys a call needs: a dependency outage, and no verdict on the
    call. It is a named type so that a fallback that degrades an ordinary provider failure can
    tell it apart and let it defer the Run."""


class EmbeddingSpaceChangedError(RuntimeError):
    """The revision a call is pinned to names another embedding model or dimension than the one a
    workspace's vectors were made with. The publication guard keeps every revision on the data's
    embedding; this refuses the call rather than write or search the wrong vector space."""


class UnpinnedModelCallError(RuntimeError):
    """A model call that reaches LightRAG ran with no Model Bindings revision pinned. No revision
    is guessed: whoever starts such a call pins the one it runs on, so that a call never silently
    follows the head."""

    def __init__(self) -> None:
        super().__init__("no Model Bindings revision is pinned for this model call")


#: What a fallback that degrades an ordinary provider failure must not swallow: a revoked
#: Connection ends the Run, keys the ring cannot open defer it, and the other two are bugs.
MODEL_CALL_REFUSALS: tuple[type[Exception], ...] = (
    ConnectionRevokedError,
    EmbeddingSpaceChangedError,
    ModelCredentialsUnreadableError,
    UnpinnedModelCallError,
)


class ModelsChangedError(RuntimeError):
    """A Run accepted before the pin existed resolves at the head, and the head's models are not
    the ones it was accepted with."""


@dataclass(frozen=True, slots=True)
class WebAccount:
    """The keys one Web chain position calls with, as the process holds them now: its Connection,
    the tag of its first key (which changes when that key does), and the interchangeable keys."""

    connection_id: str
    key_tag: str
    keys: tuple[str, ...] = field(repr=False)


class WebPosition(Protocol):
    """One keyed position of a Web chain, whose Connection is opened for the call and not before."""

    @property
    def adapter(self) -> str: ...

    @property
    def connection_id(self) -> str:
        """The Connection whose keys rotate in this position, known without opening it."""
        ...

    def account(self) -> WebAccount:
        """The position's account now. Raises :class:`ConnectionRevokedError` where its Connection
        was revoked, and a :class:`TransientDependencyError` where the key ring cannot open its
        keys: either makes this position unavailable, and the chain goes on."""
        ...


@dataclass(frozen=True, slots=True)
class BrowserStep:
    """The Agent Browser's place in an Extract chain. It holds no key and opens no Connection, so
    it has no account: a Run binds its own browser to the step, and a Run with none finds it
    unavailable."""

    adapter: ClassVar[str] = "browser"


#: One step of an Extract chain: a keyed position, or the Agent Browser.
type WebStep = WebPosition | BrowserStep


class Bindings(Protocol):
    """One revision of the Model Bindings, as a call sees it.

    A use takes the keys the process holds for its Connection when it is asked for, so a rotation
    reaches the next call, and a revoked Connection raises :class:`ConnectionRevokedError`. A Web
    chain opens none: each of its positions opens its own when the chain reaches it.
    """

    @property
    def revision(self) -> str: ...

    def options(self, selector: ChatModelSelector) -> ModelSettings:
        """What one chat use is configured to, with no key: reading it opens no Connection, so a
        revoked one, or keys the ring cannot open, still has options."""
        ...

    def chat(self, selector: ChatModelSelector) -> ModelSettings:
        """The settings of one chat use, with the key the process holds for its Connection now:
        a rotation reaches the next call, and a revoked Connection raises
        :class:`ConnectionRevokedError`. Only a call that is about to be made asks for them."""
        ...

    def embedding_options(self) -> EmbeddingSettings:
        """What the embedding is configured to, with no key: reading it opens no Connection, so a
        workspace can be built, reset or deleted while its Connection is revoked."""
        ...

    def embedding(self) -> EmbeddingSettings:
        """The embedding use, with the key the process holds for its Connection now. What it
        embeds with (model and dimension) is the data's, equal in every revision; this revision
        names only the account that serves it."""
        ...

    def rerank(self) -> RerankSettings:
        """The reranker's settings; ``enabled`` is false where there is none."""
        ...

    def rerank_scorer(self) -> ModelSettings | None:
        """The chat model that scores, or ``None`` where a hosted wire reranks or none does."""
        ...

    def web_search(self) -> tuple[WebPosition, ...]:
        """The Search chain in order; empty where search is off. No Connection is opened."""
        ...

    def web_extract(self) -> tuple[WebStep, ...]:
        """The Extract chain in order, the Agent Browser among it where it is named."""
        ...


class BindingsSource(Protocol):
    """Where a Run finds the revision it was pinned to."""

    def head(self) -> Bindings | None:
        """The revision new work pins, or ``None`` where the deployment has none it can read."""
        ...

    async def at(self, revision: str) -> Bindings: ...


# LightRAG's role calls pass a fixed set of arguments, so the revision a call runs on cannot travel
# as one. It travels as a context variable instead: the task that calls LightRAG sets it, and
# LightRAG's worker queues copy the caller's context when they enqueue a call.
_PINNED_REVISION: ContextVar[str | None] = ContextVar("model_bindings_revision", default=None)


@contextmanager
def pinned_to(revision: str) -> Iterator[None]:
    """Run the calls made inside on ``revision``: LightRAG's role and embedding functions resolve
    it through the registry on each call."""
    token = _PINNED_REVISION.set(revision)
    try:
        yield
    finally:
        _PINNED_REVISION.reset(token)


def current_pin() -> str | None:
    """The revision the calls being made are pinned to, if any."""
    return _PINNED_REVISION.get()


def require_pin() -> str:
    """The revision this call runs on; a call with none raises :class:`UnpinnedModelCallError`."""
    revision = _PINNED_REVISION.get()
    if revision is None:
        raise UnpinnedModelCallError
    return revision


async def pinned_bindings(
    source: BindingsSource,
    revision: str | None,
    *,
    accepted_with: Iterable[tuple[ChatModelSelector, ModelInvocationFingerprint]] = (),
) -> Bindings:
    """The revision a Run was accepted with. A Run accepted before the pin existed has none: it
    resolves at the head, and says so; where there is no head either, the Run defers as for any
    dependency outage. Only such a Run compares ``accepted_with``, the models it was accepted
    with, against the head's and refuses to run on others (:class:`ModelsChangedError`); a Run
    with a pin never does."""
    if revision is not None:
        return await source.at(revision)
    head = source.head()
    if head is None:
        raise NoModelConfiguredError
    logger.info(
        "A Run accepted before the Model Bindings pin resolves at the head %s", head.revision
    )
    for selector, fingerprint in accepted_with:
        if model_invocation_fingerprint(head.options(selector)) != fingerprint:
            raise ModelsChangedError(
                f"the head's {selector} model is not the one it was accepted with"
            )
    return head


__all__ = [
    "MODEL_CONNECTION_REVOKED",
    "NO_MODEL_CONFIGURED",
    "Bindings",
    "BindingsSource",
    "BrowserStep",
    "MODEL_CALL_REFUSALS",
    "ConnectionRevokedError",
    "EmbeddingSpaceChangedError",
    "ModelCredentialsUnreadableError",
    "ModelsChangedError",
    "NoModelConfiguredError",
    "UnpinnedModelCallError",
    "WebAccount",
    "WebPosition",
    "WebStep",
    "current_pin",
    "pinned_bindings",
    "pinned_to",
    "require_pin",
]
