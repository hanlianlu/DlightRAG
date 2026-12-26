# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The model functions LightRAG calls, resolved through the Model Bindings revision a call is
pinned to (ADR 0127 §3).

LightRAG builds one instance per workspace and fixes its role functions, embedding function and
queues when it does, while a Run pins a revision of its own. So what LightRAG is handed are thin
dispatchers: each call reads the revision the calling task pinned (:func:`pinned_to`; LightRAG's
worker queues copy the caller's context when they enqueue), resolves it through the registry, and
calls the client the revision's Connection currently yields. A rotated key reaches the next call,
a revoked Connection fails it, and a call with no pin raises. The vector space is the one thing a
revision cannot change: a corpus holds vectors of one model and dimension, and the workspace
checks the revision it is asked to embed with names the same.
"""

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from lightrag import RoleLLMConfig
from lightrag.utils import EmbeddingFunc, TruncatedResponse
from PIL import Image

from dlightrag.engine.ai.bindings import (
    Bindings,
    BindingsSource,
    ConnectionRevokedError,
    EmbeddingSpaceChangedError,
    current_pin,
    require_pin,
)
from dlightrag.engine.ai.client_cache import ClientCache, ClientKey, Lease, Leased
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.embedding import MultimodalEmbedder
from dlightrag.engine.ai.embedding_clients import EmbeddingClients
from dlightrag.engine.ai.providers.embed_base import EmbeddingContext
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import (
    MODEL_ROLE_NAMES,
    ChatModelSelector,
    EmbeddingSettings,
    ModelSettings,
)
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.rag.retrieval.filtering import deduplicated_query_embeddings

logger = logging.getLogger(__name__)


def adapt_completion_for_lightrag(completion: Callable[..., Any]) -> Callable[..., Any]:
    """Bridge a messages-first AI model to LightRAG's prompt-first contract."""

    async def wrapper(
        prompt: str,
        *,
        system_prompt: str | None = None,
        hashing_kv: Any = None,  # noqa: ARG001
        history_messages: list[dict[str, Any]] | None = None,
        keyword_extraction: bool = False,  # noqa: ARG001
        enable_cot: bool = False,  # noqa: ARG001
        **kwargs: Any,
    ) -> Any:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        result = await completion(messages=messages, **kwargs)
        if getattr(result, "stop_reason", None) == "length":
            return TruncatedResponse(str(result))
        return result

    return wrapper


def build_lightrag_embedding(
    settings: EmbeddingSettings,
    embedder: Any,
) -> EmbeddingFunc:
    """Expose an AI embedding model through LightRAG's NumPy contract."""

    async def embed_func(texts: list[str], *, context: str = "document") -> Any:
        embed_context = "query" if context == "query" else "document"
        if embed_context == "query":
            namespace = (
                current_pin(),
                settings.model,
                settings.dim,
                getattr(embedder, "fingerprint", id(embedder)),
            )
            result = await deduplicated_query_embeddings(
                namespace,
                list(texts),
                lambda batch: embedder.embed_texts(batch, context="query"),
            )
        else:
            result = await embedder.embed_texts(texts, context="document")
        return np.array(result)

    return EmbeddingFunc(
        embedding_dim=settings.dim,
        max_token_size=settings.max_token_size,
        func=embed_func,
        model_name=settings.model,
        supports_asymmetric=embedder.supports_asymmetric,
    )


def cache_identity(options: ModelSettings) -> dict[str, str]:
    """What LightRAG partitions its LLM cache by, besides the role: the model's binding, name and
    host. An SDK's own endpoint is the empty host, which LightRAG's metadata update cannot clear
    otherwise."""
    return {
        "binding": options.provider,
        "model": options.model,
        "host": str(options.base_url or ""),
    }


class PinnedEmbedder:
    """What a workspace embeds with: the vector space it was built over, called through the
    Connection of the revision each call is pinned to.

    The space (model, dimension, modality, and the facts the provider states of it) is read once
    from the embedder the workspace was built with, which is then closed; the key and endpoint
    are resolved from the pinned revision on every call, so a rotation reaches the next one.
    """

    def __init__(self, models: LightRagModels, reference: MultimodalEmbedder) -> None:
        self._models = models
        self.model = reference.model
        self.dim = reference.dim
        self.input_modality = reference.input_modality
        self.supports_images = reference.supports_images
        self.supports_asymmetric = reference.supports_asymmetric
        self.fingerprint = reference.fingerprint

    async def _lease(self) -> Lease[MultimodalEmbedder]:
        bindings = await self._models.pinned()
        clients = self._models.embeddings
        settings = clients.settings_of(bindings)
        if (settings.model, settings.dim) != (self.model, self.dim):
            raise EmbeddingSpaceChangedError(
                f"revision {bindings.revision} embeds with {settings.model} ({settings.dim}), "
                f"not the {self.model} ({self.dim}) this workspace's vectors were made with"
            )
        return clients.lease(settings)

    async def embed_texts(
        self, texts: list[str], *, context: EmbeddingContext = "document"
    ) -> list[list[float]]:
        lease = await self._lease()
        with lease as embedder:
            return await embedder.embed_texts(texts, context=context)

    async def embed_index_fused(self, items: list[tuple[str, Image.Image]]) -> list[list[float]]:
        lease = await self._lease()
        with lease as embedder:
            return await embedder.embed_index_fused(items)

    async def embed_query_images(self, images: list[Image.Image]) -> list[list[float]]:
        lease = await self._lease()
        with lease as embedder:
            return await embedder.embed_query_images(images)


class LightRagModels:
    """Every model function the process's LightRAG instances are handed, and the clients behind
    them. One per process: its clients are keyed by settings and credentials, so every workspace
    and every revision that names the same ones shares them. The embedding clients are the
    process's, shared with Memory, and the composition root closes them."""

    def __init__(
        self,
        *,
        bindings: BindingsSource,
        scheduler: ModelScheduler,
        telemetry: Telemetry,
        embeddings: EmbeddingClients,
    ) -> None:
        self._bindings = bindings
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._embeddings = embeddings
        self._completions: ClientCache[CompletionModel] = ClientCache()
        # The LightRAG instances whose cache identity follows the head, by identity: LightRAG is
        # an unhashable dataclass.
        self._following: dict[int, Any] = {}

    def head(self) -> Bindings | None:
        """The revision new work is pinned to, which is also what a workspace is built from."""
        return self._bindings.head()

    async def pinned(self) -> Bindings:
        """The revision the call being made is pinned to; a call with none raises."""
        return await self._bindings.at(require_pin())

    def llm_func(self, selector: ChatModelSelector) -> Callable[..., Any]:
        """The function LightRAG calls for ``selector``: it resolves the pinned revision on each
        call and leases the client for the key that revision's Connection holds then."""

        async def complete(**kwargs: Any) -> Any:
            bindings = await self.pinned()
            return await Leased(lambda: self._lease_completion(bindings, selector))(**kwargs)

        return adapt_completion_for_lightrag(complete)

    def role_configs(self, head: Bindings) -> dict[str, RoleLLMConfig]:
        """Every LightRAG role as an explicit override, so that each carries its own cache
        identity, which is the head's model; a role left to inherit would carry the base model's."""
        return {
            role: RoleLLMConfig(
                func=self.llm_func(role), metadata=cache_identity(head.options(role))
            )
            for role in MODEL_ROLE_NAMES
        }

    def follow(self, lightrag: Any) -> None:
        """Keep ``lightrag``'s LLM cache identity at the head's from now on, so that new cache
        entries carry the model the head names and the previous model's entries stop matching.

        This sets the roles' metadata and nothing else. LightRAG's ``update_llm_role_config``
        also rebuilds the role's queue and retires the old one, and a retired queue refuses the
        calls of an operation that took it into its configuration before the head moved: it
        would fail the documents in flight, which the pin exists to prevent."""
        self._following[id(lightrag)] = lightrag
        self._adopt_head(lightrag)

    def unfollow(self, lightrag: Any) -> None:
        self._following.pop(id(lightrag), None)

    async def head_changed(self) -> None:
        """Subscribed to the registry. It does no I/O, so it is as quick as a subscriber must be."""
        for lightrag in tuple(self._following.values()):
            self._adopt_head(lightrag)

    def _adopt_head(self, lightrag: Any) -> None:
        head = self._bindings.head()
        if head is None:
            return
        try:
            for role in MODEL_ROLE_NAMES:
                lightrag.set_role_llm_metadata(role, **cache_identity(head.options(role)))
        except Exception:
            logger.warning(
                "A workspace's LLM cache identity could not follow the head", exc_info=True
            )

    @property
    def embeddings(self) -> EmbeddingClients:
        """The process's embedding clients: a workspace asks them for the reference it is built
        from, and a pinned call leases from them."""
        return self._embeddings

    def pinned_embedder(self, reference: MultimodalEmbedder) -> PinnedEmbedder:
        return PinnedEmbedder(self, reference)

    def _lease_completion(
        self, bindings: Bindings, selector: ChatModelSelector
    ) -> Lease[CompletionModel]:
        try:
            settings = bindings.chat(selector)
        except ConnectionRevokedError:
            # The options name the use without a key, so what the Connection built is let go of.
            gone = ClientKey.of(bindings.options(selector)).use
            self._completions.retire(lambda key: key.use == gone)
            raise
        return self._completions.lease(
            ClientKey.of(settings),
            lambda: CompletionModel(settings, scheduler=self._scheduler, telemetry=self._telemetry),
        )

    async def aclose(self) -> None:
        """Close every chat client, leased or not, once the workspaces that call them are closed."""
        await self._completions.aclose()


__all__ = [
    "LightRagModels",
    "PinnedEmbedder",
    "adapt_completion_for_lightrag",
    "build_lightrag_embedding",
    "cache_identity",
]
