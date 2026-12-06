# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer-owned lazy model and public-Web provider lifecycle."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from dlightrag.application.answer.fast.composer import FastComposer
from dlightrag.application.answer.resources.images import QueryImageDescriber
from dlightrag.engine.agent.run.images import RunImagePolicy
from dlightrag.engine.ai.bindings import Bindings, BrowserStep
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.client_cache import ClientCache, ClientKey, Lease, Leased
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.ai.tool_model import ToolModel
from dlightrag.engine.rag.workspace.lifecycle import await_shared_cleanup
from dlightrag.engine.web_sources.service import WebChains, WebSourceService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnswerModelRuntimeSettings:
    query_image_limit: int


class AnswerModelRuntimeClosedError(RuntimeError):
    """Raised when Answer tries to create a model after shutdown."""


class LiveToolModel:
    """A tool model for a Run that outlasts a key: it leases the runtime's client for every call or
    stream, so a rotated key reaches the next call, a revoked Connection fails it, and a client the
    cache lets go of is closed only after the call that uses it has ended (ADR 0127)."""

    def __init__(self, lease: Callable[[], Lease[ToolModel]]) -> None:
        self._lease = lease

    @property
    def fingerprint(self) -> ModelInvocationFingerprint:
        with self._lease() as model:
            return model.fingerprint

    async def __call__(self, **kwargs: Any) -> AssistantTurn:
        with self._lease() as model:
            return await model(**kwargs)

    async def stream_turn(self, **kwargs: Any) -> AssistantTurn:
        with self._lease() as model:
            return await model.stream_turn(**kwargs)

    def stream_text(self, **kwargs: Any) -> AsyncIterator[str]:
        lease = self._lease()
        try:
            return lease.hold(lease.client.stream_text(**kwargs))
        except BaseException:
            lease.release()
            raise


class AnswerModelRuntime:
    """Lazily construct and close every model used by Answer execution.

    Every chat use resolves through the Model Bindings revision its caller holds, which is the
    head at a door and the pinned revision in execution. A client is cached under the settings it
    was built from and the credentials it holds, so a publication that leaves a use's settings as
    they were shares its client, one that changes the model or an option gets the next call a new
    one, and a rotation does too; the Runs still on the old settings keep their own.
    """

    def __init__(
        self,
        *,
        settings: AnswerModelRuntimeSettings,
        scheduler: ModelScheduler,
        telemetry: Telemetry,
        answer_image_policy: Callable[[ModelProfile], RunImagePolicy],
        vlm_image_policy: Callable[[ModelProfile], RunImagePolicy],
        vlm_profile: Callable[[Bindings], ModelProfile],
    ) -> None:
        self._settings = settings
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._answer_image_policy = answer_image_policy
        self._vlm_image_policy = vlm_image_policy
        self._vlm_profile = vlm_profile
        self._completions: ClientCache[CompletionModel] = ClientCache()
        self._tool_models: ClientCache[ToolModel] = ClientCache()
        self._web = WebSourceService()
        self._closed = False
        self._close_task: asyncio.Task[asyncio.CancelledError | None] | None = None

    def _completion(
        self, bindings: Bindings, selector: ChatModelSelector
    ) -> Leased[CompletionModel]:
        """A completion model its holder keeps; each call leases the client for the key the
        revision holds then."""
        self._ensure_open()

        def lease() -> Lease[CompletionModel]:
            self._ensure_open()
            settings = bindings.chat(selector)
            return self._completions.lease(
                ClientKey.of(settings),
                lambda: CompletionModel(
                    settings, scheduler=self._scheduler, telemetry=self._telemetry
                ),
            )

        return Leased(lease)

    def fast_composer(self, profile: ModelProfile) -> FastComposer:
        return FastComposer(
            image_policy=self._answer_image_policy(profile),
            model_profile=profile,
            context_policy=CONTEXT_POLICY,
        )

    def answer_completion(self, bindings: Bindings) -> Leased[CompletionModel]:
        """The model Fast answers with, which leases its client for each call."""
        return self._completion(bindings, "query")

    def lease_tool_model(
        self,
        bindings: Bindings,
        role: ChatModelSelector,
        *,
        agentic_reasoning: ReasoningLevel | None = None,
    ) -> Lease[ToolModel]:
        """Lease the tool wrapper for a selected child/model role, as of this call.

        One accepted run may pin its own agent effort for the answering role, so the requested
        level is among the settings the cache key digests: a pinned run never changes the
        configured default another run still reads. The client is not closed until the lease is
        released.
        """
        self._ensure_open()
        settings = bindings.chat(role)
        if agentic_reasoning is not None:
            # ModelSettings is a Pydantic model: copying with an explicit field
            # keeps it in the fields-set, so the level is not inherited over.
            settings = settings.model_copy(update={"agentic_reasoning": agentic_reasoning})
        return self._tool_models.lease(
            ClientKey.of(settings),
            lambda: ToolModel(settings, scheduler=self._scheduler, telemetry=self._telemetry),
        )

    def live_tool_model(
        self,
        bindings: Bindings,
        role: ChatModelSelector,
        *,
        agentic_reasoning: ReasoningLevel | None = None,
    ) -> LiveToolModel:
        """The tool model a Run holds across its turns: its client is leased for each call."""
        return LiveToolModel(
            lambda: self.lease_tool_model(bindings, role, agentic_reasoning=agentic_reasoning)
        )

    def vlm_func(self, bindings: Bindings) -> Callable[..., Any]:
        return self._completion(bindings, "vlm")

    def query_image_describer(self, bindings: Bindings) -> QueryImageDescriber:
        profile = self._vlm_profile(bindings)
        return QueryImageDescriber(
            vlm_func=self.vlm_func(bindings) if profile.supports_images else None,
            max_images=self._settings.query_image_limit if profile.supports_images else 0,
            image_policy=self._vlm_image_policy(profile),
        )

    def web_sources(self, bindings: Bindings) -> WebChains | None:
        """The Web chains of one revision, or ``None`` where it names no Search and no hosted
        Extract. The accounts and their cooling are the process's, so every revision that names
        an account shares it; the Agent Browser is bound per Run, not here."""
        self._ensure_open()
        search = bindings.web_search()
        if not search and all(isinstance(p, BrowserStep) for p in bindings.web_extract()):
            return None
        return WebChains(self._web, search)

    def new_highlight_model(self, bindings: Bindings) -> tuple[CompletionModel, Telemetry]:
        """A keyword-role model its caller owns and closes."""
        self._ensure_open()
        return (
            CompletionModel(
                bindings.chat("keyword"), scheduler=self._scheduler, telemetry=self._telemetry
            ),
            self._telemetry,
        )

    async def aclose(self) -> None:
        close_task = self._close_task
        if close_task is None:
            self._closed = True
            close_task = asyncio.create_task(
                self._close_components(),
                name="answer-model-runtime-close",
            )
            self._close_task = close_task
        resource_cancellation = await await_shared_cleanup(close_task)
        if resource_cancellation is not None:
            raise resource_cancellation

    async def _close_components(self) -> asyncio.CancelledError | None:
        closers = [self._tool_models.aclose, self._completions.aclose, self._web.aclose]
        cancellation: asyncio.CancelledError | None = None
        for close in closers:
            try:
                await close()
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
            except Exception:
                logger.warning("Failed to close Answer model runtime component", exc_info=True)
        return cancellation

    def _ensure_open(self) -> None:
        if self._closed:
            raise AnswerModelRuntimeClosedError("Answer model runtime is closed")


__all__ = [
    "AnswerModelRuntime",
    "AnswerModelRuntimeClosedError",
    "AnswerModelRuntimeSettings",
    "LiveToolModel",
]
