# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A chat model for work that belongs to no Run, which follows the Model Bindings head."""

from typing import Any

from dlightrag.engine.ai.bindings import BindingsSource, NoModelConfiguredError
from dlightrag.engine.ai.client_cache import ClientCache, ClientKey
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Telemetry


class HeadCompletion:
    """One chat use, resolved at the head for every call (ADR 0127).

    A Run pins a revision; work that no Run owns, such as the Session Memory Pass, has none to pin
    and takes the head as it stands when it asks. With no head it fails the call as a dependency
    outage, which such work already treats as a model that did not answer. Once closed it builds
    no client: a call after ``aclose`` fails instead of leaving one open.
    """

    def __init__(
        self,
        source: BindingsSource,
        selector: ChatModelSelector,
        *,
        scheduler: ModelScheduler,
        telemetry: Telemetry,
        reasoning: ReasoningLevel | None = None,
    ) -> None:
        self._source = source
        self._selector: ChatModelSelector = selector
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._reasoning = reasoning
        self._clients: ClientCache[CompletionModel] = ClientCache()

    async def __call__(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        head = self._source.head()
        if head is None:
            raise NoModelConfiguredError
        settings = head.chat(self._selector)
        if self._reasoning is not None:
            settings = settings.model_copy(update={"reasoning": self._reasoning})
        lease = self._clients.lease(
            ClientKey.of(settings),
            lambda: CompletionModel(settings, scheduler=self._scheduler, telemetry=self._telemetry),
        )
        with lease as client:
            return await client(messages, **kwargs)

    async def aclose(self) -> None:
        await self._clients.aclose()


__all__ = ["HeadCompletion"]
