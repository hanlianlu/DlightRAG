# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Lifecycle for the AI-backed retrieval planner."""

import asyncio
from collections.abc import Callable
from functools import partial

from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.client_cache import ClientCache, ClientKey, Lease, Leased
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.rag.retrieval.planner import RetrievalPlanner
from dlightrag.engine.rag.workspace.lifecycle import await_shared_cleanup


class RetrievalPlannerRuntime:
    """Own the planner models, one client per extract setting and key.

    A planner is a cheap object over its client, so each call builds its own; the client is what
    is cached, under the settings and the credentials it was built with, so every revision that
    names the same extract model shares it, and a planner leases it for each of its calls rather
    than keeping it (ADR 0127).
    """

    def __init__(
        self,
        *,
        default_profile: Callable[[Bindings], ModelProfile],
        scheduler: ModelScheduler,
        telemetry: Telemetry,
    ) -> None:
        self._default_profile = default_profile
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._models: ClientCache[CompletionModel] = ClientCache()
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    def planner_for(
        self, bindings: Bindings, model_profile: ModelProfile | None = None
    ) -> RetrievalPlanner:
        if self._closed:
            raise RuntimeError("Retrieval planner runtime is closed")

        def lease() -> Lease[CompletionModel]:
            settings = bindings.chat("extract")
            return self._models.lease(
                ClientKey.of(settings),
                lambda: CompletionModel(
                    settings, scheduler=self._scheduler, telemetry=self._telemetry
                ),
            )

        profile = model_profile or self._default_profile(bindings)
        return RetrievalPlanner(
            llm_func=partial(Leased(lease), model_profile=profile),
            model_profile=profile,
            context_policy=CONTEXT_POLICY,
        )

    async def aclose(self) -> None:
        close_task = self._close_task
        if close_task is None:
            self._closed = True
            close_task = asyncio.create_task(self._models.aclose())
            self._close_task = close_task
        await await_shared_cleanup(close_task)


__all__ = ["RetrievalPlannerRuntime"]
