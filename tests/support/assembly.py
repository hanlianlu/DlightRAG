# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run assembled the way an executor assembles it, and the stand-in a test builds one by hand with."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from dlightrag.application.answer.execution.assembly import (
    OrchestratorRun,
    prepare_orchestrated_run,
)
from dlightrag.application.answer.execution.executor import AnswerExecutor
from dlightrag.engine.agent.run.effects import _buffered_fetched_bytes_sink


async def assembled(executor: AnswerExecutor, **kwargs: Any) -> OrchestratorRun:
    """Assemble a Run with ``executor``'s own collaborators and the arguments of one Run."""
    return await prepare_orchestrated_run(
        retrieve_result=executor._retrieve_result,  # pyright: ignore[reportPrivateUsage]
        warm=executor._warm,  # pyright: ignore[reportPrivateUsage]
        planning=executor._planning,  # pyright: ignore[reportPrivateUsage]
        models_runtime=executor._models,  # pyright: ignore[reportPrivateUsage]
        capabilities=executor._capabilities,  # pyright: ignore[reportPrivateUsage]
        resource_resolver=executor._resources,  # pyright: ignore[reportPrivateUsage]
        settings=executor._settings,  # pyright: ignore[reportPrivateUsage]
        telemetry=executor._telemetry,  # pyright: ignore[reportPrivateUsage]
        protected_index=executor._protected_index,  # pyright: ignore[reportPrivateUsage]
        modules=executor._modules,  # pyright: ignore[reportPrivateUsage]
        **kwargs,
    )


def stand_in_for_assembly(
    executor: AnswerExecutor, prepare: Callable[..., Awaitable[OrchestratorRun]]
) -> None:
    """Have ``executor``, and no other, assemble its Runs with ``prepare``.

    ``prepare`` is given what the Run is assembled from that a test reads: its ``bindings``, its
    ``accepted`` Plan and Modules, its ``browsing``, its ``projected_history`` and the
    ``fetched_bytes_sink`` its Resource Registry is given.
    """

    async def assemble(
        *,
        bindings: Any,
        accepted: Any,
        browsing: Any,
        history: Any,
        fetched_buffer: Any,
        **_: Any,
    ) -> OrchestratorRun:
        return await prepare(
            bindings=bindings,
            accepted=accepted,
            browsing=browsing,
            projected_history=history,
            fetched_bytes_sink=_buffered_fetched_bytes_sink(fetched_buffer),
        )

    executor._assemble = assemble  # type: ignore[method-assign]  # pyright: ignore[reportPrivateUsage]
