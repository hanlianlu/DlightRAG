# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which mode a Run resolves to: the routing row it was accepted with, the rule that decides it,
and the model that routes `auto` when both Fast and Research are valid.

Acceptance pinned a Plan for every mode a Run may resolve to, so a Run that lacks one was accepted
by a release that pinned fewer and is refused here, before a model is asked.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from dlightrag.application.answer.errors import ROUTING_FAILED
from dlightrag.application.answer.execution.acceptance import routing_resources
from dlightrag.application.answer.execution.contracts import AnswerExecutionStore
from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.records.routing import decide_resolved_mode
from dlightrag.application.answer.router import AnswerModeRouter, RoutingFailedError
from dlightrag.engine.agent.session.plan import RunShape
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError

logger = logging.getLogger(__name__)


async def ensure_resolved_mode(
    store: AnswerExecutionStore,
    models: AnswerModelRuntime,
    session: RunSession,
    request: AnswerRunInput,
    bindings: Bindings,
    *,
    history: Sequence[Mapping[str, Any]],
) -> RunShape:
    record = await store.load_routing(owner_id=session.owner_id, run_id=session.run_id)
    if record is None:
        raise RunExecutionError(ROUTING_FAILED, "Routing record is missing.")
    # Acceptance pinned a Plan for every mode the Run may resolve to; a Run that lacks one was
    # accepted by a release that pinned fewer, and is refused before a model routes it.
    for mode in record.valid_modes:
        if request.plan_for(require_resolved_mode(mode)) is None:
            raise IncompatibleActiveRunError(f"answer run has no accepted {mode} Plan")
    if record.resolved_mode:
        return require_resolved_mode(record.resolved_mode)
    try:
        decided = decide_resolved_mode(
            requested_mode=record.requested_mode,
            valid_modes=frozenset(record.valid_modes),
        )
    except ValueError as exc:
        raise RunExecutionError(ROUTING_FAILED, "Answer mode routing failed.") from exc
    if decided is None:
        decided = require_resolved_mode(
            await route_with_model(
                models,
                request,
                bindings,
                history=history,
                valid_modes=record.valid_modes,
            )
        )
    written = await store.resolve(
        owner_id=session.owner_id,
        run_id=session.run_id,
        worker_id=session.worker_id,
        fencing_epoch=session.fencing_epoch,
        resolved_mode=decided,
    )
    return require_resolved_mode(written or decided)


async def route_with_model(
    models: AnswerModelRuntime,
    request: AnswerRunInput,
    bindings: Bindings,
    *,
    history: Sequence[Mapping[str, Any]],
    valid_modes: tuple[str, ...],
) -> str:
    model, _telemetry = models.new_highlight_model(bindings)
    router = AnswerModeRouter(model)
    web_sources = models.web_sources(bindings)
    try:
        return await router.choose(
            query=request.query,
            history=history,
            resources=routing_resources(request.attachments, request.history_attachments),
            web_search=web_sources is not None and web_sources.search_enabled,
            valid_modes=valid_modes,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # An invalid mode is the model's answer, not a fault: its message is enough.
        logger.warning(
            "auto router failed; defaulting to research: %s",
            exc,
            extra={"valid_modes": list(valid_modes)},
            exc_info=not isinstance(exc, RoutingFailedError),
        )
        if "research" in valid_modes:
            return "research"
        raise RunExecutionError(ROUTING_FAILED, "Answer mode routing failed.") from exc
    finally:
        await model.aclose()


def require_resolved_mode(value: str | None) -> RunShape:
    if value == "fast" or value == "research":
        return value
    raise RunExecutionError(ROUTING_FAILED, "Answer mode routing failed.")


__all__ = [
    "ensure_resolved_mode",
    "require_resolved_mode",
    "route_with_model",
]
