# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Run lets go of what it held, once its stream is over, whichever way it ended."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.dependencies import defer_cancellation

logger = logging.getLogger(__name__)


async def close_execution_resources(
    registry: ResourceRegistry | None,
    agent_browser: RunAgentBrowser | None,
    close_modules: Callable[[], Awaitable[None]] | None = None,
    environment: ExecutionEnvironment | None = None,
) -> None:
    cancellation: asyncio.CancelledError | None = None
    if registry is not None:
        try:
            await registry.aclose()
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to close Answer resource registry", exc_info=True)
    # The registry's pending renders end first, then the browser they used is given back and the
    # Run's sandbox is killed, before the coordinator's terminal write.
    if agent_browser is not None:
        try:
            await agent_browser.aclose()
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to close the Run's Agent Browser", exc_info=True)
    # The Run's Modules close in the reverse of the order they bound, while the workspace they
    # read what the Run left in is still there.
    if close_modules is not None:
        try:
            await close_modules()
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to close the Run's Modules", exc_info=True)
    if environment is not None:
        try:
            await environment.aclose()
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to close the Run's sandbox", exc_info=True)
    if cancellation is not None:
        raise cancellation


__all__ = ["close_execution_resources"]
