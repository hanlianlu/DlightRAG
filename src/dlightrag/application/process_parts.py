# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a capability does with the process itself, where it must leave the shared files (ADR 0124).

An Agent Module is held by a Run. A capability may also act on the process around its Runs, and only
the vertical's does in this step: the read-only layers it mounts into a Run's sandbox, each naming the
volume that provides it; background work it starts with the process; and the two points where today's
code lets go of it, ``stop`` (before the Run coordinator stops, so nothing new asks it) and ``close``
(after Agent execution stops, so a Run still draining may still ask). The composition root builds the
parts, the Application starts and ends them in registry order and reverse, and neither names one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dlightrag.engine.agent.environment.layers import DeclaredLayer

if TYPE_CHECKING:
    from dlightrag.application.answer.model_runtime import AnswerModelRuntime
    from dlightrag.application.schedules.service import ScheduleService
    from dlightrag.engine.ai.bindings import BindingsSource


@dataclass(frozen=True, slots=True)
class ProcessHost:
    """What the Application has when it starts, that a part's background work is made of.

    The models and the Model Bindings head are what work no Run owns reads through; ``web_enabled``
    is whether this process serves the Web/API, where a part that must run once per deployment runs.
    """

    web_enabled: bool
    models: AnswerModelRuntime
    bindings: BindingsSource | None
    schedules: ScheduleService | None


class ProcessPart(Protocol):
    name: str

    @property
    def layers(self) -> tuple[DeclaredLayer, ...]:
        """What this part mounts into a sandbox, each naming its volume: declared once and the
        same in every process."""
        ...

    def start(self, host: ProcessHost) -> None:
        """Start the background work this process owns, or none."""
        ...

    async def stop(self) -> None:
        """End that work, before the Run coordinator stops."""
        ...

    async def close(self) -> None:
        """Let go of what a Run may still ask for, once Agent execution has closed."""
        ...


__all__ = ["ProcessHost", "ProcessPart"]
