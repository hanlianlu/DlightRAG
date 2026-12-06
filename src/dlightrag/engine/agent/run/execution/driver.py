# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an executor asks of the code that takes a Run's request to its answer.

A Plan states its answer shape, and each shape has one driver. The executor chooses the driver with
one test of the Plan and asks it the same few things of either: begin, drive, correct, show, report
a trace, and settle. What the shapes differ in lives in the drivers, not in the executor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dlightrag.engine.agent.run.execution.agentspace_claim import ClaimedAgentspace
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.telemetry import Observation
from dlightrag.engine.evidence.model import EvidenceItem


@dataclass(slots=True)
class ShapeResult:
    """The answer a shape produced, and what the Run needs to read of where it was produced."""

    evidence: Sequence[EvidenceItem]
    answer_text: str
    #: Where the Run's products are, if it has an Agentspace to publish from.
    artifact_root: Path | None = None
    sealed_artifact_names: frozenset[str] = frozenset()


class ShapeDriver(Protocol):
    """One answer shape's way from a Run's request to its answer."""

    #: Whether the Run carries its Agentspace on: it stages the Session head and archives a
    #: completed goal when it settles.
    carries_workspace: bool

    @property
    def model_profile(self) -> ModelProfile | None:
        """The profile the answering agent ran on, for the trace's effort, or none of an Answer
        that runs no agent."""
        ...

    @property
    def settled_snapshot(self) -> AgentSessionSnapshot | None:
        """The Session as the shape's last Operation left it, which the Run's Fork Point is taken
        from, or ``None`` while no Operation has settled since the last one began: the exit then
        reads the Session itself."""
        ...

    async def begin(self, claimed: ClaimedAgentspace) -> None:
        """What the shape does before the Run's answer span: Research composes its tools and takes
        its Operation to its end, Fast composes its request and accepts its Operation."""
        ...

    async def drive(self, generation_trace: Observation) -> ShapeResult:
        """What the answer span measures: Research reads the answer out of what ``begin`` settled
        and shows it, Fast takes its one Operation, retrieval and model call, to its end."""
        ...

    async def correct(self, feedback: str) -> ShapeResult | None:
        """Ask the answering agent to correct a publication that was refused, in one more
        Operation, or ``None`` where the shape has no agent to ask."""
        ...

    def record_correction_outcome(self, outcome: Mapping[str, object]) -> None:
        """Say on the correction Operation's record how the publication came out once corrected."""
        ...

    async def reconcile(self, *, shown: str, final: str) -> None:
        """Show the client the final text where it differs from what it was shown."""
        ...

    async def trace(self) -> dict[str, Any]:
        """The shape's part of the Run's trace, read once the answer is final."""
        ...

    async def settle(self, *, cancel_children: bool) -> None:
        """End what the shape started, once the Run is over whichever way it ended."""
        ...


__all__ = ["ShapeDriver", "ShapeResult"]
