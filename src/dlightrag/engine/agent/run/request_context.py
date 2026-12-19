# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the orchestrator asks of the composer of a Session's request, and how it is made.

The orchestrator measures, repairs and sends each request through the composer; what the composer
puts in a request is the product's, so the product hands the orchestrator the factory that builds
one for each Session.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from dlightrag.engine.agent.context import ContextContribution
from dlightrag.engine.agent.run.resources.models import ResourceManifestEntry
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.ai.capacity import ContextPolicy, ModelProfile
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.runtime.agentspace import SessionNoteRecord


@dataclass(frozen=True, slots=True)
class ComposedTurn:
    """One request's messages, and where what stays the same from request to request ends.

    ``stable_prefix`` counts the leading messages that a Run's next request repeats byte for byte:
    the system prompt, the conversation and the transcript. What follows is what the Run composes
    for the request alone (its notes, memory, references, date and time, and the pictures it
    re-renders), which stands after the transcript each time and moves as the transcript grows.
    A provider that caches by marker marks the end of the prefix, never the tail.
    """

    messages: list[dict[str, Any]]
    stable_prefix: int


class RequestContext(Protocol):
    """One Session's request, composed turn by turn and measured as it goes."""

    async def control_turn(
        self, *, evidence: EvidenceLedger, working: WorkingContextProjection
    ) -> ComposedTurn: ...

    def repair_messages(self, findings: Sequence[str]) -> list[dict[str, Any]]: ...

    def measure_control_input(
        self, *, evidence: EvidenceLedger, working: WorkingContextProjection
    ) -> int: ...

    def accounted_input_tokens(
        self, *, evidence: EvidenceLedger, working: WorkingContextProjection
    ) -> int: ...

    def corrected_input_tokens(
        self, *, evidence: EvidenceLedger, working: WorkingContextProjection
    ) -> int: ...

    def observe_provider_input(
        self, prompt_tokens: int | None, *, tool_schema_tokens: int = 0
    ) -> None: ...

    def output_allowance(
        self, messages: list[dict[str, Any]], *, additional_input_tokens: int = 0
    ) -> int | None: ...


class RequestContextFactory(Protocol):
    def __call__(
        self,
        *,
        model_profile: ModelProfile,
        context_policy: ContextPolicy,
        query: str,
        history: PriorTurns,
        query_images: list[dict[str, Any]] | None,
        resource_manifest: tuple[ResourceManifestEntry, ...],
        # The recall block as it stands when a request is composed: it follows the Skills the
        # Run has loaded, so it is read for each request and never held by the composer.
        memory_text: Callable[[], str],
        contributions: tuple[ContextContribution, ...] = (),
        system_sections: Sequence[str] = (),
        run_notes: bool = False,
        session_notes: Sequence[SessionNoteRecord] = (),
        instructions: str = "",
        references: Sequence[str] = (),
    ) -> RequestContext: ...


__all__ = ["ComposedTurn", "RequestContext", "RequestContextFactory"]
