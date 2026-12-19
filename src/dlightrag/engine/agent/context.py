# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Typed context contributions and deterministic model-message projection."""

from dataclasses import dataclass
from typing import Any, Literal

type ContextAuthority = Literal[
    "system",
    "conversation",
    "working",
    "workspace",
    "user",
    "profile",
    "reference",
    "environment",
    "visual",
]

_AUTHORITY_ORDER: dict[ContextAuthority, int] = {
    "system": 0,
    # The transcript leads: the history a caller supplied, then the Session's own
    # fold, which already holds each question in its place. A later request, of this
    # Run or of the next one, then extends an earlier request instead of diverging
    # right after the system prompt (ADR 0015).
    "conversation": 10,
    "working": 20,
    # What one request composes follows the transcript it continues, because it can
    # differ from one Run to the next: the notes the Run holds, then its question's
    # Resources and pixels.
    "workspace": 30,
    "user": 40,
    "profile": 60,
    "reference": 70,
    # What the Run knows of the moment it stands in: byte-stable for the Run, so it follows the
    # rest of the Run's own tail and precedes what re-renders every request.
    "environment": 75,
    # The run-local visual lane re-renders every request, so it trails the
    # byte-stable per-Run tail instead of preceding it (ADR 0015).
    "visual": 80,
}


@dataclass(frozen=True, slots=True)
class ContextContribution:
    """Messages from one authority with explicit prompt semantics.

    Storage and retrieval remain owned by the contributor. The Agent kernel
    receives only model-ready messages plus facts needed for safe projection.
    """

    source: str
    authority: ContextAuthority
    messages: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("context contribution source cannot be empty")


@dataclass(frozen=True, slots=True)
class ProjectedContext:
    messages: tuple[dict[str, Any], ...]
    sources: tuple[str, ...]


class ContextProjector:
    """Order contributions by authority while preserving source-local order."""

    def project(self, contributions: list[ContextContribution]) -> ProjectedContext:
        ordered = sorted(
            enumerate(contributions),
            key=lambda item: (_AUTHORITY_ORDER[item[1].authority], item[0]),
        )
        messages = tuple(message for _, item in ordered for message in item.messages)
        return ProjectedContext(
            messages=messages,
            sources=tuple(item.source for _, item in ordered),
        )


__all__ = [
    "ContextAuthority",
    "ContextContribution",
    "ContextProjector",
    "ProjectedContext",
]
