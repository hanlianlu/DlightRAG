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
    # Session-wide static context precedes the transcript so every turn inside a Run and every
    # follow-up Run reuses it from the prefix cache, and no synthetic user message ever trails
    # after a tool_result (ADR 0015).
    "reference": 5,
    "conversation": 10,
    # Run-start metadata (notes, recalled profile memory, clock, explicit request directives)
    # belongs ahead of tool work, never trailing after a tool_result. ContextAssembler folds them
    # into the Run's own user message; standalone ContextProjector callers still place them ahead
    # of working turns.
    "workspace": 15,
    "profile": 16,
    "environment": 17,
    "user": 18,
    # The Session transcript runs to the end so every tool-use turn ends cleanly on `role: "tool"`
    # and extends the previous turn byte-for-byte.
    "working": 20,
    # The run-local visual lane re-renders per request when a tool admits images, so it trails
    # the stable prefix only when non-empty (ADR 0015). Because it shifts past each newly
    # appended turn, requests carrying a non-empty trailing suffix (stable_prefix < len(messages))
    # strip Anthropic ``thinking_blocks`` on commit so no thinking block is ever replayed over a
    # shifted prefix.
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
