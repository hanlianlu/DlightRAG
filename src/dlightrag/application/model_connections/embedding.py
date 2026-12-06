# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The embedding guard: a publication does not move the space the stored vectors live in (ADR 0127).

A query vector from another model of the same dimension raises no error: it retrieves the wrong
chunks. Memory's dense column is created once at one dimension. So changing the embedding's model
or dimension is a rebuild, not a publication. The rule is here; a port says what the data holds.
"""

from dataclasses import dataclass
from typing import Protocol

from dlightrag.application.model_connections.bindings import EmbeddingAssignment

_REBUILD = "changing it is a rebuild (dlightrag-rebuild-vdb), not a publication"


@dataclass(frozen=True, slots=True)
class CorpusEmbedding:
    """What one vector target of one workspace records: the space its vectors are in."""

    workspace: str
    target: str
    model: str
    #: ``None`` where the record states none; absent evidence never refuses.
    dim: int | None


class HeldEmbeddings(Protocol):
    """What the stored vectors say they were made with."""

    async def corpus(self) -> tuple[CorpusEmbedding, ...]:
        """Each workspace's recorded baseline per vector target; a target with none is absent."""
        ...

    async def memory_dimension(self) -> int | None:
        """The dimension of Memory's vector column, or ``None`` where it has none."""
        ...


class EmbeddingGuard:
    def __init__(self, held: HeldEmbeddings) -> None:
        self._held = held

    async def refusals(self, assignment: EmbeddingAssignment) -> list[str]:
        """One reason for each place the assignment would put in another space. The corpus is
        compared as LightRAG compares it at a workspace's start: the model exactly, the dimension
        when the record states one. Memory may change model at its dimension (its rows carry their
        own fingerprint), not the dimension."""
        model = assignment.model.strip()
        reasons = [
            f"workspace {held.workspace!r}, {held.target}: its vectors are "
            f"{_space(held.model, held.dim)}, not {_space(model, assignment.dim)}; {_REBUILD}"
            for held in await self._held.corpus()
            if held.model != model or (held.dim is not None and held.dim != assignment.dim)
        ]
        memory = await self._held.memory_dimension()
        if memory is not None and memory != assignment.dim:
            reasons.append(
                f"Memory's vector column holds {memory} dimensions, not {assignment.dim}: "
                "it is created once and cannot change"
            )
        return reasons


def _space(model: str, dim: int | None) -> str:
    return f"{model!r} at {dim} dimensions" if dim is not None else repr(model)


__all__ = ["CorpusEmbedding", "EmbeddingGuard", "HeldEmbeddings"]
