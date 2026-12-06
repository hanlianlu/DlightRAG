# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The knowledge base: the one tool every Research Run holds."""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.agent_modules.corpus.tools import (
    KnowledgeRetrieval,
    knowledge_base_search_declaration,
    knowledge_base_search_tool,
)
from dlightrag.engine.agent.run.contract import (
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    NoFacts,
    RunServices,
    Shape,
)


@dataclass(frozen=True, slots=True)
class CorpusHost:
    """What the knowledge base is searched with: retrieval, which the product closes over the Run's
    workspaces, filters, live history and query images, and the harness cannot name."""

    retrieve: KnowledgeRetrieval


class CorpusModule:
    key = "corpus"
    child_exclusions: tuple[ChildExclusion, ...] = ()

    async def admit(self, door: Door) -> Admission[NoFacts]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        return Declared((DeclaredTool(knowledge_base_search_declaration()),))

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        host = run.hosts.get(CorpusHost)
        if host is None:
            raise RuntimeError("a Run that holds the knowledge base is given its CorpusHost")
        return Bound(
            {
                knowledge_base_search_declaration().name: lambda: knowledge_base_search_tool(
                    retrieve=host.retrieve, evidence=run.evidence, trace=run.trace
                )
            }
        )
