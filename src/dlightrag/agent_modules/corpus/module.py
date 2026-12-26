# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The knowledge base: search and deep-reading tools every Run holds."""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.agent_modules.corpus.tools import (
    KnowledgeRetrieval,
    PassageReader,
    knowledge_base_search_declaration,
    knowledge_base_search_tool,
    read_corpus_passage_declaration,
    read_corpus_passage_tool,
)
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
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
    """What the knowledge base is searched and deep-read with: retrieval (and optional
    passage expansion), which the product closes over the Run's workspaces, filters,
    live history and query images, and the harness cannot name."""

    retrieve: KnowledgeRetrieval
    read_passage: PassageReader | None = None


class CorpusModule:
    key = "corpus"
    child_exclusions: tuple[ChildExclusion, ...] = ()

    async def admit(self, door: Door) -> Admission[NoFacts]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        return Declared(
            (
                DeclaredTool(knowledge_base_search_declaration(), EVERY_REQUEST),
                DeclaredTool(read_corpus_passage_declaration(), EVERY_REQUEST),
            )
        )

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        host = run.hosts.get(CorpusHost)
        if host is None:
            raise RuntimeError("a Run that holds the knowledge base is given its CorpusHost")
        return Bound(
            {
                knowledge_base_search_declaration().name: lambda: knowledge_base_search_tool(
                    retrieve=host.retrieve, evidence=run.evidence, trace=run.trace
                ),
                read_corpus_passage_declaration().name: lambda: read_corpus_passage_tool(
                    read_passage=host.read_passage, evidence=run.evidence, trace=run.trace
                ),
            }
        )
