# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The knowledge base: search and deep-reading tools every Run holds."""

from __future__ import annotations

from collections.abc import Callable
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
from dlightrag.engine.agent.tools.contracts import AgentTool


@dataclass(frozen=True, slots=True)
class CorpusPin:
    """Explicit corpus pin when passage expansion differs from the default shape."""

    passage_reading: bool = True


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

    def __init__(self, *, passage_reading: bool = True) -> None:
        self._passage_reading = passage_reading

    async def admit(self, door: Door) -> Admission[NoFacts | CorpusPin]:
        del door
        return Admission(NO_FACTS if self._passage_reading else CorpusPin(passage_reading=False))

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | CorpusPin | None:
        del run
        if accepted.plan.tools:
            has_passage = any(
                tool.name == read_corpus_passage_declaration().name for tool in accepted.plan.tools
            )
            if has_passage:
                return NO_FACTS if self._passage_reading else CorpusPin(passage_reading=True)
            return CorpusPin(passage_reading=False)
        return NO_FACTS if self._passage_reading else CorpusPin(passage_reading=False)

    def _has_passage_reading(self, pin: NoFacts | CorpusPin) -> bool:
        return pin.passage_reading if isinstance(pin, CorpusPin) else self._passage_reading

    def declare(self, pin: NoFacts | CorpusPin, shape: Shape) -> Declared:
        del shape
        tools = [DeclaredTool(knowledge_base_search_declaration(), EVERY_REQUEST)]
        if self._has_passage_reading(pin):
            tools.append(DeclaredTool(read_corpus_passage_declaration(), EVERY_REQUEST))
        return Declared(tuple(tools))

    def bind(self, pin: NoFacts | CorpusPin, shape: Shape, run: RunServices) -> Bound:
        del shape
        host = run.hosts.get(CorpusHost)
        if host is None:
            raise RuntimeError("a Run that holds the knowledge base is given its CorpusHost")
        tools: dict[str, Callable[[], AgentTool]] = {
            knowledge_base_search_declaration().name: lambda: knowledge_base_search_tool(
                retrieve=host.retrieve, evidence=run.evidence, trace=run.trace
            )
        }
        if self._has_passage_reading(pin):
            tools[read_corpus_passage_declaration().name] = lambda: read_corpus_passage_tool(
                read_passage=host.read_passage, evidence=run.evidence, trace=run.trace
            )
        return Bound(tools)
