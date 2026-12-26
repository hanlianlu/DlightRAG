# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web Search: the tool, and the habit a model with live search needs."""

from __future__ import annotations

from typing import cast

from dlightrag.agent_modules.web_search.tools import (
    web_search_declaration,
    web_search_tool,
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
    PromptSection,
    RunServices,
    Shape,
)
from dlightrag.engine.web_sources.service import WebChains

#: The one habit a model with live Web search needs: search before answering from memory.
#: Shown only when the Run composes `search_web`, so a Child narrowed away from it is never told
#: to call a tool it does not hold.
WEB_SEARCH_GUIDANCE = """\
Call `search_web` before answering unless you're certain the answer can't have changed \
since your training cutoff.\
"""


class WebSearchModule:
    key = "web_search"
    child_exclusions: tuple[ChildExclusion, ...] = ()

    async def admit(self, door: Door) -> Admission[NoFacts]:
        return Admission(NO_FACTS if door.web_search else None)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        # What the Run's Web chains can do is the process's: a Run accepted with search that
        # finds none here composes a different plan, and is refused as incompatible.
        return NO_FACTS if run.web is not None and run.web.search_enabled else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        declaration = web_search_declaration()
        return Declared(
            (DeclaredTool(declaration, EVERY_REQUEST),),
            (PromptSection(WEB_SEARCH_GUIDANCE, frozenset({declaration.name}), order=10),),
        )

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        return Bound(
            {
                web_search_declaration().name: lambda: web_search_tool(
                    search=cast(WebChains, run.web).search,
                    evidence=run.evidence,
                    trace=run.trace,
                    # A page the search found takes the handle the Agent reads it again by.
                    register_web_source=(
                        run.registry.register_discovered_link if run.registry is not None else None
                    ),
                    # A Run that can drive a browser can still search when every hosted provider
                    # is out, so the failure it reads says so, and to load it first where the
                    # Session does not declare it.
                    browser_available=run.browser_available,
                    browser_on_demand="browser" in shape.on_demand,
                )
            }
        )
