# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Web search tool, and how its passages become Answer Evidence.

The tool answers one narrow question per call and returns only how much new evidence arrived; the
passages themselves land in the run's ledger, and the Runtime then freezes that run's newly
admitted evidence into the Tool result the model reads back.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Awaitable, Callable, Iterable
from datetime import date
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import (
    WEB_SEARCH,
    Admission,
    EvidenceItem,
    PassageItem,
    SourceRef,
    web_chunk_id,
)
from dlightrag.engine.public_http import normalize_public_http_url_identity
from dlightrag.engine.web_sources.contracts import (
    WebSearchHit,
    WebSearchRequest,
    WebSearchResult,
    WebSourceUnavailable,
)

WebSearch = Callable[[WebSearchRequest], Awaitable[WebSearchResult]]
RegisterWebSource = Callable[[str], str | None]

logger = logging.getLogger(__name__)


class WebSearchInput(BaseModel):
    """Provider-neutral controls accepted by every configured search adapter."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # A hosted engine takes a short run of key terms, and one adapter caps the whole query at
    # 128 characters.
    query: str = Field(
        min_length=1,
        description=(
            "A short search query of key terms, under about 100 characters. Search one "
            "angle per call rather than combining several."
        ),
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Number of search hits to return.",
    )
    include_domains: tuple[str, ...] = Field(
        default=(),
        max_length=20,
        description="Limits results to these hostnames, such as who.int; no scheme or path.",
    )
    exclude_domains: tuple[str, ...] = Field(
        default=(),
        max_length=20,
        description="Leaves out results from these hostnames; no scheme or path.",
    )
    start_date: str | None = Field(
        default=None,
        description="Limits results to pages published on or after this date (YYYY-MM-DD).",
    )
    end_date: str | None = Field(
        default=None,
        description="Limits results to pages published on or before this date (YYYY-MM-DD).",
    )
    effort: Literal["fast", "balanced"] = Field(
        default="balanced",
        description="Search depth: fast is quickest; balanced trades some latency for relevance.",
    )

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def _domains_only(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for value in values:
            domain = value.lower().strip().rstrip(".")
            if not domain or "://" in domain or "/" in domain or any(ch.isspace() for ch in domain):
                raise ValueError("domains must be hostnames without scheme or path")
            if domain not in normalized:
                normalized.append(domain)
        return tuple(normalized)

    @field_validator("start_date", "end_date")
    @classmethod
    def _iso_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def _coherent_filters(self) -> WebSearchInput:
        overlap = set(self.include_domains) & set(self.exclude_domains)
        if overlap:
            raise ValueError("the same domain cannot be both included and excluded")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date cannot be after end_date")
        return self

    def request(self) -> WebSearchRequest:
        return WebSearchRequest(**self.model_dump())


_OPEN_RESULT = (
    "Search results are excerpts. Open the source with read_resource(resource_id=...), "
    "and locate a passage in it with find='...'."
)


def web_search_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        "search_web",
        "Search the open web for one concrete unresolved or current fact, source page, "
        "document, image, or file. Use it before claiming open-web search is unavailable. "
        + _OPEN_RESULT,
        WebSearchInput,
        contract_version=2,
        read_only=True,
        repeat_guard="window",
    )


def web_search_tool(
    *,
    search: WebSearch,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
    register_web_source: RegisterWebSource | None,
    browser_available: bool = False,
    browser_on_demand: bool = False,
) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = WebSearchInput.model_validate(raw)
        await runtime.emit_update(ToolResult.text("", subject=args.query))
        return await _search_open_web(
            search,
            args.request(),
            evidence,
            trace,
            register_web_source,
            runtime,
            browser_available=browser_available,
            browser_on_demand=browser_on_demand,
        )

    return web_search_declaration().bind(execute)


#: How many Web search hits a result states as structured sources. Enough for a step card to
#: list what the search found without repeating the passages the result already carries.
_SEARCH_FACT_SOURCES = 10


def _search_source_fact(hit: WebSearchHit) -> dict[str, Any]:
    """One Web search hit as the bounded fact a step card lists: where it came from, not its text."""
    fact: dict[str, Any] = {}
    if hit.url:
        fact["url"] = hit.url
        domain = urlparse(hit.url).hostname
        if domain:
            fact["domain"] = domain
    # The title is the page's words, not a structural fact about where the hit came from: a
    # reader gets it from the passage the result already carries, through the content gate.
    if hit.published_date:
        fact["published_at"] = hit.published_date
    return fact


def _web_search_facts(result: WebSearchResult) -> dict[str, Any]:
    """The structure a settled Web search states: who answered, what it cost, and what it found."""
    facts: dict[str, Any] = {
        "provider": result.provider,
        "hits": len(result.hits),
        "degraded": result.degradation is not None,
        "cost": round(result.cost_dollars, 6),
    }
    # A provider may cut several passages from one page; a card states the page once.
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hit in result.hits:
        if len(sources) >= _SEARCH_FACT_SOURCES:
            break
        if hit.url in seen:
            continue
        seen.add(hit.url)
        sources.append(_search_source_fact(hit))
    if sources:
        facts["sources"] = sources
    return facts


#: How many consecutive open-web searches may add nothing before the result says so.
_BARREN_SEARCH_STREAK = 4


async def _search_open_web(
    search: WebSearch,
    request: WebSearchRequest,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
    register_web_source: RegisterWebSource | None,
    runtime: ToolRuntime,
    *,
    browser_available: bool,
    browser_on_demand: bool = False,
) -> ToolResult:
    try:
        result = await search(request)
    except WebSourceUnavailable as exc:
        return _open_web_unavailable(
            exc, browser_available=browser_available, browser_on_demand=browser_on_demand
        )
    except Exception as exc:
        raise RuntimeError("open-web search failed") from exc
    await runtime.in_source_order()
    delta = evidence.add(web_evidence(result.hits, register_web_source))
    await evidence.aflush_images()
    trace["web_search_cost_dollars"] = (
        trace.get("web_search_cost_dollars", 0.0) + result.cost_dollars
    )
    content = f"Open web added {delta.new_chunks} new passages."
    # A run that keeps searching and keeps finding nothing new is circling, whatever the wording of
    # each query: a live extract child ran one query family 29 times for ten minutes, its context
    # past half a million tokens. The streak is stated, never enforced: the model decides what to do.
    streak = 0 if delta.new_chunks else int(trace.get("web_search_barren_streak", 0)) + 1
    trace["web_search_barren_streak"] = streak
    if streak >= _BARREN_SEARCH_STREAK:
        content += (
            f" The last {streak} searches added nothing new: the sources this query family can reach "
            "are already in the evidence. Read what is held (read_resource on a resource already "
            "found), search a different source, or report what is established and name what was "
            "not found; rephrasing the same query will not find more."
        )
    if delta.dropped_rows:
        content += f" Dropped {delta.dropped_rows} unusable evidence item(s)."
    if result.dropped_results:
        content += f" Dropped {result.dropped_results} malformed result(s)."
    if result.degradation:
        content += f"\n{result.degradation}"
    return ToolResult.text(
        f"{content}\n{_OPEN_RESULT}",
        protected_text=_OPEN_RESULT,
        telemetry={
            "web_search_provider": result.provider,
            "web_search_hits": len(result.hits),
            "web_search_degraded": result.degradation is not None,
            "web_search_cost_dollars": round(result.cost_dollars, 6),
        },
        facts=_web_search_facts(result),
    )


def _open_web_unavailable(
    failure: WebSourceUnavailable,
    *,
    browser_available: bool,
    browser_on_demand: bool,
) -> ToolResult:
    """What the model is told when no provider of the Search chain answered.

    The failure is reported, not raised: the Run should read it as one failed call with something
    to do next, and it is the caller here — not the provider layer — that knows what else this Run
    can reach. A Run with the Agent Browser is pointed at it, because a search engine's own page is
    a search this product can still make.
    """
    drive = (
        "load the browser tool with load_tools, then drive a search engine's page with it"
        if browser_on_demand
        else "drive a search engine's page with the browser tool"
    )
    next_step = (
        f" The Agent Browser is available in this Run: {drive}, or read a URL you already know with "
        "read_resource."
        if browser_available
        else " Answer from the evidence you already have, or read a URL you already know with read_resource."
    )
    return ToolResult.text(
        f"Open-web search is unavailable: {failure}.{next_step}",
        is_error=True,
        telemetry={
            "web_search_provider": "",
            "web_search_hits": 0,
            "web_search_degraded": True,
            "web_search_cost_dollars": 0.0,
        },
        facts={"provider": "", "hits": 0, "degraded": True, "cost": 0.0},
    )


def web_evidence(
    hits: Iterable[WebSearchHit],
    register_web_source: Callable[[str], str | None] | None = None,
) -> Admission:
    """Project passages into Evidence, deduplicated by final URL and text.

    ``register_web_source`` gives a page the handle the Agent can read it again by; it is asked
    once per page, in the order the pages first appear.
    """
    items: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()
    resources: dict[str, str | None] = {}
    for hit in hits:
        try:
            url = normalize_public_http_url_identity(hit.url)
        except ValueError as exc:
            logger.warning("Dropping web search hit with malformed URL %r: %s", hit.url, exc)
            continue
        if not hit.text.strip() or (url, hit.text) in seen:
            continue
        seen.add((url, hit.text))
        reference_id = _reference_id(url)
        metadata: list[tuple[str, object]] = [
            ("resource_kind", "web"),
            ("admission_origin", "search"),
            ("acquisition", hit.acquisition),
            ("source_uri", url),
            ("source_download_locator", url),
            ("title", hit.title),
            ("published_date", hit.published_date),
            ("remote_image_url", hit.image_url),
        ]
        if register_web_source is not None:
            if url not in resources:
                resources[url] = register_web_source(url)
            resource_id = resources[url]
            if resource_id is not None:
                metadata.append(("resource_id", resource_id))
        items.append(
            PassageItem(
                chunk_id=web_chunk_id(url, hit.text),
                reference_id=reference_id,
                text=hit.text,
                source=SourceRef(WEB_SEARCH, hit.title, reference_id, tuple(metadata)),
            )
        )
    return Admission(tuple(items))


def _reference_id(url: str) -> str:
    return "web-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "RegisterWebSource",
    "WebSearch",
    "WebSearchInput",
    "web_evidence",
    "web_search_declaration",
    "web_search_tool",
]
