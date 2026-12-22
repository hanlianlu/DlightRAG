# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Pragmatic surface-boundary guardrails for public REST, inbound MCP, and domain vocabulary.

These checks do not freeze existing schemas or block new fields/sub-routes under established
resources. They exist so a new top-level public REST namespace, a new inbound MCP tool, or a
broken cross-doc Domain Language anchor is always an intentional decision rather than accidental
abstraction creep.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI

from dlightrag.adapters.http.rest.routes import router as public_rest_router
from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.mcp.tools import register as register_mcp_tools

_REPO = Path(__file__).resolve().parents[2]
_DOCS = _REPO / "docs"

#: Top-level public REST resource families documented in docs/interfaces.md.
#: UI-only or internal orchestration workflows belong under /web/api/* rather than growing this set.
_PUBLIC_REST_TOP_LEVEL_FAMILIES = frozenset(
    {
        "answer",
        "files",
        "health",
        "images",
        "memory",
        "metadata",
        "models",
        "ready",
        "retrieve",
        "runs",
        "schedules",
        "workspaces",
    }
)

#: Inbound MCP tool surface: focused on retrieval, answers, and corpus administration.
_PUBLIC_MCP_TOOLS = frozenset(
    {
        "answer",
        "cancel_run",
        "create_workspace",
        "delete_files",
        "follow_up_answer_run",
        "fork_answer_run",
        "get_answer_transcript",
        "get_capabilities",
        "get_run",
        "ingest",
        "list_answer_artifacts",
        "list_files",
        "list_runs",
        "list_workspaces",
        "read_answer_artifact",
        "retrieve",
        "retry_files",
        "steer_answer_run",
    }
)

#: Generous ceiling for docs/domain-language.md so legitimate cross-subsystem concepts have headroom
#: while subsystem-internal mechanics stay in their owning docs.
_DOMAIN_VOCABULARY_SOFT_CEILING = 55


def _slugify_heading(heading: str) -> str:
    slug = heading.strip().lower()
    slug = re.sub(r"[^a-z0-9\s_-]", "", slug)
    return re.sub(r"\s+", "-", slug)


def test_public_rest_top_level_resource_families_are_intentional() -> None:
    app = FastAPI()
    app.include_router(public_rest_router)
    paths = sorted(app.openapi()["paths"].keys())
    observed = {path.lstrip("/").split("/", 1)[0] for path in paths}

    unexpected = sorted(observed - _PUBLIC_REST_TOP_LEVEL_FAMILIES)
    assert not unexpected, (
        f"New top-level public REST resource family(s): {unexpected}. "
        "Attach UI/internal workflows under /web/api/* or an existing resource, or update "
        "_PUBLIC_REST_TOP_LEVEL_FAMILIES and docs/interfaces.md intentionally."
    )
    stale = sorted(_PUBLIC_REST_TOP_LEVEL_FAMILIES - observed)
    assert not stale, f"Stale entries in _PUBLIC_REST_TOP_LEVEL_FAMILIES: {stale}"


def test_inbound_mcp_tool_surface_is_intentional() -> None:
    register_mcp_tools()
    observed = set(mcp_server.mcp_app._tool_manager._tools.keys())

    unexpected = sorted(observed - _PUBLIC_MCP_TOOLS)
    assert not unexpected, (
        f"New inbound MCP tool(s): {unexpected}. Keep inbound MCP focused on knowledge and "
        "answer workflows, or update _PUBLIC_MCP_TOOLS and docs/interfaces.md intentionally."
    )
    stale = sorted(_PUBLIC_MCP_TOOLS - observed)
    assert not stale, f"Stale entries in _PUBLIC_MCP_TOOLS: {stale}"


def test_domain_language_anchors_and_cross_subsystem_scope() -> None:
    domain_doc = (_DOCS / "domain-language.md").read_text(encoding="utf-8")
    headings = {
        _slugify_heading(match.group(1))
        for match in re.finditer(r"^#{1,6}\s+(.+)$", domain_doc, re.MULTILINE)
    }

    broken: list[str] = []
    for doc_path in sorted(_DOCS.rglob("*.md")):
        cleaned = re.sub(r"`[^`]+`", "", doc_path.read_text(encoding="utf-8"))
        for match in re.finditer(r"\[[^\]]+\]\(([^)]*domain-language\.md)#([^)]+)\)", cleaned):
            anchor = match.group(2)
            if anchor not in headings:
                broken.append(f"{doc_path.relative_to(_REPO)} -> #{anchor}")
    assert not broken, f"Broken inbound domain-language.md anchors: {broken}"

    defined_terms = re.findall(r"^\*\*([^*]+)\*\*(?: \([^)]*\))?:", domain_doc, re.MULTILINE)
    assert len(defined_terms) <= _DOMAIN_VOCABULARY_SOFT_CEILING, (
        f"docs/domain-language.md defines {len(defined_terms)} terms "
        f"(ceiling {_DOMAIN_VOCABULARY_SOFT_CEILING}); move single-subsystem internals to their "
        "owning doc rather than expanding global product vocabulary."
    )
