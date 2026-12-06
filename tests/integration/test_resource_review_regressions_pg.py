# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Round-one resource regressions through real Host settlement and disposable PG."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from docx import Document

from dlightrag.adapters.postgres.core._version import ensure_postgres_major
from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
from dlightrag.application.answer.capabilities import RequestModelContext
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.executor import AnswerExecutor
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    PinnedModelProfile,
    model_reasoning_settings,
    new_resource_identity,
)
from dlightrag.application.answer.fast.composer import FastComposer
from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.model_runtime import (
    AnswerModelRuntime,
    AnswerModelRuntimeSettings,
)
from dlightrag.application.answer.records.routing import RoutingAcceptance
from dlightrag.application.answer.research.context import ContextAssembler
from dlightrag.application.answer.resources.resolver import (
    AnswerResourceResolver,
    AnswerResourceSettings,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.attachment_replay import admit_durable_attachments
from dlightrag.engine.agent.run.children.persistence import ResearchRunStore
from dlightrag.engine.agent.run.children.runner import (
    bound_child_dispatch_preparer,
    bound_child_runner,
    check_child_write,
)
from dlightrag.engine.agent.run.children.subagents import SubagentHost
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.execution.restore import (
    restore_child_attachments,
    restore_registry_fetches,
    restore_selected_attachments,
)
from dlightrag.engine.agent.run.images import RunImageBudget, RunImagePolicy
from dlightrag.engine.agent.run.lanes import ensure_session_lane
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.resources.models import (
    ResourceAdmissionError,
    ResourceInput,
)
from dlightrag.engine.agent.run.resources.registry import (
    AgentBrowserRender,
    HostedExtract,
    ResourceRegistry,
)
from dlightrag.engine.agent.session.fold import PriorTurns, project_session_messages
from dlightrag.engine.agent.session.ids import LaneId
from dlightrag.engine.agent.tool_content import tool_content_attachments
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.providers import get_provider as real_get_provider
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION, Admission
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.runtime.coordinator import RunCoordinator
from dlightrag.engine.web_sources.contracts import (
    WebExtractResult,
)
from tests.integration.run_runtime_pg_harness import run_envelope
from tests.integration.test_attachment_replay_pg import (  # noqa: F401
    OWNER,
    drive,
    new_run,
    orchestrator,
    origin,
    ports,
)
from tests.support.agent_browser import RecordingRenderer, inert_browsing
from tests.support.dns import public_dns
from tests.support.model_connections import StaticBindings, StaticBindingsSource
from tests.support.modules import PORTLESS_MODULES, RESEARCH_ACCEPTED, corpus_hosts
from tests.support.plans import fast_run_plan
from tests.support.resources import pdf_bytes
from tests.support.resources import png as png_bytes
from tests.unit.conftest import answer_image_policy, answer_model_profile
from tests.unit.test_answer_executor import _resource_resolver
from tests.unit.test_docx_conversion import _zip_replace
from tests.unit.test_provider_attachment_contract import (
    _openai_complete_json,
    _openai_stream_sse,
    bind_mock_http,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def pg():
    from tests.integration.run_runtime_pg_harness import isolated_run_runtime

    async with isolated_run_runtime("resource_review") as pair:
        async with pair[1].acquire() as conn:
            await ensure_postgres_major(conn)
        yield pair


def refused_docx(terminal):
    output = io.BytesIO()
    if terminal == "archive":
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", b"x" * 1_000_000)
        return output.getvalue()
    document = Document()
    document.add_paragraph("Generated depth refusal")
    document.save(output)
    deep = (
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + b"<w:body>" * 260
        + b"</w:body>" * 260
        + b"</w:document>"
    )
    return _zip_replace(output.getvalue(), {"word/document.xml": deep})


@pytest.mark.parametrize("admission", ["agent", "caller"])
@pytest.mark.parametrize("terminal", ["archive", "native_limit"])
async def test_url_terminal_source_and_conversion_settle_together(
    pg, monkeypatch, admission, terminal
):
    session, session_id = await new_run(pg[0])
    data = refused_docx(terminal)
    url = "https://example.com/generated-refusal.docx"
    fetch = AsyncMock(
        return_value=SimpleNamespace(
            content=data,
            final_url=url,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    )
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", fetch)
    monkeypatch.setattr(
        "dlightrag.engine.documents.converters._convert_markitdown",
        lambda *a, **k: pytest.fail("terminal must not fall back"),
    )
    buffer = FetchedResourceBuffer()

    async def sink(fetched, owner):
        buffer.append(fetched, owner)

    async with ResourceRegistry(
        resource_secret=b"url-refusal", fetched_bytes_sink=sink
    ) as registry:
        resource = registry.register(ResourceInput(url=url)) if admission == "caller" else None
        calls = 0

        async def model(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "read",
                            "read_resource",
                            {"resource_id": resource} if resource else {"url": url},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            assert "safety_refused" in str(kwargs["messages"])
            return AssistantTurn(text="refused honestly", tool_calls=(), stop_reason="stop")

        host = orchestrator(model, registry=registry)
        await drive(
            session,
            session_id,
            host,
            host.prepare_run("read refusal"),
            fetched_buffer=buffer,
        )
        resource = registry.manifest()[0].resource_id
        effects = registry.conversion_effects(resource)
        assert effects and fetch.await_count == 1

    async def forbidden(*args, **kwargs):
        raise AssertionError("settled refusal must not fetch or parse")

    monkeypatch.setattr(
        "dlightrag.engine.agent.run.resources.registry.fetch_public_http", forbidden
    )
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.convert_resource", forbidden)
    async with ResourceRegistry(resource_secret=b"url-refusal") as restored:
        if admission == "caller":
            assert restored.register(ResourceInput(url=url)) == resource
        await restore_registry_fetches(*ports(pg), restored, owner_id=OWNER, run_id=session.run_id)
        assert restored.conversion_effects(resource) == effects
        assert (await restored.materialize(resource)) == data
        from tests.support.resources import call, tools

        read, view = tools(restored)
        for _ in range(2):
            result = await call(read, resource_id=resource)
            assert result.is_error and "safety_refused" in result.text_content
        with pytest.raises(ResourceAdmissionError, match="previously refused"):
            await call(view, resource_id=resource)


async def test_a_web_pdf_viewed_and_read_in_one_group_resumes_as_it_was_read(pg, monkeypatch):
    """A scanned PDF whose server labels it HTML is viewed and read in one Tool group.

    The view renders its bytes and the read takes Extract text, since the bytes hold
    none. What settles is the bytes and that text as their view, so the resumed Run
    reads and views the PDF again without fetching or extracting it.
    """
    session, session_id = await new_run(pg[0])
    url = "https://example.com/scan.pdf"
    content = pdf_bytes(2)
    fetch = AsyncMock(
        return_value=SimpleNamespace(content=content, final_url=url, media_type="text/html")
    )
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", fetch)

    async def extract(page: str) -> WebExtractResult:
        return WebExtractResult(
            url=page, text="Extracted text of the scan.", provider="exa", acquisition="exa_extract"
        )

    buffer = FetchedResourceBuffer()

    async def sink(fetched, owner):
        buffer.append(fetched, owner)

    seen: list[Any] = []
    async with ResourceRegistry(
        resource_secret=b"scan", extract_chain=(HostedExtract(extract),), fetched_bytes_sink=sink
    ) as registry:

        async def model(**kwargs):
            if not seen:
                seen.append(kwargs["messages"])
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall("view-1", "view", {"url": url}),
                        ToolCall("read-1", "read_resource", {"url": url}),
                    ),
                    stop_reason="tool_use",
                )
            seen.append(kwargs["messages"])
            return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

        host = orchestrator(model, registry=registry)
        await drive(
            session,
            session_id,
            host,
            host.prepare_run("view and read the scan"),
            fetched_buffer=buffer,
        )
        (entry,) = registry.manifest()
    answered = str(seen[-1])
    assert "Extracted text of the scan." in answered
    assert "two admitted representations" not in answered
    assert fetch.await_count == 1

    async def forbidden(*args, **kwargs):
        raise AssertionError("a resumed Run neither fetches nor extracts")

    monkeypatch.setattr(
        "dlightrag.engine.agent.run.resources.registry.fetch_public_http", forbidden
    )
    async with ResourceRegistry(
        resource_secret=b"scan", extract_chain=(HostedExtract(forbidden),)
    ) as resumed:
        await restore_registry_fetches(*ports(pg), resumed, owner_id=OWNER, run_id=session.run_id)
        from tests.support.resources import call, tools

        read, view = tools(resumed)
        text = await call(read, resource_id=entry.resource_id)
        pages = await call(view, resource_id=entry.resource_id)
    assert "Extracted text of the scan." in text.text_content
    assert pages.is_error is False
    assert len(tool_content_attachments(pages.parts)) == 2


_QUOTES_URL = "https://spa.example.com/quotes.html"
_QUOTES_PAGE = (
    "<html><body><h1>Quotes</h1><p>A day without sunshine is like, you know, night. "
    "Albert Einstein</p><p>It is our choices that show what we truly are. "
    "J.K. Rowling</p></body></html>"
)


async def _rendering_rows(pg, session) -> dict[str, list[dict[str, Any]]]:
    """The Run's settled Resource rows by their kind, as recovery reads them."""
    rows: dict[str, list[dict[str, Any]]] = {}
    async with pg[1].acquire() as conn:
        for row in await conn.fetch(
            "SELECT resource_id, capabilities, source_locator FROM dlightrag_answer_resources"
            " WHERE run_id = $1 ORDER BY resource_id",
            uuid.UUID(session.run_id),
        ):
            capabilities = json.loads(row["capabilities"])
            rows.setdefault(capabilities["resource_kind"], []).append(
                {
                    "resource_id": row["resource_id"],
                    "locator": bytes(row["source_locator"]).decode(),
                    **capabilities,
                }
            )
    return rows


async def test_a_rendered_read_settles_and_a_resumed_run_reads_it_without_a_browser(
    pg, monkeypatch
):
    """The model reads a JavaScript page rendered; what settles is the rendering and its view.

    The page was never fetched directly, so no Web row exists for its URL: the resumed Run
    restores the rendering under the handle the model was shown, and reads, plain or
    rendered, answer from it without fetching and without a browser.
    """
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    session, session_id = await new_run(pg[0])
    renderer = RecordingRenderer({_QUOTES_URL: _QUOTES_PAGE})
    buffer = FetchedResourceBuffer()

    async def sink(fetched, owner):
        buffer.append(fetched, owner)

    seen: list[Any] = []
    async with ResourceRegistry(
        resource_secret=b"quotes", page_renderer=renderer, fetched_bytes_sink=sink
    ) as registry:

        async def model(**kwargs):
            seen.append(kwargs["messages"])
            if len(seen) == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall("read-1", "read_resource", {"url": _QUOTES_URL, "rendered": True}),
                    ),
                    stop_reason="tool_use",
                )
            return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

        host = orchestrator(model, registry=registry, browsing=inert_browsing())
        await drive(
            session,
            session_id,
            host,
            host.prepare_run("quote the page"),
            fetched_buffer=buffer,
        )
        (entry,) = registry.manifest()
    answered = str(seen[-1])
    assert "Albert Einstein" in answered and "| rendered |" in answered
    assert renderer.calls == [_QUOTES_URL]

    rows = await _rendering_rows(pg, session)
    assert "web" not in rows
    (rendering,) = rows["web_render"]
    assert rendering["resource_id"] == f"{entry.resource_id}-rendered"
    assert rendering["locator"] == entry.resource_id
    assert (rendering["acquisition"], rendering["admission_origin"]) == ("browser_render", "agent")
    assert (rendering["url"], rendering["final_url"]) == (_QUOTES_URL, _QUOTES_URL)
    (view,) = rows["conversion_snapshot"]
    assert view["locator"] == f"{entry.resource_id}-rendered"

    async def forbidden(*args, **kwargs):
        raise AssertionError("a resumed Run neither fetches nor renders")

    monkeypatch.setattr(
        "dlightrag.engine.agent.run.resources.registry.fetch_public_http", forbidden
    )
    async with ResourceRegistry(
        resource_secret=b"quotes", page_renderer=forbidden, cursor_secret=b"c"
    ) as resumed:
        await restore_registry_fetches(*ports(pg), resumed, owner_id=OWNER, run_id=session.run_id)
        from tests.support.resources import call, tools

        read, _ = tools(resumed, rendered=True)
        plain = await call(read, url=_QUOTES_URL)
        explicit = await call(read, url=_QUOTES_URL, rendered=True)
    assert plain.is_error is False and "Albert Einstein" in plain.text_content
    assert explicit.text_content == plain.text_content
    assert "| rendered |" in plain.text_content


async def test_a_shell_read_through_the_chain_settles_its_bytes_and_rendering_together(
    pg, monkeypatch
):
    """The direct fetch holds no text, so the automatic chain's browser supplies it.

    Both settle: the shell as the Resource's snapshot and the rendering beside it. The
    resumed Run reads the rendering without fetching the shell again or rendering it.
    """
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    session, session_id = await new_run(pg[0])
    shell = b"<html><body><div id='app'></div><script>run()</script></body></html>"
    fetch = AsyncMock(
        return_value=SimpleNamespace(content=shell, final_url=_QUOTES_URL, media_type="text/html")
    )
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", fetch)
    renderer = RecordingRenderer({_QUOTES_URL: _QUOTES_PAGE})
    buffer = FetchedResourceBuffer()

    async def sink(fetched, owner):
        buffer.append(fetched, owner)

    seen: list[Any] = []
    async with ResourceRegistry(
        resource_secret=b"shell",
        extract_chain=(AgentBrowserRender(),),
        page_renderer=renderer,
        fetched_bytes_sink=sink,
    ) as registry:

        async def model(**kwargs):
            seen.append(kwargs["messages"])
            if len(seen) == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(ToolCall("read-1", "read_resource", {"url": _QUOTES_URL}),),
                    stop_reason="tool_use",
                )
            return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

        host = orchestrator(model, registry=registry, browsing=inert_browsing())
        await drive(
            session,
            session_id,
            host,
            host.prepare_run("quote the page"),
            fetched_buffer=buffer,
        )
        (entry,) = registry.manifest()
    assert "Albert Einstein" in str(seen[-1])
    assert (fetch.await_count, renderer.calls) == (1, [_QUOTES_URL])

    rows = await _rendering_rows(pg, session)
    (web,) = rows["web"]
    assert (web["resource_id"], web["acquisition"]) == (entry.resource_id, "direct_http")
    (rendering,) = rows["web_render"]
    assert rendering["locator"] == entry.resource_id

    async def forbidden(*args, **kwargs):
        raise AssertionError("a resumed Run neither fetches nor renders")

    monkeypatch.setattr(
        "dlightrag.engine.agent.run.resources.registry.fetch_public_http", forbidden
    )
    async with ResourceRegistry(
        resource_secret=b"shell",
        extract_chain=(AgentBrowserRender(),),
        page_renderer=forbidden,
    ) as resumed:
        await restore_registry_fetches(*ports(pg), resumed, owner_id=OWNER, run_id=session.run_id)
        from tests.support.resources import call, tools

        read, _ = tools(resumed, rendered=True)
        plain = await call(read, resource_id=entry.resource_id)
    assert plain.is_error is False and "Albert Einstein" in plain.text_content
    assert "| rendered |" in plain.text_content


@pytest.mark.parametrize(
    "max_images,child_views,child_context",
    [(1, 0, 64_000), (2, 0, 64_000), (3, 1, 64_000), (2, 0, 1024)],
)
async def test_same_host_async_spawn_dispatch_retry_and_continuation_budget(
    pg, max_images, child_views, child_context
):
    session, session_id = await new_run(pg[0])
    store: ResearchRunStore = pg[0]
    child_seen = []
    async with ResourceRegistry() as registry:
        resource = registry.register(ResourceInput(filename="generated.png", content=png_bytes()))
        parent_calls = 0

        async def parent_model(**kwargs):
            nonlocal parent_calls
            parent_calls += 1
            if parent_calls == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(ToolCall("view", "view", {"resource_id": resource}),),
                    stop_reason="tool_use",
                )
            if parent_calls == 2:
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "spawn",
                            "spawn_agent",
                            {
                                "children": [
                                    {
                                        "objective": "Review inherited pixels",
                                        "context": "parent",
                                        "tools": ["view"] if child_views else [],
                                    }
                                ]
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                )
            return AssistantTurn(text="parent done", tool_calls=(), stop_reason="stop")

        async def child_model(**kwargs):
            attachments = [a for m in kwargs["messages"] for a in m.get("attachments", [])]
            expected = 1 + (child_views if child_seen else 0)
            assert len(attachments) == expected and attachments[0]["data_url"].startswith(
                "data:image/"
            )
            child_seen.append(kwargs["model_profile"])
            if child_views and len(child_seen) == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(ToolCall("child-view", "view", {"resource_id": resource}),),
                    stop_reason="tool_use",
                )
            return AssistantTurn(text="child done", tool_calls=(), stop_reason="stop")

        host = orchestrator(parent_model, registry=registry, max_images=max_images)
        child_profile = replace(
            answer_model_profile(supports_images=True), context_window_tokens=child_context
        )
        host._child_model_resolver = cast(Any, lambda role: (child_model, None, child_profile))
        budget = host._image_budget
        assert budget is not None
        persist = check_child_write(
            partial(
                store.upsert_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        claim = check_child_write(
            partial(
                store.claim_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        renew = check_child_write(
            partial(
                store.heartbeat_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        assert persist and claim and renew
        dispatch = bound_child_dispatch_preparer(host)

        def retried_dispatch(*args):
            before = budget.count
            first = dispatch(*args)
            assert dispatch(*args) == first
            assert budget.count == before
            return first

        subagents = SubagentHost(
            parent_session_id=session_id,
            owner_id=OWNER,
            run_id=session.run_id,
            persist=persist,
            load_child=store.load_child_session,
            list_children=store.list_child_sessions,
            finish_child=check_child_write(
                partial(
                    store.finish_child_session,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            prepare_dispatch=retried_dispatch,
            run_child=bound_child_runner(
                telemetry=NOOP_TELEMETRY,
                orchestrator=host,
                repository=session.execution.session_repository,
                session=session,
                fetched_buffer=FetchedResourceBuffer(),
                parent_session_id=session_id,
                persist_child_runtime=persist,
                claim_child=claim,
                renew_child=renew,
                load_child=store.load_child_session,
                restore_child_attachments=lambda child, context: restore_child_attachments(
                    *ports(pg), session, child, context
                ),
            ),
        )
        host._subagent_host = subagents
        await drive(session, session_id, host, host.prepare_run("view and spawn"))
        assert len(subagents.tasks) == 1
        outcomes = await asyncio.wait_for(asyncio.gather(*subagents.tasks.values()), 10)
        if max_images == 1 or child_context == 1024:
            assert outcomes[0].status == "failed" and child_seen == []
            return
        assert outcomes[0].status == "succeeded" and child_seen == [child_profile] * (
            1 + child_views
        )
        assert budget.count == 2 + child_views
        child_id = outcomes[0].child_session_id
        receipt = await store.continue_child_session(
            owner_id=OWNER,
            run_id=session.run_id,
            child_session_id=child_id,
            content="Verify again",
            submission_key="generated-continuation",
        )
        assert isinstance(receipt, dict) and receipt["outcome"] == "accepted"
        await subagents.restore_pending()
        outcomes = await asyncio.wait_for(asyncio.gather(*subagents.tasks.values()), 10)
        assert outcomes[0].status == "succeeded" and child_seen == [child_profile] * (
            2 + child_views
        )
        assert budget.count == 2 + child_views  # Same occurrences, not a new admission.


@pytest.mark.parametrize("kind", ["follow_up", "fork"])
@pytest.mark.parametrize(
    "own_images,max_images,vision",
    [(0, 2, True), (0, 1, True), (1, 3, True), (1, 2, True), (0, 3, False)],
)
async def test_research_view_to_fast_uses_one_consuming_budget(
    pg, kind, own_images, max_images, vision
):
    _, session_id, snapshot, _, _, _ = await origin(pg)
    lane = LaneId.main() if kind == "follow_up" else LaneId.new()
    current, _ = await new_run(
        pg[0],
        session_id=session_id,
        lane=lane.value,
        source_lane="main" if kind == "fork" else None,
        mode="fast",
    )
    await ensure_session_lane(
        repository=current.execution.session_repository,
        snapshot=snapshot,
        fencing_epoch=current.fencing_epoch,
        session_id=session_id,
        lane_id=lane,
        source_lane_id=LaneId.main() if kind == "fork" else None,
    )
    snapshot = replace(
        await current.execution.session_repository.load(session_id), selected_lane_id=lane
    )
    snapshots = await restore_selected_attachments(*ports(pg), current, snapshot)
    messages = project_session_messages(snapshot.tree.ancestry(lane), snapshot.active_projection)
    resolver = _resource_resolver()
    profile = answer_model_profile(supports_images=vision)
    policy = answer_image_policy(max_images=max_images if vision else 0)
    capabilities = cast(Any, resolver._capabilities)
    capabilities.answer_image_policy.return_value = policy
    from dlightrag.application.answer.capabilities import RequestModelContext

    models = RequestModelContext(query=profile, extract=profile, vlm=profile)

    async def confirm(models):
        return models, cast(Any, resolver._capabilities).answer_capability_from_profile(profile)

    # Current-image capability is independently confirmed, as at request ingress.
    from dlightrag.application.answer.image_capability import AnswerImageCapability

    capabilities.answer_capability_from_profile.return_value = AnswerImageCapability(
        status="supported",
        configured_ceiling=max_images,
        effective_max_images=max_images,
        provider="generated",
        base_url=None,
        model="generated",
        failure_kind=None,
    )
    resolved = await resolver.resolve(
        resources=[ResourceInput(filename="own.png", content=png_bytes())] * own_images,
        bindings=StaticBindings(),
        models=models,
        confirm_image_context=confirm,
        holds_tools=False,
    )
    assert resolved.image_budget is not None

    async def retrieve(*args, **kwargs):
        return RetrievalResult()

    host = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=RESEARCH_ACCEPTED,
        hosts=corpus_hosts(retrieve),
        context_factory=ContextAssembler,
        model_profile=profile,
        image_budget=resolved.image_budget,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        if not vision or own_images + 2 > max_images:
            with pytest.raises(RunInputOverflowError, match="image budget"):
                admit_durable_attachments(messages, snapshots, host._image_budget)
            return
        admit_durable_attachments(messages, snapshots, host._image_budget)
        assert resolved.image_budget.count == own_images + 2
        sent = (
            FastComposer(image_policy=policy, model_profile=profile)
            .compose(
                "Follow up",
                Admission(),
                conversation_history=PriorTurns(messages),
                current_images=resolved.query_images,
                image_budget=resolved.image_budget,
            )
            .messages
        )
        assert sum(len(m.get("attachments", [])) for m in sent) == 2
        assert (
            sum(
                1
                for m in sent
                for b in (m["content"] if isinstance(m.get("content"), list) else ())
                if b.get("type") == "image_url"
            )
            == own_images
        )
        assert resolved.image_budget.count == own_images + 2
    finally:
        if resolved.registry:
            await resolved.registry.aclose()


class _ObservedExecutor:
    def __init__(self, executor: AnswerExecutor) -> None:
        self.executor = executor
        self.failed = asyncio.Event()
        self.error: BaseException | None = None

    async def execute(self, session):
        try:
            return await self.executor.execute(session)
        except BaseException as exc:
            self.error = exc
            self.failed.set()
            raise


class _RecordingImagePolicy(RunImagePolicy):
    """Run image policy that records every created budget for no-recharge asserts."""

    __slots__ = ("_recorder",)

    def __init__(self, recorder: list[RunImageBudget], **fields: Any) -> None:
        super().__init__(**fields)
        object.__setattr__(self, "_recorder", recorder)

    def new_budget(self) -> RunImageBudget:
        budget = super().new_budget()
        self._recorder.append(budget)
        return budget


class _FastProjectionProvider:
    """HTTP recorder for Fast follow-up/fork through AnswerModelRuntime."""

    def __init__(self, *, block: bool = False) -> None:
        self.block = block
        self.started = asyncio.Event()
        self.wire_requests: list[dict[str, Any]] = []
        self.budgets: list[RunImageBudget] = []

    async def handler(self, request: Any) -> Any:
        import httpx2

        body = json.loads(request.content.decode())
        self.wire_requests.append(body)
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if body.get("stream"):
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_openai_stream_sse(),
            )
        return httpx2.Response(200, json=_openai_complete_json())


@contextmanager
def _http_bound_providers(recorder: _FastProjectionProvider):
    def factory(name: str, **kwargs: Any):
        provider = real_get_provider(name, **kwargs)
        bind_mock_http(provider, recorder.handler)
        return provider

    with patch("dlightrag.engine.ai.providers.get_provider", factory):
        yield


def _fast_role_bindings() -> StaticBindings:
    def one(role: str) -> ModelSettings:
        return ModelSettings(
            provider="openai",
            model=f"projection-{role}",
            api_key="test-key",
            max_retries=0,
        )

    return StaticBindings(
        one("default"),
        extract=one("extract"),
        keyword=one("keyword"),
        query=one("query"),
        vlm=one("vlm"),
    )


def _fast_executor(pg, provider: _FastProjectionProvider, profile):
    policy = _RecordingImagePolicy(provider.budgets, **asdict(answer_image_policy(max_images=4)))
    runtime = AnswerModelRuntime(
        settings=AnswerModelRuntimeSettings(query_image_limit=4),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
        answer_image_policy=lambda _profile: policy,
        vlm_image_policy=lambda _profile: policy,
        vlm_profile=lambda _bindings: profile,
    )

    class Capabilities:
        @staticmethod
        def request_model_context(_bindings, pinned):
            return RequestModelContext(
                query=pinned["query"], extract=pinned["extract"], vlm=pinned["vlm"]
            )

        @staticmethod
        def answer_image_policy(_profile):
            return policy

        @staticmethod
        async def pinned_answer_context(_bindings, models):
            return models, None

    models = runtime
    capabilities = Capabilities()

    async def retrieve(*args, **kwargs):
        return RetrievalResult()

    class Planning:
        """A planner whose request is one token whatever history it is handed."""

        @staticmethod
        def planner_for(_bindings, _profile=None):
            def measure(messages: list[dict[str, Any]], projected_summary: str = "") -> int:
                return 1

            return SimpleNamespace(history_input_measure=lambda *_args, **_kwargs: measure)

        @staticmethod
        async def schema_for(_workspaces):
            return {}

    return AnswerExecutor(
        modules=(),
        store=pg[0],
        blob_store=PGRunBlobStore(pool=pg[1]),
        warm=lambda _workspaces: None,
        retrieve=retrieve,
        planning=cast(Any, Planning()),
        models=cast(Any, models),
        capabilities=cast(Any, capabilities),
        resources=AnswerResourceResolver(
            settings=AnswerResourceSettings(
                max_attachments=6,
                max_attachment_bytes=10_000_000,
                max_total_attachment_bytes=20_000_000,
                image_max_bytes=10_000_000,
                image_max_pixels=10_000_000,
            ),
            models=cast(Any, models),
            capabilities=cast(Any, capabilities),
        ),
        settings=AnswerExecutorSettings(
            default_top_k=10,
            default_chunk_top_k=20,
            semantic_highlights=SemanticHighlightSettings(
                enabled=False,
                timeout=1.0,
                max_concurrency=1,
                batch_size=1,
                max_input_chars=100,
                cache_size=1,
            ),
        ),
        telemetry=NOOP_TELEMETRY,
        bindings=StaticBindingsSource(_fast_role_bindings()),
        execution_environment="disabled",
        agent_layers=DeclaredLayers(),
        sandbox=None,
    )


async def _create_fast_continuation(pg, *, old_run_id, session_id, kind, profile):
    lane = LaneId.main() if kind == "follow_up" else LaneId.new()
    settings = {role: ModelSettings(model=f"projection-{role}") for role in CHAT_MODEL_SELECTORS}
    prepared = AnswerRunInput(
        query="Use the exact historical pages",
        workspaces=("workspace-000",),
        pinned_models=tuple(
            PinnedModelProfile(
                role=role,
                fingerprint=ModelInvocationFingerprint(
                    "openai", f"projection-{role}", None, "chat_completion"
                ),
                profile=profile,
                reasoning_settings=model_reasoning_settings(settings[role]),
            )
            for role in CHAT_MODEL_SELECTORS
        ),
        context_policy_revision=CONTEXT_POLICY_REVISION,
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint=f"fast-projection-{uuid.uuid7()}",
        resource_identity=new_resource_identity(),
        agent_session_id=session_id.value,
        agent_lane_id=lane.value,
        source_lane_id="main" if kind == "fork" else None,
        fast_run_plan=fast_run_plan(),
        parent_run_id=old_run_id,
        continuation_kind=kind,
    )
    run_id = str(uuid.uuid7())
    envelope = replace(
        run_envelope("answer", key=run_id, owner=OWNER, mode="fast"),
        payload=prepared.as_request(),
        accepted_input={
            "query": prepared.query,
            "workspaces": list(prepared.workspaces),
            "mode": "fast",
        },
    )
    routing = RoutingAcceptance(
        requested_mode="fast",
        valid_modes=("fast",),
        resolved_mode="fast",
        context_policy_revision=CONTEXT_POLICY_REVISION,
        model_fingerprints={},
        agent_session_id=session_id.value,
        agent_lane_id=lane.value,
        source_lane_id=prepared.source_lane_id,
    )
    await pg[0].accept_run(envelope=envelope, run_id=run_id, routing=routing)
    return run_id


def _assert_fast_provider_pixels(provider, expected):
    assert len(provider.wire_requests) == 1
    wire = provider.wire_requests[0]["messages"]
    for message in wire:
        assert (
            not {
                "attachments",
                "provider_state",
                "is_error",
                "untrusted_tool_data",
            }
            & message.keys()
        )
    wire_images = [
        block["image_url"]["url"]
        for message in wire
        for block in (message.get("content") if isinstance(message.get("content"), list) else ())
        if block.get("type") == "image_url"
    ]
    assert len(wire_images) == 2
    assert all(base64.b64decode(item.partition(",")[2]) == expected for item in wire_images)
    # Both occurrences are reserved exactly once; re-hydration after projection
    # must not charge the Fast run budget a second time.
    charged = [budget for budget in provider.budgets if budget.count == 2]
    assert len(charged) == 1
    assert charged[0].used_bytes == 2 * len(expected)
    assert all(budget.count <= 2 for budget in provider.budgets)


@pytest.mark.parametrize("kind", ["follow_up", "fork"])
async def test_fast_executor_rehydrates_historical_pixels_after_projection_and_restart(pg, kind):
    old, session_id, _snapshot, selection, _, _ = await origin(pg)
    digest = selection.occurrences[0].attachment.content_digest
    expected = b"".join(
        [part async for part in PGRunBlobStore(pool=pg[1]).stream(owner_id=OWNER, digest=digest)]
    )
    profile = replace(answer_model_profile(supports_images=True), context_window_tokens=1_000_000)
    run_id = await _create_fast_continuation(
        pg,
        old_run_id=old.run_id,
        session_id=session_id,
        kind=kind,
        profile=profile,
    )

    first = _FastProjectionProvider(block=True)
    with _http_bound_providers(first):
        observed = _ObservedExecutor(_fast_executor(pg, first, profile))
        coordinator = RunCoordinator(
            store=pg[0],
            executors={"answer": observed},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
        )
        await coordinator.start()
        coordinator.wake()
        try:
            started = asyncio.create_task(first.started.wait())
            failed = asyncio.create_task(observed.failed.wait())
            done, pending = await asyncio.wait(
                (started, failed), timeout=10, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            assert done, "Fast continuation neither called its provider nor reported failure"
            if observed.error is not None:
                raise observed.error
        finally:
            await coordinator.aclose()
    _assert_fast_provider_pixels(first, expected)

    queued = await pg[0].get_run(owner_id=OWNER, run_id=run_id)
    assert queued is not None and queued.status == "queued"
    resumed = _FastProjectionProvider()
    with _http_bound_providers(resumed):
        resumed_observed = _ObservedExecutor(_fast_executor(pg, resumed, profile))
        coordinator = RunCoordinator(
            store=pg[0],
            executors={"answer": resumed_observed},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
        )
        await coordinator.start()
        coordinator.wake()
        try:
            for _ in range(500):
                record = await pg[0].get_run(owner_id=OWNER, run_id=run_id)
                if record is not None and record.status == "succeeded":
                    break
                if resumed_observed.error is not None:
                    raise resumed_observed.error
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("resumed Fast continuation did not settle")
        finally:
            await coordinator.aclose()
    _assert_fast_provider_pixels(resumed, expected)


async def test_cancelled_child_url_terminal_settles_source_for_parent_and_recovery(pg, monkeypatch):
    child_store: ResearchRunStore = pg[0]
    data_stream = io.BytesIO()
    document = Document()
    document.add_paragraph("Native cancellation fixture")
    document.save(data_stream)
    data = data_stream.getvalue()
    url = "https://example.com/cancelled-child.docx"
    native_started = threading.Event()
    native_release = threading.Event()

    def native(*args, **kwargs):
        native_started.set()
        assert native_release.wait(5)
        return "late output must not be adopted"

    fetch = AsyncMock(
        return_value=SimpleNamespace(
            content=data,
            final_url=url,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    )
    monkeypatch.setattr("anydoc.to_markdown_bytes", native)
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", fetch)
    monkeypatch.setattr(
        "dlightrag.engine.documents.converters._convert_markitdown",
        lambda *a, **k: pytest.fail("cancelled conversion must not fall back"),
    )
    session, session_id = await new_run(pg[0])
    buffer = FetchedResourceBuffer()
    sink_owners = []

    async def sink(fetched, owner):
        sink_owners.append((fetched.resource_id, owner))
        buffer.append(fetched, owner)

    async with ResourceRegistry(
        resource_secret=b"cancelled-url", fetched_bytes_sink=sink
    ) as registry:
        parent_calls = 0
        child_calls = 0

        async def parent_model(**kwargs):
            nonlocal parent_calls
            parent_calls += 1
            if parent_calls == 1:
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "spawn-reader",
                            "spawn_agent",
                            {
                                "children": [
                                    {
                                        "objective": "Read the URL",
                                        "context": "isolated",
                                        "tools": ["read"],
                                    }
                                ]
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                )
            if parent_calls == 2:
                for _ in range(500):
                    if native_started.is_set():
                        break
                    await asyncio.sleep(0.01)
                else:
                    raise AssertionError("child conversion did not start")
                children = await pg[0].list_child_sessions(owner_id=OWNER, run_id=session.run_id)
                assert len(children) == 1
                child_id = children[0]["child_session_id"]
                asyncio.get_running_loop().call_later(0.05, native_release.set)
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "cancel-reader",
                            "cancel_subagent",
                            {"child_session_id": child_id},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            if parent_calls == 3:
                for _ in range(500):
                    manifest = registry.manifest()
                    if manifest and registry.conversion_effects(manifest[0].resource_id):
                        break
                    await asyncio.sleep(0.01)
                else:
                    raise AssertionError("cancelled conversion did not latch its terminal")
                return AssistantTurn(
                    text="",
                    tool_calls=(ToolCall("parent-read", "read_resource", {"url": url}),),
                    stop_reason="tool_use",
                )
            assert "safety_refused" in str(kwargs["messages"])
            return AssistantTurn(text="parent retained refusal", tool_calls=(), stop_reason="stop")

        async def child_model(**kwargs):
            nonlocal child_calls
            child_calls += 1
            if child_calls > 1:
                raise AssertionError("cancelled child must not reach another model turn")
            return AssistantTurn(
                text="",
                tool_calls=(ToolCall("child-read", "read_resource", {"url": url}),),
                stop_reason="tool_use",
            )

        host = orchestrator(parent_model, registry=registry)
        host._child_model_resolver = cast(
            Any,
            lambda role: (
                child_model,
                None,
                answer_model_profile(supports_images=True),
            ),
        )
        persist = check_child_write(
            partial(
                child_store.upsert_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        claim = check_child_write(
            partial(
                child_store.claim_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        renew = check_child_write(
            partial(
                child_store.heartbeat_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        assert persist and claim and renew
        subagents = SubagentHost(
            parent_session_id=session_id,
            owner_id=OWNER,
            run_id=session.run_id,
            persist=persist,
            load_child=pg[0].load_child_session,
            list_children=pg[0].list_child_sessions,
            finish_child=check_child_write(
                partial(
                    child_store.finish_child_session,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            request_cancel=check_child_write(
                partial(
                    child_store.request_child_cancellation,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            release_children=check_child_write(
                partial(
                    child_store.release_child_sessions,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            prepare_dispatch=bound_child_dispatch_preparer(host),
            run_child=bound_child_runner(
                telemetry=NOOP_TELEMETRY,
                orchestrator=host,
                repository=session.execution.session_repository,
                session=session,
                fetched_buffer=buffer,
                parent_session_id=session_id,
                persist_child_runtime=persist,
                claim_child=claim,
                renew_child=renew,
                load_child=pg[0].load_child_session,
                restore_child_attachments=lambda child, context: restore_child_attachments(
                    *ports(pg), session, child, context
                ),
            ),
        )
        host._subagent_host = subagents
        await drive(
            session,
            session_id,
            host,
            host.prepare_run("cancel child then read"),
            fetched_buffer=buffer,
        )
        resource = registry.manifest()[0].resource_id
        effects = registry.conversion_effects(resource)
        assert effects and fetch.await_count == 1 and child_calls == 1
        assert [item[0] for item in sink_owners] == [resource]
        durable_resources = await pg[0].list_fetched_resources(
            owner_id=OWNER, run_id=session.run_id
        )
        assert [
            (item.resource_id, item.capabilities.get("resource_kind")) for item in durable_resources
        ] == [
            (resource, "web"),
            (f"{resource}-conversion", "conversion_snapshot"),
        ]
        rows = await pg[0].list_child_sessions(owner_id=OWNER, run_id=session.run_id)
        assert len(rows) == 1 and rows[0]["status"] == "cancelled"

    async def forbidden(*args, **kwargs):
        raise AssertionError("durable cancellation terminal must not fetch or parse")

    monkeypatch.setattr(
        "dlightrag.engine.agent.run.resources.registry.fetch_public_http", forbidden
    )
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.convert_resource", forbidden)
    async with ResourceRegistry(resource_secret=b"cancelled-url") as restored:
        snapshots = await restore_registry_fetches(
            *ports(pg), restored, owner_id=OWNER, run_id=session.run_id
        )
        assert snapshots[resource] == data
        assert await restored.materialize(resource) == data
        from tests.support.resources import call, tools

        read, _ = tools(restored)
        result = await call(read, resource_id=resource)
        assert result.is_error and "safety_refused" in result.text_content
        assert restored.conversion_effects(resource) == effects
