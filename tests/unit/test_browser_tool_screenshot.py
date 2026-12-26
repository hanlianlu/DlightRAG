# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A screenshot's result names how the Answer shows it, and that reference opens for its owner.

The settlement of an attachment, what an Answer may place and the run-resource reader each have
tests of their own. This follows one screenshot through all of them, from the sentence the model
reads to the bytes the reader is served.
"""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PIL import Image

from dlightrag.adapters.http.browser.run_resources import RUN_RESOURCE_URL_BASE, run_resource_url
from dlightrag.agent_modules.agent_browser.tools import BrowserToolHost, browser_tool
from dlightrag.application.answer.results import project_answer_result, store_answer_result
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agent_browser.contracts import BrowserHolder
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser
from dlightrag.engine.agent.run.execution.restore import hold_placed_images
from dlightrag.engine.agent.run.resource_settlement import attached_resource_update
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.tools.contracts import ResourceAttachmentBytes, ToolResult
from dlightrag.engine.evidence.citations.media import held_evidence_images, placed_image_ids
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.records import RunFetchedResource
from tests.support.agent_browser import (
    FakeLease,
    FakePage,
    FakeProvider,
    browser_settings,
    idle_accounts,
)
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    build_answer_service,
    run_record,
)
from tests.support.dns import public_dns
from tests.support.reader_gate import reader_of
from tests.support.resources import call, png, preparer

RUN_ID = "0199a0a0-0000-7000-8000-0000000000aa"
HOLDER = BrowserHolder(ANSWER_OWNER, RUN_ID, "worker-1", 1)


@pytest.fixture(autouse=True)
def _public_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """``shop.example`` is a public host, as the URL check the tool makes requires."""
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)


async def _screenshot(url: str, picture: bytes, **arguments: Any) -> ToolResult:
    """What the tool answers a screenshot with, when the page at ``url`` looks like ``picture``."""

    async def reads_nothing(request: Any, runtime: Any) -> Any:
        raise AssertionError("a screenshot reads no Resource")

    browser = RunAgentBrowser(
        FakeProvider(FakeLease(page=FakePage(png=picture))), HOLDER, browser_settings()
    )
    tool = browser_tool(
        BrowserToolHost(browser, ResourceRegistry(), reads_nothing, idle_accounts()),
        environment=None,
        scheduler=AccessScheduler(),
        spill=None,
        image_preparer=preparer(),
        child=False,
    )
    await call(tool, action="navigate", url=url)
    return await call(tool, action="screenshot", **arguments)


def _settled(attached: ResourceAttachmentBytes) -> RunFetchedResource:
    """The row of the Run a settlement writes for this attachment, as the store reads it back."""
    row = attached_resource_update(attached, session_id="session", intent_id="intent").resource
    return RunFetchedResource(
        resource_id=row.resource_id,
        ordinal=row.ordinal,
        digest=row.blob_digest,
        filename=row.safe_name,
        mime_type=row.media_type,
        source_locator=row.source_locator,
        capabilities=row.capabilities,
    )


async def _images_shown(store: FakeRunStore, owner_id: str, answer: str) -> list[dict[str, Any]]:
    """The images this Answer of ``owner_id``'s Run shows, as the Web addresses them."""
    session = cast(RunSession, SimpleNamespace(owner_id=owner_id, run_id=RUN_ID))
    placed = placed_image_ids(answer)
    held = await hold_placed_images(cast(Any, store), session, placed, lineage=None)
    stored = store_answer_result(
        answer=answer,
        contexts={},
        sources=[],
        evidence_images=held_evidence_images(placed, held=held, run_id=RUN_ID),
        trace={},
        image_descriptions=[],
    )
    projected = project_answer_result(
        stored, run_id=RUN_ID, run_resource_prefix=RUN_RESOURCE_URL_BASE, reader=reader_of()
    )
    return projected["evidence_images"]


async def test_the_reference_shows_the_screenshot_to_the_runs_owner_and_to_nobody_else() -> None:
    # A page writes its own path, and a bracket in one must not break the reference.
    shot = await _screenshot("https://shop.example/list](x)?page=2", png())

    (attached,) = shot.effects.attached_resources
    reference = shot.text_content.partition("To show the reader this image: ")[2]
    assert reference == f"![Screenshot of shop.example](evidence:{attached.resource_id})"
    # Shown is not cited: the pixels back no claim.
    assert shot.effects.evidence_sources == ()

    row = _settled(attached)
    store = FakeRunStore(run=run_record(run_id=RUN_ID), blobs={row.digest: attached.content})
    store._resources = (row,)  # noqa: SLF001 - the store double's own catalog
    read_resource = build_answer_service(store=store).artifacts.read_resource
    answer = f"Page 2 of the list:\n\n{reference}"

    [image] = await _images_shown(store, ANSWER_OWNER, answer)
    served = await read_resource(
        owner_id=ANSWER_OWNER, run_id=RUN_ID, resource_id=attached.resource_id
    )
    assert image["url"] == run_resource_url(RUN_ID, attached.resource_id)
    assert served is not None
    assert (served[0].mime_type, served[1]) == (attached.mime_type, attached.content)

    # The same words in another owner's Answer show nothing, and the address opens nothing.
    assert await _images_shown(store, "another-owner", answer) == []
    assert (
        await read_resource(
            owner_id="another-owner", run_id=RUN_ID, resource_id=attached.resource_id
        )
        is None
    )


async def test_a_page_scaled_down_to_fit_says_from_what_size_to_what() -> None:
    """The reader is shown the picture the model was given, so a long page may be a thin strip."""
    long_page = BytesIO()
    Image.new("RGB", (1280, 6400), (20, 10, 0)).save(long_page, "PNG")

    whole = await _screenshot("https://shop.example/", long_page.getvalue(), full_page=True)
    fitting = await _screenshot("https://shop.example/", png())

    (attached,) = whole.effects.attached_resources
    assert Image.open(BytesIO(attached.content)).size == (307, 1536)
    assert "scaled down from 1280x6400 to 307x1536 pixels" in whole.text_content
    assert "scaled down" not in fitting.text_content
