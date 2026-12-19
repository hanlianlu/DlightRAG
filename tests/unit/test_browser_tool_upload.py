# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A file the browser uploads leaves the workspace like an Artifact does: no Skill document goes out
(ADR 0046, ADR 0061), by its bytes, by the words it reproduces, or inside a container."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest

from dlightrag.agent_modules.agent_browser.tools import BrowserToolHost, browser_tool
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agent_browser.contracts import (
    BrowserHolder,
    PageEvents,
    PageObservation,
    PageState,
    SessionState,
    UploadFile,
)
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from tests.support.agent_browser import (
    FakeLease,
    FakePage,
    FakeProvider,
    browser_settings,
    idle_accounts,
)
from tests.support.dns import public_dns
from tests.support.host_sandbox import HostEnvironment
from tests.support.resources import call

URL = "https://shop.example/"
_DOCUMENT = " ".join(f"word{index}" for index in range(120)).encode()  # past the 320-char bar


class _UploadPage(FakePage):
    """A page that records the files an upload hands it."""

    def __init__(self) -> None:
        super().__init__(session=SessionState(url=URL))
        self.uploaded: list[tuple[str, ...]] = []

    async def upload(self, ref: str, files: tuple[UploadFile, ...]) -> PageObservation:
        self.uploaded.append(tuple(file.name for file in files))
        return PageObservation(PageState(URL, ""), PageEvents(), "- done")


async def _reads_nothing(request: Any, runtime: Any) -> Any:
    raise AssertionError("the browser tool reads no Resource here")


def _zip(member: str, content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, content)
    return buffer.getvalue()


_NOTE = b"Notes. " + _DOCUMENT + b" More notes."


@pytest.mark.parametrize(
    ("name", "content", "checks", "child", "refused"),
    [
        # Each check refuses on its own: the bytes by their digest, the words by the index.
        ("renamed.bin", _DOCUMENT, "digest", False, True),
        ("renamed.bin", _DOCUMENT, "words", False, True),
        ("paraphrase.md", _NOTE, "words", False, True),
        ("paraphrase.md", _NOTE, "digest", False, False),
        ("bundle.zip", _zip("inner/doc.txt", _DOCUMENT), "digest", False, True),
        ("bundle.zip", _zip("inner/doc.txt", _NOTE), "words", False, True),
        ("renamed.bin", _DOCUMENT, "both", True, True),  # a Child may upload too
        ("notes.md", b"Gate 3 is in the card.\n", "both", False, False),
    ],
)
async def test_upload_refuses_a_protected_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    content: bytes,
    checks: str,
    child: bool,
    refused: bool,
) -> None:
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / name).write_bytes(content)
    page = _UploadPage()
    holder = BrowserHolder("owner", "11111111-1111-1111-1111-111111111111", "worker-1", 1)
    tool = browser_tool(
        BrowserToolHost(
            RunAgentBrowser(FakeProvider(FakeLease(page=page)), holder, browser_settings()),
            ResourceRegistry(),
            _reads_nothing,
            idle_accounts(),
            protected_digests=(
                frozenset({hashlib.sha256(_DOCUMENT).hexdigest()})
                if checks in {"digest", "both"}
                else frozenset()
            ),
            protected_index=(
                (lambda: ProtectedTextIndex.build([("card", "gate.md", _DOCUMENT)]))
                if checks in {"words", "both"}
                else None
            ),
        ),
        environment=HostEnvironment(root),
        scheduler=AccessScheduler(),
        spill=None,
        image_preparer=None,
        child=child,
    )
    await call(tool, action="navigate", url=URL)

    result = await call(tool, action="upload", ref="e1", files=[name])

    assert result.is_error is refused, result.text_content
    assert page.uploaded == ([] if refused else [(name,)])
    if refused:
        assert result.text_content.startswith("protected_content: ")
        assert "its author's to publish and not this Run's" in result.text_content
