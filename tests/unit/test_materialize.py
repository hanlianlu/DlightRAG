# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""materialize: a Resource's admitted bytes become a workspace file, and nothing else happens."""

import hashlib
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from dlightrag.agent_modules.resources.tools import make_admitted_bytes_reader
from dlightrag.engine.agent.environment import agentspace as local
from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import (
    BrowserResourceInput,
    FetchedResourceBytes,
    ResourceEffectOwner,
    ResourceRegistry,
)
from dlightrag.engine.agent.session.ids import IntentId
from dlightrag.engine.agent.tools.contracts import (
    AgentspaceInventoryFacts,
    AgentspacePathFact,
    AgentTool,
    SourceReachFact,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    GrepArgs,
    ReadArgs,
    grep_tool,
    materialize_tool,
    read_tool,
)
from dlightrag.engine.public_http import PublicHttpPolicyError
from tests.support.agent_browser import RecordingRenderer
from tests.support.dns import public_dns
from tests.support.host_sandbox import HostEnvironment
from tests.support.public_http import serve_public_http
from tests.support.resources import call, tools
from tests.support.tool_helpers import recording_tool_runtime, tool_runtime

# CRLF line ends and a quoted newline: what MarkItDown's text view of a CSV does not keep.
CSV = b'"Month", "1958"\r\n"JAN", 340\r\n"NOTE", "two\r\nlines"\r\n'
URL = "https://example.com/airtravel.csv"
DESTINATION = "tmp/data.csv"


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """The public Web, serving the CSV, and every request a Run sent it."""
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    requests: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=CSV, headers={"content-type": "text/csv"})

    serve_public_http(monkeypatch, serve)
    return requests


class Run:
    """One Run's registry, what its sink made durable, and what its uploads cost to load."""

    def __init__(self, **limits: Any) -> None:
        self.stored: list[tuple[FetchedResourceBytes, ResourceEffectOwner | None]] = []
        self.loads = 0
        self.registry = ResourceRegistry(fetched_bytes_sink=self._store, **limits)

    async def __aenter__(self) -> Run:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.registry.aclose()

    async def _store(
        self, fetched: FetchedResourceBytes, owner: ResourceEffectOwner | None
    ) -> None:
        self.stored.append((fetched, owner))

    async def _load(self) -> bytes:
        self.loads += 1
        return CSV

    async def download(self) -> str:
        return await self.registry.admit_browser_resource(
            BrowserResourceInput("browser_download", CSV, "airtravel.csv", "text/csv", URL),
            effect_owner=ResourceEffectOwner("parent", IntentId.new()),
            index=0,
        )

    async def upload(self) -> str:
        return self.registry.register(
            ResourceInput(filename="airtravel.csv", declared_mime="text/csv", loader=self._load)
        )

    async def fetched(self) -> str:
        """A URL the Run read, as the model reads one before it copies it."""
        resource_id = self.registry.register_agent_url(URL)
        read, _ = tools(self.registry)
        await call(read, resource_id=resource_id)
        return resource_id

    async def restored(self) -> str:
        self.registry.restore_fetched_resource(
            resource_id="res-restored",
            ordinal=0,
            filename="airtravel.csv",
            mime_type="text/csv",
            url=URL,
            content=CSV,
            admission_origin="agent",
            acquisition="direct_http",
        )
        return "res-restored"


def workspace(tmp_path: Path) -> HostEnvironment:
    """A workspace whose destination already holds a file, which a copy replaces."""
    (tmp_path / "tmp").mkdir()
    (tmp_path / DESTINATION).write_bytes(b"old")
    return HostEnvironment(tmp_path)


def copying(env: HostEnvironment, registry: ResourceRegistry) -> AgentTool:
    return materialize_tool(
        env, AccessScheduler(), admitted_bytes_reader=make_admitted_bytes_reader(registry)
    )


async def copy(
    tool: AgentTool,
    resource_id: str,
    path: str = DESTINATION,
    *,
    runtime: ToolRuntime | None = None,
) -> ToolResult:
    arguments = tool.input_model.model_validate({"resource_id": resource_id, "path": path})
    return await tool.execute(arguments, runtime or recording_tool_runtime([]))


@pytest.mark.parametrize(
    ("admit", "settles_again", "has_address"),
    [
        (Run.download, False, True),
        (Run.upload, False, False),
        (Run.fetched, True, True),
        (Run.restored, False, True),
    ],
    ids=["download", "upload", "fetched", "restored"],
)
async def test_a_resource_copies_byte_for_byte_and_is_accounted_like_write(
    tmp_path: Path,
    web: list[httpx.Request],
    admit: Any,
    settles_again: bool,
    has_address: bool,
) -> None:
    async with Run() as run:
        resource_id = await admit(run)
        tool = copying(workspace(tmp_path), run.registry)
        requests, settlements = len(web), len(run.stored)
        updates: list[ToolResult] = []
        runtime = recording_tool_runtime(updates, tool_name="materialize")

        result = await copy(tool, resource_id, runtime=runtime)

        assert result.is_error is False, result.text_content
        assert (tmp_path / DESTINATION).read_bytes() == CSV
        assert result.text_content == (
            f"materialized {resource_id} to {DESTINATION} (text/csv, {len(CSV)} bytes)"
        )
        mode = (tmp_path / DESTINATION).stat().st_mode
        assert result.effects == ToolEffects(
            workspace_inventory=AgentspaceInventoryFacts(
                upserts=(
                    AgentspacePathFact(
                        DESTINATION, "file", len(CSV), mode, hashlib.sha256(CSV).hexdigest()
                    ),
                )
            ),
            # A Resource with a public address is one the copy reached; an upload has none.
            reached=(SourceReachFact(resource_id, URL, "copied"),) if has_address else (),
        )
        assert updates[0].subject == DESTINATION
        # Copying never sends a request. Web bytes a Run holds settle again with the copying
        # call, as with a repeated read, and bytes that are already durable do not.
        assert len(web) == requests
        assert len(run.stored) == settlements + settles_again
        if settles_again:
            fetched, owner = run.stored[-1]
            assert fetched.content == CSV
            assert owner == ResourceEffectOwner(runtime.execution_scope, runtime.intent_id)


async def test_bytes_with_no_declared_type_are_reported_as_opaque(tmp_path: Path) -> None:
    async with ResourceRegistry() as registry:
        resource_id = registry.register(ResourceInput(filename="blob.bin", content=b"\x00\x01"))

        result = await copy(copying(workspace(tmp_path), registry), resource_id, "tmp/blob.bin")

    assert result.text_content == (
        f"materialized {resource_id} to tmp/blob.bin (application/octet-stream, 2 bytes)"
    )
    assert (tmp_path / "tmp/blob.bin").read_bytes() == b"\x00\x01"


async def test_an_upload_loads_once_however_often_it_is_copied_and_read(tmp_path: Path) -> None:
    async with Run() as run:
        resource_id = await run.upload()
        tool = copying(workspace(tmp_path), run.registry)
        read, _ = tools(run.registry)

        await copy(tool, resource_id)
        await copy(tool, resource_id, "tmp/again.csv")
        await call(read, resource_id=resource_id)

        assert run.loads == 1
        assert (tmp_path / "tmp/again.csv").read_bytes() == CSV


async def test_unread_search_link_copies_without_putting_content_in_context(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    async with Run() as run:
        link = run.registry.register_discovered_link(URL)
        assert link is not None
        result = await copy(copying(workspace(tmp_path), run.registry), link)
        assert not result.is_error, result.text_content
        assert link in result.text_content and "JAN" not in result.text_content
        assert not result.effects.evidence_sources
        assert (tmp_path / DESTINATION).read_bytes() == CSV
        assert len(web) == 1 and run.stored[0][0].content == CSV


async def test_materialize_url_reuses_the_readers_text_without_admitting_evidence(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    async with Run() as run:
        tool = copying(workspace(tmp_path), run.registry)
        result = await call(tool, url=URL, path="tmp/source.md", format="markdown")
        assert not result.is_error, result.text_content
        assert not result.effects.evidence_sources
        assert "text/markdown" in result.text_content and "JAN" not in result.text_content
        text = (tmp_path / "tmp/source.md").read_text()
        assert "JAN" in text and "340" in text
        read = await run.registry.read(run.stored[0][0].resource_id, max_window_tokens=500)
        assert read.content == text
        assert len(web) == 1


# What a converted document can hold besides a line feed: a form feed, U+2028 and NEL, which stay
# inside a line (ripgrep does not count them), and a lone carriage return and a CRLF pair, which
# are line breaks.
_LINES = (
    "# Heading\n",
    "alpha\x0cstill alpha\n",
    "beta\u2028still beta\n",
    "gamma\x85still gamma\n",
    "delta\rstill delta\n",
    "needle on the seventh line\r\n",
    "\n",
    "needle again, on the ninth\n",
    "last, with no line feed",
)


async def test_a_copy_read_and_read_resource_number_its_lines_alike(tmp_path: Path) -> None:
    """``materialize(format='markdown')`` writes the text a read pages, with every line break a line
    feed: line N of the copy is ``read_resource(offset=N, limit=1)``, ``read``'s line N and the
    line ``grep`` prints, whichever way the document broke its lines."""
    text = "".join(_LINES)
    async with Run() as run:
        resource_id = run.registry.register(
            ResourceInput(filename="notes.md", content=text.encode(), declared_mime="text/markdown")
        )
        env = workspace(tmp_path)
        copied = await call(
            copying(env, run.registry),
            resource_id=resource_id,
            path="tmp/copy.md",
            format="markdown",
        )
        assert not copied.is_error, copied.text_content
        copy = (tmp_path / "tmp/copy.md").read_bytes().decode()
        assert "\r" not in copy
        file_lines = copy.split("\n")
        read_resource, _ = tools(run.registry)

        for number in range(1, len(file_lines) + 1):
            page = await call(read_resource, resource_id=resource_id, offset=number, limit=1)
            assert not page.is_error, page.text_content
            assert f"lines {number}-{number}" in page.text_content
            body = page.text_content.split("\n", 1)[1].removesuffix(page.protected_text)
            assert body.strip("\n") == file_lines[number - 1].strip("\n"), number
            shown = await read_tool(env, AccessScheduler()).execute(
                ReadArgs(path="tmp/copy.md", offset=number, limit=1), tool_runtime()
            )
            line = re.sub(r"\n?\[\d+ more lines; [^\]]*\]$", "", shown.text_content)
            assert line.rstrip("\n") == file_lines[number - 1], number

        found = await call(read_resource, resource_id=resource_id, find="NEEDLE")
        listed = [int(row.split(":", 1)[0]) for row in found.text_content.splitlines()[1:3]]
        if shutil.which("rg") is None:  # pragma: no cover - the sandbox image ships ripgrep
            pytest.skip("ripgrep is not installed")
        grepped = await grep_tool(env, AccessScheduler()).execute(
            GrepArgs(pattern="needle", path="tmp/copy.md", ignore_case=True), tool_runtime()
        )
        printed = [int(row.split(":")[1]) for row in grepped.text_content.splitlines()]
        assert listed == printed == [7, 9]


async def test_a_bare_handle_restores_held_bytes_and_never_acquires_a_link(
    web: list[httpx.Request],
) -> None:
    async with Run() as run:
        link = run.registry.register_discovered_link(URL)
        assert link is not None
        reader = make_admitted_bytes_reader(run.registry)

        refused = await reader(link, recording_tool_runtime([]))

        assert isinstance(refused, ToolResult) and refused.is_error
        assert "holds no original bytes" in refused.text_content
        assert web == []


async def test_a_private_url_is_refused_as_read_resource_refuses_it_and_sends_nothing(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    async with Run() as run:
        tool = copying(workspace(tmp_path), run.registry)
        with pytest.raises(PublicHttpPolicyError, match="requires a public host"):
            await call(tool, url="http://127.0.0.1/data.csv", path=DESTINATION)

    assert web == [] and (tmp_path / DESTINATION).read_bytes() == b"old"


async def test_a_failed_fetch_reports_its_status_and_not_the_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    serve_public_http(monkeypatch, lambda request: httpx.Response(404))
    async with Run() as run:
        result = await call(copying(workspace(tmp_path), run.registry), url=URL, path=DESTINATION)

    assert result.is_error and "HTTP 404" in result.text_content
    assert "example.com" not in result.text_content


async def test_a_page_with_a_snapshot_and_a_rendering_copies_the_snapshot(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    renderer = RecordingRenderer({URL: "<html><body>rendered</body></html>"})
    async with ResourceRegistry(page_renderer=renderer) as registry:
        read, _ = tools(registry, rendered=True)
        resource_id = registry.register_agent_url(URL)
        await call(read, resource_id=resource_id)
        await call(read, resource_id=resource_id, rendered=True)

        result = await copy(copying(workspace(tmp_path), registry), resource_id)

    assert result.is_error is False, result.text_content
    assert (tmp_path / DESTINATION).read_bytes() == CSV
    assert (len(web), renderer.calls) == (1, [URL])


def sound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The workspace is as a Run finds it."""


def latch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A symbolic link left in the workspace latches it."""
    (tmp_path / "link").symlink_to("elsewhere")


def fill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A workspace whose quota is eight bytes."""
    monkeypatch.setattr(local, "WORKSPACE_MAX_BYTES", 8)


def occupy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A directory where the file is to go."""
    (tmp_path / DESTINATION).mkdir(parents=True)


def entries(root: Path) -> list[str]:
    """Everything a workspace holds, as a refused call must leave it."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


@pytest.mark.parametrize(
    ("prepare", "path", "limits", "complaint", "loads"),
    [
        pytest.param(latch, DESTINATION, {}, "workspace integrity latched", 0, id="latched"),
        pytest.param(fill, DESTINATION, {}, "workspace quota exceeded", 1, id="full"),
        pytest.param(sound, "../x", {}, "path must not escape the workspace", 0, id="escaping"),
        pytest.param(occupy, DESTINATION, {}, "cannot overwrite a directory", 0, id="directory"),
        pytest.param(
            sound,
            DESTINATION,
            {"max_total_attachment_bytes": 8},
            "total attachment bytes exceeded",
            1,
            id="allowance",
        ),
    ],
)
async def test_a_refused_copy_writes_nothing_and_loads_only_what_it_must(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepare: Callable[[Path, pytest.MonkeyPatch], None],
    path: str,
    limits: dict[str, int],
    complaint: str,
    loads: int,
) -> None:
    prepare(tmp_path, monkeypatch)
    env = HostEnvironment(tmp_path)
    before = entries(tmp_path)
    async with Run(**limits) as run:
        resource_id = await run.upload()

        result = await copy(copying(env, run.registry), resource_id, path)

        assert result.is_error is True
        assert complaint in result.text_content
        assert result.effects == ToolEffects()
        assert run.loads == loads
    assert entries(tmp_path) == before
    assert not (tmp_path.parent / "x").exists()
    assert env.quota_violation is None, "a refused copy latches nothing"
