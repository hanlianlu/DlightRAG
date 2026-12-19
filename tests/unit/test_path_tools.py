# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Path tool behavior: edit matches, directory read, oversized guard, bash env."""

import hashlib
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.environment.errors import (
    TOOL_RESULT_MAX_BYTES,
    FullOutputUnavailable,
)
from dlightrag.engine.agent.tools.contracts import (
    CommittedOutput,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    BashArgs,
    EditArgs,
    EditOperation,
    FindArgs,
    GrepArgs,
    ReadArgs,
    ReadResourceArgs,
    ViewArgs,
    WriteArgs,
    bash_tool,
    edit_tool,
    find_tool,
    grep_tool,
    preview_or_spill,
    read_resource_tool,
    read_tool,
    view_tool,
    write_tool,
)
from tests.support.host_sandbox import HostEnvironment
from tests.support.path_tools import path_tools
from tests.support.tool_helpers import recording_tool_runtime, tool_runtime


def _env(tmp_path: Path) -> tuple[HostEnvironment, AccessScheduler]:
    return HostEnvironment(tmp_path), AccessScheduler()


def _require(*names: str) -> None:
    """Skip where a search tool the sandbox image ships is not installed on the test host."""
    for name in names:
        if shutil.which(name) is None:
            pytest.skip(f"{name} not installed")


@pytest.mark.asyncio
async def test_batch_edit_is_unique_atomic_and_returns_a_patch(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    original = "alpha beta alpha\nlast line\n"
    await writer.execute(WriteArgs(path="note.txt", content=original), tool_runtime())
    ambiguous = await editor.execute(
        EditArgs(
            path="note.txt",
            edits=[EditOperation(old_text="alpha", new_text="A")],
        ),
        tool_runtime(),
    )
    assert ambiguous.is_error is True
    assert "matches 2 times" in ambiguous.text_content
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == original

    rejected = await editor.execute(
        EditArgs(
            path="note.txt",
            edits=[
                EditOperation(old_text="alpha beta", new_text="first"),
                EditOperation(old_text="missing", new_text="x"),
            ],
        ),
        tool_runtime(),
    )
    assert rejected.is_error is True
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == original

    done = await editor.execute(
        EditArgs(
            path="note.txt",
            edits=[
                EditOperation(old_text="alpha beta", new_text="first"),
                EditOperation(old_text="last line", new_text="final"),
            ],
        ),
        tool_runtime(),
    )
    assert done.is_error is False
    assert "first change line 1" in done.text_content
    assert "--- note.txt" in done.text_content
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "first alpha\nfinal\n"


@pytest.mark.asyncio
async def test_edit_names_a_symbol_and_a_marker_region(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    original = (
        "class Case:\n"
        "    scale = 1.0\n"
        "\n"
        "    def validate(self, row):\n"
        "        return row * 2\n"
        "\n"
        "# ===== A =====\n"
        "OLD = 1\n"
        "# ===== B =====\n"
        "AFTER = 2\n"
    )
    await writer.execute(WriteArgs(path="model.py", content=original), tool_runtime())
    result = await editor.execute(
        EditArgs(
            path="model.py",
            edits=[
                EditOperation(symbol="Case.scale", new_text="scale = 2.0"),
                EditOperation(
                    start_marker="# ===== A =====",
                    end_marker="# ===== B =====",
                    new_text="NEW = 2",
                ),
            ],
        ),
        tool_runtime(),
    )
    assert result.is_error is False
    assert 'symbol "Case.scale"' in result.text_content
    assert 'between "# ===== A =====' in result.text_content
    assert "--- model.py" in result.text_content
    assert (tmp_path / "model.py").read_text(encoding="utf-8") == (
        "class Case:\n"
        "    scale = 2.0\n"
        "\n"
        "    def validate(self, row):\n"
        "        return row * 2\n"
        "\n"
        "# ===== A =====\n"
        "NEW = 2\n"
        "# ===== B =====\n"
        "AFTER = 2\n"
    )


@pytest.mark.asyncio
async def test_edit_restores_the_newline_style_it_presented(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    editor = edit_tool(env, scheduler)
    (tmp_path / "crlf.py").write_bytes(b"VALUE = 1\r\nOTHER = 2\r\n")
    result = await editor.execute(
        EditArgs(path="crlf.py", edits=[EditOperation(symbol="VALUE", new_text="VALUE = 10")]),
        tool_runtime(),
    )
    assert result.is_error is False
    assert (tmp_path / "crlf.py").read_bytes() == b"VALUE = 10\r\nOTHER = 2\r\n"


@pytest.mark.asyncio
async def test_refused_region_edit_leaves_the_file_untouched(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    original = "VALUE = 1\nVALUE = 2\n"
    await writer.execute(WriteArgs(path="dup.py", content=original), tool_runtime())
    result = await editor.execute(
        EditArgs(path="dup.py", edits=[EditOperation(symbol="VALUE", new_text="VALUE = 3")]),
        tool_runtime(),
    )
    assert result.is_error is True
    assert "defined 2 times" in result.text_content
    assert (tmp_path / "dup.py").read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_edit_tool_reports_a_refused_target_pairing(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    await writer.execute(WriteArgs(path="note.py", content="VALUE = 1\n"), tool_runtime())
    result = await editor.execute(
        EditArgs(
            path="note.py",
            edits=[
                EditOperation(old_text="VALUE = 1", symbol="VALUE", new_text="VALUE = 2"),
            ],
        ),
        tool_runtime(),
    )
    assert result.is_error is True
    assert "name exactly one target" in result.text_content
    assert (tmp_path / "note.py").read_text(encoding="utf-8") == "VALUE = 1\n"


@pytest.mark.asyncio
async def test_edit_preserves_the_byte_order_mark_it_presented(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    editor = edit_tool(env, scheduler)
    cases = {
        "utf16le.py": (b"\xff\xfe" + "VALUE = 1\r\nOTHER = 2\r\n".encode("utf-16-le"), "utf-16"),
        "utf16be.py": (b"\xfe\xff" + "VALUE = 1\nOTHER = 2\n".encode("utf-16-be"), "utf-16"),
        "utf8bom.py": (b"\xef\xbb\xbfVALUE = 1\nOTHER = 2\n", "utf-8-sig"),
    }
    for name, (raw, codec) in cases.items():
        (tmp_path / name).write_bytes(raw)
        result = await editor.execute(
            EditArgs(path=name, edits=[EditOperation(symbol="VALUE", new_text="VALUE = 10")]),
            tool_runtime(),
        )
        assert result.is_error is False, result.text_content
        written = (tmp_path / name).read_bytes()
        assert written.startswith(
            b"\xff\xfe"
            if name == "utf16le.py"
            else b"\xfe\xff"
            if name == "utf16be.py"
            else b"\xef\xbb\xbf"
        )
        assert "VALUE = 10" in written.decode(codec)


@pytest.mark.asyncio
async def test_edit_batch_mixes_all_three_target_kinds(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    original = "VALUE = 1\n# ===== A =====\nOLD = 2\n# ===== B =====\ndef extra():\n    return 0\n"
    await writer.execute(WriteArgs(path="mixed.py", content=original), tool_runtime())
    result = await editor.execute(
        EditArgs(
            path="mixed.py",
            edits=[
                EditOperation(old_text="VALUE = 1", new_text="VALUE = 10"),
                EditOperation(
                    start_marker="# ===== A =====",
                    end_marker="# ===== B =====",
                    new_text="NEW = 2",
                ),
                EditOperation(symbol="extra", new_text="def extra():\n    return 1\n"),
            ],
        ),
        tool_runtime(),
    )
    assert result.is_error is False, result.text_content
    assert (tmp_path / "mixed.py").read_text(encoding="utf-8") == (
        "VALUE = 10\n# ===== A =====\nNEW = 2\n# ===== B =====\ndef extra():\n    return 1\n"
    )


@pytest.mark.asyncio
async def test_edit_markers_work_in_a_non_python_file(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    original = "# A\nold text\n# B\ntail\n"
    await writer.execute(WriteArgs(path="notes.md", content=original), tool_runtime())
    result = await editor.execute(
        EditArgs(
            path="notes.md",
            edits=[EditOperation(start_marker="# A", end_marker="# B", new_text="new text")],
        ),
        tool_runtime(),
    )
    assert result.is_error is False, result.text_content
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "# A\nnew text\n# B\ntail\n"


@pytest.mark.asyncio
async def test_edit_renders_an_applicable_diff_for_a_partial_line_edit(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    await writer.execute(
        WriteArgs(path="note.txt", content="TODO: fix this\nkeep\n"), tool_runtime()
    )
    result = await editor.execute(
        EditArgs(path="note.txt", edits=[EditOperation(old_text="TODO: ", new_text="")]),
        tool_runtime(),
    )
    assert result.is_error is False, result.text_content
    assert "-TODO: fix this" in result.text_content
    assert "+fix this" in result.text_content
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "fix this\nkeep\n"


@pytest.mark.asyncio
async def test_edit_merges_two_edits_on_one_line_in_its_diff(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    await writer.execute(WriteArgs(path="same.txt", content="A = 1; B = 2\nnext\n"), tool_runtime())
    result = await editor.execute(
        EditArgs(
            path="same.txt",
            edits=[
                EditOperation(old_text="1", new_text="10"),
                EditOperation(old_text="2", new_text="20"),
            ],
        ),
        tool_runtime(),
    )
    assert result.is_error is False, result.text_content
    assert result.text_content.count("-A = 1; B = 2") == 1
    assert result.text_content.count("+A = 10; B = 20") == 1
    assert (tmp_path / "same.txt").read_text(encoding="utf-8") == "A = 10; B = 20\nnext\n"


@pytest.mark.asyncio
async def test_edit_hands_a_large_region_diff_to_the_reader(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    editor = edit_tool(env, scheduler)
    body = "".join(f"line {index}\n" for index in range(500))
    await writer.execute(
        WriteArgs(path="big.txt", content=f"# A\n{body}# B\ntail\n"), tool_runtime()
    )
    result = await editor.execute(
        EditArgs(
            path="big.txt",
            edits=[EditOperation(start_marker="# A", end_marker="# B", new_text="one line")],
        ),
        tool_runtime(),
    )
    assert result.is_error is False, result.text_content
    assert "diff omitted" in result.text_content
    assert (tmp_path / "big.txt").read_text(encoding="utf-8") == "# A\none line\n# B\ntail\n"


@pytest.mark.asyncio
async def test_directory_read_is_sorted(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / "z").mkdir()
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    reader = read_tool(env, scheduler)
    result = await reader.execute(ReadArgs(path="."), tool_runtime())
    assert result.text_content.index("a.txt") < result.text_content.index("z")


async def test_directory_read_cursor_continues_and_rejects_mutation(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    reader = read_tool(env, scheduler)

    first = await reader.execute(ReadArgs(path=".", limit=2), tool_runtime())
    cursor_match = re.search(r"cursor='([^']+)'", first.protected_text)
    assert cursor_match is not None
    cursor = cursor_match.group(1)
    second = await reader.execute(ReadArgs(path=".", cursor=cursor, limit=2), tool_runtime())
    assert second.text_content.endswith("\tc")

    (tmp_path / "d").write_text("d", encoding="utf-8")
    stale = await reader.execute(ReadArgs(path=".", cursor=cursor, limit=2), tool_runtime())
    assert stale.is_error is True
    assert "directory changed" in stale.text_content


async def test_directory_continuation_is_canonical_and_fully_bounded(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    for index in range(600):
        (tmp_path / f"entry-{index:04}.txt").write_text("x", encoding="utf-8")
    redundant = "./" * 1000 + "."

    result = await read_tool(env, scheduler).execute(
        ReadArgs(path=redundant, limit=500),
        tool_runtime(),
    )

    assert result.is_error is False
    assert len(result.text_content.encode("utf-8")) <= TOOL_RESULT_MAX_BYTES
    assert "read(path='.', cursor=" in result.protected_text
    assert redundant not in result.text_content
    with pytest.raises(ValidationError):
        ReadArgs(path="./" * 30000 + ".")


async def test_read_file_continuation_uses_canonical_bounded_path(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / "big.txt").write_text("\n".join(f"line-{i}" for i in range(3000)))
    redundant = "./" * 1000 + "big.txt"

    result = await read_tool(env, scheduler).execute(
        ReadArgs(path=redundant),
        tool_runtime(),
    )

    assert len(result.text_content.encode("utf-8")) <= TOOL_RESULT_MAX_BYTES
    assert result.protected_text == "read(path='big.txt', offset=2000)"
    assert redundant not in result.text_content


async def test_read_continuation_round_trips_backslash_path(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    name = "back\\slash.txt"
    (tmp_path / name).write_text("\n".join(f"line-{index}" for index in range(3000)))

    result = await read_tool(env, scheduler).execute(ReadArgs(path=name), tool_runtime())

    assert result.protected_text == f"read(path={name!r}, offset=2000)"
    assert len(result.text_content.encode("utf-8")) <= TOOL_RESULT_MAX_BYTES


async def test_read_large_limit_is_schema_bounded_and_page_work_is_line_bounded(
    tmp_path: Path,
) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / "many.txt").write_text("\n".join("x" for _ in range(10_000)))

    result = await read_tool(env, scheduler).execute(
        ReadArgs(path="many.txt", limit=100_000),
        tool_runtime(),
    )

    assert len(result.text_content.splitlines()) <= 2000
    assert result.protected_text == "read(path='many.txt', offset=2000)"
    with pytest.raises(ValidationError):
        ReadArgs(path="many.txt", limit=100_001)


async def test_read_paginates_at_2000_lines_with_continuation(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    text = "".join(f"line {i}\n" for i in range(1, 2005))
    (tmp_path / "big.txt").write_text(text, encoding="utf-8")
    reader = read_tool(env, scheduler)

    first = await reader.execute(ReadArgs(path="big.txt"), tool_runtime())

    assert first.text_content.startswith("line 1\n")
    assert "line 1999" in first.text_content
    assert "line 2000\n" not in first.text_content
    assert "more lines; read(path='big.txt', offset=2000)" in first.text_content
    assert first.protected_text == "read(path='big.txt', offset=2000)"

    second = await reader.execute(ReadArgs(path="big.txt", offset=2000), tool_runtime())
    assert second.text_content.startswith("line 2000")
    assert "line 2004" in second.text_content
    assert second.protected_text == ""


async def test_read_states_the_path_and_lines_it_answered_with_as_facts(tmp_path: Path) -> None:
    """A step card states a read by what it covered, not by repeating the page."""
    env, scheduler = _env(tmp_path)
    (tmp_path / "note.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    result = await read_tool(env, scheduler).execute(ReadArgs(path="note.txt"), tool_runtime())

    # The lines the model holds and the digest of the file they are of: what a Skill's required
    # read is judged by, with no word of Skills in the tool.
    assert result.facts == {
        "path": "note.txt",
        "lines_read": 3,
        "line_start": 1,
        "line_end": 3,
        "total_lines": 3,
        "sha256": hashlib.sha256(b"one\ntwo\nthree\n").hexdigest(),
        "truncated": False,
    }


async def test_a_paged_read_states_how_much_of_the_file_this_page_showed(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    text = "".join(f"line {i}\n" for i in range(1, 2005))
    (tmp_path / "big.txt").write_text(text, encoding="utf-8")
    reader = read_tool(env, scheduler)

    first = await reader.execute(ReadArgs(path="big.txt"), tool_runtime())
    second = await reader.execute(ReadArgs(path="big.txt", offset=2000), tool_runtime())

    digest = hashlib.sha256(text.encode()).hexdigest()
    assert first.facts == {
        "path": "big.txt",
        "lines_read": 1999,
        "line_start": 1,
        "line_end": 1999,
        "total_lines": 2004,
        "sha256": digest,
        "truncated": True,
    }
    assert second.facts == {
        "path": "big.txt",
        "lines_read": 5,
        "line_start": 2000,
        "line_end": 2004,
        "total_lines": 2004,
        "sha256": digest,
        "truncated": False,
    }


async def test_read_numbers_lines_as_grep_does_across_a_form_feed(tmp_path: Path) -> None:
    """A copy a Resource was materialized to is read, searched and read again by one line number:
    a form feed or U+2028 in converted text is no line break to `grep`, so it is none to `read`."""
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "doc.txt").write_text("one\ntwo\x0cthree\u2028four\nfive\n", encoding="utf-8")

    found = await grep_tool(env, scheduler).execute(
        GrepArgs(pattern="five", literal=True), tool_runtime()
    )
    page = await read_tool(env, scheduler).execute(
        ReadArgs(path="doc.txt", offset=3), tool_runtime()
    )

    assert "doc.txt:3:five" in found.text_content
    assert page.text_content == "five"
    assert page.facts is not None and page.facts["total_lines"] == 3


async def test_read_missing_file_is_a_true_error(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    result = await read_tool(env, scheduler).execute(ReadArgs(path="gone.txt"), tool_runtime())
    assert result.is_error is True
    assert "file not found" in result.text_content


async def test_view_image_path_attaches_the_original_snapshot(tmp_path: Path) -> None:
    import io

    from PIL import Image

    env, scheduler = _env(tmp_path)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 90, 200)).save(buffer, "PNG")
    png = buffer.getvalue()
    (tmp_path / "chart.png").write_bytes(png)

    result = await view_tool(env, scheduler).execute(ViewArgs(path="chart.png"), tool_runtime())

    assert result.is_error is False
    from dlightrag.engine.agent.tool_content import tool_content_attachments

    (attachment,) = tool_content_attachments(result.parts)
    assert attachment.media_type == "image/png"
    assert attachment.data == png
    assert attachment.size_bytes == len(png)
    assert "image attachment" in result.text_content
    (attached,) = result.effects.attached_resources
    assert attached.resource_id == attachment.resource_id
    assert attached.content == png
    assert attached.mime_type == "image/png"


async def test_view_spends_the_image_budget_only_in_source_order(tmp_path: Path) -> None:
    """Preparing an image spends a budget every call of the batch shares."""
    import asyncio
    import io
    from dataclasses import replace

    from PIL import Image

    from dlightrag.engine.agent.tools.files import PreparedImageAttachment

    env, scheduler = _env(tmp_path)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 90, 200)).save(buffer, "PNG")
    (tmp_path / "chart.png").write_bytes(buffer.getvalue())
    prepared: list[str] = []

    def prepare(data: bytes, label: str) -> PreparedImageAttachment:
        prepared.append(label)
        return PreparedImageAttachment(data=data, media_type="image/png", transformed=False)

    waiting = asyncio.Event()
    earlier_returned = asyncio.Event()

    async def in_source_order() -> None:
        waiting.set()
        await earlier_returned.wait()

    async def view() -> ToolResult:
        runtime = replace(tool_runtime(), _in_source_order=in_source_order)
        return await view_tool(env, scheduler, image_preparer=prepare).execute(
            ViewArgs(path="chart.png"), runtime
        )

    viewing = asyncio.create_task(view())
    await waiting.wait()
    assert prepared == []

    earlier_returned.set()
    result = await viewing

    assert result.is_error is False
    assert prepared == ["chart.png"]


async def test_read_corrupt_image_falls_back_to_text_decoding(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / "fake.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")

    result = await read_tool(env, scheduler).execute(ReadArgs(path="fake.png"), tool_runtime())

    from dlightrag.engine.agent.tool_content import tool_content_attachments

    assert tool_content_attachments(result.parts) == ()


async def test_view_large_image_keeps_source_and_attaches_bounded_derivative(
    tmp_path: Path,
) -> None:
    import io

    from PIL import Image

    env, scheduler = _env(tmp_path)
    buffer = io.BytesIO()
    Image.new("RGB", (3000, 2000), (20, 80, 160)).save(buffer, "PNG")
    source = buffer.getvalue()
    (tmp_path / "large.png").write_bytes(source)

    result = await view_tool(env, scheduler).execute(ViewArgs(path="large.png"), tool_runtime())

    from dlightrag.engine.agent.tool_content import tool_content_attachments

    (attachment,) = tool_content_attachments(result.parts)
    assert attachment.data != source
    assert len(attachment.data) <= 3 * 1024 * 1024
    assert attachment.size_bytes == len(attachment.data)
    assert len(result.effects.attached_resources) == 2
    assert result.effects.attached_resources[0].content == source
    assert result.effects.attached_resources[1].content == attachment.data


@pytest.mark.asyncio
async def test_oversized_result_without_spill_raises() -> None:
    with pytest.raises(FullOutputUnavailable):
        await preview_or_spill("x" * (50 * 1024 + 1), spill=None, tool="read")


@pytest.mark.asyncio
async def test_oversized_result_with_spill_returns_receipt() -> None:
    async def spill(text: str) -> CommittedOutput:
        return CommittedOutput(
            resource_id="spill_1",
            content_digest="a" * 64,
            size_bytes=len(text.encode("utf-8")),
        )

    body, extra = await preview_or_spill("x" * (50 * 1024 + 1), spill=spill, tool="grep")
    assert "spill_1" in body
    assert extra is not None
    assert extra.resource_id == "spill_1"


@pytest.mark.asyncio
async def test_write_attaches_inventory_details(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    writer = write_tool(env, scheduler)
    result = await writer.execute(WriteArgs(path="notes.md", content="hello"), tool_runtime())
    inventory = result.effects.workspace_inventory
    assert inventory is not None
    assert inventory.replace_all is False
    assert inventory.upserts[0].relative_path == "notes.md"
    assert inventory.upserts[0].size_bytes == 5


@pytest.mark.asyncio
async def test_path_tool_order_and_hardened_contract_versions(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    tools = path_tools(env, scheduler=scheduler)

    assert [tool.name for tool in tools] == [
        "read",
        "view",
        "bash",
        "edit",
        "write",
        "grep",
        "find",
    ]
    versions = {tool.name: tool.contract_version for tool in tools}
    assert versions == {
        "read": 6,
        "view": 2,
        "bash": 4,
        "edit": 4,
        "write": 3,
        "grep": 5,
        "find": 2,
    }


@pytest.mark.asyncio
async def test_every_path_tool_reports_its_subject_before_it_works(tmp_path: Path) -> None:
    """The activity row names what a call acts on, and a rejected target is not one."""
    env, scheduler = _env(tmp_path)
    (tmp_path / "report.txt").write_text("quarterly revenue\n", encoding="utf-8")
    _require("fd", "rg")
    tools = {tool.name: tool for tool in path_tools(env, scheduler=scheduler)}
    cases: list[tuple[str, BaseModel, str]] = [
        ("read", ReadArgs(path="report.txt"), "report.txt"),
        # The subject is reported once the target resolves, so a call that fails its own
        # content check still says what it acted on.
        ("view", ViewArgs(path="report.txt"), "report.txt"),
        ("write", WriteArgs(path="built.txt", content="annual revenue\n"), "built.txt"),
        (
            "edit",
            EditArgs(
                path="report.txt",
                edits=[EditOperation(old_text="quarterly", new_text="annual")],
            ),
            "report.txt",
        ),
        ("grep", GrepArgs(pattern="revenue"), "revenue"),
        ("bash", BashArgs(command="echo revenue"), "echo revenue"),
        ("find", FindArgs(pattern="*.txt"), "*.txt"),
        ("read", ReadArgs(path="."), "."),
    ]

    for name, args, expected in cases:
        updates: list[ToolResult] = []
        await tools[name].execute(args, recording_tool_runtime(updates, tool_name=name))
        # The subject arrives first, once; later streaming snapshots never restate it.
        assert updates[0].subject == expected, name
        assert [update.subject for update in updates[1:]] == [None] * (len(updates) - 1), name

    rejected: list[ToolResult] = []
    escaped = await tools["read"].execute(
        ReadArgs(path="../escape.txt"),
        recording_tool_runtime(rejected, tool_name="read"),
    )

    assert escaped.is_error is True
    # A host path can never become a subject: resolve runs before the report.
    assert rejected == []

    # An empty target names nothing, so the row stays verb-only rather than inventing a label.
    named_nothing: list[ToolResult] = []

    async def resource_reader(_request: object, _runtime: ToolRuntime) -> ToolResult:
        return ToolResult.text("resource body")

    await read_resource_tool(scheduler, resource_reader=resource_reader).execute(
        ReadResourceArgs(url=""),
        recording_tool_runtime(named_nothing, tool_name="read_resource"),
    )

    assert named_nothing == []


async def test_find_is_stable_hidden_ignore_aware_and_never_follows_symlinks(
    tmp_path: Path,
) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / ".hidden.py").write_text("hidden", encoding="utf-8")
    (tmp_path / "B.py").write_text("b", encoding="utf-8")
    (tmp_path / "a.py").write_text("a", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("ignored", encoding="utf-8")
    (tmp_path / "ignored-by-dot-ignore.py").write_text("ignored", encoding="utf-8")
    (tmp_path / "ignored-by-fd-ignore.py").write_text("ignored", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / ".ignore").write_text("ignored-by-dot-ignore.py\n", encoding="utf-8")
    (tmp_path / ".fdignore").write_text("ignored-by-fd-ignore.py\n", encoding="utf-8")
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "nested.py").write_text("nested", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)

    _require("fd")
    result = await find_tool(env, scheduler).execute(
        FindArgs(pattern="*.py"), tool_runtime(tool_name="find")
    )

    assert result.text_content.splitlines() == [
        ".hidden.py",
        "a.py",
        "B.py",
        "real/nested.py",
    ]
    assert "link/nested.py" not in result.text_content

    rooted = await find_tool(env, scheduler).execute(
        FindArgs(pattern="real/**/*.py"), tool_runtime(tool_name="find")
    )
    assert rooted.text_content == "real/nested.py"


async def test_find_sorts_the_complete_match_set_before_applying_limit(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    for name in ("z.py", "b.py", "a.py", "m.py"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    _require("fd")

    result = await find_tool(env, scheduler).execute(
        FindArgs(pattern="*.py", limit=2),
        tool_runtime(tool_name="find"),
    )

    assert result.text_content.splitlines()[:2] == ["a.py", "b.py"]
    assert "more matches exist" in result.text_content


async def test_read_lists_a_directory_without_following_symlinks_and_limits_after_sort(
    tmp_path: Path,
) -> None:
    env, scheduler = _env(tmp_path)
    (tmp_path / "b").write_text("b", encoding="utf-8")
    (tmp_path / "A").write_text("a", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "A")

    result = await read_tool(env, scheduler).execute(
        ReadArgs(path=".", limit=2), tool_runtime(tool_name="read")
    )

    assert result.text_content.splitlines()[0].endswith("\tA")
    assert result.text_content.splitlines()[1].endswith("\tb")
    assert "1 more entries" in result.text_content
    assert "continue with read(" in result.text_content
    everything = await read_tool(env, scheduler).execute(
        ReadArgs(path="."), tool_runtime(tool_name="read")
    )
    assert "symlink\t0\tlink" in everything.text_content


async def test_bash_final_control_framing_stays_within_result_bounds(
    tmp_path: Path,
) -> None:
    class Stage:
        def __init__(self) -> None:
            self.data = bytearray()

        def append(self, data: bytes) -> None:
            self.data.extend(data)

        def withhold(self) -> None:
            return None

        async def commit(self) -> CommittedOutput:
            return CommittedOutput(
                resource_id="spill_bash_bounds",
                content_digest="a" * 64,
                size_bytes=len(self.data),
            )

        def discard(self) -> None:
            return None

    env, scheduler = _env(tmp_path)
    stages: list[Stage] = []

    def stage_factory(_tool: str) -> Stage:
        stage = Stage()
        stages.append(stage)
        return stage

    result = await bash_tool(
        env,
        scheduler,
        output_stage_factory=stage_factory,
    ).execute(
        BashArgs(
            command=("for ((i=0; i<2001; i++)); do printf 'line\\n'; done; ln -s /etc/passwd link")
        ),
        tool_runtime(tool_name="bash"),
    )

    assert result.is_error is True
    assert len(result.text_content.encode("utf-8")) <= TOOL_RESULT_MAX_BYTES
    assert len(result.text_content.splitlines()) <= 2000
    assert (
        "Full output: read_resource(resource_id='spill_bash_bounds', cursor=...)"
        in result.text_content
    )
    assert "workspace is latched" in result.text_content
    assert result.effects.committed_outputs
    assert stages and stages[0].data.startswith(b"line\nline\n")
    assert b"workspace is latched" not in stages[0].data


async def test_bash_integrity_policy_blocks_other_tools_until_cleanup(
    tmp_path: Path,
) -> None:
    env, scheduler = _env(tmp_path)
    tools = {tool.name: tool for tool in path_tools(env, scheduler=scheduler)}

    violation = await tools["bash"].execute(
        BashArgs(command="ln -s /etc/passwd link"), tool_runtime(tool_name="bash")
    )

    assert violation.is_error is True
    assert "link" in violation.text_content
    assert "unsafe or unreadable workspace entries" in violation.text_content
    assert violation.effects.workspace_inventory is None

    blocked = await tools["read"].execute(ReadArgs(path="link"), tool_runtime())
    assert blocked.is_error is True
    assert "integrity latched" in blocked.text_content

    cleanup_blocked = await tools["bash"].execute(
        BashArgs(command="rm link"), tool_runtime(tool_name="bash")
    )
    assert cleanup_blocked.is_error is True
    assert (tmp_path / "link").is_symlink()

    (tmp_path / "link").unlink()
    assert env.refresh_integrity() == ()
    restored = await tools["read"].execute(ReadArgs(path="note.txt"), tool_runtime())
    assert restored.is_error is True  # missing file, but integrity gate passed
    assert "file not found" in restored.text_content


async def test_bash_quota_overflow_latches_all_path_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.agent.environment import agentspace as local

    monkeypatch.setattr(local, "WORKSPACE_MAX_BYTES", 8)
    env, scheduler = _env(tmp_path)
    tools = {tool.name: tool for tool in path_tools(env, scheduler=scheduler)}

    overflow = await tools["bash"].execute(
        BashArgs(command="printf 123456789 > large"), tool_runtime(tool_name="bash")
    )
    assert overflow.is_error is True
    assert "workspace quota exceeded" in overflow.text_content
    assert overflow.effects.workspace_inventory is None
    blocked = await tools["write"].execute(
        WriteArgs(path="small", content="x"), tool_runtime(tool_name="write")
    )
    assert blocked.is_error is True
    assert "integrity latched" in blocked.text_content

    (tmp_path / "large").unlink()
    env.refresh_integrity()
    restored = await tools["write"].execute(
        WriteArgs(path="small", content="x"), tool_runtime(tool_name="write")
    )
    assert restored.is_error is False


async def test_grep_limits_json_matches_for_single_and_multiple_files(
    tmp_path: Path,
) -> None:
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "single.txt").write_text(
        "".join(f"hit {i}\n" for i in range(1, 12)), encoding="utf-8"
    )
    tool = grep_tool(env, scheduler)
    # JSON events are normalized to workspace-relative path:line:text records.
    single = await tool.execute(GrepArgs(pattern="hit", path="single.txt", limit=3), tool_runtime())

    assert single.is_error is False
    assert "limited to 3 matching lines" in single.text_content
    assert "hit 4\n" not in single.text_content

    # Multi-file search terminated at the limit: matches beyond the limit are
    # never emitted even though the tree contains far more of them.
    for i in range(1, 6):
        (tmp_path / f"m{i}.txt").write_text(
            "".join(f"needle {j}\n" for j in range(1, 8)), encoding="utf-8"
        )
    multi = await tool.execute(GrepArgs(pattern="needle", limit=4), tool_runtime())

    assert multi.is_error is False
    assert "limited to 4 matching lines" in multi.text_content
    assert multi.text_content.count(":1:needle") + multi.text_content.count(":2:needle") <= 4


async def test_grep_uses_argv_not_a_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `rg` is what the sandbox's PATH finds; a fake one first on this host's PATH records its argv.
    fake = tmp_path / "fake-bin" / "rg"
    fake.parent.mkdir()
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    fake.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$@\" > argv.txt\n"
        'printf \'%s\\n\' \'{"type":"summary","data":{}}\'\n'
        "exit 1\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env, scheduler = _env(tmp_path)
    (tmp_path / "hit.txt").write_text("needle", encoding="utf-8")

    tool = grep_tool(env, scheduler)
    result = await tool.execute(GrepArgs(pattern="$(touch injected)"), tool_runtime())
    argv = (tmp_path / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert result.is_error is False
    assert "--json" in argv
    assert "$(touch injected)" in argv
    assert not (tmp_path / "injected").exists()


async def test_grep_searches_hidden_ignored_and_limits_matching_lines(
    tmp_path: Path,
) -> None:
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "visible.txt").write_text(
        "needle one\nplain\nneedle two\nneedle three\n", encoding="utf-8"
    )
    (tmp_path / ".hidden.txt").write_text("hidden needle\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("ignored needle\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    tool = grep_tool(env, scheduler)
    result = await tool.execute(
        GrepArgs(pattern="NEEDLE", ignore_case=True, limit=2), tool_runtime()
    )

    lines = result.text_content.splitlines()
    assert any(".hidden.txt:1:hidden needle" in line for line in lines)
    assert any("visible.txt:1:needle one" in line for line in lines)
    assert "needle two" not in result.text_content
    assert "needle three" not in result.text_content
    assert "ignored needle" not in result.text_content
    assert "limited to 2 matching lines" in result.text_content


async def test_grep_from_the_root_leaves_the_skills_copy_out_and_a_path_under_it_searches_it(
    tmp_path: Path,
) -> None:
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "skills" / "x" / "references").mkdir(parents=True)
    (tmp_path / "skills" / "x" / "references" / "card.md").write_text("needle card\n")
    (tmp_path / "src" / "skills").mkdir(parents=True)
    (tmp_path / "src" / "skills" / "mine.py").write_text("needle mine\n")
    (tmp_path / "notes.md").write_text("needle note\n")
    tool = grep_tool(env, scheduler)

    from_root = await tool.execute(GrepArgs(pattern="needle"), tool_runtime())
    explicit = await tool.execute(GrepArgs(pattern="needle", path="skills"), tool_runtime())
    inside = await tool.execute(GrepArgs(pattern="needle", path="skills/x"), tool_runtime())

    # The copy of the activated Skills is not the workspace's own files, and a directory of the
    # user's that happens to be named ``skills`` below the root is.
    assert "needle note" in from_root.text_content and "needle mine" in from_root.text_content
    assert "needle card" not in from_root.text_content
    assert "skills/x/references/card.md:1:needle card" in explicit.text_content
    assert "skills/x/references/card.md:1:needle card" in inside.text_content
    assert "needle note" not in explicit.text_content


async def test_a_glob_that_begins_at_skills_is_a_search_of_the_skills_and_a_root_search_says_what_it_left_out(
    tmp_path: Path,
) -> None:
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "skills" / "x" / "references").mkdir(parents=True)
    (tmp_path / "skills" / "x" / "references" / "card.md").write_text("needle card\n")
    (tmp_path / "notes.md").write_text("needle note\n")
    tool = grep_tool(env, scheduler)

    async def search(**arguments: Any) -> str:
        result = await tool.execute(GrepArgs(**arguments), tool_runtime())
        assert not result.is_error
        return result.text_content

    explicit_glob = await search(pattern="needle", path=".", glob="skills/**")
    nested_glob = await search(pattern="needle", glob="/skills/x/**/*.md")
    left_out = await search(pattern="absent")
    elsewhere = await search(pattern="absent", glob="*.md")
    named = await search(pattern="absent", path="skills")
    explicit_nothing = await search(pattern="absent", glob="skills/**")

    assert "skills/x/references/card.md:1:needle card" in explicit_glob
    assert "notes.md" not in explicit_glob
    assert "skills/x/references/card.md:1:needle card" in nested_glob
    # A search from the root that found nothing says it did not look in the Skills' copy, which "no
    # matches" would otherwise state of a place it never read.
    assert "(no matches)" in left_out and "skills/ was not searched" in left_out
    assert "pass path=skills" in left_out
    assert "skills/ was not searched" in elsewhere
    # A search that names the copy, by path or by glob, looked there, and says so by saying nothing.
    assert named == explicit_nothing == "(no matches)"


async def test_grep_literal_flag_disables_regex_and_relative_paths_are_posix(
    tmp_path: Path,
) -> None:
    _require("rg")
    env, scheduler = _env(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "dots.txt").write_text("a.b literal\naxb\n", encoding="utf-8")
    tool = grep_tool(env, scheduler)
    regex = await tool.execute(GrepArgs(pattern="a.b", path="sub"), tool_runtime())
    assert "axb" in regex.text_content
    literal = await tool.execute(GrepArgs(pattern="a.b", path="sub", literal=True), tool_runtime())
    assert "literal" in literal.text_content
    assert "axb" not in literal.text_content
    assert any(line.startswith("sub/dots.txt:") for line in literal.text_content.splitlines())


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan"), 2_147_484.0])
def test_bash_timeout_must_be_positive_finite_and_process_safe(timeout: float) -> None:
    with pytest.raises(ValueError):
        BashArgs(command="true", timeout_seconds=timeout)


@pytest.mark.asyncio
async def test_bash_does_not_load_workspace_login_profile(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path)
    home, _tmp = env.prepare_process_directories()
    marker = tmp_path / "profile-ran"
    (home / ".bash_profile").write_text(
        f"printf profile > {shlex.quote(str(marker))}\n",
        encoding="utf-8",
    )

    result = await bash_tool(env, scheduler).execute(
        BashArgs(command="printf command"),
        tool_runtime(),
    )

    assert result.is_error is False
    assert result.text_content.startswith("command")
    assert not marker.exists()


@pytest.mark.asyncio
async def test_bash_does_not_inherit_seeded_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("DLIGHTRAG_STORAGE__POSTGRES__PASSWORD", "pw")
    env, scheduler = _env(tmp_path)
    tool = bash_tool(env, scheduler)
    result = await tool.execute(
        BashArgs(command="printf '%s' \"$OPENAI_API_KEY$DLIGHTRAG_STORAGE__POSTGRES__PASSWORD\""),
        tool_runtime(),
    )
    assert "sk-secret" not in result.text_content
    assert "pw" not in result.text_content


@pytest.mark.asyncio
async def test_a_workspace_path_read_admits_no_evidence(tmp_path: Path) -> None:
    """A Run Note is continuation memory, and reading one back must not mint a source.

    The summary names a note by exactly this call, so if a path read admitted
    Evidence, compaction would turn the Run's own working state into citations.
    """
    from dlightrag.engine.agent.run.contract import EvidenceBacking
    from dlightrag.engine.agent.run.wrappers import resource_evidence

    environment = HostEnvironment(tmp_path)
    note = tmp_path / "notes" / "plan.md"
    note.parent.mkdir()
    note.write_text("decided: keep the spill handles\n", encoding="utf-8")
    tool = read_tool(environment, AccessScheduler())

    result = await tool.execute(ReadArgs(path="notes/plan.md"), tool_runtime(tool_name="read"))

    assert "decided: keep the spill handles" in result.text_content
    assert result.effects.evidence_sources == ()
    assert resource_evidence(EvidenceBacking("read"), result).items == ()
