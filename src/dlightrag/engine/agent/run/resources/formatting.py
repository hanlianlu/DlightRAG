# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical model-visible formatting for bounded resource reads and line searches."""

from dlightrag.engine.agent.run.resources.models import (
    ResourceFindResult,
    ResourceReadResult,
    TextWindowLocator,
    VisualHandle,
)


def format_resource_read(result: ResourceReadResult) -> str:
    parts = [_header(result), result.content]
    if result.extraction_status == "no_extracted_text":
        parts.append("No extracted text is not proof that the document is blank.")
    if result.note:
        parts.append(f"[{result.note}]")
    if result.visual_handles:
        parts.append(f"[visual handles: {_describe_handles(result.visual_handles)}]")
    if continuation := resource_read_continuation(result):
        parts.append(continuation)
    return "\n".join(parts)


def format_resource_find(result: ResourceFindResult) -> str:
    """The matching lines as ``line:text``, as ``grep`` prints them, and how to read around one."""
    count = result.matching_lines
    found = f"{count} matching line{'s' if count != 1 else ''}" if count else "no matching lines"
    header = [f"resource: {result.resource_id}"]
    if result.rendered:
        header.append("rendered")
    header.append(f"find {result.needle!r}")
    if result.looked_at is None:
        header.append(f"{found} of {result.total_lines}")
    else:
        first, last = result.looked_at
        header.extend((found, f"lines {first}-{last} of {result.total_lines}"))
    if result.extraction_status != "text":
        header.append(f"extraction_status={result.extraction_status}")
    parts = ["[" + " | ".join(header) + "]"]
    parts.extend(f"{line}:{text}" for line, text in result.lines)
    if result.extraction_status == "no_extracted_text":
        parts.append("No extracted text is not proof that the document is blank.")
    if result.note:
        parts.append(f"[{result.note}]")
    if result.looked_at and not count:
        other = result.elsewhere
        parts.append(
            f"[{other} line{'s' if other != 1 else ''} elsewhere hold{'' if other != 1 else 's'} it: "
            "widen offset and limit]"
            if other
            else "[no line elsewhere holds it]"
        )
    if result.lines:
        arguments = f"resource_id={result.resource_id!r}, offset=<line>, limit=<lines>"
        if result.rendered:
            arguments += ", rendered=True"
        shown = (
            f"{len(result.lines)} of {count} matching lines shown (give a more specific text, or "
            "materialize(format='markdown') and grep the copy); "
            if len(result.lines) < count
            else ""
        )
        parts.append(f"[{shown}to read around a line, read_resource({arguments})]")
    return "\n".join(parts)


def _header(result: ResourceReadResult) -> str:
    pieces = [f"resource: {result.resource_id}"]
    if result.rendered:
        pieces.append("rendered")
    if result.locator:
        pieces.append(_describe_text_locator(result.locator))
    if result.total_chars:
        pieces.append(f"chars {result.start_offset}-{result.end_offset} of {result.total_chars}")
    if result.extraction_status != "text":
        pieces.append(f"extraction_status={result.extraction_status}")
    return "[" + " | ".join(pieces) + "]"


def resource_read_continuation(result: ResourceReadResult) -> str:
    return f"[more; cursor={result.next_cursor}]" if result.next_cursor else ""


def _describe_text_locator(locator: TextWindowLocator) -> str:
    if locator.char_start is not None:
        return f"lines {locator.start}-{locator.end}, chars {locator.char_start}-{locator.char_end}"
    return f"lines {locator.start}-{locator.end}"


def _describe_handles(handles: tuple[VisualHandle, ...]) -> str:
    return ", ".join(
        handle.handle_id + (f" ({handle.label})" if handle.label else "") for handle in handles
    )


__all__ = ["format_resource_find", "format_resource_read", "resource_read_continuation"]
