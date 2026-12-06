# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical model-visible formatting for bounded resource reads."""

from dlightrag.engine.agent.run.resources.models import (
    ResourceReadResult,
    TextWindowLocator,
    VisualHandle,
)


def format_resource_read(result: ResourceReadResult) -> str:
    rendered = " | rendered" if result.rendered else ""
    locator = f" | {_describe_text_locator(result.locator)}" if result.locator is not None else ""
    parts = [
        f"[resource: {result.resource_id}{rendered}{locator} "
        f"| extraction_status={result.extraction_status}]",
        result.content,
    ]
    if result.extraction_status == "no_extracted_text":
        parts.append("No extracted text is not proof that the document is blank.")
    if result.note:
        parts.append(f"[{result.note}]")
    if result.visual_handles:
        parts.append(f"[visual handles: {_describe_handles(result.visual_handles)}]")
    if continuation := resource_read_continuation(result):
        parts.append(continuation)
    return "\n".join(parts)


def resource_read_continuation(result: ResourceReadResult) -> str:
    instructions = []
    if result.has_more and result.next_cursor:
        instructions.append(f"[more; cursor={result.next_cursor}]")
    if result.note and "more: read(" in result.note:
        instructions.append(result.note[result.note.index("more: read(") :])
    return "\n".join(instructions)


def _describe_text_locator(locator: TextWindowLocator) -> str:
    if locator.char_start is not None:
        return f"lines {locator.start}-{locator.end}, chars {locator.char_start}-{locator.char_end}"
    return f"lines {locator.start}-{locator.end}"


def _describe_handles(handles: tuple[VisualHandle, ...]) -> str:
    return ", ".join(
        handle.handle_id + (f" ({handle.label})" if handle.label else "") for handle in handles
    )


__all__ = ["format_resource_read", "resource_read_continuation"]
