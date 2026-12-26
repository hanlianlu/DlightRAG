# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared HTTP mechanics for authenticated Answer Artifact delivery."""

from collections.abc import Mapping
from typing import Any, TypeGuard
from urllib.parse import quote

from fastapi import HTTPException

#: Served with an SVG, which is a document: it may draw, and no script or load of its own runs.
INERT_SVG_CSP = "sandbox; default-src 'none'; img-src data:"


def _content_disposition(disposition: str, raw_filename: str) -> str:
    """Build an ASCII-safe RFC 5987 Content-Disposition header value.

    Starlette encodes HTTP header values as latin-1, so ``filename="..."`` must hold only
    printable ASCII while ``filename*=UTF-8''...`` preserves UTF-8 filenames (e.g. ``报告.pdf``)
    for modern browsers.
    """
    cleaned = (
        "".join(ch for ch in raw_filename if ord(ch) >= 32 and ord(ch) != 127)
        .replace("/", "_")
        .replace("\\", "_")
        .strip(" .")
    )
    if not cleaned:
        cleaned = "artifact"
    ascii_fallback = "".join(
        ch if (32 <= ord(ch) <= 126 and ch not in {'"', "\\", ";"}) else "_" for ch in cleaned
    ).strip(" .")
    stem, dot, ext = ascii_fallback.rpartition(".")
    has_ext = bool(dot and ext and all(ch.isalnum() for ch in ext))
    stem_to_check = stem if has_ext else ascii_fallback
    if not any(ch.isalnum() for ch in stem_to_check):
        ascii_fallback = f"artifact.{ext}" if has_ext else "artifact"
    encoded = quote(cleaned, safe="")
    return f"{disposition}; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


def artifact_range(header: str, total: int) -> tuple[int, int | None, int, str | None]:
    """Resolve one optional HTTP byte range against an Artifact size."""
    if not header:
        return 0, None, 200, None
    if not header.lower().startswith("bytes=") or "," in header:
        raise _range_not_satisfiable(total)
    start_s, _, end_s = header.split("=", 1)[1].partition("-")
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0 or total == 0:
                raise ValueError
            length = min(suffix, total)
            offset = total - length
        else:
            offset = int(start_s)
            end = int(end_s) if end_s else total - 1
            if offset >= total or end < offset:
                raise ValueError
            length = min(end, total - 1) - offset + 1
    except ValueError as exc:
        raise _range_not_satisfiable(total) from exc
    return offset, length, 206, f"bytes {offset}-{offset + length - 1}/{total}"


def artifact_response(
    descriptor: Mapping[str, Any],
    *,
    download: bool,
    content_range: str | None,
) -> tuple[str, dict[str, str]]:
    """Return the safe media type and headers for inert Artifact bytes."""
    media_type = str(descriptor.get("media_type") or "application/octet-stream")
    base_media_type = media_type.split(";", 1)[0].strip().lower()
    safe_inline = (
        base_media_type.startswith("image/")
        or base_media_type.startswith("video/")
        or base_media_type == "application/pdf"
    )
    effective_type = media_type if safe_inline and not download else "application/octet-stream"
    filename = str(descriptor.get("filename") or "artifact")
    disposition = "attachment" if download or not safe_inline else "inline"
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
        "Content-Disposition": _content_disposition(disposition, filename),
        "X-Content-Type-Options": "nosniff",
    }
    if base_media_type == "image/svg+xml":
        headers["Content-Security-Policy"] = INERT_SVG_CSP
    if content_range is not None:
        headers["Content-Range"] = content_range
    return effective_type, headers


def artifact_presentation_available(
    descriptor: Mapping[str, Any] | None,
) -> TypeGuard[Mapping[str, Any]]:
    """Whether one descriptor may be rendered as a Markdown presentation."""
    return bool(
        descriptor is not None
        and descriptor.get("status") == "available"
        and descriptor.get("media_type") == "text/markdown"
    )


def _range_not_satisfiable(total: int) -> HTTPException:
    return HTTPException(
        status_code=416,
        detail="range not satisfiable",
        headers={"Content-Range": f"bytes */{total}"},
    )


__all__ = [
    "INERT_SVG_CSP",
    "artifact_presentation_available",
    "artifact_range",
    "artifact_response",
]
