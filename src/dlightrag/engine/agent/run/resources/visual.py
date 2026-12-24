# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""On-demand physical PDF rendering, independent of text conversion and inference."""

from __future__ import annotations

from dlightrag.engine.agent.run.resources.models import (
    ResourceAdmissionError,
    ResourceRegistryError,
)
from dlightrag.engine.documents.pdf import NoSuchPage, PdfUnreadable, count_pages, draw_page

_MAX_RENDER_PIXELS = 40_000_000


class ResourceViewError(ResourceRegistryError):
    """An admitted resource cannot provide the requested visual target."""


def pdf_page_count(data: bytes) -> int:
    try:
        return count_pages(data)
    except PdfUnreadable as exc:
        raise ResourceViewError("PDF page inventory unavailable") from exc


def render_pdf_page(data: bytes, page: int, *, overview: bool) -> bytes:
    """Render exactly one 1-based physical page."""

    def scale(width: float, height: float) -> float:
        if width <= 0 or height <= 0:
            raise ResourceViewError("PDF page has invalid dimensions")
        chosen = min(1.0, 900 / max(width, height)) if overview else 2.0
        if width * height * chosen * chosen > _MAX_RENDER_PIXELS:
            raise ResourceAdmissionError("PDF page exceeds rendering pixel limit")
        return chosen

    try:
        return draw_page(data, page - 1, scale)
    except NoSuchPage as exc:
        raise ResourceViewError(f"page {page} is out of range (1-{exc.pages})") from exc
    except PdfUnreadable as exc:
        raise ResourceViewError("PDF page rendering failed") from exc


__all__ = ["ResourceViewError", "pdf_page_count", "render_pdf_page"]
