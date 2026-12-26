# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Run-scoped Resource inputs, manifest entries, locators, and results.

Full resource bytes never enter model context; only bounded read/view
results derived from these types are exposed to the model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

EXTRACTION_TEXT = "text"


class ResourceRegistryError(Exception):
    """Base error for run-scoped Resource Registry failures."""


class ResourceAdmissionError(ResourceRegistryError):
    """Raised when a resource violates count or byte admission limits."""


class ResourceNotFoundError(ResourceRegistryError):
    """Raised when an unknown resource id is read or materialized."""


class ResourceCursorError(ResourceRegistryError):
    """Raised when a continuation cursor is unknown or bound to another read."""


class ResourceOffsetError(ResourceRegistryError):
    """Raised when a read starts at a line the Resource's text does not have.

    It says what the text is when that is not the Resource's own text: a failed fetch is one line
    of explanation, and a read past it is told so rather than that the text is short.
    """

    def __init__(
        self,
        offset: int,
        lines: int,
        *,
        extraction_status: str = EXTRACTION_TEXT,
        note: str | None = None,
    ) -> None:
        self.offset = offset
        self.lines = lines
        message = (
            f"offset {offset} is past the end of the text: "
            f"it has {lines} line{'s' if lines != 1 else ''}"
        )
        if extraction_status != EXTRACTION_TEXT:
            message += f"; extraction_status={extraction_status}"
        if note:
            message += f"; {note}"
        super().__init__(message)


class RenderedReadTargetError(ResourceRegistryError):
    """Raised when ``rendered=true`` names a target that is not a Web Resource."""

    def __init__(self, resource_id: str) -> None:
        super().__init__(
            f"rendered=true reads a URL or a Web Resource; {resource_id} is not a Web Resource"
        )


class ResourceDecodeError(ResourceRegistryError):
    """Raised when resource bytes are not decodable, mismatched text."""


class ResourceConversionError(ResourceRegistryError):
    """Raised when the Engine's document conversion fails on an admitted resource.

    The registry raises it from the library's own error, which is its cause, with that error's
    message and the converter that failed. Every failure a read or a view can reach is then a
    :class:`ResourceRegistryError`, as it was before the conversion left the harness.
    """

    def __init__(
        self,
        message: str,
        *,
        converter: str,
        converter_version: str,
        fallback_reason: str | None,
    ) -> None:
        super().__init__(message)
        self.converter = converter
        self.converter_version = converter_version
        self.fallback_reason = fallback_reason


class ResourceConversionRefusedError(ResourceConversionError):
    """Raised when a limit, the deadline, cancellation or an unsafe archive refuses a conversion.

    The refusal is terminal: the read is not retried and settles as ``safety_refused``.
    """


class ResourceNotConvertedError(ResourceRegistryError):
    """Raised when text needs a conversion view this Run may not build.

    An adopted Resource reads text only through the view stored with it:
    converting it here would record a view the Run that registered it never had.
    """

    def __init__(self, filename: str, media_type: str | None = None) -> None:
        super().__init__(f"{filename} has no stored conversion view")
        self.filename = filename
        self.media_type = media_type


@dataclass(frozen=True)
class ResourceInput:
    """Immutable Run resource: inline bytes, an inert HTTPS link, or a loader.

    Exactly one of ``content``, ``url``, or ``loader`` is supplied by the caller.
    Links stay inert until an explicit read, view or copy acquires them under full SSRF
    revalidation. ``loader`` is an authorized, execution-local async callable used
    for durable server-owned bytes (e.g. prior Web attachments) that must stay
    lazy: the registry invokes it only when the model reads, copies or views the
    resource, so no path or provider locator is ever exposed.
    """

    filename: str | None = None
    content: bytes | None = None
    url: str | None = None
    declared_mime: str | None = None
    loader: Callable[[], Awaitable[bytes]] | None = None


@dataclass(frozen=True)
class ResourceManifestEntry:
    """Compact, model-safe description of a registered resource."""

    resource_id: str
    filename: str | None
    declared_mime: str | None
    source: Literal["bytes", "link"]
    byte_size: int | None


@dataclass(frozen=True)
class TextWindowLocator:
    """Structural, human-readable locator for a returned text window.

    ``start``/``end`` are 1-based line numbers and always describe the physical
    lines the window covers. When a single line is larger than one observation
    budget it is split into character sub-windows on that one line; ``char_start``
    and ``char_end`` then carry the 1-based inclusive character span within the
    line. They stay ``None`` for whole-line windows.
    """

    unit: Literal["line"]
    start: int
    end: int
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True)
class VisualHandle:
    """Opaque, run-scoped reference to an viewable visual region."""

    handle_id: str
    label: str | None = None


@dataclass(frozen=True, kw_only=True)
class ResourceReadResult:
    """One contiguous slice of a Resource's text, the cursor immediately after it, and its source."""

    resource_id: str
    extraction_status: str
    content: str
    locator: TextWindowLocator | None = None
    start_offset: int = 0
    end_offset: int = 0
    next_cursor: str | None = None
    total_chars: int = 0
    visual_handles: tuple[VisualHandle, ...] = field(default_factory=tuple)
    evidence_available: bool = True
    note: str | None = None
    rendered: bool = False

    @property
    def has_more(self) -> bool:
        return self.next_cursor is not None


@dataclass(frozen=True, kw_only=True)
class ResourceFindResult:
    """The lines of a Resource's text that hold a literal: a few of them, and how many there are.

    It locates and is never evidence: what to cite is read with ``offset``. ``looked_at`` is the
    first and last line searched when the search named lines, ``matching_lines`` counts within
    them, and ``elsewhere`` the matching lines outside them.
    """

    resource_id: str
    needle: str
    lines: tuple[tuple[int, str], ...]
    matching_lines: int
    total_lines: int
    extraction_status: str
    looked_at: tuple[int, int] | None = None
    elsewhere: int = 0
    note: str | None = None
    rendered: bool = False


#: The handle families this system mints. A durable handle is whatever its minter
#: declares it to be: the Resource registry mints ``res-…`` for prepared, fetched,
#: evidence-backed, and spilled bytes, and publication mints ``artifact-…`` for a
#: Published Artifact. Declaring them here is what lets the alias binder, the registry's
#: mint, and publication's mint agree without any of them matching on a literal, and it
#: is why a handle a Tool taught the model stays readable after adoption whatever family
#: it belongs to.
PREPARED_RESOURCE_HANDLE_PREFIX = "res-"
PUBLISHED_ARTIFACT_HANDLE_PREFIX = "artifact-"
RESOURCE_HANDLE_PREFIXES: tuple[str, ...] = (
    PREPARED_RESOURCE_HANDLE_PREFIX,
    PUBLISHED_ARTIFACT_HANDLE_PREFIX,
)


def is_resource_handle(value: str) -> bool:
    """Return whether one string is a durable Resource handle this system mints."""
    return value.startswith(RESOURCE_HANDLE_PREFIXES)


__all__ = [
    "EXTRACTION_TEXT",
    "PREPARED_RESOURCE_HANDLE_PREFIX",
    "PUBLISHED_ARTIFACT_HANDLE_PREFIX",
    "RESOURCE_HANDLE_PREFIXES",
    "is_resource_handle",
    "ResourceAdmissionError",
    "ResourceConversionError",
    "ResourceConversionRefusedError",
    "ResourceCursorError",
    "ResourceDecodeError",
    "ResourceInput",
    "ResourceManifestEntry",
    "ResourceNotConvertedError",
    "ResourceNotFoundError",
    "RenderedReadTargetError",
    "ResourceFindResult",
    "ResourceOffsetError",
    "ResourceReadResult",
    "ResourceRegistryError",
    "TextWindowLocator",
    "VisualHandle",
]
