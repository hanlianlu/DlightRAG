# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a source file is called and what a published product declares it was built from.

A neutral leaf: the agent kernel, the durable runtime and RAG all name these, and none of them may
import another to do it.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit


@dataclass(frozen=True, slots=True)
class DeclaredSource:
    """One file a published product was built from, and the handle it was published under.

    A source is a dependency of the product it belongs to: carried with it, never delivered as a
    product of its own, and named again when a later Run reopens it, so the program that produced
    the deliverable can be read back and run again (ADR 0038).
    """

    path: str
    """Where the file sits, relative to the Artifact root it was published under."""
    resource_id: str
    """The handle its bytes were published under, which is how a later Run reads them back."""

    def __post_init__(self) -> None:
        if not self.path or not self.resource_id:
            raise ValueError("a declared source needs a path and a resource id")
        if self.path.startswith("/") or "\\" in self.path or "\x00" in self.path:
            raise ValueError("a declared source path must be relative to the Artifact root")
        if any(part in {"", ".", ".."} for part in self.path.split("/")):
            raise ValueError("a declared source path must stay beneath the Artifact root")


def safe_source_filename(value: str | None) -> str:
    """Return a bounded basename safe for client errors and structured logs."""
    candidate = (value or "document").replace("\\", "/")
    try:
        path = unquote(urlsplit(candidate).path)
    except ValueError:
        path = candidate.split("?", 1)[0].split("#", 1)[0]
    basename = PurePosixPath(path).name
    safe_name = "".join(
        character if character.isalnum() or character in "._-" else "_" for character in basename
    )
    if len(safe_name) <= 128:
        return safe_name or "document"
    suffix = PurePosixPath(safe_name).suffix
    if suffix and len(suffix) < 128:
        return f"{safe_name[: 128 - len(suffix)]}{suffix}"
    return safe_name[:128] or "document"
