# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the harness knows of a published Artifact: its limits, its handle, and the call that reads it.

Publication validation itself belongs to the Artifacts Module; a Run's substrate only needs these
three to bound what a Run may publish and to name a product again in a later turn.
"""

import hashlib
from dataclasses import dataclass

from dlightrag.engine.agent.run.resources.models import PUBLISHED_ARTIFACT_HANDLE_PREFIX


@dataclass(frozen=True, slots=True)
class PublicationLimits:
    max_artifacts: int = 20
    max_file_bytes: int = 30 * 1024 * 1024
    max_total_bytes: int = 100 * 1024 * 1024
    workspace_max_bytes: int = 1024 * 1024 * 1024
    preview_image_max_pixels: int = 16_000_000
    preview_image_max_edge: int = 4096
    original_image_max_pixels: int = 64_000_000
    original_image_max_edge: int = 8000
    active_html_max_bytes: int = 20 * 1024 * 1024


def artifact_resource_id(relative: str) -> str:
    """Return the public address of one Artifact root: its path, hashed.

    Deterministic on purpose. The address is what an Answer's own references carry,
    what the browser read surface serves, and what a later Run of the same Session
    names to read the published version again, so it must be computable before the
    publication row exists — which is exactly what lets the writing Tool hand the
    model a handle it can still use in its next turn.
    """
    digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()
    return f"{PUBLISHED_ARTIFACT_HANDLE_PREFIX}{digest[:20]}"


def artifact_read_call(relative_path: str) -> str:
    """Return the agent call that reaches one published Artifact again.

    Every product is read by ``read_resource(resource_id=…)``. One whose type has no conversion
    route is decoded from the adopted bytes; one whose type routes to a converter reads
    the conversion view publication stored with it, because the adopting Run never
    converts what it adopts. A product whose view publication could not build refuses
    that read, as any convertible document without a view does.
    """
    return f"read_resource(resource_id={artifact_resource_id(relative_path)!r})"


__all__ = [
    "PublicationLimits",
    "artifact_read_call",
    "artifact_resource_id",
]
