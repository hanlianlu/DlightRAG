# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Same-origin addresses for the bytes one Answer Run recorded.

A run's images may reach the answer text as the external URL the model read.
This surface serves the copy the run actually stored, so what a conversation
shows does not depend on a third-party URL outliving the run: each mapped
address resolves through the one run-resource reader. Which image an answer may
load at all is the HTML sanitiser's rule (``safe_html``).
"""

from collections.abc import Mapping
from urllib.parse import quote

from dlightrag.engine.network_admission import public_http_url_identity

RUN_RESOURCE_URL_BASE = "/web/api/runs"


def run_resource_url(run_id: str, resource_id: str) -> str:
    """Return the one same-origin address for one stored run resource."""
    return (
        f"{RUN_RESOURCE_URL_BASE}/{quote(run_id, safe='')}/resources/{quote(resource_id, safe='')}"
    )


def image_rewrites(run_id: str, sources: Mapping[str, str]) -> dict[str, str]:
    """Address each stored source URL by its same-origin Run resource."""
    rewrites: dict[str, str] = {}
    for url, resource_id in sources.items():
        identity = public_http_url_identity(url)
        if identity is not None:
            rewrites[identity] = run_resource_url(run_id, resource_id)
    return rewrites


__all__ = [
    "RUN_RESOURCE_URL_BASE",
    "image_rewrites",
    "run_resource_url",
]
