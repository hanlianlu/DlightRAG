# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""RFC 9110 weak-compatible ETag matching for conditional GET/HEAD routes.

Reverse proxies such as Cloudflare downgrade strong ETags (``"abc"``) to weak ETags (``W/"abc"``)
when applying on-the-fly compression (gzip/brotli). Comparing ``If-None-Match`` by raw string
equality fails on every proxy-compressed response and disables 304 revalidation completely.
RFC 9110 §13.1.2 specifies weak comparison for ``If-None-Match`` on GET/HEAD requests, and
§8.8.3 defines ``opaque-tag = DQUOTE *etagc DQUOTE`` with no backslash escaping and a
case-sensitive ``W/`` weak indicator.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# RFC 9110 §8.8.3: etagc = %x21 / %x23-7E / obs-text (anything except DQUOTE and CTLs/SP).
# No backslash-escape grammar exists in entity-tags: DQUOTE always terminates the tag.
_ENTITY_TAG_RE = re.compile(r'^(?:W/)?("[^\x00-\x1f\x7f"]*")$')
_LIST_ITEM_RE = re.compile(r'\s*(?:((?:W/)?"[^\x00-\x1f\x7f"]*"))?\s*(?:,|$)')


def _opaque_tag(entity_tag: str) -> str | None:
    """Return the quoted opaque-tag if ``entity_tag`` is a valid RFC 9110 entity-tag, else None."""
    match = _ENTITY_TAG_RE.match(entity_tag.strip())
    return match.group(1) if match is not None else None


def etag_matches(if_none_match: str | Sequence[str] | None, current_etag: str) -> bool:
    """Return True when ``If-None-Match`` weak-matches ``current_etag`` per RFC 9110 §13.1.2."""
    if not if_none_match or not current_etag:
        return False
    target = _opaque_tag(current_etag)
    if target is None:
        return False
    raw = (
        if_none_match
        if isinstance(if_none_match, str)
        else ", ".join(part for part in if_none_match if part)
    )
    trimmed = raw.strip()
    if not trimmed:
        return False
    if trimmed == "*":
        return True

    # Validate the entire comma-separated #entity-tag header (allowing empty list elements per
    # RFC 9110 §5.6.1.2, while rejecting stray '*', lowercase 'w/', or unquoted garbage).
    matched_any = False
    pos = 0
    end = len(trimmed)
    while pos < end:
        match = _LIST_ITEM_RE.match(trimmed, pos)
        if match is None:
            return False
        tag = match.group(1)
        if tag is not None and _opaque_tag(tag) == target:
            matched_any = True
        if match.end() == pos:
            return False
        pos = match.end()
    return matched_any


__all__ = ["etag_matches"]
