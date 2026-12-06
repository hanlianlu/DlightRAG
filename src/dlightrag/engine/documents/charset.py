# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The charset a declared media type names."""

from __future__ import annotations


def declared_charset(media_type: str | None) -> str | None:
    """The ``charset`` a declared media type names, or ``None`` when it names none."""
    if not media_type:
        return None
    for token in media_type.split(";")[1:]:
        key, _, value = token.strip().partition("=")
        if key.strip().lower() == "charset" and value:
            return value.strip().strip('"')
    return None


__all__ = ["declared_charset"]
