# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""When the person a ``standing`` was taken of confirmed it: the one key both sides of the record read.

A standing is what the access rules looked at of a person (``AccessControl.standing``), kept plain in the
accepted input of a Run (``AcceptedPolicies.standing``). The access rules write it and the Answer keeps it and
compares two of them without knowing more of it than this: the claims stay the rules' own business, so the key
that says when the person last confirmed them is named once, here, which both may import.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Final

#: Where a standing says when its person last confirmed it.
CONFIRMED_AT: Final = "confirmed_at"


def confirmed_at_of(standing: Mapping[str, object]) -> datetime | None:
    """When a standing says its person confirmed it; ``None`` where it says nothing a date can be read from."""
    raw = standing.get(CONFIRMED_AT)
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


__all__ = ["CONFIRMED_AT", "confirmed_at_of"]
