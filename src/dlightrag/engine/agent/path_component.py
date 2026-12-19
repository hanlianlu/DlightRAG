# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What may name one directory entry, for every path that is built from an identifier.

A path built from an id (an owner's Skills shard, a Session's head trees) is only as safe as the
id is one name. This is the one definition, so the places that delete under such a path and the
places that read through it cannot disagree about what a name is.
"""

from __future__ import annotations

#: The longest name common filesystems accept for one entry, in bytes.
MAX_COMPONENT_BYTES = 255


def is_path_component(value: object) -> bool:
    """Whether ``value`` is exactly one directory entry's name.

    Refused: anything that is not text, the empty name, ``.`` and ``..``, a name with a path
    separator (either kind) or any control character (NUL included), and one longer than a
    filesystem entry can be.
    """
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return False
    if "/" in value or "\\" in value or not value.isprintable():
        return False
    return len(value.encode("utf-8")) <= MAX_COMPONENT_BYTES


__all__ = ["MAX_COMPONENT_BYTES", "is_path_component"]
