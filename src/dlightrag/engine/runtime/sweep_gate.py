# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The question a sweep asks before it trusts "no row names this tree", and what an audit reports of it.

Every sweep of a workspace volume judges a tree an orphan when the database has no row for it. With
an empty database, or one that is not the volume's (another connection, or a volume restored without
its database), that reads every tree on the volume as an orphan, and they are what a restore needs
most. So a sweep with trees to judge first asks whether the database holds any row of the kind it
judges by at all, once, and when it holds none, or cannot say, it removes nothing and says why. The
audit commands ask the same question and report the answer beside what they count; they delete nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TreeAudit:
    """What one read-only pass observed of one kind of tree on a workspace volume.

    ``orphan_count`` is every tree no row names and ``orphans`` the first few of them, as paths
    relative to the volume. ``mismatch`` is why the database cannot be trusted to judge them (it
    holds no row of the kind beside trees on the volume, or could not be asked), or ``None``.
    """

    trees: int
    orphan_count: int
    orphans: tuple[str, ...]
    unreadable: int
    mismatch: str | None = None


def _holds_none(*, rows: str, trees: str, count: int) -> str:
    return (
        f"The database holds no {rows} and the workspace volume holds {count} {trees}(s): the "
        "database and the volume may not belong together"
    )


async def database_matches_volume(
    *,
    holds_any: Callable[[], Awaitable[bool]],
    rows: str,
    trees: str,
    count_trees: Callable[[], Awaitable[int]],
) -> bool:
    """Whether a sweep may judge ``trees`` by whether a ``rows`` row names them.

    ``holds_any`` asks the database for any row of that kind. When it says none, or cannot be
    asked, this logs a warning and answers no: the sweep leaves every tree where it is, and the
    next one asks again. ``count_trees`` is only called to say how many trees were left, so a sweep
    that may go on pays for no count.
    """
    try:
        if await holds_any():
            return True
    except Exception:
        logger.warning(
            "Failed to read %ss before the %s sweep; none was swept", rows, trees, exc_info=True
        )
        return False
    logger.warning(
        "%s, so none was swept", _holds_none(rows=rows, trees=trees, count=await count_trees())
    )
    return False


async def volume_mismatch(
    *,
    holds_any: Callable[[], Awaitable[bool]],
    rows: str,
    trees: str,
    count: int,
) -> str | None:
    """Why the database cannot judge ``count`` ``trees`` by whether a ``rows`` row names them, or ``None``.

    The same question :func:`database_matches_volume` asks, answered as a sentence for a report: the
    audit commands print it beside their counts and remove nothing. Asked only where there are
    trees to judge, as a sweep is.
    """
    try:
        if await holds_any():
            return None
    except Exception as error:  # noqa: BLE001 - a report says what it could not read, by type only
        return (
            f"The database could not be asked whether it holds any {rows} ({type(error).__name__})"
        )
    return _holds_none(rows=rows, trees=trees, count=count)


__all__ = ["TreeAudit", "database_matches_volume", "volume_mismatch"]
