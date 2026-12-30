# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the Notices service needs from durable storage (ADR 0042 §4).

A narrow port, like the Schedule store: the PostgreSQL adapter and the unit fake are
interchangeable. ``apply`` is the one transaction that raises: it reads what stands for the
audience and key under a lock, asks the service what to write (a pure function, ``decide``) and
writes it, so replicas raising at once leave one open Notice and every occurrence counted.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol

from dlightrag.application.notices.model import (
    Audience,
    Listed,
    NoticeDraft,
    NoticeRecord,
    Reader,
    TargetKind,
    Unread,
)


@dataclass(frozen=True, slots=True)
class Standing:
    """What stands for one audience and key when a raise is decided, on the store's own clock.

    ``resolved`` is the latest resolved Notice of the key, read only when none is open;
    ``open_count`` is the audience's open Notices, the overflow Notice not counted.
    """

    now: datetime
    open: NoticeRecord | None
    resolved: NoticeRecord | None
    open_count: int


@dataclass(frozen=True, slots=True)
class Write:
    """What a raise does: make a new Notice (no ``notice_id``) or move the one named, with the
    draft's parameters, severity and target. An ``opening`` takes the next ``opened_seq`` and
    makes the Notice unread again; the rest only count an occurrence. A write that is not
    ``counted`` is a reconciliation restating what stands, which is no new occurrence."""

    draft: NoticeDraft
    opening: bool
    notice_id: str | None = None
    counted: bool = True


class Refusal(StrEnum):
    """Why a raise writes nothing: the audience is at its cap, or a reconciliation's reading of
    the state is older than the resolution of the key it would open again."""

    OVERFLOW = "overflow"
    STALE = "stale"


class NoticeStore(Protocol):
    async def initialize(self, *, validate_only: bool) -> None: ...

    async def clock(self) -> datetime:
        """The instant the store's clock reads: the one every process agrees on."""
        ...

    async def apply(
        self, draft: NoticeDraft, decide: Callable[[Standing], Write | Refusal]
    ) -> NoticeRecord | Refusal:
        """Write what ``decide`` says for the draft's audience and key, or say why nothing was.

        Every change to whether a key has an open Notice, a raise or a resolution, is made under
        that key's lock and stamped with the store's clock under it, so the order the stamps
        give is the order the changes took effect in.
        """
        ...

    async def resolve(self, audience: Audience, key: str) -> bool:
        """Resolve the audience's open Notice of ``key``; whether there was one."""
        ...

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> int:
        """Resolve every open Notice of ``audience`` targeting ``kind`` (and one of ``refs``, or
        every ref of that kind when ``refs`` is ``None``), clearing the dead target on each
        matching Notice."""
        ...

    async def resolve_absent(
        self,
        notice_type: str,
        keep: Collection[tuple[Audience, str]],
        *,
        raised_before: datetime,
    ) -> int:
        """Resolve every open Notice of the type whose audience and key are not in ``keep`` and
        that was last raised before ``raised_before``: one raised since, while the state it
        reconciles was being read, is left."""
        ...

    async def get(self, notice_id: str) -> NoticeRecord | None: ...

    async def resolve_by(self, notice_id: str, reader: Reader) -> bool:
        """Resolve one open Notice on a reader's Done; whether it was open."""
        ...

    async def list(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        resolved: bool,
        limit: int,
        before_seq: int | None,
    ) -> tuple[Listed, ...]:
        """The reader's open (or resolved) Notices of these types, newest opening first, the ones
        opened before ``before_seq`` when it is given."""
        ...

    async def unread(self, reader: Reader, *, types: Collection[str]) -> Unread: ...

    async def mark_read(self, reader: Reader, notice_id: str) -> None: ...

    async def mark_all_read(
        self, reader: Reader, *, types: Collection[str], up_to_seq: int
    ) -> None:
        """Mark every open Notice of these types the reader sees, opened no later than
        ``up_to_seq``, as read: one opened since the reader's listing is not marked unseen."""
        ...

    async def mark_target_read(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        ending_types: Collection[str],
        kind: TargetKind,
        ref: str,
    ) -> int:
        """Mark every open Notice of ``types`` targeting ``(kind, ref)`` visible to ``reader``
        as read, resolving those whose type is in ``ending_types``; returns the count marked."""
        ...

    async def sweep(self, *, types: Collection[str], retention: timedelta, cap: int) -> int:
        """Delete resolved Notices older than ``retention`` and every Notice of a type not in
        ``types``, with their receipts, and resolve each overflow Notice whose audience is under
        ``cap`` again; the number deleted."""
        ...


__all__ = ["NoticeStore", "Refusal", "Standing", "Write"]
