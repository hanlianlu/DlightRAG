# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The one port a producer knows (ADR 0042 §4).

A producer depends on this and on nothing else of Notices: it does not know whether there is an
inbox or a push, and a channel added later changes no producer. It raises after its
own state change has committed, never inside its transaction, and a Notice that cannot be kept
never reaches it: the sink catches and logs what it cannot store, so a Notice is never a reason
for a Fire, a Run or an import to fail.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import Protocol

from dlightrag.application.notices.model import Audience, NoticeDraft, TargetKind


class NoticeSink(Protocol):
    """Where a producer says that something needs a person, and that it no longer does."""

    async def raise_notice(self, draft: NoticeDraft) -> None:
        """Raise the draft's Notice: a new one, an occurrence of the open one, or a reopening."""
        ...

    async def resolve_notice(self, audience: Audience, key: str) -> None:
        """Resolve the audience's open Notice of this key, if there is one."""
        ...

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> None:
        """Resolve every open Notice of ``audience`` targeting ``kind`` (and ``refs``, or every
        ref of that kind when ``refs`` is ``None``), and clear dead target pointers."""
        ...

    async def reconcile(
        self, notice_type: str, read: Callable[[], Awaitable[Sequence[NoticeDraft]]]
    ) -> None:
        """Make the Notices of the type say what ``read`` finds in the durable state, and no
        others, for a producer that sees the whole state of one type at once, across every
        audience.

        The sink calls ``read`` itself, after it has taken the instant its reading must not
        overturn: a raise or a resolution made since is never undone by a state read before it.
        A producer therefore passes how to read, not what it read."""
        ...


class NullNoticeSink:
    """A sink that keeps nothing, for a producer composed without Notices."""

    async def raise_notice(self, draft: NoticeDraft) -> None:
        return None

    async def resolve_notice(self, audience: Audience, key: str) -> None:
        return None

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> None:
        return None

    async def reconcile(
        self, notice_type: str, read: Callable[[], Awaitable[Sequence[NoticeDraft]]]
    ) -> None:
        return None


NO_NOTICES = NullNoticeSink()

__all__ = ["NO_NOTICES", "NoticeSink", "NullNoticeSink"]
