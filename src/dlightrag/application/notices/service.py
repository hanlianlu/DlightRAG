# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Notices service: the sink producers raise into, and what a reader does with the Notices
they can see (ADR 0042).

Raising is decided by one pure function over what stands for the audience and key, which the
store reads and writes in one transaction: an occurrence of the open Notice counts and tells
nobody again, a raise at a higher severity or after a resolution within 24 hours opens it again,
and a raise past an audience's 200 open Notices keeps nothing and says so once. Nothing a
producer raises can fail the producer.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from dlightrag.application.access.control import (
    AccessAction,
    AccessControl,
    AccessDeniedError,
    AccessSubject,
)
from dlightrag.application.access.principal import owner_id_from_user
from dlightrag.application.notices.core_types import NOTICES_OVERFLOW, OverflowParams
from dlightrag.application.notices.errors import NoticeNotFoundError, NoticeResolutionError
from dlightrag.application.notices.model import (
    Audience,
    Listed,
    NoticeDraft,
    NoticeRecord,
    Reader,
    Resolution,
    TargetKind,
    Unread,
)
from dlightrag.application.notices.registry import NoticeRegistry
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.notices.store import NoticeStore, Refusal, Standing, Write
from dlightrag.application.policies.service import PolicyUnreadableError

logger = logging.getLogger(__name__)

#: The most open Notices one audience holds, and how long after it was resolved a raise opens the
#: same Notice again rather than making another.
OPEN_CAP = 200
REOPEN_WINDOW = timedelta(hours=24)

PAGE_DEFAULT = 50
PAGE_MAX = 200


@dataclass(frozen=True, slots=True)
class NoticeView:
    """A Notice for a reader: its words in their locale, who ends it, and whether they have read
    it since its latest opening."""

    notice: NoticeRecord
    title: str
    body: str
    resolution: Resolution
    read: bool


def decide(
    standing: Standing,
    draft: NoticeDraft,
    *,
    fence: datetime | None = None,
    cap: int = OPEN_CAP,
) -> Write | Refusal:
    """What raising ``draft`` writes, given what stands for its audience and key.

    A raise made while reconciling carries the ``fence`` the reconciliation took before it read
    the state. It restates what stands, so it is no new occurrence; and it opens nothing again
    that was resolved since the fence, because its reading is then the older one and the
    resolution the later news. ``Refusal.OVERFLOW``: the audience is at its cap and this would
    be one more.
    """
    counted = fence is None
    open_notice = standing.open
    if open_notice is not None:
        escalated = draft.severity.rank > open_notice.severity.rank
        return Write(draft, opening=escalated, notice_id=open_notice.notice_id, counted=counted)
    resolved = standing.resolved
    if (
        fence is not None
        and resolved is not None
        and resolved.resolved_at is not None
        and resolved.resolved_at > fence
    ):
        return Refusal.STALE
    if draft.type != NOTICES_OVERFLOW.name and standing.open_count >= cap:
        return Refusal.OVERFLOW
    if (
        resolved is not None
        and resolved.resolved_at is not None
        and standing.now - resolved.resolved_at < REOPEN_WINDOW
    ):
        return Write(draft, opening=True, notice_id=resolved.notice_id, counted=counted)
    return Write(draft, opening=True)


class Notices:
    """Keep Notices, resolve them, and show them to the readers they are for."""

    def __init__(
        self,
        *,
        store: NoticeStore,
        registry: NoticeRegistry,
        access: AccessControl,
        settings: Callable[[], Awaitable[NoticesSettings]],
    ) -> None:
        self._store = store
        self._registry = registry
        self._access = access
        self._settings = settings

    async def start(self, *, validate_only: bool) -> None:
        await self._store.initialize(validate_only=validate_only)

    # -- the sink ----------------------------------------------------------------------------

    async def keep(self, draft: NoticeDraft, *, fence: datetime | None = None) -> bool:
        """Store the draft's Notice, and let what cannot be stored raise: for a caller that must
        know, as the operator command does. ``False``: nothing was stored, because the audience
        is full or the raise was a reconciliation's older reading (``fence``, see ``decide``)."""
        self._registry.validate(draft)
        stored = await self._store.apply(
            draft, lambda standing: decide(standing, draft, fence=fence)
        )
        if stored is Refusal.OVERFLOW:
            await self._overflowed(draft)
        return not isinstance(stored, Refusal)

    async def raise_notice(self, draft: NoticeDraft) -> None:
        await self._guarded(self.keep(draft), "A %s notice could not be raised", draft.type)

    async def _guarded(self, work: Awaitable[object], failure: str, *what: object) -> None:
        """Run what a producer asked for, so that what cannot be done is logged, not raised."""
        try:
            await work
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(failure, *what, exc_info=True)

    async def _overflowed(self, dropped: NoticeDraft) -> None:
        logger.warning(
            "An audience holds the most open notices a deployment allows; a %s notice was dropped",
            dropped.type,
        )
        await self.raise_notice(
            NOTICES_OVERFLOW.draft(
                dropped.audience, "cap", OverflowParams(overflowed_type=dropped.type)
            )
        )

    async def resolve_notice(self, audience: Audience, key: str) -> None:
        await self._guarded(self._store.resolve(audience, key), "A notice could not be resolved")

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> None:
        if refs is not None and not refs:
            return
        await self._guarded(
            self._store.resolve_target(audience, kind, refs),
            "Notices targeting %s could not be resolved",
            str(kind),
        )

    async def reconcile(
        self, notice_type: str, read: Callable[[], Awaitable[Sequence[NoticeDraft]]]
    ) -> None:
        """Make the Notices of the type say what ``read`` finds, and no others.

        The fence is the store's clock before the state is read, so a raise or a resolution made
        after it, which the reading may not show, is never overturned by it: a Notice raised
        since is left open, and a key resolved since is not opened again.
        """
        try:
            fence = await self._store.clock()
            drafts = await read()
            for draft in drafts:
                await self._guarded(
                    self.keep(draft, fence=fence), "A %s notice could not be raised", draft.type
                )
            await self._store.resolve_absent(
                notice_type,
                [(draft.audience, draft.key) for draft in drafts],
                raised_before=fence,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("The %s notices could not be reconciled", notice_type, exc_info=True)

    # -- readers -----------------------------------------------------------------------------

    async def reader(self, subject: AccessSubject) -> Reader:
        """Who this caller is as a reader: their own owner, and whether they hold the Action that
        shows them the deployment's Notices."""
        try:
            await self._access.check(subject, AccessAction.DEPLOYMENT_NOTICES_READ)
        except AccessDeniedError:
            return Reader(owner_id_from_user(subject), deployment=False)
        return Reader(owner_id_from_user(subject), deployment=True)

    async def list(
        self,
        reader: Reader,
        *,
        resolved: bool,
        locale: str,
        limit: int = PAGE_DEFAULT,
        before_seq: int | None = None,
    ) -> tuple[NoticeView, ...]:
        """The reader's open (or resolved) Notices, newest opening first, in their locale."""
        listed = await self._store.list(
            reader,
            types=self._registry.names,
            resolved=resolved,
            limit=max(1, min(limit, PAGE_MAX)),
            before_seq=before_seq,
        )
        return self._render_listed(listed, locale)

    async def list_page(
        self,
        reader: Reader,
        *,
        resolved: bool,
        locale: str,
        limit: int = PAGE_DEFAULT,
        before_seq: int | None = None,
    ) -> tuple[tuple[NoticeView, ...], int | None]:
        """One bounded page of Notices plus the ``before_seq`` cursor for the next page, if more exist."""
        bounded = max(1, min(limit, PAGE_MAX))
        listed = await self._store.list(
            reader,
            types=self._registry.names,
            resolved=resolved,
            limit=bounded + 1,
            before_seq=before_seq,
        )
        has_more = len(listed) > bounded
        page = listed[:bounded]
        next_before_seq = page[-1].notice.opened_seq if has_more and page else None
        return self._render_listed(page, locale), next_before_seq

    def _render_listed(self, listed: Sequence[Listed], locale: str) -> tuple[NoticeView, ...]:
        views = []
        for item in listed:
            notice_type = self._registry.get(item.notice.type)
            if notice_type is None:
                continue
            words = notice_type.render(item.notice.params, locale)
            views.append(
                NoticeView(item.notice, words.title, words.body, notice_type.resolution, item.read)
            )
        return tuple(views)

    async def summary(self, reader: Reader) -> Unread:
        """The reader's unread open Notices by severity: what the badge reads."""
        return await self._store.unread(reader, types=self._registry.names)

    async def mark_read(self, reader: Reader, notice_id: str) -> None:
        """Mark one Notice read; a type that is over once seen (``ends_when_read``) ends with it."""
        record = await self._visible(reader, notice_id)
        await self._store.mark_read(reader, notice_id)
        notice_type = self._registry.get(record.type)
        if notice_type is not None and notice_type.ends_when_read:
            await self._store.resolve_by(notice_id, reader)

    async def mark_all_read(self, reader: Reader, *, up_to_seq: int) -> None:
        """Mark what the reader's listing showed as read: the open Notices opened no later than
        ``up_to_seq``, its newest, so one opened since is still news to them. The ones of a type
        that is over once seen end with it."""
        await self._store.mark_all_read(reader, types=self._registry.names, up_to_seq=up_to_seq)
        ending = tuple(kind.name for kind in self._registry if kind.ends_when_read)
        if not ending:
            return
        seen = await self._store.list(
            reader,
            types=ending,
            resolved=False,
            limit=OPEN_CAP,
            before_seq=up_to_seq + 1,
        )
        for item in seen:
            await self._store.resolve_by(item.notice.notice_id, reader)

    async def mark_target_read(
        self,
        reader: Reader,
        *,
        kind: TargetKind,
        ref: str,
    ) -> Unread:
        """Mark every open Notice targeting ``(kind, ref)`` visible to ``reader`` as read,
        resolving types that end when read, and return the reader's updated unread counts."""
        canonical_ref = ref
        if kind in (TargetKind.CONVERSATION, TargetKind.SCHEDULE):
            try:
                canonical_ref = str(uuid.UUID(ref))
            except ValueError:
                canonical_ref = ref
        ending = tuple(
            notice_type.name for notice_type in self._registry if notice_type.ends_when_read
        )
        await self._store.mark_target_read(
            reader,
            types=self._registry.names,
            ending_types=ending,
            kind=kind,
            ref=canonical_ref,
        )
        return await self.summary(reader)

    async def done(self, reader: Reader, notice_id: str) -> None:
        """Resolve a Notice its reader ends, for its whole audience; refused for one its producer
        ends, which would only come back."""
        record = await self._visible(reader, notice_id)
        notice_type = self._registry.get(record.type)
        if notice_type is not None and notice_type.resolution is Resolution.PRODUCER:
            raise NoticeResolutionError
        await self._store.resolve_by(notice_id, reader)

    async def _visible(self, reader: Reader, notice_id: str) -> NoticeRecord:
        """The Notice, if this reader may see it and its type is still registered."""
        record = await self._store.get(notice_id)
        if record is None or not reader.sees(record) or self._registry.get(record.type) is None:
            raise NoticeNotFoundError
        return record

    # -- upkeep ------------------------------------------------------------------------------

    async def sweep(self) -> None:
        """Delete what retention and the registry no longer keep. A stored document that no longer
        fits its policy fails closed: nothing is deleted until an administrator replaces it."""
        try:
            settings = await self._settings()
        except PolicyUnreadableError:
            logger.warning("The notices policy is unreadable; no notice is deleted")
            return
        deleted = await self._store.sweep(
            types=self._registry.names,
            retention=timedelta(days=settings.retention_days),
            cap=OPEN_CAP,
        )
        if deleted:
            logger.info("Swept %s notices", deleted)


__all__ = [
    "OPEN_CAP",
    "PAGE_DEFAULT",
    "PAGE_MAX",
    "REOPEN_WINDOW",
    "NoticeView",
    "Notices",
    "decide",
]
