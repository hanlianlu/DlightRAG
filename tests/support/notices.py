# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Notice stand-ins: a sink that records what producers say, and a store that keeps Notices in
memory with the transactions of the PostgreSQL store as plain methods."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from dlightrag.application.notices.core_types import NOTICES_OVERFLOW
from dlightrag.application.notices.model import (
    Audience,
    Listed,
    NoticeDraft,
    NoticeRecord,
    Reader,
    TargetKind,
    Unread,
)
from dlightrag.application.notices.store import Refusal, Standing, Write
from tests.support.schedules import Clock


@dataclass
class RecordingSink:
    """A ``NoticeSink`` that remembers what it was told, in order."""

    raised: list[NoticeDraft] = field(default_factory=list)
    resolved: list[tuple[Audience, str]] = field(default_factory=list)
    resolved_targets: list[tuple[Audience, TargetKind, tuple[str, ...] | None]] = field(
        default_factory=list
    )
    reconciled: list[tuple[str, list[NoticeDraft]]] = field(default_factory=list)
    #: Tell the sink to fail the way a broken one would; a producer must not care.
    fails: bool = False

    async def raise_notice(self, draft: NoticeDraft) -> None:
        if self.fails:
            raise RuntimeError("the sink is broken")
        self.raised.append(draft)

    async def resolve_notice(self, audience: Audience, key: str) -> None:
        if self.fails:
            raise RuntimeError("the sink is broken")
        self.resolved.append((audience, key))

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> None:
        if self.fails:
            raise RuntimeError("the sink is broken")
        self.resolved_targets.append((audience, kind, None if refs is None else tuple(refs)))

    async def reconcile(
        self, notice_type: str, read: Callable[[], Awaitable[Sequence[NoticeDraft]]]
    ) -> None:
        if self.fails:
            raise RuntimeError("the sink is broken")
        self.reconciled.append((notice_type, list(await read())))


class FakeNoticeStore:
    """Notices in memory, on a clock the test moves."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self.notices: dict[str, NoticeRecord] = {}
        self.reads: dict[tuple[str, str], datetime] = {}
        self._sequence = 0
        self._ids = 0
        #: Raise from ``apply`` the way a database that went away would.
        self.fails = False

    async def initialize(self, *, validate_only: bool) -> None:
        return None

    async def clock(self) -> datetime:
        return self._clock.now

    def _next(self) -> int:
        self._sequence += 1
        return self._sequence

    def _same(self, record: NoticeRecord, audience: Audience, key: str) -> bool:
        return record.audience == audience and record.key == key

    async def apply(
        self, draft: NoticeDraft, decide: Callable[[Standing], Write | Refusal]
    ) -> NoticeRecord | Refusal:
        if self.fails:
            raise RuntimeError("the database went away")
        now = self._clock.now
        same = [n for n in self.notices.values() if self._same(n, draft.audience, draft.key)]
        open_notice = next((n for n in same if n.is_open), None)
        resolved = max(
            (n for n in same if not n.is_open),
            key=lambda n: n.resolved_at or now,
            default=None,
        )
        count = sum(
            1
            for n in self.notices.values()
            if n.audience == draft.audience and n.is_open and n.type != NOTICES_OVERFLOW.name
        )
        write = decide(Standing(now, open_notice, None if open_notice else resolved, count))
        if isinstance(write, Refusal):
            return write
        params = write.draft.params.model_dump(mode="json")
        if write.notice_id is None:
            self._ids += 1
            record = NoticeRecord(
                notice_id=f"notice-{self._ids}",
                type=draft.type,
                audience=draft.audience,
                key=draft.key,
                severity=write.draft.severity,
                params=params,
                target=draft.target,
                opened_seq=self._next(),
                opened_at=now,
                first_raised_at=now,
                last_raised_at=now,
                occurrences=1,
            )
        else:
            current = self.notices[write.notice_id]
            record = replace(
                current,
                severity=write.draft.severity,
                params=params,
                target=draft.target,
                occurrences=current.occurrences + (1 if write.counted else 0),
                last_raised_at=now,
                resolved_at=None,
                resolved_by=None,
                opened_seq=self._next() if write.opening else current.opened_seq,
                opened_at=now if write.opening else current.opened_at,
            )
        self.notices[record.notice_id] = record
        return record

    async def resolve(self, audience: Audience, key: str) -> bool:
        found = [n for n in self.notices.values() if self._same(n, audience, key) and n.is_open]
        for notice in found:
            self.notices[notice.notice_id] = replace(notice, resolved_at=self._clock.now)
        return bool(found)

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> int:
        if refs is not None and not refs:
            return 0
        allowed = None if refs is None else set(refs)
        resolved = 0
        for notice_id, notice in list(self.notices.items()):
            if notice.audience != audience or notice.target is None:
                continue
            if notice.target.kind is not kind:
                continue
            if allowed is not None and notice.target.ref not in allowed:
                continue
            if notice.is_open:
                self.notices[notice_id] = replace(notice, resolved_at=self._clock.now, target=None)
                resolved += 1
            else:
                self.notices[notice_id] = replace(notice, target=None)
        return resolved

    async def resolve_absent(
        self,
        notice_type: str,
        keep: Collection[tuple[Audience, str]],
        *,
        raised_before: datetime,
    ) -> int:
        stale = [
            n
            for n in self.notices.values()
            if n.type == notice_type
            and n.is_open
            and n.last_raised_at < raised_before
            and (n.audience, n.key) not in keep
        ]
        for notice in stale:
            self.notices[notice.notice_id] = replace(notice, resolved_at=self._clock.now)
        return len(stale)

    async def get(self, notice_id: str) -> NoticeRecord | None:
        return self.notices.get(notice_id)

    async def resolve_by(self, notice_id: str, reader: Reader) -> bool:
        notice = self.notices.get(notice_id)
        if notice is None or not notice.is_open:
            return False
        self.notices[notice_id] = replace(
            notice, resolved_at=self._clock.now, resolved_by=reader.owner_id
        )
        return True

    def _read(self, reader: Reader, notice: NoticeRecord) -> bool:
        read_at = self.reads.get((notice.notice_id, reader.owner_id))
        return read_at is not None and read_at >= notice.opened_at

    async def list(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        resolved: bool,
        limit: int,
        before_seq: int | None,
    ) -> tuple[Listed, ...]:
        shown = sorted(
            (
                n
                for n in self.notices.values()
                if reader.sees(n)
                and n.type in types
                and (not n.is_open) == resolved
                and (before_seq is None or n.opened_seq < before_seq)
            ),
            key=lambda n: -n.opened_seq,
        )
        return tuple(Listed(n, self._read(reader, n)) for n in shown[:limit])

    async def unread(self, reader: Reader, *, types: Collection[str]) -> Unread:
        counts = {"info": 0, "action": 0, "alert": 0}
        for n in self.notices.values():
            if reader.sees(n) and n.type in types and n.is_open and not self._read(reader, n):
                counts[str(n.severity)] += 1
        return Unread(**counts)

    async def mark_read(self, reader: Reader, notice_id: str) -> None:
        self.reads[(notice_id, reader.owner_id)] = self._clock.now

    async def mark_all_read(
        self, reader: Reader, *, types: Collection[str], up_to_seq: int
    ) -> None:
        for n in self.notices.values():
            if reader.sees(n) and n.type in types and n.is_open and n.opened_seq <= up_to_seq:
                self.reads[(n.notice_id, reader.owner_id)] = self._clock.now

    async def mark_target_read(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        ending_types: Collection[str],
        kind: TargetKind,
        ref: str,
    ) -> int:
        ending = set(ending_types)
        marked = 0
        for notice_id, n in list(self.notices.items()):
            if (
                not reader.sees(n)
                or n.type not in types
                or not n.is_open
                or n.target is None
                or n.target.kind is not kind
                or n.target.ref != ref
            ):
                continue
            if not self._read(reader, n):
                self.reads[(notice_id, reader.owner_id)] = self._clock.now
                marked += 1
            if n.type in ending:
                self.notices[notice_id] = replace(
                    n, resolved_at=self._clock.now, resolved_by=reader.owner_id
                )
        return marked

    async def sweep(self, *, types: Collection[str], retention: timedelta, cap: int) -> int:
        for n in [
            n for n in self.notices.values() if n.type == NOTICES_OVERFLOW.name and n.is_open
        ]:
            holding = sum(
                1
                for m in self.notices.values()
                if m.audience == n.audience and m.is_open and m.type != NOTICES_OVERFLOW.name
            )
            if holding < cap:
                self.notices[n.notice_id] = replace(n, resolved_at=self._clock.now)
        doomed = [
            n.notice_id
            for n in self.notices.values()
            if n.type not in types
            or (n.resolved_at is not None and self._clock.now - n.resolved_at > retention)
        ]
        for notice_id in doomed:
            del self.notices[notice_id]
        return len(doomed)


__all__ = ["FakeNoticeStore", "RecordingSink"]
