# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Notice and what it is made of (ADR 0131): its severity, audience and target, the draft a
producer raises, and the record the store keeps.

This module has no I/O and no clock. A Notice points at state that is durable elsewhere and is
never the record of it, so nothing here carries words: a Notice stores its typed parameters, and
the words are rendered from them when they are read (``registry``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel

#: The longest key, and the longest reference a target holds.
KEY_MAX_CHARS = 200
TARGET_REF_MAX_CHARS = 64


class Severity(StrEnum):
    """What the person is asked to do: nothing (``info``), decide or act (``action``), or the
    product is broken and cannot work around it (``alert``)."""

    INFO = "info"
    ACTION = "action"
    ALERT = "alert"

    @property
    def rank(self) -> int:
        """Escalation order: a raise at a higher rank is an opening again."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {Severity.INFO: 0, Severity.ACTION: 1, Severity.ALERT: 2}


class Resolution(StrEnum):
    """Who ends a Notice: its producer, when the condition no longer holds, or a reader's Done."""

    PRODUCER = "producer"
    READER = "reader"


class AudienceKind(StrEnum):
    OWNER = "owner"
    DEPLOYMENT = "deployment"


@dataclass(frozen=True, slots=True)
class Audience:
    """Who a Notice is for: one owner, or the deployment's administrators."""

    owner_id: str | None = None

    @classmethod
    def owned_by(cls, owner_id: str) -> Self:
        return cls(owner_id)

    @property
    def kind(self) -> AudienceKind:
        return AudienceKind.DEPLOYMENT if self.owner_id is None else AudienceKind.OWNER


DEPLOYMENT = Audience()


class TargetKind(StrEnum):
    """The closed set of places a Notice may point at, all inside the application."""

    CONVERSATION = "conversation"
    SCHEDULE = "schedule"
    SETTINGS = "settings"


#: The sections of the Web's Settings dialog (``SettingsSection`` in ``ui/settings-summary.ts``,
#: which a test holds this tuple to).
SETTINGS_SECTIONS = (
    "connections",
    "agent-accounts",
    "memory",
    "skills",
    "conversations",
    "privacy",
    "language",
    "notifications",
    "models",
    "policies",
)


@dataclass(frozen=True, slots=True)
class Target:
    """The place to act: a conversation or Schedule by id, or a section of Settings.

    Never an external URL; the Web turns the kind into the intent that opens it.
    """

    kind: TargetKind
    ref: str

    def __post_init__(self) -> None:
        if not 0 < len(self.ref) <= TARGET_REF_MAX_CHARS:
            raise ValueError(f"a {self.kind} target names its place in 1 to 64 characters")
        if self.kind is TargetKind.SETTINGS and self.ref not in SETTINGS_SECTIONS:
            raise ValueError(f"Settings has no section {self.ref!r}")

    @classmethod
    def conversation(cls, conversation_id: str) -> Self:
        return cls(TargetKind.CONVERSATION, conversation_id)

    @classmethod
    def schedule(cls, schedule_id: str) -> Self:
        return cls(TargetKind.SCHEDULE, schedule_id)

    @classmethod
    def settings(cls, section: str) -> Self:
        return cls(TargetKind.SETTINGS, section)

    def to_json(self) -> dict[str, str]:
        return {"kind": str(self.kind), "ref": self.ref}

    @classmethod
    def from_stored(cls, value: Mapping[str, Any] | None) -> Self | None:
        """The target a store kept, or ``None`` where it names no place this release knows (a
        Settings section that was removed, a kind a later release added): the Notice still lists,
        without a place to go, and one stored row never fails a whole listing."""
        if value is None:
            return None
        try:
            return cls(TargetKind(value["kind"]), str(value["ref"]))
        except KeyError, TypeError, ValueError:
            return None


@dataclass(frozen=True, slots=True)
class NoticeDraft:
    """What a producer raises: built by its type (``NoticeType.draft``) and checked against the
    type's registration when it is raised."""

    type: str
    audience: Audience
    key: str
    params: BaseModel
    severity: Severity
    target: Target | None = None


@dataclass(frozen=True, slots=True)
class NoticeRecord:
    """A Notice as the store keeps it. ``opened_seq`` is the one sequence every opening takes,
    which delivery reads; ``read`` is held apart, per reader."""

    notice_id: str
    type: str
    audience: Audience
    key: str
    severity: Severity
    params: Mapping[str, Any]
    target: Target | None
    opened_seq: int
    opened_at: datetime
    first_raised_at: datetime
    last_raised_at: datetime
    occurrences: int
    resolved_at: datetime | None = None
    resolved_by: str | None = None

    @property
    def is_open(self) -> bool:
        return self.resolved_at is None


@dataclass(frozen=True, slots=True)
class Reader:
    """Who is reading: an owner, and whether they hold ``deployment_notices.read``."""

    owner_id: str
    deployment: bool

    def sees(self, record: NoticeRecord) -> bool:
        if record.audience.kind is AudienceKind.DEPLOYMENT:
            return self.deployment
        return record.audience.owner_id == self.owner_id


@dataclass(frozen=True, slots=True)
class Listed:
    """One Notice with whether the reader has read it since its latest opening."""

    notice: NoticeRecord
    read: bool


@dataclass(frozen=True, slots=True)
class Unread:
    """The reader's unread open Notices by severity."""

    action: int = 0
    alert: int = 0
    info: int = 0


__all__ = [
    "DEPLOYMENT",
    "KEY_MAX_CHARS",
    "SETTINGS_SECTIONS",
    "TARGET_REF_MAX_CHARS",
    "Audience",
    "AudienceKind",
    "Listed",
    "NoticeDraft",
    "NoticeRecord",
    "Reader",
    "Resolution",
    "Severity",
    "Target",
    "TargetKind",
    "Unread",
]
