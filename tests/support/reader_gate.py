# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A reader gate for an Application double: what a composed process's ``skill_protection`` does."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from dlightrag.application.access.control import (
    AccessAction,
    AccessDeniedError,
    AccessSubject,
    AllowAllAccessControl,
)
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView


class OrdinaryReaders(AllowAllAccessControl):
    """A policy under which nobody holds ``protected_skill_text.read``, the administrator's Action.

    A double's own policy has no rules, so its one caller holds every Action and is an
    administrator, who is shown a protected Skill's text as it stands. A test of what an ordinary
    reader is shown names this policy.
    """

    async def check(
        self, subject: AccessSubject, action: str, *, workspace: str | None = None
    ) -> None:
        if action == AccessAction.PROTECTED_SKILL_TEXT_READ:
            raise AccessDeniedError(f"Access denied for action={action}")


def protection_of(mask: Callable[[str], str], *, index: ProtectedTextIndex | None = None) -> Any:
    """The protection a double carries, whose mask is the given function.

    It answers ``reader`` as ``SkillProtection`` does: the protected view for a reader, and the
    record as it stands for an administrator.
    """
    held = ProtectedTextIndex.empty() if index is None else index

    def reader(*, administrator: bool) -> ReaderView:
        if administrator:
            return ReaderView.administrator()
        return ReaderView(mask=mask, index=held)

    async def areader(*, administrator: bool) -> ReaderView:
        return reader(administrator=administrator)

    return SimpleNamespace(mask=mask, index=held, reader=reader, areader=areader)


def gate_ordinary_readers(
    application: Any, mask: Callable[[str], str], *, index: ProtectedTextIndex | None = None
) -> None:
    """Give the double a populated gate, and a caller who is an ordinary reader of it."""
    application.skill_protection = protection_of(mask, index=index)
    application.access_control = OrdinaryReaders()


def reader_of(index: ProtectedTextIndex | None = None) -> ReaderView:
    """The view an ordinary reader is given over ``index``: no index is a deployment with no
    protected Skill, whose reader still sees a result a Tool marked withheld as its placeholder."""
    held = ProtectedTextIndex.empty() if index is None else index
    return ReaderView(mask=held.mask, index=held)
