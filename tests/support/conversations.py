# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Stand-ins for what an owner's conversations are read from, shared by the tests that read them."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock

from dlightrag.agent_modules.conversations.records import (
    ConversationDirectory,
    ConversationEntry,
    ConversationNote,
    ConversationPurpose,
    OwnConversation,
)


class NoArtifacts:
    """A reader of Published Artifact bytes that holds none: their files are listed, never read."""

    async def read(self, *, owner_id: str, run_id: str, resource_id: str) -> bytes | None:
        return None


class NoActivity:
    """A reader of a Run's activity that knows no Run: a test that reads no steps names no more."""

    async def activity_page(self, **_: object) -> None:
        return None

    async def children(self, **_: object) -> None:
        return None


def directory_of(
    *,
    owner: str,
    conversation: str,
    notes: tuple[ConversationNote, ...] = (),
    purpose: ConversationPurpose | None = None,
) -> AsyncMock:
    """A directory that holds one conversation of one owner, which is no other's and not the Run's own."""
    held = ConversationEntry(
        conversation_id=conversation,
        title="Held",
        updated_at=datetime(2026, 12, 1, tzinfo=UTC),
        turns=1,
        files=0,
        file_bytes=0,
        files_saved_at=None,
    )

    async def entry(
        *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> ConversationEntry | None:
        return held if (owner_id, conversation_id) == (owner, conversation) else None

    directory = AsyncMock(spec=ConversationDirectory)
    directory.entry.side_effect = entry
    directory.notes.return_value = notes
    directory.purpose.return_value = purpose
    return directory
