# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Messages between an owner's conversations, as a Run sends and reads them (ADR 0019).

The sender's Run and its owner come from the Run; the conversation it writes to is checked to be the
owner's by the statement that keeps the message. A message that asks to wake its conversation is
granted that within the limits the Run was accepted with, and then starts the turn that reads it
through the service that starts every turn nobody typed, accepted under the Runtime Policy values of the
target conversation's own newest Run, never the sender's and never the defaults.
Whatever another conversation wrote that goes into a Run's request, its words and its title, is shown
through the masked reader view first, as the record is: the Run's own conversation is read by readers
who may not be allowed what an administrator is.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from dlightrag.agent_modules.conversations.messages import (
    MessageLimits,
    ReceivedBatch,
    ReceivedMessage,
    SendReceipt,
    WakeNote,
    fits_block,
)
from dlightrag.application.web_conversations.service import WebConversationService
from dlightrag.engine.agent.skill_protection import ReaderView

logger = logging.getLogger(__name__)


class MessageStore(Protocol):
    """Where messages are kept and read."""

    async def append(
        self,
        *,
        owner_id: str,
        run_id: str,
        conversation_id: str,
        text: str,
        wake: bool,
        woken_run: bool,
        limits: MessageLimits,
    ) -> tuple[bool, WakeNote | None, str | None, str]: ...

    async def window(
        self, *, owner_id: str, run_id: str
    ) -> tuple[tuple[ReceivedMessage, ...], int]: ...

    async def note_read(self, *, owner_id: str, run_id: str, through: int) -> None: ...


class AgentConversationMessages:
    """What a Run's Agent sends and reads of the messages between its owner's conversations.

    The service that starts turns is bound after construction, as the Schedules' is: it needs the
    answers the executor that holds this object helps to build. Before it is bound a message is
    kept and never wakes anything.
    """

    def __init__(self, *, store: MessageStore, reader: Callable[[], ReaderView]) -> None:
        self._store = store
        self._reader = reader
        self._conversations: WebConversationService | None = None

    def bind(self, conversations: WebConversationService) -> None:
        self._conversations = conversations

    async def send(
        self,
        *,
        owner_id: str,
        run_id: str,
        conversation_id: str,
        text: str,
        wake: bool,
        woken_run: bool,
        limits: MessageLimits,
    ) -> SendReceipt:
        woken, note, title, _message_id = await self._store.append(
            owner_id=owner_id,
            run_id=run_id,
            conversation_id=conversation_id,
            text=text,
            wake=wake,
            woken_run=woken_run,
            limits=limits,
        )
        if not woken or self._conversations is None:
            return SendReceipt("delivered", title, note)
        # The message is kept in both records by now, so nothing after this may fail the send: a wake
        # that could not be started is a delivered message, and the receipt says why.
        try:
            outcome = await self._conversations.wake_for_messages(owner_id, conversation_id)
        except Exception:
            logger.warning(
                "A message was kept but the turn it asked for could not be started",
                exc_info=True,
            )
            return SendReceipt("delivered", title, "unavailable")
        return SendReceipt(outcome, title)

    async def take(self, *, owner_id: str, run_id: str) -> ReceivedBatch:
        """The messages the Run takes into its context, through the masked reader view, and a note on
        its own turn of how far it read, so the next Run of the conversation reads from there."""
        window, total = await self._store.window(owner_id=owner_id, run_id=run_id)
        reader = self._reader()
        shown = tuple(
            replace(
                message,
                from_title=None if message.from_title is None else reader(message.from_title),
                text=reader(message.text),
            )
            for message in window
        )
        count = fits_block(shown)
        if count:
            await self._store.note_read(
                owner_id=owner_id, run_id=run_id, through=shown[count - 1].sequence
            )
        return ReceivedBatch(shown[:count], waiting=total - count)


__all__ = ["AgentConversationMessages", "MessageStore"]
