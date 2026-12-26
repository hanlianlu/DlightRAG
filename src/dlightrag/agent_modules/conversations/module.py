# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Conversations: what the owner's other conversations hold, read and copied over, and the messages
they send one another (ADR 0019)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from dlightrag.agent_modules.conversations.messages import (
    MESSAGE_WAKE_KIND,
    SEND_TO_CONVERSATION,
    ConversationMessenger,
    MessageInbox,
    MessageLimits,
    MessagingHost,
    ReceivedBatch,
    render_received,
    send_to_conversation_declaration,
    send_to_conversation_tool,
)
from dlightrag.agent_modules.conversations.records import OwnConversation, OwnerConversations
from dlightrag.agent_modules.conversations.tools import (
    ConversationsHost,
    copy_from_conversation_declaration,
    copy_from_conversation_tool,
    read_conversation_declaration,
    read_conversation_tool,
)
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.run.bindings import RunToolClaim
from dlightrag.engine.agent.run.contract import (
    ENVIRONMENT,
    EVERY_REQUEST,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    ReferenceSection,
    RunServices,
    Shape,
)
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError

#: The prepared-input keys that record whether the Run was accepted with the conversation tools, and
#: the limits on waking a conversation that the Runtime Policy gave it, so a Run executes with what it
#: was accepted with whichever process claims it. Every Run is accepted with both, and a Run without
#: one is refused rather than read as one that was not offered the tools.
CONVERSATIONS_PIN = "conversation_tools_offered"
MESSAGE_LIMITS_PIN = "conversation_message_limits"


@dataclass(frozen=True, slots=True)
class ConversationsPin:
    """What a Run holds of this Module: the limits it may wake conversations within, whether a
    message started it, and the messages it takes in, which came to its conversation since a Run
    last read any."""

    limits: MessageLimits
    woken: bool = False
    batch: ReceivedBatch = ReceivedBatch(())


@dataclass(frozen=True, slots=True)
class ConversationsResolved:
    """The messages this attempt took for the Run, which are the same whenever it asks."""

    batch: ReceivedBatch


def _limits_of(accepted: Accepted) -> MessageLimits:
    pinned = accepted.prepared.get(MESSAGE_LIMITS_PIN)
    if isinstance(pinned, Mapping):
        values = cast(Mapping[str, object], pinned)
        chain, per_hour = values.get("chain"), values.get("per_hour")
        per_conversation = values.get("per_conversation")
        if (
            isinstance(chain, int)
            and isinstance(per_hour, int)
            and isinstance(per_conversation, int)
        ):
            return MessageLimits(chain=chain, per_hour=per_hour, per_conversation=per_conversation)
    raise IncompatibleActiveRunError(f"answer run is missing its {MESSAGE_LIMITS_PIN} pin")


class ConversationsModule:
    key = "conversations"
    # A Child shares its parent's workspace and holds the file tools, and so holds the two that
    # read and copy: neither spends anything the Run's authority keeps (ADR 0019). It is never
    # declared the tool that sends, as it is never declared the one that marks a result for the
    # owner: it reports to its parent, which speaks for the Run.
    child_exclusions: tuple[ChildExclusion, ...] = ()

    def __init__(
        self,
        *,
        conversations: OwnerConversations | None,
        workspace_root: Path | None,
        messenger: ConversationMessenger | None = None,
        inbox: MessageInbox | None = None,
        limits: Callable[[], Awaitable[MessageLimits]] | None = None,
    ) -> None:
        self._conversations = conversations
        self._workspace_root = workspace_root
        self._messenger = messenger
        self._inbox = inbox
        self._limits = limits

    @property
    def _offered(self) -> bool:
        return (
            self._conversations is not None
            and self._workspace_root is not None
            and self._messenger is not None
            and self._inbox is not None
            and self._limits is not None
        )

    async def admit(self, door: Door) -> Admission[ConversationsPin]:
        """Offered to a Run of a process that holds the owner's conversations, with the
        limits the Runtime Policy sets read now, once. A Run asked to be independent is offered
        nothing of them: it has no tool and reads no message sent to its conversation."""
        offered = self._offered and not door.independent
        limits = await self._limits() if offered and self._limits is not None else None
        stored: dict[str, object] = {
            CONVERSATIONS_PIN: offered,
            MESSAGE_LIMITS_PIN: (
                {
                    "chain": limits.chain,
                    "per_hour": limits.per_hour,
                    "per_conversation": limits.per_conversation,
                }
                if limits is not None
                else None
            ),
        }
        return Admission(
            ConversationsPin(limits, door.continuation_kind == MESSAGE_WAKE_KIND)
            if limits is not None
            else None,
            stored,
        )

    async def resolve(
        self, accepted: Accepted, claim: RunToolClaim
    ) -> ConversationsResolved | None:
        """The messages the Run takes in: those that came to its conversation since a Run last read any."""
        if self._inbox is None or accepted.prepared.get(CONVERSATIONS_PIN) is not True:
            return None
        batch = await self._inbox.take(owner_id=claim.owner_id, run_id=claim.run_id)
        return ConversationsResolved(batch) if batch.messages else None

    def restore(self, accepted: Accepted, run: RunServices) -> ConversationsPin | None:
        if not self._offered or run.environment is None:
            return None
        pinned = accepted.prepared.get(CONVERSATIONS_PIN)
        if not isinstance(pinned, bool):
            raise IncompatibleActiveRunError(f"answer run is missing its {CONVERSATIONS_PIN} pin")
        if not pinned:
            return None
        resolved = run.facts.resolved.get(self.key)
        return ConversationsPin(
            _limits_of(accepted),
            accepted.prepared.get("continuation_kind") == MESSAGE_WAKE_KIND,
            resolved.batch if isinstance(resolved, ConversationsResolved) else ReceivedBatch(()),
        )

    def declare(self, pin: ConversationsPin, shape: Shape) -> Declared:
        # What is copied lands in the workspace, so there is nothing to bring without one.
        files = (
            (
                DeclaredTool(read_conversation_declaration(), EVERY_REQUEST),
                DeclaredTool(copy_from_conversation_declaration(), EVERY_REQUEST),
            )
            if ENVIRONMENT in shape.held
            else ()
        )
        if shape.child:
            return Declared(files)
        # What other conversations wrote is data from outside this one: it rides after the
        # transcript in a message of its own, where the Session holds the tool that answers them.
        block = render_received(pin.batch.messages, waiting=pin.batch.waiting)
        references = (
            (ReferenceSection(block, frozenset({SEND_TO_CONVERSATION}), order=30),) if block else ()
        )
        return Declared(
            (*files, DeclaredTool(send_to_conversation_declaration(), EVERY_REQUEST)),
            references=references,
        )

    def bind(self, pin: ConversationsPin, shape: Shape, run: RunServices) -> Bound:
        host = ConversationsHost(
            conversations=cast(OwnerConversations, self._conversations),
            owner_id=run.facts.owner_id,
            own=OwnConversation(session_id=run.facts.session_id, lane_id=run.facts.lane_id),
            workspace_root=cast(Path, self._workspace_root),
        )
        environment = run.environment
        messaging = MessagingHost(
            messenger=cast(ConversationMessenger, self._messenger),
            owner_id=run.facts.owner_id,
            run_id=run.facts.run_id,
            limits=pin.limits,
            woken_run=pin.woken,
            protected_index=run.protected_index,
        )
        return Bound(
            {
                read_conversation_declaration().name: lambda: read_conversation_tool(host),
                copy_from_conversation_declaration().name: lambda: copy_from_conversation_tool(
                    host, cast(ExecutionEnvironment, environment), run.access
                ),
                send_to_conversation_declaration().name: lambda: send_to_conversation_tool(
                    messaging
                ),
            }
        )
