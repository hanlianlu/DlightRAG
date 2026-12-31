# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Profile Memory: what the owner's assistant keeps across conversations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from dlightrag_memory import Memory, MemoryStore

from dlightrag.agent_modules.profile_memory.memory import ENABLED_PIN, EPOCH_PIN, memory_enabled
from dlightrag.agent_modules.profile_memory.tools import (
    MEMORY_MUTATION_TOOLS,
    MEMORY_REMEMBER,
    MemoryHost,
    forget_declaration,
    forget_tool,
    lookup_declaration,
    lookup_tool,
    remember_declaration,
    remember_tool,
    undo_declaration,
    undo_tool,
)
from dlightrag.engine.agent.run.bindings import RunToolClaim
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    PromptSection,
    RunFacts,
    RunServices,
    Shape,
)

PROFILE_MEMORY_GUIDANCE = """\
Report a memory change only after its tool confirms it.\
"""


@dataclass(frozen=True, slots=True)
class ProfileMemoryPin:
    #: The owner's memory epoch the Run was accepted under.
    epoch: int


@dataclass(frozen=True, slots=True)
class MemoryAccess:
    """Whether this owner's memory may be read and written now, which acceptance pinned and the
    owner's setting can have withdrawn since."""

    allowed: bool


def recall_allowed(facts: RunFacts) -> bool:
    """Whether the Run may inject what the owner's memory recalls: every Run asks, whatever tools
    it holds."""
    access = facts.resolved.get(ProfileMemoryModule.key)
    return isinstance(access, MemoryAccess) and access.allowed


class ProfileMemoryModule:
    key = "profile_memory"
    #: Durable owner memory belongs to the Run that owns the answer; a Child only looks it up. The
    #: text is the request's own, byte for byte, down to the space where a comma would be.
    child_exclusions = (
        ChildExclusion("memory", MEMORY_MUTATION_TOOLS, "changing memory ({tools}) "),
    )

    def __init__(
        self,
        store: MemoryStore | None,
        capability_current: Callable[..., Awaitable[bool]] | None = None,
        capability: Callable[..., Awaitable[tuple[bool, int]]] | None = None,
    ) -> None:
        self._store = store
        self._capability_current = capability_current
        self._capability = capability

    async def admit(self, door: Door) -> Admission[ProfileMemoryPin]:
        # Read once, like every pin: the Run's tools are what it was accepted with. A deployment
        # that composes no settings store leaves memory on.
        enabled, epoch = (
            await self._capability(owner_id=door.owner_id) if self._capability else (True, 0)
        )
        return Admission(
            ProfileMemoryPin(epoch=epoch) if enabled and self._store is not None else None,
            {ENABLED_PIN: enabled, EPOCH_PIN: epoch},
        )

    async def resolve(self, accepted: Accepted, claim: RunToolClaim) -> MemoryAccess:
        """The owner's memory may be used while the Run was accepted with it on and its epoch is
        still the owner's current one. A deployment that composes no settings store leaves it on."""
        allowed = memory_enabled(accepted.prepared)
        if allowed and self._capability_current is not None:
            epoch = int(accepted.prepared.get(EPOCH_PIN) or 0)
            allowed = await self._capability_current(owner_id=claim.owner_id, epoch=epoch)
        return MemoryAccess(allowed)

    def restore(self, accepted: Accepted, run: RunServices) -> ProfileMemoryPin | None:
        """Held while this process has a store and the owner's memory may still be used.

        A Run accepted with the tools whose owner has since turned memory off is composed without
        them, and so is refused as incompatible, since its accepted plan names them.
        """
        if self._store is None or not recall_allowed(run.facts):
            return None
        return ProfileMemoryPin(epoch=int(accepted.prepared.get(EPOCH_PIN) or 0))

    def declare(self, pin: ProfileMemoryPin, shape: Shape) -> Declared:
        return Declared(
            (
                DeclaredTool(remember_declaration(), EVERY_REQUEST),
                DeclaredTool(forget_declaration(), EVERY_REQUEST),
                DeclaredTool(undo_declaration(), EVERY_REQUEST),
                DeclaredTool(lookup_declaration(), EVERY_REQUEST),
            ),
            (PromptSection(PROFILE_MEMORY_GUIDANCE, frozenset({MEMORY_REMEMBER}), order=60),),
        )

    def bind(self, pin: ProfileMemoryPin, shape: Shape, run: RunServices) -> Bound:
        # A Child's writes are its own Session's.
        host = MemoryHost(
            owner_id=run.facts.owner_id,
            run_id=run.facts.run_id,
            session_id=run.child_session_id or run.facts.session_id,
            memory=Memory(self._store) if self._store is not None else None,
            enabled=True,
            epoch=pin.epoch,
            capability_current=self._capability_current,
            protected_index=run.protected_index,
        )
        return Bound(
            {
                remember_declaration().name: lambda: remember_tool(host=host),
                forget_declaration().name: lambda: forget_tool(host=host),
                undo_declaration().name: lambda: undo_tool(host=host),
                lookup_declaration().name: lambda: lookup_tool(host=host),
            }
        )
