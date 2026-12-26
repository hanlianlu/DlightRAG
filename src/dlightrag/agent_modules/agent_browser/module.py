# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Agent Browser, with the Agent Accounts and the Agent Mailbox that go with it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from dlightrag.agent_modules.agent_browser.tools import (
    BrowserToolHost,
    browser_declaration,
    browser_tool,
)
from dlightrag.engine.agent.run.agent_browser.accounts import MAY_REGISTER_PIN, has_mailbox
from dlightrag.engine.agent.run.contract import (
    BROWSER,
    ENVIRONMENT,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    EvidenceBacking,
    RunServices,
    Shape,
    ToolGroup,
    ToolTraits,
)

#: The line ``browser`` is listed under where it is loaded when wanted (ADR 0137).
_BROWSER_GROUP = ToolGroup(
    "A live web browser (open a site, click, fill in a form, sign in, take a screenshot)"
)


@dataclass(frozen=True, slots=True)
class BrowserPin:
    #: Whether the Run may register an account, which acceptance pins (the owner's switch under
    #: the deployment's allowance).
    may_register: bool
    #: Whether the deployment's Agent Accounts have a mailbox that delivers their mail.
    mailbox: bool


class BrowserModule:
    key = BROWSER
    child_exclusions: tuple[ChildExclusion, ...] = ()

    def __init__(
        self,
        *,
        available: bool,
        mailbox: bool,
        may_register: Callable[..., Awaitable[bool]] | None = None,
    ) -> None:
        self._available = available
        self._mailbox = mailbox
        self._may_register = may_register

    async def admit(self, door: Door) -> Admission[BrowserPin]:
        # Read once and pinned with the Run, so what the owner switches later changes no Run
        # already accepted. The deployment's allowance is read again where the Run executes, and
        # is the ceiling.
        allowed = (
            await self._may_register(owner_id=door.owner_id)
            if self._may_register is not None
            else False
        )
        return Admission(
            BrowserPin(may_register=allowed, mailbox=self._mailbox) if self._available else None,
            {MAY_REGISTER_PIN: allowed},
        )

    def restore(self, accepted: Accepted, run: RunServices) -> BrowserPin | None:
        browsing = run.browsing
        if browsing is None or not run.browser_available:
            return None
        accounts = browsing.accounts
        return BrowserPin(may_register=accounts.may_register, mailbox=has_mailbox(accounts))

    def declare(self, pin: BrowserPin, shape: Shape) -> Declared:
        declaration = browser_declaration(
            # Only a Run with a workspace has files to send to a page.
            upload=ENVIRONMENT in shape.held,
            may_register=pin.may_register,
            mailbox=pin.mailbox,
        )
        traits = ToolTraits(evidence=EvidenceBacking("browser"))
        return Declared((DeclaredTool(declaration, _BROWSER_GROUP, traits),))

    def bind(self, pin: BrowserPin, shape: Shape, run: RunServices) -> Bound:
        return Bound(
            {
                "browser": lambda: browser_tool(
                    browser_host(run),
                    environment=run.environment,
                    scheduler=run.access,
                    spill=run.spill,
                    image_preparer=run.image_preparer,
                    child=shape.child,
                )
            }
        )


def browser_host(run: RunServices) -> BrowserToolHost:
    """What the Run's ``browser`` tool reaches, shared by its Parent and every Child: the Run's
    browsing session over its registry, which a capture is read back through."""
    browsing, registry, reader = run.browsing, run.registry, run.registry_reader
    if browsing is None or registry is None or reader is None:
        raise RuntimeError("a Run that holds the browser has a browsing session and a registry")
    return BrowserToolHost(
        browsing.browser,
        registry,
        reader,
        browsing.accounts,
        protected_digests=run.protected_digests,
        protected_index=run.protected_index,
        on_takeover_wait=run.on_browser_takeover_wait,
    )
