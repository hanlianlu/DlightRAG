# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The progress phases of an Answer Run: what the Run's own record says it is doing.

A phase is the executor-owned string a Run's row and its ``progress`` events carry, and the
Web turns it into the line under a working answer. An Answer Run passes through three, and each
names what the Run is doing rather than a stage of a pipeline the Run no longer has:

- ``preparing``: from the claim until the agent starts. The executor reads the Session, pins the
  models, composes the tools and resolves the resources, and claims the Agentspace. Nothing the
  model does has begun. (A Retrieval Run has a ``planning`` phase of its own; the two share no
  meaning.)
- ``working``: the agent is at its work, between the Operation's acceptance and the end of the
  answer's last turn: its model turns, its tool calls and its waits on children. A draft that was
  streamed and then followed by tool calls, or discarded after a steer, a follow-up or a Child's
  result, returns the Run here.
- ``generating``: the text of the answer is being written to the client, from its first streamed
  token, or from the moment a finished answer is read out whole, until the Run settles.
- ``waiting_for_human``: the Run has durably suspended in ``WaitingForHuman`` (ADR 0136) for a
  person's response and released its worker slot until the owner responds or the wait expires.
"""

from __future__ import annotations

from typing import Final

PREPARING: Final = "preparing"
WORKING: Final = "working"
GENERATING: Final = "generating"
WAITING_FOR_HUMAN: Final = "waiting_for_human"

__all__ = ["GENERATING", "PREPARING", "WAITING_FOR_HUMAN", "WORKING"]
