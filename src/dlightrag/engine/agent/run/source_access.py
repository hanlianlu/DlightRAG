# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The record of how the Session reached each public source, kept in the workspace for a Skill's scripts.

A Skill that reports what it cited needs to say which of its sources the Run opened and which it only
saw named in a search result. A script run in the workspace cannot see the Run's Evidence or its
Resources, so the runtime writes what they say to the file the Skill declares (``source_access`` in
its frontmatter, ADR 0107) and keeps it current: after every call, once the Skill is active, the file
is the Session's record as it stands, and a call that changed nothing writes nothing.

The file is the runtime's claim about the Session and a Skill's scripts read it; it is not a check, and
nothing here refuses a call. A Skill that declares no such file has none made for it. The record is
the Session's, so a Child's reading counts as the Run's own (ADR 0057): a Child notes what it reached
in its own ledger, and the parent's ledger takes it in when the Child's outcome is adopted.

The access of each source is Evidence's to say (``engine/evidence/access.py``); this module is the one
place that writes it to the workspace, through the same write the ``write`` tool makes, so the file is
held by the workspace's quota and inventory like any other.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import replace

from pydantic import BaseModel

from dlightrag.engine.agent.environment.access import AccessScheduler, PathAccess
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.tools.contracts import (
    AgentspaceInventoryFacts,
    AgentTool,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    agentspace_integrity_refusal,
    replace_agentspace_file,
)
from dlightrag.engine.evidence.access import SourceAccess, SourceReach, access_record
from dlightrag.engine.evidence.ledger import EvidenceLedger

logger = logging.getLogger(__name__)


def record_bytes(sources: Iterable[SourceAccess]) -> bytes:
    """The file's content: every source the Session reached, once, by the address it is known by.

    ``given_urls`` are the other addresses the Run named the same source by, so a reader that cites
    one of them finds it; a source with none states none. A source whose Resource the Run never
    registered has a null ``resource_id``.
    """
    return (
        json.dumps({"resources": access_record(sources)}, indent=2, ensure_ascii=False) + "\n"
    ).encode()


def recording_source_access(
    tool: AgentTool,
    *,
    evidence: EvidenceLedger,
    ledger: DeliveryLedger | None,
    environment: ExecutionEnvironment | None,
    scheduler: AccessScheduler,
    keeps_file: bool,
) -> AgentTool:
    """The tool with what it did to a source noted, and the file of each active Skill kept current.

    A call that read the original of a Resource or copied it states that on its result
    (``ToolEffects.reached``), and the ledger notes it. The file is written after the call, in source
    order, for every Skill the Session has activated that declares one; the Child Session of a Run
    notes what it reached and leaves the file to the parent, whose ledger takes the Child's in.
    """
    warned: set[str] = set()

    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        result = await tool.execute(raw, runtime)
        reached = () if result.is_error else result.effects.reached
        paths = ledger.source_access_paths() if keeps_file and ledger is not None else ()
        if not reached and not (paths and environment is not None):
            return result
        # The ledger is shared by the calls of a batch that run at once, and the record is what the
        # calls before this one left in it, so it is taken in the order the model made them.
        await runtime.in_source_order()
        for fact in reached:
            evidence.note_reach(
                SourceReach(fact.resource_id, fact.url, fact.access, fact.given_urls)
            )
        if not paths or environment is None:
            return result
        content = record_bytes(evidence.source_accesses())
        for path in paths:
            try:
                written = await _keep(environment, scheduler, path, content)
            except _Unkept:
                if path not in warned:
                    warned.add(path)
                    logger.warning("The source access record %s could not be kept current", path)
                continue
            if written is not None:
                result = _with_inventory(result, written)
        return result

    return replace(tool, execute=execute)


class _Unkept(Exception):
    """The record could not be written: a latched workspace, a quota, a path that is a directory.

    A stale file and a log line, never a failed call: the record states what the Session did, and
    what the Session did does not depend on it.
    """


async def _keep(
    environment: ExecutionEnvironment, scheduler: AccessScheduler, path: str, content: bytes
) -> AgentspaceInventoryFacts | None:
    """Write the record unless the workspace already holds exactly it; the inventory fact of a write."""
    if agentspace_integrity_refusal(environment) is not None:
        raise _Unkept
    try:
        target = environment.resolve(path)
    except PathRejected as exc:
        raise _Unkept from exc
    async with scheduler.hold(PathAccess(path=str(target), kind="read")):
        kind = environment.stat_kind(target)
        if kind == "file" and environment.read_bytes(target) == content:
            return None
    if kind == "directory":
        raise _Unkept
    written = await replace_agentspace_file(environment, scheduler, target, content)
    if isinstance(written, ToolResult):
        raise _Unkept
    return written


def _with_inventory(result: ToolResult, written: AgentspaceInventoryFacts) -> ToolResult:
    """The result with the file the runtime wrote counted in the workspace inventory it reports.

    The inventory of a call that scanned the whole workspace stays a whole scan, with the record
    last, so the file is in it as it stands after the write.
    """
    held = result.effects.workspace_inventory
    inventory = (
        written if held is None else replace(held, upserts=(*held.upserts, *written.upserts))
    )
    return replace(result, effects=replace(result.effects, workspace_inventory=inventory))


__all__ = ["record_bytes", "recording_source_access"]
