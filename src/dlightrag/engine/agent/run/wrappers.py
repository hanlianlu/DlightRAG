# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a tool's traits do to it when a Session composes it (ADR 0124, decision 2).

No wrapper is applied by a tool's name: a Module declares the trait, and the composer applies it.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

from pydantic import BaseModel

from dlightrag.engine.agent.environment.errors import FullOutputUnavailable
from dlightrag.engine.agent.run.contract import EvidenceBacking, RunServices, ToolTraits
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.tool_content import ToolTextPart, tool_content_attachments
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult, ToolRuntime
from dlightrag.engine.agent.tools.files import SpillWriter, preview_or_spill, spill_continuation
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import (
    WEB_SEARCH,
    Admission,
    EvidenceItem,
    PassageItem,
    SourceRef,
    web_chunk_id,
)


def apply_traits(tool: AgentTool, traits: ToolTraits, run: RunServices) -> AgentTool:
    """The tool a Session executes: the Module's own, with what its traits ask of the Run."""
    if traits.evidence is not None:
        tool = ledger_backed(tool, run.evidence, traits.evidence)
    if traits.spill_bounded:
        tool = bounded_injected_result(tool, run.spill)
    if traits.records_delivery:
        tool = recording_delivery(tool, run.delivery_ledger)
    return tool


def recording_delivery(tool: AgentTool, ledger: DeliveryLedger | None) -> AgentTool:
    """Record the command an execution Tool ran for the delivery preview, and run it unchanged.

    The wrapper adds no behaviour: the Tool's declaration, result, effects and replay policy are
    the Tool's own. Only the command line of an execution Tool reaches the ledger here, because a
    command that names a declared verifier is the one in-loop fact a preview can state about it
    (ADR 0058). The facts of a ``load_skill`` and of a ``read`` (what a Skill was activated with,
    whether its declared document was read, ADR 0057) are not recorded here: the Runtime may cut
    the result to the model's residual capacity after the Tool returns, and the cut is part of the
    record, so the settlement records them (``RunOrchestrator.record_settlement``).
    """
    if ledger is None:
        return tool

    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        result = await tool.execute(raw, runtime)
        command = getattr(raw, "command", None)
        ledger.record_execution(
            tool_name=tool.name,
            command=command if isinstance(command, str) else None,
            failed=result.is_error,
        )
        return result

    return replace(tool, execute=execute)


def bounded_injected_result(tool: AgentTool, spill: SpillWriter | None) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        result = await tool.execute(raw, runtime)
        # Existing cursor/spill results already own their continuation. Runtime
        # fitting retains protected text and attachments without duplicating it.
        if result.protected_text or result.effects.committed_outputs:
            return result
        try:
            text, receipt = await preview_or_spill(result.text_content, spill=spill, tool=tool.name)
        except FullOutputUnavailable, OSError:
            return replace(
                result,
                parts=(
                    ToolTextPart(
                        f"Tool {tool.name} completed but its full output is unavailable. Do not retry automatically; identify the unavailable part in the final Answer."
                    ),
                    *tool_content_attachments(result.parts),
                ),
                is_error=True,
            )
        if receipt is None:
            return result
        return replace(
            result,
            parts=(ToolTextPart(text), *tool_content_attachments(result.parts)),
            protected_text=spill_continuation(receipt.resource_id),
            effects=replace(
                result.effects, committed_outputs=(*result.effects.committed_outputs, receipt)
            ),
        )

    return replace(tool, execute=execute)


def ledger_backed(tool: AgentTool, evidence: EvidenceLedger, backing: EvidenceBacking) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        result = await tool.execute(raw, runtime)
        admission = resource_evidence(backing, result)
        if admission.items:
            await runtime.in_source_order()
            # This Tool's own result already carries each passage's body, the excerpt's text
            # for `read_resource` and its pixels for `view`, so the ledger labels the passage where it
            # stands rather than carrying it twice in one request.
            evidence.add(admission, carried_by_tool=True)
            await evidence.aflush_images()
        return result

    return replace(tool, execute=execute)


def resource_evidence(backing: EvidenceBacking, result: ToolResult) -> Admission:
    """What a Tool that reads a Resource admits to the Run's Evidence, by what it returned."""
    if not result.effects.evidence_sources or not result.text_content.strip():
        return Admission()
    label = backing.label
    source = result.effects.evidence_sources[0]
    resource_id = source.resource_id
    kind = source.source_type
    # The handle is the Resource the Tool read, the one ``read_resource`` takes again: a search
    # hit's own handle is written by its tool, and a corpus document has none.
    metadata = {
        "source_uri": source.source_uri,
        "source_download_locator": source.source_uri,
        "title": source.title,
        "resource_id": resource_id,
        **dict(source.attributes),
    }
    ref = SourceRef(
        kind,
        str(metadata.get("title") or resource_id),
        resource_id,
        tuple(metadata.items()),
    )

    def passage(
        chunk_id: str, discriminator: str, text: str, page: int | None = None
    ) -> PassageItem:
        # A Web resource is the page it was read from, so reading the same page again is the same
        # passage; every other resource is named by the Tool and what it returned.
        return PassageItem(
            chunk_id=web_chunk_id(source.source_uri, discriminator)
            if kind == WEB_SEARCH
            else chunk_id,
            reference_id=resource_id,
            text=text,
            source=ref,
            page=page,
        )

    items: list[EvidenceItem] = []
    if not backing.visual:
        for text in filter(str.strip, source.passages):
            identity = hashlib.sha256(f"{label}\0{text}".encode()).hexdigest()[:16]
            items.append(
                passage(f"{resource_id}::{label}::{identity}", f"{label}:{identity}", text)
            )
        return Admission(tuple(items))
    for attachment in tool_content_attachments(result.parts):
        viewed = attachment.source
        if viewed is None:
            raise ValueError("visual evidence requires exact source provenance")
        items.append(
            passage(
                f"{viewed.resource_id}::{label}::{attachment.resource_id}",
                attachment.resource_id,
                f"Viewed pixels: {attachment.safe_name}",
                viewed.page,
            )
        )
    return Admission(tuple(items))


__all__ = [
    "apply_traits",
    "bounded_injected_result",
    "ledger_backed",
    "recording_delivery",
    "resource_evidence",
]
