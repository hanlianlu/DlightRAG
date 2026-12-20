# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Exact selected Entry attachments requested from retained Run references."""

import base64
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.session.entries import ToolResultMessageEntry
from dlightrag.engine.agent.session.fold import retained_session_entries
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.agent.tool_content import (
    ToolResourceAttachmentPart,
    decode_tool_content,
    encode_tool_content,
)
from dlightrag.engine.ai.media import decode_image_base64


@dataclass(frozen=True, slots=True)
class AttachmentOccurrence:
    entry_id: str
    part_index: int
    attachment: ToolResourceAttachmentPart

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "part_index": self.part_index,
            "attachment": encode_tool_content((self.attachment,))[0],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> AttachmentOccurrence:
        parts = decode_tool_content([payload.get("attachment")])
        part = parts[0]
        if (
            not isinstance(part, ToolResourceAttachmentPart)
            or not isinstance(payload.get("entry_id"), str)
            or not payload["entry_id"]
            or type(payload.get("part_index")) is not int
            or payload["part_index"] < 0
        ):
            raise ValueError("invalid attachment occurrence")
        occurrence = cls(payload["entry_id"], payload["part_index"], part)
        if occurrence.canonical_payload() != payload:
            raise ValueError("attachment occurrence must use the closed durable encoding")
        return occurrence

    @property
    def reference_id(self) -> str:
        """Retention identity is an Entry position, never a source handle or digest."""
        return f"attachment-occurrence:{self.entry_id}:{self.part_index}"


@dataclass(frozen=True, slots=True)
class AttachmentReplaySelection:
    session_id: str
    lane_id: str
    head_entry_id: str
    occurrences: tuple[AttachmentOccurrence, ...]

    @classmethod
    def from_snapshot(cls, snapshot: AgentSessionSnapshot) -> AttachmentReplaySelection:
        lane = snapshot.tree.lane(snapshot.selected_lane_id)
        entries = retained_session_entries(
            snapshot.tree.ancestry(snapshot.selected_lane_id), snapshot.active_projection
        )
        elided = (
            frozenset(snapshot.active_projection.elided_entry_ids)
            if snapshot.active_projection is not None
            else frozenset()
        )
        return cls(
            session_id=snapshot.session_id.value,
            lane_id=snapshot.selected_lane_id.value,
            head_entry_id=lane.head_entry_id.value if lane.head_entry_id is not None else "",
            occurrences=tuple(
                AttachmentOccurrence(entry.entry_id.value, index, replace(part, data=b""))
                for entry in entries
                if isinstance(entry, ToolResultMessageEntry) and entry.entry_id not in elided
                for index, part in enumerate(entry.result.parts)
                if isinstance(part, ToolResourceAttachmentPart)
            ),
        )


def admit_durable_attachment_messages(
    messages: list[dict[str, Any]],
    snapshots: Mapping[str, bytes],
    budget: RunImageBudget | None,
    *,
    already_admitted: Mapping[str, int] | None = None,
    initial_counts: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Rebuild one run's image budget from retained durable attachment occurrences."""
    admitted = dict(initial_counts or {})
    for message in messages:
        blocks = message.get("content")
        for block in blocks if isinstance(blocks, list) else ():
            if not isinstance(block, dict) or block.get("type") != "image_url":
                continue
            image = block.get("image_url", {})
            url = image.get("url", "") if isinstance(image, dict) else ""
            if not isinstance(url, str) or not url.startswith("data:"):
                raise ValueError("inherited image requires retained inline bytes")
            content, _ = decode_image_base64(url)
            if budget is None or not budget.reserve_prepared(content, label="inherited_image"):
                raise RunInputOverflowError(
                    "Inherited image exceeds the current model image budget"
                )
        attachments = message.get("attachments")
        if not isinstance(attachments, list):
            continue
        for attachment in attachments:
            if not isinstance(attachment, dict):
                raise ValueError("invalid durable attachment")
            resource_id = str(attachment.get("resource_id") or "")
            content = snapshots.get(resource_id)
            if content is None:
                raise ValueError("durable visual evidence blob is missing")
            validate_attachment_snapshot(attachment, content)
            media_type = str(attachment.get("media_type") or "application/octet-stream")
            count = admitted.get(resource_id, 0) + 1
            if media_type.startswith("image/") and count > (already_admitted or {}).get(
                resource_id, 0
            ):
                if budget is None or not budget.reserve_prepared(
                    content,
                    label=f"durable_attachment:{resource_id}",
                ):
                    raise RunInputOverflowError(
                        "Retained visual evidence exceeds the current model image budget"
                    )
            admitted[resource_id] = count
    return admitted


def hydrate_attachment_messages(
    messages: list[dict[str, Any]],
    snapshots: Mapping[str, bytes],
    *,
    admissions: Mapping[str, int] | None = None,
) -> None:
    """Restore transport-private attachment bytes after durable Session decode."""
    occurrences: dict[str, int] = {}
    for message in messages:
        attachments = message.get("attachments")
        if not isinstance(attachments, list):
            continue
        for attachment in attachments:
            if not isinstance(attachment, dict):
                raise ValueError("invalid durable attachment")
            resource_id = str(attachment.get("resource_id") or "")
            content = snapshots.get(resource_id)
            if content is None:
                raise ValueError("durable visual evidence blob is missing")
            occurrence = occurrences.get(resource_id, 0) + 1
            occurrences[resource_id] = occurrence
            if admissions is not None and occurrence > admissions.get(resource_id, 0):
                raise RunInputOverflowError(
                    "Retained visual evidence was not admitted to the model image budget"
                )
            validate_attachment_snapshot(attachment, content)
            media_type = str(attachment.get("media_type") or "application/octet-stream")
            encoded = base64.b64encode(content).decode("ascii")
            data_url = f"data:{media_type};base64,{encoded}"
            if attachment.get("data_url") not in (None, data_url):
                raise ValueError("durable attachment inline bytes mismatch its snapshot")
            attachment["data_url"] = data_url


def validate_attachment_snapshot(attachment: Mapping[str, Any], content: bytes) -> None:
    digest = str(attachment.get("content_digest") or "")
    size = int(attachment.get("size_bytes") or 0)
    if hashlib.sha256(content).hexdigest() != digest or len(content) != size:
        raise ValueError("durable tool attachment does not match its Blob snapshot")


def admit_durable_attachments(
    messages: list[dict[str, Any]],
    snapshots: Mapping[str, bytes],
    budget: RunImageBudget | None,
) -> dict[str, int]:
    """Reserve retained attachment payloads once in a Run's shared image budget, and restore
    their pixels in the messages."""
    admissions = admit_durable_attachment_messages(messages, snapshots, budget)
    hydrate_attachment_messages(messages, snapshots, admissions=admissions)
    return admissions
