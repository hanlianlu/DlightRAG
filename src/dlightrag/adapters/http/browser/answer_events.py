# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Project one durable Answer run's events into browser SSE frames.

The browser subscribes to a run it already owns, so this module holds no
execution state: it renames nothing, commits nothing, and cancels nothing. It
contributes only the projection; replay, keepalive, and detach belong to
``dlightrag.adapters.http.streaming.answer_stream``. Each frame carries the run's durable sequence as
its SSE ``id``, so a reconnect resumes with ``Last-Event-ID`` and sees neither a
gap nor a duplicate.

Unlike the REST projection, a browser ``done`` frame carries rendered
presentation -- sanitized ``html``, the answer text, and answer images -- instead
of the canonical stored result. That presentation is the one the conversation
history serves, serialized the same way (unset fields as explicit nulls), so the
browser reads both through one schema.
"""

from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from dlightrag.adapters.http.browser.conversations import (
    WEB_IMAGE_URL_BASE,
    WEB_SOURCE_DOWNLOAD_BASE,
)
from dlightrag.adapters.http.browser.events import (
    AnswerDoneEvent,
    AnswerErrorEvent,
    AnswerProgressEvent,
)
from dlightrag.adapters.http.browser.presentation import build_answer_presentation
from dlightrag.adapters.http.browser.run_resources import RUN_RESOURCE_URL_BASE
from dlightrag.adapters.http.streaming.answer_stream import sse_frame
from dlightrag.adapters.http.streaming.token_masking import (
    FORGET_EVENT_TYPES,
    STREAM_HOLD_VISIBLE_CHARS,
    TokenFrameMasker,
)
from dlightrag.application.answer.results import project_answer_result
from dlightrag.application.provenance import (
    TOOL_EVENT_TYPES,
    ArtifactAttestation,
    stamp_when_publishing,
)
from dlightrag.application.runs import RunEvent
from dlightrag.engine.agent.skill_protection import ReaderView, mask_reader_strings
from dlightrag.engine.evidence.citations.sources import SourceDownloadLinkBuilder

#: Resolves the Artifact attestation one finished Run's Artifacts carry, exactly the value
#: ``run_attestation`` returns. Async because deriving it replays that Run's durable records, and
#: injected because only the route knows the reader, the config and the owner the derivation is
#: scoped to. ``None`` resolves no record, which leaves the frame exactly as it was before this
#: record existed.
type AttestationResolver = Callable[[], Awaitable[ArtifactAttestation | None]]

#: Resolves the Run's external-image URL rewrite map when the terminal ``done`` frame renders,
#: so a live SSE subscription opened while the Run was still in progress sees images stored later.
type ImageRewritesResolver = Callable[[], Awaitable[Mapping[str, str]]]

#: Longest Tool Subject line this edge renders. The Engine owns the reported bound
#: (``TOOL_SUBJECT_MAX_CHARS``); the edge deliberately names its own so the browser
#: projection does not depend on an Engine internal, and a test pins the two equal
#: so the duplication cannot drift silently.
BROWSER_TOOL_SUBJECT_MAX_CHARS = 64


def render_done_event(
    payload: dict[str, Any],
    *,
    downloadable_workspaces: set[str] | None,
    visual_workspaces: set[str] | None,
    run_id: str | None = None,
    image_rewrites: Mapping[str, str] | None = None,
    attestation: ArtifactAttestation | None = None,
    reader: ReaderView,
) -> AnswerDoneEvent:
    """Derive the finished presentation from the run's canonical result.

    ``attestation`` is the record the caller derived for this Run before the frame was rendered --
    the same record reopening the conversation stamps through the same helper, so a reader who
    watches an Answer finish and a reader who reloads it later are told one thing.

    ``reader`` is the reader's view. A finished answer is shown whole by the ``done``
    presentation, so a live reader needs exactly the view the conversation history applies;
    without it the stream would reveal on completion what it withheld frame by frame.
    """
    if str(payload.get("status")) == "cancelled":
        return AnswerDoneEvent(status="cancelled")
    projected = project_answer_result(
        payload.get("result") or {},
        source_link_builder=SourceDownloadLinkBuilder(base_url=WEB_SOURCE_DOWNLOAD_BASE),
        downloadable_workspaces=downloadable_workspaces,
        visual_workspaces=visual_workspaces,
        image_url_prefix=WEB_IMAGE_URL_BASE,
        run_id=run_id,
        artifact_url_prefix="/web/api/answer",
        run_resource_prefix=RUN_RESOURCE_URL_BASE,
        reader=reader,
    )
    projected = stamp_when_publishing(projected, attestation=attestation)
    answer = str(projected["answer"])
    return AnswerDoneEvent(
        status="succeeded",
        usage=dict(projected.get("usage") or {}),
        presentation=build_answer_presentation(
            answer=answer,
            sources=projected["sources"],
            evidence_images=projected["evidence_images"],
            link_cards=projected.get("link_cards") or [],
            artifacts=projected["artifacts"],
            artifact_outcome=projected["artifact_outcome"],
            artifact_bindings=projected["artifact_bindings"],
            image_rewrites=image_rewrites,
            ended_early=projected["ended_early"],
        ),
    )


def _is_live(event: RunEvent, live_after: int | None) -> bool:
    """Whether this event was committed after the subscriber arrived."""
    return live_after is None or event.sequence > live_after


def _elapsed_ms_since(committed_at: datetime) -> int:
    """Whole milliseconds from one committed event to the frame rendering it.

    This is the one place the browser edge reads a wall clock, and it measures a
    duration rather than an instant, so no reader has to synchronize clocks. A
    deployment whose workers disagree about the clock shows the difference only
    in a replayed counter.
    """
    return max(0, round((datetime.now(UTC) - committed_at).total_seconds() * 1000))


def _browser_payload(
    event: RunEvent,
    *,
    downloadable_workspaces: set[str] | None,
    visual_workspaces: set[str] | None,
    live_after: int | None,
    run_id: str | None,
    tool_labels: Mapping[str, str] | None = None,
    image_rewrites: Mapping[str, str] | None = None,
    attestation: ArtifactAttestation | None = None,
    reader: ReaderView,
) -> Any:
    payload = dict(event.payload)
    match event.event_type:
        case "progress":
            return AnswerProgressEvent(phase=payload["phase"])
        case "token":
            return str(payload.get("text") or "")
        case "reasoning":
            return str(payload.get("text") or "")
        case "reset":
            return {}
        case "tool_start" | "tool_progress" | "tool_end":
            allowed = {
                "tool_name",
                "call_id",
                "source_index",
                "update_sequence",
                "outcome",
                "duration_ms",
                "elapsed_ms",
                "output_bytes",
                "spill_state",
                "attachment_count",
                "object_label",
                "facts",
            }
            projected = {key: value for key, value in payload.items() if key in allowed}
            facts = projected.get("facts")
            if facts is not None:
                projected["facts"] = mask_reader_strings(facts, reader)
            label = projected.get("object_label")
            if isinstance(label, str):
                projected["object_label"] = label[:BROWSER_TOOL_SUBJECT_MAX_CHARS]
            name = projected.get("tool_name")
            display = tool_labels.get(name) if isinstance(name, str) and tool_labels else None
            if display:
                # Resolved here, never stored: the durable event keeps transport-neutral
                # identity, and only this edge knows how to name an owner's tool.
                projected["tool_label"] = display
            if event.event_type == "tool_start" and not _is_live(event, live_after):
                # A replayed start has already been running for a while. Saying how long
                # lets a reloaded trace keep counting instead of restarting from zero.
                projected["elapsed_ms"] = _elapsed_ms_since(event.created_at)
            return projected
        case "human_wait":
            raw_prompt = payload.get("prompt")
            prompt = (
                mask_reader_strings(dict(raw_prompt), reader)
                if isinstance(raw_prompt, Mapping)
                else {}
            )
            return {
                "type": "human_wait",
                "wait_id": str(payload.get("wait_id") or ""),
                "wait_kind": str(payload.get("wait_kind") or "ask_user"),
                "prompt": prompt,
                "expires_at": payload.get("expires_at"),
                **(
                    {"call_id": str(payload["call_id"])}
                    if isinstance(payload.get("call_id"), str)
                    else {}
                ),
                **(
                    {"tool_name": str(payload["tool_name"])}
                    if isinstance(payload.get("tool_name"), str)
                    else {}
                ),
            }
        case "human_wait_resolved":
            return {
                "type": "human_wait_resolved",
                "wait_id": str(payload.get("wait_id") or ""),
                "wait_kind": str(payload.get("wait_kind") or "ask_user"),
                **(
                    {"action": str(payload["action"])}
                    if isinstance(payload.get("action"), str)
                    else {}
                ),
                **(
                    {"reason": str(payload["reason"])}
                    if isinstance(payload.get("reason"), str)
                    else {}
                ),
                **(
                    {"call_id": str(payload["call_id"])}
                    if isinstance(payload.get("call_id"), str)
                    else {}
                ),
                **(
                    {"tool_name": str(payload["tool_name"])}
                    if isinstance(payload.get("tool_name"), str)
                    else {}
                ),
            }
        case "memory_operation_settled":
            allowed = {
                "body",
                "change_id",
                "intent_id",
                "kind",
                "memory_ids",
                "operation",
                "outcome",
                "session_id",
                "supersedes_id",
                "target_change_id",
            }
            safe = {key: value for key, value in payload.items() if key in allowed}
            body = safe.get("body")
            if isinstance(body, str):
                # The settled body is free text an operator typed; a reader's pane is
                # the wrong place for a passage that came out of a protected document.
                safe["body"] = reader(body)
            safe["live"] = _is_live(event, live_after)
            return safe
        case "done":
            done = render_done_event(
                payload,
                downloadable_workspaces=downloadable_workspaces,
                visual_workspaces=visual_workspaces,
                run_id=run_id,
                image_rewrites=image_rewrites,
                attestation=attestation,
                reader=reader,
            )
            if done.status == "cancelled":
                return {"status": "cancelled"}
            # The browser parses this presentation with the schema it parses the history
            # with, and the history serves every unset field as an explicit null.
            return done.model_dump(mode="json")
        case _:
            return AnswerErrorEvent(
                kind=str(payload.get("kind") or "answer_stream_failed"),
                message=str(payload.get("message") or "Service error. Please try again."),
            )


async def browser_frame(
    event: RunEvent,
    *,
    downloadable_workspaces: set[str] | None = None,
    visual_workspaces: set[str] | None = None,
    live_after: int | None = None,
    run_id: str | None = None,
    tool_labels: Mapping[str, str] | None = None,
    image_rewrites: Mapping[str, str] | ImageRewritesResolver | None = None,
    attestation: AttestationResolver | None = None,
    reader: ReaderView,
) -> str:
    """Render one durable event as the frame this browser session reads.

    Async because a finished frame carries the same Artifact attestation and external image
    rewrites the stored conversation does, resolved dynamically when the terminal ``done`` event
    arrives rather than latched when a live subscription opened. Nothing else here waits on I/O.
    """
    resolved_attestation: ArtifactAttestation | None = None
    resolved_rewrites: Mapping[str, str] | None = None
    if event.event_type == "done" and str(event.payload.get("status")) != "cancelled":
        result = event.payload.get("result")
        has_artifacts = isinstance(result, Mapping) and bool(result.get("artifacts"))
        if attestation is not None and has_artifacts:
            resolved_attestation = await attestation()
        if callable(image_rewrites):
            resolved_rewrites = await image_rewrites()
        else:
            resolved_rewrites = image_rewrites
    return sse_frame(
        sequence=event.sequence,
        event_type=event.event_type,
        payload=_browser_payload(
            event,
            downloadable_workspaces=downloadable_workspaces,
            visual_workspaces=visual_workspaces,
            live_after=live_after,
            run_id=run_id,
            tool_labels=tool_labels,
            image_rewrites=resolved_rewrites,
            attestation=resolved_attestation,
            reader=reader,
        ),
    )


class ReaderFrameRenderer:
    """Render one SSE subscription, releasing only text no protected run can own.

    ``token`` and ``reasoning`` frames are where a reader watches text grow, so they are
    the surfaces at which a protected document's text could cross the wire a batch at a
    time. The safe-prefix release that makes that impossible is transport-neutral and lives
    in :class:`~dlightrag.adapters.http.streaming.token_masking.TokenFrameMasker`; this
    class contributes what only the browser projection knows -- the rendered ``done``
    presentation, Tool labels, image rewrites and the terminal attestation -- and composes
    the two.

    State belongs to the subscription: the instance is created by the route that serves one
    follower, so two readers cannot see each other's carry and reconnect replay starts from
    the cursor's text. ``reset`` discards the draft being held, and the terminal frames
    discard it too -- a terminal frame never carries a tail, and the browser's final view is
    the ``done`` presentation projected through the same reader view.

    ``reasoning`` frames carry a second text stream, so they read through a second masker:
    a protected passage crossing a reasoning batch boundary must be withheld just as one
    crossing a token batch is, and the two streams have independent carries. A ``reset``
    (or a terminal frame) forgets both, because the reader's draft is one surface. A Tool
    event closes the thinking block the browser folds there, so it discards the reasoning
    carry: the block's withheld tail is completed by the trace, not released into the next
    block. The token carry is untouched by a Tool event, because an Answer's text resumes
    where it stopped.
    """

    def __init__(
        self,
        reader: ReaderView,
        *,
        downloadable_workspaces: set[str] | None = None,
        visual_workspaces: set[str] | None = None,
        live_after: int | None = None,
        run_id: str | None = None,
        tool_labels: Mapping[str, str] | None = None,
        image_rewrites: Mapping[str, str] | ImageRewritesResolver | None = None,
        attestation: AttestationResolver | None = None,
    ) -> None:
        self._masker = TokenFrameMasker(reader.index)
        self._reasoning_masker = TokenFrameMasker(reader.index)
        self._reader = reader
        self._downloadable_workspaces = downloadable_workspaces
        self._visual_workspaces = visual_workspaces
        self._live_after = live_after
        self._run_id = run_id
        self._tool_labels = tool_labels
        self._image_rewrites = image_rewrites
        self._attestation = attestation

    async def __call__(self, event: RunEvent) -> str:
        if event.event_type == "token":
            released = self._masker.release(str(event.payload.get("text") or ""))
            return sse_frame(sequence=event.sequence, event_type="token", payload=released)
        if event.event_type == "reasoning":
            released = self._reasoning_masker.release(str(event.payload.get("text") or ""))
            return sse_frame(sequence=event.sequence, event_type="reasoning", payload=released)
        if event.event_type in FORGET_EVENT_TYPES:
            self._masker.reset()
            self._reasoning_masker.reset()
        elif event.event_type in TOOL_EVENT_TYPES:
            # A Tool call proves the thinking block ended: discard its carry instead of
            # releasing the withheld tail into the block that streams after the call.
            self._reasoning_masker.reset()
        return await browser_frame(
            event,
            downloadable_workspaces=self._downloadable_workspaces,
            visual_workspaces=self._visual_workspaces,
            live_after=self._live_after,
            run_id=self._run_id,
            tool_labels=self._tool_labels,
            image_rewrites=self._image_rewrites,
            attestation=self._attestation,
            reader=self._reader,
        )


__all__ = [
    "AttestationResolver",
    "ImageRewritesResolver",
    "ReaderFrameRenderer",
    "STREAM_HOLD_VISIBLE_CHARS",
    "browser_frame",
    "render_done_event",
]
