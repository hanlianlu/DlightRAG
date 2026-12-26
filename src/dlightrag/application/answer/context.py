# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Assemble one agent request from the run's memory under one capacity."""

import asyncio
import datetime
from collections.abc import Callable, Sequence
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dlightrag.application.answer.prompts.agent import agent_control_prompt
from dlightrag.application.answer.resources.admission import is_image_resource
from dlightrag.engine.agent.context import ContextAuthority, ContextContribution, ContextProjector
from dlightrag.engine.agent.run.continuation_handles import (
    run_context_message,
    session_notes_message,
)
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.request_context import ComposedTurn
from dlightrag.engine.agent.run.resources.models import ResourceManifestEntry
from dlightrag.engine.agent.run.tool_loading import OnDemandTools, place_loaded
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ContextPolicy, ModelProfile
from dlightrag.engine.ai.messages import carries_pixels
from dlightrag.engine.ai.tokens import estimate_messages_tokens
from dlightrag.engine.documents.converters import conversion_format
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.runtime.agentspace import SessionNoteRecord
from dlightrag.engine.sources import safe_source_filename

#: The authorities whose messages stay byte-stable across turns of a Run (everything except the
#: volatile visual lane, which re-renders per request when a tool admits images).
_STABLE_AUTHORITIES: frozenset[ContextAuthority] = frozenset(
    {"system", "reference", "conversation", "working"}
)
#: Contribution authorities that belong to this Run's own user turn (folded into its
#: ``<run_context>`` block rather than appended after tool results). Together with
#: ``_STABLE_AUTHORITIES`` and ``"visual"``, these partition every ``ContextAuthority``.
_RUN_TURN_AUTHORITIES: frozenset[ContextAuthority] = frozenset(
    {"profile", "workspace", "user", "environment"}
)
#: Lower and upper bounds on the provider-billed proportional anchor ratio. Prevents a
#: malformed gateway counter from deflating accounted input by more than half or more than
#: doubling it, while scaling cleanly across both growing turns and post-compaction shrinks.
_MIN_ANCHOR_RATIO = 0.5
_MAX_ANCHOR_RATIO = 2.0


def _no_memory() -> str:
    return ""


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def _clock_statement(moment: datetime.datetime, zone_name: str | None) -> str:
    """The Run's date and time, to the minute: what to take "today" from.

    In UTC always. Where the request named the zone its owner is in, that zone's own time comes
    first, with its name, its offset at that moment and its weekday, so a date such as "today" or
    "Friday" is the owner's and not the server's.
    """
    utc = moment.astimezone(datetime.UTC)
    stated = f"{utc:%A %Y-%m-%d %H:%M} UTC"
    zone = _zone(zone_name)
    if zone is not None:
        local = utc.astimezone(zone)
        stated = f"{local:%A %Y-%m-%d %H:%M} {zone_name} (UTC{_offset(local)}), which is {stated}"
    return f"Current date and time, when this Run began: {stated}."


def _zone(name: str | None) -> ZoneInfo | None:
    """The named zone, or None where none is named or this server's database has lost it since."""
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError, ValueError, OSError:
        return None


def _offset(local: datetime.datetime) -> str:
    """The offset from UTC of an aware time, as ``+08:00``: minutes kept, for the zones that have them."""
    minutes = round((local.utcoffset() or datetime.timedelta()).total_seconds() / 60)
    sign = "-" if minutes < 0 else "+"
    hours, rest = divmod(abs(minutes), 60)
    return f"{sign}{hours:02d}:{rest:02d}"


class ContextAssembler:
    """Build each turn of one request as an append-only transcript.

    Every request is the previous request plus new material, and the first request of
    a follow-up Run is the previous Run's last one plus new material. The Session fold
    only appends, evidence text is frozen into the Tool result that admitted it, and
    whatever one Run composes rides after the transcript, the date and time it began at
    among it. That shape is what a provider prefix cache can reuse, and the system
    prompt states no clock.

    The former shape re-packed the whole evidence ledger after the growing fold on
    every turn, which put the pack past every matched cache prefix: on this
    deployment one Run was billed at 0% cache hits on all nine turns, and the turns
    that did hit reused only the fold (7.7k-11k of a 76k-106k prompt) while the
    65k-90k pack was charged at the full input rate again. The Run's question block
    then did the same across Runs from the other end: it sat in front of the Session
    fold, so each follow-up Run's first request reused only the system prompt and the
    Tool definitions (0.8k-7.8k of 70k-244k tokens), and it repeated a question the
    fold already held.

    The terminal in-loop assistant text is the answer; citation and source
    finalization remain deterministic outside model generation.
    """

    def __init__(
        self,
        *,
        model_profile: ModelProfile,
        context_policy: ContextPolicy = CONTEXT_POLICY,
        query: str,
        history: PriorTurns,
        query_images: list[dict[str, Any]] | None,
        resource_manifest: tuple[ResourceManifestEntry, ...],
        memory_text: Callable[[], str] = _no_memory,
        contributions: tuple[ContextContribution, ...] = (),
        system_sections: Sequence[str] = (),
        run_notes: bool = False,
        session_notes: Sequence[SessionNoteRecord] = (),
        instructions: str = "",
        references: Sequence[str] = (),
        began: datetime.datetime | None = None,
        timezone: str | None = None,
        on_demand: OnDemandTools = OnDemandTools(),
    ) -> None:
        self._model_profile = model_profile
        self._context_policy = context_policy
        self._input_limit = context_policy.hard_input_limit(model_profile)
        self._history = history
        #: The question as the Run's own User Entry states it.
        self._query = query
        #: Host instructions that hold for every request of this Session, stated with
        #: the system prompt: a Child's role and scratch directory, for one.
        self._instructions = instructions
        manifest = _resource_manifest_context(resource_manifest)
        #: Text and image attachments that belong to this Run's own question (kept out of the
        #: durable Session entry so pixels stay in blob storage, and attached to this Run's user
        #: turn at composition time rather than trailing after tool results).
        self._manifest = manifest
        self._query_images: tuple[dict[str, Any], ...] = tuple(query_images or ())
        #: Non-citable Run-start Profile Memory, folded into this Run's ``<run_context>`` so
        #: query-dependent or updated memories on Run N+1 never invalidate Run N's prefix cache.
        self._memory_text = memory_text
        self._contributions = contributions
        #: What the Run's Modules tell its model about the tools they gave it, in order.
        self._system_sections = tuple(system_sections)
        #: Whether the Run keeps notes, which is when its Session's are put in front of it.
        self._run_notes = run_notes
        #: What the Run's Modules say after the transcript of the tools they gave it: text from
        #: outside the product, such as a Connection server's own instructions.
        self._references = tuple(references)
        #: The tools no request declares; a load in the transcript brings their definitions.
        self._on_demand = on_demand
        self._session_notes = tuple(session_notes)
        #: The instant the Run began, which the Run's own row holds: every request it makes, and
        #: every attempt of it after a takeover or a restart, states the same words, so the clock
        #: never makes one request differ from the one before it. A request composed outside a
        #: Run (the measure acceptance takes of its first) states the moment it is composed at.
        self._clock = _clock_statement(began or _utc_now(), timezone)
        #: Provider-anchored proportional estimator correction; see ``observe_provider_input``.
        self._anchor_ratio: float = 1.0
        self._last_measured_tokens: int | None = None
        #: Whether the last measured request carried pixel blocks. The estimator
        #: charges nothing for them by design, so their tokens would otherwise be
        #: mistaken for the text undercount the anchor exists to correct.
        self._last_measured_had_pixels = False

    def _apply_anchor(self, measured: int) -> int:
        if measured <= 0:
            return 0
        if self._anchor_ratio == 1.0:
            return measured
        return max(1, round(measured * self._anchor_ratio))

    def run_context_block(self) -> str:
        """The immutable ``<run_context>`` text block for this Run's own user turn.

        Persisted alongside the Run's ``UserMessageEntry`` at acceptance so follow-up Runs and
        Goal rounds replay earlier Runs byte-for-byte (preserving cross-Run prefix caching) while
        keeping ``UserMessageEntry.content`` clean for readers and transcripts.
        """
        parts: list[str] = []
        notes = session_notes_message(self._session_notes) if self._run_notes else ""
        if notes:
            parts.append(notes)
        if self._manifest:
            parts.append(self._manifest)
        for item in self._contributions:
            if item.authority in _RUN_TURN_AUTHORITIES:
                for message in item.messages:
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        parts.append(content.strip())
        memory = self._memory_text().strip()
        if memory:
            parts.append(memory)
        parts.append(self._clock)
        return run_context_message("\n\n".join(parts))

    async def control_turn(
        self,
        *,
        evidence: EvidenceLedger,
        working: WorkingContextProjection,
    ) -> ComposedTurn:
        """Compose one request's messages. Tool-schema input is the caller's to add."""
        return await asyncio.to_thread(self._compose_control_turn, evidence, working)

    def repair_messages(self, findings: Sequence[str]) -> list[dict[str, Any]]:
        """The append-only envelope that carries delivery evidence into one request.

        It is not a Session turn: it is never persisted, never rendered as a user message,
        and it leaves the system prompt and every earlier message byte-identical, so the
        provider's prefix cache still covers the transcript. The original question is
        restated because the envelope is the last message the model sees.
        """
        if not findings:
            return []
        evidence = "\n".join(findings)
        return [
            {
                "role": "user",
                "content": (
                    "[internal repair request — not a new user turn]\n"
                    f"The user's request: {self._query}\n\n"
                    "These findings are requirements, not suggestions:\n"
                    f"{evidence}\n\n"
                    "Do the work they name with the tools available: read the declared documents; "
                    "produce the input the verifier checks; run the verifier. Do not substitute "
                    "hand calculations, prose, or a caveat for that work. If the work is "
                    "impossible or the user's request forbids it, say so in user-facing terms. "
                    "Only after that, write the final answer for the user, starting with the "
                    "answer itself. Do not mention this check, the Skill, its gates, its "
                    "validator, or the repair process."
                ),
            }
        ]

    def measure_control_input(
        self,
        *,
        evidence: EvidenceLedger,
        working: WorkingContextProjection,
    ) -> int:
        """Measure the exact control-turn messages without enforcing the limit."""
        return estimate_messages_tokens(self._compose_control_turn(evidence, working).messages)

    def accounted_input_tokens(
        self,
        *,
        evidence: EvidenceLedger,
        working: WorkingContextProjection,
    ) -> int:
        """Measure the request about to be sent, and remember it for the next anchor."""
        return self.accounted_tokens_for(self._compose_control_turn(evidence, working))

    def accounted_tokens_for(self, composed: ComposedTurn) -> int:
        """Record one already-composed turn's measurement as the next provider anchor.

        Only request assembly calls this. The remembered measure is the one the
        provider is about to answer, so only this path may record it: a measurement
        of a request that is never sent (a compaction's accounted-before, for
        instance) would make the next anchor compare a billed count against
        something the provider never saw.
        """
        measured = (
            composed.measured_tokens
            if composed.measured_tokens is not None
            else estimate_messages_tokens(composed.messages)
        )
        self._last_measured_tokens = measured
        self._last_measured_had_pixels = carries_pixels(composed.messages)
        return self._apply_anchor(measured)

    def corrected_input_tokens(
        self,
        *,
        evidence: EvidenceLedger,
        working: WorkingContextProjection,
    ) -> int:
        """Measure with the carried correction, without moving the next anchor."""
        measured = self.measure_control_input(evidence=evidence, working=working)
        return self._apply_anchor(measured)

    def observe_provider_input(
        self,
        prompt_tokens: int | None,
        *,
        tool_schema_tokens: int = 0,
    ) -> None:
        """Anchor the estimator proportionally on the provider's billed input count.

        The character heuristic can both undercount dense transcripts (up to ~46%) and
        overcount code/JSON or provider-compressed turns. Carrying the ratio
        ``billed_text / last_measured`` bounded to ``[0.5, 2.0]`` corrects both directions
        and scales accurately when compaction shrinks the prompt instead of stranding a
        stale additive offset.

        A request that carried pixels is skipped: the estimator charges no tokens
        for image blocks by design, so its gap to the provider would measure the
        provider's image accounting rather than text density. Malformed counters whose
        billed text falls at or below zero are ignored.
        """
        if (
            prompt_tokens is None
            or prompt_tokens <= 0
            or self._last_measured_tokens is None
            or self._last_measured_tokens <= 0
            or self._last_measured_had_pixels
        ):
            return
        billed_text = prompt_tokens - tool_schema_tokens
        if billed_text <= 0:
            return
        ratio = billed_text / self._last_measured_tokens
        self._anchor_ratio = min(_MAX_ANCHOR_RATIO, max(_MIN_ANCHOR_RATIO, ratio))

    def output_allowance(
        self,
        messages: list[dict[str, Any]],
        *,
        additional_input_tokens: int = 0,
        measured_tokens: int | None = None,
    ) -> int | None:
        """Preflight one exact model request and return its provider output cap."""
        if additional_input_tokens < 0:
            raise ValueError("additional_input_tokens cannot be negative")
        base_tokens = (
            measured_tokens if measured_tokens is not None else estimate_messages_tokens(messages)
        )
        input_tokens = self._apply_anchor(base_tokens) + additional_input_tokens
        self._check_input_tokens(input_tokens)
        return self._context_policy.output_allowance(
            self._model_profile,
            input_tokens=input_tokens,
        )

    def _compose_control_turn(
        self,
        evidence: EvidenceLedger,
        working: WorkingContextProjection,
    ) -> ComposedTurn:
        system = agent_control_prompt(self._system_sections)
        contributions = [
            ContextContribution(
                source="answer.system",
                authority="system",
                messages=(
                    {
                        "role": "system",
                        "content": f"{system}\n\n{self._instructions}"
                        if self._instructions
                        else system,
                    },
                ),
            )
        ]
        if self._history.episodic_summary:
            contributions.append(
                ContextContribution(
                    source="conversation.episodic",
                    authority="conversation",
                    messages=(
                        {
                            "role": "user",
                            "content": self._history.episodic_summary,
                        },
                    ),
                )
            )
        if self._history.messages:
            contributions.append(
                ContextContribution(
                    source="conversation.tail",
                    authority="conversation",
                    messages=tuple(self._history.messages),
                )
            )
        if self._references:
            # External text is data from outside the product, so it stays in its own reference
            # message with the system prompt unchanged, before the transcript.
            contributions.append(
                ContextContribution(
                    source="answer.references",
                    authority="reference",
                    messages=({"role": "user", "content": "\n\n".join(self._references)},),
                )
            )
        for item in self._contributions:
            if item.authority not in _RUN_TURN_AUTHORITIES:
                contributions.append(item)
        run_context = self.run_context_block()
        contributions.append(
            ContextContribution(
                source="agent.session",
                authority="working",
                messages=tuple(
                    _attach_run_context(
                        _stating_the_question(working, self._query, run_context=run_context),
                        query=self._query,
                        run_context=run_context,
                        query_images=self._query_images,
                    )
                ),
            )
        )
        visual_blocks = evidence.visual_blocks()
        if visual_blocks:
            contributions.append(
                ContextContribution(
                    source="answer.evidence_images",
                    authority="visual",
                    messages=({"role": "user", "content": visual_blocks},),
                )
            )
        # Authority order is the request order: system -> static reference (skills, external
        # instructions) -> prior conversation -> working transcript (with this Run's own
        # `<run_context>` notes/manifest/memory/clock/images anchored on this Run's user turn,
        # never ahead of prior conversation and never trailing after a `tool_result`) -> optional
        # volatile visual lane (ADR 0015). Every tool-use turn therefore ends cleanly on
        # `role: "tool"` and strictly appends to the previous turn's prefix.
        projected = ContextProjector().project(contributions)
        stable = sum(
            len(item.messages) for item in contributions if item.authority in _STABLE_AUTHORITIES
        )
        messages = place_loaded(list(projected.messages), self._on_demand)
        return ComposedTurn(
            messages=messages,
            stable_prefix=stable,
            measured_tokens=estimate_messages_tokens(messages),
        )

    def _check_input_tokens(self, input_tokens: int) -> None:
        if input_tokens > self._input_limit:
            raise RunInputOverflowError(
                "Answer input exceeds the resolved model input limit: "
                f"{input_tokens} > {self._input_limit} estimated input tokens"
            )


def _stating_the_question(
    working: WorkingContextProjection,
    query: str,
    *,
    run_context: str = "",
) -> list[dict[str, Any]]:
    """Return the transcript with the Run's question in its place, stated once.

    Acceptance records the question as the Run's own User Entry (with its durable
    ``run_context``), so the transcript already states it, before the Tool work it asked for
    and before any steer or follow-up that came later. Where the transcript does not hold it —
    before that Entry exists, as in the acceptance measure, or once a compaction has covered it —
    it is restated where it stood: right after the summary that replaced the covered prefix and
    what the harness put back after it, so a later message still has the last word. A call the
    harness puts back carries no reasoning, which a provider refuses after the last user message.
    """
    transcript = working.messages()
    enriched = f"{query}\n\n{run_context}" if (query and run_context) else (query or run_context)
    if any(
        message.get("role") == "user" and message.get("content") in (query, enriched)
        for message in transcript
    ):
        return transcript
    lead = len(working.opening)
    return [*transcript[:lead], {"role": "user", "content": query}, *transcript[lead:]]


def _attach_run_context(
    transcript: list[dict[str, Any]],
    *,
    query: str,
    run_context: str,
    query_images: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Attach this Run's ``<run_context>`` and any attached images onto this Run's own user turn.

    Anchored on the last ``role == "user"`` entry matching this Run's question (either bare or
    already folded with ``run_context``), so it stays before all of this Run's tool calls and
    before any later steer, and never double-appends ``<run_context>``.
    """
    enriched_text = f"{query}\n\n{run_context}" if query else run_context
    target_idx: int | None = None
    for idx in range(len(transcript) - 1, -1, -1):
        msg = transcript[idx]
        if msg.get("role") == "user" and msg.get("content") in (query, enriched_text):
            target_idx = idx
            break
    if target_idx is None:
        return transcript
    out = list(transcript)
    if query_images:
        content: Any = [{"type": "text", "text": enriched_text}, *query_images]
    else:
        content = enriched_text
    out[target_idx] = {**transcript[target_idx], "content": content}
    return out


def _resource_manifest_context(manifest: tuple[ResourceManifestEntry, ...]) -> str:
    if not manifest:
        return ""
    lines = ["## Registered run-scoped Resources"]
    for entry in manifest:
        filename = safe_source_filename(entry.filename or "resource")
        mime = (entry.declared_mime or "").split(";", 1)[0].lower()
        format_name = conversion_format(filename, entry.declared_mime)
        if is_image_resource(filename=filename, mime_type=entry.declared_mime):
            kind = "image; view"
        elif format_name == "pdf":
            kind = "PDF; read_resource for text or view physical pages"
        elif format_name in {"docx", "pptx", "xlsx"}:
            kind = f"{format_name.upper()}; read extracted text and embedded-image inventory"
        else:
            kind = mime or "resource; type verified on acquisition"
        lines.append(f"- [resource: {entry.resource_id}] {filename} ({kind})")
    lines.append(
        "Use these opaque resource ids with read_resource for text or view for pixels. A "
        "cursor printed by an earlier turn is historical; call read_resource or view on the "
        "resource again for a current one. A resource id printed by an earlier turn may still "
        "resolve here; only if read_resource or view refuses it must that document be "
        "attached again."
    )
    return "\n".join(lines)


__all__ = ["ContextAssembler"]
