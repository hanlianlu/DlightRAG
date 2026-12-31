# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Run compaction: summarize and validate one projection.

The coordinator performs a tools-disabled call on the pinned query model, parses the typed
summary, preserves whole-exchange boundaries, and returns an uncommitted
projection. The caller that owns the Session lane remains responsible for the
atomic ``CompactionEntry`` and projection-register commit.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from dlightrag.engine.agent.run.compaction_prompt import (
    COMPACTION_SYSTEM_PROMPT,
    compaction_user_prompt,
)
from dlightrag.engine.agent.run.continuation_handles import MAX_NAMED_SESSION_NOTES
from dlightrag.engine.agent.session.entries import (
    CompactionEntry,
    SessionEntry,
    ToolResultMessageEntry,
)
from dlightrag.engine.agent.session.fold import (
    compaction_starts,
    fold_entries,
    project_session_messages,
    select_compaction_boundary,
    superseded_questions,
)
from dlightrag.engine.agent.session.ids import EntryId, ProjectionId
from dlightrag.engine.agent.session.projection import (
    CompactionSummary,
    ContextProjection,
    projection_source_digest,
    render_compaction_summary,
    validate_projection_commit,
)
from dlightrag.engine.agent.session.provenance import PendingCall, prompt_digests
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.agent.tool_content import ToolTextPart
from dlightrag.engine.ai.capacity import ContextPolicy, ModelProfile
from dlightrag.engine.ai.reasoning import cheapest_supported_reasoning
from dlightrag.engine.ai.tokens import estimate_messages_tokens, estimate_tokens

StreamModel = Callable[..., AsyncIterator[str]]

_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*\n(.*)\n```\s*$", re.DOTALL)
#: Fixed envelope margin over the rendered prompt texts for one summarizer call.
_SUMMARIZER_ENVELOPE_MARGIN = 16
#: Minimum equivalent character payload for a pre-tail ToolResult to be eligible for Tier-1 elision.
MICRO_COMPACT_MIN_CHARS = 1_200
#: Minimum count of older large ToolResults required to amortize a Tier-1 prefix-cache break.
MICRO_COMPACT_MIN_CANDIDATES = 2
#: Equivalent char weight assigned to each attached resource/image part in Tier-1 eligibility.
_MICRO_COMPACT_ATTACHMENT_CHARS = 4_000
#: Minimum fraction of retained tokens Tier-1 micro-compaction must free to justify a prefix break.
_MICRO_COMPACT_MIN_FRACTION = 0.15

_KNOWN_HEADINGS = {
    "goal": "goal",
    "constraints & preferences": "constraints_preferences",
    "constraints": "constraints_preferences",
    "constraints_preferences": "constraints_preferences",
    "progress": "progress",
    "key decisions": "decisions",
    "decisions": "decisions",
    "next steps": "next_steps",
    "critical context": "critical_context",
}


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """What one committed compaction covered, for the operator trace.

    ``call`` is the summarizer call that wrote the summary, which the entry that commits the
    projection records (ADR 0039). It is the call of this attempt alone: an earlier attempt that
    failed left no projection and no record.
    """

    covered_through_sequence: int
    first_retained_sequence: int
    accounted_before: int
    accounted_after: int
    summary_chars: int
    hierarchical: bool
    tail_target_tokens: int
    call: PendingCall | None = None
    micro: bool = False
    elided_count: int = 0


class _CompactionAttemptFailed(Exception):
    """One compaction attempt produced no committable projection."""


class CompactionUnavailable(Exception):
    """No compaction can advance the projection, whatever tail is asked for.

    The projection's uncovered prefix is one unit (a question, or an exchange) and the
    Run's newest unit is always retained, so a summary would have nothing to state.
    Retrying with a smaller tail cannot help, so this is reported separately from an
    attempt that failed, and the Run proceeds with the projection it already has.
    """


class RetainedTailHoldsEverything(Exception):
    """This attempt's tail keeps the whole history, though a shorter one would cover some.

    The history is over the trigger, and the tail the policy retains is larger than all of it
    (a window small enough that the trigger is below the tail). No summary is asked for: it
    would cover nothing. The kernel asks again with a shorter tail, and when the last one
    still keeps everything the Run goes on as it is, as for a history that cannot shrink.
    """


def parse_compaction_summary(markdown: str) -> CompactionSummary:
    """Parse the summarizer's markdown output into the typed summary.

    ``## `` headings map onto the typed fields; a ``Progress`` section keeps
    its Done/In Progress/Blocked sub-headings verbatim. Unknown headings and
    text before the first heading merge into ``critical_context`` so nothing
    the model wrote is silently dropped. A missing or empty ``Goal`` is a
    failed attempt.
    """
    text = markdown.strip()
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    matches = list(_HEADING_RE.finditer(text))
    sections: list[tuple[str, str]] = []
    if matches:
        if matches[0].start() > 0:
            sections.append(("preamble", text[: matches[0].start()].strip()))
        for position, match in enumerate(matches):
            title = match.group(1).strip()
            body_start = match.end()
            body_end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
            sections.append((title, text[body_start:body_end].strip()))
    else:
        sections.append(("preamble", text))
    values: dict[str, str] = {}
    unknown_blocks: list[str] = []
    for title, body in sections:
        field = _KNOWN_HEADINGS.get(title.lower())
        if field is None:
            if title != "preamble":
                unknown_blocks.append(f"## {title}\n{body}".rstrip())
            elif body:
                unknown_blocks.append(body)
            continue
        if body:
            values[field] = (f"{values[field]}\n{body}" if values.get(field) else body).strip()
    if unknown_blocks:
        existing = values.get("critical_context", "")
        values["critical_context"] = "\n\n".join(
            part for part in (*([existing] if existing else []), *unknown_blocks) if part
        )
    goal = values.get("goal", "").strip()
    if not goal:
        raise ValueError("compaction summary has no goal")
    return CompactionSummary(
        goal=goal,
        constraints_preferences=values.get("constraints_preferences", ""),
        progress=values.get("progress", ""),
        decisions=values.get("decisions", ""),
        next_steps=values.get("next_steps", ""),
        critical_context=values.get("critical_context", ""),
    )


def _transcript(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render folded model messages as one role-tagged transcript text."""
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        content = message.get("content")
        if isinstance(content, list):
            blocks = cast(list[Any], content)
            text = "\n".join(
                str(cast(dict[str, Any], block).get("text", ""))
                for block in blocks
                if isinstance(block, dict) and cast(dict[str, Any], block).get("text")
            )
        elif isinstance(content, str):
            text = content
        else:
            text = ""
        call_lines: list[str] = []
        for call in message.get("tool_calls") or ():
            if isinstance(call, Mapping):
                func = cast(Mapping[str, Any], call).get("function")
                func_map: Mapping[str, Any] = (
                    cast(Mapping[str, Any], func) if isinstance(func, Mapping) else {}
                )
                name: Any = func_map.get("name")
                arguments: Any = func_map.get("arguments")
            else:
                name = ""
                arguments = ""
            call_lines.append(f"call {name}({arguments})".rstrip())
        entry = text
        if call_lines:
            entry = f"{entry}\n" + "\n".join(call_lines) if entry else "\n".join(call_lines)
        lines.append(f"[{role}]\n{entry}".rstrip())
    return "\n\n".join(lines)


def _durable_handles(handles: Sequence[str]) -> list[str] | None:
    """Bound the re-readable handles one compaction keeps for the model.

    The list arrives composed and ordered by the caller: the run's Evidence
    ledger supplies its citation identities, and its committed spill rows supply
    the outputs whose bytes outlive the covered prefix. Neither source is
    inferred from message text. The former source was the covered entries' Tool
    Arguments, and that inference was withdrawn with the temporary Arguments
    themselves — correctly, because a replayed or deleted argument is not
    evidence. A compacted transcript otherwise loses every passage it had shown,
    and the handles are what let the next turn read a source again by identity.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for handle in handles:
        text = handle.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered[:_MAX_DURABLE_HANDLES] or None


#: One summary's handle list is continuation memory; this bounds its prose.
_MAX_DURABLE_HANDLES = 40


def _run_notes(notes: Sequence[str]) -> list[str] | None:
    """Return the Run Note lines one summary keeps for the model.

    A note is a file the Run owns, so unlike a handle this is a locator and its
    content is whatever the file holds now. Nothing is inferred from the covered
    entries: the caller reads the Workspace Inventory, which is the framework's own
    observation of what the Run wrote. The cap is applied here as well as where the
    lines are composed, so no caller can spend the summary's budget on notes.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for note in notes:
        text = note.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered[:MAX_NAMED_SESSION_NOTES] or None


class CompactionCoordinator:
    """Prepare one bounded automatic compaction effect for Runtime settlement."""

    def __init__(
        self,
        *,
        model_profile: ModelProfile,
        context_policy: ContextPolicy,
        stream_model: StreamModel,
        protected_tools: frozenset[str] = frozenset(),
    ) -> None:
        self._model_profile = model_profile
        self._context_policy = context_policy
        self._stream_model = stream_model
        self._protected_tools = frozenset(protected_tools)

    async def prepare(
        self,
        snapshot: AgentSessionSnapshot,
        *,
        tail_target_tokens: int,
        accounted_before: int,
        durable_handles: Sequence[str] = (),
        run_notes: Sequence[str] = (),
        trace: dict[str, Any],
    ) -> tuple[ContextProjection, CompactionOutcome]:
        """Prepare one projection effect result; Runtime owns its atomic commit."""
        entries = snapshot.graph.ancestry()
        previous = snapshot.active_projection or ContextProjection(
            projection_id=ProjectionId.new(),
            first_retained_sequence=1,
            covered_through_sequence=0,
            summary=None,
        )
        branch_entries = [entry for entry in entries if not isinstance(entry, CompactionEntry)]
        if previous.first_retained_entry_id is None:
            summarizable = [
                entry
                for entry in branch_entries
                if entry.sequence >= previous.first_retained_sequence
            ]
        else:
            retained_index = next(
                (
                    index
                    for index, entry in enumerate(branch_entries)
                    if entry.entry_id == previous.first_retained_entry_id
                ),
                None,
            )
            if retained_index is None:
                raise _CompactionAttemptFailed(
                    "active projection retained Head is not on this branch"
                )
            summarizable = branch_entries[retained_index:]
        if not summarizable:
            raise CompactionUnavailable("nothing left to compact")
        previous_elided = frozenset(previous.elided_entry_ids)
        tail_index = select_compaction_boundary(
            summarizable,
            retained_tail_tokens=tail_target_tokens,
            elided=previous_elided,
        )
        target = summarizable[:tail_index]
        if not target:
            if (
                select_compaction_boundary(
                    summarizable,
                    retained_tail_tokens=0,
                    elided=previous_elided,
                )
                == 0
            ):
                raise CompactionUnavailable("no complete exchanges to summarize")
            raise RetainedTailHoldsEverything("the retained tail keeps the whole history")
        micro = await asyncio.to_thread(
            self._try_micro_compact,
            entries=entries,
            target=target,
            previous=previous,
            accounted_before=accounted_before,
            tail_target_tokens=tail_target_tokens,
        )
        if micro is not None:
            candidate, outcome, trace_entry = micro
            trace.setdefault("compactions", []).append(trace_entry)
            return candidate, outcome
        covered = await asyncio.to_thread(
            self._fit_summary_slice,
            target,
            previous_summary=previous.summary,
            elided=previous_elided,
        )
        if covered is None:
            raise _CompactionAttemptFailed(
                "the covered prefix does not fit the summarizer model window"
            )
        hierarchical = len(covered) < len(target)
        if hierarchical:
            first_retained = target[len(covered)].sequence
        elif tail_index < len(summarizable):
            first_retained = summarizable[tail_index].sequence
        else:
            first_retained = covered[-1].sequence + 1
        covered_through = covered[-1].sequence
        covered_entry_id = covered[-1].entry_id
        first_retained_entry_id = next(
            (entry.entry_id for entry in branch_entries if entry.sequence == first_retained),
            None,
        )
        covered_index = next(
            index
            for index, entry in enumerate(branch_entries)
            if entry.entry_id == covered_entry_id
        )
        source_digest = projection_source_digest(
            [entry.entry_id for entry in branch_entries[: covered_index + 1]]
        )

        summary_text, call = await self._summarize(
            covered, previous_summary=previous.summary, elided=previous_elided
        )
        try:
            parsed = parse_compaction_summary(summary_text)
        except ValueError as exc:
            raise _CompactionAttemptFailed(str(exc)) from exc
        summary = _with_framework_fields(
            parsed,
            paths=None,
            durable_handles=_durable_handles(durable_handles),
            run_notes=_run_notes(run_notes),
        )
        summary_json = summary.canonical_json()

        retained_ids = {
            entry.entry_id for entry in branch_entries if entry.sequence >= first_retained
        }
        retained_elided = tuple(
            entry_id for entry_id in previous.elided_entry_ids if entry_id in retained_ids
        )
        candidate = ContextProjection(
            projection_id=ProjectionId.new(),
            first_retained_sequence=first_retained,
            covered_through_sequence=covered_through,
            summary=summary_json,
            covered_through_entry_id=covered_entry_id,
            first_retained_entry_id=first_retained_entry_id,
            source_digest=source_digest,
            elided_entry_ids=retained_elided,
        )
        accounted_after = estimate_messages_tokens(project_session_messages(entries, candidate))
        estimated_before = estimate_messages_tokens(project_session_messages(entries, previous))
        violation = validate_projection_commit(
            previous,
            candidate,
            accounted_input_before=estimated_before,
            accounted_input_after=accounted_after,
        )
        if violation is not None:
            raise _CompactionAttemptFailed(violation)

        outcome = CompactionOutcome(
            covered_through_sequence=covered_through,
            first_retained_sequence=first_retained,
            accounted_before=accounted_before,
            accounted_after=accounted_after,
            summary_chars=len(summary_json),
            hierarchical=hierarchical,
            tail_target_tokens=tail_target_tokens,
            call=call,
        )
        trace.setdefault("compactions", []).append(
            {
                "covered_through_sequence": covered_through,
                "first_retained_sequence": first_retained,
                "accounted_before": accounted_before,
                "accounted_after": accounted_after,
                "summary_chars": len(summary_json),
                "durable_handles": len(summary.durable_handles or ()),
                "hierarchical": hierarchical,
                "tail_target_tokens": tail_target_tokens,
            }
        )
        return candidate, outcome

    def _try_micro_compact(
        self,
        *,
        entries: Sequence[SessionEntry],
        target: Sequence[SessionEntry],
        previous: ContextProjection,
        accounted_before: int,
        tail_target_tokens: int,
    ) -> tuple[ContextProjection, CompactionOutcome, dict[str, Any]] | None:
        """Tier-1 zero-LLM compaction: elide older large ToolResult payloads before the tail.

        Only commits when elision frees meaningful headroom and brings an over-trigger prompt back
        below the proactive compaction trigger (preventing an immediate second cache break on the
        next turn). Preserves all assistant reasoning, user turns, recent tail exchanges, and any
        tool declared ``compactable=False`` in the Run's pinned plan.
        """
        previous_elided = frozenset(previous.elided_entry_ids)
        candidates = [
            entry
            for entry in target
            if isinstance(entry, ToolResultMessageEntry)
            and entry.entry_id not in previous_elided
            and entry.result.tool_name not in self._protected_tools
            and _tool_result_payload_chars(entry) >= MICRO_COMPACT_MIN_CHARS
        ]
        if len(candidates) < MICRO_COMPACT_MIN_CANDIDATES:
            return None
        new_elided = (*previous.elided_entry_ids, *(entry.entry_id for entry in candidates))
        candidate = ContextProjection(
            projection_id=ProjectionId.new(),
            first_retained_sequence=previous.first_retained_sequence,
            covered_through_sequence=previous.covered_through_sequence,
            summary=previous.summary,
            covered_through_entry_id=previous.covered_through_entry_id,
            first_retained_entry_id=previous.first_retained_entry_id,
            source_digest=previous.source_digest,
            elided_entry_ids=new_elided,
        )
        estimated_before = estimate_messages_tokens(project_session_messages(entries, previous))
        estimated_after = estimate_messages_tokens(project_session_messages(entries, candidate))
        freed = estimated_before - estimated_after
        trigger = self._context_policy.compaction_trigger(self._model_profile)
        min_freed = min(2_048, max(256, int(trigger * 0.05)))
        if freed < max(min_freed, int(estimated_before * _MICRO_COMPACT_MIN_FRACTION)):
            return None
        headroom = min(16_384, max(min_freed, int(trigger * 0.10)))
        if accounted_before > trigger and accounted_before - freed > max(0, trigger - headroom):
            return None
        if (
            validate_projection_commit(
                previous,
                candidate,
                accounted_input_before=estimated_before,
                accounted_input_after=estimated_after,
            )
            is not None
        ):
            return None
        outcome = CompactionOutcome(
            covered_through_sequence=candidate.covered_through_sequence,
            first_retained_sequence=candidate.first_retained_sequence,
            accounted_before=accounted_before,
            accounted_after=estimated_after,
            summary_chars=len(candidate.summary) if candidate.summary is not None else 0,
            hierarchical=False,
            tail_target_tokens=tail_target_tokens,
            call=None,
            micro=True,
            elided_count=len(candidates),
        )
        trace_entry = {
            "kind": "micro",
            "covered_through_sequence": candidate.covered_through_sequence,
            "first_retained_sequence": candidate.first_retained_sequence,
            "accounted_before": accounted_before,
            "accounted_after": estimated_after,
            "elided_count": len(candidates),
            "freed_tokens": freed,
            "tail_target_tokens": tail_target_tokens,
        }
        return candidate, outcome, trace_entry

    async def _summarize(
        self,
        covered: Sequence[SessionEntry],
        *,
        previous_summary: str | None,
        elided: frozenset[EntryId] = frozenset(),
    ) -> tuple[str, PendingCall]:
        rendered_previous = (
            render_compaction_summary(previous_summary) if previous_summary is not None else None
        )
        messages = [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": compaction_user_prompt(
                    previous_summary=rendered_previous,
                    transcript=_transcript(
                        fold_entries(covered, elided=elided, include_run_context=False)
                    ),
                ),
            },
        ]
        # One single-attempt call at the cheapest supported reasoning level,
        # bounded by the same physical input/output policy as every other call.
        input_tokens = estimate_messages_tokens(messages)
        max_tokens = self._context_policy.output_allowance(
            self._model_profile,
            input_tokens=input_tokens,
        )
        kwargs: dict[str, Any] = {}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        call = PendingCall(prompt=prompt_digests(messages))
        stream = self._stream_model(
            messages=messages,
            model_kwargs=kwargs,
            reasoning=cheapest_supported_reasoning(self._model_profile.reasoning),
            model_profile=self._model_profile,
            call_holder=call.holder,
        )  # type: ignore[call-arg]
        chunks: list[str] = []
        async for chunk in stream:
            chunks.append(chunk)
        return "".join(chunks), call

    def _fit_summary_slice(
        self,
        target: Sequence[SessionEntry],
        *,
        previous_summary: str | None,
        elided: frozenset[EntryId] = frozenset(),
    ) -> tuple[SessionEntry, ...] | None:
        """Return the oldest whole-unit prefix that fits the summarizer window.

        A unit is what ``compaction_starts`` cuts at: a turn's question or a tool exchange.
        Entries before the first unit (pinned history) are one leading slice unit of
        their own; they are compactable like any other old unit. None when even the
        first unit does not fit: the caller counts a failed attempt instead of silently
        truncating.
        """
        fixed = (
            estimate_tokens(COMPACTION_SYSTEM_PROMPT)
            + estimate_tokens(
                compaction_user_prompt(
                    previous_summary=(
                        render_compaction_summary(previous_summary)
                        if previous_summary is not None
                        else None
                    ),
                    transcript="",
                )
            )
            + _SUMMARIZER_ENVELOPE_MARGIN
        )
        # The summarizer input fits below the proactive trigger for the pinned
        # role, never just below the hard limit (living spec Proactive
        # Compaction).
        budget = self._context_policy.compaction_trigger(self._model_profile)
        starts = compaction_starts(target)
        boundaries: list[tuple[int, int]] = []
        if not starts:
            if not target:
                return ()
            boundaries.append((0, len(target)))
        else:
            if starts[0] > 0:
                boundaries.append((0, starts[0]))
            for position, start in enumerate(starts):
                boundary = starts[position + 1] if position + 1 < len(starts) else len(target)
                boundaries.append((start, boundary))
        superseded = superseded_questions(target)
        end = 0
        accumulated_tokens = 0
        has_rendered = False
        for slice_start, slice_end in boundaries:
            unit_entries = [
                entry for entry in target[slice_start:slice_end] if entry.entry_id not in superseded
            ]
            rendered = (
                _transcript(
                    fold_entries(
                        unit_entries,
                        elided=elided,
                        include_run_context=False,
                    )
                )
                if unit_entries
                else ""
            )
            unit_tokens = estimate_tokens(rendered) if rendered else 0
            separator_tokens = 1 if (has_rendered and rendered) else 0
            if accumulated_tokens + separator_tokens + unit_tokens + fixed > budget:
                break
            accumulated_tokens += separator_tokens + unit_tokens
            if rendered:
                has_rendered = True
            end = slice_end
        return tuple(target[:end]) if end > 0 else None


def _tool_result_payload_chars(entry: ToolResultMessageEntry) -> int:
    """Equivalent character size of one ToolResult entry for Tier-1 elision eligibility."""
    total = 0
    for part in entry.result.parts:
        if isinstance(part, ToolTextPart):
            total += len(part.text)
        else:
            total += _MICRO_COMPACT_ATTACHMENT_CHARS
    return total


def _with_framework_fields(
    summary: CompactionSummary,
    *,
    paths: list[str] | None,
    durable_handles: list[str] | None,
    run_notes: list[str] | None = None,
) -> CompactionSummary:
    return CompactionSummary(
        goal=summary.goal,
        constraints_preferences=summary.constraints_preferences,
        progress=summary.progress,
        decisions=summary.decisions,
        next_steps=summary.next_steps,
        critical_context=summary.critical_context,
        paths=paths,
        durable_handles=durable_handles,
        run_notes=run_notes,
    )


__all__ = [
    "MICRO_COMPACT_MIN_CANDIDATES",
    "MICRO_COMPACT_MIN_CHARS",
    "CompactionCoordinator",
    "CompactionOutcome",
    "CompactionUnavailable",
    "RetainedTailHoldsEverything",
    "parse_compaction_summary",
]
