# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Immutable context projections, typed compaction summaries, and validity checks.

A projection selects one branch-ancestry suffix and, when needed, summarizes a
contiguous older prefix. Every committed projection is immutable; the session
row points at the active one. Validity checks here are pure: they
classify candidate projections against ``ContextPolicy`` numbers without
calling a provider or opening a store.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

from dlightrag.engine.agent.session.effects import JsonValue, canonical_json
from dlightrag.engine.agent.session.ids import EntryId, ProjectionId
from dlightrag.engine.ai.capacity import ContextPolicy, ModelProfile

PROJECTION_SCHEMA_VERSION = 1

#: Summary fields are continuation memory, never evidence; keep this schema
#: stable because Session payloads and compaction prompts depend on it.
COMPACTION_SUMMARY_FIELDS: tuple[str, ...] = (
    "goal",
    "constraints_preferences",
    "progress",
    "decisions",
    "next_steps",
    "critical_context",
    "paths",
    "durable_handles",
    "run_notes",
)


@dataclass(frozen=True, slots=True)
class CompactionSummary:
    """Typed semantic continuation fields for one committed compaction.

    Sequence coverage is not model-authored: the framework chooses the
    compacted contiguous prefix and stores ``covered_through_sequence`` /
    ``first_retained_sequence`` on the projection.
    """

    goal: str
    constraints_preferences: str = ""
    progress: str = ""
    decisions: str = ""
    next_steps: str = ""
    critical_context: str = ""
    paths: JsonValue | None = None
    durable_handles: JsonValue | None = None
    #: The Run Notes the next turn may read again, by path.
    run_notes: JsonValue | None = None

    def __post_init__(self) -> None:
        if not self.goal.strip():
            raise ValueError("compaction summary goal cannot be empty")

    def canonical_json(self) -> str:
        return canonical_json({name: getattr(self, name) for name in COMPACTION_SUMMARY_FIELDS})

    @classmethod
    def from_canonical_json(cls, summary_json: str) -> CompactionSummary:
        import json

        try:
            payload = json.loads(summary_json)
        except json.JSONDecodeError as exc:
            raise ValueError("compaction summary is not canonical JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("compaction summary must be a JSON object")
        # Decoded exactly as ``canonical_json`` encodes it: a summary missing a field is
        # refused, never read with defaults standing in.
        if set(payload) != set(COMPACTION_SUMMARY_FIELDS):
            raise ValueError(
                f"compaction summary fields {sorted(payload)} are not "
                f"{sorted(COMPACTION_SUMMARY_FIELDS)}"
            )
        return cls(**payload)


def render_compaction_summary(summary_json: str | None, *, re_readable_handles: bool = True) -> str:
    """Render one compaction summary deterministically for a model prompt.

    A missing summary renders an explicit empty-continuation note so the fold
    never silently drops a compaction position. ``re_readable_handles`` states
    whether the receiving Run owns the tools the handle lines name: a Run without
    them sees the summary's content but not calls it cannot make. The stored
    summary is never changed by this: it records what the Run that wrote it could
    re-read, and rendering is a projection of that record.
    """
    if summary_json is None:
        return "No prior context summary."
    summary = CompactionSummary.from_canonical_json(summary_json)
    sections: list[str] = []
    for name in ("goal", "constraints_preferences", "progress", "decisions"):
        value = getattr(summary, name)
        if value:
            sections.append(f"{name.replace('_', ' ')}: {value}")
    # The framework's re-readable identities come before the plan: a step that needs a
    # value this summary does not state should have the call that reads it in hand while
    # it is still choosing what to do next, not after the plan is written.
    notes = summary.run_notes if re_readable_handles else None
    if isinstance(notes, list):
        rendered = "\n".join(
            f"  - {note}" for note in notes if isinstance(note, str) and note.strip()
        )
        if rendered:
            sections.append(f"Session notes (re-readable, not evidence):\n{rendered}")
    handles = summary.durable_handles if re_readable_handles else None
    if isinstance(handles, list):
        rendered = "\n".join(
            f"  - {handle}" for handle in handles if isinstance(handle, str) and handle.strip()
        )
        if rendered:
            sections.append(f"durable handles (re-readable, not evidence):\n{rendered}")
    next_steps = summary.next_steps
    if next_steps:
        sections.append(f"next steps: {next_steps}")
    critical = summary.critical_context
    if critical:
        sections.append(f"critical context: {critical}")
    if summary.paths is not None:
        sections.append(f"paths: {canonical_json(summary.paths)}")
    return "Prior context summary:\n" + "\n".join(f"- {section}" for section in sections)


@dataclass(frozen=True, slots=True)
class ContextProjection:
    """One immutable projection over an ancestry suffix plus an optional summary."""

    projection_id: ProjectionId
    first_retained_sequence: int
    covered_through_sequence: int
    summary: str | None
    covered_through_entry_id: EntryId | None = None
    first_retained_entry_id: EntryId | None = None
    source_digest: str = ""
    #: Older retained ToolResult entries replaced by compact stubs in Tier-1 micro-compaction.
    elided_entry_ids: tuple[EntryId, ...] = ()
    schema_version: int = PROJECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PROJECTION_SCHEMA_VERSION:
            raise ValueError("projection schema version is not current")
        if self.first_retained_sequence < 1:
            raise ValueError("projection retained start must be positive")
        if self.covered_through_sequence < 0:
            raise ValueError("projection covered-through sequence cannot be negative")
        if self.first_retained_sequence <= self.covered_through_sequence:
            raise ValueError("projection retained start must follow the covered prefix")
        if self.covered_through_sequence == 0 and self.summary is not None:
            raise ValueError("initial projection cannot carry a summary")
        if self.covered_through_sequence > 0 and not self.summary:
            raise ValueError("compacted projection requires a non-empty summary")
        if self.covered_through_sequence > 0:
            if self.covered_through_entry_id is None or not self.source_digest:
                raise ValueError(
                    "compacted projection requires branch Entry identity and source digest"
                )
            if len(self.source_digest) != 64:
                raise ValueError("projection source digest must be SHA-256")


class AgentInputOverflowError(ValueError):
    """The smallest valid context cannot fit the pinned profile's hard limit."""

    def __init__(
        self,
        *,
        input_tokens: int,
        input_limit_tokens: int,
        fixed_input_tokens: int,
    ) -> None:
        self.input_tokens = input_tokens
        self.input_limit_tokens = input_limit_tokens
        self.fixed_input_tokens = fixed_input_tokens
        super().__init__(
            "agent_input_overflow: "
            f"{input_tokens} estimated input tokens exceed the hard limit of "
            f"{input_limit_tokens} after a minimum fixed input of {fixed_input_tokens}"
        )


def require_compactable(
    profile: ModelProfile,
    *,
    input_tokens: int,
    fixed_input_tokens: int,
    context_policy: ContextPolicy | None = None,
) -> None:
    """Raise before any provider call when even the minimal context overflows.

    The caller passes the mandatory fixed input (system prompt, question,
    tool schemas, smallest valid summary) plus the measured active input. A
    request above the hard limit fails as ``agent_input_overflow`` instead of
    looping on compaction.
    """
    if input_tokens < 0 or fixed_input_tokens < 0:
        raise ValueError("token estimates cannot be negative")
    policy = context_policy or ContextPolicy()
    hard_limit = policy.hard_input_limit(profile)
    if fixed_input_tokens > hard_limit:
        raise AgentInputOverflowError(
            input_tokens=fixed_input_tokens,
            input_limit_tokens=hard_limit,
            fixed_input_tokens=fixed_input_tokens,
        )
    if input_tokens > hard_limit:
        raise AgentInputOverflowError(
            input_tokens=input_tokens,
            input_limit_tokens=hard_limit,
            fixed_input_tokens=fixed_input_tokens,
        )


def should_compact(
    profile: ModelProfile,
    *,
    input_tokens: int,
    context_policy: ContextPolicy | None = None,
) -> bool:
    """Return whether the active input crossed the proactive compaction trigger."""
    policy = context_policy or ContextPolicy()
    return input_tokens > policy.compaction_trigger(profile)


def projection_source_digest(entry_ids: Sequence[EntryId]) -> str:
    """Hash one exact branch prefix; Session-global sequence is not coverage."""
    return sha256("\n".join(entry_id.value for entry_id in entry_ids).encode()).hexdigest()


def projection_strictly_reduces(
    previous: ContextProjection | None,
    candidate: ContextProjection,
    *,
    accounted_input_before: int,
    accounted_input_after: int,
) -> bool:
    """Return whether a candidate strictly reduces accounted input.

    The initial projection is always a valid first step. Later projections must
    either cover strictly more of the prefix (Tier-2 summarization) or strictly
    expand the elided ToolResult set at the same boundary (Tier-1 micro-compaction),
    and always shrink the accounted input.
    """
    if previous is None:
        return True
    advanced_coverage = candidate.covered_through_sequence > previous.covered_through_sequence
    expanded_elisions = (
        candidate.covered_through_sequence == previous.covered_through_sequence
        and len(candidate.elided_entry_ids) > len(previous.elided_entry_ids)
        and set(previous.elided_entry_ids).issubset(candidate.elided_entry_ids)
    )
    if not (advanced_coverage or expanded_elisions):
        return False
    return accounted_input_after < accounted_input_before


def validate_projection_commit(
    previous: ContextProjection | None,
    candidate: ContextProjection,
    *,
    accounted_input_before: int,
    accounted_input_after: int,
) -> str | None:
    """Return a violation reason, or None when the projection may commit.

    A committed projection must be a strictly reducing, covering step. Any
    failed, empty, non-covering, or non-reducing candidate leaves the prior
    projection authoritative.
    """
    if not projection_strictly_reduces(
        previous,
        candidate,
        accounted_input_before=accounted_input_before,
        accounted_input_after=accounted_input_after,
    ):
        return "projection does not strictly reduce accounted input"
    return None


__all__ = [
    "COMPACTION_SUMMARY_FIELDS",
    "PROJECTION_SCHEMA_VERSION",
    "AgentInputOverflowError",
    "CompactionSummary",
    "ContextProjection",
    "projection_source_digest",
    "projection_strictly_reduces",
    "render_compaction_summary",
    "require_compactable",
    "should_compact",
    "validate_projection_commit",
]
