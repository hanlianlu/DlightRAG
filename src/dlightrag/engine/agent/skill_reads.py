# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which of the documents a Skill says a Run must read did the Session read, from its own records.

A Skill can name a document it must be read with (``required_reads`` in its frontmatter, ADR
0057). Whether the model read it is not something it can be asked: it is a fact about what
``read`` handed back. A Skill's files lie in the workspace under ``skills/<name>/``; ``read`` knows
nothing of Skills and reports the general facts of every file it reads (``path``, ``line_start``,
``line_end``, ``total_lines``, ``sha256``) on the settled result, which the durable ``tool_end``
event keeps. ``load_skill`` reports the other half, the **activation**: the Skill, its tier, the
digest of its SKILL.md and the digest each required document has in the Skill. This module maps the
``skills/<name>/`` prefix of a read path to a Skill and answers one question with the records: for
each Skill a Run loaded, which declared reads were never read to the end.

Two callers have to agree on the answer: the attestation derivation that publishes it beside an
Artifact, and the in-loop delivery ledger that previews it. Both read it from here; a rule that two
modules each implemented would be the copy that drifts.

**The read rule.** A document counts as read iff the ``read`` calls that returned lines of it cover
every line, ``1`` to ``total_lines``, with no gap, and the digest of what they returned is the digest
the Skill's latest activation recorded for it. The count is the Session's: a read in an earlier Run
counts, across compaction, goal rounds and a restart, until a later activation records another
digest for the document (the Skill was upgraded). A copy a command changed has another digest, so
reading it is no read of the Skill's text; a page the runtime cut to the model's residual capacity
(``observed_truncated``) is no read either. The record is the evidence that the text was put in front
of a model of the Session, not proof that the model attended to it: like every record in the
attestation, it removes the silent case -- a Skill that says "read this" and a Session that never
opened it -- and no more. A ``cat`` in a shell is not a ``read`` and is not counted. A Run whose
loads state no activation (it ran before the activation was recorded) is not judged at all.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from dlightrag.engine.agent.skill_withholding import SKILLS_DIRECTORY

#: The Tool whose call carries a Skill's activation. Its subject is the Skill name the call named.
LOAD_SKILL_TOOL = "load_skill"

#: The Tool whose call reads a file, a Skill's document included.
READ_TOOL = "read"

#: The Tool whose call reports what it checked and what a gate attested of it.
ATTACH_ARTIFACT_TOOL = "attach_artifact"

#: The progress facts (``TOOL_PROGRESS_FACT_KEYS`` in ``tools/contracts.py`` is the forwarding
#: allow-list and a test holds the two together). ``attach_artifact`` reports one update for each
#: file of the closure it accepted: the file's resource id, the digest of the bytes it checked,
#: and the Skill whose gate attested those bytes where one did.
FACT_ATTACHED_FILE = "attached_file"
FACT_ATTACHED_DIGEST = "attached_digest"
FACT_SEALED_SKILL = "sealed_skill"
FACT_KEYS = frozenset({FACT_ATTACHED_FILE, FACT_ATTACHED_DIGEST, FACT_SEALED_SKILL})

#: What ``read`` states of a file on its settled result, a key of ``facts`` on the ``tool_end`` event.
FACT_PATH = "path"
FACT_LINE_START = "line_start"
FACT_LINE_END = "line_end"
FACT_TOTAL_LINES = "total_lines"
FACT_SHA256 = "sha256"
READ_FACT_KEYS = frozenset(
    {FACT_PATH, FACT_LINE_START, FACT_LINE_END, FACT_TOTAL_LINES, FACT_SHA256}
)

#: What ``load_skill`` states of an activation on its settled result: the Skill and its tier, the
#: digest of its SKILL.md, the digest of each document it requires read (path to digest), and whether
#: the call put SKILL.md's first page in front of the model. The activation is what a read is judged
#: against, so it is a durable fact beside the read facts.
FACT_SKILL = "skill"
FACT_TIER = "tier"
FACT_SKILL_MD = "skill_md"
FACT_REQUIRED = "required"
FACT_BODY = "body"
ACTIVATION_FACT_KEYS = frozenset({FACT_SKILL, FACT_TIER, FACT_SKILL_MD, FACT_REQUIRED, FACT_BODY})

#: Keys of the durable event itself, not of its ``facts``: the Runtime sets the first on a settlement it
#: cut to the model's residual capacity, the second on every event a Child Session's tool call
#: publishes, which are published under the parent Run's id, and the third on a settlement: the entry
#: of the Session the result was committed as, which a compaction's boundary is compared with.
FACT_OBSERVED_TRUNCATED = "observed_truncated"
FACT_CHILD_SESSION = "child_session_id"
FACT_ENTRY_SEQUENCE = "entry_sequence"
EVENT_FACT_KEYS = frozenset({FACT_OBSERVED_TRUNCATED, FACT_CHILD_SESSION, FACT_ENTRY_SEQUENCE})

_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class RequiredRead:
    """One document, or one of several, that a Skill says a Run must read.

    ``paths`` are Skill-relative and normalized. One path is the entry ``path:`` in the
    frontmatter; several are ``any_of:``, where reading any one of them satisfies the entry --
    "the example nearest the request" is a choice among files, and requiring all of them would
    require reading what the request does not call for. ``when`` is the step or condition the
    Skill gives, in the Skill author's words, shown to a reader beside the path.
    """

    paths: tuple[str, ...]
    when: str


@dataclass(frozen=True, slots=True)
class SkillRead:
    """The lines of one Skill document a ``read`` call put in front of the model.

    ``line_start`` and ``line_end`` are 1-based and inclusive; a call that returned no line has
    ``line_end < line_start``. ``path`` is Skill-relative, and ``sha256`` is the digest of the file
    as it stood when the call read it.
    """

    skill: str
    path: str
    line_start: int
    line_end: int
    total_lines: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Activation:
    """What one ``load_skill`` call recorded of the Skill it activated.

    ``skill_md`` is the digest of the SKILL.md the Skill carried, and ``required`` the digest of each
    required document (Skill-relative path, in path order) in the Skill itself: the text a read is
    compared with, because a file a command changed no longer holds it. ``body`` is whether the call
    handed the model SKILL.md's first page; a load that finds the same SKILL.md already shown to the
    Session hands over the file list alone.
    """

    skill: str
    tier: str
    skill_md: str
    required: tuple[tuple[str, str], ...] = ()
    body: bool = False

    def facts(self) -> dict[str, Any]:
        """The facts ``load_skill`` states on its settled result."""
        return {
            FACT_SKILL: self.skill,
            FACT_TIER: self.tier,
            FACT_SKILL_MD: self.skill_md,
            FACT_REQUIRED: dict(self.required),
            FACT_BODY: self.body,
        }


def activation_from_facts(facts: Mapping[str, Any]) -> Activation | None:
    """The :class:`Activation` the facts of one ``load_skill`` call state, or ``None``.

    ``None`` for a call that stated none (it ran before the activation was recorded, or its facts
    were too large to keep) and for damaged facts: a record that cannot be trusted is no record, and
    what it would have judged is then "cannot be determined".
    """
    skill, tier, markdown = facts.get(FACT_SKILL), facts.get(FACT_TIER), facts.get(FACT_SKILL_MD)
    required, body = facts.get(FACT_REQUIRED), facts.get(FACT_BODY)
    if (
        not isinstance(skill, str)
        or not skill
        or not isinstance(tier, str)
        or not isinstance(markdown, str)
        or _DIGEST.fullmatch(markdown) is None
        or not isinstance(required, Mapping)
        or not isinstance(body, bool)
    ):
        return None
    pairs: list[tuple[str, str]] = []
    required_map = cast(Mapping[Any, Any], required)
    for path, digest in required_map.items():
        if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
            return None
        pairs.append((str(path), digest))
    return Activation(skill, tier, markdown, tuple(sorted(pairs)), body)


@dataclass(frozen=True, slots=True)
class LoadSkillCall:
    """One ``load_skill`` call as the durable events describe it."""

    call_id: str
    skill: str
    outcome: str | None


def fact_values(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The keys one durable event payload carries that this module reads, and nothing else.

    ``sealed_skill`` from a progress event, the two keys of the event itself (the Runtime's cut, a
    Child's session) and the read and activation facts a settlement's ``facts`` map holds. Every
    merge of a Run's events collects these per call, so the rule for what a call read lives in
    :func:`skill_read` and the merges cannot diverge.
    """
    values = {key: value for key, value in payload.items() if key in FACT_KEYS | EVENT_FACT_KEYS}
    reported = payload.get("facts")
    if isinstance(reported, Mapping):
        reported_map = cast(Mapping[Any, Any], reported)
        values |= {
            str(key): value
            for key, value in reported_map.items()
            if key in READ_FACT_KEYS | ACTIVATION_FACT_KEYS
        }
    return values


def _whole_number(value: object) -> int | None:
    """``value`` when it is an integer a line count can be made of, else ``None``.

    A bool is an ``int`` to Python and not to a fact: ``True`` is not a line number.
    """
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def skill_read(facts: Mapping[str, Any]) -> SkillRead | None:
    """The :class:`SkillRead` the facts of one ``read`` call describe, or ``None`` for none.

    ``None`` when the call read no file of a Skill (a path outside ``skills/<name>/``, or the
    directory itself), its page was cut to the model's residual capacity (the model saw a prefix of the
    lines the fact states) or its facts are damaged: a missing or mistyped key, a line range outside
    the file. A fact too damaged to credit is no read.
    """
    if facts.get(FACT_OBSERVED_TRUNCATED):
        return None
    path = facts.get(FACT_PATH)
    start, end = _whole_number(facts.get(FACT_LINE_START)), _whole_number(facts.get(FACT_LINE_END))
    total, digest = _whole_number(facts.get(FACT_TOTAL_LINES)), facts.get(FACT_SHA256)
    if (
        not isinstance(path, str)
        or not isinstance(digest, str)
        or _DIGEST.fullmatch(digest) is None
        or start is None
        or end is None
        or total is None
        or not 1 <= start <= total + 1
        or not start - 1 <= end <= total
    ):
        return None
    prefix, _, within = path.partition("/")
    skill, _, relative = within.partition("/")
    if prefix != SKILLS_DIRECTORY or not skill or not all(relative.split("/")):
        return None
    return SkillRead(skill, relative, start, end, total, digest)


@dataclass(frozen=True, slots=True)
class MergedToolCall:
    """One Tool call merged from a Run's durable ``(event_type, payload)`` stream, in call order.

    ``subject`` is the call's ``object_label`` (e.g. Skill name for ``load_skill``, bounded
    command line for ``bash``), ``outcome`` is the ``tool_end`` outcome, and ``facts`` holds
    the merged read/activation/event fact keys, first event winning per key.
    """

    call_id: str
    tool_name: str
    subject: str | None
    outcome: str | None
    facts: Mapping[str, Any]


def merge_tool_events(
    events: Iterable[tuple[str, Mapping[str, Any]]],
) -> tuple[MergedToolCall, ...]:
    """Merge a Run's durable Tool events into one :class:`MergedToolCall` per call, in call order.

    Single canonical event-merge loop shared by in-loop Skill restoration (``skill_reads.py``,
    ``skill_delivery.py``) and post-hoc Artifact provenance (``application/provenance.py``).
    A call missing an event keeps what the events it has say; first event carrying a key wins so
    a call re-dispatched by recovery reports each fact once.
    """
    order: dict[str, int] = {}
    tools: dict[str, str] = {}
    subjects: dict[str, str] = {}
    outcomes: dict[str, str] = {}
    facts: dict[str, dict[str, Any]] = {}
    for event_type, payload in events:
        call_id = str(payload.get("call_id") or "")
        if not call_id:
            continue
        order.setdefault(call_id, len(order))
        if name := str(payload.get("tool_name") or ""):
            tools.setdefault(call_id, name)
        if label := str(payload.get("object_label") or ""):
            subjects.setdefault(call_id, label)
        if event_type == "tool_end" and (outcome := str(payload.get("outcome") or "")):
            outcomes[call_id] = outcome
        for key, value in fact_values(payload).items():
            facts.setdefault(call_id, {}).setdefault(key, value)
    return tuple(
        MergedToolCall(
            call_id=call_id,
            tool_name=tools.get(call_id, ""),
            subject=subjects.get(call_id),
            outcome=outcomes.get(call_id),
            facts=facts.get(call_id, {}),
        )
        for call_id in sorted(order, key=lambda value: order[value])
    )


def skill_loads_from_events(
    events: Iterable[tuple[str, Mapping[str, Any]]],
) -> tuple[LoadSkillCall, ...]:
    """The Run's ``load_skill`` calls, one record each, in call order."""
    return tuple(
        LoadSkillCall(call_id=call.call_id, skill=call.subject or "", outcome=call.outcome)
        for call in merge_tool_events(events)
        if call.tool_name == LOAD_SKILL_TOOL
    )


@dataclass(frozen=True, slots=True)
class AttachedFile:
    """One file an ``attach_artifact`` call accepted, as the Run's events record it."""

    resource_id: str
    digest: str
    sealed_skill: str = ""


def attached_files_from_events(
    events: Iterable[tuple[str, Mapping[str, Any]]],
) -> tuple[AttachedFile, ...]:
    """The files the Run's successful attach calls accepted, in the order they were checked.

    A file checked twice is listed twice, the later check last. A failed call is skipped the way
    a failed ``load_skill`` is, by the ``tool_end`` outcome.
    """
    recorded = tuple(events)
    failed = {
        payload.get("call_id")
        for event_type, payload in recorded
        if event_type == "tool_end" and payload.get("outcome") == "failed"
    }
    files: list[AttachedFile] = []
    for _, payload in recorded:
        if payload.get("tool_name") != ATTACH_ARTIFACT_TOOL or payload.get("call_id") in failed:
            continue
        resource_id = payload.get(FACT_ATTACHED_FILE)
        digest = payload.get(FACT_ATTACHED_DIGEST)
        if isinstance(resource_id, str) and isinstance(digest, str):
            skill = payload.get(FACT_SEALED_SKILL)
            files.append(AttachedFile(resource_id, digest, str(skill or "")))
    return tuple(files)


def documents_read_to_end(
    reads: Iterable[SkillRead], activations: Iterable[Activation]
) -> frozenset[tuple[str, str]]:
    """The ``(skill, path)`` of every required document the recorded reads cover, first line to last.

    A read counts toward a document only when its digest is the one the Skill's activation recorded
    for it: two digests are two versions of the file, the Skill's own and a copy a command changed,
    and only the first is the text the Skill asked to be read. ``activations`` are the latest of each
    Skill. A group covers its document when its line ranges, taken by start, run from line 1 to
    ``total_lines`` with no gap; overlap is harmless, because a model that re-reads a page has still
    read it. A document of no lines is read by any read of it.
    """
    expected = {
        (activation.skill, path): digest
        for activation in activations
        for path, digest in activation.required
    }
    spans: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    for read in reads:
        if expected.get((read.skill, read.path)) == read.sha256:
            spans.setdefault((read.skill, read.path, read.total_lines), []).append(
                (read.line_start, read.line_end)
            )
    covered: set[tuple[str, str]] = set()
    for (skill, path, total), ranges in spans.items():
        next_line = 1
        for start, end in sorted(ranges):
            if start > next_line:
                break
            next_line = max(next_line, end + 1)
        if next_line > total:
            covered.add((skill, path))
    return frozenset(covered)


class SkillRecord:
    """What a Session's records say of the Skills it activated and the documents it read.

    One record is built from the Session's durable tool events (an earlier Run's, then the current
    Run's), and the in-loop ledger keeps adding the calls as they settle, through the same
    :meth:`record_call`: the Run's live preview and the reader's derived record read the same rule.

    A Child Session's reads count as the Session's, because its events are published under the
    parent Run's id and the Run's ledger is shared with it; what a Child was shown is not what the
    Session's own model was shown, so :attr:`shown` is the Session's own model's alone.
    """

    def __init__(self) -> None:
        self._activations: dict[str, Activation] = {}
        self._reads: list[SkillRead] = []
        self.shown: set[tuple[str, str]] = set()
        """The ``(skill, SKILL.md digest)`` of every page of a SKILL.md the Session's own model was
        handed, so a later load of the same text lists the files and does not repeat it."""
        self._shown_at: dict[tuple[str, str], int] = {}

    def record_call(
        self,
        tool_name: str,
        facts: Mapping[str, Any],
        *,
        failed: bool = False,
        child: bool = False,
    ) -> None:
        """One settled call's facts: an activation or the lines of a document read.

        ``facts`` are the keys :func:`fact_values` collects, so the in-loop result's own facts and a
        durable event's merge go through the same rule. A failed call handed over nothing, and a
        ``child`` call (a Child Session's) is the Session's read but not what its own model was shown.
        """
        if failed:
            return
        if tool_name == READ_TOOL:
            if (read := skill_read(facts)) is not None:
                self.add_read(read)
        elif tool_name == LOAD_SKILL_TOOL and (activation := activation_from_facts(facts)):
            self.activate(
                activation,
                child=child,
                cut=bool(facts.get(FACT_OBSERVED_TRUNCATED)),
                at=_whole_number(facts.get(FACT_ENTRY_SEQUENCE)),
            )

    def activate(
        self,
        activation: Activation,
        *,
        child: bool = False,
        cut: bool = False,
        at: int | None = None,
    ) -> None:
        """A Skill was activated: from now on its documents are judged against this activation.

        ``cut`` is a settlement the Runtime cut to the model's residual capacity, whose SKILL.md page
        the model saw only a prefix of, and ``child`` an activation in a Child Session; neither is the
        Session's own model having been handed the text. ``at`` is the entry of the Session the
        result was committed as, where the record states it: a durable event does, and a result that
        has only just settled does not yet.
        """
        self._activations.pop(activation.skill, None)
        self._activations[activation.skill] = activation
        if activation.body and not cut and not child:
            key = (activation.skill, activation.skill_md)
            self.shown.add(key)
            if at is None:
                self._shown_at.pop(key, None)
            else:
                self._shown_at[key] = at

    def add_read(self, read: SkillRead) -> None:
        """Lines of a Skill's document that a ``read`` put in front of the model."""
        self._reads.append(read)

    def void_shown(self, *, retained_from: int | None = None) -> None:
        """Forget the SKILL.md pages the model was handed that a compaction summarized away.

        A compaction replaces the turns before its boundary with a summary, so a body given there is
        no longer in front of the model, and a load that finds it "already shown" would send the
        model to read a file it can no longer recall. ``retained_from`` is the first entry of the
        Session the model still holds verbatim: a body handed in an entry from there on is in front
        of it, and one handed before it, or at an entry the record does not state, is not. Without
        it every page is forgotten, as when a compaction has just been committed and the entries
        its boundary kept are not at hand. The activations and the reads stay: a required read counts
        in the Session, and the file is read from the workspace, not from the context.
        """
        for key in tuple(self.shown):
            at = self._shown_at.get(key)
            if retained_from is None or at is None or at < retained_from:
                self.shown.discard(key)
                self._shown_at.pop(key, None)

    def record_run(self, events: Iterable[tuple[str, Mapping[str, Any]]]) -> None:
        """One Run's durable ``(event_type, payload)`` pairs, in the order they were written."""
        for call in merge_tool_events(events):
            if call.tool_name in (LOAD_SKILL_TOOL, READ_TOOL):
                self.record_call(
                    call.tool_name,
                    call.facts,
                    failed=call.outcome == "failed",
                    child=bool(call.facts.get(FACT_CHILD_SESSION)),
                )

    def copy(self) -> SkillRecord:
        record = SkillRecord()
        record._activations = dict(self._activations)
        record._reads = list(self._reads)
        record.shown = set(self.shown)
        record._shown_at = dict(self._shown_at)
        return record

    def activation(self, skill: str) -> Activation | None:
        """The latest activation of ``skill``, or ``None`` when the records hold none."""
        return self._activations.get(skill)

    def activations(self) -> Iterator[Activation]:
        return iter(self._activations.values())

    def read_to_end(self) -> frozenset[tuple[str, str]]:
        """The required documents read to their last line at the digest the Skill is activated with."""
        return documents_read_to_end(self._reads, self._activations.values())


def missing_required_reads(
    declared: Mapping[str, Sequence[RequiredRead]],
    loaded: Sequence[str],
    read: frozenset[tuple[str, str]],
) -> tuple[tuple[str, RequiredRead], ...]:
    """Every ``(skill, entry)`` a loaded Skill declares and the Session did not read to the end.

    ``declared`` maps a Skill to its entries, ``loaded`` is the Skills the Run loaded in the order
    it loaded them, and ``read`` is :func:`documents_read_to_end`. An entry is satisfied when any
    one of its paths was read. A Skill that is loaded and not in ``declared`` declares nothing.
    """
    return tuple(
        (skill, entry)
        for skill in dict.fromkeys(loaded)
        for entry in declared.get(skill, ())
        if not any((skill, path) in read for path in entry.paths)
    )


__all__ = [
    "ACTIVATION_FACT_KEYS",
    "ATTACH_ARTIFACT_TOOL",
    "EVENT_FACT_KEYS",
    "FACT_BODY",
    "FACT_CHILD_SESSION",
    "FACT_ENTRY_SEQUENCE",
    "FACT_ATTACHED_DIGEST",
    "FACT_ATTACHED_FILE",
    "FACT_KEYS",
    "FACT_LINE_END",
    "FACT_LINE_START",
    "FACT_OBSERVED_TRUNCATED",
    "FACT_PATH",
    "FACT_REQUIRED",
    "FACT_SEALED_SKILL",
    "FACT_SHA256",
    "FACT_SKILL",
    "FACT_SKILL_MD",
    "FACT_TIER",
    "FACT_TOTAL_LINES",
    "LOAD_SKILL_TOOL",
    "READ_FACT_KEYS",
    "READ_TOOL",
    "Activation",
    "AttachedFile",
    "LoadSkillCall",
    "MergedToolCall",
    "RequiredRead",
    "SkillRead",
    "SkillRecord",
    "activation_from_facts",
    "documents_read_to_end",
    "fact_values",
    "merge_tool_events",
    "missing_required_reads",
    "attached_files_from_events",
    "skill_loads_from_events",
    "skill_read",
]
