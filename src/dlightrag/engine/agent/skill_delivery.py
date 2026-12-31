# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The delivery record a Run can see before it finishes, from what the Run itself recorded.

A Skill declares what must be read and which verifier checks what it delivers (ADR 0057). Until now that record was derived only when a reader asked, after the Run could no longer act
on it. This module keeps a small ledger of the current attempt — the Skill loads, the Session's
record of what each activation recorded and what was read, and the command lines the Run executed —
so the Tool that attaches an Artifact can tell the Agent what the reader's record is about to say,
while the Agent can still correct it.

**Evidence, not a verdict.** The preview states what the attempt recorded: the declared reads it
has not covered, whether the Skill's gate attested its sealed artifact or a command executed the
declared verifier (reading the file is not execution), and whether an HTML page
carries the toolkit's provenance (ADR 0038). It deliberately does not re-derive the reader-facing
status and reason: that derivation stays the one in `application/provenance.py`, judged from
the Run's durable records when the Run settles. A preview that restated the verdict would be a
second implementation of it, and the two would drift.

**It imports nothing of the product but `skill_reads.py`**: the read rule and the verifier-execution
rule are one rule each, imported by the durable derivation (which this module may not reach upward to) and by
the in-loop preview. The rule for whether a document was read is `SkillRecord.read_to_end`, over the
activation each Skill was last given and the lines the Session's `read` calls returned of a file under
`skills/<name>/`.

**What the ledger cannot see.** It is the current attempt's memory, not the Run's durable record. A
Run that was reclaimed and continued, or a Run that follows others in a Session, starts a new ledger
and gets back what the Session's earlier Runs and its own earlier attempts recorded: the Skill loads,
the activations and the reads (`SkillsBundle.restore_loads`, `restore_session`, `restore_run`) and the
sealed artifacts the gate attested then (the `sealed_skill` fact of a successful `attach_artifact`), all
from the durable events, so the label follows the Run and not the attempt. A command that ran before
the continuation left no durable event this ledger can read. That is why the preview says "so far in
this attempt", and why the durable derivation remains the authority. A page the Runtime cut to the
model's residual capacity is voided here as it is in the durable record: both are recorded when the
call settles, with the cut.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    SessionEntry,
    ToolResultMessageEntry,
)
from dlightrag.engine.agent.shell_parse import split_shell_segments, unwrap_command_tokens
from dlightrag.engine.agent.skill_reads import (
    FACT_OBSERVED_TRUNCATED,
    Activation,
    RequiredRead,
    SkillRecord,
    merge_tool_events,
    missing_required_reads,
)
from dlightrag.engine.agent.skill_withholding import SKILLS_DIRECTORY

if TYPE_CHECKING:
    from dlightrag.engine.agent.skills import SealedArtifactDeclaration

#: The tools whose recorded subject is a command line rather than a file. Only these can run a
#: verifier: a ``read`` or ``view`` of the script names it without executing it. The set is declared
#: once here and imported by the durable derivation, because a Tool's name is the only thing a
#: record carries about what it does.
EXECUTION_TOOLS = frozenset({"bash", "shell", "sh", "run", "exec"})

#: Interpreters that may launch a verifier script as a positional argument (after wrapper
#: unwrapping in ``shell_parse.unwrap_command_tokens``): ``python``, ``python3``, ``python3.N``,
#: ``uv``, ``bash``, and ``sh``.
_INTERPRETER = re.compile(r"python(?:3(?:\.\d+)?)?|uv|bash|sh")


def executes_verifier(subject: str | None, verifier: str) -> bool:
    """Whether a command runs the verifier rather than only naming its file.

    The command is cut at ``&&``, ``||``, ``;``, newlines and ``|`` through the shared
    ``shell_parse`` lexer, and only a segment that names the verifier's file counts. It runs
    the verifier when, after unwrapping ``VAR=value`` assignments and transparent launchers
    (``env``, ``uv run``, ``nice``, ``timeout``, ``nohup``, ``time``, ``command``, ``exec``),
    its first word is the verifier itself (``./case_validate.py``) or an interpreter
    (``python3``, ``uv``, ``bash``, ``sh``) that takes the verifier as a script argument, never
    inside a ``-c`` string. The verifier is judged by the command's exit code, so its segment
    counts only when that exit code is the verifier's: it ends the command or is followed by
    ``&&``, never by ``|``, ``;`` or ``||`` (``case_validate.py x | tail``,
    ``case_validate.py x || true``). ``grep x case_validate.py``,
    ``cp scripts/case_validate.py .`` and ``find . -name case_validate.py`` name the file and
    run nothing.
    """
    name = PurePosixPath(verifier).name
    if not subject or not name:
        return False
    segments = split_shell_segments(subject)
    last_index = len(segments) - 1
    for index, segment in enumerate(segments):
        keeps_exit = segment.terminator == "&&" or (
            index == last_index and segment.terminator in ("", "\n")
        )
        if not keeps_exit:
            continue
        tokens = unwrap_command_tokens(segment.text, strict=True)
        if _starts_verifier(tokens, name):
            return True
    return False


def _starts_verifier(tokens: list[str], name: str) -> bool:
    """Whether one unwrapped command's tokens start the verifier file ``name``."""
    if not tokens:
        return False
    first = tokens[0]
    if PurePosixPath(first).name == name:
        return True
    if _INTERPRETER.fullmatch(PurePosixPath(first).name) is None:
        return False
    for word in tokens[1:]:
        if word.startswith("-c") and not word.startswith("--"):
            return False  # everything after -c is a code string, not a script to run
        if PurePosixPath(word).name == name:
            return True
    return False


def commands_by_call_id(entries: Sequence[SessionEntry]) -> dict[str, str]:
    """Extract full untruncated shell commands by ``call_id`` from Session ancestry entries."""
    commands: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, AssistantMessageEntry):
            continue
        for call in entry.tool_calls:
            if call.name in EXECUTION_TOOLS:
                command = call.arguments.get("command")
                if isinstance(command, str) and command:
                    commands.setdefault(call.id, command)
    return commands


def executions_from_entries(
    entries: Sequence[SessionEntry], *, after_sequence: int = 0
) -> tuple[tuple[str, str | None, bool], ...]:
    """Derive settled execution-tool calls directly from Session ancestry entries."""
    commands = commands_by_call_id(entries)
    results: list[tuple[str, str | None, bool]] = []
    for entry in entries:
        if not isinstance(entry, ToolResultMessageEntry):
            continue
        if entry.sequence <= after_sequence:
            continue
        tool_name = entry.result.tool_name
        if tool_name not in EXECUTION_TOOLS:
            continue
        if entry.intent_id is None or entry.result.outcome not in ("succeeded", "failed"):
            continue
        results.append(
            (tool_name, commands.get(entry.result.call_id), entry.result.outcome == "failed")
        )
    return tuple(results)


def label_unsealed(text: str, labels: Sequence[str]) -> str:
    """Prefix the answer with each label it does not already open with; the body is never rewritten.

    The label is the declaring Skill's own text, so a model that already opened the answer with it
    (bold, heading or quote markup aside) is left alone and a second pass over a revised answer adds
    nothing. Only the answer's opening lines count, one per label: the same words further down are
    prose, not the label. An empty answer stays empty, so the empty-answer guard still sees it.
    """
    if not text.strip():
        return text
    opening = [line.lstrip("#*> \t") for line in text.splitlines() if line.strip()][: len(labels)]
    missing = [label for label in labels if not any(line.startswith(label) for line in opening)]
    return "".join(f"**{label}**\n\n" for label in missing) + text


@dataclass(frozen=True, slots=True)
class MissingRead:
    """One declared read the Session has not covered: the Skill, the paths, and when it was due."""

    skill: str
    paths: tuple[str, ...]
    when: str

    def line(self) -> str:
        """The preview's line: paths a model can ``read`` from the workspace root, and what counts."""
        paths = " or ".join(f"{SKILLS_DIRECTORY}/{self.skill}/{path}" for path in self.paths)
        return (
            f"not read: {paths} (declared by {self.skill}: {self.when}); `read` it to its last "
            "line, which is the only reading that counts"
        )


@dataclass(frozen=True, slots=True)
class ChangedFile:
    """A file of an activated Skill whose copy in the workspace is no longer the Skill's own."""

    skill: str
    path: str


@dataclass(frozen=True, slots=True)
class VerifierEvidence:
    """Whether what a Skill delivers was verified, by what this attempt recorded.

    ``passed`` is true where the Skill's gate attested its sealed artifact, or where a command that
    executed the declared verifier did not fail: the verifier passes by its exit code, the one signal
    every verifier states the same way. A command that executed it and
    failed is not attestation, which the reader's record reports as a failure; the preview says the
    same thing in one line rather than staying silent about a run that tried.
    """

    skill: str
    verifier: str
    passed: bool
    failed: bool = False


@dataclass(frozen=True, slots=True)
class PageProvenance:
    """Whether an HTML Artifact carries the toolkit's ``report-source`` block (ADR 0038)."""

    file: str
    toolkit_built: bool


@dataclass(frozen=True, slots=True)
class DeliveryFindings:
    """What the pre-delivery checkpoint tells the model, and what the answer must open with.

    ``lines`` is the human-readable evidence. ``unsealed_labels`` are the declaring Skill's own
    labels for every loaded sealed-artifact Skill the gate has not attested this attempt: the answer
    opens with them whatever the lines say, because the label follows the record, not the prose.
    """

    lines: tuple[str, ...] = ()
    unsealed_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DeliveryPreview:
    """What this attempt recorded: the uncovered reads, the verifier evidence and the page."""

    skills: tuple[str, ...]
    missing_reads: tuple[MissingRead, ...]
    verifiers: tuple[VerifierEvidence, ...]
    page: PageProvenance | None = None
    sealed_skills: tuple[str, ...] = ()
    sealed_attested: tuple[str, ...] = ()
    sealed_refused: tuple[tuple[str, str, str], ...] = ()
    unsealed_labels: tuple[str, ...] = ()
    changed_files: tuple[ChangedFile, ...] = ()

    def lines(self) -> tuple[str, ...]:
        """What a reader's record would report that this attempt can state: attach and warning alike."""
        lines = [missing.line() for missing in self.missing_reads]
        for skill, changed in itertools.groupby(self.changed_files, key=lambda file: file.skill):
            names = ", ".join(f"{SKILLS_DIRECTORY}/{skill}/{file.path}" for file in changed)
            lines.append(
                f"{names} no longer hold(s) the text the {skill} Skill was activated with (a "
                "command changed them); a document you had already read to its last line stays "
                f"read, `load_skill` {skill} puts the Skill's own copy back, and only a read of "
                "that copy counts as a read"
            )
        for verifier in self.verifiers:
            if verifier.passed:
                continue
            if verifier.failed:
                lines.append(
                    f"a command naming {verifier.skill}'s verifier {verifier.verifier} ran and "
                    "failed; that is not attestation"
                )
            else:
                lines.append(
                    f"no command recorded so far shows that {verifier.skill}'s verifier "
                    f"{verifier.verifier} passed; until one does, the deliverable has no verified "
                    "output. Produce what it checks, then run it as the command's last step (no "
                    "pipe, `;` or `||` after it): its exit code is what counts"
                )
        for artifact, skill, reason in self.sealed_refused:
            lines.append(
                f"the {skill} Skill's gate refused {artifact}: {reason}; fix the sealed artifact "
                "and attach it again, or deliver the answer unsealed"
            )
        if self.page is not None and not self.page.toolkit_built:
            lines.append(
                f"this HTML page carries no report-source block, so it was not built by "
                f"html-report: {self.page.file}"
            )
        return tuple(lines)

    def text(self) -> str:
        """The neutral block an attach result carries, or ``""`` when the record is clean so far."""
        lines = self.lines()
        if not lines:
            return ""
        return "\n".join(
            (
                "Delivery record preview (what this attempt and the Session's earlier Runs recorded so far; nothing here is enforced):",
                *lines,
                "The reader's record is derived from the Run's durable events when the Run "
                "settles; this preview withholds nothing and changes no file.",
            )
        )


def _empty_declared() -> dict[
    str, tuple[str | None, SealedArtifactDeclaration | None, tuple[RequiredRead, ...]]
]:
    return {}


@dataclass(slots=True)
class DeliveryLedger:
    """What the current attempt recorded about its Skills, kept for the attach-time preview.

    One ledger belongs to one Run. A Child Session is composed with its parent Run's ledger, so a
    Skill a Child loads or a command it runs is recorded here too: a sealed-artifact Skill loaded only
    inside a Child labels the parent's answer.
    """

    _declared: dict[
        str, tuple[str | None, SealedArtifactDeclaration | None, tuple[RequiredRead, ...]]
    ] = field(default_factory=_empty_declared)
    record: SkillRecord = field(default_factory=SkillRecord)
    _source_access: dict[str, str] = field(default_factory=dict[str, str])
    _executions: list[tuple[str | None, bool]] = field(
        default_factory=list[tuple[str | None, bool]]
    )
    #: The resource ids of the files each Skill's gate attested.
    _sealed_attested: dict[str, set[str]] = field(default_factory=dict[str, set[str]])
    #: The Skills whose attested file the delivery refused, until the gate attests again.
    _sealed_withdrawn: set[str] = field(default_factory=set[str])
    _sealed_refused: dict[str, tuple[str, str]] = field(default_factory=dict[str, tuple[str, str]])
    _attached: list[str] = field(default_factory=list[str])

    def record_load(
        self,
        *,
        skill: str,
        verifier: str | None,
        required_reads: Sequence[RequiredRead],
        sealed_artifact: SealedArtifactDeclaration | None = None,
        source_access: str | None = None,
    ) -> None:
        """One successful Skill load, with the declaration the catalog served.

        ``sealed_artifact`` is the served declaration itself; the ledger keeps it for the label an
        answer without an attested artifact opens with. Its gate is the attach Tool's business, not
        this record's. ``source_access`` is the file the Skill declares the Session's access to
        public sources is recorded in.
        """
        self._declared.setdefault(skill, (verifier, sealed_artifact, tuple(required_reads)))
        self.record_source_access(skill, source_access)

    def record_source_access(self, skill: str, path: str | None) -> None:
        """A Skill the Session has activated, whether in this Run or an earlier one, and the file it
        declares the access record in (none when it declares none).

        Kept apart from the loads of this attempt: an answer's label follows the Run, and the file
        follows the Session.
        """
        if path is not None:
            self._source_access.setdefault(skill, path)

    def source_access_paths(self) -> tuple[str, ...]:
        """The workspace files the Session's activated Skills declare the source access record in."""
        return tuple(dict.fromkeys(self._source_access.values()))

    def record_call(
        self,
        *,
        tool_name: str,
        facts: Mapping[str, Any] | None,
        failed: bool,
        truncated: bool = False,
        child: bool = False,
    ) -> None:
        """One settled call's facts, kept when they state an activation or lines of a Skill's document.

        ``truncated`` is the Runtime's own cut of the settled result to the model's residual
        capacity: the model saw a prefix of the page the facts state, so it is no read and no SKILL.md
        handed over. It is known only when the call settles, which is why the settlement records it,
        and the durable event states the same cut (``observed_truncated``).
        """
        self.record.record_call(
            tool_name,
            {**(facts or {}), FACT_OBSERVED_TRUNCATED: True} if truncated else (facts or {}),
            failed=failed,
            child=child,
        )

    def restore_session(self, runs: Iterable[Iterable[tuple[str, Mapping[str, Any]]]]) -> None:
        """Put what the Session's earlier Runs recorded of activations and reads into the ledger.

        ``runs`` are those Runs' durable events, oldest Run first; the Run's own earlier attempts are
        :meth:`restore_run`'s.
        """
        for events in runs:
            self.record.record_run(events)

    def restore_run(
        self,
        events: Iterable[tuple[str, Mapping[str, Any]]],
        *,
        ancestry: Sequence[SessionEntry] = (),
    ) -> None:
        """Put what the Run's earlier attempts recorded back: activations, reads, and executions.

        Joining the Run's durable tool events with the Session's ``ancestry`` restores the full
        untruncated shell commands executed before a reclaim or deferral, eliminating bash-verifier
        amnesia on resumed attempts.
        """
        recorded = tuple(events)
        self.record.record_run(recorded)
        full_commands = commands_by_call_id(ancestry) if ancestry else {}
        for call in merge_tool_events(recorded):
            if call.tool_name in EXECUTION_TOOLS and call.outcome in ("succeeded", "failed"):
                self.record_execution(
                    tool_name=call.tool_name,
                    command=full_commands.get(call.call_id) or call.subject,
                    failed=call.outcome == "failed",
                )

    def activations(self) -> tuple[Activation, ...]:
        """The latest activation of each Skill this attempt has loaded, in the order first loaded."""
        return tuple(
            activation
            for skill in self._declared
            if (activation := self.record.activation(skill)) is not None
        )

    def record_execution(self, *, tool_name: str, command: str | None, failed: bool) -> None:
        """One executed Tool call, when the Tool is one whose subject can name a verifier."""
        if tool_name in EXECUTION_TOOLS:
            self._executions.append((command, failed))

    def record_sealed_attestation(self, skill: str, resource_id: str) -> None:
        """Record that the Skill's gate attested a sealed artifact this attempt attached.

        The gate ran on the artifact's bytes, which is stronger evidence than the attempt's own load
        and command history: a later turn re-attaching an already sealed file must not have the
        answer labelled unsealed because the sealing command ran in another attempt. A successful
        re-attach after an earlier refusal is exactly that repair: it supersedes the refusal for
        this Skill, or ``complete`` would be refused forever after one bad attempt.
        """
        self._sealed_attested.setdefault(skill, set()).add(resource_id)
        self._sealed_withdrawn.discard(skill)
        for artifact, (refused_skill, _reason) in tuple(self._sealed_refused.items()):
            if refused_skill == skill:
                del self._sealed_refused[artifact]

    def withdraw_attestations(self, refused: Collection[str]) -> tuple[str, ...]:
        """Withdraw the attestation of each Skill whose attested file the delivery refused.

        ``refused`` are resource ids. What is delivered is then not what the gate attested, so the
        answer is labelled as one with no sealed artifact is. Returns the labels of the Skills that
        stand withdrawn, which an answer already proposed has to open with.
        """
        for skill, files in tuple(self._sealed_attested.items()):
            if not files.isdisjoint(refused):
                del self._sealed_attested[skill]
                self._sealed_withdrawn.add(skill)
        return tuple(
            declaration.unsealed_label
            for skill, (_, declaration, _) in self._declared.items()
            if declaration is not None and skill in self._sealed_withdrawn
        )

    def record_sealed_refusal(self, skill: str, artifact: str, reasons: Sequence[str] = ()) -> None:
        """Record that the Skill's gate refused a sealed claim this attempt tried to attach.

        The refusal is evidence the answer's headline must follow: a sealed claim was attempted
        and denied, so an unqualified "sealed" answer would be false even if every other delivery
        finding is clean by the time the final answer is proposed.
        """
        self._sealed_refused[artifact] = (
            skill,
            "; ".join(reason for reason in reasons if reason) or "the gate did not attest it",
        )

    def record_attachment(self, artifact: str) -> None:
        """Record that this attempt attached an Artifact.

        Kept apart from the Skill facts: an Artifact published by a Run that loaded no Skill still
        has a reader record (``unattested``, ``no_skill_loaded``), and the in-loop preview must be
        able to say so before the Answer ends.
        """
        self._attached.append(artifact)

    @property
    def has_attachment(self) -> bool:
        """Whether this attempt attached an Artifact: without one there is no delivery to warn about."""
        return bool(self._attached)

    def no_skill_delivery(self) -> tuple[str, ...]:
        """The line for an Artifact whose Run loaded no Skill, empty when that is not the case.

        ``preview()`` returns ``None`` when nothing was loaded, which used to read as "nothing to
        tell": the attachment was accepted silently and the reader met an ``unattested`` record after
        the Run had already settled. The model can still correct that while the Run is live -- load
        the Skill, run its verifier, attach again -- so the record is said here, at the attach and
        before delivery, not only in the reader's derivation.
        """
        if self._declared or not self._attached:
            return ()
        artifacts = ", ".join(dict.fromkeys(self._attached))
        return (
            f"this Run loaded no Agent Skill, so the reader's record will publish {artifacts} as "
            "unattested; if a Skill governs the deliverable, load it and run its verifier before the "
            "Answer ends, then attach the file again",
        )

    def preview(
        self,
        *,
        page: PageProvenance | None = None,
        changed_files: Sequence[ChangedFile] = (),
    ) -> DeliveryPreview | None:
        """The record this attempt can state so far, or ``None`` when no Skill was loaded.

        The page finding is only carried when a Skill was loaded: without one the page is not a
        Skill delivery, and a hand-written HTML file may be exactly what the user asked for.
        """
        if not self._declared:
            return None
        loaded = tuple(self._declared)
        declared = {skill: reads for skill, (_, _, reads) in self._declared.items()}
        sealed = {
            skill: declaration
            for skill, (_, declaration, _) in self._declared.items()
            if declaration is not None
        }
        covered = self.record.read_to_end()
        missing = tuple(
            MissingRead(skill=skill, paths=entry.paths, when=entry.when)
            for skill, entry in missing_required_reads(declared, loaded, covered)
        )
        verifiers: list[VerifierEvidence] = []
        for skill, (verifier, _, _) in self._declared.items():
            if not verifier:
                continue
            ran = [
                failed
                for command, failed in self._executions
                if executes_verifier(command, verifier)
            ]
            # the gate read the sealed file's own bytes, which says more than how a command ended
            passed = skill in self._sealed_attested or any(not failed for failed in ran)
            verifiers.append(
                VerifierEvidence(
                    skill=skill, verifier=verifier, passed=passed, failed=bool(ran) and not passed
                )
            )
        return DeliveryPreview(
            skills=loaded,
            missing_reads=missing,
            verifiers=tuple(verifiers),
            page=page,
            changed_files=tuple(changed_files),
            sealed_skills=tuple(sealed),
            sealed_attested=tuple(sorted(self._sealed_attested)),
            sealed_refused=tuple(
                (artifact, *claim) for artifact, claim in sorted(self._sealed_refused.items())
            ),
            unsealed_labels=tuple(
                declaration.unsealed_label
                for skill, declaration in sealed.items()
                if skill not in self._sealed_attested
            ),
        )

    def preview_text(
        self,
        *,
        page: PageProvenance | None = None,
        changed_files: Sequence[ChangedFile] = (),
    ) -> str:
        """The block to append to an attach result: the preview's text prefixed, or ``""``."""
        preview = self.preview(page=page, changed_files=changed_files)
        text = "" if preview is None else preview.text()
        return "" if not text else f"\n\n{text}"


__all__ = [
    "EXECUTION_TOOLS",
    "ChangedFile",
    "DeliveryFindings",
    "DeliveryLedger",
    "DeliveryPreview",
    "MissingRead",
    "PageProvenance",
    "VerifierEvidence",
    "commands_by_call_id",
    "executes_verifier",
    "executions_from_entries",
    "label_unsealed",
]
