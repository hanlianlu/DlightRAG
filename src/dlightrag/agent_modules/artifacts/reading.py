# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The reading of a sealed page before it is delivered (ADR 0138).

A Skill that declares ``readers`` beside its sealed artifact has the page delivered with such an
artifact read by a model that had no part in the work: a writer does not see the ratio he put
in the wrong words or the two dates he gave one event. Each reader is one brief of the Skill's, and
they read side by side: what looks for a sum that does not come out does not also weigh an argument.
Each gets its brief and the page's words, as ``read_resource`` would show them, and answers with what
stopped it. A reader for which the Skill names a script is given what that script prints of the sealed
artifact instead. Those answers stop the attach that asked for them. The page as it was mended is read
once more, by the first of the readers alone, for a number changed in one place still stands in
another; what the Run attaches after that goes out unread, so a reading is never a loop.

In a script's text a line that opens with ``- `name` `` states one typed number. The text of the first
reading is kept in ``artifacts/reading-numbers.md``, and at the second the scripts are run again: a
number that is changed, gone or new although the first reading's message did not name it stops that
attach too, listed as it was and as it is. That is a comparison of lines; no model is asked for it.

``artifacts/reading.md`` keeps the last reading, which is how a resumed attempt and a later turn know:
its first line names the reading, the Run and the sealed artifact. A page nobody could read is
delivered.
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from dlightrag.engine.agent.environment.access import AccessScheduler, PathAccess
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.inquiry import inquire
from dlightrag.engine.agent.sealed_artifact import Reader, SealedArtifact, run_reading_script
from dlightrag.engine.agent.tools.contracts import AgentspacePathFact, ToolModelFunc, ToolResult
from dlightrag.engine.agent.tools.files import replace_agentspace_file
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.tokens import estimate_tokens
from dlightrag.engine.documents.converters import convert_resource

logger = logging.getLogger(__name__)

#: What the success text of an attach says where a page that was owed a reading got none.
NO_READER = " No second reader was to be had, so the page went out unread."
#: The host's own files in ``artifacts/``: the last reading, and the numbers as the first one found them.
_RECORD = "reading.md"
_NUMBERS = "reading-numbers.md"
_FIRST_LINE = re.compile(
    r"<!-- reading (\d+), in run (\S*) for sha256:([0-9a-f]{64}), stopped call (\S+) -->"
)
#: The first line of the numbers file: it holds for the first reading of that Run and artifact alone.
_NUMBERS_FIRST_LINE = "<!-- numbers in run {run_id} for sha256:{sealed} -->"
#: A number that one of the two readings does not state.
_ABSENT = "(not there)"
#: The readings a Run gives its pages: every reader's, and the first one's again once the page is mended.
_READINGS = 2
#: What one reader may name.
_MAX_POINTS = 30
#: A reading that stops an attach says these parts, a blank line between them: what found something
#: (``_STOPPED``, or ``_NUMBERS_ONLY`` where no reader's point did), the numbers that moved, the
#: argument, and what to do.
_STOPPED = """\
attach_artifact published nothing. Readers who had no part in this work read the page's words from \
first to last. {next}

What stopped them ({count}):
{points}"""
_NUMBERS_ONLY = "attach_artifact published nothing. No point of a reader stopped it. {next}"
_MOVED = """\
These numbers moved since the first reading, and no point names them as they are typed. Keep each one that \
a point, a document or a sum moved, all of the way, and put back the others:
{numbers}"""
_RETOLD = "The argument as they retell it: {retold}"
_MEND = """\
Look each point up before you mend it (a reader can be mistaken: know why where you leave one). Mend \
what is right in what the page is built from, and wherever else the page says the same thing. A number \
goes where its proof puts it, or it stays where it is: never part of the way, and no range is widened \
and no sentence softened to meet a point. Then build and seal again, and attach again. This reading is \
kept in artifacts/reading.md."""
_READ_AGAIN = "One of them reads it once more after you have mended it, and the page then goes out."
_READ_LAST = (
    "This is the last reading, of the page as you mended it: the next attach_artifact goes out "
    "unread."
)
_PASSED = (
    "Readers who had no part in this work read the page's words from first to last and nothing "
    "stopped them. The argument as they retell it: {retold}"
)
_PASSED_PARTIAL = (
    "Some readers who had no part in this work read the page's words and nothing stopped them, "
    "but no answer came back from {unread}, so the page was only partly read. "
    "The argument as the readers who answered retell it: {retold}"
)
_UNREAD_NOTE = "\n\nNote: no answer came back from {unread}, so those checks did not run."
_ADRIFT = """\


They also named these, in words that do not stand on the page as they quote them. Look for what they mean:
{points}"""


@dataclass(frozen=True, slots=True)
class SecondReader:
    """The model that reads a sealed page, the deployment's ``default`` role as the Run pins it,
    which only the product can build."""

    model: ToolModelFunc
    profile: ModelProfile


@dataclass(frozen=True, slots=True)
class Reading:
    """What a sealed page's reading makes of one attach: it stops it, or adds to its result."""

    refusal: str = ""
    note: str = ""
    #: What keeping the reading wrote in the workspace.
    written: tuple[AgentspacePathFact, ...] = ()


class _Point(BaseModel):
    words: str
    wrong: str
    right: str


class _Answer(BaseModel):
    points: list[_Point] = Field(max_length=_MAX_POINTS)
    retold: str


class _Heard(NamedTuple):
    """One reader's answer: its points whose quote stands on the page, the others, and the argument as it retells it."""

    points: list[_Point]
    adrift: list[_Point]
    retold: str


class _Kept(NamedTuple):
    #: Which of the Run's readings it was.
    reading: int
    run_id: str
    #: The digest of the sealed artifact the page was last attached with in that Run.
    sealed: str
    #: The call the reading stopped, so that replaying it is stopped again; ``-`` for none.
    stopped: str
    text: str


@dataclass(frozen=True, slots=True)
class PageReading:
    """The readings of one Run's sealed pages."""

    reader: SecondReader | None
    run_id: str
    artifacts_root: Path
    environment: ExecutionEnvironment
    scheduler: AccessScheduler
    #: Takes what the reader billed into the Run's usage.
    bill: Callable[[object], None]

    async def of(
        self,
        page: bytes,
        *,
        contract: SealedArtifact,
        artifact: bytes,
        sealed_digest: str,
        call: str,
    ) -> Reading:
        """What becomes of the attach ``call`` of the HTML ``page``, delivered with the sealed
        ``artifact`` of ``sealed_digest``, which the gate of ``contract`` attested.

        A Run has every reader's reading and, of the page it mended, the first one's again: what it
        attaches afterwards goes out unread. A later Run reads anew where the sealed artifact is
        another one. Nothing that goes wrong here fails the delivery.
        """
        try:
            below = self.artifacts_root.resolve().relative_to(self.environment.root.resolve())
            record = self.environment.resolve((below / _RECORD).as_posix())
            kept, reading, asked = await self._kept(record), 1, contract.readers
            if kept is not None:
                if kept.stopped == call:
                    return Reading(refusal=kept.text)
                if kept.sealed == sealed_digest:
                    return Reading()
                if kept.run_id == self.run_id:
                    if kept.reading >= _READINGS:
                        mended = kept._replace(sealed=sealed_digest, stopped="-")
                        return Reading(written=await self._keep(record, mended))
                    reading, asked = kept.reading + 1, asked[:1]
            if self.reader is None:
                return Reading(note=NO_READER)
            printed = await self._printed(contract, artifact)
            numbers = _all_printed(printed)
            moved = ""
            if kept is not None and reading > 1 and numbers is not None:
                moved = await self._moved(below / _NUMBERS, kept, numbers)
            answers, unread = await self._answers(self.reader, page, asked, printed)
            if not answers and not moved:
                return Reading(note=NO_READER)
            # a script that failed at the mended page leaves its numbers uncompared, which is told
            unread += [
                reader.brief.name
                for reader, text in printed.items()
                if reader not in asked and isinstance(text, Exception)
            ]
            points = [p for answer in answers.values() for p in answer.points]
            # what a reader given numbers alone retells is not the page's argument
            of_page = [answer for reader, answer in answers.items() if reader.reads is None]
            retellings = of_page or list(answers.values())
            retold = retellings[-1].retold if retellings else ""
            unread_list = ", ".join(unread)
            if points or moved:
                text = _stop_message(
                    reading, points=points, moved=moved, retold=retold, answered=bool(answers)
                )
                if adrift := [point for answer in answers.values() for point in answer.adrift]:
                    text += _ADRIFT.format(points=_listed(adrift, first=len(points) + 1))
                if unread:
                    text += _UNREAD_NOTE.format(unread=unread_list)
                stopped = _Kept(reading, self.run_id, sealed_digest, call, text)
                written = await self._keep_numbers(below / _NUMBERS, stopped, numbers)
                return Reading(refusal=text, written=written + await self._keep(record, stopped))
            if unread:
                # Preserve ADR 0138 fail-open delivery, but disclose the failed brief(s) in both
                # the note and artifacts/reading.md without exhausting _READINGS on an incomplete pass.
                text = _PASSED_PARTIAL.format(unread=unread_list, retold=retold)
                partial_pass = _Kept(reading, self.run_id, sealed_digest, "-", text)
                written = await self._keep_numbers(below / _NUMBERS, partial_pass, numbers)
                return Reading(
                    note=f" {text}", written=written + await self._keep(record, partial_pass)
                )
            text = _PASSED.format(retold=retold)
            # nothing stopped them: what the Run changes afterwards is its own to answer for
            passed = _Kept(_READINGS, self.run_id, sealed_digest, "-", text)
            return Reading(note=f" {text}", written=await self._keep(record, passed))
        except Exception:  # no second reader is worth a delivery
            logger.warning("A sealed page went out unread", exc_info=True)
            return Reading(note=NO_READER)

    async def _printed(
        self, contract: SealedArtifact, artifact: bytes
    ) -> dict[Reader[Path], str | Exception]:
        """What each reader's script prints of the sealed artifact, or why it printed nothing, by
        the readers that have one, in their order."""

        async def run(script: Path) -> str | Exception:
            try:
                return await asyncio.to_thread(run_reading_script, script, contract.name, artifact)
            except Exception as error:  # it leaves its reader unread
                logger.warning("The reading script %s made no text", script.name, exc_info=error)
                return error

        scripted = {reader: reader.reads for reader in contract.readers if reader.reads}
        texts = await asyncio.gather(*(run(script) for script in scripted.values()))
        return dict(zip(scripted, texts, strict=True))

    async def _answers(
        self,
        model: SecondReader,
        page: bytes,
        asked: Sequence[Reader[Path]],
        printed: Mapping[Reader[Path], str | Exception],
    ) -> tuple[dict[Reader[Path], _Heard], list[str]]:
        """What the ``asked`` readers answered, in their order, and the brief names that gave no
        answer."""
        words = ""
        if any(reader.reads is None for reader in asked):
            converted = await convert_resource(
                page, filename="page.html", declared_mime="text/html"
            )
            words = converted.text

        async def answer(reader: Reader[Path]) -> _Heard:
            text = words if reader.reads is None else printed[reader]
            if isinstance(text, Exception):
                raise text
            return await self._ask(model, text, reader.brief.read_text(encoding="utf-8"))

        answers: dict[Reader[Path], _Heard] = {}
        unread: list[str] = []
        given = await asyncio.gather(*map(answer, asked), return_exceptions=True)
        for reader, heard in zip(asked, given, strict=True):
            if isinstance(heard, Exception):
                logger.warning("No answer from the reader of %s", reader.brief.name, exc_info=heard)
                unread.append(reader.brief.name)
            elif isinstance(heard, BaseException):
                raise heard
            else:
                answers[reader] = heard
        return answers, unread

    async def _ask(self, reader: SecondReader, words: str, brief: str) -> _Heard:
        async def billed(**request: Any) -> AssistantTurn:
            turn = await reader.model(**request)
            self.bill(turn.usage_details)
            return turn

        return await inquire(
            billed,
            system=brief,
            question=words,
            answer=_Answer,
            settle=partial(_heard, page=_folded(words)),
            # as every turn of a Run: what the model reasons over a whole report counts as output
            max_tokens=CONTEXT_POLICY.output_allowance(
                reader.profile, input_tokens=estimate_tokens(brief) + estimate_tokens(words)
            ),
        )

    async def _moved(self, relative: Path, kept: _Kept, numbers: str) -> str:
        """The numbers that are not as the first reading found them and that ``kept``, its message,
        does not name in its points, each as it was and as it is; "" where there are none or
        nothing to compare."""
        try:
            content = await self._content(self.environment.resolve(relative.as_posix()))
            first, _, before = (content or "").partition("\n")
            if first != _NUMBERS_FIRST_LINE.format(run_id=kept.run_id, sealed=kept.sealed):
                return ""
        except Exception:  # without the first numbers the readers' points still stand
            logger.warning("The numbers of the first reading could not be read", exc_info=True)
            return ""
        points_text = _points_text(kept.text)
        was, now = _stated(before), _stated(numbers)
        return "\n".join(
            f"- `{name}`\n  was: {was.get(name, _ABSENT)}\n  now: {now.get(name, _ABSENT)}"
            for name in {**was, **now}
            if was.get(name) != now.get(name) and not _names_identifier(points_text, name)
        )

    async def _keep_numbers(
        self, relative: Path, kept: _Kept, numbers: str | None
    ) -> tuple[AgentspacePathFact, ...]:
        """Keep the numbers of a first reading that a second one may follow. Failing to loses the
        comparison and nothing else."""
        if kept.reading > 1 or numbers is None:
            return ()
        first = _NUMBERS_FIRST_LINE.format(run_id=kept.run_id, sealed=kept.sealed)
        try:
            path = self.environment.resolve(relative.as_posix())
            return await self._write(path, f"{first}\n{numbers}\n")
        except Exception:  # the readers' points are worth more than the comparison
            logger.warning("The numbers of a reading could not be kept", exc_info=True)
            return ()

    async def _kept(self, record: Path) -> _Kept | None:
        content = await self._content(record)
        if content is None:
            return None
        first, _, text = content.partition("\n")
        found = _FIRST_LINE.fullmatch(first)
        if found is None:
            return None
        reading, *named = found.groups()
        return _Kept(int(reading), *named, text=text.strip())

    async def _keep(self, record: Path, kept: _Kept) -> tuple[AgentspacePathFact, ...]:
        first = (
            f"<!-- reading {kept.reading}, in run {kept.run_id} for sha256:{kept.sealed}, "
            f"stopped call {kept.stopped} -->"
        )
        return await self._write(record, f"{first}\n{kept.text}\n")

    async def _content(self, path: Path) -> str | None:
        async with self.scheduler.hold(PathAccess(path=str(path), kind="read")):
            if self.environment.stat_kind(path) != "file":
                return None
            return self.environment.read_bytes(path).decode("utf-8", errors="replace")

    async def _write(self, path: Path, content: str) -> tuple[AgentspacePathFact, ...]:
        written = await replace_agentspace_file(
            self.environment, self.scheduler, path, content.encode()
        )
        if isinstance(written, ToolResult):
            raise OSError(written.text_content)
        return written.upserts


def _all_printed(printed: Mapping[Reader[Path], str | Exception]) -> str | None:
    """The scripts' texts as one, or None where there is none or one of them made no text: numbers
    are compared only between two whole sets."""
    texts = [text for text in printed.values() if isinstance(text, str)]
    return "\n\n".join(texts) if texts and len(texts) == len(printed) else None


def _points_text(kept_text: str) -> str:
    """Only the readers' point blocks from ``artifacts/reading.md``, excluding fixed boilerplate and ``retold``."""
    _STOP_MARKERS = (
        "These numbers moved since the first reading",
        "The argument as they retell it:",
        "Look each point up before you mend it",
        "They also named these, in words that do not stand on the page as they quote them.",
        "Note: no answer came back from ",
    )
    sections: list[str] = []
    in_points = False
    for line in kept_text.splitlines():
        if line.startswith("What stopped them (") and line.endswith("):"):
            in_points = True
            continue
        if line.startswith(
            "They also named these, in words that do not stand on the page as they quote them."
        ):
            in_points = True
            continue
        if any(line.startswith(marker) for marker in _STOP_MARKERS):
            in_points = False
            continue
        if in_points:
            sections.append(line)
    return "\n".join(sections)


def _names_identifier(text: str, name: str) -> bool:
    """Whether ``text`` names ``name`` as a whole typed identifier, never as a word or prefix substring."""
    if not text or not name:
        return False
    left_w = r"[A-Za-z0-9_]" if name[0].isascii() else r"\w"
    right_w = r"[A-Za-z0-9_]" if name[-1].isascii() else r"\w"
    pattern = (
        rf"(?<!{left_w})(?<!(?:{left_w}|\])[.\-/]){re.escape(name)}(?!{right_w})(?![.\-/]{right_w})"
    )
    return re.search(pattern, text) is not None


def _stated(text: str) -> dict[str, str]:
    """The typed numbers of a script's text by name: a line that opens with ``- `name` `` states one,
    and what follows the name on it is the statement."""
    stated: dict[str, dict[str, None]] = {}
    for line in text.splitlines():
        if not line.startswith("- `"):
            continue
        name, closed, rest = line.removeprefix("- `").partition("`")
        if name and closed:
            stated.setdefault(name, {})[rest.strip()] = None
    return {name: "; ".join(statements) for name, statements in stated.items()}


def _stop_message(
    reading: int, *, points: list[_Point], moved: str, retold: str, answered: bool
) -> str:
    """What the stopped attach says of the readers' ``points`` and of the numbers that ``moved``."""
    after = _READ_AGAIN if reading < _READINGS else _READ_LAST
    parts = [
        _STOPPED.format(next=after, count=len(points), points=_listed(points))
        if points
        else _NUMBERS_ONLY.format(next=after)
    ]
    if moved:
        parts.append(_MOVED.format(numbers=moved))
    if answered:
        parts.append(_RETOLD.format(retold=retold))
    return "\n\n".join((*parts, _MEND))


def _folded(text: str) -> str:
    """A text as a quote is looked for in it: its letters and digits alone, in one case and one width, so that neither a mark
    of the conversion nor the kind of a dash or a quotation mark hides a passage."""
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


def _heard(answer: _Answer, *, page: str) -> _Heard:
    """``answer`` with the points that quote the folded ``page`` apart from the others; ``ValueError`` where it made points
    and none of them does. One quote that is not there costs no second reading of the whole page, and no other point."""
    points: list[_Point] = []
    adrift: list[_Point] = []
    for point in answer.points:
        words = _folded(point.words)
        (points if words and words in page else adrift).append(point)
    if adrift and not points:
        raise ValueError("none of the quoted words stand on the page: copy them as printed there")
    return _Heard(points, adrift, answer.retold)


def _listed(points: list[_Point], *, first: int = 1) -> str:
    return "\n".join(
        f'{number}. "{point.words}"\n   wrong: {point.wrong}\n   mend: {point.right}'
        for number, point in enumerate(points, first)
    )


__all__ = ["NO_READER", "PageReading", "Reading", "SecondReader"]
