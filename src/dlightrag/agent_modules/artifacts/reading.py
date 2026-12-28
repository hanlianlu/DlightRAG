# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The reading of a sealed page before it is delivered (ADR 0138).

A Skill that declares ``readers`` beside its sealed artifact has the page delivered with such an
artifact read by a model that had no part in the work: a writer does not see the ratio he put
in the wrong words or the two dates he gave one event. Each reader is one brief of the Skill's, and
they read side by side: what looks for a sum that does not come out does not also weigh an argument.
Each gets its brief and the page's words, as ``read_resource`` would show them, and answers with what
stopped it. Those answers stop the attach that asked for them. The page as it was mended is read once
more, by the first of the readers alone, for a number changed in one place still stands in another;
what the Run attaches after that goes out unread, so a reading is never a loop.
``artifacts/reading.md`` keeps the last one, which is how a resumed attempt and a later turn know: its
first line names the reading, the Run and the sealed artifact. A page nobody could read is delivered.
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from dlightrag.engine.agent.environment.access import AccessScheduler, PathAccess
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.inquiry import inquire
from dlightrag.engine.agent.tools.contracts import AgentspacePathFact, ToolModelFunc, ToolResult
from dlightrag.engine.agent.tools.files import replace_agentspace_file
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.tokens import estimate_tokens
from dlightrag.engine.documents.converters import convert_resource

logger = logging.getLogger(__name__)

#: What the success text of an attach says where a page that was owed a reading got none.
NO_READER = " No second reader was to be had, so the page went out unread."
#: The host's own file in ``artifacts/``.
_RECORD = "reading.md"
_FIRST_LINE = re.compile(
    r"<!-- reading (\d+), in run (\S*) for sha256:([0-9a-f]{64}), stopped call (\S+) -->"
)
#: The readings a Run gives its pages: every reader's, and the first one's again once the page is mended.
_READINGS = 2
#: What one reader may name.
_MAX_POINTS = 30
_STOPPED = """\
attach_artifact published nothing. Readers who had no part in this work read the page's words from \
first to last. {next}

What stopped them ({count}):
{points}

The argument as they retell it: {retold}

Look at each point. Mend what is right in what the page is built from (a reader can be mistaken: \
know why where you leave one), and wherever else the page says the same thing; build and seal again, \
and attach again. This reading is kept in artifacts/reading.md."""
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
        self, page: bytes, *, sealed_digest: str, briefs: Sequence[Path], call: str
    ) -> Reading:
        """What becomes of the attach ``call`` of the HTML ``page``, delivered with the sealed
        artifact of ``sealed_digest``, whose Skill's readers have the files ``briefs``.

        A Run has every reader's reading and, of the page it mended, the first one's again: what it
        attaches afterwards goes out unread. A later Run reads anew where the sealed artifact is
        another one. Nothing that goes wrong here fails the delivery.
        """
        try:
            below = self.artifacts_root.resolve().relative_to(self.environment.root.resolve())
            record = self.environment.resolve((below / _RECORD).as_posix())
            kept, reading = await self._kept(record), 1
            if kept is not None:
                if kept.stopped == call:
                    return Reading(refusal=kept.text)
                if kept.sealed == sealed_digest:
                    return Reading()
                if kept.run_id == self.run_id:
                    if kept.reading >= _READINGS:
                        mended = kept._replace(sealed=sealed_digest, stopped="-")
                        return Reading(written=await self._keep(record, mended))
                    reading, briefs = kept.reading + 1, briefs[:1]
            if self.reader is None:
                return Reading(note=NO_READER)
            answers, unread = await self._answers(self.reader, page, briefs)
            if not answers:
                return Reading(note=NO_READER)
            points, retold = _apart(answers), answers[-1].retold
            unread_list = ", ".join(unread)
            if points:
                text = _STOPPED.format(
                    next=_READ_AGAIN if reading < _READINGS else _READ_LAST,
                    count=len(points),
                    points=_listed(points),
                    retold=retold,
                )
                if adrift := [point for answer in answers for point in answer.adrift]:
                    text += _ADRIFT.format(points=_listed(adrift, first=len(points) + 1))
                if unread:
                    text += _UNREAD_NOTE.format(unread=unread_list)
                stopped = _Kept(reading, self.run_id, sealed_digest, call, text)
                return Reading(refusal=text, written=await self._keep(record, stopped))
            if unread:
                # Preserve ADR 0138 fail-open delivery, but disclose the failed brief(s) in both
                # the note and artifacts/reading.md without exhausting _READINGS on an incomplete pass.
                text = _PASSED_PARTIAL.format(unread=unread_list, retold=retold)
                partial_pass = _Kept(reading, self.run_id, sealed_digest, "-", text)
                return Reading(note=f" {text}", written=await self._keep(record, partial_pass))
            text = _PASSED.format(retold=retold)
            # nothing stopped them: what the Run changes afterwards is its own to answer for
            passed = _Kept(_READINGS, self.run_id, sealed_digest, "-", text)
            return Reading(note=f" {text}", written=await self._keep(record, passed))
        except Exception:  # noqa: BLE001 - no second reader is worth a delivery
            logger.warning("A sealed page went out unread", exc_info=True)
            return Reading(note=NO_READER)

    async def _answers(
        self, reader: SecondReader, page: bytes, briefs: Sequence[Path]
    ) -> tuple[list[_Heard], list[str]]:
        """What the readers answered, in the order of their briefs, and the brief names that gave no answer."""
        words = (await convert_resource(page, filename="page.html", declared_mime="text/html")).text
        asked = [self._ask(reader, words, brief.read_text(encoding="utf-8")) for brief in briefs]
        answers: list[_Heard] = []
        unread: list[str] = []
        for brief, answer in zip(
            briefs, await asyncio.gather(*asked, return_exceptions=True), strict=True
        ):
            if isinstance(answer, Exception):
                logger.warning("No answer from the reader of %s", brief.name, exc_info=answer)
                unread.append(brief.name)
            elif isinstance(answer, BaseException):
                raise answer
            else:
                answers.append(answer)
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

    async def _kept(self, record: Path) -> _Kept | None:
        async with self.scheduler.hold(PathAccess(path=str(record), kind="read")):
            if self.environment.stat_kind(record) != "file":
                return None
            content = self.environment.read_bytes(record).decode("utf-8", errors="replace")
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
        written = await replace_agentspace_file(
            self.environment, self.scheduler, record, f"{first}\n{kept.text}\n".encode()
        )
        if isinstance(written, ToolResult):
            raise OSError(written.text_content)
        return written.upserts


def _folded(text: str) -> str:
    """A text as a quote is looked for in it: its letters and digits alone, in one case and one width, so that neither a mark
    of the conversion nor the kind of a dash or a quotation mark hides a passage."""
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


#: How many characters of one quote another has to hold for the two to be of one passage: a figure alone stands in many.
_ONE_PASSAGE = 8


def _apart(answers: Sequence[_Heard]) -> list[_Point]:
    """The points of the readers in their order, one that quotes what an earlier one quoted left out."""
    points: list[_Point] = []
    quoted: list[str] = []
    for point in (point for answer in answers for point in answer.points):
        words = _folded(point.words)
        if not any(_same_passage(words, earlier) for earlier in quoted):
            points.append(point)
            quoted.append(words)
    return points


def _same_passage(one: str, other: str) -> bool:
    shorter, longer = sorted((one, other), key=len)
    return one == other or (len(shorter) >= _ONE_PASSAGE and shorter in longer)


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
        f'{number}. "{point.words}"\n   wrong: {point.wrong}\n   should be: {point.right}'
        for number, point in enumerate(points, first)
    )


__all__ = ["NO_READER", "PageReading", "Reading", "SecondReader"]
