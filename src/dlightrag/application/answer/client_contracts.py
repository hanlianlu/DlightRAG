# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical transport-neutral client payload contracts.

These contracts are the one client-facing request vocabulary shared by the
REST, Web, and MCP transports. They stay transport-neutral: no HTTP, browser,
or MCP types may leak into these models, so every adapter projects them into
its own surface instead of diverging.

Independent requests re-send any caller-managed conversation history they need.
The message ceiling bounds request size (~50 prior turns). Acceptance then cuts the
history to what every model call the run can reach takes: the agent's first request, and
the planning call of a knowledge-base search. The newest complete pairs that all of them
accept are kept, older ones become a bounded summary, and a request whose fixed part
cannot fit is refused. The accepted run pins what remains for recovery and server-owned
continuation.
"""

import logging
from collections.abc import Sequence
from functools import cache
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit
from zoneinfo import available_timezones

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from dlightrag.application.answer.resources.images import MAX_QUERY_IMAGES
from dlightrag.engine.ai.capacity import ModelProfile

logger = logging.getLogger(__name__)

#: The agent efforts a caller may choose, ordered from least to most.
AnswerEffort = Literal["low", "high", "max"]
ANSWER_EFFORT_LEVELS: tuple[AnswerEffort, ...] = ("low", "high", "max")


def offered_answer_efforts(profile: ModelProfile) -> tuple[AnswerEffort, ...]:
    """Return the named agent efforts one answering profile can express.

    An uncatalogued endpoint resolves to a best-effort reasoning profile that maps
    every level, so it offers all three and the provider stays the judge. A
    catalogued profile offers only the levels whose provider value it names: a model
    whose ladder stops below a level never advertises it, so the control cannot
    promise something reasoning resolution would have to clamp.

    An empty tuple means the model states no effort at all, and no caller may offer
    a picker or honor a choice.
    """
    levels = None if profile.reasoning is None else profile.reasoning.levels
    if levels is None:
        return ()
    return tuple(level for level in ANSWER_EFFORT_LEVELS if levels.value(level) is not None)


def normalize_answer_effort(value: Any) -> AnswerEffort | None:
    """Return one accepted agent effort, or raise for a value outside the three.

    One entry point owns the three levels so the browser control, every public
    transport, and the engine's pinned input can never drift apart.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("effort is not a supported level")
    text = value.strip().lower()
    if not text:
        return None
    if text not in ANSWER_EFFORT_LEVELS:
        raise ValueError("effort is not a supported level")
    return cast(AnswerEffort, text)


@cache
def _known_zones() -> frozenset[str]:
    return frozenset(available_timezones())


def normalize_answer_timezone(value: Any) -> str | None:
    """Return one IANA time zone name, None where none is given, or raise for text that names none.

    The zone is where the person asking is: the one fact the Run's clock line needs to state the
    owner's local time beside UTC. Names are the database's own, case and all (``Asia/Shanghai``),
    which is what a browser reports (``Intl.DateTimeFormat().resolvedOptions().timeZone``) and what
    ``zoneinfo`` reads on every platform; an offset, an abbreviation, or a name this server's
    database does not know is refused, never guessed at. Nothing, an empty text and a blank one are
    the same: no zone given. This is what a caller writes by hand (REST, MCP), where a name this
    server does not know is the caller's mistake.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("timezone is not an IANA time zone name")
    text = value.strip()
    if not text:
        return None
    if text not in _known_zones():
        raise ValueError("timezone is not an IANA time zone name, such as Asia/Shanghai")
    return text


def normalize_reported_timezone(value: Any) -> str | None:
    """Return the zone a browser reported, or None where this server's database does not know it.

    A browser states its own zone with every submission, in the names of its own copy of the
    database: one newer or older than this server's, or the ``Etc/Unknown`` a browser reports when
    it cannot tell, names a zone this server cannot read. The person cannot correct that and did
    not write it, so refusing it would refuse every message they send; it is left out, and the Run
    states UTC alone, as it does for a person whose browser says nothing. Only a name is dropped: a
    value that is no text is still a malformed request.
    """
    if isinstance(value, str) and value.strip() and value.strip() not in _known_zones():
        logger.info("a browser reported a time zone this server does not know: %.64r", value)
        return None
    return normalize_answer_timezone(value)


#: A request's time zone, validated where the request is read (REST and MCP). A name this server
#: does not know is refused; none, empty and blank are the same, and mean UTC alone.
AnswerTimezone = Annotated[
    Annotated[str, Field(max_length=64)] | None,
    BeforeValidator(normalize_answer_timezone),
    Field(
        description="IANA time zone name of the person asking, such as Asia/Shanghai. When given, "
        "the date and time the Run states are the local time there and UTC; omitted, UTC only.",
    ),
]

#: The time zone a browser reports with a Web submission or command: as above, except that a name
#: this server does not know is dropped and not refused (:func:`normalize_reported_timezone`).
ReportedTimezone = Annotated[
    Annotated[str, Field(max_length=64)] | None,
    BeforeValidator(normalize_reported_timezone),
    Field(
        description="IANA time zone name of the browser, such as Asia/Shanghai. A name this server "
        "does not know is left out, and the Run states UTC alone.",
    ),
]

MAX_HISTORY_MESSAGES = 100
MAX_HISTORY_CONTENT_CHARS = 16000
MAX_BM25_QUERY_CHARS = 1024


class ClientContractModel(BaseModel):
    """Base model for public client contracts."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class ConversationMessage(ClientContractModel):
    """One prior, caller-supplied conversation message (stateless).

    Callers own conversation persistence, so prior turns are re-sent on each
    answer request and never stored. Historical files are not accepted here;
    re-send them as current ``attachments`` when a follow-up depends on them.
    """

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_CONTENT_CHARS)


def conversation_history_as_dicts(
    history: Sequence[ConversationMessage] | None,
) -> list[dict[str, Any]] | None:
    """Project caller history messages to the engine's message-dict shape.

    Returns ``None`` for empty history so callers pass the stateless-default
    straight through to the planner and the Answer executor.
    """
    if not history:
        return None
    return [{"role": message.role, "content": message.content} for message in history]


class ImageURL(ClientContractModel):
    url: str
    detail: Literal["auto", "low", "high"] | None = None


class QueryImage(ClientContractModel):
    type: Literal["image_url"]
    image_url: ImageURL


class AnswerAttachmentLink(ClientContractModel):
    """Public HTTP(S) reference to an answer attachment resolved on explicit read.

    Discovered links are inert handles; full scheme/credential/host validation is
    repeated when the resource is actually read. Only ``http`` and ``https`` are
    admitted and embedded credentials are rejected. Identity is not rewritten.
    """

    url: str
    filename: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("attachment url must use HTTP or HTTPS")
        if not parsed.hostname:
            raise ValueError("attachment url must include a host")
        if parsed.username or parsed.password:
            raise ValueError("attachment url must not include credentials")
        return value


class QueryRequestContract(ClientContractModel):
    """Shared transport-neutral fields for client query requests."""

    query: str
    top_k: int | None = Field(default=None, ge=1)
    chunk_top_k: int | None = Field(default=None, ge=1)
    federated_rerank: bool = False


class RetrieveRequestContract(QueryRequestContract):
    """Shared transport-neutral contract for retrieve requests."""

    bm25_query: str | None = Field(default=None, max_length=MAX_BM25_QUERY_CHARS)
    query_images: list[QueryImage] | None = Field(default=None, max_length=MAX_QUERY_IMAGES)


class AnswerRequestContract(QueryRequestContract):
    """Shared transport-neutral contract for answer requests.

    Answer inputs never accept ``query_images``; user files and HTTPS references
    arrive as ``attachments`` and become request-local resources read on demand.
    """

    attachments: list[AnswerAttachmentLink] | None = None
    semantic_highlights: bool = False
    history: list[ConversationMessage] | None = Field(
        default=None,
        max_length=MAX_HISTORY_MESSAGES,
        description="Prior conversation turns supplied by the caller. Stateless: the client owns "
        "persistence and re-sends the turns it wants each request; DlightRAG keeps what an accepted "
        "run was given only for that run and its continuations.",
    )
    effort: AnswerEffort | None = None
    timezone: AnswerTimezone = None
    independent: bool = Field(
        default=False,
        description="Run with no way to read, copy from or message the owner's other "
        "conversations, and without the messages other conversations sent this one. Memory is "
        "not affected. A follow-up or fork of the run stays independent.",
    )


def model_dump_json_safe(value: Any) -> Any:
    """Return plain JSON-ready data from Pydantic models and containers."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, list):
        return [model_dump_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [model_dump_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): model_dump_json_safe(item) for key, item in value.items()}
    return value


__all__ = [
    "ANSWER_EFFORT_LEVELS",
    "offered_answer_efforts",
    "AnswerEffort",
    "normalize_answer_effort",
    "AnswerTimezone",
    "ReportedTimezone",
    "normalize_answer_timezone",
    "normalize_reported_timezone",
    "ClientContractModel",
    "ConversationMessage",
    "AnswerAttachmentLink",
    "AnswerRequestContract",
    "ImageURL",
    "MAX_BM25_QUERY_CHARS",
    "MAX_QUERY_IMAGES",
    "MAX_HISTORY_CONTENT_CHARS",
    "MAX_HISTORY_MESSAGES",
    "QueryImage",
    "QueryRequestContract",
    "RetrieveRequestContract",
    "conversation_history_as_dicts",
    "model_dump_json_safe",
]
