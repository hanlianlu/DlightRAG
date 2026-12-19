# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Notice types: typed parameters, who a Notice is for, and its words in each locale (ADR 0131
Decision 2).

A type is one ``NoticeType`` registered at composition. A Notice stores its parameters and never
its words: the words are templates over the parameters' fields, rendered by the server in the
reader's locale, so the Web and a push share them and the Web knows no type. A
parameter is an identifier, an enumeration, a count or a name cut to 80 characters (one an owner or
their Agent chose), and nothing a Run, a model or a page wrote, with three exceptions that are
each a field of its own type: an ``operator.note``'s title and body (the operator's words from
their shell), ``schedule.flagged``'s ``message`` (one line a Run wrote, at most 200 characters, plain
text on one line) and ``schedule.check_set``'s ``command`` (the command a Run set a Schedule to run,
at most 2,000 characters, plain text that may span lines). A type is checked when it is built (every locale, every placeholder
a field, a place to act that its audience can have), so one that is wrong fails at composition.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from dlightrag.application.notices.model import (
    KEY_MAX_CHARS,
    Audience,
    AudienceKind,
    NoticeDraft,
    Resolution,
    Severity,
    Target,
    TargetKind,
)

#: The locales the Web ships; every type has words for each.
LOCALES = ("en", "zh")
_FALLBACK_LOCALE = "en"

#: What a rendered title and body may hold, and the longest name a parameter carries.
TITLE_MAX_CHARS = 80
#: A body is a type's own words and, for a type that carries text a Run wrote, that text inside them:
#: ``schedule.flagged``'s line of at most 200 characters fits this bound, and ``schedule.check_set``,
#: whose command may be 2,000, states a bound of its own.
BODY_MAX_CHARS = 220
NAME_MAX_CHARS = 80

_TYPE_NAME = re.compile(r"[a-z_]+(\.[a-z_]+)+")


def _cut(value: Any) -> Any:
    return value[:NAME_MAX_CHARS] if isinstance(value, str) else value


#: A name an owner or their Agent chose (a Schedule's, a Connection's): shown as quoted data, cut.
type Name = Annotated[str, BeforeValidator(_cut), Field(max_length=NAME_MAX_CHARS)]


class NoticeParams(BaseModel):
    """The base of every type's parameters: bounded, immutable, and nothing unnamed."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


@dataclass(frozen=True, slots=True)
class Words:
    """A title and a one-line body, as templates over a type's parameters."""

    title: str
    body: str


@dataclass(frozen=True, slots=True, eq=False)
class NoticeType[P: NoticeParams]:
    """One kind of Notice: the shape of its parameters and everything a producer may say with it."""

    name: str
    params: type[P]
    severities: tuple[Severity, ...]
    resolution: Resolution
    audiences: tuple[AudienceKind, ...]
    words: Mapping[str, Words]
    #: The kind of place its Notices may point at, or none.
    target: TargetKind | None = None
    #: A Notice that only asks its reader to look is over once they have: reading it resolves it,
    #: so what happens next is a new opening that tells them again. For a reader-resolved type.
    ends_when_read: bool = False
    #: How much of a body a reader is shown: a type that carries text of its own (a command) may
    #: ask for more than the one-line default.
    body_max_chars: int = BODY_MAX_CHARS

    def __post_init__(self) -> None:
        if not _TYPE_NAME.fullmatch(self.name):
            raise ValueError(f"{self.name!r} is not a dotted notice type name")
        if self.ends_when_read and self.resolution is not Resolution.READER:
            raise ValueError(f"{self.name} is ended by its producer, so reading it cannot end it")
        if not self.severities or not self.audiences:
            raise ValueError(f"{self.name} names no severity or no audience")
        if set(self.words) != set(LOCALES):
            raise ValueError(f"{self.name} needs words for exactly {', '.join(LOCALES)}")
        if self.audiences == (AudienceKind.DEPLOYMENT,) and self.target not in (
            None,
            TargetKind.SETTINGS,
        ):
            raise ValueError(
                f"{self.name} is the deployment's, so it cannot name one owner's place"
            )
        fields = set(self.params.model_fields)
        for locale, words in self.words.items():
            for template in (words.title, words.body):
                for _, field, spec, conversion in string.Formatter().parse(template):
                    if field is not None and (field not in fields or spec or conversion):
                        raise ValueError(f"{self.name} ({locale}) names {field!r}, not a parameter")

    def key(self, subject: str) -> str:
        """The key of the Notice about ``subject``, prefixed by the type."""
        return f"{self.name}:{subject}"

    def draft(
        self,
        audience: Audience,
        subject: str,
        params: P,
        *,
        severity: Severity | None = None,
        target: Target | None = None,
    ) -> NoticeDraft:
        """A draft of this type about ``subject``; ``severity`` may be left out of a type that
        has one."""
        if severity is None:
            if len(self.severities) != 1:
                raise ValueError(
                    f"{self.name} is raised at {', '.join(self.severities)}; say which"
                )
            severity = self.severities[0]
        draft = NoticeDraft(self.name, audience, self.key(subject), params, severity, target)
        self.check(draft)
        return draft

    def check(self, draft: NoticeDraft) -> None:
        """Refuse a draft this type does not allow."""
        if draft.audience.kind not in self.audiences:
            raise ValueError(f"{self.name} is not raised for the {draft.audience.kind} audience")
        if draft.severity not in self.severities:
            raise ValueError(f"{self.name} is not raised at {draft.severity}")
        if not isinstance(draft.params, self.params):
            raise ValueError(f"{self.name} takes {self.params.__name__} parameters")
        if draft.target is not None and draft.target.kind is not self.target:
            raise ValueError(f"{self.name} cannot point at a {draft.target.kind}")
        if not (draft.key == self.name or draft.key.startswith(f"{self.name}:")):
            raise ValueError(f"the key of a {self.name} notice starts with the type")
        if len(draft.key) > KEY_MAX_CHARS:
            raise ValueError(f"a key is at most {KEY_MAX_CHARS} characters")

    def render(self, params: Mapping[str, Any], locale: str) -> Words:
        """The words for a stored Notice in the reader's locale, cut to what a title and a body
        may hold. An unknown locale reads in English."""
        language = locale.lower().split("-")[0]
        words = self.words.get(language) or self.words[_FALLBACK_LOCALE]
        fields = {
            name: "" if (value := params.get(name)) is None else value
            for name in self.params.model_fields
        }
        return Words(
            _clip(words.title.format_map(fields), TITLE_MAX_CHARS),
            _clip(words.body.format_map(fields), self.body_max_chars),
        )


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


class NoticeRegistry:
    """The types this application knows, by name. A stored Notice of a type that is not here is
    not listed, and the sweep removes it."""

    def __init__(self, types: Iterable[NoticeType[Any]]) -> None:
        self._types: dict[str, NoticeType[Any]] = {}
        for notice_type in types:
            if notice_type.name in self._types:
                raise ValueError(f"notice type {notice_type.name} is registered twice")
            self._types[notice_type.name] = notice_type

    def get(self, name: str) -> NoticeType[Any] | None:
        return self._types.get(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._types)

    def __iter__(self) -> Iterator[NoticeType[Any]]:
        return iter(self._types.values())

    def validate(self, draft: NoticeDraft) -> None:
        """Refuse a draft of an unregistered type, or one its type does not allow."""
        notice_type = self._types.get(draft.type)
        if notice_type is None:
            raise ValueError(f"notice type {draft.type} is not registered")
        notice_type.check(draft)


__all__ = [
    "BODY_MAX_CHARS",
    "LOCALES",
    "NAME_MAX_CHARS",
    "TITLE_MAX_CHARS",
    "Name",
    "NoticeParams",
    "NoticeRegistry",
    "NoticeType",
    "Words",
]
