# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How long a signed-in identity kept for work with no one present is trusted (the Runtime Policy ``standing``).

A Schedule keeps the identity of the person who last confirmed it, and acts as them on the clock; a conversation
keeps what the access rules looked at of the person who last spoke in it (``policies.standing`` in a Run's accepted
input), and the Runs nobody submits are accepted on it; a Web Push subscription keeps the principal its device
registered under. All three are the same thing, an identity the product goes on trusting while its person is away,
so they have one rule and one value: past this age the identity is no longer trusted without the person, and what
needs it waits until they confirm it again (a Schedule is resumed, a conversation is spoken in, a device visits).

The value is an administrator's, changed while the deployment runs, so it is never held: each of the three asks
for it at the moment it judges (``StandingAgeSource``), and a change holds for the next judgement of every process.
It is one value for the whole deployment, with no rule that tells callers apart, because there is no caller to tell
apart: what is judged is an identity kept with no one present.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: The Runtime Policy's key.
STANDING = "standing"

#: Why the policy takes no rules, in the words a refused document is answered with.
NO_RULES = (
    "the standing policy is one value for the whole deployment and takes no rules: it judges an identity "
    'kept with no one present, so there is no caller to tell apart; write {"max_age_days": <days>}'
)


class StandingSettings(BaseModel):
    """How long an identity kept for work with no one present is trusted, counted from when its person confirmed it."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
    )

    max_age_days: int = Field(
        default=30,
        ge=1,
        le=3_650,
        title="Days an identity is trusted",
        json_schema_extra={
            "title_zh": "身份的信任天数",
            "description_zh": "天数，从用户上次确认这个身份算起。",
        },
        description="Days, counted from when the person last confirmed the identity.",
    )

    @model_validator(mode="before")
    @classmethod
    def _takes_no_rules(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "rules" in data:
            raise ValueError(NO_RULES)
        return data


@dataclass(frozen=True, slots=True)
class StandingAge:
    """How many days an identity confirmed by its person is trusted without them."""

    days: int

    def expired(self, confirmed_at: datetime, now: datetime) -> bool:
        """Whether an identity last confirmed at ``confirmed_at`` is past what is trusted at ``now``."""
        return _aware(now) - _aware(confirmed_at) > timedelta(days=self.days)


#: Asks for the age as it stands now, at the moment an identity is judged: a Runtime Policy read, never a held value.
type StandingAgeSource = Callable[[], Awaitable[StandingAge]]


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


__all__ = [
    "NO_RULES",
    "STANDING",
    "StandingAge",
    "StandingAgeSource",
    "StandingSettings",
]
