# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Runtime Policy values and the access standing a Run was accepted under, kept with it (ADR 0042, ADR 0019).

The policies that name a caller (the highest agent effort, how many Answers one owner may have working, how
far the sandbox's network reaches) are read once, when a Run is accepted for a person or for a Schedule's
identity, and the Run carries what they said. A Run nobody submitted (a message the reader queued behind a
live Run, a goal's next round, a turn a message woke) has no one to read them for, and reading them for no one
gives the defaults, which are the widest values a rule can tighten. It takes instead the values the Run it
continues was accepted under: those are kept in the Run's accepted input, which outlives its execution, so
they are there once that Run is over, and a rule an administrator writes later changes the next person's turn
and no Run already started on a line of work.

The access rules are different in one way: they say what a Run may read, and a rule withdrawn is meant to
reach it. So the record also keeps what the rules looked at of the person (``standing``: the claims they name,
and nothing else), and a Run nobody submits asks the rules as they are now, with it, which of the workspaces it
was started in the owner still reads.

What a record says is the past, and a person or another Run who triggers an acceptance is the present: the
conversation's record can be wider than what they may do now. So the one rule, ``narrowest``, is that **an
acceptance that someone or something triggers takes the narrower of what the conversation recorded and what
its trigger has now**: the lower effort, the smaller limit (none is unlimited), the allowlist over the open
egress, and the standing that was confirmed last, since the claims go with the time they were confirmed at. A
continuation nothing triggers (queued words coming due, a goal's own next round, a recovery sweep) is accepted
under the record alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final, Self

from dlightrag.application.answer.client_contracts import ANSWER_EFFORT_LEVELS, AnswerEffort
from dlightrag.application.standing_record import confirmed_at_of
from dlightrag.engine.agent.environment.sandbox import EgressProfile

#: Where the accepted input holds them.
POLICIES_KEY: Final = "policies"

_EGRESS_PROFILES: Final = ("open", "allowlist")


@dataclass(frozen=True, slots=True)
class AcceptedPolicies:
    """What the caller-named Runtime Policies said when a Run was accepted."""

    effort_ceiling: AnswerEffort
    #: How many Answers the owner may have queued or running at once; ``None`` is no limit.
    active_run_limit: int | None
    sandbox_egress: EgressProfile
    #: What the access rules looked at of whoever the Run was accepted for (``RunAccess.standing``): plain
    #: data, empty where no rule looks at anyone.
    standing: Mapping[str, Any] = field(default_factory=dict)
    #: How many tokens the owner may spend over the last 24 hours; ``None`` is no limit.
    owner_daily_token_limit: int | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "effort_ceiling": self.effort_ceiling,
            "active_run_limit": self.active_run_limit,
            "owner_daily_token_limit": self.owner_daily_token_limit,
            "sandbox_egress": self.sandbox_egress,
            "standing": dict(self.standing),
        }

    @classmethod
    def from_json(cls, raw: object) -> Self | None:
        """The values a record states, or ``None`` when it states none or any that no policy gives.

        A record that cannot be read whole is not read in part and never filled from a default: the Run
        that would take it is not started, because a value taken from nowhere could be a wider one.
        """
        if not isinstance(raw, Mapping):
            return None
        effort, limit, egress, standing = (
            raw.get("effort_ceiling"),
            raw.get("active_run_limit", False),
            raw.get("sandbox_egress"),
            raw.get("standing"),
        )
        if effort not in ANSWER_EFFORT_LEVELS or egress not in _EGRESS_PROFILES:
            return None
        if not isinstance(standing, Mapping):
            return None
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            return None
        daily_token_limit = raw.get("owner_daily_token_limit")
        if daily_token_limit is not None and (
            isinstance(daily_token_limit, bool)
            or not isinstance(daily_token_limit, int)
            or daily_token_limit < 1
        ):
            return None
        return cls(
            effort_ceiling=effort,
            active_run_limit=limit,
            sandbox_egress=egress,
            standing=dict(standing),
            owner_daily_token_limit=daily_token_limit,
        )


def narrowest(first: AcceptedPolicies, *others: AcceptedPolicies) -> AcceptedPolicies:
    """The values an acceptance that something triggers is accepted under: the narrowest of these.

    The one place the rule is written (see the module's words): the effort ceiling is the lowest, the active-run
    limit the smallest (``None`` is no limit, so any number is narrower), the egress ``allowlist`` if any says so,
    and the standing is the one confirmed last (a standing that says no date is the oldest, and of two confirmed
    together the later argument's stands), because a standing's claims are only as good as when its person
    confirmed them.
    """
    result = first
    for other in others:
        limits = [
            limit
            for limit in (result.active_run_limit, other.active_run_limit)
            if limit is not None
        ]
        token_limits = [
            limit
            for limit in (result.owner_daily_token_limit, other.owner_daily_token_limit)
            if limit is not None
        ]
        result = AcceptedPolicies(
            effort_ceiling=ANSWER_EFFORT_LEVELS[
                min(
                    ANSWER_EFFORT_LEVELS.index(result.effort_ceiling),
                    ANSWER_EFFORT_LEVELS.index(other.effort_ceiling),
                )
            ],
            active_run_limit=min(limits) if limits else None,
            sandbox_egress="allowlist"
            if "allowlist" in (result.sandbox_egress, other.sandbox_egress)
            else "open",
            standing=other.standing if _confirmed_not_before(other, result) else result.standing,
            owner_daily_token_limit=min(token_limits) if token_limits else None,
        )
    return result


def accepted_under(
    record: AcceptedPolicies | None, *triggers: AcceptedPolicies | None
) -> AcceptedPolicies | None:
    """The values a turn nobody submits is accepted under: the conversation's record, narrowed by whoever
    triggered it (``narrowest``), or the triggers alone where it kept no record, or ``None`` where there is
    nothing a Run could be accepted under.
    """
    values = [value for value in (record, *triggers) if value is not None]
    return narrowest(*values) if values else None


def _confirmed_not_before(candidate: AcceptedPolicies, held: AcceptedPolicies) -> bool:
    """Whether the candidate's standing was confirmed at or after the held one's: one that says no date is the oldest."""
    candidate_at, held_at = confirmed_at_of(candidate.standing), confirmed_at_of(held.standing)
    if candidate_at is None:
        return held_at is None
    if held_at is None:
        return True
    return _aware(candidate_at) >= _aware(held_at)


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


__all__ = ["POLICIES_KEY", "AcceptedPolicies", "accepted_under", "narrowest"]
