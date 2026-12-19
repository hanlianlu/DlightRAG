# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A source of the age an identity is trusted for with no one present, for tests that do not read the policy."""

from __future__ import annotations

from datetime import UTC, datetime

from dlightrag.application.access.standing import StandingAge, StandingAgeSource


class Age:
    """The age as a test says it, and the one a test may change between two judgements: what the Runtime Policy is."""

    def __init__(self, days: int = 30) -> None:
        self.days = days

    async def __call__(self) -> StandingAge:
        return StandingAge(days=self.days)


def age_of(days: int = 30) -> StandingAgeSource:
    return Age(days)


async def utc_now() -> datetime:
    """The host's own time as the database clock a unit test has no database for."""
    return datetime.now(UTC)


__all__ = ["Age", "age_of", "utc_now"]
