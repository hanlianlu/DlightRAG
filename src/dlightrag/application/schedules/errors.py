# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the Schedule service tells a caller it refused, in the Application's error families."""

from __future__ import annotations

from datetime import timedelta

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationUnavailableError,
)


class ScheduleInputError(ApplicationInputError):
    """A Schedule the owner must change before it can be saved."""


class ScheduleStateError(ApplicationConflictError):
    """The Schedule is in a state that does not allow this change."""


class ScheduleLimitError(ApplicationConflictError):
    """The owner already holds as many active Schedules as the deployment allows."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"an owner may hold at most {limit} active Schedules")
        self.limit = limit


#: The kind a transport states a refused trigger under, so a caller tells it from an outage.
SCHEDULE_TRIGGER_LIMIT = "schedule_trigger_limit"


class ScheduleTriggerLimitError(ApplicationUnavailableError):
    """A Schedule was triggered from outside more often than the deployment allows.

    It is the caller's own rate, not an outage, so a transport answers it as a refusal to retry
    after ``retry_after`` (HTTP 429), under a kind of its own.
    """

    error_kind = SCHEDULE_TRIGGER_LIMIT

    def __init__(self, limit: int, retry_after: timedelta) -> None:
        super().__init__(
            f"this Schedule may be triggered from outside {limit} times an hour; "
            f"try again in {max(1, round(retry_after.total_seconds()))} seconds"
        )
        self.limit = limit
        self.retry_after = retry_after


__all__ = [
    "SCHEDULE_TRIGGER_LIMIT",
    "ScheduleInputError",
    "ScheduleLimitError",
    "ScheduleStateError",
    "ScheduleTriggerLimitError",
]
