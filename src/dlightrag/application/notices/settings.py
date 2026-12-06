# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Notices settings an administrator changes while the deployment runs (ADR 0131 Decision 13).

One whole, deployment-wide document of the Runtime Policy ``notices`` (ADR 0042): no caller is
told apart, and it is read where it is used, so a change holds on the next look. It is no
configuration: nothing here is read at start.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

#: The Runtime Policy's key.
NOTICES = "notices"


class NoticesSettings(BaseModel):
    """Whether the page offers push, how push is paced, and how long a resolved Notice is kept."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    push: bool = Field(
        default=True,
        description="Whether the page offers Web Push and the delivery look sends anything: the kill switch.",
    )
    push_coalesce_seconds: int = Field(
        default=120,
        ge=0,
        le=3_600,
        description="How long `action` openings wait to go as one message.",
    )
    push_hourly_cap: int = Field(
        default=6,
        ge=1,
        le=60,
        description="Messages one device receives in an hour.",
    )
    retention_days: int = Field(
        default=90,
        ge=7,
        le=3_650,
        description="How long a resolved Notice is kept before the sweep deletes it.",
    )


__all__ = ["NOTICES", "NoticesSettings"]
