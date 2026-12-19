# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Typed browser route request payloads."""

from typing import Literal
from uuid import UUID

from dlightrag.application.answer.client_contracts import (
    AnswerEffort,
    ClientContractModel,
    ReportedTimezone,
)


class WebAnswerRequest(ClientContractModel):
    query: str = ""
    workspaces: list[str] | None = None
    conversation_id: UUID | None = None
    submission_id: UUID
    requested_skill: str | None = None
    effort: AnswerEffort | None = None
    timezone: ReportedTimezone = None
    independent: bool = False
    delivery: Literal["queue", "steer"] | None = None


__all__ = ["WebAnswerRequest"]
