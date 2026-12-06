# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""An ``Answers`` of which a test supplies only the services it plays, and a double of all five."""

from typing import Any
from unittest.mock import AsyncMock

from dlightrag.application.answer.service import Answers
from dlightrag.application.answer.service.artifacts import AnswerArtifacts
from dlightrag.application.answer.service.control import AnswerControl
from dlightrag.application.answer.service.feedback import AnswerJudgements
from dlightrag.application.answer.service.observation import AnswerObservation
from dlightrag.application.answer.service.runs import AnswerRuns


def answers_of(
    *,
    runs: AnswerRuns | None = None,
    artifacts: AnswerArtifacts | None = None,
    control: AnswerControl | None = None,
    observation: AnswerObservation | None = None,
    feedback: AnswerJudgements | None = None,
) -> Answers:
    """The services given are the test's own; each other one raises ``AttributeError`` on use.

    A service built without its constructor holds none of what it reads, so a test that reaches
    one it did not mean to play fails there instead of answering from nothing.
    """
    return Answers(
        runs=runs or object.__new__(AnswerRuns),
        artifacts=artifacts or object.__new__(AnswerArtifacts),
        control=control or object.__new__(AnswerControl),
        observation=observation or object.__new__(AnswerObservation),
        feedback=feedback or object.__new__(AnswerJudgements),
    )


def answers_double() -> Any:
    """Every service a mock of the real class: its async methods are awaitable mocks."""
    return Answers(
        runs=AsyncMock(spec=AnswerRuns),
        artifacts=AsyncMock(spec=AnswerArtifacts),
        control=AsyncMock(spec=AnswerControl),
        observation=AsyncMock(spec=AnswerObservation),
        feedback=AsyncMock(spec=AnswerJudgements),
    )
