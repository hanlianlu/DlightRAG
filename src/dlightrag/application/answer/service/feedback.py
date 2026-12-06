# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A reader's judgement of the messages of one owned Answer."""

from collections.abc import Sequence

from dlightrag.application.answer.feedback import AnswerFeedback, normalize_feedback
from dlightrag.application.answer.service.contracts import AnswerRequestError, AnswerRunRepository
from dlightrag.application.answer.service.lookup import get_answer_run


class AnswerJudgements:
    """Keep what a reader thought of the messages of one owned Answer.

    The record it keeps is :class:`~dlightrag.application.answer.feedback.AnswerFeedback`."""

    def __init__(self, *, store: AnswerRunRepository) -> None:
        self._store = store

    async def record(
        self,
        *,
        owner_id: str,
        run_id: str,
        agent: str,
        sequence: int,
        value: str,
        reasons: Sequence[str],
        note: str | None,
    ) -> AnswerFeedback | None:
        """Keep the reader's judgement of one message of one agent of a Run, replacing an earlier.

        ``agent`` is ``main`` or a Child Session's id, and ``sequence`` the message's own place in
        that agent's Session, which a transcript states on every message. The judgement is shaped
        before anything is stored, so one that cannot be kept is refused as the request it is.
        None says the Run, the agent, or the message is not there to judge, so a caller can
        answer 404.
        """
        try:
            kept_value, kept_reasons, kept_note = normalize_feedback(value, reasons, note)
        except ValueError as exc:
            raise AnswerRequestError(str(exc)) from None
        return await self._store.put_answer_feedback(
            owner_id=owner_id,
            run_id=run_id,
            agent=agent,
            sequence=sequence,
            value=kept_value,
            reasons=kept_reasons,
            note=kept_note,
        )

    async def retract(self, *, owner_id: str, run_id: str, agent: str, sequence: int) -> None:
        """Take the reader's judgement of one message back. One never given is no error."""
        await self._store.delete_answer_feedback(
            owner_id=owner_id, run_id=run_id, agent=agent, sequence=sequence
        )

    async def given(self, *, owner_id: str, run_id: str) -> tuple[AnswerFeedback, ...] | None:
        """The judgements the reader gave the messages of one Run, or None if the Run is unknown.

        The Run's own agent comes first, then each Child, and within an agent the oldest message
        first: the order the transcript search answers in.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        return await self._store.list_answer_feedback(owner_id=owner_id, run_id=run_id)
