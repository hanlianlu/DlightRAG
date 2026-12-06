# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Reading one owned Answer: the lookups every Answer service starts from."""

from dlightrag.application.answer.service.contracts import AnswerRunRepository
from dlightrag.engine.runtime.records import RunArtifactReference, RunRecord


async def get_answer_run(
    store: AnswerRunRepository, *, owner_id: str, run_id: str
) -> RunRecord | None:
    """Return one owned Answer; unknown, foreign, and wrong-kind ids are identical."""
    record = await store.get_run(owner_id=owner_id, run_id=run_id)
    return record if record is not None and record.run_kind == "answer" else None


async def list_answer_artifacts(
    store: AnswerRunRepository, *, owner_id: str, run_id: str
) -> tuple[RunArtifactReference, ...] | None:
    """List the accepted input uploads and publications of one owned Answer; every other id is unknown."""
    if await get_answer_run(store, owner_id=owner_id, run_id=run_id) is None:
        return None
    return await store.list_run_artifacts(owner_id=owner_id, run_id=run_id)
