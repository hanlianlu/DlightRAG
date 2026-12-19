# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation an earlier release wrote goes on under the agent.

An earlier release answered some turns in a mode this one does not have. What it stored of them is
history, not a contract this release reads: the question, the answer and the evidence are ordinary
Session records, and the keys that only that release understood are left where they are. These tests
hold that a Run continues from such a Session, that nothing it keeps is read as the key it ignores,
and that a Plan, a request, a stored passage or a stored image that states a removed field is not
misread.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from dlightrag.application.answer.execution.input import AnswerRunRequest
from dlightrag.application.answer.results import (
    project_answer_result,
    restore_answer_result,
    store_answer_result,
)
from dlightrag.engine.agent.run.effects import _reusable_prompt_tokens  # pyright: ignore[reportPrivateUsage]
from dlightrag.engine.agent.run.execution.operations import accepted_operation_keys
from dlightrag.engine.agent.run.lanes import reclaim_lane
from dlightrag.engine.agent.session.effects import canonical_json
from dlightrag.engine.agent.session.entries import AssistantMessageEntry, UserMessageEntry
from dlightrag.engine.agent.session.ids import EntryId, IntentId, LaneId, SessionId
from dlightrag.engine.agent.session.operation import OperationCancelled
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    LaneHead,
    LaneState,
    OperationStateRegister,
    SetRegister,
)
from dlightrag.engine.agent.session.transactions import (
    HostDeltaSettlement,
    RegisterExpectation,
    SessionTransaction,
)
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.evidence.codec import item_to_json, passage_from_json
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import CORPUS, PassageItem, SourceRef, VisualRef
from dlightrag.engine.runtime.blob_chunks import blob_digest
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.settlements import EffectHostUpdate, OpaqueEvidenceWrite
from tests.support.answer_driver import SESSION_ID, ScriptedRetrieval, answer_world
from tests.support.evidence import add_rows
from tests.support.in_memory_session_repository import MemoryAgentSessionRepository
from tests.support.reader_gate import reader_of
from tests.unit.test_agent_session_runtime import (  # pyright: ignore[reportPrivateUsage]
    _Effects,
    _plan,
    _runtime,
)

_NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


#: What the usage of such an answer looks like, by who wrote it: the last release stored the
#: counters the provider stated, as every turn does; an older one stored the per-Run record that
#: wraps them.
_FLAT_USAGE = {"prompt_tokens": 9, "completion_tokens": 3}
_WRAPPED_USAGE = {"usage_details": _FLAT_USAGE}


async def _commit_a_turn_the_earlier_release_answered(
    world: Any, *, usage: dict[str, Any] | None = None
) -> tuple[str, str]:
    """One question and its answer as that release stored them: the answer's ``call`` states the
    shape of the Plan it ran under, and the evidence it was built from carries that release's own
    trace beside the ledger."""
    session_id = SessionId(SESSION_ID)
    question, answer = "Which quarter was busiest?", "The first quarter was busiest [1-1]."
    user = UserMessageEntry(
        entry_id=EntryId.new(), session_id=session_id, timestamp=_NOW, content=question
    )
    assistant = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=_NOW,
        parent_entry_id=user.entry_id,
        content=answer,
        stop_reason="stop",
        usage=_FLAT_USAGE if usage is None else usage,
        call={"answer_shape": "fast", "plan_digest": "a" * 64, "model": {"role": "query"}},
    )
    content = canonical_json(
        {**EvidenceLedger().durable_state(), "fast": {"trace": {"answer_history_messages": 0}}}
    ).encode("utf-8")
    intent = IntentId.new()
    moved = LaneHead(LaneId.main(), assistant.entry_id)
    state = LaneState(LaneId.main())
    await world.repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[user, assistant],
            register_writes=[SetRegister(moved), SetRegister(state)],
            expectations=[
                RegisterExpectation(moved.ref, None),
                RegisterExpectation(state.ref, None),
            ],
            host_delta=HostDeltaSettlement(
                intent,
                EffectHostUpdate(
                    evidence=(
                        OpaqueEvidenceWrite(
                            session_id=session_id.value,
                            intent_id=intent.value,
                            result_ordinal=0,
                            content_digest=blob_digest(content),
                            locator_digest=blob_digest(b"{}"),
                            content=content,
                            locator=b"{}",
                        ),
                    )
                ),
            ),
        ),
    )
    return question, answer


async def test_a_conversation_whose_last_turn_an_earlier_release_answered_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The next Run is sent the earlier turn from the Session's entries, whatever shape the answer
    was stored in. The evidence record written beside it belongs to the Run that wrote it, as in
    PostgreSQL, so this Run neither reads it nor states a source of it."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[
            AssistantTurn(
                text="The second quarter was quieter.",
                tool_calls=(),
                stop_reason="stop",
                usage_details={"input_tokens": 180, "output_tokens": 40},
            )
        ],
    )
    question, answer = await _commit_a_turn_the_earlier_release_answered(world)

    record = await world.run("And the second quarter?", run_id="run-1", record=True)

    assert record.outcome == "completed"
    assert record.result is not None
    assert record.result["answer"] == "The second quarter was quieter."
    (request,) = (request for requests in record.requests.values() for request in requests)
    sent = json.dumps(request.messages)
    assert question in sent and answer in sent
    assert record.result["sources"] == []


def test_a_ledger_record_that_carries_an_earlier_releases_trace_restores_as_the_ledger_it_is() -> (
    None
):
    """A Run recovering its own ledger reads its durable state; the key only the Fast path wrote
    beside it is read past."""
    ledger = EvidenceLedger()
    add_rows(ledger, [{"chunk_id": "c1", "reference_id": "1", "content": "412 vessel calls"}])
    stored = json.loads(canonical_json(ledger.durable_state()))
    stored["fast"] = {"trace": {"answer_history_messages": 0}}

    restored = EvidenceLedger()
    restored.restore_ledger_state(stored)

    assert [passage.text for passage in restored.passages] == ["412 vessel calls"]
    assert "fast" not in restored.durable_state()


@pytest.mark.parametrize("usage", [_FLAT_USAGE, _WRAPPED_USAGE], ids=["flat", "per_run_record"])
async def test_the_cache_estimate_reads_an_earlier_releases_turn_as_an_ordinary_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, usage: dict[str, Any]
) -> None:
    """Whichever way its usage was stored, and with a ``call`` that states a shape that no longer
    means anything here."""
    world = answer_world(monkeypatch, tmp_path, retrieval=ScriptedRetrieval(), script=[])
    await _commit_a_turn_the_earlier_release_answered(world, usage=usage)
    snapshot = await world.repository.load(SessionId(SESSION_ID))
    request = type("Request", (), {"messages": []})()

    reusable = _reusable_prompt_tokens(snapshot, request, requested_at=_NOW)  # type: ignore[arg-type]

    assert reusable == 9


def test_a_stored_request_that_names_a_mode_is_read_for_what_it_asked() -> None:
    """An accepted input an earlier release kept still carries ``mode``; nothing reads it."""
    request = AnswerRunRequest.from_request(
        {"query": "why", "workspaces": ["finance"], "mode": "fast"}
    )

    assert request.query == "why"
    assert request.workspaces == ("finance",)
    assert "mode" not in request.as_request()


@pytest.mark.parametrize("sent", [True, False, None, "yes"])
def test_a_stored_passage_that_says_whether_its_picture_was_sent_is_the_passage_it_is(
    sent: object,
) -> None:
    """The Fast path recorded on a picture whether the answer model was sent it; the field is
    gone, and the passage reads whatever that release put there, a value it would have refused
    included, as a passage with no such key."""
    passage = PassageItem(
        "fig", "1", "Figure 2", SourceRef(CORPUS, "report.pdf"), visual=VisualRef(recorded=True)
    )
    stored = json.loads(canonical_json(item_to_json(passage)))
    assert "sent" not in stored["visual"]
    stored["visual"]["sent"] = sent

    restored = passage_from_json(stored)

    assert restored == passage
    assert "sent" not in item_to_json(restored)["visual"]  # type: ignore[index]


def test_a_stored_image_that_says_whether_the_answer_model_was_sent_it_projects_without_the_key() -> (
    None
):
    """A result an earlier release stored names ``answer_image_sent`` on each evidence image; the
    projection builds each image from the fields it has, so the key reaches no client, and a
    result restored from it is the typed result it was."""
    stored = store_answer_result(
        answer="",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
    )
    stored["evidence_images"] = [
        {
            "id": "chunk-1",
            "chunk_id": "chunk-1",
            "workspace": "default",
            "source_ref": "1",
            "label": "Page 3",
            "answer_image_sent": False,
        }
    ]

    projected = project_answer_result(
        stored, image_url_prefix="/web/api/images", reader=reader_of()
    )
    restored = restore_answer_result(stored)

    assert projected["evidence_images"] == [
        {
            "id": "chunk-1",
            "chunk_id": "chunk-1",
            "source_ref": "1",
            "url": "/web/api/images/default/chunk-1?size=full",
            "thumbnail_url": "/web/api/images/default/chunk-1?size=thumb",
            "label": "Page 3",
        }
    ]
    assert [image.id for image in restored.evidence_images] == ["chunk-1"]
    assert not hasattr(restored.evidence_images[0], "answer_image_sent")


async def _lane_held_by_a_run_of_an_earlier_release(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, SessionId]:
    """A Session whose Lane an Operation of Plan schema 3 holds, as a Run in flight at the upgrade
    left it: its Plan states the shape it ran as, and this release refuses to decode it."""
    repository = MemoryAgentSessionRepository[Any]()
    session_id = SessionId.new()
    runtime = _runtime(repository, _Effects([]))
    runtime._holder = "run-before-the-upgrade"  # pyright: ignore[reportPrivateUsage]

    def plan_of_schema_three(plan: AgentRunPlan) -> str:
        payload = plan.canonical_payload()
        payload["schema_version"] = 3
        payload["answer_shape"] = "research"
        return canonical_json(payload)

    with monkeypatch.context() as patch:
        patch.setattr(AgentRunPlan, "canonical_json", plan_of_schema_three)
        await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key="before-the-upgrade",
            content="a question asked before the upgrade",
            plan=_plan(),
        )
    return repository, session_id


async def test_an_operation_of_an_earlier_releases_plan_is_read_and_closed_without_decoding_its_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Run that held the Lane fails as incompatible when it is claimed; the next Run on the
    conversation takes the Lane back by closing that Operation, and neither that nor reading the
    Session's registers ever decodes the Plan it was accepted with."""
    repository, session_id = await _lane_held_by_a_run_of_an_earlier_release(monkeypatch)
    snapshot = await repository.load(session_id)
    (meta,) = [r.value.meta for r in snapshot.registers if r.ref.kind == "operation_meta"]
    with pytest.raises(ValueError, match="schema version"):
        AgentRunPlan.from_payload(json.loads(meta.plan_json))
    assert accepted_operation_keys(snapshot) == {"before-the-upgrade"}

    store = MagicMock(get_run=AsyncMock(return_value=SimpleNamespace(terminal=True)))
    session = MagicMock(owner_id="owner", run_id="run-after-the-upgrade")
    session.execution.session_repository = repository
    session.execution.fencing_epoch = 1
    taken = await reclaim_lane(cast(Any, store), cast(RunSession, session), snapshot, LaneId.main())

    lane = taken.tree.lane(LaneId.main()).state.value
    assert isinstance(lane, LaneState) and lane.holder is None
    assert [
        type(record.value.state)
        for record in taken.registers
        if isinstance(record.value, OperationStateRegister)
    ] == [OperationCancelled]
