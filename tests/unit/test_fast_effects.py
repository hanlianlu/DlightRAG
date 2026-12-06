# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Fast's effects under the shared runtime: what it keeps of a conversation, how it fails, and what
it hands the kernel to commit.

The goldens run a whole Fast Run and pin what a provider is sent and what a client is shown. What
they cannot say lives here: the failure each kind of exception becomes (a Fast Answer must never
end as a runtime fault, which would stop its Session from accepting the next turn), and that a
cancelled answer lets go of its model stream.
"""

from __future__ import annotations

import asyncio
import datetime
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from dlightrag.application.answer.errors import ANSWER_INPUT_OVERFLOW, ANSWER_STREAM_FAILED
from dlightrag.application.answer.fast.composer import NO_CONTEXT_DISCLAIMER, FastComposer
from dlightrag.application.answer.fast.effects import (
    FastAnswer,
    FastRuntimeEffects,
    PackedEvidence,
)
from dlightrag.engine.agent.run.compaction import CompactionCoordinator, CompactionUnavailable
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.history import HistoryProjectionTarget
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import PriorTurns, host_turn_starts
from dlightrag.engine.agent.session.ids import EntryId, LaneId, SessionId
from dlightrag.engine.agent.session.projection import CompactionSummary
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    CompactionRequired,
    OperationEffectFailed,
    ProviderAttemptFailed,
    ProviderContextOverflow,
    SessionLeaseLostError,
)
from dlightrag.engine.ai.bindings import MODEL_CONNECTION_REVOKED, ConnectionRevokedError
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved
from dlightrag.engine.runtime.settlements import InventoryPathRecord
from tests.support.answer_driver import (
    ANSWER_PROFILE,
    ROOMY_PROFILE,
    SESSION_ID,
    ScriptedRetrieval,
    answer_world,
)
from tests.support.evidence import admission
from tests.support.in_memory_session_repository import MemoryAgentSessionRepository
from tests.support.plans import fast_run_plan
from tests.support.session_turns import commit_turn
from tests.support.workspace_store import InMemoryWorkspaceStore
from tests.unit.conftest import answer_image_policy
from tests.unit.test_answer_goldens import harbor_retrieval

_SESSION = SessionId.new()
_PROFILE = ModelProfile(context_window_tokens=1_000_000)
_CHUNK = {
    "chunk_id": "c1",
    "content": "The harbor logged 412 vessel calls.",
    "reference_id": "1",
    "file_path": "log.pdf",
    "_workspace": "default",
    "_evidence_key": "search_knowledge_base:c1",
    "metadata": {
        "source_type": "corpus",
        "source_uri": "corpus://log.pdf",
        "source_download_locator": "/srv/private/log.pdf",
        "title": "log.pdf",
    },
}


def _user(content: str) -> UserMessageEntry:
    return UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=_SESSION,
        timestamp=datetime.datetime.now(datetime.UTC),
        content=content,
    )


def _assistant(content: str) -> AssistantMessageEntry:
    return AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=_SESSION,
        timestamp=datetime.datetime.now(datetime.UTC),
        content=content,
        stop_reason="stop",
    )


# ----------------------------------------------------------------------
# What the evidence record keeps
# ----------------------------------------------------------------------


def test_the_evidence_record_restores_the_ledger_and_the_traces_it_was_written_with() -> None:
    ledger = EvidenceLedger()
    ledger.add(admission([_CHUNK]))
    packed = PackedEvidence(ledger, {"retrieval": "ok", "answer_input_tokens": 12})

    restored = PackedEvidence.restored(packed.record())

    assert restored.trace == packed.trace
    assert [p.chunk_id for p in restored.ledger.passages] == [p.chunk_id for p in ledger.passages]
    # The restored evidence backs the very same answer.
    answer = "The harbor logged 412 vessel calls [1-1]."
    assert (
        finalize_answer(answer, restored.ledger.items).answer
        == finalize_answer(answer, ledger.items).answer
    )


@pytest.mark.parametrize(
    "answer",
    [
        "The harbor logged 412 vessel calls [1-1].",
        "Dredging ended in February [9-9].",
        "Both [1-1] and a missing [2-1] and a range [1-1][1-1].",
        "No citation at all.",
    ],
)
def test_finalizing_an_answer_the_session_already_holds_changes_nothing(answer: str) -> None:
    """The Session keeps the answer as the Run settles it, and the Run finalizes what it holds."""
    ledger = EvidenceLedger()
    ledger.add(admission([_CHUNK]))

    once = finalize_answer(answer, ledger.items)
    twice = finalize_answer(once.answer, ledger.items)

    assert twice.answer == once.answer
    assert twice.sources == once.sources


# ----------------------------------------------------------------------
# The effects themselves
# ----------------------------------------------------------------------


def _effects(
    *,
    complete: Any = None,
    packed: PackedEvidence | None = None,
    session: Any = None,
    targets: tuple[HistoryProjectionTarget, ...] = (),
    compaction: Any = None,
    workspace_store: Any = None,
) -> FastRuntimeEffects:
    async def unused(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("not used by this test")

    answer = FastAnswer(
        composer=FastComposer(image_policy=answer_image_policy(), model_profile=_PROFILE),
        complete=complete or unused,
        retrieve=unused,
        targets=targets,
        model_profile=_PROFILE,
        query_images=None,
        image_budget=None,
    )
    effects = FastRuntimeEffects(
        query="how many calls?",
        session=session or _session(),
        answer=answer,
        lane_id=LaneId.main(),
        evidence=cast(Any, SimpleNamespace(load_latest_evidence=AsyncMock(return_value=None))),
        caller_history=None,
        memory_text="",
        hydrate=lambda _messages: None,
        compaction=compaction or cast(Any, MagicMock()),
        workspace_store=workspace_store,
        compaction_profile=_PROFILE,
    )
    effects._packed = packed
    return effects


def _session() -> Any:
    session = MagicMock()
    for method in ("check_cancelled", "enter_phase", "emit_token"):
        setattr(session, method, AsyncMock())
    return session


_PLAN = fast_run_plan()
_CONTEXT = cast(
    Any,
    SimpleNamespace(
        session_id=_SESSION,
        meta=SimpleNamespace(
            plan_digest=_PLAN.digest, plan_json=_PLAN.canonical_json(), answer_shape="fast"
        ),
        snapshot=SimpleNamespace(active_projection=None),
        operation_id="op",
        state=SimpleNamespace(turn_count=0),
    ),
)
_REQUEST = cast(Any, SimpleNamespace(messages=[{"role": "user", "content": "q"}], max_tokens=None))


@pytest.mark.parametrize(
    ("raised", "provider", "expected"),
    [
        (SessionLeaseLostError(_SESSION.value), False, SessionLeaseLostError),
        (AgentOperationCancelled(RuntimeError("stop")), False, AgentOperationCancelled),
        (RunCancellationObserved(), False, AgentOperationCancelled),
        (LeaseLostError(), False, SessionLeaseLostError),
        (TransientDependencyError("corpus_storage", "down"), False, TransientDependencyError),
        (ProviderContextOverflow(), True, ProviderContextOverflow),
    ],
)
def test_what_the_kernel_already_gives_a_meaning_keeps_it(
    raised: Exception, provider: bool, expected: type[Exception]
) -> None:
    typed = _effects()._typed(raised, _CONTEXT, provider=provider)

    assert isinstance(typed, expected)


def test_a_revoked_connection_ends_the_operation_as_revoked_and_not_as_a_fault() -> None:
    typed = _effects()._typed(ConnectionRevokedError("rotated"), _CONTEXT, provider=True)

    assert isinstance(typed, OperationEffectFailed)
    assert typed.kind == MODEL_CONNECTION_REVOKED


def test_a_model_call_that_failed_for_a_transient_reason_is_a_retryable_attempt() -> None:
    """Fast asks its model once: the kernel defers the Run rather than asking twice."""
    typed = _effects()._typed(
        TransientDependencyError("providers", "the provider is down"), _CONTEXT, provider=True
    )

    assert isinstance(typed, TransientDependencyError) and typed.component == "providers"
    import httpx

    typed = _effects()._typed(httpx.ConnectError("refused"), _CONTEXT, provider=True)

    assert isinstance(typed, ProviderAttemptFailed) and typed.retryable


def test_a_transient_failure_before_the_model_is_a_dependency_outage_to_defer_on() -> None:
    import httpx

    typed = _effects()._typed(httpx.ConnectError("refused"), _CONTEXT, provider=False)

    assert isinstance(typed, TransientDependencyError)


@pytest.mark.parametrize(
    ("raised", "kind"),
    [
        (RuntimeError("the retrieval backend is down"), ANSWER_STREAM_FAILED),
        (RunInputOverflowError("too much to send"), ANSWER_INPUT_OVERFLOW),
    ],
)
def test_any_other_failure_ends_the_operation_with_the_public_kind_and_message(
    raised: Exception, kind: str
) -> None:
    """The Answer fails as it always has, and the Session is not faulted by it."""
    typed = _effects()._typed(raised, _CONTEXT)

    assert isinstance(typed, OperationEffectFailed) and typed.kind == "answer_failed"
    failure = json.loads(typed.detail)
    assert failure["kind"] == kind
    # What the backend said is for the operator's logs, not the client's screen.
    assert "backend is down" not in failure["message"]


# ----------------------------------------------------------------------
# The model call
# ----------------------------------------------------------------------


async def _call(effects: FastRuntimeEffects) -> Any:
    return await effects.call_provider(_CONTEXT, _REQUEST, None, None)


def _stream(*parts: str) -> Any:
    async def complete(**_kwargs: Any) -> AsyncIterator[str]:
        async def tokens() -> AsyncIterator[str]:
            for part in parts:
                yield part

        return tokens()

    return complete


async def test_an_answer_with_nothing_admitted_says_first_that_it_is_general_knowledge() -> None:
    session = _session()
    effects = _effects(
        complete=_stream("Dredging runs in winter."),
        packed=PackedEvidence(EvidenceLedger(), {}),
        session=session,
    )

    turn = await _call(effects)

    emitted = [call.args[0] for call in session.emit_token.await_args_list]
    assert emitted[0].startswith(NO_CONTEXT_DISCLAIMER)
    assert turn.text.startswith(NO_CONTEXT_DISCLAIMER)
    assert turn.stop_reason == "stop" and turn.tool_calls == ()


async def test_the_answer_the_session_keeps_has_the_citations_the_evidence_backs() -> None:
    ledger = EvidenceLedger()
    ledger.add(admission([_CHUNK]))
    effects = _effects(
        complete=_stream("Calls: 412 [1-1], ", "and a claim nothing backs [9-9]."),
        packed=PackedEvidence(ledger, {}),
    )

    turn = await _call(effects)

    assert "[9-9]" not in turn.text
    assert "412" in turn.text


async def test_a_cancelled_answer_lets_go_of_its_model_stream() -> None:
    """The scheduler's slot is held until the stream is closed, so cancelling must close it."""
    closed = asyncio.Event()

    async def complete(**_kwargs: Any) -> AsyncIterator[str]:
        async def tokens() -> AsyncIterator[str]:
            try:
                yield "first"
                yield "second"
            finally:
                closed.set()

        return tokens()

    session = _session()
    session.emit_token = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    effects = _effects(
        complete=complete, packed=PackedEvidence(EvidenceLedger(), {}), session=session
    )

    with pytest.raises(asyncio.CancelledError):
        await _call(effects)

    assert closed.is_set()


async def test_a_context_overflow_the_provider_reports_is_handed_to_the_kernel_to_compact() -> None:
    async def complete(**_kwargs: Any) -> AsyncIterator[str]:
        raise RuntimeError("prompt is too long: 250000 tokens > 200000 maximum")

    effects = _effects(complete=complete, packed=PackedEvidence(EvidenceLedger(), {}))

    with pytest.raises(ProviderContextOverflow):
        await _call(effects)


# ----------------------------------------------------------------------
# Compaction, as a whole Run does it
# ----------------------------------------------------------------------


async def _compacted_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Any, CompactionEntry]:
    """The Run that compacts four earlier turns before it retrieves, and the entry it wrote."""
    notes = " ".join(
        f"Note {n}: the harbor ledger entry for berth {n} was reconciled." for n in range(1, 170)
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            *[notes] * 4,
            "## Goal\nKeep the berth reconciliation notes.\n\n## Progress\nThe first note was read.",
            "The ledger shows 412 vessel calls [1-1].",
        ],
        profile=ROOMY_PROFILE,
    )
    for turn in range(1, 5):
        await world.run(
            f"Read out the berth notes, part {turn}.", run_id=f"run-{turn}", record=False
        )
    world.profile = ANSWER_PROFILE
    record = await world.run("How many vessel calls did the harbor log?", run_id="run-5")
    snapshot = await world.repository.load(SessionId(SESSION_ID))
    [entry] = [
        entry
        for entry in snapshot.tree.ancestry(LaneId.main())
        if isinstance(entry, CompactionEntry)
    ]
    return record, entry


async def test_a_compaction_entry_states_the_summarizer_call_that_wrote_its_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fast summarizes on the query role, as it answers on it, under the Plan of its Run."""
    _, entry = await _compacted_run(monkeypatch, tmp_path)

    assert entry.call is not None
    assert entry.call["model"]["role"] == "query"
    assert entry.call["plan_digest"] == fast_run_plan().digest
    assert entry.summary is not None
    assert "Keep the berth reconciliation notes." in entry.summary


async def test_a_compaction_is_told_the_notes_the_workspace_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The summary is asked to carry the notes the Run's workspace holds, so a later turn still
    names what it may re-read."""
    asked: dict[str, Any] = {}

    class Coordinator:
        async def prepare(self, _snapshot: Any, **kwargs: Any) -> Any:
            asked.update(kwargs)
            raise RuntimeError("the summary is not what this test is about")

    workspace_store = InMemoryWorkspaceStore()
    workspace_store.inventory = [
        InventoryPathRecord(
            relative_path="notes/plan.md",
            entry_type="file",
            size_bytes=1_240,
            content_digest="d" * 64,
        )
    ]
    monkeypatch.setattr(
        "dlightrag.application.answer.fast.effects.fast_history", lambda *_a, **_k: PriorTurns()
    )
    effects = _effects(
        targets=(
            HistoryProjectionTarget(
                "fast_generation",
                _PROFILE,
                lambda messages, projected_summary="": 100,
                proactive_compaction=True,
                require_full_dynamic_reserve=True,
            ),
        ),
        compaction=Coordinator(),
        workspace_store=workspace_store,
    )
    context = SimpleNamespace(snapshot=SimpleNamespace(active_projection=None), session_id=_SESSION)

    with pytest.raises(RuntimeError):
        await effects.compact(cast(Any, context), 1)

    assert asked["run_notes"] == [
        "[note] notes/plan.md (1240 bytes) — re-read with read(path='notes/plan.md') before a step "
        "that needs a value this summary does not state"
    ]


# ----------------------------------------------------------------------
# Failures never reach the kernel as a fault (item 6) and overflow ends cleanly (item 2)
# ----------------------------------------------------------------------


@pytest.mark.usefixtures("no_history")
async def test_a_cancellation_passes_through_every_effect_untouched() -> None:
    async def retrieve(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError

    effects = _effects()
    effects._answer = replace(effects._answer, retrieve=retrieve)

    with pytest.raises(asyncio.CancelledError):
        await effects.assemble_request(_CONTEXT)


@pytest.mark.usefixtures("no_history")
async def test_a_record_that_cannot_be_written_ends_the_operation_and_not_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def retrieve(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            contexts={"chunks": [], "entities": [], "relationships": []}, trace={}
        )

    def cannot_write(_self: PackedEvidence) -> bytes:
        raise ValueError("the record is not JSON")

    monkeypatch.setattr(
        "dlightrag.application.answer.fast.effects.fast_history", lambda *_a, **_k: PriorTurns()
    )
    monkeypatch.setattr(PackedEvidence, "record", cannot_write)
    effects = _effects()
    effects._answer = replace(effects._answer, retrieve=retrieve)

    with pytest.raises(OperationEffectFailed) as raised:
        await effects.assemble_request(_CONTEXT)

    assert raised.value.kind == "answer_failed"
    assert json.loads(raised.value.detail)["kind"] == ANSWER_STREAM_FAILED


async def test_a_request_committed_without_its_evidence_fails_the_answer_not_the_runtime() -> None:
    with pytest.raises(OperationEffectFailed) as raised:
        await _effects().packed_evidence(_SESSION)

    assert raised.value.kind == "answer_failed"
    assert json.loads(raised.value.detail)["message"] == "Answer run failed."


def _unavailable(*, overflowed: bool) -> FastRuntimeEffects:
    class Coordinator:
        async def prepare(self, _snapshot: Any, **_kwargs: Any) -> Any:
            raise CompactionUnavailable("no complete exchanges to summarize")

    effects = _effects(
        targets=(
            HistoryProjectionTarget(
                "fast_generation",
                _PROFILE,
                lambda messages, projected_summary="": 100,
                proactive_compaction=True,
                require_full_dynamic_reserve=True,
            ),
        ),
        compaction=Coordinator(),
    )
    if overflowed:
        effects._overflow = RuntimeError("prompt is too long: 250000 tokens > 200000 maximum")
    return effects


@pytest.fixture(autouse=False)
def no_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dlightrag.application.answer.fast.effects.fast_history", lambda *_a, **_k: PriorTurns()
    )


@pytest.mark.usefixtures("no_history")
async def test_nothing_to_compact_is_tried_again_with_a_shorter_tail_before_it_is_given_up() -> (
    None
):
    """A tail the policy halves can leave a complete exchange to summarize, so the kernel asks."""
    with pytest.raises(RuntimeError, match="attempt 1 .*CompactionUnavailable"):
        await _unavailable(overflowed=True).compact(_CONTEXT, 1)


@pytest.mark.usefixtures("no_history")
async def test_an_overflow_with_nothing_left_to_compact_ends_as_the_overflow_it_was() -> None:
    """Not as a compaction that failed: there was nothing to compact, even on a first turn."""
    effects = _unavailable(overflowed=True)
    limit = _PLAN.compaction_attempt_limit

    with pytest.raises(OperationEffectFailed) as raised:
        await effects.compact(_CONTEXT, limit)

    assert raised.value.kind == "answer_failed"
    assert json.loads(raised.value.detail) == {
        "kind": ANSWER_STREAM_FAILED,
        "message": "Answer run failed.",
    }


@pytest.mark.usefixtures("no_history")
async def test_a_history_over_the_trigger_that_cannot_shrink_goes_on_as_it_is() -> None:
    result = await _unavailable(overflowed=False).compact(_CONTEXT, _PLAN.compaction_attempt_limit)

    assert result.entry is None and result.declined == "no complete exchanges to summarize"


@pytest.mark.usefixtures("no_history")
async def test_every_attempts_reason_is_kept_on_the_failure_and_bounded() -> None:
    class Coordinator:
        async def prepare(self, _snapshot: Any, **_kwargs: Any) -> Any:
            raise ValueError("the summary named a secret " + "x" * 500)

    effects = _effects(
        targets=(
            HistoryProjectionTarget(
                "fast_generation",
                _PROFILE,
                lambda messages, projected_summary="": 100,
                proactive_compaction=True,
                require_full_dynamic_reserve=True,
            ),
        ),
        compaction=Coordinator(),
    )
    with pytest.raises(RuntimeError):
        await effects.compact(_CONTEXT, 1)
    with pytest.raises(RuntimeError) as raised:
        await effects.compact(_CONTEXT, 2)

    message = str(raised.value)
    assert (
        message.startswith("attempt 1 (ValueError): ") and "; attempt 2 (ValueError): " in message
    )
    assert len(message) < 700


# ----------------------------------------------------------------------
# What Fast compacts for, and what its summary carries
# ----------------------------------------------------------------------


def _target(name: str, measure_input: Any) -> HistoryProjectionTarget:
    return HistoryProjectionTarget(
        name,
        _PROFILE,
        measure_input,
        proactive_compaction=True,
        require_full_dynamic_reserve=True,
    )


@pytest.mark.usefixtures("no_history")
@pytest.mark.parametrize(
    ("planner_tokens", "generation_tokens", "compacts"),
    [(10**9, 1, True), (1, 10**9, True), (1, 1, False)],
    ids=["planner_alone", "generation_alone", "both_fit"],
)
async def test_either_call_fast_reaches_can_send_it_to_compact_first(
    planner_tokens: int, generation_tokens: int, compacts: bool
) -> None:
    async def retrieve(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            contexts={"chunks": [], "entities": [], "relationships": []}, trace={}
        )

    effects = _effects(
        targets=(
            _target("fast_planner", lambda messages, projected_summary="": planner_tokens),
            _target("fast_generation", lambda messages, projected_summary="": generation_tokens),
        )
    )
    effects._answer = replace(effects._answer, retrieve=retrieve)

    assembled = await effects.assemble_request(_CONTEXT)
    declined = await effects.assemble_request(_CONTEXT, compaction_declined=True)

    assert isinstance(assembled, CompactionRequired) is compacts
    assert not isinstance(declined, CompactionRequired)


async def test_a_fast_summary_names_the_notes_and_no_handles_a_fast_run_never_held() -> None:
    """The summary carries the notes the workspace holds (the one thing Fast can name) and no
    handle to re-read what Fast never read: ADR 0020 gives its compaction nothing else to say."""
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    await commit_turn(repository, session_id, "old question " * 200, "old answer " * 200)
    await commit_turn(repository, session_id, "the question being answered")

    async def summarize(**_kwargs: Any) -> AsyncIterator[str]:
        yield "## Goal\nKeep working from the notes."

    workspace_store = InMemoryWorkspaceStore()
    workspace_store.inventory = [
        InventoryPathRecord(
            relative_path="notes/plan.md",
            entry_type="file",
            size_bytes=1_240,
            content_digest="d" * 64,
        )
    ]
    effects = _effects(
        targets=(_target("fast_generation", lambda messages, projected_summary="": 100),),
        compaction=CompactionCoordinator(
            model_profile=_PROFILE,
            context_policy=CONTEXT_POLICY,
            stream_model=summarize,
            exchange_starts_func=host_turn_starts,
            count_open_question=False,
        ),
        workspace_store=workspace_store,
    )
    context = SimpleNamespace(
        snapshot=await repository.load(session_id),
        session_id=session_id,
        meta=_CONTEXT.meta,
    )

    # A shorter tail than the first attempt's, as the kernel asks for when that kept everything.
    result = await effects.compact(cast(Any, context), 8)

    assert result.entry is not None and result.entry.summary is not None
    summary = CompactionSummary.from_canonical_json(result.entry.summary)
    assert summary.run_notes is not None and "notes/plan.md" in summary.run_notes[0]
    assert summary.durable_handles is None


async def test_an_overflow_on_a_first_turn_ends_as_the_overflow_and_not_as_a_compaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """There is no history to summarize, so compaction cannot help, and saying it failed misleads."""

    def overflow(_request: Any) -> str:
        raise RuntimeError("prompt is too long: 250000 tokens > 200000 maximum")

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[overflow],
    )

    record = await world.run(
        "How many vessel calls did the harbor log?",
        run_id="run-1",
        fails=True,
        observe_session=True,
    )

    assert record.outcome == f"failed:{ANSWER_STREAM_FAILED}"
    assert record.session is not None
    assert record.session["faulted"] is False and record.session["lane_free"] is True
    # Nothing was summarized: the one model call is the one that was refused.
    assert sum(len(requests) for requests in record.requests.values()) == 1
