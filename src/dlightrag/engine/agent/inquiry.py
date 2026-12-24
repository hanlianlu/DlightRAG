# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One question with a typed answer, put to a model on the harness's own loop (ADR 0135).

Code that works where there is no Run sometimes needs a judgement: which company a contract names,
on which page a report prints a table. It asks an inquiry, and the Agent Session runtime drives it
as it drives a Run: the same turns and Tool batches, the same retries of a provider, the same guard
against repeated calls, the same ceiling that ends in a turn with the Tools off. The Session is held
in memory and gone with the answer. An inquiry is nothing durable, has no owner, and holds no
Module, Skill or environment; a caller that wants to pay for a turn once keeps what the model
replied, by wrapping the model it asks.

The answer has a shape, which goes with every request, and a check, which is the caller's. Neither
is left to the provider: one may show its model the schema without holding the reply to it while a
Tool can be called, and no schema says whether a quote is in the document. So the reply is validated
here, and one that does not fit, or that the check refuses, goes back to the model with the reason
as the next message of the same Session. What was said before stays word for word at the front of
the next request, where a provider's prompt cache finds it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, ValidationError

from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import AssistantMessageEntry
from dlightrag.engine.agent.session.fold import fold_entries
from dlightrag.engine.agent.session.ids import AttemptId, LaneId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    OperationCompleted,
    OperationFailed,
    ReadyForProvider,
    TerminalFailureKind,
    ToolBatchItem,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.provider_failures import provider_failure
from dlightrag.engine.agent.session.registers import RequestSnapshot
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AgentSessionRuntime,
    AgentSessionRuntimeError,
    AssembledRequest,
    CompactionResult,
    EventSink,
    OperationView,
    RuntimeContext,
    ToolEffectResult,
)
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    SourceOrder,
    ToolModelFunc,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.structured import StructuredOutput

#: The turns a question has by default. The turn that answers is one of them.
MAX_TURNS = 10
#: How often an answer that could not be taken goes back to the model.
REPAIRS = 2

#: The holder of an inquiry's Session and the role its requests state.
_INQUIRY = "inquiry"
#: How many of a reply's mismatches with its schema the model is told of.
_MISMATCHES = 5

#: The ends of an Operation where the provider had the last word. Nothing was learned of the question.
_NOT_ASKED: frozenset[TerminalFailureKind] = frozenset(
    {"provider_unavailable", "provider_invalid", "provider_context_overflow"}
)
#: The ends where the model had its turns and gave no answer.
_NOT_ANSWERED: frozenset[TerminalFailureKind] = frozenset(
    {"turn_budget_exhausted", "repeated_call_loop", "output_truncated"}
)


class InquiryUnanswered(Exception):
    """The model was asked and gave no answer that could be taken; the text says why."""


class InquiryFailed(Exception):
    """The provider refused a request, or replied with no valid turn; the text says which.

    The question stands as it was. A provider that is only unavailable for now is a
    ``ProviderUnavailableError`` instead, once the runtime's own retry of it is spent.
    """


async def inquire[AnswerT: BaseModel, SettledT](
    model: ToolModelFunc,
    *,
    system: str,
    question: str,
    answer: type[AnswerT],
    settle: Callable[[AnswerT], SettledT],
    tools: Sequence[AgentTool] = (),
    max_turns: int = MAX_TURNS,
    max_tokens: int | None = None,
    repairs: int = REPAIRS,
) -> SettledT:
    """What ``settle`` makes of the model's answer to ``question``.

    ``answer`` is the shape of the reply, a JSON object. ``settle`` turns one into the caller's value,
    or raises ``ValueError`` with the reason it cannot, which the model is told; it may answer again
    ``repairs`` times. The model may call ``tools`` before it answers, several in one turn.
    ``max_turns`` bounds the turns that may look something up: one that still calls a Tool on the
    last of them is given a closing turn without Tools, and each repair has a turn, and a closing one
    where it calls a Tool again, so a question makes at most ``max_turns + 1 + 2 * repairs`` requests,
    a provider's retries aside. A Tool that raises is a failed call whose text the model reads.
    ``max_tokens`` is the room of each reply.

    Raises :class:`InquiryUnanswered` where no answer could be taken, and :class:`InquiryFailed` or
    ``ProviderUnavailableError`` where the question could not be put. A ``model`` that raises
    ``AgentOperationCancelled`` ends the inquiry with it, unretried: its host will not have it called
    any more.
    """
    session_id, lane_id = SessionId.new(), LaneId.main()
    repository = MemoryAgentSessionRepository[None]()
    effects = _InquiryEffects(
        model,
        system=system,
        tools=tools,
        output=StructuredOutput(name=answer.__name__, schema=answer),
        max_tokens=max_tokens,
    )
    plan = AgentRunPlan.from_tools(tools, model_role=_INQUIRY, context_policy_revision=_INQUIRY)
    said, turns_left, refused = question, max_turns, ""
    for attempt in range(repairs + 1):
        runtime = AgentSessionRuntime(
            repository=repository,
            effects=effects,
            tools=tools,
            fencing_epoch=1,
            holder=_INQUIRY,
            max_turns=max(1, turns_left),
        )
        accepted = await runtime.accept(
            session_id=session_id,
            lane_id=lane_id,
            idempotency_key=f"{session_id.value}:{attempt}",
            content=said,
            plan=plan,
        )
        view = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
        reply, turns = _last_reply(view)
        try:
            return settle(_fitted(reply, answer))
        except ValueError as error:
            refused = str(error)
        turns_left -= turns
        said = f"That answer could not be taken: {refused}\nPut it right and answer again."
    raise InquiryUnanswered(refused)


def _last_reply(view: OperationView) -> tuple[AssistantMessageEntry, int]:
    """The reply an Operation ended with and the turns it took, or the exception that says why none."""
    state = view.state
    if isinstance(state, OperationCompleted):
        for entry in reversed(view.context.snapshot.entries):
            if isinstance(entry, AssistantMessageEntry) and (
                entry.entry_id == state.assistant_entry_id
            ):
                return entry, state.turn_count
    if isinstance(state, OperationFailed):
        if state.kind in _NOT_ASKED:
            raise InquiryFailed(state.detail)
        if state.kind in _NOT_ANSWERED:
            raise InquiryUnanswered(state.detail)
        raise AgentSessionRuntimeError(f"an inquiry failed ({state.kind}): {state.detail}")
    raise AgentSessionRuntimeError(f"an inquiry ended with no reply ({state.state_type})")


def _fitted[AnswerT: BaseModel](reply: AssistantMessageEntry, answer: type[AnswerT]) -> AnswerT:
    """The reply in the shape asked for, or ``ValueError`` that says what does not fit.

    Prose or a code fence around the object is let pass. The object itself is not repaired: what a
    repair guesses would stand as the model's word, and the model is there to be asked.
    """
    if reply.stop_reason == "length":
        raise ValueError("the reply was cut off at its output limit: answer in fewer words")
    text = reply.content
    start, end = text.find("{"), text.rfind("}")
    try:
        return answer.model_validate_json(text[start : end + 1] if 0 <= start < end else text)
    except ValidationError as error:
        mismatches = [
            f"{'.'.join(map(str, mismatch['loc'])) or 'the reply'}: {mismatch['msg']}"
            for mismatch in error.errors()[:_MISMATCHES]
        ]
        raise ValueError(f"the reply does not fit its schema: {'; '.join(mismatches)}") from None


async def _unwatched(result: ToolResult) -> None:
    """Nobody follows an inquiry while it runs."""


class _InquiryEffects:
    """How an inquiry's turns are made: the Session whole, the model it was given, its Tools."""

    def __init__(
        self,
        model: ToolModelFunc,
        *,
        system: str,
        tools: Sequence[AgentTool],
        output: StructuredOutput,
        max_tokens: int | None,
    ) -> None:
        self._model = model
        self._system = {"role": "system", "content": system}
        self._tools = {tool.name: tool for tool in tools}
        self._output = output
        self._max_tokens = max_tokens

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest:
        state = context.state
        if not isinstance(state, ReadyForProvider):
            raise TypeError("a request is assembled for an Operation that is ready for one")
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=state.turn_count + 1,
                plan_digest=context.meta.plan_digest,
                model_role=_INQUIRY,
                messages=[self._system, *fold_entries(context.snapshot.entries)],
                tools=[asdict(tool.definition) for tool in self._tools.values()],
                tool_choice="none" if state.wrap_up is not None else "auto",
                max_tokens=self._max_tokens,
            )
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
    ) -> AssistantTurn:
        try:
            return await self._model(
                messages=request.messages,
                tools=[tool.definition for tool in self._tools.values()],
                tool_choice="none" if request.tool_choice == "none" else "auto",
                max_tokens=request.max_tokens,
                structured_output=self._output,
            )
        except AgentOperationCancelled:
            raise
        except Exception as exc:
            raise provider_failure(exc) from exc

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[None]:
        if item.intent_id is None:
            raise RuntimeError("executable Tool item lost its IntentId")
        tool = self._tools[item.tool_name]
        result = await tool.execute(
            tool.input_model.model_validate(arguments),
            ToolRuntime(
                call_id=item.call_id,
                tool_name=item.tool_name,
                intent_id=item.intent_id,
                execution_scope=context.session_id.value,
                _update_sink=_unwatched,
                _in_source_order=in_source_order,
            ),
        )
        return ToolEffectResult(
            result=ToolResultEntry(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="failed" if result.is_error else "succeeded",
                parts=result.parts,
            ),
            host_delta=None,
        )

    async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
        return CompactionResult(declined="an inquiry keeps all that was said")


__all__ = [
    "MAX_TURNS",
    "REPAIRS",
    "InquiryFailed",
    "InquiryUnanswered",
    "inquire",
]
