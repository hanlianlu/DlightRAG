# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The loop guard: which calls of a proposed turn repeat the operation's own work, and when
repeating has gone on long enough to end it.

It reads ``AgentToolPlan.repeat_guard`` and ``AgentToolPlan.read_only`` and no Tool name or
argument text. A repeat is refused, not executed:

1. ``"failed_until_mutation"`` (default): an identical retry of a failed call, until a different
   mutating (non-``read_only``) call has succeeded after it, in a later turn or later in its own,
   where the mutating calls run in their order, or an earlier unrefused mutating call in the
   proposed turn itself will run before it. One of its own turn does not count where it is
   proposed again too, so a batch made again as a whole stays refused.
2. ``"until_mutation"`` (e.g. shell commands): an identical retry of a succeeded or failed call,
   until such a mutating call as in 1, or until the Tools have run long enough since the earlier
   call for it to be a check on something that moves by itself.
3. ``"window"`` (e.g. external web search): an identical retry anywhere in the last
   ``_LOOP_GUARD_TURNS`` turns, whatever changed locally.
4. Whatever the guard: a turn that goes round an exact cycle of turns whose results do not change,
   and a read-only call that has stopped returning anything new.

Refusing is all the guard does until ``_LOOP_GUARD_BLOCK_LIMIT`` turns in a row have had every
call refused; the operation is then asked to answer with what it has.

How long the Tools ran is read from the durable entries: a turn's last result's timestamp minus
its Assistant entry's. The model's own time never counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import takewhile
from typing import Literal

from dlightrag.engine.agent.session.effects import ToolResultOutcome, canonical_json
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    ControlMessageEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.tool_content import ToolTextPart
from dlightrag.engine.agent.tools.contracts import RepeatGuard
from dlightrag.engine.ai.messages import ToolCall

#: Turns an identical call is looked for in.
_LOOP_GUARD_TURNS = 6
#: Turns in a row with every call refused before the operation is made to answer. The window above
#: includes refused turns, so without a limit a model that re-issues a call (or alternates between a
#: few) is refused for ever.
_LOOP_GUARD_BLOCK_LIMIT = 3
#: Longest cycle looked for, in turns.
_CYCLE_MAX_PERIOD = 4
#: Rounds with unchanged results at which a cycle is refused: of one turn or of several, when every
#: Tool in it is read-only or guarded, and when it holds a Tool that is neither.
_CYCLE_READ_ONLY_PERIOD1_REPEATS = 4
_CYCLE_READ_ONLY_MULTI_REPEATS = 3
_CYCLE_MUTATING_PERIOD1_REPEATS = 6
_CYCLE_MUTATING_MULTI_REPEATS = 4
#: The same for a cycle that is waiting: the Tools of its last executed round ran a while.
_CYCLE_WAITING_REPEATS = 12
#: Tool time that makes looking again a wait, not a repeat.
_POLL_SECONDS = 10.0
#: Consecutive read-only turns inspected for stagnation (cycling over reads already seen), and the
#: ratio of distinct observations to calls at or under which they have stagnated.
_STAGNATION_WINDOW_TURNS = 16
_STAGNATION_MAX_DISTINCT_RATIO = 0.35

type RefusalReason = Literal["returned", "failed", "stagnated", "cycle"]
type _EffectiveOutcome = ToolResultOutcome | Literal["review_returned"]
type _Signature = tuple[str, str]
#: What one executed call was observed to return: its outcome and content.
type _Observation = tuple[object, ...]


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why one proposed call is not executed, and what the model is told."""

    reason: RefusalReason
    message: str


@dataclass(frozen=True, slots=True)
class GuardVerdict:
    """The refused calls of one proposed turn, by call id, and, once refusing has not helped,
    why the operation must answer now."""

    refusals: Mapping[str, Refusal]
    wrap_up: str = ""


@dataclass(frozen=True, slots=True)
class _Turn:
    """One earlier Assistant turn of the operation, with what its own calls came to."""

    calls: tuple[ToolCall, ...]
    outcomes: tuple[_EffectiveOutcome | None, ...]
    observations: tuple[_Observation | None, ...]
    #: How long its Tools ran.
    seconds: float

    @property
    def signatures(self) -> tuple[_Signature, ...]:
        return tuple(_signature(call) for call in self.calls)

    @property
    def refused(self) -> bool:
        """Every call was refused, so the turn ran nothing and observed nothing."""
        return bool(self.calls) and all(outcome == "repeated_call" for outcome in self.outcomes)


@dataclass(frozen=True, slots=True)
class _Cycle:
    """A turn cycle the proposed turn would go round again."""

    period: int
    rounds: int
    tools: str

    @property
    def description(self) -> str:
        return (
            f"a repeating {self.period}-turn tool cycle ({self.tools}) that has come round "
            f"at least {self.rounds} times with identical arguments and unchanged results"
        )

    def refusal(self, tool_name: str) -> Refusal:
        return Refusal(
            "cycle",
            f'Tool "{tool_name}" was not executed: this continues {self.description}. Change the '
            "arguments or the source, act on what you already know, or answer. If you are waiting "
            "for something outside, let more time pass between checks.",
        )


def judge_turn(
    ancestry: Sequence[SessionEntry],
    calls: Sequence[ToolCall],
    *,
    read_only_tools: frozenset[str],
    repeat_guards: Mapping[str, RepeatGuard],
    executable_call_ids: frozenset[str] | None = None,
) -> GuardVerdict:
    """Judge the calls of a turn the model proposes against the operation that led to it."""
    turns = _operation_turns(ancestry)
    if not calls or not turns:
        return GuardVerdict({})
    refusals = _identical_refusals(
        turns,
        calls,
        read_only_tools=read_only_tools,
        repeat_guards=repeat_guards,
        executable_call_ids=executable_call_ids,
    )
    for call_id, refusal in _stagnation_refusals(turns, calls, read_only_tools).items():
        refusals.setdefault(call_id, refusal)
    guarded = frozenset(
        name for name, guard in repeat_guards.items() if guard != "failed_until_mutation"
    )
    cycle = _cycle(turns, calls, read_only_or_guarded=read_only_tools | guarded)
    if cycle is not None:
        refusals |= {call.id: cycle.refusal(call.name) for call in calls}
    if not all(call.id in refusals for call in calls):
        return GuardVerdict(refusals)
    refused_in_a_row = sum(1 for _ in takewhile(lambda turn: turn.refused, reversed(turns)))
    if refused_in_a_row < _LOOP_GUARD_BLOCK_LIMIT:
        return GuardVerdict(refusals)
    why = (
        cycle.description
        if cycle is not None
        else "the model kept re-issuing calls it had already made, alone or alternating between "
        "several, so every retry was a duplicate and not new evidence"
    )
    return GuardVerdict(
        refusals, wrap_up=f"{refused_in_a_row} turns in a row were refused as repeats: {why}."
    )


def _operation_turns(ancestry: Sequence[SessionEntry]) -> list[_Turn]:
    """The Assistant turns since the latest User or Control message, oldest first."""
    start = next(
        (
            index + 1
            for index in range(len(ancestry) - 1, -1, -1)
            if isinstance(ancestry[index], UserMessageEntry | ControlMessageEntry)
        ),
        0,
    )
    settled: list[tuple[AssistantMessageEntry, dict[str, ToolResultMessageEntry]]] = []
    for entry in ancestry[start:]:
        if isinstance(entry, AssistantMessageEntry):
            settled.append((entry, {}))
        elif isinstance(entry, ToolResultMessageEntry) and settled:
            settled[-1][1][entry.result.call_id] = entry
    return [_turn(assistant, results) for assistant, results in settled]


def _effective_outcome(entry: ToolResultMessageEntry | None) -> _EffectiveOutcome | None:
    if entry is None:
        return None
    if (
        entry.result.outcome == "failed"
        and isinstance(entry.result.facts, Mapping)
        and entry.result.facts.get("review_returned") is True
    ):
        return "review_returned"
    return entry.result.outcome


def _turn(assistant: AssistantMessageEntry, results: Mapping[str, ToolResultMessageEntry]) -> _Turn:
    own = [results.get(call.id) for call in assistant.tool_calls]
    finished = [entry.timestamp for entry in own if entry is not None]
    return _Turn(
        calls=assistant.tool_calls,
        outcomes=tuple(_effective_outcome(entry) for entry in own),
        observations=tuple(None if entry is None else _observation(entry) for entry in own),
        seconds=(max(finished) - assistant.timestamp).total_seconds() if finished else 0.0,
    )


def _signature(call: ToolCall) -> _Signature:
    return (call.name, canonical_json(call.arguments))


def _observation(entry: ToolResultMessageEntry) -> _Observation:
    """One result as something to compare: any changed text or image bytes make it differ.

    Refusals compare equal whatever they say, so their wording never looks like progress.
    """
    if entry.result.outcome == "repeated_call":
        return ("repeated_call",)
    return (
        entry.result.outcome,
        *(
            part.text
            if isinstance(part, ToolTextPart)
            else (part.content_digest, part.media_type, part.size_bytes)
            for part in entry.result.parts
        ),
    )


def _identical_refusals(
    turns: Sequence[_Turn],
    calls: Sequence[ToolCall],
    *,
    read_only_tools: frozenset[str],
    repeat_guards: Mapping[str, RepeatGuard],
    executable_call_ids: frozenset[str] | None = None,
) -> dict[str, Refusal]:
    refusals: dict[str, Refusal] = {}
    window = turns[-_LOOP_GUARD_TURNS:]
    proposed = frozenset(map(_signature, calls))
    preceding_mutations: list[tuple[int, _Signature]] = []
    last_allowed: dict[_Signature, int] = {}
    for index, call in enumerate(calls):
        sig = _signature(call)
        guard = repeat_guards.get(call.name, "failed_until_mutation")
        after_last = last_allowed.get(sig, -1)
        later_mutations = tuple(m for pos, m in preceding_mutations if pos > after_last)
        if after_last >= 0 and (
            guard == "window" or (guard == "until_mutation" and not later_mutations)
        ):
            reason: Literal["returned", "failed"] | None = "returned"
        else:
            reason = _identical_reason(
                window,
                call,
                proposed=proposed,
                preceding_mutations=later_mutations,
                guard=guard,
                read_only_tools=read_only_tools,
            )
        if reason == "failed":
            refusals[call.id] = Refusal(
                reason,
                f'Tool "{call.name}" was not executed: the identical call already failed in recent '
                "turns, and re-issuing it unchanged fails the same way. Change the arguments, use "
                "another source or Tool, or answer without it.",
            )
        elif reason == "returned":
            refusals[call.id] = Refusal(
                reason,
                f'Tool "{call.name}" was not executed: the identical call already returned in '
                "recent turns. Use that result or change the command/query; repeating it cannot "
                "add evidence.",
            )
        else:
            last_allowed[sig] = index
            if (
                call.name in repeat_guards
                and call.name not in read_only_tools
                and not call.argument_error
                and (executable_call_ids is None or call.id in executable_call_ids)
            ):
                preceding_mutations.append((index, sig))
    return refusals


def _identical_reason(
    window: Sequence[_Turn],
    call: ToolCall,
    *,
    proposed: frozenset[_Signature],
    preceding_mutations: Sequence[_Signature],
    guard: RepeatGuard,
    read_only_tools: frozenset[str],
) -> Literal["returned", "failed"] | None:
    """Why ``call`` repeats the latest identical call of ``window`` that was not refused, or
    ``None``. A refusal says nothing about its call, so the call is judged by one that was not.

    A different mutating call that succeeded after that one—or an earlier unrefused mutating call
    in the current turn that was not part of the earlier turn—means local state moves on before
    ``call`` runs, except for a ``"window"`` Tool, whose answer comes from outside. One of the same
    turn counts only where it is not among the ``proposed`` calls: a batch made again as a whole
    says nothing new.
    """
    signature = _signature(call)
    ran_since = 0.0
    for turn in reversed(window):
        ran_since += turn.seconds
        # Last call first, so that what came after an identical call is known when it is met.
        moved_on = False
        for prior, outcome in zip(reversed(turn.calls), reversed(turn.outcomes), strict=True):
            if _signature(prior) == signature:
                if outcome in ("repeated_call", "review_returned") or (
                    outcome != "failed" and guard == "failed_until_mutation"
                ):
                    continue
                prior_sigs = frozenset(turn.signatures)
                same_turn_moved_on = guard != "window" and any(
                    ahead != signature and ahead not in prior_sigs for ahead in preceding_mutations
                )
                if (
                    moved_on
                    or same_turn_moved_on
                    or (guard == "until_mutation" and ran_since >= _POLL_SECONDS)
                ):
                    return None
                return "failed" if outcome == "failed" else "returned"
            if guard != "window" and prior.name not in read_only_tools and outcome == "succeeded":
                moved_on = moved_on or _signature(prior) not in proposed
        if moved_on:
            return None
    return None


def _stagnation_refusals(
    turns: Sequence[_Turn], calls: Sequence[ToolCall], read_only_tools: frozenset[str]
) -> dict[str, Refusal]:
    """Calls already made, in a long stretch of read-only turns that has stopped finding things."""
    if len(turns) < _STAGNATION_WINDOW_TURNS - 1:
        return {}
    window = turns[-(_STAGNATION_WINDOW_TURNS - 1) :]
    if not all(
        turn_calls and all(call.name in read_only_tools for call in turn_calls)
        for turn_calls in (*(turn.calls for turn in window), calls)
    ):
        return {}
    seen: dict[_Signature, list[_Observation | None]] = {}
    observed: set[tuple[_Signature, _Observation | None]] = set()
    made: set[_Signature] = set()
    total = len(calls)
    for turn in window:
        for prior, outcome, observation in zip(
            turn.calls, turn.outcomes, turn.observations, strict=True
        ):
            total += 1
            signature = _signature(prior)
            made.add(signature)
            # A refusal observed nothing; counting it would hide the stagnation once refusals begin.
            if outcome != "repeated_call":
                observed.add((signature, observation))
                seen.setdefault(signature, []).append(observation)
    unmade = sum(1 for call in calls if _signature(call) not in made)
    if (len(observed) + unmade) / total > _STAGNATION_MAX_DISTINCT_RATIO:
        return {}
    refusals: dict[str, Refusal] = {}
    for call in calls:
        signature = _signature(call)
        latest = seen.get(signature, [])[-2:]
        # A call whose last two results differ is still finding something.
        if signature not in made or (len(latest) == 2 and latest[0] != latest[1]):
            continue
        refusals[call.id] = Refusal(
            "stagnated",
            f'Tool "{call.name}" was not executed: the last {_STAGNATION_WINDOW_TURNS} turns '
            "repeated the same read-only calls without making progress. Synthesize the evidence "
            "already gathered, take a different action, or answer the user now.",
        )
    return refusals


def _cycle(
    turns: Sequence[_Turn], calls: Sequence[ToolCall], *, read_only_or_guarded: frozenset[str]
) -> _Cycle | None:
    """The shortest cycle of turns, results unchanged, that the proposed calls go round again.

    A refusal is no observation: refused turns stay part of the cycle's run, but only executed
    turns are counted and compared, so a model that keeps going round is refused every time.
    """
    history = [turn for turn in turns if turn.calls]
    signatures = [turn.signatures for turn in history]
    signatures.append(tuple(_signature(call) for call in calls))
    for period in range(1, _CYCLE_MAX_PERIOD + 1):
        if len(signatures) < period * _CYCLE_READ_ONLY_MULTI_REPEATS:
            break
        pattern = signatures[-period:]
        executed = _executed_in_cycle(history, signatures, period)
        if sum(turn.seconds for _phase, turn in executed[:period]) >= _POLL_SECONDS:
            rounds = _CYCLE_WAITING_REPEATS
        elif all(name in read_only_or_guarded for turn in pattern for name, _args in turn):
            rounds = (
                _CYCLE_READ_ONLY_PERIOD1_REPEATS if period == 1 else _CYCLE_READ_ONLY_MULTI_REPEATS
            )
        else:
            rounds = (
                _CYCLE_MUTATING_PERIOD1_REPEATS if period == 1 else _CYCLE_MUTATING_MULTI_REPEATS
            )
        # The proposed turn completes the last round.
        needed = period * rounds - 1
        if len(executed) < needed or not _unchanged(executed[:needed], period):
            continue
        tools = ", ".join(sorted({name for turn in pattern for name, _args in turn}))
        return _Cycle(period, rounds, tools)
    return None


def _executed_in_cycle(
    history: Sequence[_Turn], signatures: Sequence[tuple[_Signature, ...]], period: int
) -> list[tuple[int, _Turn]]:
    """The executed turns of the unbroken run that repeats the last ``period`` turns, newest first,
    each with its position in the cycle."""
    pattern = signatures[-period:]
    start = len(signatures) - period
    executed: list[tuple[int, _Turn]] = []
    for index in range(len(history) - 1, -1, -1):
        phase = (index - start) % period
        if signatures[index] != pattern[phase]:
            break
        if not history[index].refused:
            executed.append((phase, history[index]))
    return executed


def _unchanged(executed: Sequence[tuple[int, _Turn]], period: int) -> bool:
    """Whether every position of the cycle returned the same complete results each time."""
    for position in range(period):
        results = [turn.observations for phase, turn in executed if phase == position]
        if len(results) < 2 or None in results[0]:
            return False
        if any(result != results[0] for result in results[1:]):
            return False
    return True


__all__ = ["GuardVerdict", "Refusal", "RefusalReason", "judge_turn"]
