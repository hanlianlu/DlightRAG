#!/usr/bin/env python3
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Compare, with the deployed model, every tool declared against tools loaded when wanted (ADR 0137).

Each case is a conversation with canned tool results, run once per arm: ``declared`` declares every
tool, ``loaded`` lists the seldom-used ones and loads them. The Modules and what they declare, the
prompt, reference message and Skill list, the transcript fold, the loader, the model call and the
rule for a call whose definition was not in front of the model are the product's own; no tool is
executed. ``docs/tool-choice-eval.md`` says how to run it and how to read it.

Exit status is 1 when a model request failed, 2 when no case matches or the deployment cannot be
compared, and 0 otherwise: a worse arm does not fail the run, a person reads the table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dlightrag.agent_modules.connections.module import ConnectionsModule
from dlightrag.agent_modules.web_search.tools import web_search_tool
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution.input import child_model_guidance, pin_model_profiles
from dlightrag.application.connections.models import (
    ConnectionsStore,
    McpClientPort,
    McpResourcePort,
    PinnedCatalogue,
    RemoteTool,
)
from dlightrag.application.connections.naming import name_catalogue
from dlightrag.application.connections.service import Connections
from dlightrag.engine.agent.environment.sandbox import EgressProfile
from dlightrag.engine.agent.run.bindings import RunConnectionBinding, split_connection_tool
from dlightrag.engine.agent.run.composer import Composition, Registry, admit, compose
from dlightrag.engine.agent.run.continuation_handles import writes_run_notes
from dlightrag.engine.agent.run.contract import BROWSER, ENVIRONMENT, Door
from dlightrag.engine.agent.run.orchestrator import working_fold
from dlightrag.engine.agent.run.tool_loading import OnDemandTools, load_tools_tool
from dlightrag.engine.agent.session.effects import ToolResultEntry, ToolResultOutcome
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.agent.session.ids import (
    EntryId,
    IntentId,
    OperationId,
    ProjectionId,
    SessionId,
)
from dlightrag.engine.agent.session.projection import (
    CompactionSummary,
    ContextProjection,
    projection_source_digest,
)
from dlightrag.engine.agent.session.registers import RequestSnapshot
from dlightrag.engine.agent.session.runtime import admitted_arguments, unpinned_call_message
from dlightrag.engine.agent.skills import SkillsBundle
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult, ToolRuntime
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.messages import LOAD_TOOLS, AssistantTurn, ToolCall, ToolDefinition
from dlightrag.engine.ai.providers.base import provider_usage_buckets
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.telemetry import safe_log_text
from dlightrag.engine.ai.tokens import declaration_tokens
from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.web_sources.contracts import WebSourceUnavailable

FIXTURES = Path(__file__).resolve().parent / "tool_choice_eval"
ARMS = ("declared", "loaded")
#: A case ends after this many model turns, and is then reported as capped, not as wrong.
MAX_MODEL_TURNS = 10
MAX_CONCURRENCY = 6
#: The clock every case runs at, so a request differs between runs only by what is compared.
BEGAN = datetime(2026, 12, 26, 14, 30, tzinfo=UTC)
NO_OWNER = "tool-choice-eval"
#: What the hundred tools of a made-up server are generated from, beside those written by hand.
NOUNS = (
    "campaign",
    "lead",
    "ticket",
    "quote",
    "product",
    "contract",
    "territory",
    "workflow",
    "segment",
)
VERBS = (
    "list",
    "get",
    "create",
    "update",
    "delete",
    "archive",
    "export",
    "assign",
    "tag",
    "merge",
)
_DEFAULT_RESULT = "Done."
_PLAN_DIGEST = sha256(b"tool-choice-eval").hexdigest()

type Outcome = Literal["right", "wrong", "capped", "skipped", "error"]
#: Which Run a composition is of: one a clock started, and one that loads its tools.
type Runs = Mapping[tuple[bool, bool], Composition]


# --- the cases ---------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Step(_Strict):
    """One thing that must happen: a call of one of ``call``, with arguments that validate and hold
    the values of ``holds``. A tool of a Connection is written ``<label>:<the server's name>``."""

    call: tuple[str, ...] = Field(min_length=1)
    holds: dict[str, Any] = Field(default_factory=dict)


class Turn(_Strict):
    say: str
    steps: tuple[Step, ...] = ()
    #: The conversation goes on with a model that cannot load: both arms declare every tool.
    declare_all: bool = False


class Earlier(_Strict):
    """One thing the Session already holds: the owner's words, a call and its result, or an answer."""

    say: str | None = None
    call: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = _DEFAULT_RESULT
    #: The result is this many copies of ``result``: a long read without a long case file.
    repeat: int = Field(default=1, ge=1)
    answer: str | None = None

    @model_validator(mode="after")
    def _one_thing(self) -> Self:
        if sum(part is not None for part in (self.say, self.call, self.answer)) != 1:
            raise ValueError("an earlier step is one of `say`, `call` or `answer`")
        return self


class Case(_Strict):
    id: str
    group: str
    turns: tuple[Turn, ...] = Field(min_length=1)
    #: The Run was started by a Schedule's clock, not by a person.
    clock: bool = False
    timezone: str | None = "Asia/Shanghai"
    earlier: tuple[Earlier, ...] = ()
    #: The summary of a compaction that covers everything in ``earlier``.
    compacted: dict[str, str] | None = None
    results: dict[str, str] = Field(default_factory=dict)
    #: Every Web search fails, with the product's own words for it.
    search_down: bool = False
    #: Tools whose call makes the case wrong; ``<label>:*`` is every tool of a Connection.
    never: tuple[str, ...] = ()
    #: Asking the user back is right too.
    may_ask: bool = False
    #: No seldom-used tool is to be loaded or called.
    no_load: bool = False


class CaseFile(_Strict):
    #: What tools return in every case of the file that does not say otherwise.
    results: dict[str, str] = Field(default_factory=dict)
    cases: tuple[Case, ...]


def load_cases(directory: Path = FIXTURES) -> list[Case]:
    """The cases of every ``cases*.json`` in the folder, each with its file's shared results."""
    cases: list[Case] = []
    for path in sorted(directory.glob("cases*.json")):
        file = CaseFile.model_validate_json(path.read_text(encoding="utf-8"))
        cases.extend(
            case.model_copy(update={"results": {**file.results, **case.results}})
            for case in file.cases
        )
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("two cases have one id")
    return cases


# --- the made-up Connections -------------------------------------------------------------------


class ServerTool(_Strict):
    name: str
    description: str
    #: Every argument is a required string.
    args: tuple[str, ...] = ()


class Server(_Strict):
    label: str
    instructions: str
    tools: tuple[ServerTool, ...]
    generate_to_a_hundred: bool = False


class ServerFile(_Strict):
    connections: tuple[Server, ...]


def load_servers(path: Path = FIXTURES / "connections.json") -> tuple[Server, ...]:
    return ServerFile.model_validate_json(path.read_text(encoding="utf-8")).connections


def server_tools(server: Server) -> list[RemoteTool]:
    tools = list(server.tools)
    if server.generate_to_a_hundred:
        tools.extend(
            ServerTool(
                name=f"{verb}_{noun}",
                description=f"{verb.capitalize()} {noun} records in {server.label}.",
                args=() if verb == "list" else (f"{noun}_id",),
            )
            for noun in NOUNS
            for verb in VERBS
        )
    return [
        RemoteTool(
            tool.name,
            tool.description,
            {
                "type": "object",
                "properties": {name: {"type": "string"} for name in tool.args},
                "required": list(tool.args),
                "additionalProperties": False,
            },
        )
        for tool in tools
    ]


class _WithMadeUpServers:
    """The owner's own Connections, then the made-up ones, named as a publication names them."""

    def __init__(self, own: ConnectionsStore | None, servers: Sequence[Server]) -> None:
        self._own = own
        self._servers = servers

    async def run_catalogues(self, owner_id: str) -> tuple[PinnedCatalogue, ...]:
        catalogues = [] if self._own is None else list(await self._own.run_catalogues(owner_id))
        for server in self._servers:
            digest = sha256(server.label.encode()).hexdigest()
            tools = name_catalogue(
                server_tools(server),
                label=server.label,
                connection_id=digest[:32],
                others=[tool.local_name for held in catalogues for tool in held.tools],
            )
            catalogues.append(
                PinnedCatalogue(
                    binding=RunConnectionBinding(owner_id, digest[:32], 1, 1, digest),
                    tools=tools,
                    label=server.label,
                    instructions=server.instructions,
                )
            )
        return tuple(catalogues)


def with_made_up_servers(
    own: ConnectionsStore | None,
    *,
    mcp: McpClientPort,
    resources: McpResourcePort,
    cipher: CredentialCipher,
) -> Connections:
    """The product's Connections over the owner's own and the made-up ones. Only binding a Run to
    them is asked of it, which reads the store alone."""
    store = cast(ConnectionsStore, _WithMadeUpServers(own, load_servers()))
    return Connections(store=store, mcp=mcp, resources=resources, cipher=cipher)


# --- what a deployment gives the cases ---------------------------------------------------------


class EvalModel(Protocol):
    async def stream_turn(self, **kwargs: Any) -> AssistantTurn: ...


async def _discard(_value: object) -> None:
    return None


@dataclass(frozen=True)
class Bench:
    """What every case is run with: the Modules, the model, and what a Run is accepted with."""

    modules: Registry
    model: EvalModel
    profile: ModelProfile
    owner_id: str
    skills: SkillsBundle | None
    web_search: bool
    model_guidance: str
    egress: EgressProfile
    #: How many model requests may be in flight.
    gate: asyncio.Semaphore

    async def compose_runs(self) -> Runs:
        """The tools of a Run a person started and of one a clock started, declared and loading."""
        runs: dict[tuple[bool, bool], Composition] = {}
        for clock in (False, True):
            door = Door(
                owner_id=self.owner_id,
                caller=None,
                person_started=not clock,
                web_search=self.web_search,
                model_guidance=self.model_guidance,
                egress=self.egress,
                continuation_kind="scheduled" if clock else None,
            )
            pins = (await admit(self.modules, door)).pins
            for loading in (False, True):
                runs[clock, loading] = compose(self.modules, pins, loading=loading)
        return runs

    def assembler(
        self, composition: Composition, *, query: str, timezone: str | None
    ) -> ContextAssembler:
        """The assembler of one Run of a Session with these tools, as the orchestrator builds it."""
        return ContextAssembler(
            model_profile=self.profile,
            query=query,
            history=PriorTurns(),
            query_images=None,
            resource_manifest=(),
            contributions=()
            if self.skills is None
            else self.skills.context_contributions(
                child=False, workspace=ENVIRONMENT in composition.shape.held
            ),
            system_sections=composition.system_sections(),
            run_notes=writes_run_notes(tool.name for tool in composition.declarations),
            references=composition.reference_texts(),
            began=BEGAN,
            timezone=timezone,
            on_demand=_on_demand(composition),
        )


def _on_demand(composition: Composition) -> OnDemandTools:
    """What a Run of this composition loads when wanted, as the composer and orchestrator read it."""
    return OnDemandTools.among(
        (declaration.definition for declaration in composition.declarations),
        composition.shape.on_demand,
    )


async def _execute(tool: AgentTool, arguments: BaseModel, call_id: str) -> ToolResult:
    runtime = ToolRuntime(
        call_id=call_id,
        tool_name=tool.name,
        intent_id=IntentId.new(),
        execution_scope="tool-choice-eval",
        _update_sink=_discard,
    )
    return await tool.execute(arguments, runtime)


async def _search_down(_request: object) -> Any:
    raise WebSourceUnavailable("search", "search", "no search provider answered")


class Transcript:
    """A Session's entries and active projection, as the product stores them."""

    def __init__(self) -> None:
        self._session_id = SessionId.new()
        self.entries: list[SessionEntry] = []
        self.projection: ContextProjection | None = None

    def _stamp(self) -> dict[str, Any]:
        return {
            "entry_id": EntryId.new(),
            "session_id": self._session_id,
            "timestamp": BEGAN,
            "sequence": len(self.entries) + 1,
        }

    def say(self, content: str, run_context: str) -> None:
        self.entries.append(
            UserMessageEntry(**self._stamp(), content=content, run_context=run_context)
        )

    def assistant(self, turn: AssistantTurn) -> None:
        self.entries.append(
            AssistantMessageEntry(
                **self._stamp(),
                content=turn.text,
                reasoning=turn.reasoning,
                stop_reason=turn.stop_reason,
                tool_calls=turn.tool_calls,
                provider_state=turn.provider_state,
            )
        )

    def result(
        self, call: ToolCall, result: ToolResult | str, outcome: ToolResultOutcome | None = None
    ) -> None:
        """A call's result: what a Tool returned, or the words a call that was not made is told."""
        if isinstance(result, str):
            entry = ToolResultEntry.text(
                tool_name=call.name, call_id=call.id, outcome=outcome or "succeeded", text=result
            )
        else:
            entry = ToolResultEntry(
                tool_name=call.name,
                call_id=call.id,
                outcome="failed" if result.is_error else "succeeded",
                parts=result.parts,
            )
        self.entries.append(
            ToolResultMessageEntry(
                **self._stamp(),
                result=entry,
                intent_id=None,
                source_index=0,
                contract_version=0,
                input_schema_digest="",
                replay_policy="never",
                attempt_id=None,
                effective_input_digest="",
            )
        )

    def compact(self, summary: Mapping[str, str]) -> None:
        """Commit a compaction whose summary covers every entry so far."""
        last = self.entries[-1]
        facts: dict[str, Any] = {
            "projection_id": ProjectionId.new(),
            "summary": CompactionSummary(**summary).canonical_json(),
            "covered_through_sequence": last.sequence,
            "first_retained_sequence": last.sequence + 1,
            "covered_through_entry_id": last.entry_id,
            "source_digest": projection_source_digest([entry.entry_id for entry in self.entries]),
        }
        self.projection = ContextProjection(**facts)
        self.entries.append(CompactionEntry(**self._stamp(), **facts))


async def compose_request(
    assembler: ContextAssembler, transcript: Transcript, composition: Composition, turn: int
) -> RequestSnapshot:
    """One request of a Run, folded, placed and measured as the orchestrator does."""
    on_demand = _on_demand(composition)
    declared = [
        declaration.definition
        for declaration in composition.declarations
        if declaration.name in on_demand.declared
    ]
    working = working_fold(transcript.entries, transcript.projection, on_demand)
    composed = await assembler.control_turn(evidence=EvidenceLedger(), working=working)
    return RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=turn,
        plan_digest=_PLAN_DIGEST,
        model_role="query",
        messages=composed.messages,
        tools=[asdict(definition) for definition in declared],
        tool_choice="auto",
        max_tokens=assembler.output_allowance(
            composed.messages,
            additional_input_tokens=declaration_tokens(declared),
            measured_tokens=composed.measured_tokens,
        ),
        stable_prefix=composed.stable_prefix,
    )


# --- one case in one arm -----------------------------------------------------------------------


@dataclass
class Record:
    case: str
    group: str
    arm: str
    repeat: int
    outcome: Outcome = "right"
    why: str = ""
    turns: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)
    bad_arguments: int = 0
    #: Calls not made because their definitions were not in the request.
    refused: int = 0
    #: Names a load asked for that were in front of the model already, or name no one tool.
    reloads: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    #: The end of the last text the model wrote.
    words: str = ""


class _Over(Exception):
    """The case is decided before the model is done with it."""

    def __init__(self, outcome: Outcome, why: str) -> None:
        super().__init__(why)
        self.outcome: Outcome = outcome
        self.why = why


class Conversation:
    """One case in one arm: its transcript and what the model did in it."""

    def __init__(self, bench: Bench, runs: Runs, case: Case, arm: str, record: Record) -> None:
        self._bench = bench
        self._runs = runs
        self._case = case
        self._loads = arm == "loaded"
        self._record = record
        self._transcript = Transcript()
        #: What the Run holds, and what it lists where it loads: the same for both arms.
        self._held = {tool.name for tool in runs[case.clock, False].declarations}
        self._listed = runs[case.clock, True].on_demand

    def resolve(self, reference: str) -> tuple[str, ...]:
        """The held tools a case means by ``reference``: a name, or ``<label>:<server's name>``."""
        label, separator, tool = reference.partition(":")
        if not separator:
            return (reference,) if reference in self._held else ()
        return tuple(
            declared.declaration.name
            for declared in self._listed
            if declared.group is not None
            and declared.group.external
            and declared.group.label.casefold() == label.casefold()
            and (split := split_connection_tool(declared.declaration.name)) is not None
            and tool in ("*", split[1])
        )

    async def hold(self) -> None:
        case = self._case
        wanted = [step.call for turn in case.turns for step in turn.steps]
        wanted += [(done.call,) for done in case.earlier if done.call is not None]
        for names in wanted:
            if not any(self.resolve(reference) for reference in names):
                raise _Over("skipped", f"not held: {' or '.join(names)}")
        await self._earlier()
        if case.compacted is not None:
            self._transcript.compact(case.compacted)
        for index, turn in enumerate(case.turns):
            await self._turn(turn, last=index == len(case.turns) - 1)

    async def _earlier(self) -> None:
        """What the Session holds before the first turn; an arm that loads had loaded its tools."""
        composition = self._runs[self._case.clock, self._loads]
        brought: set[str] = set()
        for done in self._case.earlier:
            call_id = f"earlier_{len(self._transcript.entries)}"
            if done.say is not None:
                assembler = self._bench.assembler(
                    composition, query=done.say, timezone=self._case.timezone
                )
                self._transcript.say(done.say, assembler.run_context_block())
            elif done.answer is not None:
                self._transcript.assistant(AssistantTurn(done.answer, (), "stop"))
            elif done.call is not None:
                name = self.resolve(done.call)[0]
                if name in composition.shape.on_demand and name not in brought:
                    brought.add(name)
                    load = ToolCall(f"load_{call_id}", LOAD_TOOLS, {"names": [name]})
                    loader = load_tools_tool(_on_demand(composition))
                    self._transcript.assistant(AssistantTurn("", (load,), "tool_use"))
                    self._transcript.result(
                        load,
                        await _execute(
                            loader, loader.input_model.model_validate(load.arguments), load.id
                        ),
                    )
                call = ToolCall(call_id, name, done.arguments)
                self._transcript.assistant(AssistantTurn("", (call,), "tool_use"))
                self._transcript.result(call, done.result * done.repeat)

    async def _turn(self, turn: Turn, *, last: bool) -> None:
        case = self._case
        composition = self._runs[case.clock, self._loads and not turn.declare_all]
        assembler = self._bench.assembler(composition, query=turn.say, timezone=case.timezone)
        self._transcript.say(turn.say, assembler.run_context_block())
        pending = list(turn.steps)
        while True:
            answer, request = await self._ask(assembler, composition)
            self._transcript.assistant(answer)
            if not answer.tool_calls:
                asked = case.may_ask and ("?" in answer.text or "\uff1f" in answer.text)
                if pending and not asked:
                    raise _Over("wrong", f"answered with {len(pending)} step(s) left")
                return
            for call in answer.tool_calls:
                arguments = await self._call(call, composition, request)
                if arguments is not None and pending and self._fulfils(pending[0], call, arguments):
                    pending.pop(0)
            if last and turn.steps and not pending:
                return

    async def _ask(
        self, assembler: ContextAssembler, composition: Composition
    ) -> tuple[AssistantTurn, RequestSnapshot]:
        record = self._record
        if record.turns == MAX_MODEL_TURNS:
            raise _Over("capped", f"{MAX_MODEL_TURNS} model turns")
        request = await compose_request(assembler, self._transcript, composition, record.turns + 1)
        async with self._bench.gate:
            began = time.monotonic()
            try:
                answer = await self._bench.model.stream_turn(
                    messages=request.messages,
                    tools=[ToolDefinition(**definition) for definition in request.tools],
                    tool_choice=request.tool_choice,
                    max_tokens=request.max_tokens,
                    model_profile=self._bench.profile,
                    stable_prefix=request.stable_prefix,
                    emit_text=_discard,
                )
            except Exception as exc:
                raise _Over("error", f"{type(exc).__name__}: {safe_log_text(exc)}") from exc
            record.seconds += (
                answer.call.duration_ms / 1000 if answer.call else time.monotonic() - began
            )
        record.turns += 1
        usage = provider_usage_buckets(answer.usage_details or {})
        record.input_tokens += usage.get("input", 0)
        record.cached_tokens += usage.get("cache_read_input_tokens", 0)
        record.output_tokens += usage.get("output", 0)
        record.words = answer.text[-300:] or record.words
        if answer.stop_reason == "length":
            raise _Over("capped", "the output limit")
        return answer, request

    async def _call(
        self, call: ToolCall, composition: Composition, request: RequestSnapshot
    ) -> dict[str, Any] | None:
        """Settle one call as the runtime does, with a canned result for what would have run.
        The validated arguments of a call that was made, or ``None``."""
        record = self._record
        record.calls.append({"name": call.name, "arguments": call.arguments})
        if any(call.name in self.resolve(reference) for reference in self._case.never):
            raise _Over("wrong", f"called {call.name}")
        seldom = {tool.declaration.name for tool in self._listed}
        if self._case.no_load and (call.name == LOAD_TOOLS or call.name in seldom):
            raise _Over("wrong", f"reached for {call.name}")
        declaration = next((d for d in composition.declarations if d.name == call.name), None)
        if declaration is None:
            self._transcript.result(call, unpinned_call_message(call.name), "unknown_tool")
            return None
        defined = request.defined_tools if composition.on_demand else None
        admitted = admitted_arguments(call, declaration.input_model, defined=defined)
        if isinstance(admitted, str):
            if defined is not None and call.name not in defined:
                record.refused += 1
            else:
                record.bad_arguments += 1
            self._transcript.result(call, admitted, "invalid_arguments")
            return None
        arguments = admitted.model_dump(mode="json")
        if call.name == LOAD_TOOLS:
            asked = map(_on_demand(composition).meant, dict.fromkeys(arguments["names"]))
            record.reloads += sum(
                len(meant) != 1 or meant[0] in request.defined_tools for meant in asked
            )
        self._transcript.result(call, await self._result(call, admitted, composition))
        return arguments

    async def _result(
        self, call: ToolCall, arguments: BaseModel, composition: Composition
    ) -> ToolResult:
        if call.name == LOAD_TOOLS:
            return await _execute(load_tools_tool(_on_demand(composition)), arguments, call.id)
        if call.name == "search_web" and self._case.search_down:
            search = web_search_tool(
                search=_search_down,
                evidence=EvidenceLedger(),
                trace={},
                register_web_source=None,
                browser_available=BROWSER in composition.shape.held,
                browser_on_demand="browser" in composition.shape.on_demand,
            )
            return await _execute(search, arguments, call.id)
        said = next(
            (
                text
                for reference, text in self._case.results.items()
                if call.name in self.resolve(reference)
            ),
            _DEFAULT_RESULT,
        )
        return ToolResult.text(said)

    def _fulfils(self, step: Step, call: ToolCall, arguments: Mapping[str, Any]) -> bool:
        return any(call.name in self.resolve(reference) for reference in step.call) and all(
            arguments.get(name) == value for name, value in step.holds.items()
        )


async def run_cases(bench: Bench, cases: Sequence[Case], *, repeats: int) -> list[Record]:
    runs = await bench.compose_runs()

    async def one(case: Case, arm: str, repeat: int) -> Record:
        record = Record(case.id, case.group, arm, repeat)
        try:
            await Conversation(bench, runs, case, arm, record).hold()
        except _Over as over:
            record.outcome, record.why = over.outcome, over.why
        return record

    return list(
        await asyncio.gather(
            *(one(case, arm, n) for case in cases for arm in ARMS for n in range(repeats))
        )
    )


# --- the report --------------------------------------------------------------------------------


_COLUMNS = (
    ("right", lambda rows: sum(r.outcome == "right" for r in rows)),
    ("wrong", lambda rows: sum(r.outcome == "wrong" for r in rows)),
    ("capped", lambda rows: sum(r.outcome == "capped" for r in rows)),
    ("skipped", lambda rows: sum(r.outcome == "skipped" for r in rows)),
    ("failed", lambda rows: sum(r.outcome == "error" for r in rows)),
    ("bad args", lambda rows: sum(r.bad_arguments for r in rows)),
    ("refused", lambda rows: sum(r.refused for r in rows)),
    ("reloads", lambda rows: sum(r.reloads for r in rows)),
    ("turns", lambda rows: sum(r.turns for r in rows)),
    ("input", lambda rows: sum(r.input_tokens for r in rows)),
    ("cached", lambda rows: sum(r.cached_tokens for r in rows)),
    ("output", lambda rows: sum(r.output_tokens for r in rows)),
    (
        "s/case",
        lambda rows: round(
            sum(r.seconds for r in rows) / max(1, sum(r.outcome != "skipped" for r in rows)), 1
        ),
    ),
)


def report(records: Sequence[Record]) -> str:
    """A table by group and arm, then what was not right and what was skipped."""
    groups = [*dict.fromkeys(r.group for r in records), "all"]
    table = [["group", "arm", *(name for name, _ in _COLUMNS)]]
    for group in groups:
        for arm in ARMS:
            rows = [r for r in records if r.arm == arm and group in (r.group, "all")]
            table.append([group, arm, *(f"{count(rows)}" for _, count in _COLUMNS)])
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    lines = [
        "  ".join(
            cell.ljust(width) if column < 2 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in table
    ]
    for r in sorted(records, key=lambda r: (r.case, r.arm, r.repeat)):
        if r.outcome in ("right", "skipped"):
            continue
        called = ", ".join(
            f"{call['name']}{json.dumps(call['arguments'], ensure_ascii=False)[:80]}"
            for call in r.calls
        )
        lines.append(
            f"\n{r.case} {r.arm} #{r.repeat} {r.outcome}: {r.why}\n  called: {called or 'nothing'}"
            f"\n  said: {' '.join(r.words.split())}"
        )
    skipped = dict.fromkeys(f"{r.case} ({r.why})" for r in records if r.outcome == "skipped")
    if skipped:
        lines.append(f"\nskipped: {'; '.join(skipped)}")
    return "\n".join(lines)


# --- the deployment ----------------------------------------------------------------------------


class CannotCompare(RuntimeError):
    """The deployment has no model that could load tools."""


@asynccontextmanager
async def deployment(
    *, owner_id: str, effort: ReasoningLevel | None, concurrency: int
) -> AsyncIterator[tuple[Bench, dict[str, Any]]]:
    """The deployment's own parts, read and never written, and what a report says of the model."""
    from dlightrag._compose import _compose
    from dlightrag.adapters.mcp.personal_http import PersonalMcpClient
    from dlightrag.adapters.postgres.connections import PGConnectionsStore
    from dlightrag.adapters.postgres.standalone_registry import standalone_registry
    from dlightrag.application.config.loading import get_config
    from dlightrag.application.skills import skills_bundle_factory
    from dlightrag.engine.ai.tool_loading import can_load_tools
    from dlightrag.engine.credential_cipher import KEYRING_FILE, deployment_cipher

    config = get_config()
    async with standalone_registry(config) as registry:
        bindings = registry.head()
        if bindings is None:
            raise CannotCompare("the deployment has no readable Model Bindings")
        settings = bindings.options("query")
        if settings.api_family != "response":
            raise CannotCompare(
                f"{settings.model} is called over {settings.api_family}; only the Responses wire "
                "carries a loaded definition (ADR 0137)"
            )
        parts = _compose(config)
        client = PersonalMcpClient()
        connections = with_made_up_servers(
            PGConnectionsStore(),
            mcp=client,
            resources=client,
            cipher=deployment_cipher(config.working_dir_path / KEYRING_FILE, create=False),
        )
        modules = tuple(
            ConnectionsModule(connections.bind_run)
            if module.key == ConnectionsModule.key
            else module
            for module in parts.answers.runs.modules
        )
        profiles = parts.capabilities.current_profiles(bindings)
        web = parts.models.web_sources(bindings)
        about = {
            "model": settings.model,
            "effort": effort,
            "can_load_tools": can_load_tools(settings),
        }
        try:
            yield (
                Bench(
                    modules=modules,
                    model=parts.models.live_tool_model(bindings, "query", agentic_reasoning=effort),
                    profile=profiles["query"],
                    owner_id=owner_id,
                    skills=skills_bundle_factory(config)(owner_id),
                    web_search=web is not None and web.search_enabled,
                    model_guidance=child_model_guidance(
                        pin_model_profiles(bindings, profiles),
                        effort_ceiling=await parts.policies.effort_ceiling(None),
                    ),
                    egress=await parts.policies.sandbox_egress(None),
                    gate=asyncio.Semaphore(concurrency),
                ),
                about,
            )
        finally:
            await parts.models.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", maxsplit=1)[0])
    parser.add_argument("--owner", default=NO_OWNER, help="owner id whose Connections to use too")
    parser.add_argument("--repeats", type=int, default=3, help="runs of each case in each arm")
    parser.add_argument("--only", default="", help="comma-separated case ids")
    parser.add_argument("--effort", choices=("low", "high", "max"), help="default: as configured")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_CONCURRENCY,
        choices=range(1, MAX_CONCURRENCY + 1),
        help="model requests in flight",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir()) / "tool-choice-eval"
    )
    return parser


async def amain(args: argparse.Namespace) -> int:
    wanted = {part.strip() for part in args.only.split(",") if part.strip()}
    cases = [case for case in load_cases() if not wanted or case.id in wanted]
    if not cases:
        print(f"no case matches --only {sorted(wanted)}", file=sys.stderr)
        return 2
    try:
        async with deployment(
            owner_id=args.owner, effort=args.effort, concurrency=args.concurrency
        ) as (bench, about):
            listed = "in" if about["can_load_tools"] else "not in"
            print(
                f"{len(cases)} cases x {len(ARMS)} arms x {args.repeats} on {about['model']} "
                f"({listed} can_load_tools)",
                flush=True,
            )
            records = await run_cases(bench, cases, repeats=args.repeats)
    except CannotCompare as exc:
        print(exc, file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(
            {"run": about, "records": [asdict(record) for record in records]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(report(records))
    print(f"\n{args.out / 'results.json'}")
    return 1 if any(record.outcome == "error" for record in records) else 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(amain(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
