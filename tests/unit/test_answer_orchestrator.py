# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer Host coordination around the deep AgentSessionRuntime."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from dlightrag.agent_modules.artifacts.tools import AttachArtifactArgs, attach_artifact_tool
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.run.agentspace import RunAgentspace
from dlightrag.engine.agent.run.compaction import CompactionOutcome, CompactionUnavailable
from dlightrag.engine.agent.run.composer import child_forbidden_tools
from dlightrag.engine.agent.run.continuation_handles import MAX_SPILL_HANDLES
from dlightrag.engine.agent.run.contract import EvidenceBacking
from dlightrag.engine.agent.run.effects import _record_prompt_cache
from dlightrag.engine.agent.run.execution.operations import usage_from_snapshot_entries
from dlightrag.engine.agent.run.orchestrator import (
    RunOrchestrator,
    _last_provider_input_tokens,
)
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.wrappers import resource_evidence
from dlightrag.engine.agent.sealed_artifact import SealedArtifact
from dlightrag.engine.agent.session.entries import AssistantMessageEntry
from dlightrag.engine.agent.session.ids import EntryId, OperationId, ProjectionId, SessionId
from dlightrag.engine.agent.session.operation import OperationCompleted, WrapUp
from dlightrag.engine.agent.session.projection import ContextProjection
from dlightrag.engine.agent.session.registers import RequestSnapshot
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.skill_reads import RequiredRead
from dlightrag.engine.agent.skills import SealedArtifactDeclaration, SkillsBundle
from dlightrag.engine.agent.tools.contracts import ToolResult
from dlightrag.engine.agent.tools.files import ResourceReadRequest
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.runtime.agentspace import CommittedSpillRecord
from dlightrag.engine.runtime.settlements import InventoryPathRecord
from tests.support.agent_browser import inert_browser_options
from tests.support.answer_service import (
    build_orchestrator,
    owner_with_subagents,
    prepared_child,
)
from tests.support.evidence import add_rows
from tests.support.host_sandbox import HostEnvironment
from tests.support.modules import registry_of
from tests.support.tool_helpers import recording_tool_runtime, tool_runtime
from tests.support.tool_shapes import ToolShape
from tests.support.workspace_store import InMemoryWorkspaceStore
from tests.unit.conftest import answer_image_policy, answer_model_profile


async def test_an_explicit_skill_request_goes_to_the_parent_and_not_to_its_children(
    tmp_path: Path,
) -> None:
    global_root = tmp_path / "global"
    (global_root / "review").mkdir(parents=True)
    (global_root / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review plans.\n---\nbody",
        encoding="utf-8",
    )
    orchestrator = owner_with_subagents(tmp_path)
    orchestrator._skills = SkillsBundle(global_root=global_root, requested_skill="review")

    async def request_text(run) -> str:
        messages = (
            await run.context.control_turn(evidence=run.evidence, working=run.working)
        ).messages
        return json.dumps(messages)

    parent = await request_text(orchestrator.prepare_run("question"))
    child = await request_text(prepared_child(orchestrator))

    assert "load_skill(name='review')" in parent
    assert "review: Review plans." in parent
    # A Child holds load_skill and sees the catalog, but the user's request was not made to it.
    assert "load_skill(name='review')" not in child
    assert "review: Review plans." in child


def test_a_child_session_is_bound_with_the_protected_digests_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Child never attaches but may upload, so it is held to the documents the Run is."""
    from dlightrag.engine.agent.run import orchestrator as orchestrator_module

    global_root = tmp_path / "global"
    (global_root / "card").mkdir(parents=True)
    (global_root / "card" / "SKILL.md").write_text(
        "---\nname: card\ndescription: A card.\n---\nbody", encoding="utf-8"
    )
    orchestrator = owner_with_subagents(tmp_path)
    orchestrator._skills = SkillsBundle(global_root=global_root)
    bound_to = []
    real_bind = orchestrator_module.bind

    def spy(modules, pins, composition, run):
        bound_to.append(run)
        return real_bind(modules, pins, composition, run)

    monkeypatch.setattr(orchestrator_module, "bind", spy)

    prepared_child(orchestrator)

    catalog = orchestrator._skills.catalog() if orchestrator._skills else None
    assert catalog is not None
    expected = catalog.protected_digests()
    assert expected and bound_to
    assert all(run.protected_digests == expected for run in bound_to)


def test_skills_bundle_tool_membership_differs_between_parent_and_child(tmp_path: Path) -> None:
    owner_root = tmp_path / "owner"
    bundle = SkillsBundle(owner_root=owner_root)

    parent = {tool.name for tool in bundle.tools(child=False)}
    child = {tool.name for tool in bundle.tools(child=True)}

    owner_skill_authority = {"publish_skill", "delete_skill", "set_skill_enabled"}
    assert {"load_skill"} | owner_skill_authority <= parent
    assert child == {"load_skill"}
    # Both mechanisms of ADR 0019 withhold them: the bundle offers a Child only `load_skill`,
    # and the table keeps a `tools` list from naming them back.
    assert owner_skill_authority <= child_forbidden_tools(registry_of(ToolShape(), tmp_path))


def test_preparation_composes_closed_host_tools() -> None:
    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    prepared = build_orchestrator(model=model).prepare_run("question")
    names = {tool.name for tool in prepared.tools}
    assert "search_knowledge_base" in names
    assert "subagent_status" not in names
    assert "message_subagent" not in names


@pytest.mark.asyncio
async def test_parent_prompt_advertises_artifacts_only_with_workspace_tools(
    tmp_path: Path,
) -> None:
    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    orchestrator.bind_agentspace(
        RunAgentspace(
            epoch=1,
            workspace=tmp_path,
            spill_dir=tmp_path / "spill",
            environment=HostEnvironment(tmp_path),
        )
    )
    with_workspace = orchestrator.prepare_run("question")
    without_workspace = build_orchestrator(model=model).prepare_run("question")

    with_messages = (
        await with_workspace.context.control_turn(
            evidence=with_workspace.evidence,
            working=with_workspace.working,
        )
    ).messages
    without_messages = (
        await without_workspace.context.control_turn(
            evidence=without_workspace.evidence,
            working=without_workspace.working,
        )
    ).messages

    assert "attach_artifact" in str(with_messages[0]["content"])
    assert "attach_artifact" not in str(without_messages[0]["content"])

    # The notes habit is a workspace capability too, and a Run without a workspace
    # cannot act on it, so it must not be advertised there either.
    assert "`notes/`" in str(with_messages[0]["content"])
    assert "`notes/`" not in str(without_messages[0]["content"])


@pytest.mark.asyncio
async def test_e2_a_continuation_carries_the_note_the_parent_compacted(
    tmp_path: Path,
) -> None:
    """ADR 0019 experiment: a parent that settled, then a continuation of it.

    The parent's note is written through the tool the product uses to write one, its
    registration is the effect that tool reports, and the continuation binds its
    workspace through the production `bind_run_agentspace`, so the bytes, the new
    Inventory, and the static first-request line are all the product's own path
    rather than a hand-built copy. What is not exercised here: a live coordinator
    interrupt of the parent (the parent has already settled, which is the state a
    continuation reads) and whether the model would have needed the note.
    """
    import hashlib

    from dlightrag.engine.agent.environment.access import (
        AccessScheduler,
    )
    from dlightrag.engine.agent.run.session_notes import SessionNotesPlane
    from dlightrag.engine.agent.tools.files import WriteArgs, write_tool
    from tests.support.host_sandbox import bind_run_agentspace
    from tests.support.workspace_store import InMemoryWorkspaceStore

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    content = "the error was ECONNRESET on shard 4"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    store = InMemoryWorkspaceStore()
    owner_id = "owner"
    parent_id = "01930000-0000-7000-8000-0000000000aa"
    parent = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner_id,
        run_id=parent_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=store,
    )
    parent_environment = HostEnvironment(parent.workspace)
    write = write_tool(parent_environment, AccessScheduler())
    written = await write.execute(
        WriteArgs(path="notes/findings.md", content=content), tool_runtime(tool_name="write")
    )
    # The settlement's job: the tool reports the observation, the store keeps it.
    assert written.effects.workspace_inventory is not None
    store.inventory = [
        InventoryPathRecord(
            relative_path="notes/findings.md",
            entry_type="file",
            size_bytes=len(content.encode("utf-8")),
            content_digest=digest,
        )
    ]
    registered = await store.load_inventory()
    assert registered  # the tool's own registration is what the settlement keeps

    # The settlement's other half: the Tool batch promotes the working copy into the
    # Session's plane, after which the parent Run may be reclaimed.
    session_id = "01930000-0000-7000-8000-0000000000aa"
    parent_notes = SessionNotesPlane(store=store, session_id=session_id)
    parent_notes.rebind(workspace=parent.workspace, records=())
    assert await parent_notes.reconcile() is None

    child_store = InMemoryWorkspaceStore()
    child_store.session_notes = store.session_notes
    child = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner_id,
        run_id="01930000-0000-7000-8000-0000000000bb",
        fencing_epoch=1,
        recorded_epoch=None,
        store=child_store,
        notes=await child_store.load_session_notes(session_id=session_id),
    )
    orchestrator = build_orchestrator(model=model)
    orchestrator.bind_agentspace(
        child,
        child_store,
        session_notes=await child_store.load_session_notes(session_id=session_id),
    )
    prepared = orchestrator.prepare_run("continue the task")
    first = (
        await prepared.context.control_turn(evidence=prepared.evidence, working=prepared.working)
    ).messages
    prepared.working.record([{"role": "assistant", "content": "a further turn"}])
    second = (
        await prepared.context.control_turn(evidence=prepared.evidence, working=prepared.working)
    ).messages

    file = child.workspace / "notes" / "findings.md"
    assert file.read_text(encoding="utf-8") == content
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
    assert [
        (item.relative_path, item.content_digest) for item in await child_store.load_inventory()
    ] == [("notes/findings.md", digest)]
    assert str(first).count("At the start of this Run") == 1
    assert str(second).count("At the start of this Run") == 1
    # The note listing is anchored on this Run's own user turn (before subsequent assistant/tool
    # turns), so later turns strictly extend the prefix without trailing synthetic user messages.
    statement = next(
        message for message in first if "At the start of this Run" in str(message["content"])
    )
    assert statement in second
    assert "notes/findings.md" in statement["content"]
    assert second.index(statement) < second.index(
        {"role": "assistant", "content": "a further turn"}
    )
    assert second[-1] == {"role": "assistant", "content": "a further turn"}


def test_a_child_can_read_rendered_exactly_when_its_run_has_a_browser() -> None:
    from dlightrag.engine.agent.run.children.subagents import ChildContextSnapshot, ChildRequest

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    def read_properties(*, browser: bool) -> dict[str, Any]:
        orchestrator = build_orchestrator(
            model=model,
            **(inert_browser_options() if browser else {"resource_reader": AsyncMock()}),
        )
        child = orchestrator.prepare_child_session(
            ChildRequest(objective="investigate"),
            context_snapshot=ChildContextSnapshot.from_values(
                parent_session_id=SessionId.new(),
                parent_entry_id=EntryId.new(),
                depth=0,
                messages=[],
            ),
        )
        return {tool.name: tool for tool in child.tools}["read_resource"].definition.parameters[
            "properties"
        ]

    assert "rendered" in read_properties(browser=True)
    assert "rendered" not in read_properties(browser=False)


def test_child_preparation_excludes_every_parent_subagent_control() -> None:
    from dlightrag.engine.agent.run.children.subagents import (
        ChildContextSnapshot,
        ChildRequest,
        SubagentHost,
    )
    from dlightrag.engine.agent.session.ids import EntryId, SessionId

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    orchestrator._subagent_host = SubagentHost()  # same Host composition owner
    child = orchestrator.prepare_child_session(
        ChildRequest(objective="investigate"),
        context_snapshot=ChildContextSnapshot.from_values(
            parent_session_id=SessionId.new(),
            parent_entry_id=EntryId.new(),
            depth=0,
            messages=[],
        ),
    )
    names = {tool.name for tool in child.tools}
    assert "ask_parent" in names
    assert names.isdisjoint(
        {
            "spawn_agent",
            "wait_subagent",
            "read_subagent",
            "cancel_subagent",
            "message_subagent",
            "reply_subagent",
        }
    )


@pytest.mark.asyncio
async def test_a_child_states_its_objective_once_and_a_steer_keeps_the_last_word() -> None:
    """A child's objective is its own User Entry; its instructions ride its system prompt.

    Simultaneous children share one workspace, so the instructions name the child's own
    corner: nothing enforces it — two children that write one path are last-writer-wins
    — which is exactly why the convention is stated where the child reads it (ADR 0019).
    The objective is its own User Entry rather than part of those instructions: restating
    it after the transcript would land behind the parent's steer that redirected it.
    """
    from dlightrag.engine.agent.run.children.subagents import (
        ChildContextSnapshot,
        ChildRequest,
        SubagentHost,
    )
    from dlightrag.engine.agent.session.fold import WorkingContextProjection

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    orchestrator._subagent_host = SubagentHost()  # same Host composition owner
    objective = "Find every 2023 revenue figure."
    child = orchestrator.prepare_child_session(
        ChildRequest(objective=objective),
        context_snapshot=ChildContextSnapshot.from_values(
            parent_session_id=SessionId.new(),
            parent_entry_id=EntryId.new(),
            depth=0,
            messages=[],
        ),
        child_session_id="child-7",
    )
    steer = "Parent steer: stop; report only the Q4 figure."

    def searched(call_id: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "search_knowledge_base", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "filings"},
        ]

    # The child's Session: its objective, a search, the steer, and a search after it.
    working = WorkingContextProjection()
    working.record([{"role": "user", "content": objective}])
    working.record([*searched("c1"), {"role": "user", "content": steer}])
    working.record(searched("c2"))

    messages = (await child.context.control_turn(evidence=child.evidence, working=working)).messages

    assert "tmp/children/child-7/" in str(messages[0]["content"])
    assert sum(objective in str(message["content"]) for message in messages) == 1
    steer_at = messages.index({"role": "user", "content": steer})
    objective_at = next(
        i
        for i, m in enumerate(messages)
        if m["role"] == "user" and str(m["content"]).startswith(objective)
    )
    assert objective_at < steer_at
    assert all(objective not in str(message["content"]) for message in messages[steer_at:])
    # After the second search tool call, the final message is cleanly the tool result (no trailing clock).
    assert messages[-1]["role"] == "tool"


def _child_tools(orchestrator, **request_kwargs):
    return {tool.name for tool in prepared_child(orchestrator, **request_kwargs).tools}


def test_a_childs_default_is_its_parents_capability_minus_authority(tmp_path: Path) -> None:
    """A Child inherits capability, never authority, and the table is the whole rule.

    Listing what a Child may hold made the default wrong for every Child that has to
    compute something, and left a new capability off a Child until somebody remembered
    it. Subtracting the authority groups instead means the two sets differ by exactly
    that table, which is what this pins (ADR 0019).
    """
    orchestrator = owner_with_subagents(tmp_path)
    forbidden = child_forbidden_tools(orchestrator._modules)
    parent_names = {tool.name for tool in orchestrator.prepare_run("question").tools}
    child_names = _child_tools(orchestrator)

    assert {"bash", "write", "edit", "materialize"} <= child_names
    assert child_names & forbidden == set()
    # Everything the parent holds that a Child does not is in the table, and the
    # Child's own guidance channel is the one addition for being a Child.
    assert parent_names - child_names <= forbidden
    assert child_names - parent_names == {"ask_parent"}
    for authority in (
        "memory_remember",
        "memory_forget",
        "memory_undo",
        "attach_artifact",
        "spawn_agent",
    ):
        assert authority not in child_names


def test_every_child_of_a_run_with_an_agent_browser_holds_the_browser_tool_unless_narrowed(
    tmp_path: Path,
) -> None:
    """The browser is capability: the table withholds nothing of it, and `tools` only narrows."""
    orchestrator = owner_with_subagents(tmp_path, **inert_browser_options())
    parent = {tool.name for tool in orchestrator.prepare_run("question").tools}
    child = {tool.name for tool in prepared_child(orchestrator).tools}

    assert "browser" in parent and "browser" in child
    assert _child_tools(orchestrator, tools=["browser"]) == {"browser", "ask_parent"}


@pytest.mark.parametrize("registration", [True, False])
def test_a_child_may_register_exactly_where_its_run_may_and_always_logs_in(
    tmp_path: Path, registration: bool
) -> None:
    """A Child's browser is its Run's, so the switch the Run was accepted with reaches it."""
    orchestrator = owner_with_subagents(
        tmp_path, **inert_browser_options(may_register=registration)
    )

    parent, child = (
        {tool.name: tool for tool in tools}["browser"].definition.parameters["properties"][
            "action"
        ]["enum"]
        for tools in (
            orchestrator.prepare_run("question").tools,
            prepared_child(orchestrator).tools,
        )
    )

    assert ("register" in child, "login" in child) == (registration, True)
    assert set(child) == set(parent)


def test_an_explicit_tool_list_narrows_a_child_and_restores_nothing(tmp_path: Path) -> None:
    """`tools` only narrows: a name the Run does not offer or a Child may never hold is left out."""
    orchestrator = owner_with_subagents(tmp_path)

    narrowed = _child_tools(orchestrator, tools=["bash", "search_knowledge_base"])
    assert narrowed == {"bash", "search_knowledge_base", "ask_parent"}

    tolerant = _child_tools(
        orchestrator, tools=["bash", "no_such_tool", "memory_remember", "spawn_agent"]
    )
    assert tolerant == {"bash", "ask_parent"}
    assert tolerant & child_forbidden_tools(orchestrator._modules) == set()


async def test_a_child_narrowed_away_from_load_skill_is_not_shown_the_catalog(
    tmp_path: Path,
) -> None:
    global_root = tmp_path / "global"
    (global_root / "review").mkdir(parents=True)
    (global_root / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review plans.\n---\nbody", encoding="utf-8"
    )
    orchestrator = owner_with_subagents(tmp_path)
    orchestrator._skills = SkillsBundle(global_root=global_root)

    async def request_text(run) -> str:
        messages = (
            await run.context.control_turn(evidence=run.evidence, working=run.working)
        ).messages
        return json.dumps(messages)

    default = await request_text(prepared_child(orchestrator))
    narrowed = await request_text(prepared_child(orchestrator, tools=["search_knowledge_base"]))
    keeps_loader = await request_text(
        prepared_child(orchestrator, tools=["search_knowledge_base", "load_skill"])
    )

    assert "review: Review plans." in default
    assert "review: Review plans." not in narrowed
    assert "review: Review plans." in keeps_loader


@pytest.mark.asyncio
async def test_a_parent_context_child_inherits_only_what_the_parent_has_settled(
    tmp_path: Path,
) -> None:
    """The turn that is spawning has a Tool Call with no output yet, and a provider refuses one."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from dlightrag.engine.agent.run.children.subagents import ChildRequest
    from dlightrag.engine.agent.session.effects import ToolResultEntry
    from dlightrag.engine.agent.session.entries import (
        AssistantMessageEntry,
        ToolResultMessageEntry,
        UserMessageEntry,
    )
    from dlightrag.engine.agent.session.ids import AttemptId, EntryId, IntentId, LaneId, SessionId
    from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
    from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
    from dlightrag.engine.agent.session.transactions import (
        RegisterExpectation,
        SessionTransaction,
        TransactionCommit,
    )
    from dlightrag.engine.ai.messages import ToolCall
    from dlightrag.engine.ai.providers.openai_response import response_input
    from dlightrag.engine.evidence.ledger import EvidenceLedger

    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    now = datetime.now(UTC)
    question = UserMessageEntry(
        entry_id=EntryId.new(), session_id=session_id, timestamp=now, content="compare suppliers"
    )
    searching = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=question.entry_id,
        timestamp=now,
        content="Searching.",
        stop_reason="tool_use",
        tool_calls=(ToolCall("call-search", "search_knowledge_base", {"query": "suppliers"}),),
    )
    found = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=searching.entry_id,
        timestamp=now,
        result=ToolResultEntry.text(
            tool_name="search_knowledge_base",
            call_id="call-search",
            outcome="succeeded",
            text="supplier A pays in 45 days",
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="never",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )
    delegating = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=found.entry_id,
        timestamp=now,
        content="Delegating.",
        stop_reason="tool_use",
        tool_calls=(ToolCall("call-spawn", "spawn_agent", {"children": []}),),
    )
    head = LaneHead(LaneId.main(), delegating.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[question, searching, found, delegating],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    orchestrator = owner_with_subagents(tmp_path)
    assert orchestrator._subagent_host is not None
    orchestrator._subagent_host.parent_session_id = session_id
    orchestrator.bind_child_context(
        SimpleNamespace(evidence=EvidenceLedger()),  # type: ignore[arg-type]
        SimpleNamespace(  # type: ignore[arg-type]
            session_id=session_id, lane_id=LaneId.main(), snapshot=await store.load(session_id)
        ),
    )
    captured = orchestrator._subagent_host.context_snapshot
    assert captured is not None
    child = orchestrator.prepare_child_session(
        ChildRequest(objective="investigate", context="parent"), context_snapshot=captured
    )
    request = (
        await child.context.control_turn(evidence=child.evidence, working=child.working)
    ).messages

    # The provider-ready request is accepted: no call is left without its output.
    response_input(request)
    text = json.dumps(request)
    assert "compare suppliers" in text and "supplier A pays in 45 days" in text
    assert "call-spawn" not in text and "Delegating." not in text


def test_child_admission_record_is_shared_and_idempotent_across_retry() -> None:
    import hashlib

    from dlightrag.engine.agent.run.attachment_replay import AttachmentOccurrence
    from dlightrag.engine.agent.run.children.subagents import ChildContextSnapshot, ChildRequest
    from dlightrag.engine.agent.session.ids import EntryId, SessionId
    from dlightrag.engine.agent.tool_content import (
        ToolResourceAttachmentPart,
        VisualSource,
        tool_content_message_fields,
    )
    from tests.support.resources import png as png_bytes

    async def model(**_kwargs):
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    payload = png_bytes()
    part = ToolResourceAttachmentPart(
        resource_id="res-1",
        safe_name="page-1.png",
        media_type="image/png",
        content_digest=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        data=b"",
        source=VisualSource(resource_id="res-1", kind="pdf_page", page=1),
    )
    message = {
        "role": "tool",
        "tool_call_id": "call-1",
        "name": "view",
        "is_error": False,
        **tool_content_message_fields((part,)),
    }
    orchestrator = build_orchestrator(model=model)
    orchestrator._image_budget = answer_image_policy(max_images=4).new_budget()
    orchestrator.restore_child_attachment_snapshots({"res-1": payload})
    context = ChildContextSnapshot.from_values(
        parent_session_id=SessionId.new(),
        parent_entry_id=EntryId.new(),
        depth=0,
        messages=[{"role": "user", "content": "inspect"}, message],
        attachment_occurrences=(
            AttachmentOccurrence(entry_id="e-1", part_index=0, attachment=part),
        ),
    )
    child_id = SessionId.new()
    first = orchestrator.prepare_child_session(
        ChildRequest(objective="inspect", context="parent"),
        context_snapshot=context,
        child_session_id=child_id.value,
    )
    assert first.attachment_admissions == {"res-1": 1}
    assert first.inherited_attachment_admissions == {"res-1": 1}
    assert orchestrator._image_budget is not None
    assert orchestrator._image_budget.count == 1

    second = orchestrator.prepare_child_session(
        ChildRequest(objective="continue", context="parent"),
        context_snapshot=context,
        child_session_id=child_id.value,
    )
    # One per-child record hands back the same mutable dicts on retry, so the
    # already-admitted occurrence is neither reserved nor rehydrated twice.
    assert second.attachment_admissions is first.attachment_admissions
    assert second.inherited_attachment_admissions is first.inherited_attachment_admissions
    assert second.attachment_admissions == {"res-1": 1}
    assert orchestrator._image_budget.count == 1


@pytest.mark.asyncio
async def test_compaction_handles_put_the_runs_spills_before_its_evidence(tmp_path: Path) -> None:
    """A covered prefix is no longer the only place a spilled output is named.

    The coordinator's own handle policy is covered in test_compaction.py; what this
    pins is the wiring: a Run that spilled a Tool output holds that handle even
    when the Evidence ledger is empty and the handle's own text is gone.
    """
    orchestrator = build_orchestrator()
    store = _RecordingWorkspaceStore()
    store.spills = [_spill_record("spill_read_ab12")]
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=tmp_path, environment=MagicMock()),
        store,
    )
    run = MagicMock()
    run.evidence = _one_passage_ledger()

    handles = await orchestrator._continuation_handles(run)

    assert handles == [
        '[spill] spill_read_ab12 (4096 bytes) — re-read with read_resource(resource_id="spill_read_ab12")',
        "[1] report.pdf",
    ]
    # The bounded share is the read's own limit too, not only the compose slice's.
    assert store.recent_limits == [MAX_SPILL_HANDLES]


@pytest.mark.asyncio
async def test_session_note_names_come_from_the_runs_working_copy(tmp_path: Path) -> None:
    """The note set is a filter over the framework's own workspace observation.

    A `bash` call re-observes the whole workspace without digests, so a second
    registry could disagree with the Inventory about what the Run holds. The
    `artifacts/` path proves the filter is a directory rule, not a file-pattern one.
    """
    orchestrator = build_orchestrator()
    store = _RecordingWorkspaceStore()
    store.inventory = [
        _inventory_record("artifacts/report.md"),
        _inventory_record("notes/plan.md", size_bytes=1_240, digest=None),
        _inventory_record("notes/decisions.md", size_bytes=310),
        _inventory_record("readme.md"),
    ]
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=tmp_path, environment=MagicMock()),
        store,
    )

    notes = await orchestrator._session_note_names()

    assert notes == [
        "[note] notes/decisions.md (310 bytes) — re-read with read(path='notes/decisions.md') before a step that needs a value this summary does not state",
        "[note] notes/plan.md (1240 bytes) — re-read with read(path='notes/plan.md') before a step that needs a value this summary does not state",
    ]


def _inventory_record(
    relative_path: str, *, size_bytes: int = 8, digest: str | None = "d" * 64
) -> InventoryPathRecord:
    return InventoryPathRecord(
        relative_path=relative_path,
        entry_type="file",
        size_bytes=size_bytes,
        content_digest=digest,
    )


@pytest.mark.asyncio
async def test_compaction_carries_the_spill_handles_into_the_projection(tmp_path: Path) -> None:
    """The join between composing handles and committing a projection.

    Composing the list and committing a projection are each covered alone, which
    left the argument between them unpinned: deleting it kept every test green
    while the summary silently lost the spill. The coordinator is the seam that
    argument crosses and is covered by test_compaction.py, so it is recorded here
    rather than rebuilt for a snapshot shape this path does not own.
    """
    orchestrator = build_orchestrator()
    store = _RecordingWorkspaceStore()
    store.spills = [_spill_record("spill_grep_7f21")]
    store.inventory = [_inventory_record("notes/plan.md", size_bytes=1_240)]
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=tmp_path, environment=MagicMock()),
        store,
    )
    captured: dict[str, Any] = {}

    class _RecordingCoordinator:
        async def prepare(self, _snapshot: object, **kwargs: Any):
            captured.update(kwargs)
            return (
                ContextProjection(
                    projection_id=ProjectionId.new(),
                    first_retained_sequence=1,
                    covered_through_sequence=0,
                    summary=None,
                ),
                CompactionOutcome(
                    covered_through_sequence=0,
                    first_retained_sequence=1,
                    accounted_before=100,
                    accounted_after=50,
                    summary_chars=0,
                    hierarchical=False,
                    tail_target_tokens=0,
                ),
            )

    orchestrator._compaction_coordinator = lambda _run, **_kw: _RecordingCoordinator()  # type: ignore[method-assign]
    run = MagicMock()
    run.model_profile = answer_model_profile()
    run.evidence = EvidenceLedger()
    run.context.corrected_input_tokens.return_value = 100
    run.trace = {}

    result = await orchestrator.compact_runtime_context(
        run,
        MagicMock(session_id=SessionId.new(), snapshot=MagicMock()),
        attempt=1,
    )

    assert captured["durable_handles"] == [
        '[spill] spill_grep_7f21 (4096 bytes) — re-read with read_resource(resource_id="spill_grep_7f21")'
    ]
    assert captured["run_notes"] == [
        "[note] notes/plan.md (1240 bytes) — re-read with read(path='notes/plan.md') before a step that needs a value this summary does not state"
    ]
    # A committed compaction always carries the projection it committed; only a
    # declined one has neither.
    assert result.entry is not None
    assert result.projection is not None
    assert result.entry.projection_id == result.projection.projection_id


@pytest.mark.asyncio
async def test_reading_a_spill_admits_no_evidence_and_mints_no_citation(tmp_path: Path) -> None:
    """Reading a spilled output back is continuation memory, never a source.

    The composed handle invites exactly this call, so the property has to hold at
    the read that the handle names — otherwise a compaction would turn a Run's own
    intermediate junk into citable Evidence.
    """
    spill_dir = tmp_path / "spills"
    spill_dir.mkdir()
    (spill_dir / "spill_read_ab12.txt").write_text("line one\nline two\n", encoding="utf-8")
    orchestrator = build_orchestrator()
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=spill_dir, environment=MagicMock()),
        _RecordingWorkspaceStore(),
    )

    reader = orchestrator._resource_reader_for_run()
    assert reader is not None
    result = await reader(
        ResourceReadRequest(resource_id="spill_read_ab12", url=None),
        MagicMock(),
    )

    assert result.text_content == "line one\nline two\n"
    assert result.effects.evidence_sources == ()
    # Exactly the predicate the ledger-backed wrapper admits rows on.
    assert resource_evidence(EvidenceBacking("read"), result).items == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("line_arguments", [{"offset": 2}, {"find": "line"}])
async def test_a_spill_is_read_in_order_not_by_line_or_search(
    tmp_path: Path, line_arguments: dict[str, Any]
) -> None:
    spill_dir = tmp_path / "spills"
    spill_dir.mkdir()
    (spill_dir / "spill_read_ab12.txt").write_text("line one\nline two\n", encoding="utf-8")
    orchestrator = build_orchestrator()
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=spill_dir, environment=MagicMock()),
        _RecordingWorkspaceStore(),
    )

    reader = orchestrator._resource_reader_for_run()
    assert reader is not None
    result = await reader(
        ResourceReadRequest(resource_id="spill_read_ab12", url=None, **line_arguments),
        MagicMock(),
    )

    assert result.is_error is True
    assert "continue it with its cursor" in result.text_content


@pytest.mark.asyncio
async def test_a_spill_handle_is_not_a_web_resource_to_read_rendered(tmp_path: Path) -> None:
    spill_dir = tmp_path / "spills"
    spill_dir.mkdir()
    (spill_dir / "spill_read_ab12.txt").write_text("line one\n", encoding="utf-8")
    orchestrator = build_orchestrator()
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=spill_dir, environment=MagicMock()),
        _RecordingWorkspaceStore(),
    )

    reader = orchestrator._resource_reader_for_run()
    assert reader is not None
    result = await reader(
        ResourceReadRequest(resource_id="spill_read_ab12", url=None, rendered=True),
        MagicMock(),
    )

    assert result.is_error is True
    assert result.text_content == (
        "rendered=true reads a URL or a Web Resource; spill_read_ab12 is not a Web Resource"
    )


def _spill_record(resource_id: str) -> CommittedSpillRecord:
    return CommittedSpillRecord(
        resource_id=resource_id,
        content_digest="a" * 64,
        size_bytes=4_096,
        session_id="session",
        intent_id="01930000-0000-7000-8000-000000000001",
    )


class _RecordingWorkspaceStore(InMemoryWorkspaceStore):
    """The in-memory double, remembering what the Run actually asked it to read."""

    def __init__(self) -> None:
        super().__init__()
        self.recent_limits: list[int] = []

    async def load_recent_spills(self, *, limit: int) -> tuple[CommittedSpillRecord, ...]:
        self.recent_limits.append(limit)
        return await super().load_recent_spills(limit=limit)


async def test_the_summary_names_the_products_the_run_attached(tmp_path: Path) -> None:
    """An attached Artifact joins the summary's handles, so a later turn can read it.

    The handle is the address publication binds, and the Run's own attachment rows are
    where it comes from — the same durable, claim-local source the spill handles use.
    """
    from dlightrag.engine.runtime.agentspace import RunArtifactRecord

    orchestrator = build_orchestrator()
    store = _RecordingWorkspaceStore()
    store.artifacts = [
        RunArtifactRecord(
            relative_path="reports/analysis.md",
            label="analysis.md",
            size_bytes=1_234,
            content_digest="d" * 64,
            presentation="markdown",
        )
    ]
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=tmp_path, environment=MagicMock()),
        store,
    )
    run = MagicMock()
    run.evidence = _one_passage_ledger()

    handles = await orchestrator._continuation_handles(run)

    # The fixture ledger contributes one Evidence handle; the product is named too.
    artifacts = [handle for handle in handles if handle.startswith("[artifact]")]
    (handle,) = artifacts
    assert handle.startswith("[artifact] reports/analysis.md (1234 bytes)")
    assert "read_resource(resource_id='artifact-" in handle


def _one_passage_ledger() -> EvidenceLedger:
    evidence = EvidenceLedger()
    add_rows(
        evidence,
        [
            {
                "chunk_id": "c0",
                "reference_id": "source-uuid",
                "full_doc_id": "doc-uuid",
                "file_path": "report.pdf",
                "content": "passage",
                "_workspace": "alpha",
                "metadata": {"source_type": "file"},
            }
        ],
    )
    return evidence


# ---------------------------------------------------------------------------
# The provider-input anchor reads an Entry's recorded usage
# ---------------------------------------------------------------------------

#: A usage record of a Run: counters nested under ``usage_details``, not the provider's flat payload.
_RECORDED_USAGE_RECORD: dict[str, Any] = {
    "usage_details": {
        "prompt_tokens": 18_211,
        "completion_tokens": 41,
        "prompt_cache_hit_tokens": 384,
    },
    "child_usage_details": {"prompt_tokens": 900},
    "inclusive_usage_details": {"prompt_tokens": 19_111},
}


def _assistant_entry(usage: object) -> AssistantMessageEntry:
    return AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=SessionId.new(),
        timestamp=datetime.now(UTC),
        content="108",
        stop_reason="stop",
        usage=usage,  # type: ignore[arg-type]
    )


def test_anchor_reads_counters_out_of_a_recorded_usage_record() -> None:
    """Regression: a recorded usage record must not fail the next Request.

    The record nests the counters under ``usage_details`` with child and inclusive
    breakdowns beside them. Reading it as if it were the provider's own payload raised
    ``TypeError: int() argument must be ... not 'dict'`` while assembling turn 0 of a
    continuation on a lane whose previous turn recorded one, which surfaced as a
    ``runtime_fault`` and failed the Run before its first provider call.
    """
    snapshot = SimpleNamespace(entries=[_assistant_entry(_RECORDED_USAGE_RECORD)])

    assert _last_provider_input_tokens(snapshot) == 18_211


def test_anchor_reads_flat_provider_counters_and_skips_absent_usage() -> None:
    flat = SimpleNamespace(
        entries=[_assistant_entry({"prompt_tokens": 4_096, "total_tokens": 4_200})]
    )
    assert _last_provider_input_tokens(flat) == 4_096

    # No recorded usage is an anchor that is simply unknown, never a failure.
    absent = SimpleNamespace(entries=[_assistant_entry(None)])
    assert _last_provider_input_tokens(absent) is None


def test_prompt_cache_notice_reads_a_recorded_usage_record() -> None:
    """A turn whose usage arrives as a record still reports its cache counters.

    The same record shape that broke the anchor is read by the cache notice, which
    turned a bookkeeping line into a Run failure; it must aggregate counters instead.
    """
    trace: dict[str, Any] = {}
    _record_prompt_cache(
        trace,
        AssistantTurn(
            text="answer",
            stop_reason="stop",
            tool_calls=(),
            # The reading under test is exactly the shape the type forbids.
            usage_details=dict(_RECORDED_USAGE_RECORD),  # type: ignore[arg-type]
        ),
    )

    assert trace["prompt_cache"]["turns"] == 1
    assert trace["prompt_cache"]["prompt_tokens"] == 18_211
    assert trace["prompt_cache"]["cache_hit_tokens"] == 384


def test_recorded_child_usage_is_summed_not_dropped() -> None:
    """A turn's recorded usage record still counts toward the child usage total.

    Summing integers out of the recorded usage silently skipped the nested counters, so
    a Run that followed such a turn under-reported what it spent.
    """
    total = usage_from_snapshot_entries(
        snapshot_entries=[_assistant_entry(_RECORDED_USAGE_RECORD)],
    )

    assert total == {
        "prompt_tokens": 18_211,
        "completion_tokens": 41,
        "prompt_cache_hit_tokens": 384,
    }


@pytest.mark.asyncio
async def test_response_input_usage_stops_a_systematically_undercounted_request() -> None:
    from dlightrag.engine.agent.run.orchestrator import PreparedRun
    from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
    from dlightrag.engine.agent.session.ids import OperationId
    from dlightrag.engine.agent.session.runtime import CompactionRequired
    from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile

    profile = ModelProfile(context_window_tokens=100_000)
    context = ContextAssembler(
        model_profile=profile,
        query="x" * 140_000,
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )
    evidence = EvidenceLedger()
    previous_estimate = context.accounted_input_tokens(
        evidence=evidence,
        working=WorkingContextProjection(),
    )
    assert previous_estimate < CONTEXT_POLICY.compaction_trigger(profile)
    # The measurement compares a remainder of twice this estimate with the trigger, so the
    # fixture holds an estimate in the upper half of the band: shrinking the reserve moves the
    # trigger down with it, and the assertion is about the ratio, not about one reserve size.
    assert previous_estimate * 2 > CONTEXT_POLICY.compaction_trigger(profile)
    run = PreparedRun(
        context=context,
        tools=[],
        evidence=evidence,
        working=WorkingContextProjection(),
        trace={},
        model_func=MagicMock(),
        stream_model_func=None,
        model_profile=profile,
    )
    runtime_context = MagicMock()
    runtime_context.snapshot = SimpleNamespace(
        active_projection=None,
        graph=None,
        entries=[_assistant_entry({"input_tokens": previous_estimate * 2})],
    )
    runtime_context.operation_id = OperationId.new()
    runtime_context.state = MagicMock(turn_count=1, wrap_up=None)
    runtime_context.meta.plan_digest = "a" * 64

    assembled = await build_orchestrator().assemble_runtime_request(
        run,
        runtime_context,
    )

    # Responses calls report ``input_tokens`` rather than Chat's ``prompt_tokens``.
    # The next turn compares that billed count with the estimate and stops for
    # compaction instead of treating a repeatable 2x undercount as harmless drift.
    assert isinstance(assembled, CompactionRequired)


@pytest.mark.asyncio
async def test_a_declined_compaction_still_assembles_the_request(tmp_path: Path) -> None:
    """Over the trigger is not a reason to ask twice for one impossible compaction.

    The Runtime refuses to ask a second time in a turn by stating the decline; the
    orchestrator's half of that contract is this flag, without which a Run whose
    projection cannot advance reassembles, declines, and reassembles forever
    without ever calling the provider.
    """
    from dlightrag.engine.agent.run.orchestrator import PreparedRun
    from dlightrag.engine.agent.run.request_context import ComposedTurn
    from dlightrag.engine.agent.session.runtime import CompactionRequired
    from dlightrag.engine.ai.capacity import ModelProfile

    orchestrator = build_orchestrator()
    context = MagicMock()
    context.observe_provider_input = MagicMock()
    context.accounted_input_tokens = MagicMock(return_value=200_000)
    context.control_turn = AsyncMock(
        return_value=ComposedTurn(messages=[{"role": "user", "content": "exact"}], stable_prefix=1)
    )
    context.output_allowance = MagicMock(return_value=256)
    # The fixed envelope fits, so compaction is requested rather than refused as
    # an overflow: this test is about the decline, not the floor.
    context.measure_control_input = MagicMock(return_value=1_024)
    run = PreparedRun(
        context=context,
        tools=[],
        evidence=MagicMock(),
        working=MagicMock(),
        trace={},
        model_func=MagicMock(),
        stream_model_func=None,
        # A profile whose trigger the accounted input clears by two orders of magnitude.
        model_profile=ModelProfile(context_window_tokens=100_000),
    )
    runtime_context = MagicMock()
    # A Session whose projection is the initial one: nothing is covered yet, and the
    # anchor has no ancestry to read a previous request from.
    runtime_context.snapshot = SimpleNamespace(active_projection=None, graph=None, entries=[])
    runtime_context.operation_id = "operation-1"
    runtime_context.state = MagicMock(turn_count=3, wrap_up=None)
    runtime_context.meta.plan_digest = "a" * 64

    required = await orchestrator.assemble_runtime_request(run, runtime_context)
    assert isinstance(required, CompactionRequired)

    declined = await orchestrator.assemble_runtime_request(
        run, runtime_context, compaction_declined=True
    )
    assert isinstance(declined, RequestSnapshot)
    assert declined.turn_number == 4
    assert declined.tool_choice == "auto"

    runtime_context.state = MagicMock(turn_count=4, wrap_up=WrapUp("turn_budget_exhausted"))
    wrap_up_req = await orchestrator.assemble_runtime_request(
        run, runtime_context, compaction_declined=True
    )
    assert isinstance(wrap_up_req, RequestSnapshot)
    assert wrap_up_req.tool_choice == "none"


async def _request_messages(orchestrator: RunOrchestrator, run: Any) -> str:
    """The messages of the next request the Run composes, as the one string they serialize to."""
    runtime_context = MagicMock()
    runtime_context.snapshot = SimpleNamespace(active_projection=None, graph=None, entries=[])
    runtime_context.operation_id = "operation-1"
    runtime_context.state = MagicMock(turn_count=0, wrap_up=None)
    runtime_context.meta.plan_digest = "a" * 64
    request = await orchestrator.assemble_runtime_request(run, runtime_context)
    assert isinstance(request, RequestSnapshot)
    return request.messages_json


async def test_skill_scoped_memory_appends_via_load_skill_without_mutating_prefix(
    tmp_path: Path,
) -> None:
    """Run-start memory stays frozen on the Run's own user turn; loading a Skill delivers its
    scoped memory append-only through ``load_skill`` and hands the snapshot to later Children."""
    orchestrator = owner_with_subagents(tmp_path)
    asked: list[str] = []

    async def recall_skill(skill: str) -> str:
        asked.append(skill)
        return f"Remembered for Agent Skill '{skill}': keep headers."

    orchestrator.bind_recall(
        initial_memory="Remembered about this owner: short sentences.",
        recall_skill=recall_skill,
    )
    run = orchestrator.prepare_run("question")

    first = await _request_messages(orchestrator, run)
    assert "short sentences." in first
    assert "keep headers." not in first

    extra = await orchestrator._recall_for_skill("report-writing")
    assert asked == ["report-writing"]
    assert "keep headers." in extra

    # Parent's prefix stays byte-identical (zero cache invalidation mid-Run).
    second = await _request_messages(orchestrator, run)
    assert second == first

    # A Child spawned after the Skill was loaded inherits both Run-start and Skill memories.
    child = await _request_messages(orchestrator, prepared_child(orchestrator))
    assert "short sentences." in child
    assert "keep headers." in child


async def test_load_skill_tool_appends_skill_scoped_memory_to_its_result(tmp_path: Path) -> None:
    from dlightrag.engine.agent.session.ids import IntentId
    from dlightrag.engine.agent.skills import SkillCatalog, load_skill_tool
    from dlightrag.engine.agent.tools.contracts import ToolRuntime

    skill_dir = tmp_path / "report-writing"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: report-writing\ndescription: Write reports.\n---\nBody text.\n",
        encoding="utf-8",
    )
    catalog = SkillCatalog.discover(owner_root=tmp_path)
    asked: list[str] = []

    async def recall_skill(skill: str) -> str:
        asked.append(skill)
        return f"Remembered for Agent Skill '{skill}': always include a summary."

    async def _noop_sink(_result: ToolResult) -> None:
        return None

    tool = load_skill_tool(lambda: catalog, recall_skill=recall_skill)
    result = await tool.execute(
        tool.input_model(name="report-writing"),
        ToolRuntime(
            call_id="call-1",
            tool_name="load_skill",
            intent_id=IntentId.new(),
            execution_scope="main",
            _update_sink=_noop_sink,
        ),
    )
    assert asked == ["report-writing"]
    rendered = "\n".join(getattr(part, "text", "") for part in result.parts)
    assert "Body text." in rendered
    assert "always include a summary." in rendered


async def test_a_run_with_no_recall_bound_composes_no_memory_block(tmp_path: Path) -> None:
    orchestrator = owner_with_subagents(tmp_path)
    run = orchestrator.prepare_run("question")

    assert "Remembered" not in await _request_messages(orchestrator, run)


def _terminal_snapshot(
    *, assistant_stop_reason: Literal["length", "stop"] | None
) -> SimpleNamespace:
    """A terminal Session snapshot carrying one Assistant entry, or none."""
    entries = []
    if assistant_stop_reason is not None:
        entries.append(
            AssistantMessageEntry(
                entry_id=EntryId.new(),
                session_id=SessionId.new(),
                timestamp=datetime.now(UTC),
                content="the provider's last answer",
                stop_reason=assistant_stop_reason,
                tool_calls=(),
            )
        )
    return SimpleNamespace(active_projection=None, graph=SimpleNamespace(ancestry=lambda: entries))


@pytest.mark.parametrize(
    ("provider_stop_reason", "expected"),
    [("length", "length"), ("stop", "stop")],
)
def test_restoring_a_terminal_snapshot_keeps_the_provider_stop_reason(
    provider_stop_reason: Literal["length", "stop"], expected: str
) -> None:
    """The provider's last turn is the settled stop reason, so a token-limited round is visible."""

    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    prepared = orchestrator.prepare_run("question")

    orchestrator.restore_runtime_snapshot(
        prepared, _terminal_snapshot(assistant_stop_reason=provider_stop_reason)
    )

    assert prepared.stop_reason == expected
    orchestrator.runtime_answer(prepared)
    assert prepared.trace["agent_stop_reason"] == expected


_SEALED = SealedArtifactDeclaration(
    name="case.json", gate="scripts/verify_sealed_case.py", unsealed_label="Unsealed memo"
)


def _loaded_sealed_ledger() -> DeliveryLedger:
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(
            RequiredRead(paths=("references/gate-grounding.md",), when="before the first number"),
        ),
        sealed_artifact=_SEALED,
    )
    return ledger


def test_an_attempt_that_attached_nothing_warns_of_no_delivery_but_still_labels_the_answer() -> (
    None
):
    """The warning follows an attached Artifact, whatever Skill ran; the label follows the seal."""
    orchestrator = build_orchestrator()
    ledger = _loaded_sealed_ledger()
    orchestrator._delivery_ledger = ledger

    idle = orchestrator.delivery_findings()
    assert idle.lines == ()
    assert idle.unsealed_labels == ("Unsealed memo",)

    ledger.record_attachment("artifacts/report.html")
    attached = orchestrator.delivery_findings()
    assert any(
        line.startswith("not read: skills/sealed-report/references/gate-grounding.md")
        for line in attached.lines
    )
    assert attached.unsealed_labels == ("Unsealed memo",)

    ledger.record_sealed_attestation("sealed-report", "artifact-case")
    assert orchestrator.delivery_findings().unsealed_labels == ()


def test_a_sealed_skill_attested_in_this_run_does_not_need_reads_or_a_clean_verifier() -> None:
    """Attestation is the gate; a skipped read is evidence, not a completion refusal on its own."""
    orchestrator = build_orchestrator()
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(
            RequiredRead(paths=("references/gate-grounding.md",), when="before the first number"),
        ),
        sealed_artifact=_SEALED,
    )
    orchestrator._delivery_ledger = ledger
    assert orchestrator.goal_completion_refusal() is not None

    ledger.record_sealed_attestation("sealed-report", "artifact-case")
    assert orchestrator.goal_completion_refusal() is None


def _case_skill_root(tmp_path: Path) -> Path:
    """A built-in root with one Skill that declares a sealed `case.json` and its gate."""
    builtin = tmp_path / "builtin"
    skill = builtin / "case-skill"
    (skill / "scripts").mkdir(parents=True)
    (skill / "scripts" / "verify.py").write_text("", encoding="utf-8")
    (skill / "scripts" / "gate.py").write_text("", encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: case-skill\ndescription: reference\nattestation: scripts/verify.py\n"
        "sealed_artifact:\n  name: case.json\n  gate: scripts/gate.py\n"
        "  unsealed_label: Unsealed memo\n---\nbody\n",
        encoding="utf-8",
    )
    return builtin


def _load_events(call_id: str, outcome: str) -> list[tuple[str, dict[str, object]]]:
    base = {"call_id": call_id, "tool_name": "load_skill", "object_label": "case-skill"}
    return [
        ("tool_start", {"call_id": call_id, "tool_name": "load_skill"}),
        ("tool_progress", dict(base)),
        ("tool_end", {**base, "outcome": outcome}),
    ]


async def _attach_events(tmp_path: Path, *, sealed: bool) -> list[tuple[str, dict[str, object]]]:
    """The durable events of one real `attach_artifact` call that the Skill's gate judges."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text('{"delivery": {"case_seal": {}}}', encoding="utf-8")
    gate = tmp_path / "gate.py"
    gate.write_text(
        "import json\n"
        f"print(json.dumps({{'claim': 'sealed', 'sealed': {sealed!r}, 'reasons': ['unsealed']}}))\n"
        f"raise SystemExit({0 if sealed else 1})\n",
        encoding="utf-8",
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(SealedArtifact(skill="case-skill", name="case.json", gate=gate),),
    )
    updates: list[ToolResult] = []
    result = await tool.execute(
        AttachArtifactArgs(path="case.json"), recording_tool_runtime(updates, call_id="a1")
    )
    base = {"call_id": "a1", "tool_name": "attach_artifact"}
    outcome = "failed" if result.is_error else "succeeded"
    return [
        *(("tool_progress", {**base, **update.progress_facts}) for update in updates),
        ("tool_end", {**base, "outcome": outcome}),
    ]


def test_a_resumed_attempt_labels_the_answer_for_a_skill_an_earlier_attempt_loaded(
    tmp_path: Path,
) -> None:
    """Load, defer, resume: the new attempt's ledger is empty, and the Run's events refill it."""
    from dlightrag.engine.agent.session.runtime import label_unsealed

    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")  # the resumed attempt: a new, empty ledger
    assert orchestrator.delivery_findings().unsealed_labels == ()

    orchestrator.restore_delivery_record(
        [*_load_events("c1", "failed"), ("token", {"text": "..."})]
    )
    assert orchestrator.delivery_findings().unsealed_labels == ()  # a refused load loaded nothing

    orchestrator.restore_delivery_record(_load_events("c2", "succeeded"))
    labels = orchestrator.delivery_findings().unsealed_labels
    assert labels == ("Unsealed memo",)
    assert label_unsealed("The answer.", labels) == "**Unsealed memo**\n\nThe answer."


def test_a_new_run_starts_from_what_the_sessions_earlier_runs_activated_and_read(
    tmp_path: Path,
) -> None:
    """A required read counts in the Session, and a SKILL.md it was handed is not handed again."""
    from dlightrag.engine.agent.skill_reads import Activation

    orchestrator = build_orchestrator(model=AsyncMock())
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")
    card = "references/a.md"
    activation = Activation("case-skill", "builtin", "c" * 64, ((card, "a" * 64),), True)
    earlier_run = [
        ("tool_end", {"call_id": "e1", "tool_name": "load_skill", "facts": activation.facts()}),
        (
            "tool_end",
            {
                "call_id": "e2",
                "tool_name": "read",
                "facts": {
                    "path": f"skills/case-skill/{card}",
                    "line_start": 1,
                    "line_end": 5,
                    "total_lines": 5,
                    "sha256": "a" * 64,
                },
            },
        ),
    ]
    ledger = orchestrator._delivery_ledger
    assert ledger is not None and ledger.record.read_to_end() == frozenset()

    orchestrator.restore_delivery_record(
        _load_events("c1", "succeeded"), session_runs=[earlier_run]
    )

    assert ledger.record.read_to_end() == {("case-skill", card)}
    assert ledger.record.shown == {("case-skill", "c" * 64)}
    # What a Run's own earlier attempts recorded is restored too, after the Session's.
    preview = ledger.preview()
    assert preview is not None and preview.skills == ("case-skill",)


def _earlier_run_that_handed_over_and_read(
    card: str, *, entry_sequence: int | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """An earlier Run that was handed the SKILL.md in the Session entry ``entry_sequence`` (which the
    Runtime states on the settlement, and a record made before it did not) and read a card."""
    from dlightrag.engine.agent.skill_reads import Activation

    activation = Activation("case-skill", "builtin", "c" * 64, ((card, "a" * 64),), True)
    page = {
        "path": f"skills/case-skill/{card}",
        "line_start": 1,
        "line_end": 5,
        "total_lines": 5,
        "sha256": "a" * 64,
    }
    return [
        (
            "tool_end",
            {
                "call_id": "e1",
                "tool_name": "load_skill",
                "facts": activation.facts(),
                **({} if entry_sequence is None else {"entry_sequence": entry_sequence}),
            },
        ),
        ("tool_end", {"call_id": "e2", "tool_name": "read", "facts": page}),
    ]


@pytest.mark.parametrize(
    ("entry_sequence", "still_in_context"),
    [
        pytest.param(9, True, id="after-the-first-retained-entry"),
        pytest.param(8, True, id="at-the-first-retained-entry"),
        pytest.param(7, False, id="before-the-boundary"),
        pytest.param(None, False, id="not-stated"),
    ],
)
def test_a_compacted_branch_is_told_again_only_the_skill_md_the_compaction_summarized(
    tmp_path: Path, entry_sequence: int | None, still_in_context: bool
) -> None:
    """A page handed in an entry the compaction kept (entry 8 on) is still in front of the model and
    is not sent again; one handed before the boundary was summarized away, so a load hands it over
    again. Where the record does not say which, the page is not counted. The reads stand either way."""
    orchestrator = build_orchestrator(model=AsyncMock())
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")
    ledger = orchestrator._delivery_ledger
    assert ledger is not None

    orchestrator.restore_delivery_record(
        [],
        session_runs=[
            _earlier_run_that_handed_over_and_read("references/a.md", entry_sequence=entry_sequence)
        ],
        retained_from=8,
    )

    assert ledger.record.shown == ({("case-skill", "c" * 64)} if still_in_context else set())
    assert ledger.record.read_to_end() == {("case-skill", "references/a.md")}


def test_a_branch_that_was_never_compacted_keeps_every_skill_md_it_was_handed(
    tmp_path: Path,
) -> None:
    orchestrator = build_orchestrator(model=AsyncMock())
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")
    ledger = orchestrator._delivery_ledger
    assert ledger is not None

    orchestrator.restore_delivery_record(
        [], session_runs=[_earlier_run_that_handed_over_and_read("references/a.md")]
    )

    assert ledger.record.shown == {("case-skill", "c" * 64)}


@pytest.mark.asyncio
async def test_a_compaction_the_run_commits_voids_the_skill_md_it_handed_over(
    tmp_path: Path,
) -> None:
    from dlightrag.engine.agent.skill_reads import Activation

    orchestrator = build_orchestrator(model=AsyncMock())
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")
    orchestrator.bind_agentspace(
        RunAgentspace(epoch=1, workspace=tmp_path, spill_dir=tmp_path, environment=MagicMock()),
        _RecordingWorkspaceStore(),
    )
    ledger = orchestrator._delivery_ledger
    assert ledger is not None
    ledger.record.activate(Activation("case-skill", "builtin", "c" * 64, body=True))
    assert ledger.record.shown == {("case-skill", "c" * 64)}

    class _Coordinator:
        def __init__(self, *, declines: bool) -> None:
            self.declines = declines

        async def prepare(self, _snapshot: object, **_kwargs: Any):
            if self.declines:
                raise CompactionUnavailable("no complete exchange to summarize")
            return (
                ContextProjection(
                    projection_id=ProjectionId.new(),
                    first_retained_sequence=1,
                    covered_through_sequence=0,
                    summary=None,
                ),
                CompactionOutcome(
                    covered_through_sequence=0,
                    first_retained_sequence=1,
                    accounted_before=100,
                    accounted_after=50,
                    summary_chars=0,
                    hierarchical=False,
                    tail_target_tokens=0,
                ),
            )

    run = MagicMock()
    run.model_profile = answer_model_profile()
    run.evidence = EvidenceLedger()
    run.context.corrected_input_tokens.return_value = 100
    run.trace = {}
    context = MagicMock(session_id=SessionId.new(), snapshot=MagicMock())

    orchestrator._compaction_coordinator = lambda _run, **_kw: _Coordinator(declines=True)  # type: ignore[method-assign]
    await orchestrator.compact_runtime_context(run, context, attempt=1)
    assert ledger.record.shown == {("case-skill", "c" * 64)}, (
        "a declined compaction summarizes nothing"
    )

    orchestrator._compaction_coordinator = lambda _run, **_kw: _Coordinator(declines=False)  # type: ignore[method-assign]
    await orchestrator.compact_runtime_context(run, context, attempt=1)
    assert ledger.record.shown == set()
    assert ledger.record.activation("case-skill") is not None


@pytest.mark.asyncio
async def test_orchestrator_derives_compaction_protected_tools_from_pinned_plan() -> None:
    """RunOrchestrator passes compactable=False tools from the Run's pinned AgentRunPlan
    into CompactionCoordinator without hardcoding tool names."""
    from pydantic import BaseModel

    from dlightrag.engine.agent.session.plan import AgentRunPlan
    from dlightrag.engine.agent.tools.contracts import ToolDeclaration

    class _Args(BaseModel):
        x: str

    plan = AgentRunPlan.from_tools(
        (
            ToolDeclaration("custom_rules", "Load rules.", _Args, compactable=False),
            ToolDeclaration("read", "Read file.", _Args, read_only=True),
        ),
        model_role="query",
        context_policy_revision="test",
    )
    orchestrator = build_orchestrator(model=AsyncMock())
    seen_protected: list[frozenset[str]] = []

    class _SpyCoordinator:
        async def prepare(self, _snapshot: object, **_kwargs: Any):
            return (
                ContextProjection(
                    projection_id=ProjectionId.new(),
                    first_retained_sequence=1,
                    covered_through_sequence=0,
                    summary=None,
                ),
                CompactionOutcome(
                    covered_through_sequence=0,
                    first_retained_sequence=1,
                    accounted_before=100,
                    accounted_after=50,
                    summary_chars=0,
                    hierarchical=False,
                    tail_target_tokens=0,
                    micro=True,
                ),
            )

    def _spy(_run: Any, *, protected_tools: frozenset[str] = frozenset()) -> _SpyCoordinator:
        seen_protected.append(protected_tools)
        return _SpyCoordinator()

    orchestrator._compaction_coordinator = _spy  # type: ignore[method-assign]
    run = MagicMock()
    run.model_profile = answer_model_profile()
    run.evidence = EvidenceLedger()
    run.context.corrected_input_tokens.return_value = 100
    run.tools = []
    run.trace = {}
    context = MagicMock(session_id=SessionId.new(), snapshot=MagicMock())
    context.meta.plan_json = plan.canonical_json()

    await orchestrator.compact_runtime_context(run, context, attempt=1)
    assert seen_protected == [frozenset({"custom_rules"})]


@pytest.mark.parametrize(("sealed", "labels"), [(True, ()), (False, ("Unsealed memo",))])
async def test_a_resumed_attempt_follows_the_gates_verdict_on_an_attached_sealed_artifact(
    tmp_path: Path, sealed: bool, labels: tuple[str, ...]
) -> None:
    """Attach, defer, resume: an attested attach comes back from the Run's events; a refused one does not."""
    orchestrator = build_orchestrator(model=AsyncMock())
    orchestrator._skills = SkillsBundle(builtin_root=_case_skill_root(tmp_path))
    orchestrator.prepare_run("question")
    orchestrator.restore_delivery_record(_load_events("c1", "succeeded"))
    assert orchestrator.delivery_findings().unsealed_labels == ("Unsealed memo",)

    orchestrator.restore_delivery_record(await _attach_events(tmp_path, sealed=sealed))

    assert orchestrator.delivery_findings().unsealed_labels == labels


def test_restoring_a_snapshot_without_an_assistant_turn_states_the_model_stopped() -> None:
    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    prepared = orchestrator.prepare_run("question")

    orchestrator.restore_runtime_snapshot(prepared, _terminal_snapshot(assistant_stop_reason=None))

    assert prepared.stop_reason == "model_stop"


def test_restoring_a_forced_ending_states_why_in_the_trace() -> None:
    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = build_orchestrator(model=model)
    prepared = orchestrator.prepare_run("question")
    snapshot = _terminal_snapshot(assistant_stop_reason="stop")
    forced = OperationCompleted(
        OperationId.new(),
        turn_count=2,
        assistant_entry_id=EntryId.new(),
        wrap_up=WrapUp("repeated_call_loop", "why"),
    )

    orchestrator.restore_runtime_snapshot(prepared, snapshot, ended=forced)
    assert prepared.trace["wrap_up"] == {"cause": "repeated_call_loop", "detail": "why"}

    # A publication correction ends by itself and hands the same answer in again.
    orchestrator.restore_runtime_snapshot(prepared, snapshot, ended=replace(forced, wrap_up=None))
    assert prepared.trace["wrap_up"] == {"cause": "repeated_call_loop", "detail": "why"}


def test_a_goal_cannot_complete_while_a_sealed_skill_delivery_is_unattested() -> None:
    """The goal tool's completion gate reuses the attempt's delivery evidence, not a second rule."""
    orchestrator = build_orchestrator()
    assert orchestrator.goal_completion_refusal() is None

    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(
            RequiredRead(paths=("references/gate-grounding.md",), when="before the first number"),
        ),
        sealed_artifact=_SEALED,
    )
    orchestrator._delivery_ledger = ledger

    refusal = orchestrator.goal_completion_refusal()
    assert refusal is not None
    assert "not attested" in refusal
    assert "sealed-report declares a sealed artifact" in refusal

    # Reading the declared document and running the verifier to a clean output removes the gate.
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(
            RequiredRead(paths=("references/gate-grounding.md",), when="before the first number"),
        ),
        sealed_artifact=_SEALED,
    )
    ledger.record_call(
        tool_name="read",
        facts={
            "path": "skills/sealed-report/references/gate-grounding.md",
            "line_start": 1,
            "line_end": 10,
            "total_lines": 10,
            "sha256": "a" * 64,
        },
        failed=False,
    )
    ledger.record_execution(
        tool_name="bash",
        command="python scripts/validate_model.py case.draft.json --write-audit",
        failed=False,
    )
    # Required reads and a clean verifier are evidence, not the completion gate.
    assert orchestrator.goal_completion_refusal() is not None
    ledger.record_sealed_attestation("sealed-report", "artifact-case")
    assert orchestrator.goal_completion_refusal() is None


def test_a_corrected_sealed_artifact_clears_the_earlier_refusal_and_can_complete() -> None:
    """One refused attempt must not poison complete after the same Skill's gate attests a retry."""
    orchestrator = build_orchestrator()
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(),
        sealed_artifact=_SEALED,
    )
    orchestrator._delivery_ledger = ledger
    ledger.record_sealed_refusal("sealed-report", "case.json", ("the case is not sealed",))
    assert orchestrator.goal_completion_refusal() is not None

    # The model fixes the case and reattaches; the declared gate now attests it.
    ledger.record_sealed_attestation("sealed-report", "artifact-case")

    preview = ledger.preview()
    assert preview is not None
    assert preview.sealed_refused == ()
    assert orchestrator.goal_completion_refusal() is None


def test_prepare_child_session_strips_parent_anthropic_thinking_blocks() -> None:
    """Children run with child_instructions and a narrowed tool set, so inherited parent
    Anthropic thinking_blocks must be stripped while non-Anthropic provider_state stays intact."""
    from dlightrag.engine.agent.run.children.subagents import ChildContextSnapshot, ChildRequest
    from dlightrag.engine.agent.session.ids import EntryId, SessionId

    orchestrator = build_orchestrator(model=AsyncMock())
    anthropic_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": "claude-sonnet-5-6",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {
            "thinking_blocks": [{"type": "thinking", "thinking": "parent", "signature": "sig"}]
        },
    }
    deepseek_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": "deepseek-flash",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {"reasoning_content": "parent reasoning"},
    }
    openrouter_claude5_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": "anthropic/claude-opus-5.6",
            "endpoint_fingerprint": "https://openrouter.ai/api/v1",
            "api_family": "chat_completion",
        },
        "payload": {
            "reasoning_details": [{"type": "reasoning.text", "text": "parent", "signature": "sig"}]
        },
    }
    claude4_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": "claude-opus-4-6",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {
            "thinking_blocks": [{"type": "thinking", "thinking": "c4", "signature": "sig"}]
        },
    }
    snapshot = ChildContextSnapshot.from_values(
        parent_session_id=SessionId.new(),
        parent_entry_id=EntryId.new(),
        depth=0,
        messages=[
            {"role": "user", "content": "parent question"},
            {"role": "assistant", "content": "anthropic turn", "provider_state": anthropic_state},
            {
                "role": "assistant",
                "content": "openrouter c5 turn",
                "provider_state": openrouter_claude5_state,
            },
            {"role": "assistant", "content": "claude4 turn", "provider_state": claude4_state},
            {"role": "assistant", "content": "deepseek turn", "provider_state": deepseek_state},
        ],
    )
    child = orchestrator.prepare_child_session(
        ChildRequest(objective="dig deeper", context="parent"),
        context_snapshot=snapshot,
        child_session_id="child-1",
    )
    inherited = child.context._history.messages  # type: ignore[attr-defined]
    assert "provider_state" not in inherited[1]
    assert "provider_state" not in inherited[2]
    assert inherited[3]["provider_state"] == claude4_state
    assert inherited[4]["provider_state"] == deepseek_state
