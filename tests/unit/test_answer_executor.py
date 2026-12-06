# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable Answer executor ownership and failure behavior."""

import asyncio
import datetime
import errno
import io
import shutil
import threading
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from opentelemetry.trace import StatusCode
from PIL import Image

from dlightrag.agent_modules.artifacts.publication import prepare_artifact_attachment
from dlightrag.agent_modules.goals.module import archive_completed_goal
from dlightrag.agent_modules.profile_memory.module import ProfileMemoryModule
from dlightrag.application.answer.capabilities import (
    AnswerCapabilities,
    RequestModelContext,
)
from dlightrag.application.answer.errors import CurrentImagePayloadError
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.executor import (
    AnswerExecutor,
)
from dlightrag.application.answer.execution.finish import publication_plan, stage_publications
from dlightrag.application.answer.execution.input import (
    AnswerRunRequest,
    AttachmentReference,
    LinkReference,
    PinnedModelProfile,
    build_current_answer_resources,
    in_memory_attachment_loader,
    new_resource_identity,
)
from dlightrag.application.answer.execution.mode_resolution import (
    ensure_resolved_mode,
    route_with_model,
)
from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.image_capability import AnswerImageCapability
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.research.driver import validate_pinned_agent_run_plan
from dlightrag.application.answer.resources.resolver import (
    AnswerResourceResolver,
    AnswerResourceSettings,
    answer_run_resources,
)
from dlightrag.application.answer.router import AnswerModeRouter
from dlightrag.application.config.sections import AgentBrowserConfig
from dlightrag.application.errors import CorpusUnavailableError
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserBinding,
    RenderedPage,
    browser_failure,
)
from dlightrag.engine.agent.run.composer import compose
from dlightrag.engine.agent.run.contract import NO_FACTS
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.execution.agentspace_claim import (
    claim_run_agentspace,
    stage_run_session_head,
)
from dlightrag.engine.agent.run.execution.close import close_execution_resources
from dlightrag.engine.agent.run.execution.restore import (
    held_image_ids,
    restore_registry_fetches,
)
from dlightrag.engine.agent.run.lanes import (
    ensure_session_lane,
    reclaim_lane,
    record_fork_point,
    resolve_fork_seed,
)
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.resources.models import ResourceCursorError, ResourceInput
from dlightrag.engine.agent.session.ids import EntryId, LaneId, ProjectionId, SessionId
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    ContextProjectionRegister,
    SetRegister,
)
from dlightrag.engine.agent.session.transactions import (
    RegisterExpectation,
    SessionTransaction,
)
from dlightrag.engine.ai.bindings import BrowserStep, pinned_bindings
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.reasoning import best_effort_reasoning_profile
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import MODEL_ROLE_NAMES, ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.dependencies import (
    MAX_DEPENDENCY_DEFERRALS,
    DependencyRetriesExhausted,
    ProviderUnavailableError,
)
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.runtime.coordinator import RunCancellationObserved, RunSession
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError
from dlightrag.engine.runtime.records import (
    Deferred,
    RunExecutionOutcome,
    Succeeded,
    artifact_digest,
)
from dlightrag.engine.web_sources.contracts import WebSearchRequest
from tests.support.agent_browser import FakeProvider, browser_settings, idle_accounts_binding
from tests.support.assembly import stand_in_for_assembly
from tests.support.dns import public_dns
from tests.support.evidence import evidence
from tests.support.host_sandbox import HostSandboxProvider
from tests.support.in_memory_session_repository import MemoryAgentSessionRepository
from tests.support.model_connections import (
    StaticBindings,
    StaticBindingsSource,
    StaticPosition,
    static_source,
)
from tests.support.modules import (
    RESEARCH_ACCEPTED,
    RESEARCH_PLAN,
    corpus_hosts,
    registry_of,
    replacing,
)
from tests.support.plans import fast_run_plan
from tests.support.session_turns import commit_turn
from tests.support.tool_shapes import ToolShape
from tests.unit.conftest import OtlpExport, answer_image_policy
from tests.unit.test_answer_model_runtime import (
    _runtime as _answer_model_runtime,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.test_web_chains import (
    _Adapter,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.test_web_chains import (
    _service as _web_service,  # pyright: ignore[reportPrivateUsage]
)


@pytest.mark.asyncio
async def test_missing_fork_session_is_a_typed_run_conflict() -> None:
    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()

    with pytest.raises(RunExecutionError) as raised:
        await ensure_session_lane(
            repository=store,
            snapshot=await store.load(session_id),
            fencing_epoch=1,
            session_id=session_id,
            lane_id=LaneId.new(),
            source_lane_id=LaneId.main(),
        )

    assert raised.value.kind == "agent_session_conflict"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_run_id", "recorded", "kind", "remedy"),
    [
        pytest.param(None, None, "fork_point_missing", "needs a parent Run", id="no-parent"),
        pytest.param("missing", None, "fork_point_missing", "that still exists", id="parent-gone"),
        pytest.param(
            "parent", "unrecorded", "fork_point_missing", "that has one", id="no-recorded-point"
        ),
        pytest.param(
            "parent", "foreign", "fork_point_missing", "in this conversation", id="other-session"
        ),
        pytest.param(
            "parent", "head-gone", "fork_point_stale", "head is still present", id="head-gone"
        ),
    ],
)
async def test_a_fork_whose_point_cannot_be_resolved_refuses_instead_of_using_the_tip(
    parent_run_id: str | None, recorded: str | None, kind: str, remedy: str
) -> None:
    """A Fork branches only at its parent's recorded point, and names the remedy otherwise.

    Guessing the Lane tip instead is the divergence between a recorded Fork Point and a
    Lane tip.
    """
    session_id = SessionId.new()
    routing = {
        None: None,
        "unrecorded": _routing_record(session_id.value, fork_point_entry_id=None),
        "foreign": _routing_record(SessionId.new().value, fork_point_entry_id=EntryId.new().value),
        "head-gone": _routing_record(session_id.value, fork_point_entry_id=EntryId.new().value),
    }[recorded]
    store = MagicMock(load_routing=AsyncMock(return_value=routing))
    request = SimpleNamespace(
        parent_run_id=parent_run_id,
        agent_session_id=session_id.value,
        source_lane_id="main",
    )

    with pytest.raises(RunExecutionError) as raised:
        await resolve_fork_seed(
            cast(Any, store),
            cast(RunSession, MagicMock(owner_id="owner", run_id="child")),
            cast(Any, request),
            await MemoryAgentSessionRepository[None]().load(session_id),
        )

    assert raised.value.kind == kind
    assert remedy in raised.value.public_message


async def _lane_held_by(holder: str) -> tuple[MemoryAgentSessionRepository[Any], SessionId]:
    """A Session whose Lane an Operation accepted by ``holder`` holds."""
    from tests.unit.test_agent_session_runtime import _Effects, _plan, _runtime

    repository = MemoryAgentSessionRepository[Any]()
    session_id = SessionId.new()
    runtime = _runtime(repository, _Effects([]))
    runtime._holder = holder
    await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="held",
        content="a question",
        plan=_plan(),
    )
    return repository, session_id


async def _reclaimed(*, holder_ended: bool | None) -> Any:
    """The Session after another Run asks for its Lane; ``None`` is a holder with no Run row."""
    row = None if holder_ended is None else SimpleNamespace(terminal=holder_ended)
    store = MagicMock(get_run=AsyncMock(return_value=row))
    repository, session_id = await _lane_held_by("run-earlier")
    session = MagicMock(owner_id="owner", run_id="run-next")
    session.execution.session_repository = repository
    session.execution.fencing_epoch = 1
    return await reclaim_lane(
        cast(Any, store),
        cast(RunSession, session),
        await repository.load(session_id),
        LaneId.main(),
    )


def _holder(snapshot: Any) -> str | None:
    return snapshot.tree.lane(LaneId.main()).state.value.holder


async def test_a_run_leaves_the_lane_to_a_holder_that_is_still_working() -> None:
    kept = await _reclaimed(holder_ended=False)

    assert _holder(kept) == "run-earlier"


@pytest.mark.parametrize("holder_ended", [True, None], ids=["ended", "gone"])
async def test_a_run_takes_the_lane_back_from_a_holder_that_can_never_release_it(
    holder_ended: bool | None,
) -> None:
    from dlightrag.engine.agent.session.operation import OperationCancelled

    taken = await _reclaimed(holder_ended=holder_ended)

    assert _holder(taken) is None
    states = [
        record.value.state for record in taken.registers if record.ref.kind == "operation_state"
    ]
    assert [type(state) for state in states] == [OperationCancelled]
    # The question the holder never answered stays on the Lane.
    assert [entry.entry_type for entry in taken.tree.ancestry()] == ["user_message"]


async def _compact_lane(
    repository: MemoryAgentSessionRepository[None],
    session_id: SessionId,
    lane_id: LaneId,
    goal: str,
) -> Any:
    """Commit one compaction covering a Lane's head, as Fast and Research commit one."""
    from datetime import UTC
    from datetime import datetime as moment

    from dlightrag.engine.agent.session.entries import CompactionEntry
    from dlightrag.engine.agent.session.projection import (
        CompactionSummary,
        ContextProjection,
        projection_source_digest,
    )
    from dlightrag.engine.agent.session.registers import LaneHead

    snapshot = await repository.load(session_id)
    ancestry = snapshot.tree.ancestry(lane_id)
    last = ancestry[-1]
    head = snapshot.tree.lane(lane_id).head
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=last.sequence + 1,
        covered_through_sequence=last.sequence,
        summary=CompactionSummary(goal=goal).canonical_json(),
        covered_through_entry_id=last.entry_id,
        first_retained_entry_id=None,
        source_digest=projection_source_digest(
            [entry.entry_id for entry in ancestry if not isinstance(entry, CompactionEntry)]
        ),
    )
    entry = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=moment.now(UTC),
        parent_entry_id=last.entry_id,
        projection_id=projection.projection_id,
        summary=projection.summary,
        covered_through_sequence=projection.covered_through_sequence,
        first_retained_sequence=projection.first_retained_sequence,
        covered_through_entry_id=projection.covered_through_entry_id,
        first_retained_entry_id=None,
        source_digest=projection.source_digest,
    )
    register = ContextProjectionRegister(lane_id, projection)
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[entry],
            register_writes=[SetRegister(LaneHead(lane_id, entry.entry_id)), SetRegister(register)],
            expectations=[
                RegisterExpectation(head.ref, head.sequence),
                RegisterExpectation(register.ref, None),
            ],
        ),
    )
    return projection


@pytest.mark.asyncio
async def test_a_fork_refuses_a_projection_its_point_never_had() -> None:
    """The recorded projection must be the one in force at the recorded head.

    A point naming another branch's projection would seed the Fork with a summary of
    turns its ancestry never held, so it is refused; the point's own one resolves.
    """
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()

    await commit_turn(repository, session_id, "one question", "one answer")
    other = LaneId.new()
    await ensure_session_lane(
        repository=repository,
        snapshot=await repository.load(session_id),
        fencing_epoch=1,
        session_id=session_id,
        lane_id=other,
        source_lane_id=LaneId.main(),
    )
    foreign = await _compact_lane(repository, session_id, other, "Another branch.")
    own = await _compact_lane(repository, session_id, LaneId.main(), "This branch.")
    await commit_turn(repository, session_id, "two question", "two answer")
    snapshot = await repository.load(session_id)
    head = snapshot.tree.lane(LaneId.main()).head_entry_id
    assert head is not None

    async def resolve(recorded: Any) -> Any:
        store = MagicMock(
            load_routing=AsyncMock(
                return_value=_routing_record(
                    session_id.value,
                    fork_point_entry_id=head.value,
                    fork_point_projection_id=recorded.projection_id.value,
                )
            )
        )
        request = SimpleNamespace(
            parent_run_id="parent",
            agent_session_id=session_id.value,
            source_lane_id="main",
        )
        return await resolve_fork_seed(
            cast(Any, store),
            cast(RunSession, MagicMock(owner_id="owner", run_id="child")),
            cast(Any, request),
            snapshot,
        )

    seeded_head, seeded = await resolve(own)
    assert seeded_head == head
    assert seeded is not None and seeded.projection_id == own.projection_id
    with pytest.raises(RunExecutionError) as raised:
        await resolve(foreign)
    assert raised.value.kind == "fork_point_stale"


async def test_a_run_missing_the_plan_of_a_mode_it_may_resolve_to_is_refused_before_routing() -> (
    None
):
    """Acceptance pinned a Plan for every valid mode, so a Run that holds fewer was accepted by an
    earlier release: it is refused at the door, and no model is asked where it should run."""
    from dlightrag.application.answer.execution.input import AnswerRunInput
    from dlightrag.application.answer.records.routing import RoutingRecord

    store = MagicMock(
        load_routing=AsyncMock(
            return_value=RoutingRecord(
                requested_mode="auto",
                valid_modes=("fast", "research"),
                resolved_mode=None,
                agent_session_id=SessionId.new().value,
                agent_lane_id="main",
                source_lane_id=None,
            )
        )
    )
    models = MagicMock()
    models.new_highlight_model.side_effect = AssertionError("routing ran")
    request = AnswerRunInput(
        query="why",
        workspaces=("default",),
        pinned_models=_pinned_models(),
        context_policy_revision=CONTEXT_POLICY_REVISION,
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint="one-plan",
        resource_identity=new_resource_identity(),
        agent_session_id=SessionId.new().value,
        agent_lane_id="main",
        fast_run_plan=fast_run_plan(),
    )

    with pytest.raises(IncompatibleActiveRunError, match="research Plan"):
        await ensure_resolved_mode(
            cast(Any, store),
            models,
            cast(RunSession, MagicMock(owner_id="owner", run_id="run")),
            request,
            cast(Any, StaticBindings()),
            history=[],
        )


def _routing_record(
    session_id: str,
    *,
    fork_point_entry_id: str | None,
    fork_point_projection_id: str | None = None,
    agent_lane_id: str = "main",
) -> Any:
    from dlightrag.application.answer.records.routing import RoutingRecord

    return RoutingRecord(
        requested_mode="fast",
        valid_modes=("fast",),
        resolved_mode="fast",
        agent_session_id=session_id,
        agent_lane_id=agent_lane_id,
        source_lane_id=None,
        fork_point_entry_id=fork_point_entry_id,
        fork_point_projection_id=fork_point_projection_id,
    )


def _fingerprint(role: str) -> ModelInvocationFingerprint:
    return ModelInvocationFingerprint("openai", f"test-{role}", None, "chat_completion")


def _pinned_roles() -> dict[str, Any]:
    """The models `_pinned_models` states, role by role."""
    return {role: ModelSettings(model=f"test-{role}") for role in MODEL_ROLE_NAMES}


def _executor(**overrides: Any) -> AnswerExecutor:
    executor = AnswerExecutor(
        **{
            "store": MagicMock(),
            "blob_store": MagicMock(),
            "warm": Mock(),
            "retrieve": AsyncMock(),
            "planning": MagicMock(),
            "models": MagicMock(),
            "capabilities": MagicMock(),
            "resources": MagicMock(),
            "settings": AnswerExecutorSettings(
                default_top_k=10,
                default_chunk_top_k=20,
                semantic_highlights=SemanticHighlightSettings(
                    enabled=True,
                    timeout=10.0,
                    max_concurrency=8,
                    batch_size=8,
                    max_input_chars=4096,
                    cache_size=500,
                ),
            ),
            "telemetry": NOOP_TELEMETRY,
            # The models a Run accepted before the pin existed was accepted with (`_pinned_models`).
            "bindings": static_source(ModelSettings(model="test-default"), **_pinned_roles()),
            "agent_layers": DeclaredLayers(),
            "sandbox": HostSandboxProvider(),
            "modules": registry_of(ToolShape(environment=True), Path()),
            **overrides,
        }
    )

    # These unit doubles replace execution; dedicated model-contract tests exercise preflight.
    executor.validate_active_prepared_input = Mock()
    return executor


async def test_markdown_artifacts_keep_independent_citation_sources(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Primary fact [1-1].", encoding="utf-8")
    (root / "appendix.md").write_text("Appendix fact [2-1].", encoding="utf-8")
    contexts = {
        "chunks": [
            {
                "chunk_id": "chunk-primary",
                "reference_id": "1",
                "file_path": "primary.pdf",
                "content": "Primary fact.",
                "_workspace": "default",
                "full_doc_id": "doc-primary",
                "metadata": {
                    "source_uri": "local://default/primary.pdf",
                    "source_download_locator": "/private/primary.pdf",
                    "source_file_name": "primary.pdf",
                },
            },
            {
                "chunk_id": "chunk-appendix",
                "reference_id": "2",
                "file_path": "appendix.pdf",
                "content": "Appendix fact.",
                "_workspace": "default",
                "full_doc_id": "doc-appendix",
                "metadata": {
                    "source_uri": "local://default/appendix.pdf",
                    "source_download_locator": "/private/appendix.pdf",
                    "source_file_name": "appendix.pdf",
                },
            },
        ]
    }

    plan = await publication_plan(
        root,
        answer=("[Open analysis](artifact:analysis.md) [Open appendix](artifact:appendix.md)"),
        attachments=(
            prepare_artifact_attachment(root, path="analysis.md"),
            prepare_artifact_attachment(root, path="appendix.md"),
        ),
        limits=PublicationLimits(),
        evidence=evidence(contexts),
    )

    publications, descriptors, artifact_sources = stage_publications(
        plan=plan,
        answer=plan.answer,
        session_id="01930000-0000-7000-8000-000000000001",
    )

    resource_by_filename = {
        str(descriptor["filename"]): str(descriptor["resource_id"]) for descriptor in descriptors
    }
    assert [source.id for source in artifact_sources[resource_by_filename["analysis.md"]]] == ["1"]
    assert [source.id for source in artifact_sources[resource_by_filename["appendix.md"]]] == ["2"]
    content_by_filename = {
        publication.filename: publication.content for publication in publications
    }
    assert content_by_filename["analysis.md"] == b"Primary fact [1-1]."
    assert content_by_filename["appendix.md"] == b"Appendix fact [2-1]."


async def test_research_declarations_include_every_configured_surface_without_binding(
    monkeypatch,
) -> None:
    from dlightrag.agent_modules.artifacts.module import ArtifactsModule
    from dlightrag.agent_modules.child_sessions.module import ChildSessionsModule
    from dlightrag.agent_modules.corpus.module import CorpusModule
    from dlightrag.agent_modules.environment.module import EnvironmentModule
    from dlightrag.agent_modules.resources.module import ResourcesModule
    from dlightrag.agent_modules.skills.module import SkillsModule
    from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment
    from dlightrag.engine.agent.skills import SkillsBundle, SkillsBundleFactory
    from dlightrag.engine.agent.tools.contracts import (
        ToolDeclaration,
    )
    from tests.support.modules import allowlist_egress, door_declarations

    async def memory_capability(**_kwargs: Any) -> tuple[bool, int]:
        return enabled, 0

    def modules() -> Any:
        return (
            CorpusModule(),
            ResourcesModule(),
            EnvironmentModule(available=True, egress=allowlist_egress),
            ArtifactsModule(available=True),
            ChildSessionsModule(),
            ProfileMemoryModule(MagicMock(), capability=memory_capability),
            SkillsModule(SkillsBundleFactory(global_root=Path("/nonexistent-global-skills"))),
        )

    def forbid_execution_setup(*_args, **_kwargs):
        raise AssertionError("acceptance must use declarations without runtime setup")

    monkeypatch.setattr(AgentspaceEnvironment, "__init__", forbid_execution_setup)
    monkeypatch.setattr(SkillsBundleFactory, "__call__", forbid_execution_setup)
    monkeypatch.setattr(SkillsBundle, "catalog", forbid_execution_setup)
    enabled = True
    declarations = await door_declarations(modules())
    assert all(type(tool) is ToolDeclaration for tool in declarations)
    names = {tool.name for tool in declarations}

    assert {
        "read",
        "write",
        "materialize",
        "edit",
        "attach_artifact",
        "grep",
        "bash",
        "spawn_agent",
        "subagent_status",
        "wait_subagent",
        "read_subagent",
        "cancel_subagent",
        "steer_subagent",
        "continue_subagent",
        "reply_subagent",
        "memory_remember",
        "memory_forget",
        "memory_undo",
        "memory_lookup",
        "load_skill",
    } <= names
    enabled = False
    without_memory = await door_declarations(modules())
    memory_tools = {"memory_remember", "memory_forget", "memory_undo", "memory_lookup"}
    assert not memory_tools & {tool.name for tool in without_memory}


async def _deployment_declarations(
    config: Any, monkeypatch: pytest.MonkeyPatch, *, may_register: bool = True
) -> dict[str, Any]:
    """What the deployment's own Modules declare at the door for a Run that may register or not.

    The ones that read the database are left out: they do not change what a browser declares.
    """
    from dlightrag._compose import _compose
    from tests.support.modules import door_declarations

    modules = [
        module
        for module in _compose(config).answers.runs._modules  # pyright: ignore[reportPrivateUsage]
        if module.key in {"corpus", "resources", "browser", "child_sessions"}
    ]

    async def pinned(**_kwargs: Any) -> bool:
        return may_register

    for module in modules:
        if module.key == "browser":
            monkeypatch.setattr(module, "_may_register", pinned)
    return {tool.name: tool for tool in await door_declarations(modules)}


async def test_a_deployment_offers_a_rendered_read_exactly_when_it_configures_an_agent_browser(
    test_config: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = AgentBrowserConfig(
        endpoints=("ws://agent-browser-1:3000/",), egress_proxy="http://agent-browser-egress:3128"
    )
    agent = test_config.answer.agent.model_copy(update={"browser": pool})
    configured = test_config.model_copy(
        update={"answer": test_config.answer.model_copy(update={"agent": agent})}
    )

    async def read_properties(config: Any) -> dict[str, Any]:
        declared = await _deployment_declarations(config, monkeypatch)
        return declared["read_resource"].definition.parameters["properties"]

    assert "rendered" in await read_properties(configured)
    assert "rendered" not in await read_properties(test_config)


@pytest.mark.parametrize(
    ("allowed", "pinned", "mailbox"),
    [
        (True, True, False),
        (True, True, True),
        (True, False, True),
        # A deployment that does not allow registration pins every Run to not registering.
        (False, False, True),
        (False, False, False),
    ],
    ids=["registers", "registers-and-mail", "owner-off", "not-allowed", "not-allowed-no-mail"],
)
async def test_a_deployment_with_a_browser_offers_login_and_the_inbox_it_can_read_and_register_as_pinned(
    test_config: Any, monkeypatch: pytest.MonkeyPatch, allowed: bool, pinned: bool, mailbox: bool
) -> None:
    from dlightrag._compose import _compose
    from dlightrag.application.config.sections import AgentMailboxConfig

    pool = AgentBrowserConfig(
        endpoints=("ws://agent-browser-1:3000/",),
        egress_proxy="http://agent-browser-egress:3128",
        account_registration=allowed,
    )
    inbox = AgentMailboxConfig(
        bucket="agent-mail",
        alias_domain="mail.example",
        access_key_id="fixture-key-id",
        secret_access_key="fixture-secret-key",
    )
    agent = test_config.answer.agent.model_copy(
        update={"browser": pool, "mailbox": inbox if mailbox else AgentMailboxConfig()}
    )
    configured = test_config.model_copy(
        update={"answer": test_config.answer.model_copy(update={"agent": agent})}
    )

    async def browser_actions(config: Any) -> set[str]:
        browser = (await _deployment_declarations(config, monkeypatch, may_register=pinned)).get(
            "browser"
        )
        if browser is None:
            return set()
        return set(browser.definition.parameters["properties"]["action"]["enum"])

    # Login needs only the Run's accounts, which every deployment with a browser composes, and the
    # inbox only the mailbox: neither depends on whether the Agent may register.
    assert await browser_actions(configured) & {"register", "login", "inbox"} == (
        {"login"} | ({"register"} if pinned else set()) | ({"inbox"} if mailbox else set())
    )
    # Health says what was composed, from the configuration alone.
    health = _compose(configured).health.agent_browser
    assert (health["accounts"], health["registration"], health["mailbox"]) == (
        True,
        allowed,
        mailbox,
    )
    # A deployment with no Agent Browser has no browser tool, and so no account actions.
    assert await browser_actions(test_config) == set()


@pytest.mark.parametrize(
    ("browser", "flag", "allowed"),
    [(False, True, False), (False, False, False), (True, False, False), (True, True, True)],
    ids=["no-browser", "no-browser-flag-off", "flag-off", "allowed"],
)
async def test_a_deployment_allows_registration_only_with_an_agent_browser_and_the_flag_on(
    test_config: Any, browser: bool, flag: bool, allowed: bool
) -> None:
    from dlightrag._compose import _compose

    pool = (
        AgentBrowserConfig(
            endpoints=("ws://agent-browser-1:3000/",),
            egress_proxy="http://agent-browser-egress:3128",
        )
        if browser
        else test_config.answer.agent.browser
    )
    agent = test_config.answer.agent.model_copy(
        update={"browser": pool.model_copy(update={"account_registration": flag})}
    )
    configured = test_config.model_copy(
        update={"answer": test_config.answer.model_copy(update={"agent": agent})}
    )

    components = _compose(configured)

    assert components.health.agent_browser["registration"] is allowed
    if not allowed:
        # Acceptance takes the same answer, so no Run of any owner may register whatever their
        # switch says, and a deployment that does not allow it never asks the owner's switch.
        assert await components.agent_accounts.may_register(owner_id="alice") is False


async def test_a_research_runs_browser_tool_drives_the_browser_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.agent.run.agent_browser.contracts import (
        BrowserHolder,
    )
    from dlightrag.engine.agent.run.agent_browser.run import (
        RunAgentBrowser,
        RunBrowsing,
    )
    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from tests.support.agent_browser import idle_accounts
    from tests.support.dns import public_dns
    from tests.support.tool_helpers import tool_runtime
    from tests.unit.test_child_model_roles import _prepared_executor

    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    provider = FakeProvider()
    holder = BrowserHolder("owner", "11111111-1111-1111-1111-111111111111", "worker", 1)
    run_browser = RunAgentBrowser(provider, holder, browser_settings())

    async with ResourceRegistry() as registry:
        _, orchestrator, *_ = await _prepared_executor(
            monkeypatch, registry=registry, browsing=RunBrowsing(run_browser, idle_accounts())
        )
        tools = {tool.name: tool for tool in orchestrator.prepare_run("question").tools}

        opened = await tools["browser"].execute(
            tools["browser"].input_model.model_validate(
                {"action": "navigate", "url": "http://a.example/"}
            ),
            tool_runtime(tool_name="browser"),
        )

        assert opened.text_content.startswith("[browser: navigate | page: http://a.example/")
        assert provider.leased == 1
    await run_browser.aclose()


async def test_a_research_runs_browser_tool_acts_on_the_agent_accounts_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.agent.run.agent_browser.contracts import (
        BrowserHolder,
    )
    from dlightrag.engine.agent.run.agent_browser.run import (
        RunAgentBrowser,
        RunBrowsing,
    )
    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from tests.support.agent_browser import idle_accounts
    from tests.support.tool_helpers import tool_runtime
    from tests.unit.test_child_model_roles import _prepared_executor

    holder = BrowserHolder("owner", "11111111-1111-1111-1111-111111111111", "worker", 1)
    # A deployment whose key ring is missing: the account actions are offered, and refuse.
    keyless = idle_accounts()

    run_browser = RunAgentBrowser(FakeProvider(), holder, browser_settings())
    async with ResourceRegistry() as registry:
        _, orchestrator, *_ = await _prepared_executor(
            monkeypatch, registry=registry, browsing=RunBrowsing(run_browser, keyless)
        )
        tool = {tool.name: tool for tool in orchestrator.prepare_run("question").tools}["browser"]

    refused = await tool.execute(
        tool.input_model.model_validate({"action": "login", "email_ref": "e1"}),
        tool_runtime(tool_name="browser"),
    )
    assert refused.is_error and refused.text_content.startswith("Agent Accounts are unavailable")


async def test_a_research_runs_materialize_tool_copies_from_the_registry_it_was_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dlightrag.engine.agent.run.agentspace import RunAgentspace
    from dlightrag.engine.agent.run.resources.models import ResourceInput
    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from tests.support.host_sandbox import HostEnvironment
    from tests.support.tool_helpers import tool_runtime
    from tests.unit.test_child_model_roles import _prepared_executor

    async with ResourceRegistry() as registry:
        resource_id = registry.register(
            ResourceInput(filename="data.csv", declared_mime="text/csv", content=b"a,b\r\n1,2\r\n")
        )
        _, orchestrator, *_ = await _prepared_executor(monkeypatch, registry=registry)
        orchestrator.bind_agentspace(
            RunAgentspace(
                epoch=1,
                workspace=tmp_path,
                spill_dir=tmp_path / "spill",
                environment=HostEnvironment(tmp_path),
            )
        )
        tools = {tool.name: tool for tool in orchestrator.prepare_run("question").tools}

        copied = await tools["materialize"].execute(
            tools["materialize"].input_model.model_validate(
                {"resource_id": resource_id, "path": "tmp/data.csv"}
            ),
            tool_runtime(tool_name="materialize"),
        )

        assert copied.is_error is False, copied.text_content
        assert (tmp_path / "tmp/data.csv").read_bytes() == b"a,b\r\n1,2\r\n"


@pytest.mark.parametrize("sandbox", [True, False], ids=["sandboxed", "unsandboxed"])
def test_a_deployment_reports_the_chromium_sandbox_it_configures_for_its_agent_browser(
    test_config: Any, sandbox: bool
) -> None:
    from dlightrag._compose import _compose

    pool = AgentBrowserConfig(
        endpoints=("ws://agent-browser-1:3000/",),
        egress_proxy="http://agent-browser-egress:3128",
        chromium_sandbox=sandbox,
    )
    agent = test_config.answer.agent.model_copy(update={"browser": pool})
    configured = test_config.model_copy(
        update={"answer": test_config.answer.model_copy(update={"agent": agent})}
    )

    assert _compose(configured).health.agent_browser == {
        "state": "configured",
        "endpoints": 1,
        "sandbox": sandbox,
        "accounts": True,
        "registration": True,
        "mailbox": False,
    }


async def test_closing_the_executor_closes_the_browser_pool() -> None:
    provider = FakeProvider()
    executor = _executor(
        browser=AgentBrowserBinding(provider, browser_settings(), idle_accounts_binding())
    )

    await executor.aclose()

    assert provider.closed is True


async def test_acceptance_plan_matches_runtime_tool_composition(tmp_path: Path) -> None:
    from dlightrag.agent_modules.artifacts.module import ArtifactsModule
    from dlightrag.agent_modules.child_sessions.module import ChildSessionsModule
    from dlightrag.agent_modules.corpus.module import CorpusModule
    from dlightrag.agent_modules.environment.module import EnvironmentModule
    from dlightrag.agent_modules.resources.module import ResourcesModule
    from dlightrag.agent_modules.skills.module import SkillsModule
    from dlightrag.engine.agent.run.children.subagents import SubagentHost
    from dlightrag.engine.agent.run.composer import bind, compose, restore_pins
    from tests.support.host_sandbox import HostEnvironment
    from tests.support.modules import allowlist_egress, door_declarations, run_services

    modules = (
        CorpusModule(),
        ResourcesModule(),
        EnvironmentModule(available=True, egress=allowlist_egress),
        ArtifactsModule(available=True),
        ChildSessionsModule(),
        SkillsModule(None),
    )
    accepted = await door_declarations(modules)

    async def retrieve(_query: str) -> Any:
        raise RuntimeError("tool definitions are never executed")

    async def read_resource(_request: Any, _runtime: Any) -> Any:
        raise RuntimeError("tool definitions are never executed")

    run = run_services(
        hosts=corpus_hosts(retrieve),
        resource_reader=read_resource,
        environment=HostEnvironment(tmp_path),
        artifacts_root=tmp_path / "artifacts",
        publication_limits=_executor()._settings.publication,
        subagent_host=SubagentHost(model_guidance=""),
    )
    pins = restore_pins(modules, RESEARCH_ACCEPTED, run)
    runtime_tools = bind(modules, pins, compose(modules, pins), run)
    runtime_by_name = {tool.name: tool for tool in runtime_tools}
    runtime_surface = tuple(runtime_by_name[tool.name] for tool in accepted)

    accepted_plan = AgentRunPlan.from_tools(
        accepted,
        model_role="query",
        context_policy_revision="policy-1",
    )
    runtime_plan = AgentRunPlan.from_tools(
        runtime_surface,
        model_role="query",
        context_policy_revision="policy-1",
    )

    assert runtime_plan.digest == accepted_plan.digest


def test_execution_rejects_tools_that_differ_from_the_accepted_agent_plan() -> None:
    from pydantic import BaseModel

    from dlightrag.engine.agent.tools.contracts import (
        AgentTool,
        ToolResult,
    )
    from dlightrag.engine.runtime.errors import IncompatibleActiveRunError

    class Args(BaseModel):
        value: str

    async def execute(_args: BaseModel, _runtime: object) -> ToolResult:
        return ToolResult.text("unused")

    accepted_tool = AgentTool("lookup", "Accepted description.", Args, execute=execute)
    plan = AgentRunPlan.from_tools(
        (accepted_tool,),
        model_role="query",
        context_policy_revision="policy-1",
    )
    request = MagicMock(agent_run_plan=plan, context_policy_revision="policy-1")

    validate_pinned_agent_run_plan(request, (accepted_tool,))
    with pytest.raises(IncompatibleActiveRunError, match="missing"):
        validate_pinned_agent_run_plan(
            MagicMock(agent_run_plan=None),
            (accepted_tool,),
        )
    with pytest.raises(IncompatibleActiveRunError, match="differs"):
        validate_pinned_agent_run_plan(
            request,
            (AgentTool("lookup", "Changed description.", Args, execute=execute),),
        )


def test_pinned_model_profile_preserves_unverified_reasoning_semantics() -> None:
    pinned = PinnedModelProfile(
        role="query",
        fingerprint=_fingerprint("query"),
        profile=ModelProfile(
            context_window_tokens=10_000,
            max_output_tokens=8_000,
            reasoning=best_effort_reasoning_profile("openrouter"),
        ),
    )

    serialized = pinned.as_json()
    restored = PinnedModelProfile.from_json(serialized)

    assert serialized["fingerprint"]["api_family"] == "chat_completion"
    assert restored == pinned
    assert restored.profile.reasoning is not None
    assert restored.profile.reasoning.best_effort is True


def test_a_run_reads_its_capacity_from_its_pins_alone() -> None:
    from dlightrag.application.answer.execution.input import pinned_profiles
    from dlightrag.engine.runtime.errors import IncompatibleActiveRunError

    pins = tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=_fingerprint(role),
            profile=ModelProfile(context_window_tokens=10_000 + index),
            reasoning_settings={"ordinary": None, "agentic": None},
        )
        for index, role in enumerate(("extract", "keyword", "query", "vlm", "default"))
    )
    assert pinned_profiles(pins) == {pin.role: pin.profile for pin in pins}
    with pytest.raises(IncompatibleActiveRunError, match="complete pinned model role set"):
        pinned_profiles(pins[:-1])


def _resource_resolver(models: Any = None) -> AnswerResourceResolver:
    capabilities = MagicMock()
    capabilities.refresh_answer = AsyncMock(
        return_value=AnswerCapabilities(
            answer=AnswerImageCapability(
                status="supported",
                configured_ceiling=3,
                effective_max_images=3,
                provider="test",
                base_url=None,
                model="test-model",
                failure_kind=None,
            ),
            vlm_status="unknown",
        )
    )
    return AnswerResourceResolver(
        settings=AnswerResourceSettings(
            max_attachments=6,
            max_attachment_bytes=10_000_000,
            max_total_attachment_bytes=20_000_000,
            image_max_bytes=5_000_000,
            image_max_pixels=4_000_000,
        ),
        models=models or MagicMock(),
        capabilities=capabilities,
    )


async def test_a_run_mints_its_handles_and_cursors_from_its_own_identity() -> None:
    identity = new_resource_identity()
    resources = [
        ResourceInput(url="https://example.com/report"),
        ResourceInput(
            filename="notes.txt", content="".join(f"line {n}\n" for n in range(400)).encode()
        ),
    ]

    # Two resolvers stand for the process that accepted the Run and the one that
    # resumes it: nothing either one holds takes part in a handle or a cursor.
    first = _resource_resolver().build_resource_context(resources, resource_identity=identity)
    resumed = _resource_resolver().build_resource_context(resources, resource_identity=identity)
    other = _resource_resolver().build_resource_context(
        resources, resource_identity=new_resource_identity()
    )

    handles = [entry.resource_id for entry in first.manifest()]
    assert handles == [entry.resource_id for entry in resumed.manifest()]
    assert set(handles).isdisjoint(entry.resource_id for entry in other.manifest())
    page = await first.read(handles[1], max_window_tokens=200)
    assert page.next_cursor is not None
    continued = await resumed.read(handles[1], cursor=page.next_cursor, max_window_tokens=200)
    assert continued.content
    with pytest.raises(ResourceCursorError):
        await other.read(
            other.manifest()[1].resource_id, cursor=page.next_cursor, max_window_tokens=200
        )


def test_a_resume_under_rotated_database_credentials_mints_the_same_handles(
    test_config: Any,
) -> None:
    from dlightrag._compose import _compose

    postgres = test_config.storage.postgres
    rotated = test_config.model_copy(
        update={
            "storage": test_config.storage.model_copy(
                update={"postgres": postgres.model_copy(update={"password": "rotated"})}
            )
        }
    )
    identity = new_resource_identity()
    resources = [ResourceInput(url="https://example.com/report")]

    handles = [
        _compose(config)
        .coordinator._executors["answer"]
        ._resources.build_resource_context(resources, resource_identity=identity)
        .manifest()[0]
        .resource_id
        for config in (test_config, rotated)
    ]

    assert handles[0] == handles[1]


@pytest.mark.parametrize(
    ("chain", "renderer", "browser_expected", "asked"),
    [
        pytest.param(
            ("exa", "tavily", "deepseek", "browser"),
            True,
            True,
            ["exa+tavily+deepseek", "browser"],
            id="ends-in-browser",
        ),
        pytest.param(
            ("exa", "tavily"), True, True, ["exa+tavily"], id="a-chain-without-it-has-no-browser"
        ),
        pytest.param(("browser",), True, True, ["browser"], id="no-hosted-provider"),
        pytest.param(
            ("exa", "browser", "tavily"), True, True, ["exa", "browser", "tavily"], id="between"
        ),
        pytest.param(("browser", "exa"), True, True, ["browser", "exa"], id="first"),
        pytest.param(
            ("exa", "browser", "tavily"), False, False, ["exa+tavily"], id="fast-has-no-browser"
        ),
        pytest.param(
            ("exa", "browser", "tavily"),
            False,
            True,
            ["exa+browser+tavily"],
            id="research-without-one-passes-it-over",
        ),
        pytest.param(("browser",), False, True, [], id="research-without-one-and-nothing-hosted"),
        pytest.param(
            ("deepseek", "browser", "exa"),
            True,
            True,
            ["deepseek", "browser", "exa"],
            id="deepseek-first",
        ),
    ],
)
async def test_a_run_tries_hosted_providers_and_its_browser_in_the_pinned_order(
    monkeypatch: pytest.MonkeyPatch,
    chain: tuple[str, ...],
    renderer: bool,
    browser_expected: bool,
    asked: list[str],
) -> None:
    """The pinned chain decides what a Run asks, and when.

    The browser is a position only where the chain names it. A Run with no renderer asks the
    hosted providers around it as one. Fast has none by design and skips the position; a Research
    Run whose deployment has none (or turned it off after the chain was published) hands it to the
    hosted step, which passes it over as unavailable and says so.
    """

    async def blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("HTTP 403")

    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", blocked)
    calls: list[str] = []

    async def extract(url: str, *, positions: tuple[Any, ...]) -> Any:
        calls.append("+".join(position.adapter for position in positions))
        raise RuntimeError("no text")

    async def render(url: str) -> RenderedPage:
        calls.append("browser")
        raise browser_failure("unreachable")

    registry = _resource_resolver().build_resource_context(
        [ResourceInput(url="https://example.com/report")],
        web_sources=cast(Any, SimpleNamespace(extract=extract)),
        extract_positions=tuple(
            BrowserStep() if adapter == "browser" else StaticPosition(adapter) for adapter in chain
        ),
        page_renderer=render if renderer else None,
        resource_identity=new_resource_identity(),
        browser_expected=browser_expected,
    )

    await registry.read(registry.manifest()[0].resource_id, max_window_tokens=2000)

    assert calls == asked


def _web_runtime(adapters: dict[str, _Adapter]) -> AnswerModelRuntime:
    """A model runtime whose Web accounts are these adapters."""
    runtime = _answer_model_runtime()
    runtime._web = _web_service(adapters)[0]  # pyright: ignore[reportPrivateUsage]
    return runtime


async def test_a_runs_web_chains_are_those_of_the_revision_it_pinned_and_not_the_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolved the way the executor resolves them, a Run pinned on a revision with Search and a
    hosted Extract position keeps both after a publication that has neither: its tools and its
    plan, its Search and the chain a read walks."""

    async def blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("HTTP 403")

    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", blocked)
    adapters = {
        "exa": _Adapter("exa"),
        "tavily": _Adapter("tavily"),
        "deepseek": _Adapter("deepseek"),
    }
    runtime = _web_runtime(adapters)
    resolver = _resource_resolver(runtime)
    source = StaticBindingsSource(
        StaticBindings(revision="sha256:one").with_uses(
            web_search=[StaticPosition("exa")],
            web_extract=[StaticPosition("tavily"), BrowserStep()],
        )
    )
    source.publish(
        StaticBindings(revision="sha256:two").with_uses(web_extract=[StaticPosition("deepseek")])
    )

    async def resolved_on(revision: str) -> Any:
        return await resolver.resolve(
            [ResourceInput(url="https://example.com/report")],
            bindings=await pinned_bindings(source, revision),
            models=_request_models(query_images=False, vlm_images=False),
            confirm_image_context=AsyncMock(),
            holds_tools=True,
            resource_identity=new_resource_identity(),
        )

    def tools(web: Any) -> Any:
        searching = web is not None and web.search_enabled
        pins = {"corpus": NO_FACTS, **({"web_search": NO_FACTS} if searching else {})}
        return compose(registry_of(ToolShape(), Path()), pins).declarations

    pinned = await resolved_on("sha256:one")
    moved = await resolved_on("sha256:two")
    plan = AgentRunPlan.from_tools(
        tools(pinned.web_sources), model_role="query", context_policy_revision="policy"
    )
    request = MagicMock(agent_run_plan=plan, context_policy_revision="policy")

    assert pinned.web_sources.search_enabled and not moved.web_sources.search_enabled
    # The plan the Run was accepted with holds on the revision it pinned, and only on that one.
    validate_pinned_agent_run_plan(request, tools(pinned.web_sources))
    with pytest.raises(IncompatibleActiveRunError, match="differs"):
        validate_pinned_agent_run_plan(request, tools(moved.web_sources))
    assert (await pinned.web_sources.search(WebSearchRequest("q"))).provider == "exa"
    # A read walks the extract chain of the pin: tavily, and not the head's deepseek.
    registry = pinned.registry
    await registry.read(registry.manifest()[0].resource_id, max_window_tokens=2000)
    assert (adapters["tavily"].calls, adapters["deepseek"].calls) == (1, 0)


async def test_the_mode_router_offers_search_where_the_pinned_revision_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _web_runtime({"exa": _Adapter("exa")})
    pinned = StaticBindings(revision="sha256:one").with_uses(web_search=[StaticPosition("exa")])
    offered: list[bool] = []

    async def choose(_router: AnswerModeRouter, **kwargs: Any) -> str:
        offered.append(kwargs["web_search"])
        return "research"

    monkeypatch.setattr(AnswerModeRouter, "choose", choose)
    monkeypatch.setattr(
        runtime,
        "new_highlight_model",
        lambda _bindings: (SimpleNamespace(aclose=AsyncMock()), NOOP_TELEMETRY),
    )

    mode = await route_with_model(
        runtime,
        cast(Any, SimpleNamespace(query="q", attachments=(), history_attachments=())),
        pinned,
        history=(),
        valid_modes=("fast", "research"),
    )

    assert (mode, offered) == ("research", [True])


def _png_bytes(color: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _multimodal_resolver(
    capability: AnswerImageCapability,
    *,
    policy_overrides: Mapping[str, int] | None = None,
) -> AnswerResourceResolver:
    models = MagicMock()
    models.web_sources.return_value = None
    models.vlm_func.return_value = AsyncMock()
    capabilities = MagicMock()
    overrides = dict(policy_overrides or {})
    capabilities.answer_image_policy.side_effect = lambda profile: answer_image_policy(
        max_images=capability.configured_ceiling if profile.supports_images else 0,
        **overrides,
    )
    capabilities.vlm_image_policy.side_effect = lambda profile: answer_image_policy(
        max_images=capability.configured_ceiling if profile.supports_images else 0,
        **overrides,
    )
    return AnswerResourceResolver(
        settings=AnswerResourceSettings(
            max_attachments=6,
            max_attachment_bytes=10_000_000,
            max_total_attachment_bytes=20_000_000,
            image_max_bytes=5_000_000,
            image_max_pixels=4_000_000,
        ),
        models=models,
        capabilities=capabilities,
    )


def _image_capability(
    status: str,
    *,
    configured_ceiling: int = 3,
) -> AnswerImageCapability:
    return AnswerImageCapability(
        status=cast(Any, status),
        configured_ceiling=configured_ceiling,
        effective_max_images=configured_ceiling if status == "supported" else 0,
        provider="test",
        base_url=None,
        model="test-model",
        failure_kind=None,
    )


def _request_models(*, query_images: bool, vlm_images: bool) -> RequestModelContext:
    return RequestModelContext(
        extract=ModelProfile(context_window_tokens=100_000),
        query=ModelProfile(context_window_tokens=100_000, supports_images=query_images),
        vlm=ModelProfile(context_window_tokens=100_000, supports_images=vlm_images),
    )


async def test_the_owners_memory_may_be_used_while_the_run_pin_and_the_setting_agree() -> None:
    """No settings checker leaves memory on, a Run accepted with it off keeps it off, and the
    owner's current setting and epoch decide for a Run accepted with it on."""
    from dlightrag.agent_modules.profile_memory.memory import ENABLED_PIN, EPOCH_PIN
    from dlightrag.engine.agent.run.bindings import ResearchToolClaim
    from dlightrag.engine.agent.run.contract import Accepted

    claim = ResearchToolClaim("o", "run", "worker", 1, AsyncMock())

    async def allowed(module: ProfileMemoryModule, **pins: Any) -> bool:
        access = await module.resolve(Accepted(plan=RESEARCH_PLAN, prepared=pins), claim)
        return access.allowed

    assert await allowed(ProfileMemoryModule(None)) is True
    assert await allowed(ProfileMemoryModule(None), **{ENABLED_PIN: False}) is False

    calls: list[tuple[str, int]] = []

    async def current(*, owner_id: str, epoch: int) -> bool:
        calls.append((owner_id, epoch))
        return epoch == 4

    module = ProfileMemoryModule(None, capability_current=current)
    assert await allowed(module, **{EPOCH_PIN: 4}) is True
    assert await allowed(module, **{EPOCH_PIN: 3}) is False
    assert await allowed(module, **{ENABLED_PIN: False, EPOCH_PIN: 4}) is False
    assert calls == [("o", 4), ("o", 3)]


async def test_child_model_calls_inherit_run_scheduler_ownership() -> None:
    scheduler = ModelScheduler(max_concurrency=1)
    first_started = asyncio.Event()
    second_queued = asyncio.Event()
    release_first = asyncio.Event()
    order: list[str] = []

    async def operation(label: str, *, block: bool = False) -> str:
        order.append(label)
        if block:
            first_started.set()
            await release_first.wait()
        return label

    async def execute(session: Any, _run_trace: Any, _attempt: Any) -> RunExecutionOutcome:
        if session.run_id == "run-a":
            first = asyncio.create_task(scheduler.run(lambda: operation("a1", block=True)))
            await first_started.wait()
            second = asyncio.create_task(scheduler.run(lambda: operation("a2")))
            await asyncio.sleep(0)
            second_queued.set()
            await asyncio.gather(first, second)
            return Succeeded({"run": "a"})
        await scheduler.run(lambda: operation("b1"))
        return Succeeded({"run": "b"})

    executor = _executor()
    executor._execute = execute  # type: ignore[method-assign]
    run_a = asyncio.create_task(
        executor.execute(cast(RunSession, MagicMock(owner_id="owner", run_id="run-a")))
    )
    await second_queued.wait()
    run_b = asyncio.create_task(
        executor.execute(cast(RunSession, MagicMock(owner_id="owner", run_id="run-b")))
    )
    await asyncio.sleep(0)
    release_first.set()

    assert await asyncio.gather(run_a, run_b) == [
        Succeeded({"run": "a"}),
        Succeeded({"run": "b"}),
    ]
    assert order == ["a1", "b1", "a2"]


async def test_actionable_answer_errors_keep_their_public_message() -> None:
    executor = _executor()
    executor._execute = AsyncMock(  # type: ignore[method-assign]
        side_effect=RunInputOverflowError("Attached documents exceed the context window.")
    )

    with pytest.raises(RunExecutionError) as raised:
        await executor.execute(cast(RunSession, MagicMock()))

    assert raised.value.kind == "ANSWER_INPUT_OVERFLOW"
    assert raised.value.public_message == "Attached documents exceed the context window."


@pytest.mark.parametrize(
    ("error", "checkpoint_key"),
    [
        (CorpusUnavailableError("offline"), "corpus_unavailable_attempt"),
        (ProviderUnavailableError(), "providers_unavailable_attempt"),
    ],
)
async def test_transient_answer_dependency_interruption_defers_same_run(
    error: Exception,
    checkpoint_key: str,
) -> None:
    now = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    executor = _executor()
    executor._now = lambda: now
    executor._execute = AsyncMock(side_effect=error)  # type: ignore[method-assign]
    session = MagicMock(
        owner_id="owner",
        run_id="same-run",
        checkpoint={checkpoint_key: 2},
    )
    session.check_cancelled = AsyncMock()
    session.reset_output = AsyncMock()

    outcome = await executor.execute(cast(RunSession, session))

    assert isinstance(outcome, Deferred)
    assert outcome.checkpoint == {checkpoint_key: 3, "dependency_deferrals": 1}
    assert (outcome.next_attempt_at - now).total_seconds() == 20
    session.check_cancelled.assert_awaited_once_with()
    session.reset_output.assert_awaited_once_with()


async def test_an_answer_run_whose_outages_spent_its_deferrals_stops() -> None:
    executor = _executor()
    executor._execute = AsyncMock(side_effect=ProviderUnavailableError())  # type: ignore[method-assign]
    session = MagicMock(
        owner_id="owner",
        run_id="same-run",
        checkpoint={"providers_unavailable_attempt": 10, "dependency_deferrals": 10},
    )
    session.check_cancelled = AsyncMock()
    session.reset_output = AsyncMock()

    with pytest.raises(DependencyRetriesExhausted) as raised:
        await executor.execute(cast(RunSession, session))

    assert raised.value.kind == "dependency_unavailable"
    assert raised.value.component == "providers"


async def test_a_recovery_copy_the_volume_fails_defers_and_the_next_claim_copies_it_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO while copying the recorded epoch is the volume's outage, not the Run's.

    The file it names is ``schema.sql``, text that would veto a deferral had it reached
    classification. Nothing recorded changed, so the next fencing copies the whole tree.
    """
    from dlightrag.engine.agent.run.agentspace import epoch_paths, run_root
    from tests.support.host_sandbox import bind_run_agentspace
    from tests.support.workspace_store import InMemoryWorkspaceStore

    run_id = "01930000-0000-7000-8000-0000000000e1"
    workspace_root = tmp_path / "ws"
    workspace_root.mkdir()
    store = InMemoryWorkspaceStore()
    first = await bind_run_agentspace(
        workspace_root=workspace_root,
        owner_id="owner",
        run_id=run_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=store,
    )
    (first.workspace / "schema.sql").write_text("create table t ();", encoding="utf-8")
    executor = _executor()

    async def claim(session: RunSession, _run_trace: object, _attempt: object) -> Succeeded:
        await claim_run_agentspace(
            session=session,
            workspace_store=store,
            session_id=None,
            execution_environment="sandbox",
            workspace_root=str(workspace_root),
            working_dir=str(tmp_path / "corpus"),
            session_notes_limits=executor._session_notes_limits,
            execution_adapter=executor._execution_adapter,
        )
        return Succeeded({})

    executor._execute = claim  # type: ignore[method-assign]

    def attempt(fencing_epoch: int, checkpoint: Mapping[str, Any]) -> RunSession:
        session = MagicMock(
            owner_id="owner",
            run_id=run_id,
            workspace_epoch=store.workspace_epoch,
            checkpoint=checkpoint,
            execution=MagicMock(fencing_epoch=fencing_epoch),
        )
        session.check_cancelled = AsyncMock()
        session.reset_output = AsyncMock()
        return cast(RunSession, session)

    copy = shutil.copy2

    def copy_until_schema(source: Path, destination: Path) -> object:
        if source.name == "schema.sql":
            raise OSError(errno.EIO, "Input/output error", str(source))
        return copy(source, destination)

    monkeypatch.setattr(shutil, "copy2", copy_until_schema)
    deferred = await executor.execute(attempt(2, {}))

    assert isinstance(deferred, Deferred)
    assert deferred.checkpoint == {
        "agent_workspace_unavailable_attempt": 1,
        "dependency_deferrals": 1,
    }
    assert store.workspace_epoch == 1

    monkeypatch.undo()
    assert await executor.execute(attempt(3, deferred.checkpoint)) == Succeeded({})
    recovered, _ = epoch_paths(run_root(workspace_root, "owner", run_id), 3)
    assert (recovered / "schema.sql").read_text(encoding="utf-8") == "create table t ();"
    assert store.workspace_epoch == 3


async def test_the_run_trace_carries_question_attribution_and_hands_the_pipeline_its_root(
    otlp_export: OtlpExport,
) -> None:
    """The pipeline that knows the answer writes the root; the root carries the question."""
    executor = _executor()
    executor._telemetry = otlp_export.telemetry
    executor._execute = AsyncMock(return_value=Succeeded({"answer": "the answer"}))  # type: ignore[method-assign]
    session = MagicMock(
        owner_id="owner",
        run_id="run-1",
        prepared_input={
            "query": "why the sky is blue",
            "agent_session_id": "sess-1",
            "workspaces": ["default"],
        },
    )

    await executor.execute(cast(RunSession, session))

    (span,) = otlp_export.spans()
    assert span.name == "run-answer"
    attributes = otlp_export.attributes(span)
    assert attributes["dlightrag.observation.kind"] == "agent"
    assert attributes["session.id"] == "sess-1"
    assert attributes["user.id"] == "owner"
    assert otlp_export.payload(span, "dlightrag.input") == {"query": "why the sky is blue"}
    assert otlp_export.payload(span, "dlightrag.metadata") == {
        "run_id": "run-1",
        "parent_run_id": None,
        "workspaces": ["default"],
    }

    calls = executor._execute.await_args_list if executor._execute.await_count else []
    handed = calls[0].args[1]
    # The pipeline writes its answer through the handle the root handed it; the
    # rendered update is asserted where a writer closes inside its own span.
    handed.update(output={"answer": "the answer"})


async def test_a_deferred_run_reports_why_it_has_no_answer(otlp_export: OtlpExport) -> None:
    """One writer per path: the deferral path says which dependency deferred the attempt."""
    executor = _executor()
    executor._telemetry = otlp_export.telemetry
    executor._now = lambda: datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    executor._execute = AsyncMock(side_effect=ConnectionError("provider down"))  # type: ignore[method-assign]
    session = MagicMock(
        owner_id="owner",
        run_id="run-1",
        checkpoint={"providers": 2},
        prepared_input={"query": "q"},
    )
    session.check_cancelled = AsyncMock()
    session.reset_output = AsyncMock()

    outcome = await executor.execute(cast(RunSession, session))

    assert isinstance(outcome, Deferred)
    (span,) = otlp_export.spans()
    assert otlp_export.payload(span, "dlightrag.output") == {
        "outcome": "deferred",
        "component": "providers",
    }


async def test_a_cancelled_run_is_recorded_as_a_cancelled_outcome(
    otlp_export: OtlpExport,
) -> None:
    """A user-requested stop is terminal, not a failure; the trace must not say ERROR."""
    executor = _executor()
    executor._telemetry = otlp_export.telemetry
    executor._execute = AsyncMock(side_effect=RunCancellationObserved())  # type: ignore[method-assign]
    session = MagicMock(owner_id="owner", run_id="run-1", prepared_input={"query": "q"})
    session.cancel_requested = True

    with pytest.raises(RunCancellationObserved):
        await executor.execute(cast(RunSession, session))

    (span,) = otlp_export.spans()
    assert span.status.status_code is StatusCode.UNSET
    assert otlp_export.payload(span, "dlightrag.output") == {"outcome": "cancelled"}


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        pytest.param(
            RunExecutionError("workspace_integrity_error", "The Agent Workspace is corrupt."),
            "workspace_integrity_error",
            id="an-executors-classified-failure",
        ),
    ],
)
async def test_a_failed_run_trace_names_the_kind_its_settlement_will_carry(
    otlp_export: OtlpExport, failure: Exception, kind: str
) -> None:
    """The alert reads the attribute rather than the message the exception happened to carry."""
    executor = _executor()
    executor._telemetry = otlp_export.telemetry
    executor._execute = AsyncMock(side_effect=failure)  # type: ignore[method-assign]
    session = MagicMock(owner_id="owner", run_id="run-1", prepared_input={"query": "q"})

    with pytest.raises(type(failure)):
        await executor.execute(cast(RunSession, session))

    (span,) = otlp_export.spans()
    assert span.status.status_code is StatusCode.ERROR
    assert otlp_export.attributes(span)["dlightrag.error.kind"] == kind


async def test_a_run_that_spent_its_deferrals_names_the_dependency_kind(
    otlp_export: OtlpExport,
) -> None:
    """An outage that outlasted the Run's deferrals is the classification the coordinator settles."""
    executor = _executor()
    executor._telemetry = otlp_export.telemetry
    executor._now = lambda: datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    executor._execute = AsyncMock(side_effect=ConnectionError("provider down"))  # type: ignore[method-assign]
    session = MagicMock(
        owner_id="owner",
        run_id="run-1",
        checkpoint={"dependency_deferrals": MAX_DEPENDENCY_DEFERRALS},
        prepared_input={"query": "q"},
    )
    session.check_cancelled = AsyncMock()
    session.reset_output = AsyncMock()

    with pytest.raises(DependencyRetriesExhausted):
        await executor.execute(cast(RunSession, session))

    (span,) = otlp_export.spans()
    assert span.status.status_code is StatusCode.ERROR
    assert otlp_export.attributes(span)["dlightrag.error.kind"] == "dependency_unavailable"


async def test_a_lost_agent_lane_is_a_retryable_session_busy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from dlightrag.engine.agent.session.runtime import OperationConflictError

    executor = _executor()
    executor._execute = AsyncMock(  # type: ignore[method-assign]
        side_effect=OperationConflictError("Lane already owns an active Host turn")
    )
    session = MagicMock(owner_id="owner", run_id="run-lane")

    with pytest.raises(RunExecutionError) as raised:
        await executor.execute(cast(RunSession, session))

    assert raised.value.kind == "session_busy"
    assert raised.value.public_message.startswith("Another answer in this conversation")
    assert "lost the agent lane (OperationConflictError)" in caplog.text


async def test_unknown_errors_map_to_generic_public_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    executor = _executor()
    executor._execute = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("postgres://user:secret@host/db")
    )
    session = MagicMock(owner_id="owner", run_id="run-correlated")

    with pytest.raises(RunExecutionError) as raised:
        await executor.execute(cast(RunSession, session))

    assert raised.value.kind == "ANSWER_STREAM_FAILED"
    assert raised.value.public_message == "Answer run failed."
    assert "Answer run run-correlated execution failed" in caplog.text
    assert "postgres://user:secret@host/db" not in caplog.text


async def test_url_current_image_is_pinned_once_for_durable_replay() -> None:
    resolver = _resource_resolver()
    image_bytes = _png_bytes()
    inline_bytes = b"notes"
    resolver.materialize_link_image = AsyncMock(return_value=image_bytes)  # type: ignore[method-assign]
    request = AnswerRunRequest(
        query="inspect",
        links=(
            LinkReference(
                url="https://example.com/chart.png",
                filename="chart.png",
                ordinal=0,
                mime_type=None,
            ),
        ),
        attachments=(
            AttachmentReference(
                digest=artifact_digest(inline_bytes),
                filename="notes.txt",
                mime_type="text/plain",
                ordinal=0,
            ),
        ),
    )

    pinned, artifacts = await resolver.pin_current_image_links(
        StaticBindings(), request, (inline_bytes,)
    )

    assert pinned.links == ()
    assert [item.filename for item in pinned.attachments] == ["chart.png", "notes.txt"]
    assert [item.ordinal for item in pinned.attachments] == [0, 1]
    assert artifacts == [image_bytes, inline_bytes]
    resources = await build_current_answer_resources(
        links=pinned.links,
        attachments=pinned.attachments,
        attachment_loaders=[
            in_memory_attachment_loader(image_bytes),
            in_memory_attachment_loader(inline_bytes),
        ],
    )
    resolver.materialize_link_image = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("durable replay must not refetch the URL")
    )
    images, _remaining, _image_resources = await resolver.prepare_current_images(resources)

    assert len(images) == 1
    resolver.materialize_link_image.assert_not_awaited()  # type: ignore[attr-defined]


async def test_research_multimodal_query_gets_all_raw_images_and_resource_handles() -> None:
    capability = _image_capability("supported", configured_ceiling=2)
    resolver = _multimodal_resolver(capability)
    models = _request_models(query_images=True, vlm_images=True)
    resources = [
        ResourceInput(filename="white.png", content=_png_bytes("white"), declared_mime="image/png"),
        ResourceInput(filename="black.png", content=_png_bytes("black"), declared_mime="image/png"),
    ]

    resolved = await resolver.resolve(
        resources,
        bindings=StaticBindings(),
        models=models,
        confirm_image_context=AsyncMock(return_value=(models, capability)),
        holds_tools=True,
    )

    try:
        assert [block["type"] for block in resolved.query_images or ()] == [
            "text",
            "image_url",
            "text",
            "image_url",
        ]
        assert len(resolved.resource_manifest) == 2
        assert all(
            entry.resource_id in str(resolved.query_images) for entry in resolved.resource_manifest
        )
    finally:
        assert resolved.registry is not None
        await resolved.registry.aclose()


@pytest.mark.parametrize("query_status", ["unsupported", "unknown"])
async def test_research_text_only_query_rejects_images_without_visual_fallback(
    query_status: str,
) -> None:
    capability = _image_capability(query_status, configured_ceiling=2)
    resolver = _multimodal_resolver(capability)
    models = _request_models(query_images=False, vlm_images=True)
    resources = [
        ResourceInput(filename="white.png", content=_png_bytes("white"), declared_mime="image/png"),
        ResourceInput(filename="black.png", content=_png_bytes("black"), declared_mime="image/png"),
    ]

    from dlightrag.application.answer.errors import AnswerImageError

    with pytest.raises(AnswerImageError):
        await resolver.resolve(
            resources,
            bindings=StaticBindings(),
            models=models,
            confirm_image_context=AsyncMock(return_value=(models, capability)),
            holds_tools=True,
        )


async def test_research_image_admission_enforces_configured_count() -> None:
    capability = _image_capability("unsupported", configured_ceiling=1)
    resolver = _multimodal_resolver(capability)
    models = _request_models(query_images=False, vlm_images=True)

    with pytest.raises(CurrentImagePayloadError, match="at most 1"):
        await resolver.resolve(
            [
                ResourceInput(
                    filename="white.png",
                    content=_png_bytes("white"),
                    declared_mime="image/png",
                ),
                ResourceInput(
                    filename="black.png",
                    content=_png_bytes("black"),
                    declared_mime="image/png",
                ),
            ],
            bindings=StaticBindings(),
            models=models,
            confirm_image_context=AsyncMock(return_value=(models, capability)),
            holds_tools=True,
        )


async def test_research_current_image_budget_is_all_or_error() -> None:
    first = _png_bytes("white")
    capability = _image_capability("supported", configured_ceiling=2)
    resolver = _multimodal_resolver(
        capability,
        policy_overrides={
            "max_total_bytes": len(first),
            "max_bytes_per_image": len(first),
        },
    )
    models = _request_models(query_images=True, vlm_images=True)

    with pytest.raises(CurrentImagePayloadError, match="query_image_2"):
        await resolver.resolve(
            [
                ResourceInput(filename="one.png", content=first, declared_mime="image/png"),
                ResourceInput(
                    filename="two.png",
                    content=_png_bytes("black"),
                    declared_mime="image/png",
                ),
            ],
            bindings=StaticBindings(),
            models=models,
            confirm_image_context=AsyncMock(return_value=(models, capability)),
            holds_tools=True,
        )


async def test_unavailable_url_image_rejects_the_whole_current_request() -> None:
    resolver = _resource_resolver()
    materialize = AsyncMock(return_value=None)
    resolver.materialize_link_image = materialize  # type: ignore[method-assign]
    request = AnswerRunRequest(
        query="inspect",
        links=(
            LinkReference(
                url="https://example.com/chart.png?version=1",
                filename=None,
                ordinal=0,
                mime_type=None,
            ),
        ),
    )

    with pytest.raises(CurrentImagePayloadError, match="could not be fetched and verified"):
        await resolver.pin_current_image_links(StaticBindings(), request, ())

    materialize.assert_awaited_once()


async def test_registry_close_failure_does_not_skip_the_rest_of_the_close(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = MagicMock(aclose=AsyncMock(side_effect=RuntimeError("registry close failed")))
    modules = AsyncMock()
    environment = MagicMock(aclose=AsyncMock())

    await close_execution_resources(registry, None, modules, environment)

    modules.assert_awaited_once()
    environment.aclose.assert_awaited_once()
    assert "Failed to close Answer resource registry" in caplog.text


async def test_durable_child_usage_aggregates_roster_rows() -> None:
    from dlightrag.engine.agent.run.children.runner import durable_child_usage

    store = MagicMock()
    store.list_child_sessions = AsyncMock(
        return_value=(
            {"usage": {"input_tokens": 3, "output_tokens": 2}},
            {"usage": {"input_tokens": 5, "output_tokens": 1}},
            {"usage": None},
        )
    )

    assert await durable_child_usage(
        store.list_child_sessions, owner_id="owner", run_id="run-1"
    ) == {
        "input_tokens": 8,
        "output_tokens": 3,
    }


async def test_public_document_citations_are_projected_into_the_published_artifact(
    tmp_path: Path,
) -> None:
    """A published file carries links for citations whose source has a public URL."""
    from dlightrag.engine.runtime.records import artifact_digest

    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.md").write_text(
        "Web fact [1]. Local fact [2]. Web excerpt [1-1]. Local excerpt [2-1].",
        encoding="utf-8",
    )
    contexts = {
        "chunks": [
            {
                "chunk_id": "chunk-web",
                "reference_id": "1",
                "file_path": "沃尔沃汽车将在全球裁员近3000人",
                "content": "Web fact.",
                "_workspace": "__web_search__",
                "full_doc_id": "web-1",
                "metadata": {
                    "source_uri": "https://www.cls.cn/detail/2041214",
                    "source_download_locator": "https://www.cls.cn/detail/2041214",
                },
            },
            {
                "chunk_id": "chunk-local",
                "reference_id": "2",
                "file_path": "primary.pdf",
                "content": "Local fact.",
                "_workspace": "default",
                "full_doc_id": "doc-primary",
                "metadata": {
                    "source_uri": "local://default/primary.pdf",
                    "source_download_locator": "/private/primary.pdf",
                    "source_file_name": "primary.pdf",
                },
            },
        ]
    }

    plan = await publication_plan(
        root,
        answer="[Open report](artifact:report.md)",
        attachments=(prepare_artifact_attachment(root, path="report.md"),),
        limits=PublicationLimits(),
        evidence=evidence(contexts),
    )

    publications, descriptors, _ = stage_publications(
        plan=plan,
        answer=plan.answer,
        session_id="01930000-0000-7000-8000-000000000001",
    )

    (publication,) = publications
    (descriptor,) = descriptors
    assert (
        publication.content
        == (
            "Web fact [1](<https://www.cls.cn/detail/2041214>"
            ' "沃尔沃汽车将在全球裁员近3000人").'
            " Local fact [2]."
            " Web excerpt [1-1](<https://www.cls.cn/detail/2041214>"
            ' "沃尔沃汽车将在全球裁员近3000人").'
            " Local excerpt [2-1]."
        ).encode()
    )
    # The descriptor addresses the projected bytes, not the pre-projection ones.
    assert descriptor["byte_size"] == len(publication.content)
    assert descriptor["digest"] == artifact_digest(publication.content)


@pytest.mark.asyncio
async def test_recovery_restores_an_adopted_resource_under_its_own_handle() -> None:
    """An adopted Resource must survive a resume.

    A Run that adopted an earlier Run's document records it as its own Resource,
    with the view it brought named by its own handle, so recovery has to rebuild
    that Resource (and its earlier handle as alias) rather than treat the row as a
    Web catalog entry it never was.
    """
    import hashlib

    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from dlightrag.engine.agent.run.resources.snapshots import ConversionSnapshot
    from dlightrag.engine.runtime.records import RunFetchedResource

    document = b"%PDF-1.7 adopted earlier"
    snapshot = ConversionSnapshot(
        resource_id="res-adopted",
        input_digest=hashlib.sha256(document).hexdigest(),
        text="Adopted text.",
        visuals=(),
        extraction_status="complete",
        converter="fixture",
        converter_version="1",
    )
    effects = snapshot.effects()
    encoded = next(item.content for item in effects if item.resource_kind == "conversion_snapshot")
    blobs = {
        hashlib.sha256(document).hexdigest(): document,
        hashlib.sha256(encoded).hexdigest(): encoded,
    }
    rows = (
        RunFetchedResource(
            resource_id="res-adopted",
            ordinal=0,
            digest=hashlib.sha256(document).hexdigest(),
            filename="earlier.pdf",
            mime_type="application/pdf",
            source_locator=b"res-adopted",
            capabilities={"resource_kind": "lineage_adoption", "resource_aliases": ["res-earlier"]},
        ),
        RunFetchedResource(
            resource_id="res-adopted-conversion",
            ordinal=0,
            digest=hashlib.sha256(encoded).hexdigest(),
            filename="conversion.json",
            mime_type="application/json",
            source_locator=b"res-adopted",
            capabilities={"resource_kind": "conversion_snapshot"},
        ),
    )
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(return_value=rows)

    async def stream(*, owner_id: str, digest: str, **kwargs: object):
        del owner_id, kwargs
        yield blobs[digest]

    executor._blob_store.stream = stream

    async with ResourceRegistry() as registry:
        await restore_registry_fetches(
            executor._store, executor._blob_store, registry, owner_id="owner", run_id="run"
        )

        for handle in ("res-earlier", "res-adopted"):
            read = await registry.read(handle, max_window_tokens=1000)
            assert read.resource_id == "res-adopted"
            assert "Adopted text." in read.content


@pytest.mark.asyncio
async def test_recovery_keeps_an_adoption_without_its_view_unconverted(monkeypatch) -> None:
    """A resumed Run must not convert what the Run before the resume refused to.

    An adoption that came without a stored view reads its text only through a view
    the earlier Run never had, so after a resume its text still refuses.
    """
    import hashlib

    from dlightrag.engine.agent.run.resources.models import ResourceNotConvertedError
    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from dlightrag.engine.runtime.records import RunFetchedResource

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a restored adoption is never converted")

    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.convert_resource", forbidden)
    document = b"%PDF-1.7 adopted earlier, never converted"
    digest = hashlib.sha256(document).hexdigest()
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(
        return_value=(
            RunFetchedResource(
                resource_id="res-adopted",
                ordinal=0,
                digest=digest,
                filename="earlier.pdf",
                mime_type="application/pdf",
                source_locator=b"res-adopted",
                capabilities={
                    "resource_kind": "lineage_adoption",
                    "resource_aliases": ["res-earlier"],
                },
            ),
        )
    )

    async def stream(*, owner_id: str, digest: str, **kwargs: object):
        del owner_id, digest, kwargs
        yield document

    executor._blob_store.stream = stream

    async with ResourceRegistry() as registry:
        await restore_registry_fetches(
            executor._store, executor._blob_store, registry, owner_id="owner", run_id="run"
        )

        with pytest.raises(ResourceNotConvertedError):
            await registry.read("res-earlier", max_window_tokens=1000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "locator"),
    [("caller", b"https://example.com/page"), ("agent", b"http://127.0.0.1/page")],
    ids=["not-admitted-by-the-agent", "private-locator"],
)
async def test_recovery_refuses_a_browser_resource_the_agent_could_not_have_admitted(
    origin: str, locator: bytes
) -> None:
    """A capture is the Agent's, and its row never names a URL that ADR 0005 keeps private."""
    import hashlib

    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from dlightrag.engine.runtime.errors import RunExecutionError
    from dlightrag.engine.runtime.records import RunFetchedResource

    page = b"<html><body>captured</body></html>"
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(
        return_value=(
            RunFetchedResource(
                resource_id="res-captured",
                ordinal=0,
                digest=hashlib.sha256(page).hexdigest(),
                filename="page.html",
                mime_type="text/html",
                source_locator=locator,
                capabilities={
                    "resource_kind": "web",
                    "admission_origin": origin,
                    "acquisition": "browser_capture",
                },
            ),
        )
    )

    async def stream(*, owner_id: str, digest: str, **kwargs: object):
        del owner_id, digest, kwargs
        yield page

    executor._blob_store.stream = stream

    async with ResourceRegistry() as registry:
        with pytest.raises(RunExecutionError, match="catalog entry is invalid"):
            await restore_registry_fetches(
                executor._store, executor._blob_store, registry, owner_id="owner", run_id="run"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acquisition", ["direct_http", "exa_extract", "tavily_extract", "deepseek_extract"]
)
async def test_recovery_restores_a_web_resource_under_every_hosted_acquisition(
    acquisition: str,
) -> None:
    """A Run that read a page through DeepSeek's Fetch resumes with the page it read."""
    import hashlib

    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from dlightrag.engine.runtime.records import RunFetchedResource

    page = b"Extracted page text."
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(
        return_value=(
            RunFetchedResource(
                resource_id="res-web",
                ordinal=0,
                digest=hashlib.sha256(page).hexdigest(),
                filename="page.md",
                mime_type="text/markdown; charset=utf-8",
                source_locator=b"https://example.com/page",
                capabilities={
                    "resource_kind": "web",
                    "admission_origin": "agent",
                    "acquisition": acquisition,
                },
            ),
        )
    )

    async def stream(*, owner_id: str, digest: str, **kwargs: object):
        del owner_id, digest, kwargs
        yield page

    executor._blob_store.stream = stream

    async with ResourceRegistry() as registry:
        await restore_registry_fetches(
            executor._store, executor._blob_store, registry, owner_id="owner", run_id="run"
        )

        assert registry.evidence_source("res-web")["acquisition"] == acquisition
        read = await registry.read("res-web", max_window_tokens=1000)
        assert "Extracted page text." in read.content


@pytest.mark.asyncio
async def test_recovery_refuses_a_web_resource_under_an_acquisition_no_provider_has() -> None:
    import hashlib

    from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
    from dlightrag.engine.runtime.errors import RunExecutionError
    from dlightrag.engine.runtime.records import RunFetchedResource

    page = b"Extracted page text."
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(
        return_value=(
            RunFetchedResource(
                resource_id="res-web",
                ordinal=0,
                digest=hashlib.sha256(page).hexdigest(),
                filename="page.md",
                mime_type="text/markdown; charset=utf-8",
                source_locator=b"https://example.com/page",
                capabilities={
                    "resource_kind": "web",
                    "admission_origin": "agent",
                    "acquisition": "bing_extract",
                },
            ),
        )
    )

    async def stream(*, owner_id: str, digest: str, **kwargs: object):
        del owner_id, digest, kwargs
        yield page

    executor._blob_store.stream = stream

    async with ResourceRegistry() as registry:
        with pytest.raises(RunExecutionError, match="catalog entry is invalid"):
            await restore_registry_fetches(
                executor._store, executor._blob_store, registry, owner_id="owner", run_id="run"
            )


async def test_a_settled_run_records_the_state_it_ended_at() -> None:
    """A Fork branches from a recorded Fork Point, so the settlement has to write one.

    The head comes from the Lane the routing row fixed at acceptance, and the
    projection from that Lane's own register: a Run that compacted must hand a Fork
    the summary it was working from, not the whole transcript it had discarded.
    """
    from dlightrag.application.answer.records.routing import RoutingRecord
    from dlightrag.engine.agent.session.projection import ContextProjection

    executor = _executor()
    executor._execute = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    lane_id = LaneId.main()
    await commit_turn(repository, session_id, "question", "answer", lane_id=lane_id)
    head = (await repository.load(session_id)).tree.lane(lane_id).head_entry_id
    assert head is not None
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=1,
        covered_through_sequence=0,
        summary=None,
    )
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(ContextProjectionRegister(lane_id, projection))],
            expectations=[
                RegisterExpectation(ContextProjectionRegister(lane_id, projection).ref, None)
            ],
        ),
    )
    executor._store = MagicMock(
        load_routing=AsyncMock(
            return_value=RoutingRecord(
                requested_mode="auto",
                valid_modes=("research",),
                resolved_mode="research",
                agent_session_id=session_id.value,
                agent_lane_id=lane_id.value,
                source_lane_id=None,
            )
        ),
        record_fork_point=AsyncMock(return_value=head.value),
    )
    session = MagicMock(
        owner_id="owner",
        run_id="run-fork-point",
        worker_id="worker-1",
        fencing_epoch=1,
    )
    session.execution.session_repository = repository

    await executor.execute(cast(RunSession, session))

    executor._store.record_fork_point.assert_awaited_once_with(
        owner_id="owner",
        run_id="run-fork-point",
        worker_id="worker-1",
        fencing_epoch=1,
        entry_id=head.value,
        projection_id=projection.projection_id.value,
    )


async def test_a_store_failure_costs_the_point_and_not_the_settled_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A settled Run is not failed by a convenience fact it could not write.

    The log carries the failure kind and nothing else: a store error's own text may
    hold a connection string, and this hook is not an operator diagnostic.
    """
    executor = _executor()
    executor._execute = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    executor._store = MagicMock(
        load_routing=AsyncMock(side_effect=RuntimeError("postgres://user:secret@host/db"))
    )
    session = MagicMock(owner_id="owner", run_id="run-no-fork-point")

    outcome = await executor.execute(cast(RunSession, session))

    assert outcome is not None
    assert "could not record its fork point (RuntimeError)" in caplog.text
    assert "postgres://user:secret@host/db" not in caplog.text


async def test_a_lost_claim_reports_an_unwritten_point_without_failing_the_run() -> None:
    """The claim that ends a Run owns the state it settles at; a fenced-out one says so."""
    from dlightrag.application.answer.records.routing import RoutingRecord

    store = MagicMock(
        load_routing=AsyncMock(
            return_value=RoutingRecord(
                requested_mode="auto",
                valid_modes=("research",),
                resolved_mode="research",
                agent_session_id=SessionId.new().value,
                agent_lane_id=LaneId.main().value,
                source_lane_id=None,
            )
        ),
        record_fork_point=AsyncMock(return_value=False),
    )
    session = MagicMock(owner_id="owner", run_id="run-fenced-out", worker_id="w", fencing_epoch=9)
    snapshot = MagicMock()
    snapshot.tree.lane.return_value.head_entry_id = None
    session.execution.session_repository = MagicMock(load=AsyncMock(return_value=snapshot))
    run_trace = MagicMock()

    await record_fork_point(cast(Any, store), cast(RunSession, session), run_trace)

    run_trace.update.assert_called_once_with(metadata={"fork_point": "unwritten"})


async def test_the_recorded_point_is_the_runs_lane_not_the_sessions_selected_one() -> None:
    """The Run's Lane comes from its routing row, so a drifted selection cannot lie.

    Here the Session's selected Lane is `main`, which holds an earlier head and a
    projection, while the Run ran on a forked Lane with a later head and none. A
    hook that read the selected Lane would record the wrong pair and pass every
    other test in this file.
    """
    from dlightrag.application.answer.records.routing import RoutingRecord
    from dlightrag.engine.agent.run.lanes import ensure_session_lane as _ensure_session_lane

    executor = _executor()
    executor._execute = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    fork_lane = LaneId.new()

    await commit_turn(repository, session_id, "parent question", "parent answer")
    await _ensure_session_lane(
        repository=repository,
        snapshot=await repository.load(session_id),
        fencing_epoch=1,
        session_id=session_id,
        lane_id=fork_lane,
        source_lane_id=LaneId.main(),
    )
    await commit_turn(repository, session_id, "branch question", "branch answer", lane_id=fork_lane)
    fork_head = (await repository.load(session_id)).tree.lane(fork_lane).head_entry_id
    assert fork_head is not None
    executor._store = MagicMock(
        load_routing=AsyncMock(
            return_value=RoutingRecord(
                requested_mode="auto",
                valid_modes=("research",),
                resolved_mode="research",
                agent_session_id=session_id.value,
                agent_lane_id=fork_lane.value,
                source_lane_id=LaneId.main().value,
            )
        ),
        record_fork_point=AsyncMock(return_value=True),
    )
    session = MagicMock(
        owner_id="owner", run_id="run-forked", worker_id="worker-1", fencing_epoch=1
    )
    session.execution.session_repository = repository

    await executor.execute(cast(RunSession, session))

    # No projection was ever committed on the branch, and the parent's is not it.
    executor._store.record_fork_point.assert_awaited_once_with(
        owner_id="owner",
        run_id="run-forked",
        worker_id="worker-1",
        fencing_epoch=1,
        entry_id=fork_head.value,
        projection_id=None,
    )


@pytest.mark.asyncio
async def test_an_unreadable_plane_costs_the_run_its_notes_and_states_why(tmp_path: Path) -> None:
    """An unreadable plane is a degradation: the Run still binds its workspace."""
    from dlightrag.engine.agent.run.session_notes import SESSION_NOTES_PLANE_UNREADABLE
    from tests.support.workspace_store import InMemoryWorkspaceStore

    session_id = "01930000-0000-7000-8000-0000000000d2"
    store = InMemoryWorkspaceStore()

    async def unreadable(*, session_id: str):
        raise RuntimeError("plane is gone")

    store.load_session_notes = unreadable  # type: ignore[method-assign]
    executor = _executor()
    session = MagicMock(
        owner_id="owner",
        run_id="01930000-0000-7000-8000-0000000000d3",
        workspace_epoch=None,
        execution=MagicMock(fencing_epoch=1, workspace_store=store),
        prepared_input={"agent_session_id": session_id},
    )

    claimed = await claim_run_agentspace(
        session=cast(RunSession, session),
        workspace_store=store,
        session_id=session_id,
        execution_environment="sandbox",
        workspace_root=str(tmp_path / "ws"),
        working_dir=str(tmp_path / "corpus"),
        session_notes_limits=executor._session_notes_limits,
        execution_adapter=executor._execution_adapter,
    )

    assert claimed.bound is not None
    assert claimed.notes.records == ()
    assert claimed.notes.degraded_reason == SESSION_NOTES_PLANE_UNREADABLE


@pytest.mark.asyncio
async def test_a_recovered_attempt_states_the_notes_its_own_epoch_holds(tmp_path: Path) -> None:
    """A re-claimed attempt names what it can open, not what the plane holds now.

    The working copy is the baseline on both paths: a recovery that reported the
    plane's current set would name a note this Run cannot read, and a change the Run
    made before it crashed would be reverted instead of promoted.
    """
    from dlightrag.engine.agent.run.agentspace import run_root
    from tests.support.host_sandbox import bind_run_agentspace
    from tests.support.workspace_store import InMemoryWorkspaceStore

    session_id = "01930000-0000-7000-8000-0000000000c1"
    run_id = "01930000-0000-7000-8000-0000000000c2"
    workspace_root = tmp_path / "ws"
    workspace_root.mkdir()
    existing = await bind_run_agentspace(
        workspace_root=workspace_root,
        owner_id="owner",
        run_id=run_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=InMemoryWorkspaceStore(),
    )
    (existing.workspace / "notes").mkdir(exist_ok=True)
    (existing.workspace / "notes" / "plan.md").write_bytes(b"mine")

    session = MagicMock(
        owner_id="owner",
        run_id=run_id,
        workspace_epoch=1,
        fencing_epoch=1,
        execution=MagicMock(fencing_epoch=1, workspace_store=InMemoryWorkspaceStore()),
        prepared_input={"agent_session_id": session_id},
    )
    executor = _executor()

    claimed = await claim_run_agentspace(
        session=cast(RunSession, session),
        workspace_store=session.execution.workspace_store,
        session_id=session_id,
        execution_environment="sandbox",
        workspace_root=str(workspace_root),
        working_dir=str(tmp_path / "corpus"),
        session_notes_limits=executor._session_notes_limits,
        execution_adapter=executor._execution_adapter,
    )

    assert claimed.bound is not None
    assert [note.relative_path for note in claimed.notes.records] == ["notes/plan.md"]
    assert claimed.notes.records[0].content == b"mine"
    assert claimed.notes.degraded_reason is None
    assert claimed.plane is not None
    assert (run_root(workspace_root, "owner", run_id) / "epochs" / "1").is_dir()


@pytest.mark.asyncio
async def test_a_runs_tool_events_are_read_in_pages_until_the_log_ends() -> None:
    from dlightrag.application.answer.research.driver import run_tool_events
    from dlightrag.engine.runtime.records import RunEvent

    def event(sequence: int, event_type: str, payload: dict[str, Any]) -> RunEvent:
        return RunEvent(
            sequence=sequence,
            event_type=event_type,  # type: ignore[arg-type]
            payload=payload,
            created_at=datetime.datetime.now(datetime.UTC),
        )

    log = [
        event(1, "token", {"text": "..."}),
        event(2, "tool_start", {"call_id": "c1", "tool_name": "load_skill"}),
        event(3, "tool_end", {"call_id": "c1", "outcome": "succeeded"}),
    ]
    reads: list[int] = []

    async def read_event_page(*, owner_id: str, run_id: str, after_sequence: int = 0):
        reads.append(after_sequence)
        return tuple(e for e in log if e.sequence > after_sequence)[:2]

    store = MagicMock(read_event_page=read_event_page)

    events = await run_tool_events(store, owner_id="owner", run_id="run")

    assert [(kind, payload["call_id"]) for kind, payload in events] == [
        ("tool_start", "c1"),
        ("tool_end", "c1"),
    ]
    assert reads == [0, 2, 3]


def _pinned_models() -> tuple[Any, ...]:
    from dlightrag.application.answer.execution.input import (
        PinnedModelProfile,
        model_reasoning_settings,
    )
    from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS

    return tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=_fingerprint(role),
            profile=ModelProfile(context_window_tokens=1_000_000),
            reasoning_settings=model_reasoning_settings(ModelSettings(model=f"test-{role}")),
        )
        for role in CHAT_MODEL_SELECTORS
    )


def _fast_prepared_input(*, session_id: str) -> dict[str, Any]:
    from dlightrag.application.answer.execution.input import AnswerRunInput

    run_input = AnswerRunInput(
        query="try that again",
        workspaces=("default",),
        pinned_models=_pinned_models(),
        context_policy_revision=CONTEXT_POLICY_REVISION,
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint="fast-slice-9",
        resource_identity=new_resource_identity(),
        agent_session_id=session_id,
        agent_lane_id="main",
        fast_run_plan=fast_run_plan(),
    )
    return {
        **run_input.as_request(),
        "profile_memory_enabled": True,
        "profile_memory_epoch": 1,
    }


async def _drive_fast_execute(
    *,
    tmp_path: Path,
    memory: Any = None,
    memory_capability_current: Any = None,
    contexts: Mapping[str, Any] | None = None,
    answer: str | None = None,
    bindings: Any = None,
    pin: str | None = None,
    prepared_with: list[Any] | None = None,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Execute one Fast Run and return the requests its answer model received.

    ``bindings`` is where the Run finds the Model Bindings revision it was accepted with, ``pin``
    the revision its input names, and ``prepared_with`` collects the revision it is prepared on.

    Retrieval returns ``contexts``. The answer model records each request; given an
    ``answer`` it streams it and the Run settles its result, and without one it stops
    the Run, so the assertion is on the request a provider would have been sent.
    """
    import uuid

    from dlightrag.application.answer.execution.assembly import OrchestratorRun
    from dlightrag.application.answer.fast.composer import FastComposer
    from dlightrag.application.answer.fast.effects import FastAnswer
    from dlightrag.engine.agent.session.fold import PriorTurns
    from tests.support.workspace_store import InMemoryWorkspaceStore

    session_id = SessionId.new()
    repository = MemoryAgentSessionRepository[Any](fencing_epoch=1)
    workspace_store = InMemoryWorkspaceStore()
    owner = "owner"
    workspace_root = tmp_path / "ws"
    (tmp_path / "corpus").mkdir()
    sent: list[dict[str, Any]] = []

    async def answer_model(**kwargs: Any) -> Any:
        sent.append(kwargs)
        if answer is None:
            raise RuntimeError("stop after the Fast request")
        text = answer

        async def tokens() -> AsyncIterator[str]:
            yield text

        return tokens()

    profile = ModelProfile(context_window_tokens=1_000_000)

    async def retrieve(_query: str, _history: Any) -> Any:
        return MagicMock(
            contexts=contexts or {"chunks": [], "entities": [], "relationships": []}, trace={}
        )

    fast = FastAnswer(
        composer=FastComposer(image_policy=answer_image_policy(), model_profile=profile),
        complete=answer_model,
        retrieve=retrieve,
        targets=(),
        model_profile=profile,
        query_images=None,
        image_budget=None,
    )

    async def prepare(**kwargs: Any) -> OrchestratorRun:
        # What preparing a Run does of its models: resolve them through the revision it holds.
        kwargs["bindings"].chat("query")
        if prepared_with is not None:
            prepared_with.append(kwargs["bindings"].revision)
        return OrchestratorRun(
            orchestrator=None,
            image_budget=None,
            image_descriptions=[],
            query_images=None,
            history=PriorTurns(),
            fast=fast,
            current_image_count=0,
            workspaces=["default"],
            registry=None,
        )

    executor = _executor(
        **({"bindings": bindings} if bindings is not None else {}),
        # Whether the owner's memory may still be used is the Profile Memory Module's to say.
        modules=replacing(
            registry_of(ToolShape(environment=True), Path()),
            ProfileMemoryModule(None, capability_current=memory_capability_current),
        ),
    )
    executor._execution_environment = "sandbox"
    executor._workspace_root_setting = str(workspace_root)
    executor._working_dir = str(tmp_path / "corpus")
    executor._memory = memory
    stand_in_for_assembly(executor, prepare)
    payload = _fast_prepared_input(session_id=session_id.value)
    if pin is not None:
        payload["model_bindings_revision"] = pin
    executor._store.load_routing = AsyncMock(
        return_value=_routing_record(session_id.value, fork_point_entry_id=None)
    )
    executor._store.list_artifact_attachments = AsyncMock(return_value=[])
    executor._store.record_fork_point = AsyncMock(return_value=True)
    session = MagicMock(
        owner_id=owner,
        run_id=str(uuid.uuid4()),
        worker_id="worker-1",
        fencing_epoch=1,
        durable_progress_version=0,
        prepared_input=payload,
        workspace_epoch=None,
        checkpoint=None,
    )
    session.check_cancelled = AsyncMock()
    session.enter_phase = AsyncMock()
    session.emit_token = AsyncMock()
    session.flush_tokens = AsyncMock()
    session.reset_output = AsyncMock()
    session.execution.session_repository = repository
    session.execution.workspace_store = workspace_store
    session.execution.fencing_epoch = 1
    return executor, session, sent


@pytest.mark.asyncio
async def test_the_generate_answer_span_covers_what_fast_asks_and_states_its_history(
    tmp_path: Path,
) -> None:
    """The span measures a Fast Run's retrieval and model call, and its history is the messages the
    model was sent, not the (empty) history a Session-backed turn is accepted with."""
    from contextlib import asynccontextmanager

    from dlightrag.engine.ai.telemetry import NoopTelemetry
    from tests.support.session_turns import commit_turn

    executor, session, sent = await _drive_fast_execute(tmp_path=tmp_path, answer="the answer")
    session_id = SessionId(session.prepared_input["agent_session_id"])
    await commit_turn(session.execution.session_repository, session_id, "q1", "a1")
    log: list[str] = []
    metadata: dict[str, Any] = {}

    class Recording(NoopTelemetry):
        @asynccontextmanager
        async def observe(  # type: ignore[override]
            self, name: Any, **kwargs: Any
        ) -> AsyncIterator[Any]:
            log.append(f"open:{name}")
            if name == "generate-answer":
                metadata.update(kwargs["metadata"])

            class Observation:
                def update(self, **update: Any) -> None:
                    if name == "generate-answer":
                        metadata.update(update.get("metadata") or {})

            try:
                yield Observation()
            finally:
                log.append(f"close:{name}")

    executor._telemetry = Recording()
    session.emit_token = AsyncMock(side_effect=lambda _text: log.append("answered"))

    await executor.execute(session)

    assert len(sent) == 1
    assert (
        log.index("open:generate-answer")
        < log.index("answered")
        < log.index("close:generate-answer")
    )
    assert metadata["history_turns"] == 2


@pytest.mark.asyncio
async def test_fast_sends_recalled_profile_memory_and_no_tools(tmp_path: Path) -> None:
    from dlightrag_memory.memory import RecallResult
    from dlightrag_memory.models import MemoryProvenance, MemoryRecord

    from dlightrag.agent_modules.profile_memory.memory import render_auto_recall

    record = MemoryRecord(
        owner_id="owner",
        memory_id="m1",
        kind="fact",
        body="prefers short answers",
        provenance=MemoryProvenance(origin_kind="answer_run", origin_id="origin", run_id="origin"),
    )

    class _Memory:
        async def recall(self, **_kwargs: Any) -> RecallResult:
            return RecallResult(relevant=(record,))

    executor, session, sent = await _drive_fast_execute(tmp_path=tmp_path, memory=_Memory())
    with pytest.raises(RunExecutionError):
        await executor.execute(cast(RunSession, session))

    (request,) = sent
    # Fast composes no tools, so its one answer call offers the model none.
    assert "tools" not in request
    # The recalled block rides last, after the request it must not outrank.
    assert request["messages"][-1] == {
        "role": "user",
        "content": render_auto_recall(RecallResult(relevant=(record,))),
    }
    # It rides only in the request, never into the Session: a Session Memory Pass
    # reads the Session's entries, and must not read its own output back (ADR 0045).
    repository = session.execution.session_repository
    snapshot = await repository.load(SessionId(session.prepared_input["agent_session_id"]))  # type: ignore[index]
    assert snapshot.entries
    assert not any("Remembered about this owner" in str(entry) for entry in snapshot.entries)


@pytest.mark.asyncio
async def test_fast_recall_is_suppressed_when_memory_capability_is_disabled(
    tmp_path: Path,
) -> None:
    class _Memory:
        async def recall(self, **_kwargs: Any) -> Any:
            raise AssertionError("disabled capability must not recall")

    async def disabled(**_kwargs: Any) -> bool:
        return False

    executor, session, sent = await _drive_fast_execute(
        tmp_path=tmp_path,
        memory=_Memory(),
        memory_capability_current=disabled,
    )
    with pytest.raises(RunExecutionError):
        await executor.execute(cast(RunSession, session))

    (request,) = sent
    assert not any("Remembered about this owner" in str(m["content"]) for m in request["messages"])


async def test_a_run_that_fails_while_it_is_restored_still_closes_what_it_assembled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Run's registry is closed on any exit after it is assembled, including a refusal to
    restore its attachments, which is before its driver exists."""
    from dlightrag.application.answer.execution import executor as executor_module

    executor, session, _sent = await _drive_fast_execute(tmp_path=tmp_path, answer="the answer")
    registry = MagicMock(aclose=AsyncMock())
    assemble = executor._assemble

    async def assemble_with_registry(**kwargs: Any) -> Any:
        return replace(await assemble(**kwargs), registry=registry)

    executor._assemble = assemble_with_registry  # type: ignore[method-assign]
    monkeypatch.setattr(
        executor_module, "restore_run_attachments", AsyncMock(side_effect=ValueError("attachments"))
    )

    with pytest.raises(RunExecutionError):
        await executor.execute(cast(RunSession, session))

    registry.aclose.assert_awaited_once()


@pytest.mark.parametrize(
    ("original", "filename"),
    [
        ("[download](artifact:data[9].txt)", "data[9].txt"),
        ("[download][9]\n\n[9]: artifact:data.txt", "data.txt"),
    ],
)
async def test_citation_preparation_preserves_resource_links_before_staging(
    tmp_path: Path, original: str, filename: str
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    report = root / "report.md"
    report.write_text(original)
    (root / filename).write_text("data")
    accepted = await publication_plan(
        root,
        answer="Report generated. [Report](artifact:report.md)",
        attachments=(prepare_artifact_attachment(root, path="report.md"),),
        evidence=(),
        limits=PublicationLimits(),
    )
    publications, descriptors, _ = stage_publications(
        plan=accepted, answer=accepted.answer, session_id="session"
    )
    assert accepted.outcome["status"] == "complete"
    assert [item.relative_path for item in accepted.artifacts] == ["report.md", filename]
    assert publications[0].content == original.encode()
    assert list(accepted.artifacts[0].artifact_bindings.values()) == [publications[1].resource_id]
    assert descriptors[0]["digest"] == artifact_digest(publications[0].content)
    assert report.read_text() == original


def _public_artifact_context() -> dict[str, Any]:
    return {
        "chunks": [
            {
                "chunk_id": "public-fact",
                "reference_id": "1",
                "file_path": "Source",
                "content": "Fact.",
                "_workspace": "__web_search__",
                "metadata": {
                    "source_uri": "https://example.com/source",
                    "source_download_locator": "https://example.com/source",
                },
            }
        ]
    }


async def test_citation_preparation_precedes_binding_and_staging_uses_validated_bytes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    original = "Fact [1]. [Data](artifact:data.txt)"
    (root / "report.md").write_text(original)
    (root / "data.txt").write_text("data")
    attachment = prepare_artifact_attachment(root, path="report.md")

    plan = await publication_plan(
        root,
        answer="[Report](artifact:report.md)",
        attachments=(attachment,),
        evidence=evidence(_public_artifact_context()),
        limits=PublicationLimits(),
    )
    publications, descriptors, sources = stage_publications(
        plan=plan, answer=plan.answer, session_id="session"
    )

    assert plan.outcome["status"] == "complete"
    report = plan.artifacts[0]
    assert report.source_digest == attachment.content_digest == artifact_digest(original.encode())
    assert report.content == publications[0].content
    assert b"[1](<https://example.com/source>" in report.content
    assert b"[Data](artifact:data.txt)" in report.content
    assert report.artifact_bindings == {"artifact:data.txt": publications[1].resource_id}
    assert descriptors[0]["byte_size"] == len(report.content)
    assert descriptors[0]["digest"] == artifact_digest(report.content)
    assert [source.id for source in sources[report.resource_id]] == ["1"]


@pytest.mark.parametrize(
    ("limits", "issue"),
    [
        (PublicationLimits(max_file_bytes=10), "file_too_large"),
        (PublicationLimits(max_total_bytes=10), "answer_too_large"),
    ],
)
async def test_publication_budgets_include_projected_citation_bytes(
    tmp_path: Path, limits: PublicationLimits, issue: str
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.md").write_text("Fact [1].")

    plan = await publication_plan(
        root,
        answer="Report generated. [Report](artifact:report.md)",
        attachments=(prepare_artifact_attachment(root, path="report.md"),),
        evidence=evidence(_public_artifact_context()),
        limits=limits,
    )
    publications, descriptors, sources = stage_publications(
        plan=plan, answer=plan.answer, session_id="session"
    )

    assert plan.outcome["status"] == "failed"
    assert plan.issues[0].kind == issue
    assert publications == []
    assert descriptors[0]["status"] == "unavailable"
    assert sources == {}


async def test_publication_plan_validates_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.application.answer.execution import finish

    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.md").write_text("Fact.")
    validate = finish.validate_publication
    threads: list[threading.Thread] = []

    def probe(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread())
        return validate(*args, **kwargs)

    monkeypatch.setattr(finish, "validate_publication", probe)

    plan = await publication_plan(
        root,
        answer="Report generated. [Report](artifact:report.md)",
        attachments=(prepare_artifact_attachment(root, path="report.md"),),
        evidence=(),
        limits=PublicationLimits(),
    )

    assert [item.relative_path for item in plan.artifacts] == ["report.md"]
    assert threads and threads[0] is not threading.current_thread()
    assert threads[0].name.startswith("artifact-check")


@pytest.mark.parametrize(
    ("filename", "mime_type"),
    [("notes.txt", "text/plain"), ("photo.png", "image/png")],
    ids=["lazy-attachment", "eager-image"],
)
async def test_answer_run_attachments_must_match_their_accepted_digest(
    filename: str, mime_type: str
) -> None:
    import hashlib

    from dlightrag.application.answer.execution.input import AnswerRunInput

    accepted = b"accepted bytes"
    stored = {"bytes": b"tampered bytes"}

    def stream(*, owner_id: str, digest: str) -> Any:
        del owner_id, digest

        async def pieces() -> Any:
            # The digest covers every piece the store streams, not only the first.
            yield stored["bytes"][:5]
            yield stored["bytes"][5:]

        return pieces()

    executor = _executor()
    executor._blob_store = SimpleNamespace(stream=stream)  # type: ignore[assignment]
    request = AnswerRunInput(
        query="q",
        pinned_models=(),
        context_policy_revision="policy",
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint="fingerprint",
        resource_identity=new_resource_identity(),
        attachments=(
            AttachmentReference(
                digest=hashlib.sha256(accepted).hexdigest(),
                filename=filename,
                mime_type=mime_type,
                ordinal=0,
            ),
        ),
    )

    async def load_attachment() -> bytes:
        resources = await answer_run_resources(executor._blob_store, request, owner_id="owner")
        assert resources is not None
        (resource,) = resources
        if resource.loader is None:
            assert resource.content is not None
            return resource.content
        return await resource.loader()

    with pytest.raises(RunExecutionError, match="do not match their accepted digest"):
        await load_attachment()

    stored["bytes"] = accepted
    assert await load_attachment() == accepted


def _stored_resource(resource_id: str, mime_type: str, kind: str) -> Any:
    from dlightrag.engine.runtime.records import RunFetchedResource

    return RunFetchedResource(
        resource_id=resource_id,
        ordinal=0,
        digest="digest",
        filename=resource_id,
        mime_type=mime_type,
        source_locator=resource_id.encode(),
        capabilities={"resource_kind": kind},
    )


async def test_the_images_a_run_holds_are_its_attached_image_rows() -> None:
    """What an Answer may place is what a tool attached as an image, whichever session attached it.

    The rows are the ones the run-resource route reads, so a viewed picture, a screenshot and a
    Child's attachment all count; a fetched page's image, a document and a conversion do not.
    """
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock(
        return_value=(
            _stored_resource("res-view-1", "image/png", "tool_attachment"),
            _stored_resource("res-shot-1", "image/jpeg", "tool_attachment"),
            _stored_resource("att_model_1", "IMAGE/WEBP", "tool_attachment"),
            _stored_resource("res-pdf", "application/pdf", "tool_attachment"),
            _stored_resource("res-web-image", "image/png", "web"),
            _stored_resource("res-asset", "image/png", "conversion_asset"),
        )
    )
    session = cast(RunSession, SimpleNamespace(owner_id="owner", run_id="run"))

    held = await held_image_ids(executor._store, session, "![a](evidence:res-view-1)")

    assert held == {"res-view-1", "res-shot-1", "att_model_1"}
    executor._store.list_fetched_resources.assert_awaited_once_with(owner_id="owner", run_id="run")


async def test_an_answer_that_places_no_evidence_reads_no_rows() -> None:
    executor = _executor()
    executor._store.list_fetched_resources = AsyncMock()
    session = cast(RunSession, SimpleNamespace(owner_id="owner", run_id="run"))

    assert (
        await held_image_ids(
            executor._store, session, "A plain answer with a [link](https://x.test)."
        )
        == frozenset()
    )

    executor._store.list_fetched_resources.assert_not_awaited()


async def test_a_successful_run_stages_its_session_workspace_head(tmp_path: Any) -> None:
    from types import SimpleNamespace

    from dlightrag.engine.agent.run.agentspace import AgentspaceHeadTarget, RunAgentspace

    workspace = tmp_path / "epochs" / "1" / "workspace"
    (workspace / "artifacts").mkdir(parents=True)
    (workspace / "artifacts" / "report.html").write_text("<html></html>")
    (workspace / "notes").mkdir()
    (workspace / "notes" / "plan.md").write_text("note")
    bound = RunAgentspace(
        epoch=1,
        workspace=workspace,
        spill_dir=tmp_path / "spill",
        environment=MagicMock(),
    )
    session = SimpleNamespace(run_id="run-head", pending_workspace_head=None)
    target = AgentspaceHeadTarget(
        heads_root=tmp_path / "heads",
        session_id="00000000-0000-7000-8000-000000000001",
        expected_head_run_id="run-parent",
    )

    await stage_run_session_head(session=cast(RunSession, session), bound=bound, target=target)

    head = session.pending_workspace_head
    assert head is not None
    assert head.head_run_id == "run-head"
    assert head.expected_head_run_id == "run-parent"
    staged = tmp_path / "heads" / "run-head" / "workspace"
    assert (staged / "artifacts" / "report.html").read_text() == "<html></html>"
    assert not (staged / "notes").exists()


async def test_an_unchanged_workspace_commits_no_head(tmp_path: Any) -> None:
    from types import SimpleNamespace

    from dlightrag.engine.agent.run.agentspace import (
        AgentspaceHeadTarget,
        RunAgentspace,
        carried_manifest_digest,
    )

    workspace = tmp_path / "epochs" / "1" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "model.py").write_bytes(b"model")
    target = AgentspaceHeadTarget(
        heads_root=tmp_path / "heads",
        session_id="00000000-0000-7000-8000-000000000001",
        expected_head_run_id="run-parent",
        seeded_manifest_digest=carried_manifest_digest(workspace),
    )
    session = SimpleNamespace(run_id="run-head", pending_workspace_head=None)

    await stage_run_session_head(
        session=cast(RunSession, session),
        bound=RunAgentspace(
            epoch=1, workspace=workspace, spill_dir=tmp_path / "spill", environment=MagicMock()
        ),
        target=target,
    )

    assert session.pending_workspace_head is None
    assert not (tmp_path / "heads").exists()


async def test_a_completed_goal_archives_its_workspace_as_a_resource(
    tmp_path: Any,
) -> None:
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase
    from dlightrag.engine.agent.run.agentspace import RunAgentspace

    async def get(*, owner_id: str, session_id: str) -> Any:
        del owner_id, session_id
        return SimpleNamespace(phase=GoalPhase.COMPLETE)

    workspace = tmp_path / "workspace"
    (workspace / "artifacts").mkdir(parents=True)
    (workspace / "artifacts" / "report.html").write_text("<html></html>")
    (workspace / "tmp").mkdir()
    (workspace / "tmp" / "scratch.txt").write_text("scratch")
    session = SimpleNamespace(run_id="run-goal", owner_id="owner", pending_publications=[])
    bound = RunAgentspace(
        epoch=1, workspace=workspace, spill_dir=tmp_path / "spill", environment=MagicMock()
    )

    await archive_completed_goal(
        session=cast(RunSession, session),
        bound=bound,
        session_id="session-1",
        goal_service=cast(Any, SimpleNamespace(get=get)),
    )

    (publication,) = session.pending_publications
    assert publication.filename == "workspace-snapshot.tar.gz"
    assert publication.mime_type == "application/gzip"
    assert publication.presentation == "download"
    assert publication.session_id == "session-1"
    assert publication.reference_kind == "published_artifact"
    assert publication.content[:2] == b"\x1f\x8b"
    assert len(publication.resource_id) > 0


async def test_an_active_goal_archives_nothing(tmp_path: Any) -> None:
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase
    from dlightrag.engine.agent.run.agentspace import RunAgentspace

    async def get(*, owner_id: str, session_id: str) -> Any:
        del owner_id, session_id
        return SimpleNamespace(phase=GoalPhase.ACTIVE)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "model.py").write_text("model")
    session = SimpleNamespace(run_id="run-goal", owner_id="owner", pending_publications=[])

    await archive_completed_goal(
        session=cast(RunSession, session),
        bound=RunAgentspace(
            epoch=1, workspace=workspace, spill_dir=tmp_path / "spill", environment=MagicMock()
        ),
        session_id="session-1",
        goal_service=cast(Any, SimpleNamespace(get=get)),
    )

    assert session.pending_publications == []


@pytest.mark.asyncio
async def test_a_run_executes_on_the_revision_it_was_accepted_with_whatever_the_head_is_now(
    tmp_path: Path,
) -> None:
    source = StaticBindingsSource(StaticBindings(revision="sha256:old"))
    source.publish(StaticBindings(revision="sha256:new"))
    prepared_with: list[str] = []
    executor, session, _sent = await _drive_fast_execute(
        tmp_path=tmp_path, bindings=source, pin="sha256:old", prepared_with=prepared_with
    )

    with pytest.raises(RunExecutionError):
        await executor.execute(cast(RunSession, session))

    assert prepared_with == ["sha256:old"]


@pytest.mark.asyncio
async def test_a_run_accepted_before_the_pin_resolves_at_the_head_or_defers_without_one(
    tmp_path: Path,
) -> None:
    from dlightrag.engine.runtime.records import Deferred

    source = StaticBindingsSource(
        StaticBindings(
            ModelSettings(model="test-default"), revision="sha256:head", **_pinned_roles()
        )
    )
    prepared_with: list[str] = []
    executor, session, _sent = await _drive_fast_execute(
        tmp_path=tmp_path, bindings=source, prepared_with=prepared_with
    )
    with pytest.raises(RunExecutionError):
        await executor.execute(cast(RunSession, session))
    assert prepared_with == ["sha256:head"]

    source.unconfigure()
    (tmp_path / "again").mkdir()
    executor, session, _sent = await _drive_fast_execute(
        tmp_path=tmp_path / "again", bindings=source
    )
    outcome = await executor.execute(cast(RunSession, session))
    assert isinstance(outcome, Deferred)
    assert outcome.checkpoint["dependency_deferrals"] == 1


@pytest.mark.asyncio
async def test_a_run_accepted_before_the_pin_is_incompatible_where_the_head_runs_other_models(
    tmp_path: Path,
) -> None:
    """Only a Run with no pin compares its accepted models with the head's: on a difference it is
    the old terminal "start a new Run", and a Run with a pin never compares."""
    other = StaticBindings(ModelSettings(model="another-model"), revision="sha256:other")
    source = StaticBindingsSource(other)
    executor, session, _sent = await _drive_fast_execute(tmp_path=tmp_path, bindings=source)
    with pytest.raises(RunExecutionError) as refused:
        await executor.execute(cast(RunSession, session))
    assert refused.value.kind == "incompatible_answer_run"

    prepared_with: list[str] = []
    (tmp_path / "again").mkdir()
    executor, session, _sent = await _drive_fast_execute(
        tmp_path=tmp_path / "again",
        bindings=source,
        pin="sha256:other",
        prepared_with=prepared_with,
    )
    with pytest.raises(RunExecutionError) as stopped:
        await executor.execute(cast(RunSession, session))
    assert prepared_with == ["sha256:other"] and stopped.value.kind != "incompatible_answer_run"


@pytest.mark.asyncio
async def test_a_revoked_connection_is_a_terminal_failure_and_an_unreadable_key_ring_a_deferral(
    tmp_path: Path,
) -> None:
    from dlightrag.application.model_connections.registry import (
        ModelConnectionRevoked,
        ModelSecretsUnreadable,
    )
    from dlightrag.engine.runtime.records import Deferred

    bindings = StaticBindings(ModelSettings(model="test-default"), **_pinned_roles())
    source = StaticBindingsSource(bindings)
    bindings.fail_with = ModelConnectionRevoked("connection-1")
    executor, session, _sent = await _drive_fast_execute(tmp_path=tmp_path, bindings=source)
    with pytest.raises(RunExecutionError) as raised:
        await executor.execute(cast(RunSession, session))
    assert raised.value.kind == "model_connection_revoked"
    assert "enters its key again" in raised.value.public_message

    bindings.fail_with = ModelSecretsUnreadable()
    (tmp_path / "again").mkdir()
    executor, session, _sent = await _drive_fast_execute(
        tmp_path=tmp_path / "again", bindings=source
    )
    assert isinstance(await executor.execute(cast(RunSession, session)), Deferred)


def test_a_connection_revoked_between_turns_ends_the_research_operation_with_its_kind() -> None:
    from dlightrag.engine.agent.run.effects import ResearchRuntimeEffects
    from dlightrag.engine.agent.run.execution.operations import incomplete_operation_error
    from dlightrag.engine.agent.session.operation import OperationFailed
    from dlightrag.engine.agent.session.runtime import OperationEffectFailed
    from dlightrag.engine.ai.bindings import ConnectionRevokedError

    def revoked() -> None:
        raise ConnectionRevokedError("revoked")

    effects = object.__new__(ResearchRuntimeEffects)
    effects._validate_pins = revoked  # type: ignore[attr-defined]
    with pytest.raises(OperationEffectFailed) as raised:
        effects._check_pins()
    assert raised.value.kind == "model_connection_revoked"

    error = incomplete_operation_error(
        SimpleNamespace(
            state=OperationFailed(
                operation_id=cast(Any, None),
                turn_count=2,
                kind="model_connection_revoked",
                detail="revoked",
            )
        ),
        message="ended as failed",
    )
    assert error.kind == "model_connection_revoked"


@pytest.mark.parametrize(
    ("shape", "subject"), [("research", "research context"), ("fast", "answer")]
)
def test_an_operation_that_could_not_be_stored_says_what_could_not_be_stored(
    shape: str, subject: str
) -> None:
    from dlightrag.engine.agent.run.execution.operations import incomplete_operation_error
    from dlightrag.engine.agent.session.operation import OperationFailed

    error = incomplete_operation_error(
        SimpleNamespace(
            state=OperationFailed(
                operation_id=cast(Any, None),
                turn_count=0,
                kind="payload_unrepresentable",
                detail="a character the store cannot keep",
            )
        ),
        message="ended as failed",
        shape=cast(Any, shape),
    )

    assert error.kind == "payload_unrepresentable"
    assert error.public_message.startswith(f"The {subject} could not be stored")
