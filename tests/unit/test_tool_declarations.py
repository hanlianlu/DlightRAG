# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Declaration acceptance and runtime binding share one immutable tool contract."""

import re
import tomllib
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.environment.module import (
    IMAGE_COMMANDS,
    IMAGE_PACKAGES,
    SKILLS_FACT,
    EnvironmentFacts,
    EnvironmentModule,
)
from dlightrag.application.connections.models import CatalogueTool
from dlightrag.application.connections.service import Connections
from dlightrag.engine.agent.environment.layers import DeclaredLayer, DeclaredLayers
from dlightrag.engine.agent.run.bindings import is_connection_tool
from dlightrag.engine.agent.run.composer import compose
from dlightrag.engine.agent.run.continuation_handles import SESSION_NOTE_DIRECTORY
from dlightrag.engine.agent.run.contract import ENVIRONMENT
from dlightrag.engine.agent.run.resources.models import PUBLISHED_ARTIFACT_HANDLE_PREFIX
from dlightrag.engine.agent.session.ids import IntentId
from dlightrag.engine.agent.session.plan import AgentRunPlan, AgentToolPlan
from dlightrag.engine.agent.skills import SkillsBundleFactory, skill_declarations
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import materialize_declaration
from dlightrag.engine.credential_cipher import CredentialCipher
from tests.support.modules import (
    bound,
    declared,
    pins_of,
    registry_of,
    replacing,
)
from tests.support.tool_shapes import ToolShape


class Arguments(BaseModel):
    query: str


async def test_binding_preserves_the_plan_and_adds_real_execution() -> None:
    declaration = ToolDeclaration(
        "lookup",
        "Look up one fact.",
        Arguments,
        replay_policy="replayable",
        contract_version=7,
    )
    execute = AsyncMock(return_value=ToolResult.text("found"))
    assert not hasattr(declaration, "execute")

    bound = declaration.bind(execute)
    assert isinstance(bound, AgentTool)
    assert AgentToolPlan.from_tool(declaration) == AgentToolPlan.from_tool(bound)
    declared_plan = AgentRunPlan.from_tools(
        [declaration], model_role="query", context_policy_revision="test-policy"
    )
    bound_plan = AgentRunPlan.from_tools(
        [bound], model_role="query", context_policy_revision="test-policy"
    )
    assert declared_plan.canonical_json() == bound_plan.canonical_json()
    assert declared_plan.digest == bound_plan.digest
    assert declared_plan.tool_schema_tokens == bound_plan.tool_schema_tokens
    execute.assert_not_called()

    arguments = declaration.input_model.model_validate({"query": "fact"})
    runtime = ToolRuntime("call", "lookup", IntentId.new(), "run", AsyncMock())
    assert (await bound.execute(arguments, runtime)).text_content == "found"
    execute.assert_awaited_once_with(arguments, runtime)


@pytest.mark.parametrize(
    ("paths", "web", "memory", "skills", "child", "narrow"),
    [
        (False, False, False, False, False, None),
        (False, True, True, True, False, None),
        (True, False, False, False, False, None),
        (True, True, True, True, False, None),
        (False, True, True, True, True, None),
        (True, True, True, True, True, None),
        (True, True, True, True, True, ("read", "search_web")),
    ],
)
@pytest.mark.parametrize(
    "browser",
    [None, "plain", "register", "mailbox", "both"],
)
def test_acceptance_and_execution_use_identical_declarations(
    tmp_path: Path,
    paths: bool,
    web: bool,
    memory: bool,
    skills: bool,
    child: bool,
    narrow: tuple[str, ...] | None,
    browser: Any,
) -> None:
    shape = ToolShape(
        web=web,
        browser=browser,
        connections=True,
        environment=paths,
        memory=memory,
        skills="publish" if skills else "none",
        child=child,
        narrow=narrow,
    )
    accepted = declared(shape, tmp_path)
    restored = bound(shape, tmp_path)
    assert [AgentToolPlan.from_tool(tool) for tool in restored] == [
        AgentToolPlan.from_tool(tool) for tool in accepted
    ]
    assert all(type(tool) is ToolDeclaration for tool in accepted)
    assert all(isinstance(tool, AgentTool) for tool in restored)
    if child:
        assert "attach_artifact" not in {tool.name for tool in accepted}
        assert "memory_remember" not in {tool.name for tool in accepted}
        assert "memory_undo" not in {tool.name for tool in accepted}
        assert "ask_parent" in {tool.name for tool in accepted}
    # Copying a Resource into the workspace needs one, and every Session may ask for it.
    assert ("materialize" in {tool.name for tool in accepted}) == (paths and narrow is None)
    # The browser is offered to every Session of a Run that has one, and to no other, and
    # it can send workspace files to a page only where there is a workspace.
    browsers = [tool for tool in accepted if tool.name == "browser"]
    assert bool(browsers) == (browser is not None and (narrow is None))
    for tool in browsers:
        actions = tool.definition.parameters["properties"]["action"]["enum"]
        assert ("upload" in actions) == paths
        # login is every browser's, since a Run with one has Agent Accounts, register is offered
        # where the Run may register, and inbox where it has an Agent Mailbox.
        assert ("register" in actions, "login" in actions) == (shape.may_register, True)
        assert ("inbox" in actions) == shape.mailbox


def test_the_agent_browser_is_part_of_the_plan_a_run_is_pinned_to(tmp_path: Path) -> None:
    """Acceptance pins the tools, so a Run accepted with a browser executes with one."""
    plain = declared(ToolShape(), tmp_path)
    browsing = declared(ToolShape(browser="plain"), tmp_path)
    plans = [
        AgentRunPlan.from_tools(tools, model_role="query", context_policy_revision="test-policy")
        for tools in (plain, browsing)
    ]

    assert plans[0].digest != plans[1].digest
    read = {tool.name: tool for tool in browsing}["read_resource"]
    assert "rendered" in read.definition.parameters["properties"]
    assert "rendered=true" in read.description
    # A Host with no Agent Browser is offered nothing to ask for.
    plain_read = {tool.name: tool for tool in plain}["read_resource"]
    assert "rendered" not in plain_read.definition.parameters["properties"]


@pytest.mark.parametrize("child", [False, True])
def test_no_built_in_tool_is_named_like_a_connection_tool(tmp_path: Path, child: bool) -> None:
    """The Connection prefix is Connections' alone, so their tools never meet a built-in name."""
    shape = ToolShape(
        web=True,
        browser="plain",
        environment=True,
        memory=True,
        skills="publish",
        child=child,
    )
    assert [tool.name for tool in declared(shape, tmp_path) if is_connection_tool(tool.name)] == []


def test_only_tools_that_change_nothing_outside_their_run_are_read_only(tmp_path: Path) -> None:
    """Read-only calls run beside each other; every other call is a barrier.

    A Connection tool stays sequential whatever its server claims: its effects are
    the remote account's, and nothing here can know them.
    """
    shape = ToolShape(
        web=True,
        browser="plain",
        connections=True,
        environment=True,
        memory=True,
        skills="publish",
    )
    tools = declared(shape, tmp_path)

    assert {tool.name for tool in tools if tool.read_only} == {
        "search_knowledge_base",
        "read_corpus_passage",
        "search_web",
        "read",
        "read_resource",
        "view",
        "grep",
        "find",
        "read_conversation",
        "read_subagent",
    }
    assert {
        "browser",
        "bash",
        "write",
        "materialize",
        "copy_from_conversation",
        "send_to_conversation",
        "edit",
        "attach_artifact",
        "memory_remember",
        "memory_undo",
        # Recall stays sequential though it only reads (ADR 0122).
        "memory_lookup",
        "mcp__notion__search",
    } <= {tool.name for tool in tools if not tool.read_only}


def test_workspace_tools_state_what_a_run_workspace_holds(tmp_path: Path) -> None:
    """All 24 `ls`, `find`, and `grep` calls of 34 live Runs met an empty
    workspace, some hunting knowledge-base documents as files, and follow-ups looked
    for an earlier Artifact at its old path. The shell says what it holds, once, since the
    model reads every description; the tools themselves stay product-neutral."""
    tools = {tool.name: tool for tool in declared(ToolShape(environment=True), tmp_path)}

    assert "ls" not in tools
    for name in ("find", "grep", "read"):
        assert "Session's workspace" not in tools[name].description
    description = tools["bash"].description
    assert "Each Run's workspace is the Session's workspace" in description
    assert "the files earlier Runs of this conversation left are already there" in description
    assert f"`{SESSION_NOTE_DIRECTORY}/` is its memory" in description
    assert "`tmp/` is scratch that is not carried to the next Run" in description
    assert "Knowledge-base documents are never files in it" in description
    assert "a Resource becomes one only when materialize copies its resource_id" in description
    assert "fetched pages" not in description, "what copies is materialize's to list"


def test_the_shell_states_its_environment_and_teaches_no_pwd_habit(tmp_path: Path) -> None:
    """A call starts in the workspace root, so a `cd` never carries over and `pwd` is no ritual;
    the network, the image and the Host's read-only layers are stated as the Run has them."""
    registry = registry_of(ToolShape(environment=True), tmp_path)
    layers = DeclaredLayers(
        declared=(
            DeclaredLayer(
                path=tmp_path / "data",
                capability="a shared table store",
                environment=(("TABLES", "x"),),
            ),
            DeclaredLayer(path=tmp_path / "skills", capability="skills"),
        )
    )
    registry = replacing(registry, EnvironmentModule(available=True, layers=layers))
    pins = {**pins_of(ToolShape(environment=True)), ENVIRONMENT: EnvironmentFacts("open")}
    bash = {tool.name: tool for tool in compose(registry, pins).declarations}["bash"].description

    assert "Every call is a new shell that starts in the workspace root" in bash
    assert "pwd" not in bash
    assert "The network reaches public hosts and no private address." in bash
    assert "not evidence you can cite" in bash and "cite a source with read_resource" in bash
    assert "each named by an environment variable: $TABLES is a shared table store." in bash
    assert "skills" not in bash, "a layer with no variable is not the shell's to name"
    for name in (*IMAGE_PACKAGES, *IMAGE_COMMANDS):
        assert name in bash
    assert "uv run --with <package> python" in bash
    assert "uv pip install --target <directory in the workspace> <package>" in bash
    assert "pypi.org and files.pythonhosted.org" in bash
    allowing = {tool.name: tool for tool in declared(ToolShape(environment=True), tmp_path)}
    assert "only the domains the operator allows" in allowing["bash"].description
    assert "format='original'" in allowing["materialize"].description


def test_the_file_tools_say_what_skills_is_only_to_a_run_that_holds_skills(tmp_path: Path) -> None:
    """``skills/`` is the activated Skills' read-only copy, and a search from the root leaves it out."""
    holding = {
        tool.name: tool.description
        for tool in declared(ToolShape(environment=True, skills="load"), tmp_path)
    }
    without = {
        tool.name: tool.description for tool in declared(ToolShape(environment=True), tmp_path)
    }

    for name in ("read", "bash", "grep"):
        assert SKILLS_FACT in holding[name], name
        assert "skills/" not in without[name], name
    assert SKILLS_FACT == (
        "`skills/` is a read-only copy of the activated Skills' files; the Session does not carry it."
    )
    # Only the search has a rule of its own about the directory.
    assert (
        "A search of `.` leaves it out; name a path under `skills/` to search it."
        in (holding["grep"])
    )
    assert "A search of `.`" not in holding["read"] + holding["bash"]


def test_the_image_facts_name_what_the_dockerfile_and_the_lock_install() -> None:
    """The shell's description lists the sandbox image's tools, and the image is this repository's."""
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    dependencies = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    names = {
        re.split(r"[\[<>=~! ]", dependency, maxsplit=1)[0].lower() for dependency in dependencies
    }

    assert {package.lower() for package in IMAGE_PACKAGES} <= names
    assert "markitdown" in names
    for command in ("node", "rg", "fd"):
        assert (
            f"/usr/local/bin/{command}" in dockerfile or f"/search-tools/{command}" in dockerfile
        ), command
    # uv is the runtime image's own copy of the one the builder installs at UV_VERSION, so the
    # version is decided in one place and the venv stays untouched.
    assert "uv" in IMAGE_COMMANDS
    assert re.search(r"^ARG UV_VERSION=\d", dockerfile, re.MULTILINE)
    assert re.search(
        r"^COPY --from=uv-bin /usr/local/bin/uv /usr/local/bin/uv$", dockerfile, re.MULTILINE
    )


def test_materialize_states_what_copies_and_that_the_copy_is_not_the_source(
    tmp_path: Path,
) -> None:
    """The model reads what a Run's Resources can become in the workspace on the tool that
    copies them, once; the tool itself stays product-neutral."""
    tools = {tool.name: tool for tool in declared(ToolShape(environment=True), tmp_path)}

    description = tools["materialize"].description
    assert "Agent Browser downloads and captures" in description
    assert "an earlier turn's Resources and Artifacts all copy" in description
    assert "cite what read_resource returns from it, never the copy" in description
    assert "Agent Browser" not in materialize_declaration().description


def test_a_narrowed_sessions_shell_names_only_the_tools_it_holds(tmp_path: Path) -> None:
    """A Child narrowed to a shell has no ``materialize`` and no ``read_resource``, so its shell
    is not told to copy a Resource or to cite one."""
    registry = registry_of(ToolShape(environment=True), tmp_path)
    pins = pins_of(ToolShape(environment=True))

    def shell(**narrowing: Any) -> str:
        composed = compose(registry, pins, **narrowing)
        return {tool.name: tool for tool in composed.declarations}["bash"].description

    whole = shell()
    narrowed = shell(child=True, tool_names=("bash", "write"))
    assert "materialize" in whole and "cite a source with read_resource" in whole
    assert "materialize" not in narrowed and "read_resource" not in narrowed
    assert "Knowledge-base documents are never files in it." in narrowed
    kept = shell(child=True, tool_names=("bash", "materialize", "read"))
    assert (
        "materialize copies its resource_id" in kept and "cite a source with read_resource" in kept
    )


def test_a_workspace_with_no_resource_reading_has_nothing_to_copy(tmp_path: Path) -> None:
    """A copy takes the bytes of a Resource, and a Run that cannot read Resources holds none."""
    shape = ToolShape(resources=False, subagents=False, environment=True)
    names = {tool.name for tool in declared(shape, tmp_path)}

    assert {"read", "bash", "write"} <= names
    assert "materialize" not in names


def test_read_resource_states_what_a_url_and_an_earlier_artifact_return(tmp_path: Path) -> None:
    publishing = {tool.name: tool for tool in declared(ToolShape(environment=True), tmp_path)}
    read = publishing["read_resource"].description

    assert "registers the page as a Resource" in read
    # Where to read is a line the model names, or a literal it asks to be located: the tool
    # ranks nothing, and the copy to grep carries the same line numbers.
    assert "find='text'" in read and "offset (a line number) and limit" in read
    assert "materialize(format='markdown') and grep the copy" in read
    # The workspace read is a separate Tool and says where a Resource is read instead.
    assert "read_resource for a url or resource_id" in publishing["read"].description
    assert (
        "An Artifact an earlier Run published is reopened by its resource_id, the "
        f"`{PUBLISHED_ARTIFACT_HANDLE_PREFIX}…` id in its `artifact:` link." in read
    )
    # A Run that cannot publish has no earlier Artifact to reopen.
    without_publication = {tool.name: tool for tool in declared(ToolShape(), tmp_path)}
    assert "reopened by its resource_id" not in without_publication["read_resource"].description


def test_no_description_offers_a_ranked_read_and_each_names_the_line_reading_that_replaced_it(
    tmp_path: Path,
) -> None:
    shape = ToolShape(web=True, browser="plain", environment=True)
    tools = {tool.name: tool for tool in declared(shape, tmp_path)}

    for name in ("read_resource", "search_web", "materialize", "browser", "read"):
        description = tools[name].description.lower()
        assert "focus" not in description and "ranked" not in description, name
    assert "find='...'" in tools["search_web"].description
    assert "read_resource(offset=..., limit=...)" in tools["materialize"].description
    assert "line numbers" in tools["materialize"].description


def test_skill_declarations_need_no_owner_or_catalogue(tmp_path: Path, monkeypatch) -> None:
    from dlightrag.engine.agent.skills import SkillCatalog

    def forbid_discovery(**_kwargs):
        raise AssertionError("declaration must not discover files")

    monkeypatch.setattr(SkillCatalog, "discover", forbid_discovery)
    factory = SkillsBundleFactory(global_root=tmp_path / "global", owner_root=tmp_path / "owners")
    load, publish = factory.offers()
    assert [tool.name for tool in skill_declarations(load=load, publish=publish, child=False)] == [
        "load_skill",
        "materialize_skill",
        "publish_skill",
        "delete_skill",
        "set_skill_enabled",
    ]
    # A kit write is the Run's construction work, not a Child's: it gets the read only.
    assert [tool.name for tool in skill_declarations(load=load, publish=publish, child=True)] == [
        "load_skill"
    ]
    assert list(tmp_path.iterdir()) == []


async def test_connection_acceptance_returns_only_the_stored_declaration() -> None:
    from dlightrag.engine.agent.run.bindings import RunConnectionBinding

    schema = {
        "type": "object",
        "title": "Remote lookup arguments",
        "properties": {"query": {"type": "string", "title": "What to look up"}},
        "required": ["query"],
    }
    catalogue = CatalogueTool("lookup", "Remote lookup.", schema, local_name="mcp__Remote__lookup")
    binding = RunConnectionBinding("owner", "a" * 32, 1, 1, "b" * 64)
    store = AsyncMock()
    from dlightrag.application.connections.models import PinnedCatalogue

    store.run_catalogues.return_value = [
        PinnedCatalogue(binding=binding, tools=(catalogue,), label="Remote")
    ]
    mcp = AsyncMock()
    connections = Connections(
        store=cast(Any, store), mcp=cast(Any, mcp), cipher=CredentialCipher(None)
    )

    accepted = await connections.bind_run(owner_id="owner")

    assert accepted.bindings == (binding,)
    assert len(accepted.tools) == 1
    declaration = accepted.tools[0]
    assert type(declaration) is ToolDeclaration
    assert declaration.definition.parameters == schema
    assert not hasattr(declaration, "execute")
    assert declaration.input_model.model_validate({"query": "fact"}).model_dump() == {
        "query": "fact"
    }
    with pytest.raises(ValueError):
        declaration.input_model.model_validate({"query": 3})
    assert mcp.mock_calls == []


def test_a_child_narrowed_to_read_keeps_what_read_could_do_before_the_split(
    tmp_path: Path,
) -> None:
    """ADR 0016: a list naming ``read`` keeps ``read_resource`` too, never more and never less.

    Before the split ``read`` also read Resources, including the spill any Tool's long output
    continues through; a parent's ``tools=["bash", "read"]`` must not lose that.
    """
    kept = {
        tool.name
        for tool in declared(
            ToolShape(environment=True, child=True, narrow=("bash", "read")), tmp_path
        )
    }
    assert {"bash", "read", "read_resource"} <= kept

    without_read = {
        tool.name
        for tool in declared(ToolShape(environment=True, child=True, narrow=("bash",)), tmp_path)
    }
    assert "read_resource" not in without_read


def test_instruction_goal_and_memory_lookup_tools_declare_compactable_false(
    tmp_path: Path,
) -> None:
    from dlightrag.agent_modules.goals.tools import get_goal_declaration

    shape = ToolShape(
        web=True,
        environment=True,
        memory=True,
        skills="load",
    )
    by_name = {tool.name: tool for tool in (*declared(shape, tmp_path), get_goal_declaration())}
    assert by_name["load_skill"].compactable is False
    assert by_name["get_goal"].compactable is False
    assert by_name["memory_lookup"].compactable is False
    assert by_name["read"].compactable is True
    assert by_name["search_web"].compactable is True
    assert by_name["bash"].compactable is True
    assert by_name["read"].repeat_guard == "failed_until_mutation"
    assert by_name["bash"].repeat_guard == "until_mutation"
    assert by_name["search_web"].repeat_guard == "window"
