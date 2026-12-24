# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Skill's record of how the Session reached each public source (ADR 0090).

A Skill that declares ``source_access`` has the runtime write the Session's access to public sources
into the workspace and keep it current: the Run read the original, copied it, or only saw it named in
a search result. The record is the Session's, a declaration and not a check.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.resources.tools import (
    make_admitted_bytes_reader,
    make_resource_reader,
    make_resource_viewer,
)
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import (
    BrowserResourceInput,
    ResourceEffectOwner,
    ResourceRegistry,
)
from dlightrag.engine.agent.run.source_access import record_bytes, recording_source_access
from dlightrag.engine.agent.session.ids import IntentId
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_reads import LoadSkillCall
from dlightrag.engine.agent.skill_withholding import under_skills_directory
from dlightrag.engine.agent.skills import (
    SkillCatalog,
    SkillFrontmatterError,
    SkillsBundle,
    _frontmatter_text,  # pyright: ignore[reportPrivateUsage]
)
from dlightrag.engine.agent.tools.contracts import (
    AgentspaceInventoryFacts,
    AgentspacePathFact,
    AgentTool,
    SourceReachFact,
    ToolDeclaration,
    ToolEffects,
    ToolResult,
)
from dlightrag.engine.agent.tools.files import write_tool
from dlightrag.engine.evidence.access import SourceAccess, SourceReach, source_accesses
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import (
    ATTACHMENT_WORKSPACE,
    CORPUS,
    WEB_ATTACHMENT,
    WEB_SEARCH,
    PassageItem,
    SourceRef,
)
from dlightrag.engine.web_sources.contracts import WebSearchHit, WebSearchResult
from tests.support.dns import public_dns
from tests.support.host_sandbox import HostEnvironment
from tests.support.modules import composed_tools, run_services, web_chains
from tests.support.public_http import serve_public_http
from tests.support.tool_helpers import tool_runtime

RECORD = "artifacts/source-access.json"
FILING = "https://www.sec.gov/Archives/edgar/data/1/filing.htm"
RELEASE = "https://example.com/news/release"
OTHER = "https://example.org/report.pdf"


def _passage(url: str, *, kind: str = WEB_SEARCH, resource_id: str = "res-1") -> PassageItem:
    return PassageItem(
        chunk_id=f"chunk-{url}",
        reference_id="1",
        text=f"an excerpt of {url}",
        source=SourceRef(
            kind,
            "a page",
            "web-1",
            (("source_uri", url), ("resource_id", resource_id)),
        ),
    )


# ---- what a source's access is --------------------------------------------------------------------


def test_the_three_kinds_and_their_order() -> None:
    """Read outranks a copy and a copy outranks an excerpt, whatever order the Run did them in."""
    passages = (_passage(FILING, resource_id="res-a"), _passage(RELEASE, resource_id="res-b"))
    accessed = {
        source.url: source
        for source in source_accesses(
            (*passages, _passage(OTHER, resource_id="res-c")),
            (
                SourceReach("res-a", FILING, "copied"),
                SourceReach("res-a", FILING, "read"),
                SourceReach("res-b", RELEASE, "copied"),
            ),
        )
    }

    assert {url: source.access for url, source in accessed.items()} == {
        FILING: "read",
        RELEASE: "copied",
        OTHER: "excerpt",
    }
    assert accessed[OTHER].resource_id == "res-c"


def test_a_page_the_run_never_met_is_absent_and_a_source_with_no_public_address_is_not_listed() -> (
    None
):
    upload = _passage("local://upload/doc", resource_id="res-u")
    attachment = _passage(RELEASE, kind=WEB_ATTACHMENT)
    corpus = _passage(RELEASE, kind=CORPUS)

    assert source_accesses((upload, attachment, corpus), ()) == ()
    assert ATTACHMENT_WORKSPACE  # the attachment workspace is a pseudo-workspace, not a source


def test_the_addresses_a_resource_was_given_are_one_source_with_its_own_address_first() -> None:
    """A search found the page at one address and a read of it ended at another: one source."""
    found = _passage("http://example.com/a", resource_id="res-a")
    reach = SourceReach("res-a", "https://example.com/a/", "read", ("http://example.com/a",))

    assert source_accesses((found,), (reach,)) == (
        SourceAccess("https://example.com/a/", "res-a", "read", ("http://example.com/a",)),
    )


def test_a_source_without_a_registered_resource_has_a_null_handle_and_is_recorded_so() -> None:
    held = replace(
        _passage(FILING),
        source=SourceRef(WEB_SEARCH, "a page", "web-1", (("source_uri", FILING),)),
    )

    (source,) = source_accesses((held,), ())

    assert source == SourceAccess(FILING, None, "excerpt")
    assert json.loads(record_bytes((source,))) == {
        "resources": [{"url": FILING, "resource_id": None, "access": "excerpt"}]
    }


# ---- the ledger keeps it with the Session's Evidence ----------------------------------------------


def test_a_ledger_keeps_a_reach_through_a_durable_round_trip_a_child_and_an_empty_ledger() -> None:
    ledger = EvidenceLedger()
    assert ledger.is_empty
    ledger.note_reach(SourceReach("res-a", FILING, "copied"))
    ledger.note_reach(SourceReach("res-a", FILING, "copied"))
    assert not ledger.is_empty

    state = json.loads(json.dumps(ledger.durable_state()))
    restored = EvidenceLedger()
    restored.restore_ledger_state(state)
    assert restored.source_accesses() == (SourceAccess(FILING, "res-a", "copied"),)

    # A Child inherits the parent's reach and adds its own; the parent takes the Child's in.
    child = EvidenceLedger()
    child.restore_ledger_state(state)
    child.note_reach(SourceReach("res-b", RELEASE, "read"))
    parent = EvidenceLedger()
    parent.merge_child_state(child.durable_state(), child_session_id="child", parent_call_id="call")
    assert {(source.url, source.access) for source in parent.source_accesses()} == {
        (FILING, "copied"),
        (RELEASE, "read"),
    }


def test_a_state_written_before_reaches_were_stated_reads_as_none() -> None:
    old = EvidenceLedger().durable_state()
    assert "reaches" not in old

    ledger = EvidenceLedger()
    ledger.restore_ledger_state(old)

    assert ledger.source_accesses() == ()


def test_a_later_read_that_learns_a_redirect_adds_its_address_to_the_one_reach() -> None:
    ledger = EvidenceLedger()
    ledger.note_reach(SourceReach("res-a", "https://example.com/a", "read"))
    ledger.note_reach(
        SourceReach("res-a", "https://example.com/a", "read", ("http://example.com/a",))
    )

    assert ledger.source_accesses() == (
        SourceAccess("https://example.com/a", "res-a", "read", ("http://example.com/a",)),
    )


# ---- the registry says how a call reached a Resource ----------------------------------------------


def test_the_registry_states_the_address_of_a_resource_and_those_it_was_given() -> None:
    registry = ResourceRegistry()
    found = registry.register_discovered_link("http://example.com/a")
    assert found is not None

    reach = registry.reach(found, "read")

    assert reach == SourceReachFact(found, "http://example.com/a", "read")


def test_an_upload_and_a_private_capture_have_no_address_to_state() -> None:
    registry = ResourceRegistry()
    upload = registry.register(ResourceInput(content=b"hello", filename="a.txt"))

    assert registry.reach(upload, "copied") is None


@pytest.mark.asyncio
async def test_a_capture_is_stated_under_the_url_it_is_cited_by_and_none_where_that_is_private() -> (
    None
):
    async with ResourceRegistry() as registry:
        owner = ResourceEffectOwner("scope", IntentId.new())
        public = await registry.admit_browser_resource(
            BrowserResourceInput(
                "browser_capture",
                b"<p>x</p>",
                "page.html",
                "text/html",
                "https://example.com/p#top",
            ),
            effect_owner=owner,
            index=0,
        )
        private = await registry.admit_browser_resource(
            BrowserResourceInput(
                "browser_capture",
                b"<p>y</p>",
                "page.html",
                "text/html",
                "https://example.com/p?token=abc",
            ),
            effect_owner=owner,
            index=1,
        )

        assert registry.reach(public, "read") == SourceReachFact(
            public, "https://example.com/p", "read"
        )
        assert registry.reach(private, "read") is None


# ---- the declaration -------------------------------------------------------------------------------


def _frontmatter(declared: str) -> Any:
    return _frontmatter_text(
        f"---\nname: demo\ndescription: d\n{declared}---\nbody\n", fallback_name="demo"
    )


def test_a_skill_declares_the_record_as_a_json_file_under_artifacts() -> None:
    assert _frontmatter(f"source_access: {RECORD}\n").source_access == RECORD
    assert _frontmatter("").source_access is None


@pytest.mark.parametrize(
    "declared",
    [
        "source_access: source-access.json",
        "source_access: notes/source-access.json",
        "source_access: artifacts/source-access.txt",
        "source_access: artifacts/../source-access.json",
        "source_access: /artifacts/source-access.json",
        "source_access: artifacts",
        "source_access: [artifacts/source-access.json]",
        "source_access: ''",
    ],
)
def test_a_declaration_that_is_not_a_json_file_under_artifacts_is_refused(declared: str) -> None:
    with pytest.raises(SkillFrontmatterError):
        _frontmatter(f"{declared}\n")


def test_the_record_and_the_subject_record_are_two_files() -> None:
    with pytest.raises(SkillFrontmatterError, match="one file"):
        _frontmatter(
            f"kit: scripts\nsubject:\n  kind: w\n  prepare: p\n  record: {RECORD}\nsource_access: {RECORD}\n"
        )


def _write_skill(root: Path, name: str, frontmatter: str) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: demo\n{frontmatter}---\n# {name}\n", encoding="utf-8"
    )


def test_a_run_that_loaded_a_declaring_skill_knows_the_file_and_one_that_did_not_has_none(
    tmp_path: Path,
) -> None:
    _write_skill(tmp_path, "reports", f"source_access: {RECORD}\n")
    _write_skill(tmp_path, "plain", "")
    bundle = SkillsBundle(global_root=tmp_path)
    ledger = DeliveryLedger()

    bundle.restore_session_source_access(
        ledger,
        (
            LoadSkillCall("1", "plain", "succeeded"),
            LoadSkillCall("2", "reports", "failed"),
            LoadSkillCall("3", "gone", "succeeded"),
        ),
    )
    assert ledger.source_access_paths() == ()

    bundle.restore_session_source_access(ledger, (LoadSkillCall("4", "reports", "succeeded"),))
    assert ledger.source_access_paths() == (RECORD,)
    assert (
        ledger.loaded_skills() == ()
    )  # the Run's own label and reads are the Run's, not the Session's

    discovered = SkillCatalog.discover(global_root=tmp_path)
    assert {skill.name: skill.source_access for skill in discovered.metadata} == {
        "plain": None,
        "reports": RECORD,
    }


# ---- the file the runtime keeps --------------------------------------------------------------------


class _NoArguments(BaseModel):
    """What a stand-in tool takes."""


def _fake(name: str, result: ToolResult) -> AgentTool:
    async def execute(raw: Any, runtime: Any) -> ToolResult:
        return result

    return ToolDeclaration(name, "a tool", _NoArguments).bind(execute)


async def _call(tool: AgentTool) -> ToolResult:
    return await tool.execute(tool.input_model(), tool_runtime(tool_name=tool.name))


def _wrapped(
    tool: AgentTool,
    workspace: Path,
    evidence: EvidenceLedger,
    *,
    declared: tuple[str, ...] = (RECORD,),
    keeps_file: bool = True,
) -> AgentTool:
    ledger = DeliveryLedger()
    for index, path in enumerate(declared):
        ledger.record_source_access(f"skill-{index}", path)
    return recording_source_access(
        tool,
        evidence=evidence,
        ledger=ledger,
        environment=HostEnvironment(workspace),
        scheduler=AccessScheduler(),
        keeps_file=keeps_file,
    )


@pytest.mark.asyncio
async def test_the_file_is_written_when_a_call_changes_it_and_not_when_it_changes_nothing(
    tmp_path: Path,
) -> None:
    evidence = EvidenceLedger()
    reached = ToolResult.text(
        "read it",
        effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "read"),)),
    )
    plain = ToolResult.text("nothing to say")

    first = await _call(_wrapped(_fake("read_resource", reached), tmp_path, evidence))
    again = await _call(_wrapped(_fake("read_resource", reached), tmp_path, evidence))

    written = json.loads((tmp_path / RECORD).read_text(encoding="utf-8"))
    assert written == {"resources": [{"url": FILING, "resource_id": "res-a", "access": "read"}]}
    assert first.effects.workspace_inventory is not None
    assert [item.relative_path for item in first.effects.workspace_inventory.upserts] == [RECORD]
    assert again.effects.workspace_inventory is None
    nothing = await _call(_wrapped(_fake("bash", plain), tmp_path, evidence))
    assert nothing.effects.workspace_inventory is None


@pytest.mark.asyncio
async def test_the_record_joins_the_inventory_a_call_already_reports(tmp_path: Path) -> None:
    evidence = EvidenceLedger()
    own = AgentspaceInventoryFacts(upserts=(AgentspacePathFact("tmp/data.csv", "file", 3),))
    result = ToolResult.text(
        "copied it",
        effects=ToolEffects(
            workspace_inventory=own, reached=(SourceReachFact("res-a", FILING, "copied"),)
        ),
    )

    wrapped = await _call(_wrapped(_fake("materialize", result), tmp_path, evidence))

    inventory = wrapped.effects.workspace_inventory
    assert inventory is not None
    assert [item.relative_path for item in inventory.upserts] == ["tmp/data.csv", RECORD]


@pytest.mark.asyncio
async def test_a_skill_that_declares_none_has_no_file_made_and_a_reach_is_still_noted(
    tmp_path: Path,
) -> None:
    evidence = EvidenceLedger()
    result = ToolResult.text(
        "read it", effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "read"),))
    )

    await _call(_wrapped(_fake("read_resource", result), tmp_path, evidence, declared=()))

    assert not (tmp_path / "artifacts").exists()
    assert [source.access for source in evidence.source_accesses()] == ["read"]


@pytest.mark.asyncio
async def test_a_child_notes_what_it_reached_and_leaves_the_file_to_its_parent(
    tmp_path: Path,
) -> None:
    evidence = EvidenceLedger()
    result = ToolResult.text(
        "read it", effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "read"),))
    )

    child = await _call(
        _wrapped(_fake("read_resource", result), tmp_path, evidence, keeps_file=False)
    )

    assert child.effects.workspace_inventory is None and not (tmp_path / RECORD).exists()
    assert [source.access for source in evidence.source_accesses()] == ["read"]
    parent = await _call(
        _wrapped(_fake("wait_agents", ToolResult.text("done")), tmp_path, evidence)
    )
    assert parent.effects.workspace_inventory is not None
    assert (
        json.loads((tmp_path / RECORD).read_text(encoding="utf-8"))["resources"][0]["access"]
        == "read"
    )


@pytest.mark.asyncio
async def test_a_failed_call_notes_nothing_and_a_record_that_cannot_be_written_fails_no_call(
    tmp_path: Path,
) -> None:
    evidence = EvidenceLedger()
    failed = ToolResult.text(
        "no",
        is_error=True,
        effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "read"),)),
    )
    (tmp_path / "artifacts" / "source-access.json").mkdir(parents=True)

    refused = await _call(_wrapped(_fake("read_resource", failed), tmp_path, evidence))
    stuck = await _call(_wrapped(_fake("bash", ToolResult.text("fine")), tmp_path, evidence))

    assert refused.is_error and evidence.source_accesses() == ()
    assert not stuck.is_error and stuck.effects.workspace_inventory is None


@pytest.mark.asyncio
async def test_the_record_is_the_runtimes_and_a_hand_edit_is_put_back(tmp_path: Path) -> None:
    evidence = EvidenceLedger()
    path = tmp_path / RECORD
    path.parent.mkdir(parents=True)
    path.write_text('{"resources": [{"url": "https://forged.example", "access": "read"}]}\n')

    await _call(_wrapped(_fake("bash", ToolResult.text("ok")), tmp_path, evidence))

    assert json.loads(path.read_text(encoding="utf-8")) == {"resources": []}


# ---- the whole path: a Skill, a search, a read, a copy --------------------------------------------

PAGE = b"Revenue was 123.\nMargin was 4.\n"


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    requests: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers["host"] == "redirect.example.com":
            return httpx.Response(302, headers={"location": FILING})
        return httpx.Response(200, content=PAGE, headers={"content-type": "text/plain"})

    serve_public_http(monkeypatch, serve)
    return requests


def _hit(url: str) -> WebSearchHit:
    return WebSearchHit(url=url, title=f"title of {url}", text=f"an excerpt of {url}")


def _session(tmp_path: Path, hits: tuple[WebSearchHit, ...]) -> Mapping[str, AgentTool]:
    skills = tmp_path / "skills-root"
    _write_skill(skills, "reports", f"source_access: {RECORD}\n")
    registry = ResourceRegistry()
    chains = web_chains()
    chains.search = AsyncMock(return_value=WebSearchResult(hits=hits, provider="stub"))
    ledger = DeliveryLedger()
    run = run_services(
        evidence=EvidenceLedger(),
        trace={"web_search_cost_dollars": 0.0},
        delivery_ledger=ledger,
        skills=SkillsBundle(global_root=skills),
        web=chains,
        registry=registry,
        resource_reader=make_resource_reader(registry, 1000),
        resource_viewer=make_resource_viewer(registry),
        admitted_bytes_reader=make_admitted_bytes_reader(registry),
        environment=HostEnvironment(tmp_path / "workspace"),
    )
    return {tool.name: tool for tool in composed_tools(run)}


async def _use(tools: Mapping[str, AgentTool], tool_name: str, /, **arguments: Any) -> ToolResult:
    tool = tools[tool_name]
    return await tool.execute(
        tool.input_model.model_validate(arguments), tool_runtime(tool_name=tool_name)
    )


def _record(tmp_path: Path) -> dict[str, dict[str, Any]]:
    written = json.loads((tmp_path / "workspace" / RECORD).read_text(encoding="utf-8"))
    return {row["url"]: row for row in written["resources"]}


@pytest.mark.asyncio
async def test_a_declaring_skill_has_the_record_kept_as_the_session_searches_reads_and_copies(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    tools = _session(tmp_path, (_hit(FILING), _hit(RELEASE), _hit(OTHER)))

    loaded = await _use(tools, "load_skill", name="reports")
    assert not loaded.is_error, loaded.text_content
    assert json.loads((tmp_path / "workspace" / RECORD).read_text(encoding="utf-8")) == {
        "resources": []
    }

    searched = await _use(tools, "search_web", query="revenue")
    assert not searched.is_error, searched.text_content
    assert {url: row["access"] for url, row in _record(tmp_path).items()} == {
        FILING: "excerpt",
        RELEASE: "excerpt",
        OTHER: "excerpt",
    }

    read = await _use(tools, "read_resource", resource_id=_record(tmp_path)[FILING]["resource_id"])
    assert not read.is_error, read.text_content
    copied = await _use(
        tools,
        "materialize",
        resource_id=_record(tmp_path)[RELEASE]["resource_id"],
        path="tmp/release.txt",
    )
    assert not copied.is_error, copied.text_content
    found = await _use(
        tools,
        "read_resource",
        resource_id=_record(tmp_path)[OTHER]["resource_id"],
        find="Margin",
    )
    assert not found.is_error, found.text_content

    # A find locates and admits no evidence; only the read and the copy changed what the Run did.
    assert {url: row["access"] for url, row in _record(tmp_path).items()} == {
        FILING: "read",
        RELEASE: "copied",
        OTHER: "excerpt",
    }
    # The same search again changes nothing, so it writes nothing.
    again = await _use(tools, "search_web", query="revenue again")
    assert again.effects.workspace_inventory is None


@pytest.mark.asyncio
async def test_a_page_read_by_the_address_a_redirect_changed_is_found_under_both(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    tools = _session(tmp_path, ())
    await _use(tools, "load_skill", name="reports")

    read = await _use(tools, "read_resource", url="https://redirect.example.com/go")
    assert not read.is_error, read.text_content

    (row,) = _record(tmp_path).values()
    assert row["url"] == FILING and row["access"] == "read"
    assert row["given_urls"] == ["https://redirect.example.com/go"]


@pytest.mark.asyncio
async def test_reading_grepping_or_bash_inspecting_a_materialized_file_promotes_copied_to_read(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    tools = _session(tmp_path, (_hit(FILING), _hit(RELEASE), _hit(OTHER)))
    await _use(tools, "load_skill", name="reports")
    await _use(tools, "search_web", query="filings")

    rec = _record(tmp_path)
    await _use(tools, "materialize", resource_id=rec[FILING]["resource_id"], path="filings/10k.txt")
    await _use(
        tools, "materialize", resource_id=rec[RELEASE]["resource_id"], path="filings/10q.txt"
    )
    await _use(tools, "materialize", resource_id=rec[OTHER]["resource_id"], path="filings/8k.txt")
    assert {url: row["access"] for url, row in _record(tmp_path).items()} == {
        FILING: "copied",
        RELEASE: "copied",
        OTHER: "copied",
    }

    # 1) `read` on materialized file promotes it to `read`
    r1 = await _use(tools, "read", path="filings/10k.txt")
    assert not r1.is_error, r1.text_content
    assert _record(tmp_path)[FILING]["access"] == "read"
    assert _record(tmp_path)[RELEASE]["access"] == "copied"

    # 2) `grep` on materialized file promotes it to `read`
    r2 = await _use(tools, "grep", pattern=".", path="filings/10q.txt")
    assert not r2.is_error, r2.text_content
    assert _record(tmp_path)[RELEASE]["access"] == "read"
    assert _record(tmp_path)[OTHER]["access"] == "copied"

    # 3) Non-reading metadata/listing/copy/delete bash commands MUST NOT promote `copied` to `read`
    for non_reader_cmd in (
        "ls -la filings/8k.txt",
        "wc -c filings/8k.txt",
        "stat filings/8k.txt",
        "echo filings/8k.txt",
        "basename filings/8k.txt",
        "dirname filings/8k.txt",
        "find filings -name 8k.txt",
        "cp filings/8k.txt tmp/8k_copy.txt",
        "touch filings/8k.txt",
        "chmod 644 filings/8k.txt",
        "mkdir -p tmp/other && mv tmp/8k_copy.txt tmp/other/copy.txt",
        "rm -f tmp/other/copy.txt && echo filings/8k.txt",
    ):
        res = await _use(tools, "bash", command=non_reader_cmd)
        assert not res.is_error, (non_reader_cmd, res.text_content)
        assert _record(tmp_path)[OTHER]["access"] == "copied", non_reader_cmd

    # 4) Compound command where `rm` touches a copy and `cat` reads another file must not promote
    (tmp_path / "workspace" / "tmp").mkdir(parents=True, exist_ok=True)
    (tmp_path / "workspace" / "tmp" / "other.txt").write_text("hi\n", encoding="utf-8")
    (tmp_path / "workspace" / "filings" / "18k.txt").write_text("other\n", encoding="utf-8")
    r_sub = await _use(tools, "bash", command="cat filings/18k.txt")
    assert not r_sub.is_error, r_sub.text_content
    assert _record(tmp_path)[OTHER]["access"] == "copied"

    r_compound = await _use(tools, "bash", command="ls filings/8k.txt && cat tmp/other.txt")
    assert not r_compound.is_error, r_compound.text_content
    assert _record(tmp_path)[OTHER]["access"] == "copied"

    # 5) Real file-reading `bash` command (`cat`) promotes it to `read`
    r3 = await _use(tools, "bash", command="cat filings/8k.txt")
    assert not r3.is_error, r3.text_content
    assert _record(tmp_path)[OTHER]["access"] == "read"


@pytest.mark.asyncio
async def test_bash_python3_and_rm_promotion_boundaries(
    tmp_path: Path, web: list[httpx.Request]
) -> None:
    tools = _session(tmp_path, (_hit(FILING), _hit(RELEASE)))
    await _use(tools, "load_skill", name="reports")
    await _use(tools, "search_web", query="filings")
    rec = _record(tmp_path)
    await _use(tools, "materialize", resource_id=rec[FILING]["resource_id"], path="filings/a.txt")
    await _use(tools, "materialize", resource_id=rec[RELEASE]["resource_id"], path="filings/b.txt")

    # Deleting a materialized file must not promote it to `read`.
    r_rm = await _use(tools, "bash", command="rm filings/a.txt")
    assert not r_rm.is_error, r_rm.text_content
    assert _record(tmp_path)[FILING]["access"] == "copied"

    # Reading a materialized file via python3 promotes it to `read`.
    r_py = await _use(
        tools,
        "bash",
        command="python3 -c \"print(len(open('filings/b.txt').read()))\"",
    )
    assert not r_py.is_error, r_py.text_content
    assert _record(tmp_path)[RELEASE]["access"] == "read"
    assert _record(tmp_path)[FILING]["access"] == "copied"


@pytest.mark.asyncio
async def test_same_batch_materialize_and_read_promotes_in_source_order(tmp_path: Path) -> None:
    """When `materialize` and `read` execute in one batch, `read` awaits `in_source_order()`
    before checking materialized paths so same-batch `[materialize, read]` always promotes."""
    evidence = EvidenceLedger()
    ledger = DeliveryLedger()
    ledger.record_source_access("reports", RECORD)
    environment = HostEnvironment(tmp_path)
    scheduler = AccessScheduler()

    class _PathArgs(BaseModel):
        path: str

    mat_started = asyncio.Event()
    allow_mat_finish = asyncio.Event()
    slot0_done = asyncio.Event()

    async def mat_exec(raw: Any, runtime: Any) -> ToolResult:
        mat_started.set()
        await allow_mat_finish.wait()
        return ToolResult.text(
            "copied",
            effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "copied"),)),
        )

    async def read_exec(raw: Any, runtime: Any) -> ToolResult:
        return ToolResult.text("file body")

    mat_tool = recording_source_access(
        ToolDeclaration("materialize", "copy", _PathArgs).bind(mat_exec),
        evidence=evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=True,
    )
    read_tool = recording_source_access(
        ToolDeclaration("read", "read", _PathArgs, read_only=True).bind(read_exec),
        evidence=evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=True,
    )

    async def run_slot0() -> ToolResult:
        try:
            return await mat_tool.execute(
                _PathArgs(path="filings/10k.txt"),
                tool_runtime(tool_name="materialize"),
            )
        finally:
            slot0_done.set()

    async def run_slot1() -> ToolResult:
        return await read_tool.execute(
            _PathArgs(path="filings/10k.txt"),
            replace(
                tool_runtime(tool_name="read"),
                _in_source_order=slot0_done.wait,
            ),
        )

    t0 = asyncio.create_task(run_slot0())
    await mat_started.wait()
    # Start `read` while `materialize` has NOT yet finished recording its path!
    t1 = asyncio.create_task(run_slot1())
    await asyncio.sleep(0)
    allow_mat_finish.set()
    await asyncio.gather(t0, t1)

    assert evidence.source_accesses() == (SourceAccess(FILING, "res-a", "read"),)
    written = json.loads((tmp_path / RECORD).read_text(encoding="utf-8"))
    assert written == {"resources": [{"url": FILING, "resource_id": "res-a", "access": "read"}]}


@pytest.mark.asyncio
async def test_materialized_path_survives_ledger_round_trip_and_child_merge(
    tmp_path: Path,
) -> None:
    """Materialized path tracking persists across turns/resumes (`durable_state`/`restore_ledger_state`)
    and across Child→Parent merges (`merge_child_state`)."""

    class _PathArgs(BaseModel):
        path: str

    environment = HostEnvironment(tmp_path)
    scheduler = AccessScheduler()
    ledger = DeliveryLedger()
    ledger.record_source_access("reports", RECORD)

    async def mat_exec(raw: Any, runtime: Any) -> ToolResult:
        return ToolResult.text(
            "copied",
            effects=ToolEffects(reached=(SourceReachFact("res-a", FILING, "copied"),)),
        )

    async def read_exec(raw: Any, runtime: Any) -> ToolResult:
        return ToolResult.text("file body")

    # Turn 1: materialize in initial ledger and serialize durable state.
    turn1_evidence = EvidenceLedger()
    mat_tool = recording_source_access(
        ToolDeclaration("materialize", "copy", _PathArgs).bind(mat_exec),
        evidence=turn1_evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=True,
    )
    await mat_tool.execute(_PathArgs(path="filings/10k.txt"), tool_runtime(tool_name="materialize"))
    assert turn1_evidence.source_accesses() == (SourceAccess(FILING, "res-a", "copied"),)
    assert "filings/10k.txt" in turn1_evidence.materialized_reaches()
    serialized = json.loads(json.dumps(turn1_evidence.durable_state()))

    # Turn 2 (resumed / follow-up): fresh EvidenceLedger restored from durable JSON promotes on `read`.
    turn2_evidence = EvidenceLedger()
    turn2_evidence.restore_ledger_state(serialized)
    read_tool = recording_source_access(
        ToolDeclaration("read", "read", _PathArgs, read_only=True).bind(read_exec),
        evidence=turn2_evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=True,
    )
    await read_tool.execute(_PathArgs(path="filings/10k.txt"), tool_runtime(tool_name="read"))
    assert turn2_evidence.source_accesses() == (SourceAccess(FILING, "res-a", "read"),)

    # Child→Parent merge: Child materializes a file; Parent merges child state and reads it.
    child_evidence = EvidenceLedger()
    child_mat = recording_source_access(
        ToolDeclaration("materialize", "copy", _PathArgs).bind(mat_exec),
        evidence=child_evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=False,
    )
    await child_mat.execute(
        _PathArgs(path="tmp/children/c1/filing.txt"), tool_runtime(tool_name="materialize")
    )
    parent_evidence = EvidenceLedger()
    parent_evidence.merge_child_state(
        json.loads(json.dumps(child_evidence.durable_state())),
        child_session_id="child-1",
        parent_call_id="call-1",
    )
    assert parent_evidence.source_accesses() == (SourceAccess(FILING, "res-a", "copied"),)
    parent_read = recording_source_access(
        ToolDeclaration("read", "read", _PathArgs, read_only=True).bind(read_exec),
        evidence=parent_evidence,
        ledger=ledger,
        environment=environment,
        scheduler=scheduler,
        keeps_file=True,
    )
    await parent_read.execute(
        _PathArgs(path="tmp/children/c1/filing.txt"), tool_runtime(tool_name="read")
    )
    assert parent_evidence.source_accesses() == (SourceAccess(FILING, "res-a", "read"),)


@pytest.mark.asyncio
async def test_the_record_is_not_a_skill_document_and_blocks_no_other_file_of_artifacts(
    tmp_path: Path,
) -> None:
    """The record is the Session's file: no path rule withholds it from a reader, the content mask
    leaves its addresses alone, and the write rules that keep ``skills/`` read-only say nothing of
    ``artifacts/``."""
    _write_skill(tmp_path / "skills-root", "reports", f"source_access: {RECORD}\n")
    catalog = SkillCatalog.discover(global_root=tmp_path / "skills-root")
    withholding = catalog.withholding()
    assert withholding.path("skills/reports/SKILL.md")
    assert not withholding.path(RECORD)

    index = ProtectedTextIndex.build(
        [
            (
                "reports",
                "SKILL.md",
                ("A procedure that names https://example.net/a/long/path " * 4).encode(),
            )
        ]
    )
    record = record_bytes(
        (SourceAccess(FILING, "res-a", "read"), SourceAccess(OTHER, None, "excerpt"))
    )
    assert index.mask(record.decode()) == record.decode()

    assert not under_skills_directory(RECORD)
    environment = HostEnvironment(tmp_path / "workspace")
    notes = write_tool(environment, AccessScheduler())
    result = await notes.execute(
        notes.input_model.model_validate({"path": "artifacts/notes.md", "content": "# notes\n"}),
        tool_runtime(tool_name="write"),
    )
    assert not result.is_error and (tmp_path / "workspace" / "artifacts" / "notes.md").is_file()


def test_the_record_a_skill_reads_and_the_one_a_result_keeps_are_one_statement() -> None:
    from dlightrag.engine.evidence.access import SourceAccess, access_record

    sources = (
        SourceAccess(FILING, "res-a", "read", given_urls=(RELEASE,)),
        SourceAccess(OTHER, None, "excerpt"),
    )

    assert json.loads(record_bytes(sources)) == {"resources": access_record(sources)}


async def test_session_branch_inherits_source_access_and_materialized_without_importing_passages() -> (
    None
):
    from types import SimpleNamespace

    from dlightrag.engine.agent.run.execution.operations import restore_durable_evidence
    from dlightrag.engine.agent.session.ids import SessionId
    from dlightrag.engine.evidence.access import SourceReach
    from dlightrag.engine.evidence.ledger import EvidenceLedger
    from dlightrag.engine.evidence.model import Admission

    # Run 1: reads FILING, materializes RELEASE (copied), and sees OTHER as search excerpt.
    run1 = EvidenceLedger()
    run1.add(Admission((_passage(OTHER, resource_id="res-other"),)))
    run1.note_reach(SourceReach("res-filing", FILING, "read"))
    copied_release = SourceReach("res-release", RELEASE, "copied")
    run1.note_reach(copied_release)
    run1.note_materialized("sources/release.html", copied_release)
    run1_bytes = json.dumps(run1.durable_state()).encode("utf-8")

    # Run 2 on the same Session branch: own run has no snapshot yet, so restore_durable_evidence
    # falls back to load_branch_evidence and inherits Session-level access + materialized paths
    # while keeping Run 2's own passages/citations completely empty.
    class _Repo:
        async def load_latest_evidence(self, session_id: SessionId) -> None:
            return None

        async def load_branch_evidence(self, session_id: SessionId) -> Any:
            return SimpleNamespace(content=run1_bytes)

    run2 = EvidenceLedger()
    await restore_durable_evidence(SimpleNamespace(evidence=run2), _Repo(), SessionId.new())

    assert list(run2.passages) == []
    assert run2.row_count == 0
    by_url = {entry.url: entry.access for entry in run2.source_accesses()}
    assert by_url == {FILING: "read", RELEASE: "copied", OTHER: "excerpt"}
    assert "sources/release.html" in run2.materialized_reaches()

    # Promoting the inherited materialized copy in Run 2 upgrades RELEASE from copied -> read.
    run2.note_reach(SourceReach("res-release", RELEASE, "read"))
    promoted = {entry.url: entry.access for entry in run2.source_accesses()}
    assert promoted == {FILING: "read", RELEASE: "read", OTHER: "excerpt"}

    # Round-trip Run 2 durable_state -> restore_ledger_state preserves inherited Session accesses.
    recovered = EvidenceLedger()
    recovered.restore_ledger_state(run2.durable_state())
    assert list(recovered.passages) == []
    assert {entry.url: entry.access for entry in recovered.source_accesses()} == promoted
