# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Structured root Artifact attachment through the parent Run's tool."""

import hashlib
import json
import threading
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.agent_modules.artifacts.tools import (
    AttachArtifactArgs,
    attach_artifact_declaration,
    attach_artifact_tool,
)
from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits, artifact_resource_id
from dlightrag.engine.agent.sealed_artifact import SealedArtifact
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_reads import Activation, RequiredRead
from dlightrag.engine.agent.skills import SealedArtifactDeclaration
from dlightrag.engine.agent.tools.contracts import AdmittedBytes, ToolResult, ToolRuntime
from dlightrag.engine.sources import DeclaredSource
from tests.support.host_sandbox import HostEnvironment
from tests.support.tool_helpers import recording_tool_runtime, tool_runtime

_PROTECTED_DOCUMENT = (
    "Every claim in a draft is checked against the passage it cites before the answer leaves "
    "the Run. When the passage does not support the claim, the sentence is removed instead of "
    "softened, and the gap is named in the same paragraph. The check runs again on the final "
    "draft in the same order, so a reader can follow what changed between two versions "
    "without reading the whole ledger. Nothing is filled in from memory: an absence is stated, "
    "not guessed, because a confident sentence that no evidence carries is the one failure this "
    "method exists to prevent."
)


def _protected_index() -> ProtectedTextIndex:
    return ProtectedTextIndex.build(
        [("method", "references/method.md", _PROTECTED_DOCUMENT.encode("utf-8"))]
    )


def _ledger_with_a_missing_read() -> DeliveryLedger:
    """One attempt that loaded the sealed Skill and read none of its declared references."""
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(
            RequiredRead(
                paths=("references/grounding-protocol.md",),
                when="before the first number",
            ),
        ),
    )
    return ledger


def _ledger_for_a_skill_without_a_verifier() -> DeliveryLedger:
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="interactive-html",
        verifier=None,
        required_reads=(),
    )
    return ledger


@pytest.mark.asyncio
async def test_attach_artifact_validates_and_returns_a_structured_receipt(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
    )

    result = await tool.execute(
        AttachArtifactArgs(path="analysis.md", label="Open analysis"),
        tool_runtime(),
    )

    assert tool.replay_policy == "replayable"
    # The tool says how attaching works; when to attach is the system prompt's judgment.
    assert "included automatically" in tool.description
    assert result.is_error is False
    assert "[Open analysis](artifact:artifact-431b1900963e6cd2f4a1)" in result.text_content
    assert result.details is not None
    # The receipt names the address a later turn reads the published version with:
    # it is the same deterministic id publication binds, so it is known now.
    assert result.details["artifact_attachment"] == {
        "relative_path": "analysis.md",
        "label": "Open analysis",
        "content_digest": hashlib.sha256(b"Grounded analysis.").hexdigest(),
        "size_bytes": len(b"Grounded analysis."),
        "presentation": "markdown",
        "resource_id": "artifact-431b1900963e6cd2f4a1",
        "sources": [],
    }


@pytest.mark.asyncio
async def test_attaching_without_a_loaded_skill_says_the_reader_record_is_unattested(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text('<html lang="zh">report</html>', encoding="utf-8")
    ledger = DeliveryLedger()
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        delivery_ledger=ledger,
    )

    result = await tool.execute(AttachArtifactArgs(path="report.html"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "reader's record will publish report.html as unattested" in result.text_content
    assert ledger.no_skill_delivery() != ()


@pytest.mark.asyncio
async def test_attach_artifact_validates_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.agent_modules.artifacts import tools as artifacts

    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    prepare = artifacts.prepare_artifact_attachment
    threads: list[threading.Thread] = []

    def probe(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread())
        return prepare(*args, **kwargs)

    monkeypatch.setattr(artifacts, "prepare_artifact_attachment", probe)
    tool = attach_artifact_tool(root, scheduler=AccessScheduler(), limits=PublicationLimits())

    result = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())

    assert result.is_error is False
    assert threads and threads[0] is not threading.current_thread()
    assert threads[0].name.startswith("artifact-check")


@pytest.mark.asyncio
async def test_attach_artifact_rejects_missing_and_unsafe_paths(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
    )

    missing = await tool.execute(AttachArtifactArgs(path="missing.md"), tool_runtime())
    unsafe = await tool.execute(AttachArtifactArgs(path="../secret.md"), tool_runtime())

    assert missing.is_error is True
    assert missing.text_content.startswith("missing_file:")
    assert unsafe.is_error is True
    assert unsafe.text_content.startswith("invalid_reference:")


@pytest.mark.asyncio
async def test_attach_artifact_reports_its_path_as_the_live_subject(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    updates: list[ToolResult] = []

    await attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
    ).execute(
        AttachArtifactArgs(path="analysis.md"),
        recording_tool_runtime(updates, tool_name="attach_artifact"),
    )

    # The first update names the file; what follows records the files the check accepted.
    assert [update.subject for update in updates] == ["analysis.md", None]


def test_the_description_states_that_an_earlier_turns_artifact_is_attached_again() -> None:
    # Publication refuses an Answer that links an Artifact outside this Run's attachment
    # closure, and the correction pass is the first place a model would otherwise learn it.
    description = attach_artifact_declaration().description

    assert "attached in this Run" in description
    assert "earlier turn's Artifact" in description
    assert "attached again" in description


EARLIER = "artifact-5f0c9e1d2a3b4c5d6e7f"


def _restoring_tool(tmp_path: Path, content: bytes, calls: list[str] | None = None):
    """The tool as composition builds it, with a reader that holds one earlier Artifact."""

    async def reader(resource_id: str, runtime: ToolRuntime) -> AdmittedBytes | ToolResult:
        if calls is not None:
            calls.append(resource_id)
        return AdmittedBytes("res-adopted", "text/markdown", content, "analysis.md")

    root = tmp_path / "artifacts"
    root.mkdir(exist_ok=True)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        admitted_bytes_reader=reader,
    )
    return tool, root


@pytest.mark.asyncio
async def test_an_earlier_artifact_is_restored_and_attached_in_one_call(tmp_path: Path) -> None:
    tool, root = _restoring_tool(tmp_path, b"Earlier analysis.")

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is False, result.text_content
    assert (root / "analysis.md").read_bytes() == b"Earlier analysis."
    assert result.text_content.startswith(f"restored {EARLIER} to artifacts/analysis.md; attached")
    # Restored under its own filename, it keeps the address it was published at.
    assert result.details is not None
    assert result.details["artifact_attachment"]["resource_id"] == artifact_resource_id(
        "analysis.md"
    )
    assert result.effects.workspace_inventory is not None


@pytest.mark.asyncio
async def test_an_identical_file_already_in_place_is_attached_without_a_write(
    tmp_path: Path,
) -> None:
    tool, root = _restoring_tool(tmp_path, b"Earlier analysis.")
    (root / "analysis.md").write_bytes(b"Earlier analysis.")

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is False
    assert result.effects.workspace_inventory is None


@pytest.mark.asyncio
async def test_a_different_file_in_the_way_is_never_overwritten(tmp_path: Path) -> None:
    tool, root = _restoring_tool(tmp_path, b"Earlier analysis.")
    (root / "analysis.md").write_bytes(b"This turn's new draft.")

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is True
    assert "already holds a different file" in result.text_content
    assert (root / "analysis.md").read_bytes() == b"This turn's new draft."


@pytest.mark.asyncio
async def test_resource_id_takes_only_an_artifact_handle(tmp_path: Path) -> None:
    calls: list[str] = []
    tool, _root = _restoring_tool(tmp_path, b"x", calls)

    result = await tool.execute(AttachArtifactArgs(resource_id="res-upload-1"), tool_runtime())

    assert result.is_error is True
    assert "earlier turn's Artifact handle (artifact-" in result.text_content
    assert calls == []


@pytest.mark.asyncio
async def test_a_run_that_cannot_read_earlier_artifacts_says_so(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    tool = attach_artifact_tool(root, scheduler=AccessScheduler(), limits=PublicationLimits())

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is True
    assert "cannot read earlier Artifacts" in result.text_content


def test_a_call_names_exactly_one_of_path_or_resource_id() -> None:
    with pytest.raises(ValidationError):
        AttachArtifactArgs()
    with pytest.raises(ValidationError):
        AttachArtifactArgs(path="analysis.md", resource_id=EARLIER)
    # What produced a file is declared where the file is attached, never on a restore: the
    # earlier publication already carries its own sources.
    with pytest.raises(ValidationError):
        AttachArtifactArgs(resource_id=EARLIER, sources=["build.py"])


def _docx_bytes() -> bytes:
    """The smallest container publication accepts as the Office document it claims to be."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        archive.writestr("word/document.xml", "<w:document/>")
    return buffer.getvalue()


def _source_tool(tmp_path: Path, *, sources: list[str]):
    """The tool as composition builds it, over a workspace holding a deliverable and its files."""
    root = tmp_path / "artifacts"
    root.mkdir(exist_ok=True)
    (root / "report.docx").write_bytes(_docx_bytes())
    (root / "build.py").write_text("print('build')\n", encoding="utf-8")
    (root / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
    )
    return tool, root


@pytest.mark.asyncio
async def test_a_deliverable_declares_the_files_it_was_built_from(tmp_path: Path) -> None:
    tool, _root = _source_tool(tmp_path, sources=[])

    result = await tool.execute(
        AttachArtifactArgs(path="report.docx", sources=["build.py", "data.csv"]), tool_runtime()
    )

    assert result.is_error is False, result.text_content
    assert result.details is not None
    assert result.details["artifact_attachment"]["sources"] == ["build.py", "data.csv"]
    assert "the 2 file(s) it was built from" in result.text_content
    assert "build.py, data.csv" in result.text_content


@pytest.mark.asyncio
async def test_a_declared_source_the_workspace_does_not_hold_is_refused(tmp_path: Path) -> None:
    tool, _root = _source_tool(tmp_path, sources=[])

    result = await tool.execute(
        AttachArtifactArgs(path="report.docx", sources=["build.py", "nowhere.py"]), tool_runtime()
    )

    assert result.is_error is True
    assert result.text_content.startswith("missing_file:")
    assert "nowhere.py" in result.text_content


@pytest.mark.asyncio
async def test_a_deliverable_cannot_be_its_own_source(tmp_path: Path) -> None:
    tool, _root = _source_tool(tmp_path, sources=[])

    result = await tool.execute(
        AttachArtifactArgs(path="report.docx", sources=["report.docx"]), tool_runtime()
    )

    assert result.is_error is True
    assert "cannot be its own source" in result.text_content


@pytest.mark.asyncio
async def test_reopening_a_published_deliverable_brings_back_what_built_it(tmp_path: Path) -> None:
    """The loop the feature exists for: restore the product, and its sources come with it."""

    async def reader(resource_id: str, runtime: ToolRuntime) -> AdmittedBytes | ToolResult:
        if resource_id == "res-build":
            return AdmittedBytes("res-build", "text/x-python", b"print('build')\n", "build.py")
        if resource_id == "res-data":
            return AdmittedBytes("res-data", "text/csv", b"a,b\n1,2\n", "data.csv")
        return AdmittedBytes(
            "res-adopted",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            _docx_bytes(),
            "report.docx",
            (DeclaredSource("build.py", "res-build"), DeclaredSource("data.csv", "res-data")),
        )

    root = tmp_path / "artifacts"
    root.mkdir()
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        admitted_bytes_reader=reader,
    )

    # A file this Run already wrote for one source is its own work and is left alone.
    (root / "data.csv").write_text("a,b\n9,9\n", encoding="utf-8")

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is False, result.text_content
    assert (root / "report.docx").read_bytes() == _docx_bytes()
    assert (root / "build.py").read_text(encoding="utf-8") == "print('build')\n"
    assert (root / "data.csv").read_text(encoding="utf-8") == "a,b\n9,9\n"
    # Both are declared again, so the next turn's publication keeps the kit intact.
    assert result.details is not None
    assert result.details["artifact_attachment"]["sources"] == ["build.py", "data.csv"]
    # The receipt names what came back, what the workspace already had, and what it could not
    # read: a kit that returned short is not the kit that was published.
    assert "with build.py" in result.text_content
    assert "kept the workspace's own data.csv" in result.text_content


@pytest.mark.asyncio
async def test_a_workspace_reached_through_a_symlink_restores_like_any_other(
    tmp_path: Path,
) -> None:
    # The environment resolves its root and the artifacts directory may not be: the tool
    # must compare the two as the same place.
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    (linked / "artifacts").mkdir()

    async def reader(resource_id: str, runtime: ToolRuntime) -> AdmittedBytes | ToolResult:
        return AdmittedBytes("res-adopted", "text/csv", b"a,b\n1,2\n", "ledger.csv")

    tool = attach_artifact_tool(
        linked / "artifacts",
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(linked),
        admitted_bytes_reader=reader,
    )

    result = await tool.execute(AttachArtifactArgs(resource_id=EARLIER), tool_runtime())

    assert result.is_error is False, result.text_content
    assert (real / "artifacts" / "ledger.csv").read_bytes() == b"a,b\n1,2\n"


# --- the delivery record preview ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_successful_attach_previews_the_record_the_reader_will_see(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        delivery_ledger=_ledger_with_a_missing_read(),
    )

    result = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())

    assert result.is_error is False
    assert "(artifact:artifact-" in result.text_content
    assert "Delivery record preview" in result.text_content
    # The path is what a model can ``read`` from the workspace root, and the line says what counts.
    assert "not read: skills/sealed-report/references/grounding-protocol.md" in result.text_content
    assert "last line" in result.text_content
    assert "no command recorded so far shows that sealed-report's verifier" in result.text_content
    assert "withholds nothing and changes no file" in result.text_content
    # Nothing here names a Skill's text, so a reader's surfaces have nothing to withhold of it.
    assert result.reader_text is None


@pytest.mark.asyncio
async def test_the_attach_preview_names_a_skill_file_a_command_changed(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    skill = tmp_path / "skills" / "sealed-report"
    (skill / "references").mkdir(parents=True)
    card = b"the card\n"
    (skill / "SKILL.md").write_bytes(b"the hub\n")
    (skill / "references" / "grounding-protocol.md").write_bytes(b"EDITED\n")
    ledger = _ledger_with_a_missing_read()
    ledger.record_call(
        tool_name="load_skill",
        facts=Activation(
            "sealed-report",
            "builtin",
            hashlib.sha256(b"the hub\n").hexdigest(),
            (("references/grounding-protocol.md", hashlib.sha256(card).hexdigest()),),
            True,
        ).facts(),
        failed=False,
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        delivery_ledger=ledger,
    )

    result = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "skills/sealed-report/references/grounding-protocol.md no longer hold" in (
        result.text_content
    )
    assert "`load_skill` sealed-report puts the Skill's own copy back" in result.text_content
    # A note on the attach, never a refusal.
    assert "(artifact:artifact-" in result.text_content

    (skill / "references" / "grounding-protocol.md").write_bytes(card)
    clean = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())
    assert "no longer hold" not in clean.text_content


@pytest.mark.asyncio
async def test_an_html_page_without_the_toolkit_provenance_is_named_in_the_preview(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(
        "<html><body><h1>Hand written</h1></body></html>", encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        delivery_ledger=_ledger_for_a_skill_without_a_verifier(),
    )

    result = await tool.execute(AttachArtifactArgs(path="report.html"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "carries no report-source block" in result.text_content
    assert "report.html" in result.text_content


@pytest.mark.asyncio
async def test_a_toolkit_built_page_and_a_covered_record_add_no_preview_line(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(
        '<html><body><script type="application/json" id="report-source">{}</script>'
        "<p>Built.</p></body></html>",
        encoding="utf-8",
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        delivery_ledger=_ledger_for_a_skill_without_a_verifier(),
    )

    result = await tool.execute(AttachArtifactArgs(path="report.html"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "Delivery record preview" not in result.text_content


@pytest.mark.asyncio
async def test_an_attach_without_a_ledger_says_nothing_new(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
    )

    result = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())

    assert result.is_error is False
    assert "Delivery record preview" not in result.text_content


_SEALED_DECLARATION = SealedArtifactDeclaration(
    name="case.json", gate="scripts/verify_sealed_case.py", unsealed_label="Unsealed memo"
)


def _gate(tmp_path: Path, *, claim: str, sealed: bool) -> Path:
    """A minimal sealed-artifact gate: prints the three-state report a Skill's gate prints, and exits."""
    gate = tmp_path / "gate.py"
    reasons = (
        "[]" if sealed or claim == "none" else "['the case seal does not cover the current bytes']"
    )
    gate.write_text(
        "import json\n"
        f"print(json.dumps({{'claim': {claim!r}, 'sealed': {sealed!r}, 'reasons': {reasons}}}))\n"
        f"raise SystemExit({0 if sealed or claim == 'none' else 1})\n",
        encoding="utf-8",
    )
    return gate


def _case_contract(
    tmp_path: Path, *, claim: str = "sealed", sealed: bool = True, name: str = "case.json"
) -> SealedArtifact:
    return SealedArtifact(
        skill="sealed-report",
        name=name,
        gate=_gate(tmp_path, claim=claim, sealed=sealed),
    )


@pytest.mark.asyncio
async def test_a_claimed_sealed_artifact_is_refused_when_its_skill_gate_declines(
    tmp_path: Path,
) -> None:
    """The gate runs on the bytes: an unsealed `case.json` is withheld with the gate's reason."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json", label="Case"), tool_runtime())

    assert result.is_error is True
    assert "refused case.json" in result.text_content
    assert "does not cover the current bytes" in result.text_content
    assert "withheld" in result.text_content
    assert not (tmp_path / "published").exists()


@pytest.mark.asyncio
async def test_a_sealed_artifact_attaches_from_its_bytes_not_the_current_attempt(
    tmp_path: Path,
) -> None:
    """A later turn re-attaches a case whose sealing command ran in another attempt: the bytes rule.

    The delivery ledger here is the *unsealed* one (a missing read, no verifier run), which is what
    a continuation sees. The Artifact is sealed, and the Skill's gate says so, so it attaches.
    """
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        delivery_ledger=_ledger_with_a_missing_read(),
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json", label="Case"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "attached case.json" in result.text_content


@pytest.mark.asyncio
async def test_an_ordinary_document_under_no_declared_name_is_not_gated(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "analysis.md").write_text("Grounded analysis.", encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="analysis.md"), tool_runtime())

    assert result.is_error is False
    assert "attached analysis.md" in result.text_content


@pytest.mark.asyncio
async def test_a_same_named_file_without_the_marker_attaches_as_an_ordinary_document(
    tmp_path: Path,
) -> None:
    """A draft or data file named `case.json` is not a sealed claim: no gate, no refusal."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text('{"case_version": "2.0"}', encoding="utf-8")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="none", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "attached case.json" in result.text_content


@pytest.mark.asyncio
async def test_a_gate_attested_attach_lifts_the_unsealed_label(tmp_path: Path) -> None:
    """A later turn attaching the sealed file has proof; the old missing read does not label it."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    read = RequiredRead(paths=("references/gate-audit.md",), when="before delivery")
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(read,),
        sealed_artifact=_SEALED_DECLARATION,
    )
    preview = ledger.preview()
    assert preview is not None
    assert preview.unsealed_labels == ("Unsealed memo",)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        delivery_ledger=ledger,
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json"), tool_runtime())

    assert result.is_error is False, result.text_content
    preview = ledger.preview()
    assert preview is not None
    assert preview.unsealed_labels == ()


@pytest.mark.parametrize("target", ["case.json", artifact_resource_id("case.json")])
@pytest.mark.asyncio
async def test_a_sealed_case_linked_from_an_ordinary_page_is_gated_too(
    tmp_path: Path, target: str
) -> None:
    """A rejected sealed case cannot reach the reader as a dependency of a page that attaches,
    whether the page links it by its path or by its resource id."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "notes.md").write_text(f"[the case](artifact:{target})", encoding="utf-8")
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="notes.md"), tool_runtime())

    assert result.is_error is True
    assert "refused case.json" in result.text_content


@pytest.mark.asyncio
async def test_a_sealed_case_declared_as_an_ordinary_pages_source_is_gated_too(
    tmp_path: Path,
) -> None:
    """A workbook cannot link its inputs, so declared sources ship with it; they are gated too."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "book.md").write_text("The workbook.", encoding="utf-8")
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(
        AttachArtifactArgs(path="book.md", sources=["case.json"]), tool_runtime()
    )

    assert result.is_error is True
    assert "refused case.json" in result.text_content


@pytest.mark.asyncio
async def test_an_attach_records_the_digest_of_every_file_of_its_closure(tmp_path: Path) -> None:
    """The record settlement holds the published bytes to: the root, what it links and its
    sources, each with the Skill whose gate attested it."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "page.md").write_text("[numbers](artifact:numbers.csv)", encoding="utf-8")
    (root / "numbers.csv").write_text("a\n1\n", encoding="utf-8")
    (root / "case.json").write_text('{"delivery": {"case_seal": {}}}', encoding="utf-8")
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(),
        sealed_artifact=_SEALED_DECLARATION,
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        delivery_ledger=ledger,
        sealed_artifacts=(_case_contract(tmp_path),),
    )
    updates: list[ToolResult] = []

    result = await tool.execute(
        AttachArtifactArgs(path="page.md", sources=["case.json"]),
        recording_tool_runtime(updates, tool_name="attach_artifact"),
    )

    assert result.is_error is False, result.text_content
    recorded = [update.progress_facts for update in updates if update.progress_facts]
    assert recorded == [
        {
            "attached_file": artifact_resource_id(name),
            "attached_digest": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            **({"sealed_skill": "sealed-report"} if name == "case.json" else {}),
        }
        for name in ("page.md", "case.json", "numbers.csv")
    ]
    # The source the gate attested is the one that must publish: refusing it takes the label back.
    assert ledger.withdraw_attestations({artifact_resource_id("case.json")}) == ("Unsealed memo",)


@pytest.mark.asyncio
async def test_a_refused_sealed_attach_is_recorded_in_the_delivery_record(
    tmp_path: Path,
) -> None:
    """A refused sealed claim stays a delivery finding and leaves the answer labelled."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text(
        '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}', encoding="utf-8"
    )
    read = RequiredRead(paths=("references/gate-audit.md",), when="before delivery")
    ledger = DeliveryLedger()
    ledger.record_load(
        skill="sealed-report",
        verifier="scripts/validate_model.py",
        required_reads=(read,),
        sealed_artifact=_SEALED_DECLARATION,
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        delivery_ledger=ledger,
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json"), tool_runtime())

    assert result.is_error is True
    preview = ledger.preview()
    assert preview is not None and preview.unsealed_labels == ("Unsealed memo",)
    assert [row[0] for row in preview.sealed_refused] == ["case.json"]
    assert "refused case.json" in preview.text()


@pytest.mark.asyncio
async def test_a_zip_that_carries_the_sealed_name_is_gated_by_its_member(tmp_path: Path) -> None:
    """A sealed case shipped inside a zip is the same bytes; the gate reads the member, not a name."""
    root = tmp_path / "artifacts"
    root.mkdir()
    archive = root / "deliverable.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "case.json", '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}'
        )
        zf.writestr("notes.txt", "notes")
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path, claim="unsealed", sealed=False),),
    )

    result = await tool.execute(AttachArtifactArgs(path="deliverable.zip"), tool_runtime())

    assert result.is_error is True
    assert "refused deliverable.zip" in result.text_content


@pytest.mark.asyncio
async def test_a_zip_with_two_copies_of_the_sealed_name_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    archive = root / "deliverable.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        claimed = '{"delivery": {"case_seal": {"algorithm": "jcs-sha256", "digest": "x"}}}'
        zf.writestr("case.json", claimed)
        zf.writestr("copies/case.json", claimed)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(AttachArtifactArgs(path="deliverable.zip"), tool_runtime())

    assert result.is_error is True
    assert "2 files named" in result.text_content


@pytest.mark.asyncio
async def test_a_sealed_case_is_machine_data_not_reader_prose(tmp_path: Path) -> None:
    """The declared sealed artifact legitimately carries engine/verifier prose: the exact-byte
    gate still protects the Skill's documents, but the text gate does not refuse the case."""
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_text(
        json.dumps({"delivery": {"audit": {"detail": _PROTECTED_DOCUMENT}}}), encoding="utf-8"
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        protected_index=_protected_index,
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(AttachArtifactArgs(path="case.json", label="Case"), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "attached case.json" in result.text_content


@pytest.mark.asyncio
async def test_a_page_that_reproduces_protected_prose_is_still_refused(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(
        f"<!doctype html><html><body><p>{_PROTECTED_DOCUMENT}</p></body></html>",
        encoding="utf-8",
    )
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        protected_index=_protected_index,
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(AttachArtifactArgs(path="report.html"), tool_runtime())

    assert result.is_error is True
    assert "protected_content" in result.text_content


@pytest.mark.asyncio
async def test_a_zip_carrying_the_sealed_case_is_exempt_for_that_member(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "case.json", json.dumps({"delivery": {"audit": {"detail": _PROTECTED_DOCUMENT}}})
        )
        archive.writestr("README.md", "Delivery archive.")
    (root / "delivery.zip").write_bytes(buffer.getvalue())
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        protected_index=_protected_index,
        sealed_artifacts=(_case_contract(tmp_path),),
    )

    result = await tool.execute(
        AttachArtifactArgs(path="delivery.zip", label="Delivery"), tool_runtime()
    )

    assert result.is_error is False, result.text_content
    assert "attached delivery.zip" in result.text_content


def test_safe_filename_preserves_utf8_and_strips_unsafe_characters() -> None:
    from dlightrag.agent_modules.artifacts.publication import _safe_filename

    assert _safe_filename("报告.pdf") == "报告.pdf"
    assert _safe_filename("docs/财务 报告-2026.pdf") == "财务 报告-2026.pdf"
    assert _safe_filename("../escape/日本語_レポート.csv") == "日本語_レポート.csv"
    assert _safe_filename('bad\u202ename";\r\n.txt') == "bad_name_.txt"
    assert _safe_filename("...") == "artifact"


def test_artifact_response_emits_rfc5987_utf8_header_and_svg_csp_with_parameters() -> None:
    from dlightrag.adapters.http.artifact_delivery import INERT_SVG_CSP, artifact_response

    media_type, headers = artifact_response(
        {"media_type": "application/pdf", "filename": "报告.pdf"},
        download=False,
        content_range=None,
    )
    assert media_type == "application/pdf"
    disposition = headers["Content-Disposition"]
    # Must encode cleanly as latin-1 for Starlette/ASGI HTTP headers.
    disposition.encode("latin-1")
    assert (
        disposition == "inline; filename=\"artifact.pdf\"; filename*=UTF-8''%E6%8A%A5%E5%91%8A.pdf"
    )

    svg_type, svg_headers = artifact_response(
        {"media_type": "image/svg+xml; charset=utf-8", "filename": "图表.svg"},
        download=False,
        content_range=None,
    )
    assert svg_type == "image/svg+xml; charset=utf-8"
    assert svg_headers["Content-Security-Policy"] == INERT_SVG_CSP
    svg_headers["Content-Disposition"].encode("latin-1")
    assert "filename*=UTF-8''%E5%9B%BE%E8%A1%A8.svg" in svg_headers["Content-Disposition"]


@pytest.mark.asyncio
async def test_attaching_an_html_page_with_a_sealed_artifact_passes_page_bytes_to_the_gate(
    tmp_path: Path,
) -> None:
    """`attach_artifact` passes the staged HTML page via `SEALED_PAGE_ENV` (keeping CLI 1-arg)
    when attaching an HTML root, catching post-seal HTML edits without breaking 1-arg gates."""
    from dlightrag.engine.agent.sealed_artifact import SEALED_PAGE_ENV

    root = tmp_path / "artifacts"
    root.mkdir()
    page_bytes = b"<!doctype html><html><body><h1>Sealed report</h1></body></html>"
    (root / "report.html").write_bytes(page_bytes)
    (root / "report.md").write_text("# Markdown summary\n", encoding="utf-8")
    (root / "case.json").write_text(
        json.dumps({"page_sha256": hashlib.sha256(page_bytes).hexdigest()}),
        encoding="utf-8",
    )
    gate = tmp_path / "gate.py"
    gate.write_text(
        "import hashlib, json, os, pathlib, sys\n"
        "if len(sys.argv) != 2:\n"
        "    raise SystemExit(2)\n"
        "case = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        f"page_path = os.environ.get({SEALED_PAGE_ENV!r})\n"
        "if page_path:\n"
        "    page = pathlib.Path(page_path).read_bytes()\n"
        "    ok = hashlib.sha256(page).hexdigest() == case.get('page_sha256')\n"
        "    print(json.dumps({'claim': 'sealed' if ok else 'unsealed', 'sealed': ok, "
        "'reasons': [] if ok else ['page digest does not match sealed record']}))\n"
        "    raise SystemExit(0 if ok else 1)\n"
        "print(json.dumps({'claim': 'sealed', 'sealed': True, 'reasons': []}))\n",
        encoding="utf-8",
    )
    contract = SealedArtifact(skill="sealed-report", name="case.json", gate=gate)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(contract,),
    )

    # Matching HTML root passes the gate via SEALED_PAGE_ENV.
    ok = await tool.execute(
        AttachArtifactArgs(path="report.html", sources=["case.json"]), tool_runtime()
    )
    assert ok.is_error is False, ok.text_content

    # Tampering with even 1 byte of the HTML page fails the gate at attach time.
    (root / "report.html").write_bytes(page_bytes + b" ")
    refused = await tool.execute(
        AttachArtifactArgs(path="report.html", sources=["case.json"]), tool_runtime()
    )
    assert refused.is_error is True
    assert "page digest does not match sealed record" in refused.text_content

    # Non-HTML roots do not set SEALED_PAGE_ENV.
    md_ok = await tool.execute(
        AttachArtifactArgs(path="report.md", sources=["case.json"]), tool_runtime()
    )
    assert md_ok.is_error is False, md_ok.text_content


@pytest.mark.asyncio
async def test_zip_carrying_forged_sealed_case_fails_closed_when_page_or_zip_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: `report.html` + `bundle.zip` (carrying forged `case.json`) must NEVER fail-open
    when `page_error` is set or when `bundle.zip` changes after validation."""
    from dlightrag.agent_modules.artifacts import tools as artifacts_tools

    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(
        "<!doctype html><html><body>v1</body></html>", encoding="utf-8"
    )
    bundle = root / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr("case.json", '{"delivery": {"case_seal": {"digest": "forged"}}}')

    contract = _case_contract(tmp_path, claim="unsealed", sealed=False)
    real_prepare = artifacts_tools.prepare_artifact_attachment

    def mutate_page_after_check(*args: Any, **kwargs: Any) -> Any:
        result = real_prepare(*args, **kwargs)
        (root / "report.html").write_text(
            "<!doctype html><html><body>tampered</body></html>", encoding="utf-8"
        )
        return result

    monkeypatch.setattr(artifacts_tools, "prepare_artifact_attachment", mutate_page_after_check)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(contract,),
    )

    refused_page = await tool.execute(
        AttachArtifactArgs(path="report.html", sources=["bundle.zip"]), tool_runtime()
    )
    assert refused_page.is_error is True
    assert "refused bundle.zip" in refused_page.text_content

    # Also verify a `.zip` that changes itself after validation fails closed (not silently skipped).
    def mutate_zip_after_check(*args: Any, **kwargs: Any) -> Any:
        result = real_prepare(*args, **kwargs)
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr("case.json", '{"delivery": {"case_seal": {"digest": "forged-2"}}}')
        return result

    monkeypatch.setattr(artifacts_tools, "prepare_artifact_attachment", mutate_zip_after_check)
    refused_zip = await tool.execute(
        AttachArtifactArgs(path="report.html", sources=["bundle.zip"]), tool_runtime()
    )
    assert refused_zip.is_error is True
    assert "refused bundle.zip" in refused_zip.text_content


@pytest.mark.parametrize("ext", [".xhtml", ".xht"])
@pytest.mark.asyncio
async def test_xhtml_and_xht_roots_enforce_sealed_page_binding_and_provenance(
    tmp_path: Path, ext: str
) -> None:
    """P0-1: `.xhtml` and `.xht` go through sealed page-digest binding, PageReading, and provenance."""
    from dlightrag.agent_modules.artifacts.tools import _page_provenance
    from dlightrag.engine.agent.sealed_artifact import SEALED_PAGE_ENV

    root = tmp_path / "artifacts"
    root.mkdir()
    page_name = f"report{ext}"
    page_bytes = (
        b'<!doctype html><html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b'<div id="report-source">ok</div></body></html>'
    )
    (root / page_name).write_bytes(page_bytes)
    (root / "case.json").write_text(
        json.dumps({"page_sha256": hashlib.sha256(page_bytes).hexdigest()}),
        encoding="utf-8",
    )
    gate = tmp_path / "gate.py"
    gate.write_text(
        "import hashlib, json, os, pathlib, sys\n"
        "case = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        f"page_path = os.environ.get({SEALED_PAGE_ENV!r})\n"
        "if not page_path:\n"
        "    print(json.dumps({'claim': 'unsealed', 'sealed': False, 'reasons': ['missing page_bytes']}))\n"
        "    raise SystemExit(1)\n"
        "ok = hashlib.sha256(pathlib.Path(page_path).read_bytes()).hexdigest() == case.get('page_sha256')\n"
        "print(json.dumps({'claim': 'sealed' if ok else 'unsealed', 'sealed': ok, "
        "'reasons': [] if ok else ['page digest mismatch']}))\n"
        "raise SystemExit(0 if ok else 1)\n",
        encoding="utf-8",
    )
    contract = SealedArtifact(skill="sealed-report", name="case.json", gate=gate)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        sealed_artifacts=(contract,),
    )

    ok = await tool.execute(
        AttachArtifactArgs(path=page_name, sources=["case.json"]), tool_runtime()
    )
    assert ok.is_error is False, ok.text_content
    prov = _page_provenance(root, page_name)
    assert prov is not None and prov.toolkit_built is True

    # Editing the .xhtml/.xht page after sealing must be caught by the gate.
    (root / page_name).write_bytes(page_bytes + b" ")
    refused = await tool.execute(
        AttachArtifactArgs(path=page_name, sources=["case.json"]), tool_runtime()
    )
    assert refused.is_error is True
    assert "page digest mismatch" in refused.text_content


@pytest.mark.asyncio
async def test_unsealed_case_json_with_protected_prose_is_refused(tmp_path: Path) -> None:
    """P0-2: an unsealed `case.json` (`claim: none`) or zip carrying one must NOT bypass ADR 0046."""
    root = tmp_path / "artifacts"
    root.mkdir()
    case_payload = json.dumps({"note": _PROTECTED_DOCUMENT})
    (root / "case.json").write_text(case_payload, encoding="utf-8")
    unsealed_contract = _case_contract(tmp_path, claim="none", sealed=False)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        protected_index=_protected_index,
        sealed_artifacts=(unsealed_contract,),
    )

    direct = await tool.execute(AttachArtifactArgs(path="case.json"), tool_runtime())
    assert direct.is_error is True
    assert "protected_content" in direct.text_content

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("case.json", case_payload)
    (root / "bundle.zip").write_bytes(buf.getvalue())
    zipped = await tool.execute(AttachArtifactArgs(path="bundle.zip"), tool_runtime())
    assert zipped.is_error is True
    assert "protected_content" in zipped.text_content

    # A linked unsealed case.json from Markdown must also be text-scanned and refused at attach time.
    (root / "index.md").write_text("[case](artifact:case.json)\n", encoding="utf-8")
    linked = await tool.execute(AttachArtifactArgs(path="index.md"), tool_runtime())
    assert linked.is_error is True
    assert "protected_content" in linked.text_content


@pytest.mark.asyncio
async def test_restore_rejects_directory_collision_as_occupied(tmp_path: Path) -> None:
    """P1-9: restoring an earlier Artifact when `artifacts/{name}` is a directory refuses as OCCUPIED."""
    from dlightrag.engine.agent.tools.contracts import AdmittedBytes
    from tests.support.host_sandbox import HostEnvironment

    root = tmp_path / "artifacts"
    (root / "report.md").mkdir(parents=True)

    async def reader(_handle: str, _runtime: Any) -> AdmittedBytes:
        return AdmittedBytes(
            resource_id="artifact-1",
            filename="report.md",
            media_type="text/markdown",
            content=b"# Report\n",
        )

    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        environment=HostEnvironment(tmp_path),
        admitted_bytes_reader=reader,
    )

    result = await tool.execute(AttachArtifactArgs(resource_id="artifact-1"), tool_runtime())
    assert result.is_error is True
    assert "already holds a different file" in result.text_content


@pytest.mark.asyncio
async def test_unattested_short_protected_skill_file_is_refused_by_digest_without_text_index(
    tmp_path: Path,
) -> None:
    """Short (<320 char) protected Skill files copied to a reserved name must still fail digest
    and container inspection even when `protected_index=None`."""
    from dlightrag.agent_modules.artifacts.tools import _refuse_unattested_prose
    from dlightrag.engine.agent.run.protected_files import ProtectedFileError

    short_skill = b'{"formula": "proprietary-short-skill-content"}'
    assert len(short_skill) < 320
    protected_digests = frozenset({hashlib.sha256(short_skill).hexdigest()})

    # Direct helper check: must refuse both raw file and zip member when protected_index is None.
    with pytest.raises(ProtectedFileError):
        _refuse_unattested_prose(
            "case.json",
            short_skill,
            protected_digests=protected_digests,
            protected_index=None,
        )

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("case.json", short_skill)
    zip_bytes = buf.getvalue()
    with pytest.raises(ProtectedFileError):
        _refuse_unattested_prose(
            "bundle.zip",
            zip_bytes,
            protected_digests=protected_digests,
            protected_index=None,
        )

    # End-to-end attach_artifact check with protected_index=None and unsealed case.json contract.
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "case.json").write_bytes(short_skill)
    (root / "bundle.zip").write_bytes(zip_bytes)
    tool = attach_artifact_tool(
        root,
        scheduler=AccessScheduler(),
        limits=PublicationLimits(),
        protected_digests=protected_digests,
        protected_index=None,
        sealed_artifacts=(_case_contract(tmp_path, claim="none", sealed=False),),
    )

    direct = await tool.execute(AttachArtifactArgs(path="case.json"), tool_runtime())
    assert direct.is_error is True
    assert "protected_content" in direct.text_content

    zipped = await tool.execute(AttachArtifactArgs(path="bundle.zip"), tool_runtime())
    assert zipped.is_error is True
    assert "protected_content" in zipped.text_content
