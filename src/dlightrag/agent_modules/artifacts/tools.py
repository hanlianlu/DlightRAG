# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model-facing attachment of completed Agent Workspace artifacts."""

import asyncio
import hashlib
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dlightrag.agent_modules.artifacts.publication import (
    ArtifactValidationError,
    artifact_link,
    prepare_artifact_attachment,
    run_artifact_check,
)
from dlightrag.agent_modules.artifacts.reading import NO_READER, PageReading
from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
    AgentspaceAccess,
    PathAccess,
)
from dlightrag.engine.agent.environment.confined_fs import (
    parse_relative_parts,
    read_confined_file,
)
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.run.published_artifacts import (
    PublicationLimits,
    artifact_read_call,
    artifact_resource_id,
)
from dlightrag.engine.agent.run.resources.models import PUBLISHED_ARTIFACT_HANDLE_PREFIX
from dlightrag.engine.agent.sealed_artifact import (
    CHANGED,
    UNREADABLE,
    SealedArtifact,
    SealedVerdict,
    attest_bytes,
    attest_refused,
)
from dlightrag.engine.agent.skill_delivery import ChangedFile, DeliveryLedger, PageProvenance
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_reads import (
    FACT_ATTACHED_DIGEST,
    FACT_ATTACHED_FILE,
    FACT_SEALED_SKILL,
)
from dlightrag.engine.agent.tools.contracts import (
    AdmittedBytesReader,
    AgentspaceInventoryFacts,
    AgentspacePathFact,
    AgentTool,
    ToolDeclaration,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    agentspace_integrity_refusal,
    replace_agentspace_file,
)
from dlightrag.engine.sources import DeclaredSource

NOT_AN_ARTIFACT = (
    "resource_id takes an earlier turn's Artifact handle ({prefix}…); attach a workspace "
    "file by path."
)
NO_EARLIER = "This Run cannot read earlier Artifacts; attach a workspace file by path."
NO_FILENAME = "{handle} has no filename to restore it under; materialize it, then attach by path."
OCCUPIED = (
    "artifacts/{name} already holds a different file. Attach that one by path, or move it and "
    "attach {handle} again."
)


class RestoredSources(NamedTuple):
    """What reopening a published product did with the files it was built from (ADR 0038)."""

    restored: tuple[str, ...] = ()
    """Brought back into artifacts/, and re-declared so the next publication carries them."""
    kept: tuple[str, ...] = ()
    """Already in the workspace, which is this Run's own copy and is left alone."""
    unreadable: tuple[str, ...] = ()
    """Retention no longer holds them; the product opens, and the short kit is reported."""


class AttachArtifactArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    path: str | None = Field(
        default=None,
        min_length=1,
        max_length=500,
        description="Path relative to the artifacts/ directory.",
    )
    resource_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="An earlier turn's Artifact handle (artifact-…), to publish that version "
        "again instead of a workspace file.",
    )
    label: str | None = Field(
        default=None,
        max_length=200,
        description="Optional user-facing label; defaults to the safe filename.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="The artifacts/ files this deliverable was built from: the script that "
        "generates it and the inputs it reads. They are published with it, are not deliverables "
        "of their own, and come back when a later turn reopens the published version. Name them "
        "for anything a program produced — a workbook, a Word file, a report — because those "
        "cannot link to what made them, and a later turn finds the files that made them only "
        "while the Session's working copy still holds them. How many fit is the publication "
        "budget's to say, not this field's.",
    )

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.path is None) == (self.resource_id is None):
            raise ValueError("attach_artifact takes exactly one of path or resource_id")
        if self.resource_id is not None and self.sources:
            raise ValueError("sources describe files a Run attaches by path")
        return self


def attach_artifact_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        name="attach_artifact",
        description="Attach one completed artifacts/ file as a root user deliverable, after its "
        "final write or edit, or an earlier turn's Artifact by resource_id, which is restored "
        "to artifacts/ under its filename. Files that an attached Markdown or HTML root links "
        "to are included automatically, so attach only the root. Name the files the deliverable "
        "was built from in sources: a product a program produced cannot link to its own script "
        "and inputs, and a later turn finds them only while the Session's working copy still "
        "holds them. Place the returned "
        "Artifact link where it helps in the Answer; the Host adds an attached root at the end "
        "if the Answer omits it. The Answer links only roots attached in this Run and the files "
        "they link, so an earlier turn's Artifact it links is attached again. Restoring an "
        "Artifact by resource_id also restores the sources it was published with, and says "
        "which it kept because the workspace already held one and which it could not read back.",
        input_model=AttachArtifactArgs,
        replay_policy="replayable",
        contract_version=2,
    )


def attach_artifact_tool(
    artifacts_root: Path,
    *,
    scheduler: AccessScheduler,
    limits: PublicationLimits,
    environment: ExecutionEnvironment | None = None,
    admitted_bytes_reader: AdmittedBytesReader[str] | None = None,
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
    delivery_ledger: DeliveryLedger | None = None,
    sealed_artifacts: Sequence[SealedArtifact] = (),
    page_reading: PageReading | None = None,
) -> AgentTool:
    """Build the optional parent publication-intent tool.

    An earlier turn's Artifact is published again rather than linked across Runs: the new row
    pins the same content-addressed Blob, so the copy costs no bytes and the Answer outlives
    the Run that first published it (ADR 0016).

    ``protected_digests`` withholds a Skill document's own bytes; ``protected_index`` withholds
    a text deliverable that reproduces the document's own words, and is asked for only when a
    file is actually validated (ADR 0046).

    ``delivery_ledger`` is the current attempt's record, if the Run composed one. When it has
    something the reader's record would report, the success text also carries that preview: the
    declared reads not yet covered, whether a command named a declared verifier, and whether an
    HTML page carries the toolkit's provenance (ADR 0057). The preview changes no file and never
    fails the attachment.

    ``sealed_artifacts`` are the built-in declarations that let one Artifact name claim sealed
    (ADR 0080). An Artifact under a declared name — directly, or as a member of the zip
    it is — is put to that Skill's gate on its bytes; its refusal withholds this one file and says
    what to do. A file under no declared name is an ordinary document, not a claim.

    ``page_reading`` has an HTML root delivered with an attested sealed artifact read by the readers
    the artifact's Skill declares, and what they found stops that attach, as does a number that moved
    between the two readings without having been named (ADR 0138).
    """

    async def restore_sources(
        sources: tuple[DeclaredSource, ...],
        runtime: ToolRuntime,
        upserts: list[AgentspacePathFact],
    ) -> RestoredSources:
        """Bring back what the earlier product was built from, under artifacts/.

        A path the workspace already holds is left alone: the Run that asked to reopen a
        product may have written its own copy of a source already, and that copy is its work.
        A source retention has dropped is skipped so the product still opens, and it is
        reported rather than counted, because a kit that came back short is not the kit that
        was published.
        """
        if environment is None or admitted_bytes_reader is None:
            return RestoredSources(unreadable=tuple(source.path for source in sources))
        artifacts_relative = artifacts_root.resolve().relative_to(environment.root.resolve())
        restored: list[str] = []
        kept: list[str] = []
        unreadable: list[str] = []
        for source in sources:
            try:
                target = environment.resolve((artifacts_relative / source.path).as_posix())
            except PathRejected, ValueError:
                unreadable.append(source.path)
                continue
            if environment.stat_kind(target) == "file":
                kept.append(source.path)
                continue
            admitted = await admitted_bytes_reader(source.resource_id, runtime)
            if isinstance(admitted, ToolResult):
                unreadable.append(source.path)
                continue
            if hashlib.sha256(admitted.content).hexdigest() in protected_digests:
                unreadable.append(source.path)
                continue
            inventory = await replace_agentspace_file(
                environment, scheduler, target, admitted.content
            )
            if isinstance(inventory, ToolResult):
                unreadable.append(source.path)
                continue
            upserts.extend(inventory.upserts)
            restored.append(source.path)
        return RestoredSources(tuple(restored), tuple(kept), tuple(unreadable))

    async def restore(
        handle: str, runtime: ToolRuntime
    ) -> tuple[str, ToolEffects, RestoredSources] | ToolResult:
        """Copy an earlier Artifact's bytes back to artifacts/, and the files built it."""
        if environment is None or admitted_bytes_reader is None:
            return ToolResult.text(NO_EARLIER, is_error=True)
        if not handle.startswith(PUBLISHED_ARTIFACT_HANDLE_PREFIX):
            return ToolResult.text(
                NOT_AN_ARTIFACT.format(prefix=PUBLISHED_ARTIFACT_HANDLE_PREFIX), is_error=True
            )
        if blocked := agentspace_integrity_refusal(environment):
            return blocked
        admitted = await admitted_bytes_reader(handle, runtime)
        if isinstance(admitted, ToolResult):
            return admitted
        if hashlib.sha256(admitted.content).hexdigest() in protected_digests:
            # Refused before the copy, so a refused attach does not leave the document in the
            # workspace it was refused from.
            return ToolResult.text(
                "protected_content: That earlier Artifact is a Skill document, which is its "
                "author's to publish and not this Run's.",
                is_error=True,
            )
        name = PurePosixPath(admitted.filename or "").name
        if not name:
            return ToolResult.text(NO_FILENAME.format(handle=handle), is_error=True)
        try:
            # The environment's root is the resolved workspace; compare like with like, or a
            # workspace reached through a symlink would refuse every restore.
            relative = artifacts_root.resolve().relative_to(environment.root.resolve()) / name
            target = environment.resolve(relative.as_posix())
        except (PathRejected, ValueError) as exc:
            return ToolResult.text(str(exc), is_error=True)
        async with scheduler.hold(PathAccess(path=str(target), kind="read")):
            present = environment.stat_kind(target) == "file"
            if present and environment.read_bytes(target) != admitted.content:
                return ToolResult.text(OCCUPIED.format(name=name, handle=handle), is_error=True)
        upserts: list[AgentspacePathFact] = []
        if not present:
            inventory = await replace_agentspace_file(
                environment, scheduler, target, admitted.content
            )
            if isinstance(inventory, ToolResult):
                return inventory
            upserts.extend(inventory.upserts)
        declared = await restore_sources(admitted.sources, runtime, upserts)
        effects = ToolEffects(
            workspace_inventory=AgentspaceInventoryFacts(upserts=tuple(upserts))
            if upserts
            else None
        )
        return name, effects, declared

    async def execute(args: BaseModel, runtime: ToolRuntime) -> ToolResult:
        attachment_args = cast(AttachArtifactArgs, args)
        await runtime.emit_update(
            ToolResult.text("", subject=attachment_args.path or attachment_args.resource_id)
        )
        path, effects, restored = attachment_args.path, ToolEffects(), ""

        def refuse(verdict: SealedVerdict) -> ToolResult:
            """A sealed claim the gate did not attest: recorded for the label, refused to the model."""
            if delivery_ledger is not None:
                delivery_ledger.record_sealed_refusal(
                    verdict.skill, verdict.artifact, verdict.reasons
                )
            return ToolResult.text(verdict.refusal(), is_error=True, effects=effects)

        sources = tuple(attachment_args.sources)
        if attachment_args.resource_id is not None:
            outcome = await restore(attachment_args.resource_id, runtime)
            if isinstance(outcome, ToolResult):
                return outcome
            path, effects, back = outcome
            # What came back is re-declared, so the next turn publishes the same kit again; a
            # source left in place is the workspace's own copy, and one that could not be read
            # back is named rather than counted, because a short kit is not the kit that shipped.
            sources = (*back.restored, *back.kept)
            restored = f"restored {attachment_args.resource_id} to artifacts/{path}"
            if back.restored:
                restored += f", with {', '.join(back.restored)}"
            if back.kept:
                restored += f"; kept the workspace's own {', '.join(back.kept)}"
            if back.unreadable:
                restored += f"; could not read back {', '.join(back.unreadable)}"
            restored += "; "
        async with scheduler.hold(AgentspaceAccess()):
            try:
                # A built-in Skill's declared sealed artifact is machine data: the exact-byte
                # digest gate still protects it, but the engine/verifier prose it carries is not a
                # reader-facing copy of the Skill document. Every other file is text-scanned.
                machine_names = frozenset(contract.name.casefold() for contract in sealed_artifacts)
                # The check scans the Agent Workspace and decodes the file.
                attachment = await run_artifact_check(
                    prepare_artifact_attachment,
                    artifacts_root,
                    path=cast(str, path),
                    label=attachment_args.label or "",
                    sources=sources,
                    limits=limits,
                    protected_digests=protected_digests,
                    protected_index=protected_index,
                    protected_text_exempt_names=machine_names,
                )
            except ArtifactValidationError as exc:
                return ToolResult.text(
                    f"{exc.kind}: {exc.description}",
                    is_error=True,
                    effects=effects,
                )
            sealed_candidates: list[tuple[str, bytes]] = []
            unjudged = None
            read_by = {
                contract.skill: contract for contract in sealed_artifacts if contract.readers
            }
            html_root = PurePosixPath(attachment.relative_path).suffix.lower() in {".html", ".htm"}
            page: bytes | None = None
            page_error: str | None = None
            if html_root and (sealed_artifacts or (page_reading is not None and read_by)):
                try:
                    page, _st = read_confined_file(
                        artifacts_root, parse_relative_parts(attachment.relative_path)
                    )
                except OSError, PathRejected:
                    page_error = UNREADABLE
                else:
                    if hashlib.sha256(page).hexdigest() != attachment.content_digest:
                        page = None
                        page_error = CHANGED
            if sealed_artifacts:
                # Inside the same hold: the gate must judge the bytes the check accepted, not a
                # later read a parallel tool could have changed. A read that fails after the check
                # already read the file is a host fault; under a reserved name (or a zip that may
                # carry one) it is a refusal, not a way around the gate.
                names = {contract.name.casefold() for contract in sealed_artifacts}
                for relative, digest in attachment.files.items():
                    suffix = PurePosixPath(relative).suffix.lower()
                    if PurePosixPath(relative).name.casefold() not in names and suffix != ".zip":
                        continue
                    try:
                        data, _st = read_confined_file(
                            artifacts_root, parse_relative_parts(relative)
                        )
                    except OSError, PathRejected:
                        unjudged = unjudged or attest_refused(
                            relative, sealed_artifacts, UNREADABLE
                        )
                        continue
                    if hashlib.sha256(data).hexdigest() != digest:
                        unjudged = unjudged or attest_refused(relative, sealed_artifacts, CHANGED)
                        continue
                    if html_root and page_error is not None:
                        unjudged = unjudged or attest_refused(
                            relative, sealed_artifacts, page_error, data=data
                        )
                        continue
                    sealed_candidates.append((relative, data))
        if unjudged is not None:
            return refuse(unjudged)
        refused = None
        attested: dict[str, str] = {}
        judged: dict[str, bytes] = {}
        for relative, data in sealed_candidates:
            # The gate is a small read-only Skill script over a temporary copy of the bytes; it
            # answers for the bytes, so a later turn re-attaching an already sealed Artifact gets
            # the same answer. The whole publication closure is gated, not only the root.
            verdict = await asyncio.to_thread(
                attest_bytes,
                data,
                relative,
                sealed_artifacts,
                size_limit=limits.max_file_bytes,
                page_bytes=page if html_root else None,
            )
            if verdict is None:
                continue
            if not verdict.sealed:
                refused = verdict
                break
            attested[relative] = verdict.skill
            judged[relative] = verdict.payload
        if refused is not None:
            return refuse(refused)
        read_note = ""
        owed = next((path for path, skill in attested.items() if skill in read_by), None)
        if page_reading is not None and html_root and owed is not None:
            if page is None:
                read_note = NO_READER
            else:
                reading = await page_reading.of(
                    page,
                    contract=read_by[attested[owed]],
                    artifact=judged[owed],
                    sealed_digest=attachment.files[owed],
                    call=runtime.intent_id.value,
                )
                effects = _with_written(effects, reading.written)
                if reading.refusal:
                    return _review_return(reading.refusal, effects)
                read_note = reading.note
        for relative, digest in attachment.files.items():
            resource_id, skill = artifact_resource_id(relative), attested.get(relative)
            # Only a live update reaches the durable ``tool_progress`` event, and that event is the
            # record settlement holds the published bytes to and a resumed attempt's ledger reads
            # the gate's conclusion back from. A file it fails to record does not publish, the root
            # excepted, whose row carries its digest too.
            await runtime.emit_update(
                ToolResult.text(
                    "",
                    details={
                        FACT_ATTACHED_FILE: resource_id,
                        FACT_ATTACHED_DIGEST: digest,
                        **({FACT_SEALED_SKILL: skill} if skill else {}),
                    },
                )
            )
            if skill and delivery_ledger is not None:
                # A gate attestation is stronger evidence than this attempt's own load history, so
                # the reader's label can follow the fact instead of an older attempt's missing read.
                delivery_ledger.record_sealed_attestation(skill, resource_id)
        link = artifact_link(attachment)
        resource_id = artifact_resource_id(attachment.relative_path)
        read_call = artifact_read_call(attachment.relative_path)
        built_from = (
            f" It ships with the {len(attachment.sources)} file(s) it was built from — "
            f"{', '.join(attachment.sources)} — so a later turn that reopens it gets them back "
            "and can run them again."
            if attachment.sources
            else ""
        )
        record = ""
        if delivery_ledger is not None:
            delivery_ledger.record_attachment(attachment.relative_path)
            record = delivery_ledger.preview_text(
                page=_page_provenance(artifacts_root, attachment.relative_path),
                changed_files=_changed_skill_files(environment, delivery_ledger),
            )
            # A delivery no Skill stands behind still has a reader record. Say it while the Run can
            # correct it, instead of leaving the attachment accepted and the reader met by an
            # unattested record after the Run settles.
            unattested = delivery_ledger.no_skill_delivery()
            if unattested:
                record = f"{record}\n\n{' '.join(unattested)}"
        return ToolResult.text(
            f"{restored}attached {attachment.relative_path} ({attachment.size_bytes} bytes); "
            f"place it with {link}; a later turn continues from this published version "
            f"with {read_call}.{built_from}{read_note}{record}",
            details={
                "artifact_attachment": {
                    "relative_path": attachment.relative_path,
                    "label": attachment.label,
                    "content_digest": attachment.content_digest,
                    "size_bytes": attachment.size_bytes,
                    "presentation": attachment.presentation,
                    "resource_id": resource_id,
                    "sources": list(attachment.sources),
                }
            },
            effects=effects,
        )

    return attach_artifact_declaration().bind(execute)


def _review_return(message: str, effects: ToolEffects) -> ToolResult:
    """Return a structured reader rejection so trace views classify it as ``review``, not failure."""
    return ToolResult.text(message, is_error=True, effects=effects, facts={"review_returned": True})


def _with_written(effects: ToolEffects, written: tuple[AgentspacePathFact, ...]) -> ToolEffects:
    """``effects`` with the workspace files ``written`` beside what they already hold."""
    if not written:
        return effects
    inventory = effects.workspace_inventory or AgentspaceInventoryFacts()
    return replace(
        effects, workspace_inventory=replace(inventory, upserts=(*inventory.upserts, *written))
    )


def _changed_skill_files(
    environment: ExecutionEnvironment | None, ledger: DeliveryLedger
) -> tuple[ChangedFile, ...]:
    """The files of the Skills this attempt activated whose workspace copy is not what the Skill holds.

    Compared with what each activation recorded, the digest of its SKILL.md and of each required
    document: a command that edited one leaves a copy no reading of counts as the Skill's own text. A
    file the workspace does not hold (a document in a kit not yet laid down) is not a changed one. This
    is a note on the attach and nothing is refused.
    """
    if environment is None:
        return ()
    changed: list[ChangedFile] = []
    for activation in ledger.activations():
        expected = {"SKILL.md": activation.skill_md, **dict(activation.required)}
        for path, digest in expected.items():
            try:
                found = environment.read_bytes(
                    environment.resolve(f"skills/{activation.skill}/{path}")
                )
            except OSError, PathRejected:
                continue
            if hashlib.sha256(found).hexdigest() != digest:
                changed.append(ChangedFile(activation.skill, path))
    return tuple(changed)


def _page_provenance(artifacts_root: Path, relative_path: str) -> PageProvenance | None:
    """Whether a delivered HTML page carries the toolkit's provenance, read from its bytes.

    ``report-source`` is the block html-report writes into every document it builds (ADR 0038). An unreadable file is no finding: the report is already validated by the time this
    runs, and a preview that failed an attachment would be the gate this one is not.
    """
    if not relative_path.lower().endswith((".html", ".htm")):
        return None
    try:
        data, _st = read_confined_file(artifacts_root, parse_relative_parts(relative_path))
    except OSError, PathRejected:
        return None
    return PageProvenance(
        file=relative_path,
        toolkit_built=b'id="report-source"' in data,
    )


__all__ = ["AttachArtifactArgs", "attach_artifact_tool"]
