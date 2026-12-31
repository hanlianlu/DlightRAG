# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model-facing attachment of completed Agent Workspace artifacts."""

from __future__ import annotations

import asyncio
import hashlib
import stat
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dlightrag.agent_modules.artifacts.publication import (
    ArtifactAttachment,
    ArtifactValidationError,
    artifact_link,
    is_html_path,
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
    parts_under_root,
    read_confined_file,
    stat_confined,
)
from dlightrag.engine.agent.environment.errors import AgentspaceQuotaExceeded, PathRejected
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.run.protected_files import (
    ProtectedFileError,
    inspect_container,
    refuse_digest,
    refuse_reproduction,
)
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
from dlightrag.engine.agent.tools.files import agentspace_integrity_refusal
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


def _written_path_fact(root: Path, target: Path, data: bytes) -> AgentspacePathFact:
    parts = parts_under_root(root, target)
    st = stat_confined(root, parts)
    mode = st.st_mode if st is not None and stat.S_ISREG(st.st_mode) else 0o100644
    return AgentspacePathFact(
        relative_path="/".join(parts),
        entry_type="file",
        size_bytes=len(data),
        mode=mode,
        content_digest=hashlib.sha256(data).hexdigest(),
    )


def _candidate_media_type(relative: str) -> str | None:
    suffix = PurePosixPath(relative).suffix.casefold()
    if suffix == ".zip":
        return "application/zip"
    if suffix == ".json":
        return "application/json"
    if is_html_path(relative):
        return "text/html"
    return None


def _refuse_unattested_prose(
    relative: str,
    data: bytes,
    *,
    protected_digests: Collection[str],
    protected_index: Callable[[], ProtectedTextIndex] | None,
) -> None:
    """Enforce ADR 0046 digest, reproduction, and container checks on an unattested candidate."""
    subject = f"Artifact {Path(relative).name}"
    if protected_digests:
        refuse_digest(subject, data, protected_digests)
    protected_text = protected_index() if protected_index is not None else None
    if protected_text is not None:
        refuse_reproduction(protected_text, subject, data, _candidate_media_type(relative))
    if protected_digests or protected_text:
        inspect_container(
            data,
            protected_digests,
            protected_text,
            protected_text_exempt_names=(),
        )


@dataclass(frozen=True, slots=True)
class _AttachContext:
    artifacts_root: Path
    scheduler: AccessScheduler
    limits: PublicationLimits
    environment: ExecutionEnvironment | None
    admitted_bytes_reader: AdmittedBytesReader[str] | None
    protected_digests: Collection[str]
    protected_index: Callable[[], ProtectedTextIndex] | None
    delivery_ledger: DeliveryLedger | None
    sealed_artifacts: Sequence[SealedArtifact]
    page_reading: PageReading | None

    def _refuse_sealed(self, verdict: SealedVerdict, effects: ToolEffects) -> ToolResult:
        """A sealed claim the gate did not attest: recorded for the label, refused to the model."""
        if self.delivery_ledger is not None:
            self.delivery_ledger.record_sealed_refusal(
                verdict.skill, verdict.artifact, verdict.reasons
            )
        return ToolResult.text(verdict.refusal(), is_error=True, effects=effects)

    async def _restore_sources(
        self,
        sources: tuple[DeclaredSource, ...],
        runtime: ToolRuntime,
        upserts: list[AgentspacePathFact],
    ) -> RestoredSources:
        """Bring back what the earlier product was built from, under artifacts/."""
        if self.environment is None or self.admitted_bytes_reader is None:
            return RestoredSources(unreadable=tuple(source.path for source in sources))
        artifacts_relative = self.artifacts_root.resolve().relative_to(
            self.environment.root.resolve()
        )
        restored: list[str] = []
        kept: list[str] = []
        unreadable: list[str] = []
        for source in sources:
            try:
                target = self.environment.resolve((artifacts_relative / source.path).as_posix())
            except PathRejected, ValueError:
                unreadable.append(source.path)
                continue
            async with self.scheduler.hold(PathAccess(path=str(target), kind="read")):
                try:
                    kind = self.environment.stat_kind(target)
                except PathRejected, OSError:
                    unreadable.append(source.path)
                    continue
            if kind == "file":
                kept.append(source.path)
                continue
            if kind != "missing":
                unreadable.append(source.path)
                continue
            admitted = await self.admitted_bytes_reader(source.resource_id, runtime)
            if isinstance(admitted, ToolResult):
                unreadable.append(source.path)
                continue
            if hashlib.sha256(admitted.content).hexdigest() in self.protected_digests:
                unreadable.append(source.path)
                continue
            async with self.scheduler.hold(PathAccess(path=str(target), kind="write")):
                if agentspace_integrity_refusal(self.environment) is not None:
                    unreadable.append(source.path)
                    continue
                try:
                    kind = self.environment.stat_kind(target)
                except PathRejected, OSError:
                    unreadable.append(source.path)
                    continue
                if kind == "file":
                    kept.append(source.path)
                    continue
                if kind != "missing":
                    unreadable.append(source.path)
                    continue
                try:
                    self.environment.write_bytes(target, admitted.content)
                except AgentspaceQuotaExceeded, PathRejected, OSError:
                    unreadable.append(source.path)
                    continue
                upserts.append(_written_path_fact(self.environment.root, target, admitted.content))
            restored.append(source.path)
        return RestoredSources(tuple(restored), tuple(kept), tuple(unreadable))

    async def _restore(
        self, handle: str, runtime: ToolRuntime
    ) -> tuple[str, ToolEffects, RestoredSources] | ToolResult:
        """Copy an earlier Artifact's bytes back to artifacts/, and the files built it."""
        if self.environment is None or self.admitted_bytes_reader is None:
            return ToolResult.text(NO_EARLIER, is_error=True)
        if not handle.startswith(PUBLISHED_ARTIFACT_HANDLE_PREFIX):
            return ToolResult.text(
                NOT_AN_ARTIFACT.format(prefix=PUBLISHED_ARTIFACT_HANDLE_PREFIX), is_error=True
            )
        if blocked := agentspace_integrity_refusal(self.environment):
            return blocked
        admitted = await self.admitted_bytes_reader(handle, runtime)
        if isinstance(admitted, ToolResult):
            return admitted
        if hashlib.sha256(admitted.content).hexdigest() in self.protected_digests:
            return ToolResult.text(
                "protected_content: That earlier Artifact is a Skill document, which is its "
                "author's to publish and not this Run's.",
                is_error=True,
            )
        name = PurePosixPath(admitted.filename or "").name
        if not name:
            return ToolResult.text(NO_FILENAME.format(handle=handle), is_error=True)
        try:
            relative = (
                self.artifacts_root.resolve().relative_to(self.environment.root.resolve()) / name
            )
            target = self.environment.resolve(relative.as_posix())
        except (PathRejected, ValueError) as exc:
            return ToolResult.text(str(exc), is_error=True)
        upserts: list[AgentspacePathFact] = []
        async with self.scheduler.hold(PathAccess(path=str(target), kind="write")):
            if blocked := agentspace_integrity_refusal(self.environment):
                return blocked
            try:
                kind = self.environment.stat_kind(target)
                if kind == "file":
                    if self.environment.read_bytes(target) != admitted.content:
                        return ToolResult.text(
                            OCCUPIED.format(name=name, handle=handle), is_error=True
                        )
                elif kind != "missing":
                    return ToolResult.text(OCCUPIED.format(name=name, handle=handle), is_error=True)
                else:
                    self.environment.write_bytes(target, admitted.content)
                    upserts.append(
                        _written_path_fact(self.environment.root, target, admitted.content)
                    )
            except (AgentspaceQuotaExceeded, PathRejected, OSError) as exc:
                return ToolResult.text(str(exc), is_error=True)
        declared = await self._restore_sources(admitted.sources, runtime, upserts)
        effects = ToolEffects(
            workspace_inventory=AgentspaceInventoryFacts(upserts=tuple(upserts))
            if upserts
            else None
        )
        return name, effects, declared

    async def _pre_attest_sealed(
        self, path: str, sources: tuple[str, ...]
    ) -> tuple[frozenset[str], dict[tuple[str, str, str | None], SealedVerdict | None]]:
        """Run sealed attestation BEFORE prose scanning so only attested-sealed bytes are exempt."""
        if not self.sealed_artifacts or self.protected_index is None:
            return frozenset(), {}
        names = {contract.name.casefold() for contract in self.sealed_artifacts}
        html_root = is_html_path(path)
        pre_candidates: list[tuple[str, str, bytes]] = []
        page_pre: bytes | None = None
        page_pre_digest: str | None = None
        async with self.scheduler.hold(AgentspaceAccess()):
            if html_root:
                try:
                    page_data, _st = read_confined_file(
                        self.artifacts_root,
                        parse_relative_parts(path),
                        max_bytes=self.limits.max_file_bytes,
                    )
                    if len(page_data) <= self.limits.max_file_bytes:
                        page_pre = page_data
                        page_pre_digest = hashlib.sha256(page_data).hexdigest()
                except OSError, PathRejected, ValueError:
                    page_pre = None
            seen_rel: set[str] = set()
            for raw in (path, *sources):
                try:
                    parts = parse_relative_parts(raw)
                except PathRejected, ValueError:
                    continue
                rel = "/".join(parts)
                if rel in seen_rel:
                    continue
                seen_rel.add(rel)
                p = PurePosixPath(rel)
                if p.name.casefold() not in names and p.suffix.lower() != ".zip":
                    continue
                try:
                    data, _st = read_confined_file(
                        self.artifacts_root,
                        parts,
                        max_bytes=self.limits.max_file_bytes,
                    )
                except OSError, PathRejected:
                    continue
                if len(data) <= self.limits.max_file_bytes:
                    pre_candidates.append((rel, hashlib.sha256(data).hexdigest(), data))
        exempt: set[str] = set()
        cached: dict[tuple[str, str, str | None], SealedVerdict | None] = {}
        for rel, digest, data in pre_candidates:
            verdict = await asyncio.to_thread(
                attest_bytes,
                data,
                rel,
                self.sealed_artifacts,
                size_limit=self.limits.max_file_bytes,
                page_bytes=page_pre if html_root else None,
            )
            cached[(rel, digest, page_pre_digest if html_root else None)] = verdict
            if verdict is not None and verdict.sealed:
                exempt.add(hashlib.sha256(verdict.payload).hexdigest())
        return frozenset(exempt), cached

    async def _stage_and_read_candidates(
        self,
        *,
        path: str,
        label: str,
        sources: tuple[str, ...],
        exempt_digests: frozenset[str],
        effects: ToolEffects,
    ) -> tuple[ArtifactAttachment, bytes | None, list[tuple[str, str, bytes]]] | ToolResult:
        read_by = {
            contract.skill: contract for contract in self.sealed_artifacts if contract.readers
        }
        async with self.scheduler.hold(AgentspaceAccess()):
            try:
                attachment = await run_artifact_check(
                    prepare_artifact_attachment,
                    self.artifacts_root,
                    path=path,
                    label=label,
                    sources=sources,
                    limits=self.limits,
                    protected_digests=self.protected_digests,
                    protected_index=self.protected_index,
                    protected_text_exempt_digests=exempt_digests,
                )
            except ArtifactValidationError as exc:
                return ToolResult.text(
                    f"{exc.kind}: {exc.description}", is_error=True, effects=effects
                )
            sealed_candidates: list[tuple[str, str, bytes]] = []
            unjudged: SealedVerdict | None = None
            html_root = attachment.presentation == "html"
            page: bytes | None = None
            page_error: str | None = None
            if html_root and (self.sealed_artifacts or (self.page_reading is not None and read_by)):
                try:
                    page, _st = read_confined_file(
                        self.artifacts_root, parse_relative_parts(attachment.relative_path)
                    )
                except OSError, PathRejected:
                    page_error = UNREADABLE
                else:
                    if hashlib.sha256(page).hexdigest() != attachment.content_digest:
                        page = None
                        page_error = CHANGED
            if self.sealed_artifacts:
                names = {contract.name.casefold() for contract in self.sealed_artifacts}
                for relative, digest in attachment.files.items():
                    suffix = PurePosixPath(relative).suffix.lower()
                    if PurePosixPath(relative).name.casefold() not in names and suffix != ".zip":
                        continue
                    try:
                        data, _st = read_confined_file(
                            self.artifacts_root, parse_relative_parts(relative)
                        )
                    except OSError, PathRejected:
                        unjudged = unjudged or attest_refused(
                            relative, self.sealed_artifacts, UNREADABLE
                        )
                        continue
                    if hashlib.sha256(data).hexdigest() != digest:
                        unjudged = unjudged or attest_refused(
                            relative, self.sealed_artifacts, CHANGED
                        )
                        continue
                    if html_root and page_error is not None:
                        unjudged = unjudged or attest_refused(
                            relative, self.sealed_artifacts, page_error, data=data
                        )
                        continue
                    sealed_candidates.append((relative, digest, data))
        if unjudged is not None:
            return self._refuse_sealed(unjudged, effects)
        return attachment, page, sealed_candidates

    async def _attest_candidates(
        self,
        candidates: list[tuple[str, str, bytes]],
        *,
        html_root: bool,
        page: bytes | None,
        cached: Mapping[tuple[str, str, str | None], SealedVerdict | None],
        effects: ToolEffects,
    ) -> tuple[dict[str, str], dict[str, bytes]] | ToolResult:
        page_digest = hashlib.sha256(page).hexdigest() if html_root and page is not None else None
        attested: dict[str, str] = {}
        judged: dict[str, bytes] = {}
        for relative, digest, data in candidates:
            cache_key = (relative, digest, page_digest)
            if cache_key in cached:
                verdict = cached[cache_key]
            else:
                verdict = await asyncio.to_thread(
                    attest_bytes,
                    data,
                    relative,
                    self.sealed_artifacts,
                    size_limit=self.limits.max_file_bytes,
                    page_bytes=page if html_root else None,
                )
            if verdict is None:
                # An ordinary unsealed file under a reserved name (or zip carrying one) was NOT
                # attested and must still pass ADR 0046 reproduction scanning.
                try:
                    await asyncio.to_thread(
                        _refuse_unattested_prose,
                        relative,
                        data,
                        protected_digests=self.protected_digests,
                        protected_index=self.protected_index,
                    )
                except ProtectedFileError as exc:
                    return ToolResult.text(
                        f"protected_content: {exc}", is_error=True, effects=effects
                    )
                continue
            if not verdict.sealed:
                return self._refuse_sealed(verdict, effects)
            attested[relative] = verdict.skill
            judged[relative] = verdict.payload
        return attested, judged

    async def execute(self, args: BaseModel, runtime: ToolRuntime) -> ToolResult:
        attachment_args = cast(AttachArtifactArgs, args)
        await runtime.emit_update(
            ToolResult.text("", subject=attachment_args.path or attachment_args.resource_id)
        )
        path, effects, restored = attachment_args.path, ToolEffects(), ""
        sources = tuple(attachment_args.sources)
        if attachment_args.resource_id is not None:
            outcome = await self._restore(attachment_args.resource_id, runtime)
            if isinstance(outcome, ToolResult):
                return outcome
            path, effects, back = outcome
            sources = (*back.restored, *back.kept)
            restored = f"restored {attachment_args.resource_id} to artifacts/{path}"
            if back.restored:
                restored += f", with {', '.join(back.restored)}"
            if back.kept:
                restored += f"; kept the workspace's own {', '.join(back.kept)}"
            if back.unreadable:
                restored += f"; could not read back {', '.join(back.unreadable)}"
            restored += "; "
        exempt_digests, pre_verdicts = await self._pre_attest_sealed(cast(str, path), sources)
        staged = await self._stage_and_read_candidates(
            path=cast(str, path),
            label=attachment_args.label or "",
            sources=sources,
            exempt_digests=exempt_digests,
            effects=effects,
        )
        if isinstance(staged, ToolResult):
            return staged
        attachment, page, sealed_candidates = staged
        html_root = attachment.presentation == "html"
        verdicts = await self._attest_candidates(
            sealed_candidates,
            html_root=html_root,
            page=page,
            cached=pre_verdicts,
            effects=effects,
        )
        if isinstance(verdicts, ToolResult):
            return verdicts
        attested, judged = verdicts
        read_note = ""
        read_by = {
            contract.skill: contract for contract in self.sealed_artifacts if contract.readers
        }
        owed = next((rel for rel, skill in attested.items() if skill in read_by), None)
        if self.page_reading is not None and html_root and owed is not None:
            if page is None:
                read_note = NO_READER
            else:
                reading = await self.page_reading.of(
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
            if skill and self.delivery_ledger is not None:
                self.delivery_ledger.record_sealed_attestation(skill, resource_id)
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
        if self.delivery_ledger is not None:
            self.delivery_ledger.record_attachment(attachment.relative_path)
            record = self.delivery_ledger.preview_text(
                page=_page_provenance(self.artifacts_root, attachment.relative_path),
                changed_files=_changed_skill_files(self.environment, self.delivery_ledger),
            )
            unattested = self.delivery_ledger.no_skill_delivery()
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
    context = _AttachContext(
        artifacts_root=artifacts_root,
        scheduler=scheduler,
        limits=limits,
        environment=environment,
        admitted_bytes_reader=admitted_bytes_reader,
        protected_digests=protected_digests,
        protected_index=protected_index,
        delivery_ledger=delivery_ledger,
        sealed_artifacts=sealed_artifacts,
        page_reading=page_reading,
    )
    return attach_artifact_declaration().bind(context.execute)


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
    if not is_html_path(relative_path):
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
