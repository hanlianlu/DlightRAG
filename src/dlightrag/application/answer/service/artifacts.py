# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Published Artifacts and the resources of one owned Answer."""

from collections.abc import AsyncIterator, Mapping
from typing import Any

from dlightrag.application.answer.service.contracts import (
    INPUT_REFERENCE_KINDS,
    AnswerRunRepository,
    RunResourceDescriptor,
    SizedRunBlobReader,
)
from dlightrag.application.answer.service.lookup import get_answer_run, list_answer_artifacts
from dlightrag.application.answer.views.artifacts import published_artifact_descriptor
from dlightrag.engine.network_admission import public_http_url_identity
from dlightrag.engine.runtime.records import RunArtifactReference, RunFetchedResource


def _resource_source_urls(resource: RunFetchedResource) -> tuple[str, ...]:
    """Every spelling of the external URL one stored resource answers for."""
    recorded: list[str] = []
    if resource.source_locator:
        recorded.append(resource.source_locator.decode("utf-8", "replace"))
    aliases = resource.capabilities.get("resource_aliases")
    if isinstance(aliases, list):
        recorded.extend(str(alias) for alias in aliases if alias)
    return tuple(url for url in recorded if url)


class AnswerArtifacts:
    """Read back what one owned Answer holds: its Published Artifacts and the resources of its Run."""

    def __init__(self, *, store: AnswerRunRepository, blob_store: SizedRunBlobReader) -> None:
        self._store = store
        self._blob_store = blob_store

    async def list(self, *, owner_id: str, run_id: str) -> tuple[RunArtifactReference, ...] | None:
        """List artifacts for one owned Answer; every other id is unknown."""
        return await list_answer_artifacts(self._store, owner_id=owner_id, run_id=run_id)

    async def published(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> Mapping[str, Any] | None:
        """Return one owned Answer's available Published Artifact descriptor.

        Input uploads and fetched resources share the resource id space, so the
        artifact readers below serve an id only while this names it.
        """
        record = await get_answer_run(self._store, owner_id=owner_id, run_id=run_id)
        if record is None:
            return None
        return published_artifact_descriptor(record.result, resource_id)

    async def read(
        self,
        *,
        owner_id: str,
        run_id: str,
        resource_id: str,
        offset: int = 0,
        length: int | None = None,
    ) -> bytes | None:
        """Read a bounded Published Artifact; every other id returns ``None``."""
        stream = await self.open(
            owner_id=owner_id,
            run_id=run_id,
            resource_id=resource_id,
            offset=offset,
            length=length,
        )
        if stream is None:
            return None
        pieces = [piece async for piece in stream]
        return b"".join(pieces)

    async def open(
        self,
        *,
        owner_id: str,
        run_id: str,
        resource_id: str,
        offset: int = 0,
        length: int | None = None,
    ) -> AsyncIterator[bytes] | None:
        """Open one Published Artifact through the shared run-resource reader.

        An input upload or fetched resource id is unknown here, as is an artifact
        not (or no longer) available, whichever transport asks.
        """
        if await self.published(owner_id=owner_id, run_id=run_id, resource_id=resource_id) is None:
            return None
        return await self.open_resource(
            owner_id=owner_id,
            run_id=run_id,
            resource_id=resource_id,
            offset=offset,
            length=length,
        )

    async def size(self, *, owner_id: str, run_id: str, resource_id: str) -> int | None:
        """Return one Published Artifact's size; every other id returns ``None``."""
        if await self.published(owner_id=owner_id, run_id=run_id, resource_id=resource_id) is None:
            return None
        return await self.resource_size(owner_id=owner_id, run_id=run_id, resource_id=resource_id)

    async def resource(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> RunResourceDescriptor | None:
        """Resolve one run-scoped resource id for this owner.

        Ids are unique per owner and run, so the same lookup serves an accepted
        input upload, a publication, and a resource a worker fetched, rendered, or
        adopted. An id another owner or another run registered resolves to ``None``
        rather than leaking its existence.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        return await self._resolve_resource(
            owner_id=owner_id, run_id=run_id, resource_id=resource_id
        )

    async def open_resource(
        self,
        *,
        owner_id: str,
        run_id: str,
        resource_id: str,
        offset: int = 0,
        length: int | None = None,
    ) -> AsyncIterator[bytes] | None:
        """Open one resolved run resource; an unknown id returns ``None``.

        Callers that serve large bytes stream these chunks; no complete-blob
        materialization happens on this path.
        """
        descriptor = await self.resource(owner_id=owner_id, run_id=run_id, resource_id=resource_id)
        if descriptor is None:
            return None
        return self._blob_store.stream(
            owner_id=owner_id,
            digest=descriptor.digest,
            offset=max(0, offset),
            length=length,
        )

    async def resource_size(self, *, owner_id: str, run_id: str, resource_id: str) -> int | None:
        """Return one resolved run resource's size; an unknown id returns ``None``."""
        descriptor = await self.resource(owner_id=owner_id, run_id=run_id, resource_id=resource_id)
        if descriptor is None:
            return None
        return await self._blob_store.size(owner_id=owner_id, digest=descriptor.digest)

    async def latest_attachment(
        self, *, owner_id: str, run_id: str, safe_name: str
    ) -> tuple[RunResourceDescriptor, bytes] | None:
        """Read the newest attachment a Run stored under ``safe_name``, whole.

        A tool attachment is durable Run state like any other resource: this names the most
        recent one by the name the tool gave it, which is what a reader shows when there is
        nothing newer left to show. An unknown Run, or one that stored none, answers None.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return None
        row = await self._store.latest_run_attachment(
            owner_id=owner_id, run_id=run_id, safe_name=safe_name
        )
        if row is None:
            return None
        return (
            RunResourceDescriptor(
                resource_id=row.resource_id,
                registry="resource",
                reference_kind=None,
                ordinal=row.ordinal,
                filename=row.filename,
                mime_type=row.mime_type,
                digest=row.digest,
            ),
            await self._read_digest(owner_id=owner_id, digest=row.digest),
        )

    async def external_source_map(self, *, owner_id: str, run_id: str) -> dict[str, str]:
        """Map each external URL this run holds bytes for to its resource id.

        One surface decides what a same-origin reader may offer: the row that
        recorded the bytes. Matching normalizes both sides the way admission did,
        so a URL the answer text spells slightly differently still resolves to the
        copy this run fetched; a URL with no stored bytes is simply absent.
        """
        if await get_answer_run(self._store, owner_id=owner_id, run_id=run_id) is None:
            return {}
        sources: dict[str, str] = {}
        for resource in await self._store.list_fetched_resources(owner_id=owner_id, run_id=run_id):
            for candidate in _resource_source_urls(resource):
                identity = public_http_url_identity(candidate)
                if identity is not None:
                    sources.setdefault(identity, resource.resource_id)
        return sources

    async def read_resource(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> tuple[RunResourceDescriptor, bytes] | None:
        """Read one bounded run resource whole; an unknown id returns ``None``."""
        descriptor = await self.resource(owner_id=owner_id, run_id=run_id, resource_id=resource_id)
        if descriptor is None:
            return None
        return descriptor, await self._read_digest(owner_id=owner_id, digest=descriptor.digest)

    async def _read_digest(self, *, owner_id: str, digest: str) -> bytes:
        return b"".join(
            [piece async for piece in self._blob_store.stream(owner_id=owner_id, digest=digest)]
        )

    async def _resolve_resource(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> RunResourceDescriptor | None:
        """Resolve an id across both registries, input before run state.

        A current-turn upload wins over a carried-forward one sharing its ordinal,
        which is the precedence the acceptance path already applies; a registered
        row is reached only when no accepted artifact claims the id, and every
        kind of row counts including an adopted entry attachment.
        """
        if not resource_id:
            return None
        references = await self.list(owner_id=owner_id, run_id=run_id)
        if references:
            ordered = sorted(
                (item for item in references if item.resource_id == resource_id),
                key=lambda item: (
                    INPUT_REFERENCE_KINDS.index(item.reference_kind)
                    if item.reference_kind in INPUT_REFERENCE_KINDS
                    else len(INPUT_REFERENCE_KINDS)
                ),
            )
            if ordered:
                match = ordered[0]
                return RunResourceDescriptor(
                    resource_id=match.resource_id,
                    registry="artifact",
                    reference_kind=match.reference_kind,
                    ordinal=match.ordinal,
                    filename=match.filename,
                    mime_type=match.mime_type,
                    digest=match.digest,
                )
        resource = await self._store.read_run_resource_row(
            owner_id=owner_id, run_id=run_id, resource_id=resource_id
        )
        if resource is None:
            return None
        return RunResourceDescriptor(
            resource_id=resource.resource_id,
            registry="resource",
            reference_kind=None,
            ordinal=resource.ordinal,
            filename=resource.filename,
            mime_type=resource.mime_type,
            digest=resource.digest,
        )
