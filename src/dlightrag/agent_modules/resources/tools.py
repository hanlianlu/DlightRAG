# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Text, pixel, and byte callbacks for the Resources Module's read, view, and materialize tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from functools import partial
from typing import Literal, cast

import httpx

from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserError,
)
from dlightrag.engine.agent.run.resources.formatting import (
    format_resource_find,
    format_resource_read,
    resource_read_continuation,
)
from dlightrag.engine.agent.run.resources.lineage import (
    LineageAdoptionConflict,
    LineageResourceLoader,
    LineageSnapshotError,
    adopt_lineage_resource,
)
from dlightrag.engine.agent.run.resources.models import (
    RenderedReadTargetError,
    ResourceAdmissionError,
    ResourceConversionRefusedError,
    ResourceCursorError,
    ResourceNotConvertedError,
    ResourceNotFoundError,
    ResourceOffsetError,
    ResourceRegistryError,
)
from dlightrag.engine.agent.run.resources.registry import ResourceEffectOwner, ResourceRegistry
from dlightrag.engine.agent.run.resources.visual import (
    ResourceViewError,
    pdf_page_count,
    render_pdf_page,
)
from dlightrag.engine.agent.tool_content import (
    ToolResourceAttachmentPart,
    ToolTextPart,
    VisualSource,
)
from dlightrag.engine.agent.tools.contracts import (
    AdmittedBytes,
    AdmittedBytesReader,
    EvidenceSourceFact,
    ResourceAttachmentBytes,
    ResourceCopy,
    SourceReachFact,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import ImagePreparer, ResourceReadRequest, ViewArgs
from dlightrag.engine.documents.converters import conversion_format
from dlightrag.engine.evidence.citations.media import held_image_placement
from dlightrag.engine.public_http import PublicHttpPresentation

logger = logging.getLogger(__name__)


def _run_scoped_handle_refusal(exc: ResourceNotFoundError) -> str:
    """Name the one rule an unusable handle breaks, and the way forward.

    Adoption covers a handle this Session's lineage admits; everything else is a
    caller mistake, and reporting it that way keeps the model from retrying, which
    an unknown internal failure would invite.
    """
    return (
        f"{exc}. This run neither holds that handle nor can adopt it from an earlier "
        "turn of this conversation, so it cannot be read, viewed, or copied here. "
        "For an unopened web search result from an earlier turn, pass its url directly "
        "(without resource_id). Re-attach the document, or work from the images already "
        "replayed in this context."
    )


def _settled(
    registry: ResourceRegistry, resource_id: str, *, rendered: bool
) -> tuple[ResourceAttachmentBytes, ...]:
    """What settles with a read of a Resource: its conversion view, and its rendering when the
    read returned that, so recovery restores both."""
    return (
        *registry.conversion_effects(resource_id),
        *(registry.rendered_effects(resource_id) if rendered else ()),
    )


def _stale_cursor_refusal(exc: ResourceCursorError) -> str:
    """Cursors are this Run's own view state, never a durable handle."""
    return (
        f"{exc}. A cursor continues this Run's own view of a Resource; call read_resource or "
        "view on the resource again for a current continuation."
    )


def _unconverted_refusal(filename: str, media_type: str | None) -> str:
    """Reading an earlier document whose view this Session never built.

    Converting it now would select a parser and produce a view the earlier Run never
    recorded, so the model is told what is true instead: a PDF's pages are adoptable
    as pixels, and no format's text is.
    """
    pages = conversion_format(filename, media_type) == "pdf"
    return (
        f"The earlier Run never extracted text from {filename}, and this Run does not "
        "build a text view the earlier Run never had. "
        + ("View its pages for pixels, or re-read" if pages else "Re-read")
        + " it from its URL or a fresh attachment."
    )


async def _adopt_earlier_then_retry[T](
    retry: Callable[[], Awaitable[T]],
    *,
    resource_id: str | None,
    lineage: LineageResourceLoader | None,
    registry: ResourceRegistry,
    refusal: str,
    runtime: ToolRuntime,
    needs_text: bool = False,
) -> T | ToolResult:
    """Give one earlier Run's handle the chance to become this Run's Resource.

    The loader owns the lineage rule, so a handle it will not admit keeps the ordinary
    refusal. The adoption is recorded under this Run's fence before the handle
    resolves, so it holds whatever the retried call does next, and that call's own
    result carries nothing on its behalf. It spends this Run's attachment allowance,
    so it waits for the calls before it in the batch. What the retried call returns
    comes back as it is, and every refusal is a ToolResult.

    A read of a *convertible* resource requires a stored view, the earlier Run's or one
    this Run already holds for the same bytes, because converting it here would record
    a parse history that Run never had. A resource with no conversion route — a
    published Markdown report, a fetched text page — is read by decoding the adopted
    bytes, so demanding a view for it would refuse the very read the handle teaches.
    """
    if lineage is None or not resource_id:
        return ToolResult.text(refusal, is_error=True)
    loaded = await lineage.load(resource_id)
    if loaded is None:
        return ToolResult.text(refusal, is_error=True)
    await runtime.in_source_order()
    try:
        adopted = await adopt_lineage_resource(
            registry,
            loaded,
            record=partial(lineage.record, owner=_effect_owner(runtime)),
            needs_text=needs_text,
        )
    except LineageSnapshotError as exc:
        return ToolResult.text(f"{exc}; the document was not converted again.", is_error=True)
    except ResourceNotConvertedError as exc:
        return ToolResult.text(_unconverted_refusal(exc.filename, exc.media_type), is_error=True)
    except (ResourceAdmissionError, LineageAdoptionConflict) as exc:
        # Adoption spends this Run's own attachment allowance, so a spent allowance
        # refuses the earlier document the way it refuses one more attachment; the
        # store refuses a second view of a Resource the same way.
        return ToolResult.text(
            f"{exc}; the earlier document was not adopted into this run.", is_error=True
        )
    logger.info(
        "Adopted an earlier Run Resource",
        extra={
            "resource_id": adopted,
            "origin_resource_id": loaded.resource_id,
            "origin_run_id": loaded.origin_run_id,
            "resource_filename": loaded.filename,
            "source_url": loaded.source_url,
            "reused_conversion_view": registry.has_conversion_snapshot(adopted),
        },
    )
    try:
        return await retry()
    except ResourceNotFoundError as exc:
        # The handle is held now, so what the retried call did not find is inside
        # it, such as an embedded-image handle.
        return ToolResult.text(
            f"{exc}. Read the resource again for the handles it holds.", is_error=True
        )
    except ResourceNotConvertedError as exc:
        return ToolResult.text(_unconverted_refusal(exc.filename, exc.media_type), is_error=True)
    except ResourceCursorError as exc:
        return ToolResult.text(_stale_cursor_refusal(exc), is_error=True)
    except ResourceRegistryError as exc:
        return ToolResult.text(str(exc), is_error=True)


async def _call_adopting_earlier[T](
    call: Callable[[], Awaitable[T]],
    *,
    resource_id: str | None,
    lineage: LineageResourceLoader | None,
    registry: ResourceRegistry,
    runtime: ToolRuntime,
    needs_text: bool = False,
) -> T | ToolResult:
    """Make one call on a handle, adopting it from an earlier turn when this Run does not hold it.

    ``read``, ``view``, and ``materialize`` treat an unknown handle alike, so a handle nothing
    admits gets one refusal whichever of them asks. They differ only in ``needs_text``: a read
    needs a stored conversion view, while a view or a copy needs only the bytes.
    """
    try:
        return await call()
    except ResourceNotFoundError as exc:
        return await _adopt_earlier_then_retry(
            call,
            resource_id=resource_id,
            lineage=lineage,
            registry=registry,
            refusal=_run_scoped_handle_refusal(exc),
            runtime=runtime,
            needs_text=needs_text,
        )


def _has_safety_refused_snapshot(registry: ResourceRegistry, resource_id: str) -> bool:
    """Whether ``resource_id`` already carries a durable ``safety_refused`` conversion snapshot."""
    for effect in registry.conversion_effects(resource_id):
        if effect.resource_kind != "conversion_snapshot":
            continue
        try:
            payload = json.loads(effect.content.decode("utf-8"))
        except UnicodeDecodeError, ValueError:
            continue
        if isinstance(payload, dict) and (
            cast(dict[str, object], payload).get("extraction_status") == "safety_refused"
        ):
            return True
    return False


def make_resource_reader(
    registry: ResourceRegistry,
    max_window_tokens: int,
    *,
    lineage: LineageResourceLoader | None = None,
):
    async def read_registered(request: ResourceReadRequest, runtime: ToolRuntime) -> ToolResult:
        resource_id = request.resource_id
        if resource_id is None:
            resource_id = registry.register_agent_url(
                request.url or "",
                presentation=PublicHttpPresentation(
                    user_agent=request.user_agent,
                    accept=request.accept,
                    accept_language=request.accept_language,
                ),
            )
        elif registry.loads_on_read(resource_id):
            await runtime.in_source_order()
        try:
            if request.find is not None:
                found = await registry.find(
                    resource_id,
                    request.find,
                    max_window_tokens=max_window_tokens,
                    offset=request.offset,
                    limit=request.limit,
                    rendered=request.rendered,
                    effect_owner=_effect_owner(runtime),
                )
                # A search only locates, so it admits no evidence: a line is cited by reading it.
                return ToolResult.text(
                    format_resource_find(found),
                    effects=ToolEffects(
                        attached_resources=_settled(registry, resource_id, rendered=found.rendered)
                    ),
                )
            result = await registry.read(
                resource_id,
                max_window_tokens=max_window_tokens,
                offset=request.offset,
                limit=request.limit,
                cursor=request.cursor,
                rendered=request.rendered,
                effect_owner=_effect_owner(runtime),
            )
        except ResourceAdmissionError as exc:
            if _has_safety_refused_snapshot(registry, resource_id):
                return ToolResult.text(
                    "extraction_status=safety_refused; no evidence admitted. Do not retry another parser or renderer around the restriction.",
                    is_error=True,
                    effects=ToolEffects(
                        attached_resources=_settled(registry, resource_id, rendered=True)
                    ),
                )
            return ToolResult.text(
                f"{exc}; no evidence admitted.",
                is_error=True,
                effects=ToolEffects(
                    attached_resources=_settled(registry, resource_id, rendered=request.rendered)
                ),
            )
        except ResourceConversionRefusedError, MemoryError:
            return ToolResult.text(
                "extraction_status=safety_refused; no evidence admitted. Do not retry another parser or renderer around the restriction.",
                is_error=True,
                effects=ToolEffects(
                    attached_resources=_settled(registry, resource_id, rendered=True)
                ),
            )
        except ResourceOffsetError as exc:
            return ToolResult.text(
                str(exc),
                is_error=True,
                effects=ToolEffects(
                    attached_resources=_settled(registry, resource_id, rendered=request.rendered)
                ),
            )
        # A window the Run holds as evidence is a read of the Resource; a failed extraction is not.
        admitted = result.evidence_available and bool(result.content.strip())
        effects = (
            _evidence_effects(
                result.resource_id,
                registry.evidence_source(result.resource_id, text=True, rendered=result.rendered),
                passages=(result.content,),
            )
            if result.evidence_available
            else ToolEffects()
        )
        return ToolResult.text(
            format_resource_read(result),
            protected_text=resource_read_continuation(result),
            effects=replace(
                effects,
                attached_resources=_settled(registry, resource_id, rendered=result.rendered),
                reached=_reached(registry, result.resource_id, "read") if admitted else (),
            ),
        )

    async def read(request: ResourceReadRequest, runtime: ToolRuntime) -> ToolResult:
        try:
            return await _call_adopting_earlier(
                partial(read_registered, request, runtime),
                resource_id=request.resource_id,
                lineage=lineage,
                registry=registry,
                runtime=runtime,
                needs_text=True,
            )
        except ResourceCursorError as exc:
            return ToolResult.text(_stale_cursor_refusal(exc), is_error=True)
        except ResourceNotConvertedError as exc:
            return ToolResult.text(
                _unconverted_refusal(exc.filename, exc.media_type), is_error=True
            )
        except RenderedReadTargetError as exc:
            return ToolResult.text(str(exc), is_error=True)
        except AgentBrowserError as exc:
            # A render the browser could not give leaves nothing admitted.
            return ToolResult.text(exc.public_message, is_error=True)

    return read


def make_resource_viewer(
    registry: ResourceRegistry, *, lineage: LineageResourceLoader | None = None
):
    async def view_registered(
        args: ViewArgs, runtime: ToolRuntime, prepare: ImagePreparer
    ) -> ToolResult:
        resource_id = args.resource_id
        if resource_id is None:
            options = args.http
            resource_id = registry.register_agent_url(
                args.url or "",
                presentation=PublicHttpPresentation(
                    user_agent=options.user_agent if options else None,
                    accept=options.accept if options else None,
                    accept_language=options.accept_language if options else None,
                ),
            )
        elif registry.loads_on_read(resource_id):
            await runtime.in_source_order()
        owner = _effect_owner(runtime)
        held = (
            registry.held_visual_asset(resource_id, args.locator)
            if args.locator is not None and args.locator.startswith("vis-")
            else None
        )
        if held is None:
            target = await registry.visual_target(resource_id, effect_owner=owner)
            resource_id = target.resource_id
            held_rendering = False
        else:
            # The Run already holds this image, possibly from a rendering it never fetched.
            target = None
            resource_id = registry.canonical_resource_id(resource_id)
            held_rendering = held[1]
        provenance = registry.evidence_source(resource_id, rendered=held_rendering)
        # Each label names the document too: a later turn that sees the image without this
        # call has no manifest that maps the id to it.
        name = provenance["title"]
        parts: list[ToolTextPart | ToolResourceAttachmentPart] = []
        attached: list[ResourceAttachmentBytes] = []
        continuation = ""

        async def attach(data: bytes, source: VisualSource, label: str) -> bool:
            # Preparing spends the Run's shared image budget.
            await runtime.in_source_order()
            prepared = await asyncio.to_thread(prepare, data, label)
            if prepared is None:
                return False
            digest = hashlib.sha256(prepared.data).hexdigest()
            identity = hashlib.sha256(
                (json.dumps(asdict(source), sort_keys=True) + digest).encode()
            ).hexdigest()
            attachment_id = f"res-view-{identity[:32]}"
            parts.extend(
                (
                    # The handle, and then the one way to put these pixels in front of the reader.
                    ToolTextPart(
                        f"[resource: {resource_id} | {label}]\n"
                        + held_image_placement(attachment_id, label)
                    ),
                    ToolResourceAttachmentPart(
                        resource_id=attachment_id,
                        safe_name=label,
                        media_type=prepared.media_type,
                        content_digest=digest,
                        size_bytes=len(prepared.data),
                        data=prepared.data,
                        source=source,
                    ),
                )
            )
            attached.append(
                ResourceAttachmentBytes(
                    resource_id=attachment_id,
                    filename=label,
                    mime_type=prepared.media_type,
                    source_locator=resource_id,
                    content=prepared.data,
                    source=source,
                )
            )
            return True

        if held is not None:
            asset = held[0]
            await attach(
                asset.data,
                VisualSource(
                    resource_id,
                    "embedded_image",
                    handle_id=asset.handle_id,
                    anchor=asset.anchor,
                    origin_part=asset.origin_part,
                ),
                f"{name}, {asset.handle_id}" + (f" @ {asset.anchor}" if asset.anchor else ""),
            )
        elif target is not None and target.kind == "image":
            if args.locator is not None or args.cursor is not None:
                raise ResourceViewError("source image does not accept locator or cursor")
            await attach(target.content, VisualSource(resource_id, "image"), name)
        elif target is not None and target.kind == "pdf":
            count = await asyncio.to_thread(pdf_page_count, target.content)
            if args.locator is not None:
                if not args.locator.isascii() or not args.locator.isdigit():
                    raise ResourceViewError("locator must be a 1-based physical PDF page number")
                page = int(args.locator)
                raw = await asyncio.to_thread(render_pdf_page, target.content, page, overview=False)
                await attach(
                    raw,
                    VisualSource(resource_id, "pdf_page", page=page),
                    f"{name}, physical page {page}",
                )
            else:
                start = (
                    registry.resolve_visual_cursor(args.cursor, resource_id, "overview")
                    if args.cursor
                    else 0
                )
                if start >= count:
                    raise ResourceViewError("overview cursor has no remaining physical pages")
                end = start
                for page in range(start + 1, min(count, start + 8) + 1):
                    raw = await asyncio.to_thread(
                        render_pdf_page, target.content, page, overview=True
                    )
                    if not await attach(
                        raw,
                        VisualSource(resource_id, "pdf_page", page=page, overview=True),
                        f"{name}, physical page {page} overview",
                    ):
                        break
                    end = page
                if end < count:
                    cursor = registry.visual_cursor(resource_id, end, "overview")
                    continuation = f"More physical pages: view(resource_id={resource_id!r}, cursor={cursor!r})."
                parts.insert(
                    0,
                    ToolTextPart(
                        f"PDF overview covers physical pages {start + 1}-{end} of {count} only. "
                        "Low-resolution thumbnails are not reliable small-text transcription; select locator=<page> for detail."
                    ),
                )
        elif (
            target is not None
            and target.kind == "document"
            and args.locator is not None
            and args.locator.startswith("vis-")
        ):
            asset = await registry.visual_asset(resource_id, args.locator, effect_owner=owner)
            source = VisualSource(
                resource_id,
                "embedded_image",
                handle_id=asset.handle_id,
                anchor=asset.anchor,
                origin_part=asset.origin_part,
            )
            await attach(
                asset.data,
                source,
                f"{name}, {asset.handle_id}" + (f" @ {asset.anchor}" if asset.anchor else ""),
            )
        else:
            raise ResourceViewError(
                "No directly viewable target. Read this resource for supported embedded-image handles; workspace documents and hosted extraction text cannot be rendered."
            )
        if not attached:
            raise ResourceViewError(
                "image cannot fit the remaining model image budget; no pixels were attached"
            )
        if continuation:
            parts.append(ToolTextPart(continuation))
        evidence = _evidence_effects(resource_id, provenance)
        return ToolResult(
            parts=tuple(parts),
            protected_text=continuation,
            effects=replace(
                evidence,
                attached_resources=(
                    *registry.conversion_effects(resource_id),
                    *(registry.rendered_effects(resource_id) if held_rendering else ()),
                    *attached,
                ),
                # Pixels of the original are put in front of the model: that is a read of it too.
                reached=_reached(registry, resource_id, "read"),
            ),
        )

    async def view(args: ViewArgs, runtime: ToolRuntime, prepare: ImagePreparer) -> ToolResult:
        try:
            return await _call_adopting_earlier(
                partial(view_registered, args, runtime, prepare),
                resource_id=args.resource_id,
                lineage=lineage,
                registry=registry,
                runtime=runtime,
            )
        except ResourceCursorError as exc:
            return ToolResult.text(_stale_cursor_refusal(exc), is_error=True)
        except ResourceNotConvertedError as exc:
            return ToolResult.text(
                _unconverted_refusal(exc.filename, exc.media_type), is_error=True
            )
        except ResourceViewError as exc:
            return ToolResult.text(str(exc), is_error=True)

    return view


def make_admitted_bytes_reader(
    registry: ResourceRegistry, *, lineage: LineageResourceLoader | None = None
) -> AdmittedBytesReader:
    """Acquire workspace copies on demand. A product restore only uses held bytes."""

    async def reader(
        target: str | ResourceCopy, runtime: ToolRuntime
    ) -> AdmittedBytes | ToolResult:
        if isinstance(target, str):
            resource_id, format = target, None
        else:
            # A url the public-host policy refuses raises here, exactly as read_resource's does.
            resource_id = target.resource_id or registry.register_agent_url(target.url or "")
            format = target.format
        try:
            admitted = await _call_adopting_earlier(
                partial(
                    registry.admitted_bytes,
                    resource_id,
                    effect_owner=_effect_owner(runtime),
                    format=format,
                ),
                resource_id=resource_id,
                lineage=lineage,
                registry=registry,
                runtime=runtime,
                needs_text=format == "markdown",
            )
            if isinstance(admitted, AdmittedBytes) and format is not None:
                # A copy asked for by the Agent is a way of reaching the Resource; restoring the
                # bytes of a product the Run published is not.
                admitted = replace(admitted, reach=registry.reach(admitted.resource_id, "copied"))
            return admitted
        except ResourceNotConvertedError as exc:
            return ToolResult.text(
                _unconverted_refusal(exc.filename, exc.media_type), is_error=True
            )
        except ResourceRegistryError as exc:
            effects = ToolEffects()
            if format == "markdown":
                effects = ToolEffects(
                    attached_resources=(
                        *registry.conversion_effects(resource_id),
                        *registry.rendered_effects(resource_id),
                    )
                )
            return ToolResult.text(str(exc), is_error=True, effects=effects)
        except httpx.HTTPStatusError as exc:
            # httpx's own message names the URL, which may be one the caller signed.
            return ToolResult.text(
                f"Resource acquisition failed with HTTP {exc.response.status_code}.", is_error=True
            )

    return reader


def _reached(
    registry: ResourceRegistry, resource_id: str, access: Literal["read", "copied"]
) -> tuple[SourceReachFact, ...]:
    """How the call reached the Resource, when it has a public address to state it under."""
    reach = registry.reach(resource_id, access)
    return () if reach is None else (reach,)


def _evidence_effects(
    resource_id: str, source: dict[str, str], *, passages: tuple[str, ...] = ()
) -> ToolEffects:
    return ToolEffects(
        evidence_sources=(
            EvidenceSourceFact(
                resource_id=resource_id,
                source_type=source.get("source_type", "unknown"),
                source_uri=source.get("source_uri", resource_id),
                title=source.get("title", resource_id),
                passages=passages,
                attributes=tuple(
                    (name, source[name])
                    for name in ("resource_kind", "admission_origin", "acquisition")
                    if source.get(name)
                ),
            ),
        )
    )


def _effect_owner(runtime: ToolRuntime) -> ResourceEffectOwner:
    return ResourceEffectOwner(execution_scope=runtime.execution_scope, intent_id=runtime.intent_id)


__all__ = ["make_admitted_bytes_reader", "make_resource_reader", "make_resource_viewer"]
