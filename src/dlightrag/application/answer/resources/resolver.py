# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Resolve one Answer request's resources and current-image policy.

Acceptance pins current image links and execution rebuilds the admitted
resources through the same resolver, so both sides see one admission policy.
"""

import asyncio
import hashlib
import hmac
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from dlightrag.application.answer.capabilities import (
    AnswerCapabilityCoordinator,
    RequestModelContext,
)
from dlightrag.application.answer.errors import (
    AnswerResourceAdmissionError,
    CurrentImagePayloadError,
)
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    AnswerRunRequest,
    AttachmentReference,
    LinkReference,
    build_current_answer_resources,
)
from dlightrag.application.answer.image_capability import (
    AnswerImageCapability,
    check_answer_image_capability,
    check_answer_image_count,
)
from dlightrag.application.answer.mode import resource_role
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.resources.models import (
    ResourceInput,
    ResourceManifestEntry,
    ResourceRegistryError,
)
from dlightrag.engine.agent.run.resources.registry import (
    AgentBrowserRender,
    ExtractStep,
    FetchedBytesSink,
    HostedExtract,
    PageRenderer,
    ResourceRegistry,
)
from dlightrag.engine.ai.bindings import Bindings, BrowserStep, WebStep
from dlightrag.engine.public_http import fetch_public_http
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import artifact_digest
from dlightrag.engine.sources import safe_source_filename
from dlightrag.engine.web_sources.service import WebChains

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnswerResourceSettings:
    max_attachments: int
    max_attachment_bytes: int
    max_total_attachment_bytes: int
    image_max_bytes: int
    image_max_pixels: int


@dataclass(frozen=True, slots=True)
class ResolvedAnswerResources:
    models: RequestModelContext
    web_sources: WebChains | None
    registry: ResourceRegistry | None
    resource_manifest: tuple[ResourceManifestEntry, ...]
    current_images: list[dict[str, Any]]
    current_image_count: int
    image_budget: RunImageBudget | None
    query_images: list[dict[str, Any]] | None


class AnswerResourceResolver:
    """Resolve request resources and visual policy exactly once."""

    def __init__(
        self,
        *,
        settings: AnswerResourceSettings,
        models: AnswerModelRuntime,
        capabilities: AnswerCapabilityCoordinator,
    ) -> None:
        self._settings = settings
        self._models = models
        self._capabilities = capabilities

    async def pin_current_image_links(
        self,
        bindings: Bindings,
        request: AnswerRunRequest,
        attachment_bytes: Sequence[bytes],
    ) -> tuple[AnswerRunRequest, list[bytes]]:
        """Materialize declared image links once for acceptance and durable replay."""
        if len(request.attachments) != len(attachment_bytes):
            raise ValueError("current attachment references and bytes must have equal length")
        image_count = sum(
            resource_role(filename=attachment.filename, mime_type=attachment.mime_type) == "image"
            for attachment in request.attachments
        ) + sum(
            resource_role(filename=link.filename or link.url, mime_type=link.mime_type) == "image"
            for link in request.links
        )
        if image_count:
            capabilities = await self._capabilities.refresh_answer(bindings)
            check_answer_image_count(
                image_count=image_count,
                configured_ceiling=(
                    capabilities.answer.configured_ceiling if capabilities.answer is not None else 0
                ),
            )
        links: list[LinkReference] = []
        pinned_link_attachments: list[AttachmentReference] = []
        pinned_link_bytes: list[bytes] = []
        for link in request.links:
            if (
                resource_role(
                    filename=link.filename or link.url,
                    mime_type=link.mime_type,
                )
                != "image"
            ):
                links.append(link)
                continue
            data = await self.materialize_link_image(link.url)
            if data is None:
                raise CurrentImagePayloadError(
                    f"current image {link.filename or link.url} could not be fetched and verified"
                )
            try:
                mime_type, _data_uri = await asyncio.to_thread(
                    _verified_current_image_data_uri,
                    data,
                    max_pixels=self._settings.image_max_pixels,
                )
            except ValueError as exc:
                raise CurrentImagePayloadError(
                    f"current image {link.filename or link.url} {exc}"
                ) from exc
            pinned_link_attachments.append(
                AttachmentReference(
                    digest=artifact_digest(data),
                    filename=safe_source_filename(link.filename),
                    mime_type=mime_type,
                    ordinal=len(pinned_link_attachments),
                    byte_size=len(data),
                )
            )
            pinned_link_bytes.append(data)
        offset = len(pinned_link_attachments)
        attachments = [
            *pinned_link_attachments,
            *(
                replace(attachment, ordinal=offset + index)
                for index, attachment in enumerate(request.attachments)
            ),
        ]
        return (
            replace(
                request,
                links=tuple(links),
                attachments=tuple(attachments),
            ),
            [*pinned_link_bytes, *attachment_bytes],
        )

    async def resolve(
        self,
        resources: list[ResourceInput] | None,
        *,
        bindings: Bindings,
        models: RequestModelContext,
        confirm_image_context: Callable[
            [RequestModelContext],
            Awaitable[tuple[RequestModelContext, AnswerImageCapability | None]],
        ],
        fetched_bytes_sink: FetchedBytesSink | None = None,
        holds_tools: bool,
        resource_identity: str | None = None,
        page_renderer: PageRenderer | None = None,
    ) -> ResolvedAnswerResources:
        """Resolve resource capabilities and image transport.

        ``resource_identity`` is the Run's recorded salt; every handle and cursor
        the registry mints comes from it. ``holds_tools`` is whether the Run composes
        Modules' tools, as a Research Run does: only such a Run renders pages in a
        browser, and only its tools read the current images by resource.
        ``page_renderer`` is the Run's Agent Browser, which only a Run that holds tools
        and has one is given.
        """
        declared_image_count = sum(
            1
            for resource in resources or ()
            if resource.loader is None
            and resource_role(
                filename=resource.filename or resource.url,
                mime_type=resource.declared_mime,
            )
            == "image"
        )
        image_capability: AnswerImageCapability | None = None
        if declared_image_count:
            models, image_capability = await confirm_image_context(models)
            self._check_current_image_admission(
                image_count=declared_image_count,
                capability=image_capability,
            )
        (
            current_images,
            remaining_resources,
            current_image_resources,
        ) = await self.prepare_current_images(resources)
        if current_images and not declared_image_count:
            models, image_capability = await confirm_image_context(models)
        self._check_current_image_admission(
            image_count=len(current_images),
            capability=image_capability,
        )

        web_sources = self._models.web_sources(bindings)
        registry = self.build_resource_context(
            remaining_resources,
            web_sources=web_sources,
            extract_positions=bindings.web_extract(),
            fetched_bytes_sink=fetched_bytes_sink,
            resource_identity=resource_identity,
            page_renderer=page_renderer,
            browser_expected=holds_tools,
        )
        try:
            current_image_resource_ids = (
                tuple(registry.register(resource) for resource in current_image_resources)
                if registry is not None
                else ()
            )
            resource_manifest = registry.manifest() if registry is not None else ()
            image_budget = self._capabilities.answer_image_policy(models.query).new_budget()
            query_images = (
                await self.budget_agent_images(
                    current_images,
                    image_budget,
                    current_image_resource_ids if holds_tools else (),
                )
                or None
            )

            return ResolvedAnswerResources(
                models=models,
                web_sources=web_sources,
                registry=registry,
                resource_manifest=resource_manifest,
                current_images=current_images,
                current_image_count=len(current_images),
                image_budget=image_budget,
                query_images=query_images,
            )
        except BaseException:
            if registry is not None:
                await registry.aclose()
            raise

    async def prepare_current_images(
        self,
        resources: list[ResourceInput] | None,
    ) -> tuple[list[dict[str, Any]], list[ResourceInput], list[ResourceInput]]:
        """Build verified current-image blocks while retaining attachments as resources."""
        if not resources:
            return [], [], []
        images: list[dict[str, Any]] = []
        remaining: list[ResourceInput] = []
        image_resources: list[ResourceInput] = []
        for resource in resources:
            data: bytes | None = None
            if resource.loader is not None:
                remaining.append(resource)
                continue
            if resource.content is not None:
                data = resource.content
            elif (
                resource.url is not None
                and resource_role(
                    filename=resource.filename or resource.url,
                    mime_type=resource.declared_mime,
                )
                == "image"
            ):
                data = await self.materialize_link_image(resource.url)
            if data is None:
                if (
                    resource.url is not None
                    and resource_role(
                        filename=resource.filename or resource.url,
                        mime_type=resource.declared_mime,
                    )
                    == "image"
                ):
                    raise CurrentImagePayloadError(
                        f"current image {resource.filename or resource.url} "
                        "could not be fetched and verified"
                    )
                remaining.append(resource)
                continue
            try:
                mime, data_uri = await asyncio.to_thread(
                    _verified_current_image_data_uri,
                    data,
                    max_pixels=self._settings.image_max_pixels,
                )
            except ValueError as exc:
                if (
                    resource_role(
                        filename=resource.filename or resource.url,
                        mime_type=resource.declared_mime,
                    )
                    == "image"
                ):
                    raise CurrentImagePayloadError(
                        f"current image {resource.filename or len(images) + 1} {exc}"
                    ) from exc
                remaining.append(resource)
                continue
            images.append({"type": "image_url", "image_url": {"url": data_uri}})
            image_resource = ResourceInput(
                filename=resource.filename,
                content=data,
                declared_mime=mime,
            )
            remaining.append(image_resource)
            image_resources.append(image_resource)
        return images, remaining, image_resources

    @staticmethod
    def _check_current_image_admission(
        *,
        image_count: int,
        capability: AnswerImageCapability | None,
    ) -> None:
        if image_count <= 0:
            return
        if capability is None:
            check_answer_image_capability(image_count=image_count, capability=None)
            return
        check_answer_image_count(
            image_count=image_count,
            configured_ceiling=capability.configured_ceiling,
        )
        check_answer_image_capability(image_count=image_count, capability=capability)

    async def materialize_link_image(self, url: str) -> bytes | None:
        """Fetch one current-image link under SSRF revalidation."""
        try:
            result = await fetch_public_http(
                url,
                max_bytes=self._settings.image_max_bytes,
                timeout=120.0,
            )
            return result.content
        except Exception:
            logger.warning("Failed to materialize current image link", exc_info=True)
            return None

    def build_resource_context(
        self,
        resources: list[ResourceInput] | None,
        *,
        web_sources: WebChains | None = None,
        extract_positions: tuple[WebStep, ...] = (),
        fetched_bytes_sink: FetchedBytesSink | None = None,
        resource_identity: str | None = None,
        page_renderer: PageRenderer | None = None,
        browser_expected: bool = False,
    ) -> ResourceRegistry:
        """Register the admitted resources for read and view.

        The registry always exists in Research-capable composition so ``read(url=...)``
        does not depend on an Execution Environment or a configured provider. Its
        handles and cursors are minted from the Run's ``resource_identity`` and from
        nothing the deployment holds, so a resume mints the handles the Run already
        printed; without one they are random to this registry.
        """
        registry = ResourceRegistry(
            max_attachments=self._settings.max_attachments,
            max_attachment_bytes=self._settings.max_attachment_bytes,
            max_total_attachment_bytes=self._settings.max_total_attachment_bytes,
            extract_chain=self._extract_chain(
                extract_positions, web_sources, page_renderer, browser_expected
            ),
            page_renderer=page_renderer,
            fetched_bytes_sink=fetched_bytes_sink,
            resource_secret=_run_secret(resource_identity, b"answer-resource-identity"),
            cursor_secret=_run_secret(resource_identity, b"answer-resource-cursor"),
        )
        try:
            for resource in resources or []:
                registry.register(resource)
        except (ValueError, ResourceRegistryError) as exc:
            raise AnswerResourceAdmissionError() from exc

        return registry

    @staticmethod
    def _extract_chain(
        positions: tuple[WebStep, ...],
        web_sources: WebChains | None,
        page_renderer: PageRenderer | None,
        browser_expected: bool,
    ) -> tuple[ExtractStep, ...]:
        """The pinned Extract chain as steps this Run can take.

        Consecutive hosted positions are one step, so the browser sits where the chain puts it. The
        browser takes a step only when the Run has one. Fast has none by design, and skips the
        position without a word. A Research Run that has none (a process without a configured
        pool, or a browser the deployment has since turned off) finds the position unavailable like
        any other it cannot reach: it stays in the hosted step it sits in, where the walk passes it
        over and the step's note names it.
        """
        steps: list[ExtractStep] = []
        hosted: list[WebStep] = []

        def flush() -> None:
            if web_sources is not None and any(not isinstance(p, BrowserStep) for p in hosted):
                steps.append(HostedExtract(partial(web_sources.extract, positions=tuple(hosted))))
            hosted.clear()

        for position in positions:
            if not isinstance(position, BrowserStep):
                hosted.append(position)
            elif page_renderer is not None:
                flush()
                steps.append(AgentBrowserRender())
            elif browser_expected:
                hosted.append(position)
        flush()
        return tuple(steps)

    @staticmethod
    async def budget_agent_images(
        current_images: list[dict[str, Any]],
        budget: RunImageBudget,
        resource_ids: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        def build() -> list[dict[str, Any]]:
            blocks: list[dict[str, Any]] = []
            for index, image in enumerate(current_images, start=1):
                block = budget.add_user_image(image, label=f"query_image_{index}")
                if block is None:
                    raise CurrentImagePayloadError(
                        f"current image query_image_{index} could not fit the answer image budget"
                    )
                if index <= len(resource_ids):
                    blocks.append(
                        {
                            "type": "text",
                            "text": (
                                f"[current image {index} | resource: {resource_ids[index - 1]}]"
                            ),
                        }
                    )
                blocks.append(block)
            return blocks

        return await asyncio.to_thread(build)


async def answer_run_resources(
    blob_store: RunBlobReader,
    request: AnswerRunInput,
    *,
    owner_id: str,
) -> list[ResourceInput] | None:
    if not request.links and not request.attachments and not request.history_attachments:
        return None

    async def load(digest: str) -> bytes:
        pieces: list[bytes] = []
        # Hashed as it streams, so the loop never hashes a whole blob at once.
        streamed = hashlib.sha256()
        async for piece in blob_store.stream(owner_id=owner_id, digest=digest):
            streamed.update(piece)
            pieces.append(piece)
        if not pieces:
            raise RunExecutionError(
                "run_execution_failed",
                "Answer run attachment bytes no longer exist.",
            )
        # The accepted reference names its bytes by content address; every
        # other restoration path already refuses bytes that do not match.
        if streamed.hexdigest() != digest:
            raise RunExecutionError(
                "run_execution_failed",
                "Answer run attachment bytes do not match their accepted digest.",
            )
        return b"".join(pieces)

    def loader(digest: str) -> Callable[[], Awaitable[bytes]]:
        async def read() -> bytes:
            return await load(digest)

        return read

    resources = await build_current_answer_resources(
        links=request.links,
        attachments=request.attachments,
        attachment_loaders=[loader(attachment.digest) for attachment in request.attachments],
    )
    resources.extend(
        ResourceInput(
            filename=attachment.filename,
            declared_mime=attachment.mime_type,
            loader=loader(attachment.digest),
        )
        for attachment in request.history_attachments
    )
    return resources


def _run_secret(resource_identity: str | None, purpose: bytes) -> bytes | None:
    """Derive one purpose's key from a Run's identity, keeping handles apart from cursors."""
    if resource_identity is None:
        return None
    return hmac.new(bytes.fromhex(resource_identity), purpose, hashlib.sha256).digest()


def _verified_current_image_data_uri(data: bytes, *, max_pixels: int) -> tuple[str, str]:
    from dlightrag.engine.ai.media import image_bytes_to_data_uri, verify_web_image_bytes

    mime = verify_web_image_bytes(data, max_pixels=max_pixels)
    return mime, image_bytes_to_data_uri(data, fallback_mime=mime)


__all__ = [
    "AnswerResourceResolver",
    "AnswerResourceSettings",
    "ResolvedAnswerResources",
    "answer_run_resources",
]
