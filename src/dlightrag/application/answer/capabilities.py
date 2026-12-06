# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer-owned model capability coordination and image policy."""

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

from dlightrag.application.answer.image_capability import (
    AnswerImageCapability,
    answer_image_capability_summary,
    derive_effective_max_images,
)
from dlightrag.engine.agent.run.images import RunImagePolicy
from dlightrag.engine.ai.bindings import Bindings, ConnectionRevokedError
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.catalog import model_profile_for
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector, ModelSettings
from dlightrag.engine.ai.vision import (
    ImageCapabilityStatus,
    ImageProbeOutcome,
    ModelImageCapabilities,
)
from dlightrag.engine.dependencies import TransientDependencyError

#: Revisions whose capabilities are kept: the head, and the ones Runs still hold.
_REVISIONS_KEPT = 16


@dataclass(frozen=True, slots=True)
class AnswerImagePolicySettings:
    max_images: int
    max_total_bytes: int
    max_bytes_per_image: int
    max_pixels: int
    max_px: int
    min_px: int
    quality: int
    min_quality: int


@dataclass(frozen=True, slots=True)
class AnswerCapabilitySettings:
    images: AnswerImagePolicySettings


@dataclass(frozen=True, slots=True)
class RequestModelContext:
    extract: ModelProfile
    query: ModelProfile
    vlm: ModelProfile


@dataclass(frozen=True, slots=True)
class AnswerCapabilities:
    """Immutable public snapshot of Answer and VLM image capability."""

    answer: AnswerImageCapability | None
    vlm_status: ImageCapabilityStatus


class AnswerCapabilityView:
    """Read-only capability view for callers outside Answer composition."""

    def __init__(self, coordinator: AnswerCapabilityCoordinator) -> None:
        self._coordinator = coordinator

    async def read(self, bindings: Bindings) -> AnswerCapabilities:
        """Return an immutable snapshot after a cooldown-governed refresh."""
        return await self._coordinator.refresh_answer(bindings)


@dataclass(slots=True)
class _RevisionCapabilities:
    """What one Model Bindings revision's chat uses are capable of, and what a probe found."""

    catalogue_profiles: dict[ChatModelSelector, ModelProfile] = field(default_factory=dict)
    profiles: dict[ChatModelSelector, ModelProfile] = field(default_factory=dict)
    answer: AnswerImageCapability | None = None
    vlm_status: ImageCapabilityStatus = "unknown"
    #: Whether the chat reranker's model reads images: ``None`` where it cannot be told. A verdict
    #: that cannot be told is remembered too (``rerank_probed``), so a Retrieval does not ask a
    #: model live every time; a catalogue publication, or another revision, asks again.
    rerank_supports_vision: bool | None = None
    rerank_probed: bool = False

    @property
    def snapshot(self) -> AnswerCapabilities:
        return AnswerCapabilities(answer=self.answer, vlm_status=self.vlm_status)


class AnswerCapabilityCoordinator:
    """Own role profiles, image probes, and image transport policy, per Model Bindings revision.

    A revision never changes, so what is known of it is kept under its name and a publication
    clears nothing: the Runs still on an older revision keep theirs. Only a catalogue
    publication drops what was derived from the catalogue (ADR 0127).
    """

    def __init__(
        self,
        *,
        settings: AnswerCapabilitySettings,
        image_capabilities: ModelImageCapabilities,
        on_answer_capability: Callable[[dict[str, object]], None],
        profile_for: Callable[[ModelSettings], ModelProfile] = model_profile_for,
    ) -> None:
        self._profile_for = profile_for
        self._settings = settings
        self._image_capabilities = image_capabilities
        self._on_answer_capability = on_answer_capability
        self._revisions: OrderedDict[str, _RevisionCapabilities] = OrderedDict()
        self._head_revision: str | None = None
        self._catalogue_generation = 0

    def _of(self, bindings: Bindings) -> _RevisionCapabilities:
        state = self._revisions.get(bindings.revision)
        if state is None:
            state = self._revisions[bindings.revision] = _RevisionCapabilities()
            while len(self._revisions) > _REVISIONS_KEPT:
                self._revisions.popitem(last=False)
        else:
            self._revisions.move_to_end(bindings.revision)
        return state

    def snapshot(self, bindings: Bindings) -> AnswerCapabilities:
        """What is known of one revision's image capability, without asking a model."""
        return self._of(bindings).snapshot

    def follow_head(self, head: Bindings | None) -> None:
        """The health summary names the head's answer model, as far as a probe has found it."""
        self._head_revision = head.revision if head is not None else None
        known = self._of(head).answer if head is not None else None
        self._on_answer_capability(answer_image_capability_summary(known))

    def invalidate_model_catalogue(self) -> None:
        """Drop profile and probe caches after one atomic catalogue publication."""
        self._catalogue_generation += 1
        self._revisions.clear()
        self._image_capabilities.clear()

    def catalogue_profile(self, bindings: Bindings, role: ChatModelSelector) -> ModelProfile:
        state = self._of(bindings)
        profile = state.catalogue_profiles.get(role)
        if profile is None:
            profile = state.catalogue_profiles[role] = self._profile_for(bindings.options(role))
            state.profiles.setdefault(role, profile)
        return profile

    def model_profile(self, bindings: Bindings, role: ChatModelSelector) -> ModelProfile:
        state = self._of(bindings)
        profile = state.profiles.get(role)
        if profile is None:
            profile = state.profiles[role] = self.catalogue_profile(bindings, role)
        return profile

    def current_profiles(self, bindings: Bindings) -> dict[ChatModelSelector, ModelProfile]:
        return {role: self.model_profile(bindings, role) for role in CHAT_MODEL_SELECTORS}

    def request_model_context(
        self,
        bindings: Bindings,
        pinned: Mapping[ChatModelSelector, ModelProfile] | None,
    ) -> RequestModelContext:
        if pinned is not None:
            return RequestModelContext(
                extract=pinned["extract"],
                query=pinned["query"],
                vlm=pinned["vlm"],
            )
        return RequestModelContext(
            extract=self.model_profile(bindings, "extract"),
            query=self.model_profile(bindings, "query"),
            vlm=self.model_profile(bindings, "vlm"),
        )

    def narrow_role_image_profile(
        self,
        bindings: Bindings,
        role: ChatModelSelector,
        status: ImageCapabilityStatus,
    ) -> None:
        declared = self.catalogue_profile(bindings, role)
        self._of(bindings).profiles[role] = replace(
            declared,
            supports_images=declared.supports_images and status == "supported",
        )

    async def probe_chat(self, bindings: Bindings) -> None:
        """Probe the Answer and VLM models together; neither verdict feeds the other.

        Both finish before a failure of either is raised.
        """
        outcomes = await asyncio.gather(
            self.probe_answer(bindings),
            self.probe_vlm(bindings),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome

    async def probe_answer(self, bindings: Bindings) -> None:
        if self._of(bindings).answer is not None:
            return
        self._cache_answer_capability(
            bindings, await self._discover_current_answer_capability(bindings)
        )

    async def refresh_answer(self, bindings: Bindings) -> AnswerCapabilities:
        capability = self._of(bindings).answer
        if capability is None or capability.status == "unknown":
            self._cache_answer_capability(
                bindings, await self._discover_current_answer_capability(bindings)
            )
        return self._of(bindings).snapshot

    async def _discover_current_answer_capability(
        self, bindings: Bindings
    ) -> AnswerImageCapability:
        while True:
            generation = self._catalogue_generation
            capability = await self._discover_answer_capability(bindings)
            if generation == self._catalogue_generation:
                return capability

    def _cache_answer_capability(
        self, bindings: Bindings, capability: AnswerImageCapability
    ) -> None:
        self._of(bindings).answer = capability
        if bindings.revision == self._head_revision:
            self._on_answer_capability(answer_image_capability_summary(capability))
        self.narrow_role_image_profile(bindings, "query", capability.status)

    async def confirmed_live_answer_context(
        self,
        bindings: Bindings,
        _models: RequestModelContext,
    ) -> tuple[RequestModelContext, AnswerImageCapability | None]:
        await self.refresh_answer(bindings)
        return self.request_model_context(bindings, None), self._of(bindings).answer

    async def pinned_answer_context(
        self,
        bindings: Bindings,
        models: RequestModelContext,
    ) -> tuple[RequestModelContext, AnswerImageCapability]:
        return models, self.answer_capability_from_profile(bindings, models.query)

    async def _discover_answer_capability(self, bindings: Bindings) -> AnswerImageCapability:
        ceiling = self._settings.images.max_images
        model_settings = bindings.options("query")
        if ceiling <= 0:
            outcome = ImageProbeOutcome(status="unsupported", failure_kind="config_disabled")
        elif not self.catalogue_profile(bindings, "query").supports_images:
            outcome = ImageProbeOutcome(
                status="unsupported",
                failure_kind="profile_declared_unsupported",
            )
        else:
            outcome = await self._probe(bindings, "query")
        return AnswerImageCapability(
            status=outcome.status,
            configured_ceiling=ceiling,
            effective_max_images=derive_effective_max_images(outcome.status, ceiling),
            provider=model_settings.provider,
            base_url=model_settings.base_url,
            model=model_settings.model,
            failure_kind=outcome.failure_kind,
        )

    async def _probe(self, bindings: Bindings, role: ChatModelSelector) -> ImageProbeOutcome:
        """Ask one model whether it takes an image. The probe is a call, so it opens the model's
        keys, here and nowhere else in this coordinator; where the Connection has none to give
        (revoked, or unreadable) there is nothing to ask and the capability stays unknown."""
        try:
            settings = bindings.chat(role)
        except ConnectionRevokedError, TransientDependencyError:
            return ImageProbeOutcome(status="unknown", failure_kind="keys_unavailable")
        return await self._image_capabilities.resolve(settings)

    async def probe_vlm(self, bindings: Bindings) -> None:
        while True:
            generation = self._catalogue_generation
            if self._settings.images.max_images <= 0:
                status: ImageCapabilityStatus = "unsupported"
            elif not self.catalogue_profile(bindings, "vlm").supports_images:
                status = "unsupported"
            else:
                outcome = await self._probe(bindings, "vlm")
                status = outcome.status
            if generation == self._catalogue_generation:
                self._of(bindings).vlm_status = status
                self.narrow_role_image_profile(bindings, "vlm", status)
                return

    async def refresh_vlm(self, bindings: Bindings) -> AnswerCapabilities:
        if self._of(bindings).vlm_status == "unknown":
            await self.probe_vlm(bindings)
        return self._of(bindings).snapshot

    async def probe_rerank(self, bindings: Bindings) -> None:
        """Probe the revision's chat reranker for image input, once, whatever the verdict. Called
        where a reranker is first needed, or at startup for the head; never from a head-change
        subscriber."""
        if self._of(bindings).rerank_probed:
            return
        scorer = bindings.rerank_scorer()
        if scorer is None:
            return
        while True:
            generation = self._catalogue_generation
            outcome = await self._image_capabilities.resolve(scorer)
            if generation == self._catalogue_generation:
                state = self._of(bindings)
                state.rerank_supports_vision = {"supported": True, "unsupported": False}.get(
                    outcome.status
                )
                state.rerank_probed = True
                return

    async def rerank_vision(self, bindings: Bindings) -> bool | None:
        """Whether the revision's chat reranker reads images, probed the first time it is asked."""
        await self.probe_rerank(bindings)
        return self._of(bindings).rerank_supports_vision

    def answer_image_policy(self, profile: ModelProfile) -> RunImagePolicy:
        return self._image_policy(
            self._settings.images.max_images if profile.supports_images else 0
        )

    def answer_capability_from_profile(
        self, bindings: Bindings, profile: ModelProfile
    ) -> AnswerImageCapability:
        model_settings = bindings.options("query")
        ceiling = self._settings.images.max_images
        status: ImageCapabilityStatus = "supported" if profile.supports_images else "unsupported"
        return AnswerImageCapability(
            status=status,
            configured_ceiling=ceiling,
            effective_max_images=derive_effective_max_images(status, ceiling),
            provider=model_settings.provider,
            base_url=model_settings.base_url,
            model=model_settings.model,
            failure_kind=None if profile.supports_images else "pinned_profile_unsupported",
        )

    def vlm_image_policy(self, profile: ModelProfile) -> RunImagePolicy:
        return self._image_policy(
            self._settings.images.max_images if profile.supports_images else 0
        )

    def _image_policy(self, max_images: int) -> RunImagePolicy:
        images = self._settings.images
        return RunImagePolicy(
            max_images=max_images,
            max_total_bytes=images.max_total_bytes,
            max_bytes_per_image=images.max_bytes_per_image,
            max_pixels=images.max_pixels,
            max_px=images.max_px,
            min_px=images.min_px,
            quality=images.quality,
            min_quality=images.min_quality,
        )


__all__ = [
    "AnswerCapabilities",
    "AnswerCapabilityCoordinator",
    "AnswerCapabilitySettings",
    "AnswerCapabilityView",
    "AnswerImagePolicySettings",
    "RequestModelContext",
]
