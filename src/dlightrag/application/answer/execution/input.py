# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The immutable input and durable turn boundaries of one Answer run.

This is the seam between the coordinator, which owns durability, and the answer
orchestrator, which owns retrieval and synthesis. It holds no lifecycle state of
its own: the run row remains authoritative for status, turns, and cancellation.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dlightrag.application.answer.client_contracts import AnswerEffort, normalize_answer_effort
from dlightrag.engine.agent.run.bindings import (
    ConnectionSurface,
    RunConnectionBinding,
    decode_connection_bindings,
    decode_connection_surface,
)
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import (
    ModelInvocationFingerprint,
    model_invocation_fingerprint,
)
from dlightrag.engine.ai.reasoning import (
    REASONING_LEVELS,
    ReasoningLevel,
    ReasoningLevels,
    ReasoningProfile,
    resolve_reasoning,
)
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector, ModelSettings
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.rag.retrieval.models import (
    RetrievalOptions,
)
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError

#: Random bytes in one Run's resource identity, and its recorded spelling.
_RESOURCE_IDENTITY_BYTES = 32
_RESOURCE_IDENTITY = re.compile(rf"[0-9a-f]{{{2 * _RESOURCE_IDENTITY_BYTES}}}")


def new_resource_identity() -> str:
    """Draw the salt one accepted Run mints every Resource handle and cursor from.

    It belongs to the Run and is recorded with its prepared input, so a resume
    mints exactly the handles the Run already printed, whatever the deployment's
    own secrets have become since.
    """
    return secrets.token_hex(_RESOURCE_IDENTITY_BYTES)


def _resource_identity(value: Any) -> str:
    if not isinstance(value, str) or _RESOURCE_IDENTITY.fullmatch(value) is None:
        raise ValueError("answer run input is missing its resource identity")
    return value


@dataclass(frozen=True, slots=True)
class AttachmentReference:
    """One ordered current attachment, addressed by owner artifact digest."""

    digest: str
    filename: str
    mime_type: str
    ordinal: int
    byte_size: int = 0

    def as_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "ordinal": self.ordinal,
            "byte_size": self.byte_size,
        }

    @property
    def resource_id(self) -> str:
        return f"attachment-{self.ordinal}"

    @property
    def history_resource_id(self) -> str:
        return f"history-attachment-{self.ordinal}"


async def _current_attachment_resource(
    reference: AttachmentReference,
    load: Callable[[], Awaitable[bytes]],
) -> ResourceInput:
    """Rebuild one current attachment under its durable declared MIME."""
    if reference.mime_type.strip().casefold().startswith("image/"):
        return ResourceInput(
            filename=reference.filename,
            declared_mime=reference.mime_type,
            content=await load(),
        )
    return ResourceInput(
        filename=reference.filename,
        declared_mime=reference.mime_type,
        loader=load,
    )


@dataclass(frozen=True, slots=True)
class LinkReference:
    """One ordered HTTPS attachment link, kept inert until an explicit read."""

    url: str
    filename: str | None
    ordinal: int
    mime_type: str | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "filename": self.filename,
            "ordinal": self.ordinal,
            "mime_type": self.mime_type,
        }


def in_memory_attachment_loader(content: bytes) -> Callable[[], Awaitable[bytes]]:
    """Return a stable async loader over bytes already admitted in memory."""

    async def load() -> bytes:
        return content

    return load


async def build_current_answer_resources(
    *,
    links: Sequence[LinkReference],
    attachments: Sequence[AttachmentReference],
    attachment_loaders: Sequence[Callable[[], Awaitable[bytes]]],
) -> list[ResourceInput]:
    """Rebuild links and current attachments exactly as the durable run will."""
    if len(attachments) != len(attachment_loaders):
        raise ValueError("current attachment references and loaders must have equal length")
    resources = [
        ResourceInput(
            filename=link.filename,
            url=link.url,
            declared_mime=link.mime_type,
        )
        for link in links
    ]
    for reference, load in zip(attachments, attachment_loaders, strict=True):
        resources.append(await _current_attachment_resource(reference, load))
    return resources


@dataclass(frozen=True, slots=True)
class PinnedModelProfile:
    """One accepted run's immutable model identity and capacity facts."""

    role: str
    fingerprint: ModelInvocationFingerprint
    profile: ModelProfile
    reasoning_settings: Mapping[str, Any] | None = None

    @property
    def agentic_reasoning(self) -> ReasoningLevel | None:
        """The level this role's agent was configured to run at when the Run was accepted."""
        return (self.reasoning_settings or {}).get("agentic")

    def as_json(self) -> dict[str, Any]:
        return {
            "role": self.role,
            **(
                {"reasoning_settings": dict(self.reasoning_settings)}
                if self.reasoning_settings is not None
                else {}
            ),
            "fingerprint": self.fingerprint.as_json(),
            "profile": {
                "context_window_tokens": self.profile.context_window_tokens,
                "max_input_tokens": self.profile.max_input_tokens,
                "max_output_tokens": self.profile.max_output_tokens,
                "supports_images": self.profile.supports_images,
                "reasoning": (
                    {
                        **self.profile.reasoning.as_dict(),
                        "best_effort": self.profile.reasoning.best_effort,
                    }
                    if self.profile.reasoning is not None
                    else None
                ),
            },
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> PinnedModelProfile:
        fingerprint = value.get("fingerprint")
        profile = value.get("profile")
        if not isinstance(profile, Mapping):
            raise ValueError("pinned model profile requires fingerprint and profile objects")
        if "reasoning" not in profile:
            raise ValueError("pinned model profile requires explicit reasoning facts")
        return cls(
            role=str(value.get("role") or ""),
            reasoning_settings=_pinned_reasoning_settings(value.get("reasoning_settings")),
            fingerprint=ModelInvocationFingerprint.from_json(fingerprint),
            profile=ModelProfile(
                context_window_tokens=int(profile["context_window_tokens"]),
                max_input_tokens=_optional_int(profile.get("max_input_tokens")),
                max_output_tokens=_optional_int(profile.get("max_output_tokens")),
                supports_images=bool(profile.get("supports_images")),
                reasoning=_reasoning_profile_from_json(profile.get("reasoning")),
            ),
        )


@dataclass(frozen=True, slots=True)
class AnswerRunRequest:
    """Normalized public request before model resolution and history projection."""

    query: str
    workspaces: tuple[str, ...] = ()
    history: tuple[Mapping[str, Any], ...] = ()
    episodic_summary: str = ""
    retrieval: RetrievalOptions = RetrievalOptions()
    filters: Mapping[str, Any] | None = None
    semantic_highlights: bool = False
    links: tuple[LinkReference, ...] = ()
    attachments: tuple[AttachmentReference, ...] = ()
    history_attachments: tuple[AttachmentReference, ...] = ()
    parent_run_id: str | None = None
    continuation_kind: str | None = None
    #: The goal identity of a goal round, so its settlement can tell which goal it served.
    goal_id: str | None = None
    goal_revision: int | None = None
    goal_round: int | None = None
    agent_session_id: str = ""
    agent_lane_id: str = "main"
    source_lane_id: str | None = None
    requested_skill: str | None = None
    #: The caller's own agent effort for this run, when one was chosen.
    effort: AnswerEffort | None = None
    #: The IANA time zone of whoever the run is for, when known: where its clock line states its start.
    timezone: str | None = None
    #: A run asked to read nothing of the owner's other conversations: it is given no tool that
    #: reaches them and no message sent to its own, so it does not depend on what came before.
    independent: bool = False

    def as_request(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "workspaces": list(self.workspaces),
            "history": [dict(message) for message in self.history],
            "episodic_summary": self.episodic_summary,
            "top_k": self.retrieval.top_k,
            "chunk_top_k": self.retrieval.chunk_top_k,
            "federated_rerank": self.retrieval.federated_rerank,
            "filters": dict(self.filters) if self.filters else None,
            "semantic_highlights": self.semantic_highlights,
            "links": [item.as_json() for item in self.links],
            "attachments": [item.as_json() for item in self.attachments],
            "history_attachments": [item.as_json() for item in self.history_attachments],
            "parent_run_id": self.parent_run_id,
            "continuation_kind": self.continuation_kind,
            "goal_id": self.goal_id,
            "goal_revision": self.goal_revision,
            "goal_round": self.goal_round,
            "agent_session_id": self.agent_session_id,
            "agent_lane_id": self.agent_lane_id,
            "source_lane_id": self.source_lane_id,
            "requested_skill": self.requested_skill,
            "effort": self.effort,
            "timezone": self.timezone,
            "independent": self.independent,
        }

    @classmethod
    def from_request(cls, request: Mapping[str, Any]) -> AnswerRunRequest:
        """Project the public request fields without parsing execution metadata."""
        filters = request.get("filters")
        return cls(
            query=str(request.get("query") or ""),
            workspaces=tuple(str(value) for value in request.get("workspaces") or ()),
            history=tuple(dict(message) for message in request.get("history") or ()),
            episodic_summary=str(request.get("episodic_summary") or ""),
            retrieval=RetrievalOptions(
                top_k=_optional_int(request.get("top_k")),
                chunk_top_k=_optional_int(request.get("chunk_top_k")),
                federated_rerank=bool(request.get("federated_rerank")),
            ),
            filters=dict(filters) if isinstance(filters, Mapping) else None,
            semantic_highlights=bool(request.get("semantic_highlights")),
            links=_link_references(request.get("links")),
            attachments=_attachment_references(request.get("attachments")),
            history_attachments=_attachment_references(request.get("history_attachments")),
            parent_run_id=(str(request["parent_run_id"]) if request.get("parent_run_id") else None),
            continuation_kind=(
                str(request["continuation_kind"]) if request.get("continuation_kind") else None
            ),
            goal_id=str(request["goal_id"]) if request.get("goal_id") else None,
            goal_revision=_optional_int(request.get("goal_revision")),
            goal_round=_optional_int(request.get("goal_round")),
            agent_session_id=str(request.get("agent_session_id") or ""),
            agent_lane_id=str(request.get("agent_lane_id") or "main"),
            source_lane_id=(
                str(request["source_lane_id"]) if request.get("source_lane_id") else None
            ),
            requested_skill=(
                str(request["requested_skill"]).strip() if request.get("requested_skill") else None
            ),
            effort=normalize_answer_effort(request.get("effort")),
            timezone=_optional_text(request.get("timezone")),
            independent=bool(request.get("independent")),
        )


@dataclass(frozen=True, slots=True)
class AnswerRunInput:
    """The normalized, immutable request one accepted run executes.

    Workspace authorization is evaluated once before the run is accepted, so the
    stored input carries the resulting workspace set and never a token, mutable
    claim, transport header, temporary path, or authorization-dependent URL.
    """

    query: str
    pinned_models: tuple[PinnedModelProfile, ...]
    context_policy_revision: str
    #: The Model Bindings revision this Run was accepted with (ADR 0127), a name and never a key.
    #: Every Run carries one: acceptance is refused where the deployment has none to pin.
    model_bindings_revision: str
    #: The shape this Run's Evidence is stored in. A Run holds Evidence it wrote under one
    #: revision and reads it back under the same, so the door refuses a Run of another.
    evidence_schema_revision: str
    idempotency_fingerprint: str
    #: The Run's own salt for every Resource handle and cursor it mints; a secret, so
    #: it never appears in a repr or a log line that prints one.
    resource_identity: str = field(repr=False)
    #: The Plan the Run was accepted with, pinned at the door: nothing about it is decided after.
    agent_run_plan: AgentRunPlan
    run_connection_bindings: tuple[RunConnectionBinding, ...] = ()
    #: The enabled Connections this Run pins for on-demand resources and attributed
    #: server guidance; secret-free, and empty when nothing is enabled.
    connection_surface: tuple[ConnectionSurface, ...] = ()
    workspaces: tuple[str, ...] = ()
    history: tuple[Mapping[str, Any], ...] = ()
    episodic_summary: str = ""
    retrieval: RetrievalOptions = RetrievalOptions()
    filters: Mapping[str, Any] | None = None
    semantic_highlights: bool = False
    links: tuple[LinkReference, ...] = ()
    attachments: tuple[AttachmentReference, ...] = ()
    #: Earlier conversation uploads this run may read but never sends as a
    #: current-turn image; they point at artifacts an earlier run already stored.
    history_attachments: tuple[AttachmentReference, ...] = ()
    image_descriptions: tuple[str, ...] = ()
    #: Canonical Agent Session and selected Lane pinned at acceptance.
    agent_session_id: str = ""
    agent_lane_id: str = "main"
    source_lane_id: str | None = None
    #: The accepted resource manifest.
    resource_manifest: tuple[Mapping[str, Any], ...] = ()
    parent_run_id: str | None = None
    continuation_kind: str | None = None
    #: The goal identity of a goal round, carried through accepted input and the durable envelope.
    goal_id: str | None = None
    goal_revision: int | None = None
    goal_round: int | None = None
    requested_skill: str | None = None
    #: The caller's own agent effort for this run, when one was chosen.
    effort: AnswerEffort | None = None
    #: The IANA time zone of whoever the run is for, when known: where its clock line states its start.
    timezone: str | None = None
    #: A run asked to read nothing of the owner's other conversations: it is given no tool that
    #: reaches them and no message sent to its own, so it does not depend on what came before.
    independent: bool = False
    #: The highest agent effort this run may run at, as the Runtime Policy stood for its
    #: caller when it was accepted. It is pinned with the run and is no part of what the caller
    #: asked for: the idempotency fingerprint is taken from the request, which never holds it.
    effort_ceiling: AnswerEffort = "max"

    def as_request(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "workspaces": list(self.workspaces),
            "history": [dict(message) for message in self.history],
            "top_k": self.retrieval.top_k,
            "chunk_top_k": self.retrieval.chunk_top_k,
            "federated_rerank": self.retrieval.federated_rerank,
            "filters": dict(self.filters) if self.filters else None,
            "semantic_highlights": self.semantic_highlights,
            "links": [item.as_json() for item in self.links],
            "attachments": [item.as_json() for item in self.attachments],
            "history_attachments": [item.as_json() for item in self.history_attachments],
            "episodic_summary": self.episodic_summary,
            "pinned_models": [item.as_json() for item in self.pinned_models],
            "context_policy_revision": self.context_policy_revision,
            "model_bindings_revision": self.model_bindings_revision,
            "evidence_schema_revision": self.evidence_schema_revision,
            "idempotency_fingerprint": self.idempotency_fingerprint,
            "resource_identity": self.resource_identity,
            "run_connection_bindings": [
                binding.as_json() for binding in self.run_connection_bindings
            ],
            "connection_surface": [surface.as_json() for surface in self.connection_surface],
            "agent_run_plan": self.agent_run_plan.canonical_payload(),
            "image_descriptions": list(self.image_descriptions),
            "agent_session_id": self.agent_session_id,
            "agent_lane_id": self.agent_lane_id,
            "source_lane_id": self.source_lane_id,
            "resource_manifest": [dict(item) for item in self.resource_manifest],
            "parent_run_id": self.parent_run_id,
            "continuation_kind": self.continuation_kind,
            "goal_id": self.goal_id,
            "goal_revision": self.goal_revision,
            "goal_round": self.goal_round,
            "requested_skill": self.requested_skill,
            "effort": self.effort,
            "timezone": self.timezone,
            "independent": self.independent,
            "effort_ceiling": self.effort_ceiling,
        }

    @classmethod
    def from_request(cls, request: Mapping[str, Any]) -> AnswerRunInput:
        attachments = _attachment_references(request.get("attachments"))
        history_attachments = _attachment_references(request.get("history_attachments"))
        links = _link_references(request.get("links"))
        filters = request.get("filters")
        pinned_models = tuple(
            PinnedModelProfile.from_json(item) for item in request.get("pinned_models") or ()
        )
        context_policy_revision = str(request.get("context_policy_revision") or "")
        evidence_schema_revision = str(request.get("evidence_schema_revision") or "")
        idempotency_fingerprint = str(request.get("idempotency_fingerprint") or "")
        plan = request.get("agent_run_plan")
        if not isinstance(plan, Mapping):
            raise ValueError("answer run input is missing its accepted Plan")
        agent_run_plan = AgentRunPlan.from_payload(plan)
        if (
            not pinned_models
            or not context_policy_revision
            or not evidence_schema_revision
            or not idempotency_fingerprint
        ):
            raise ValueError("answer run input is missing pinned model capacity facts")
        effort_ceiling = normalize_answer_effort(request.get("effort_ceiling"))
        if effort_ceiling is None:
            raise ValueError("answer run input is missing its effort ceiling")
        model_bindings_revision = request.get("model_bindings_revision")
        if not isinstance(model_bindings_revision, str) or not model_bindings_revision:
            raise ValueError("answer run input is missing its Model Bindings revision")
        return cls(
            query=str(request.get("query") or ""),
            pinned_models=pinned_models,
            context_policy_revision=context_policy_revision,
            model_bindings_revision=model_bindings_revision,
            evidence_schema_revision=evidence_schema_revision,
            idempotency_fingerprint=idempotency_fingerprint,
            resource_identity=_resource_identity(request.get("resource_identity")),
            agent_run_plan=agent_run_plan,
            run_connection_bindings=decode_connection_bindings(
                request.get("run_connection_bindings", [])
            ),
            connection_surface=decode_connection_surface(request.get("connection_surface", [])),
            workspaces=tuple(str(value) for value in request.get("workspaces") or ()),
            history=tuple(dict(message) for message in request.get("history") or ()),
            episodic_summary=str(request.get("episodic_summary") or ""),
            retrieval=RetrievalOptions(
                top_k=_optional_int(request.get("top_k")),
                chunk_top_k=_optional_int(request.get("chunk_top_k")),
                federated_rerank=bool(request.get("federated_rerank")),
            ),
            filters=dict(filters) if isinstance(filters, Mapping) else None,
            semantic_highlights=bool(request.get("semantic_highlights")),
            links=links,
            attachments=attachments,
            history_attachments=history_attachments,
            image_descriptions=tuple(str(item) for item in request.get("image_descriptions") or ()),
            agent_session_id=str(request.get("agent_session_id") or ""),
            agent_lane_id=str(request.get("agent_lane_id") or "main"),
            source_lane_id=(
                str(request["source_lane_id"]) if request.get("source_lane_id") else None
            ),
            resource_manifest=tuple(dict(item) for item in request.get("resource_manifest") or ()),
            parent_run_id=(str(request["parent_run_id"]) if request.get("parent_run_id") else None),
            continuation_kind=(
                str(request["continuation_kind"]) if request.get("continuation_kind") else None
            ),
            goal_id=str(request["goal_id"]) if request.get("goal_id") else None,
            goal_revision=_optional_int(request.get("goal_revision")),
            goal_round=_optional_int(request.get("goal_round")),
            requested_skill=(
                str(request["requested_skill"]).strip() if request.get("requested_skill") else None
            ),
            effort=normalize_answer_effort(request.get("effort")),
            timezone=_optional_text(request.get("timezone")),
            independent=bool(request.get("independent")),
            effort_ceiling=effort_ceiling,
        )

    @classmethod
    def from_prepared_input(cls, prepared: Mapping[str, Any] | None) -> AnswerRunInput:
        """Decode one durable prepared input into the immutable run input."""
        if prepared is None:
            raise RunExecutionError(
                "run_execution_failed", "Answer run has no prepared input to execute."
            )
        return cls.from_request(prepared)


def model_reasoning_settings(settings: ModelSettings) -> dict[str, Any]:
    """Secret-free request levels, including auth-aware complete-role inheritance."""
    return {"ordinary": settings.reasoning, "agentic": settings.effective_agentic_reasoning}


def _pinned_reasoning_settings(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"ordinary", "agentic"}:
        raise ValueError("invalid pinned reasoning settings")
    settings = ModelSettings(
        model="pinned", reasoning=value["ordinary"], agentic_reasoning=value["agentic"]
    )
    return model_reasoning_settings(settings)


def pinned_model_selectors(pins: tuple[PinnedModelProfile, ...]) -> tuple[ChatModelSelector, ...]:
    roles = {item.role for item in pins}
    selectors = CHAT_MODEL_SELECTORS
    if len(pins) != len(selectors) or roles != set(selectors):
        raise IncompatibleActiveRunError(
            "answer run does not contain the complete pinned model role set"
        )
    if any(item.reasoning_settings is None for item in pins):
        raise IncompatibleActiveRunError("answer run is missing pinned model reasoning settings")
    return selectors


def pinned_profiles(pins: tuple[PinnedModelProfile, ...]) -> dict[ChatModelSelector, ModelProfile]:
    """The capacity profile each model role was accepted with. Capacity is recalculated from these
    facts for each segment, so a change to the catalogue does not strand a replayable Run."""
    by_role = {item.role: item for item in pins}
    return {role: by_role[role].profile for role in pinned_model_selectors(pins)}


def pin_model_profiles(
    bindings: Bindings, profiles: Mapping[ChatModelSelector, ModelProfile]
) -> tuple[PinnedModelProfile, ...]:
    """What a Run is accepted with of each chat role's model, under one revision."""
    return tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=model_invocation_fingerprint(bindings.options(role)),
            profile=profiles[role],
            reasoning_settings=model_reasoning_settings(bindings.options(role)),
        )
        for role in CHAT_MODEL_SELECTORS
    )


def child_model_guidance(
    pins: tuple[PinnedModelProfile, ...], *, effort_ceiling: AnswerEffort
) -> str:
    """Describe accepted endpoint facts, never a live catalogue on recovery.

    The ceiling the Run was accepted under is one of those facts. The text is pinned with the
    Run's Agent Plan, so acceptance and execution both render it here, from the same pins and
    the same ceiling. ``max`` is no ceiling and adds nothing.
    """
    intents = {
        "query": "preferred strongest reasoning tier: hardest research, planning, evidence adjudication and final review",
        "default": "general-purpose tier below query: ordinary analysis, synthesis, drafting and routine review",
        "extract": "routine extraction, normalization and structured work",
        "keyword": "lightweight keywords, labels and query rewriting",
        "vlm": "visual evidence, images, charts and document pages; not inherently cheap or fast",
    }
    lines = [
        "Model selectors are recommendations, not task categories or permissions; objectives are unrestricted. query is the default selector. Effective configured capabilities follow (tiers are intent, not guarantees):"
    ]
    for pin in pins:
        profile = pin.profile
        reasoning = (pin.reasoning_settings or {}).get("agentic")
        resolved = resolve_reasoning(profile.reasoning, reasoning)
        lines.append(
            f"{pin.role}: {intents[pin.role]}; model={pin.fingerprint.model}; images={profile.supports_images}; context_tokens={profile.context_window_tokens}; agentic_reasoning_request={reasoning or 'provider default'}; agentic_reasoning_effective={resolved.effective if resolved else 'provider default'}."
        )
    if effort_ceiling != "max":
        lines.append(
            f"This Run's effort ceiling is {effort_ceiling}: the agentic_reasoning values listed are what each role is configured with, and a sub-agent runs at no higher than {effort_ceiling}, except a role that sets its own reasoning options."
        )
    lines.append(
        "Reasoning max is a configured request level, not a universal capability guarantee. Image support follows the effective profile, not the vlm label. All selectors use the supported tool-calling wrapper; provider rejection is explicit."
    )
    return "\n".join(lines)


def validate_active_answer_input(prepared: Mapping[str, Any]) -> None:
    """Require one active Answer input to remain executable by this release.

    What it was accepted with is all it needs: the models it runs on are the Model Bindings
    revision it pinned, so a change to the deployment's models does not touch it (ADR 0127).
    """
    try:
        run_input = AnswerRunInput.from_prepared_input(prepared)
    except (AttributeError, KeyError, TypeError, ValueError, RunExecutionError) as exc:
        raise IncompatibleActiveRunError(
            "active answer runs use an incompatible durable input schema; "
            "start a new Run with the current configuration"
        ) from exc
    pinned_model_selectors(run_input.pinned_models)
    if run_input.context_policy_revision != CONTEXT_POLICY_REVISION:
        raise IncompatibleActiveRunError(
            "active answer runs use another context policy revision; "
            "start a new Run with the current configuration"
        )
    if run_input.evidence_schema_revision != EVIDENCE_SCHEMA_REVISION:
        raise IncompatibleActiveRunError(
            "active answer runs hold Evidence in another schema revision; "
            "start a new Run with the current configuration"
        )


def _attachment_references(value: Any) -> tuple[AttachmentReference, ...]:
    return tuple(
        AttachmentReference(
            digest=str(item["digest"]),
            filename=str(item["filename"]),
            mime_type=str(item["mime_type"]),
            ordinal=int(item["ordinal"]),
            byte_size=int(item.get("byte_size") or 0),
        )
        for item in value or ()
    )


def _link_references(value: Any) -> tuple[LinkReference, ...]:
    return tuple(
        LinkReference(
            url=str(item["url"]),
            filename=(str(item["filename"]) if item.get("filename") else None),
            ordinal=int(item["ordinal"]),
            mime_type=(str(item["mime_type"]) if item.get("mime_type") else None),
        )
        for item in value or ()
    )


def _reasoning_profile_from_json(value: Any) -> ReasoningProfile | None:
    if value is None:
        return None
    required = {"format", "levels"}
    if not isinstance(value, Mapping):
        raise ValueError("pinned reasoning profile has an invalid shape")
    keys = set(value)
    if not required <= keys or not keys <= required | {"best_effort"}:
        raise ValueError("pinned reasoning profile has an invalid shape")
    best_effort = value.get("best_effort", False)
    if type(best_effort) is not bool:
        raise ValueError("pinned reasoning profile best_effort must be a boolean")
    raw_levels = value.get("levels")
    if not isinstance(raw_levels, Mapping) or set(raw_levels) != set(REASONING_LEVELS):
        raise ValueError("pinned reasoning profile requires every explicit level")
    levels: dict[str, str | None] = {}
    for level in REASONING_LEVELS:
        raw = raw_levels[level]
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"pinned reasoning level {level} must be a string or null")
        levels[level] = raw
    parsed_levels = ReasoningLevels(**levels)  # type: ignore[arg-type]
    if best_effort:
        return ReasoningProfile.unverified(
            format=str(value["format"]),
            levels=parsed_levels,
        )
    return ReasoningProfile(format=str(value["format"]), levels=parsed_levels)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_text(value: Any) -> str | None:
    """A stored text field, or None where it holds none. Its value was checked when it was written."""
    return str(value) if value else None


__all__ = [
    "AnswerRunInput",
    "AnswerRunRequest",
    "AttachmentReference",
    "build_current_answer_resources",
    "in_memory_attachment_loader",
    "LinkReference",
    "new_resource_identity",
    "PinnedModelProfile",
    "pinned_profiles",
    "ResourceInput",
    "validate_active_answer_input",
]
