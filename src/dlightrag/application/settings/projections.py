# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Map root Pydantic configuration into provider-neutral AI settings."""

from collections.abc import Callable
from pathlib import Path

from dlightrag.application.access.authentication import (
    AuthenticationSettings,
)
from dlightrag.application.access.control import (
    AccessRule,
    AccessSettings,
)
from dlightrag.application.answer.capabilities import (
    AnswerCapabilitySettings,
    AnswerImagePolicySettings,
)
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.resources.images import MAX_QUERY_IMAGES
from dlightrag.application.answer.resources.resolver import AnswerResourceSettings
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.corpus_admin.service import CorpusAdminSettings
from dlightrag.application.retrieval.service import RetrievalSettings
from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserSettings,
)
from dlightrag.engine.agent.run.agent_browser.live import (
    LivePreviewBudget,
    LivePreviewSettings,
)
from dlightrag.engine.rag.workspace.settings import RagSettings
from dlightrag.engine.rag.workspace.workspaces import normalize_workspace


def access_settings(config: DlightragConfig) -> AccessSettings:
    """Snapshot root authorization configuration into immutable Access settings."""
    return AccessSettings(
        rules=tuple(
            AccessRule(
                claim=rule.claim,
                value=rule.value,
                workspaces=tuple(
                    workspace if workspace == "*" else normalize_workspace(workspace)
                    for workspace in rule.workspaces
                ),
                actions=tuple(rule.actions),
            )
            for rule in config.access.control.rules
        ),
    )


def authentication_settings(
    config: DlightragConfig,
    *,
    audience: str | None = None,
) -> AuthenticationSettings:
    """Snapshot root bearer configuration into immutable Access settings."""
    configured_audience = audience if audience is not None else config.access.jwt_audience
    if isinstance(configured_audience, list):
        resolved_audience: str | tuple[str, ...] | None = tuple(configured_audience)
    else:
        resolved_audience = configured_audience
    return AuthenticationSettings(
        mode=config.access.auth_mode,
        api_token=config.access.api_token,
        jwt_verification_key=config.access.jwt_verification_key,
        jwt_jwks_url=config.access.jwt_jwks_url,
        jwt_issuer=config.access.jwt_issuer,
        jwt_audience=resolved_audience,
        jwt_algorithm=config.access.jwt_algorithm,
    )


def web_identity_settings(config: DlightragConfig) -> AuthenticationSettings:
    """The verifier for the Web's edge token: the API's, field by field, unless named.

    An edge token is verified against published keys only; a Web issuer of its
    own publishes its own, found through its discovery document.
    """
    access = config.access
    web = access.web_identity
    audience = web.audience or access.jwt_audience
    return AuthenticationSettings(
        mode="jwt",
        jwt_issuer=web.issuer or access.jwt_issuer,
        jwt_audience=tuple(audience) if isinstance(audience, list) else audience,
        jwt_jwks_url=web.jwks_url or (access.jwt_jwks_url if web.issuer is None else None),
    )


def answer_capability_settings(config: DlightragConfig) -> AnswerCapabilitySettings:
    """Snapshot root Answer capability and image policy configuration."""
    answer = config.answer.generation
    return AnswerCapabilitySettings(
        images=AnswerImagePolicySettings(
            max_images=int(answer.max_images),
            max_total_bytes=answer.image_max_total_bytes,
            max_bytes_per_image=answer.image_max_bytes,
            max_pixels=answer.image_max_pixels,
            max_px=answer.image_max_px,
            min_px=answer.image_min_px,
            quality=answer.image_quality,
            min_quality=answer.image_min_quality,
        ),
    )


def semantic_highlight_settings(config: DlightragConfig) -> SemanticHighlightSettings:
    """Snapshot root semantic highlight configuration into Answer settings."""
    highlights = config.answer.citations.highlights
    return SemanticHighlightSettings(
        enabled=highlights.enabled,
        timeout=highlights.timeout,
        max_concurrency=highlights.max_concurrency,
        batch_size=highlights.batch_size,
        max_input_chars=highlights.max_input_chars,
        cache_size=highlights.cache_size,
    )


def agent_browser_settings(config: DlightragConfig) -> AgentBrowserSettings | None:
    """Snapshot the deployment's Agent Browser, or None when none is configured."""
    browser = config.answer.agent.browser
    # Endpoints require the proxy, so a browser with the one has the other.
    if not browser.enabled or browser.egress_proxy is None:
        return None
    return AgentBrowserSettings(
        endpoints=browser.endpoints,
        headed_endpoints=browser.headed_endpoints,
        egress_proxy=browser.egress_proxy,
        chromium_sandbox=browser.chromium_sandbox,
        connect_timeout_seconds=browser.connect_timeout_seconds,
        lease_wait_seconds=browser.lease_wait_seconds,
        navigation_timeout_seconds=browser.navigation_timeout_seconds,
        settle_timeout_seconds=browser.settle_timeout_seconds,
        action_timeout_seconds=browser.action_timeout_seconds,
        snapshot_depth=browser.snapshot_depth,
        # A download is admitted under the bound of any fetched Resource.
        max_download_bytes=config.answer.generation.max_attachment_bytes,
        idle_release_seconds=browser.idle_release_seconds,
    )


def live_preview_settings(config: DlightragConfig) -> LivePreviewSettings:
    """Snapshot the one live preview budget of the deployment's Agent Browser."""
    live = config.answer.agent.browser.live
    return LivePreviewSettings(
        budget=LivePreviewBudget(
            frames_per_second=live.budget.frames_per_second,
            max_width=live.budget.max_width,
            jpeg_quality=live.budget.jpeg_quality,
        ),
        session_seconds=live.session_seconds,
        control_idle_seconds=live.control_idle_seconds,
    )


def answer_resource_settings(config: DlightragConfig) -> AnswerResourceSettings:
    """Snapshot Answer attachment and current-image resource limits."""
    answer = config.answer.generation
    return AnswerResourceSettings(
        max_attachments=answer.max_attachments,
        max_attachment_bytes=answer.max_attachment_bytes,
        max_total_attachment_bytes=answer.max_total_attachment_bytes,
        image_max_bytes=answer.image_max_bytes,
        image_max_pixels=answer.image_max_pixels,
    )


def agent_skills_root(config: DlightragConfig) -> Path:
    """Resolve the global Agent Skills root; unset resolves to ~/.dlightrag/skills.

    Mirrors the Agent Workspace default convention. The directory is ensured
    eagerly by composition so operators can drop skills in without a restart;
    discovery itself tolerates an absent root.
    """
    configured = config.answer.agent.skills_root
    return Path(configured).expanduser() if configured else Path.home() / ".dlightrag" / "skills"


def owner_skills_root(config: DlightragConfig) -> Path:
    """Resolve the per-owner Agent Skills root; unset resolves to ~/.dlightrag/owner_skills."""
    configured = config.answer.agent.owner_skills_root
    return (
        Path(configured).expanduser() if configured else Path.home() / ".dlightrag" / "owner_skills"
    )


def disabled_builtin_skills(config: DlightragConfig) -> frozenset[str]:
    """Snapshot the administrator's built-in-only Skill suppression list."""
    return frozenset(config.answer.agent.disabled_builtin_skills)


def answer_executor_settings(config: DlightragConfig) -> AnswerExecutorSettings:
    """Snapshot durable Answer execution and Artifact publication policy."""
    from dlightrag.engine.agent.run.published_artifacts import PublicationLimits

    publication = config.answer.agent.publication
    return AnswerExecutorSettings(
        default_top_k=config.corpus.retrieval.top_k,
        default_chunk_top_k=config.corpus.retrieval.chunk_top_k,
        semantic_highlights=semantic_highlight_settings(config),
        publication=PublicationLimits(**publication.model_dump()),
        child_guidance_timeout_seconds=(config.answer.agent.child_guidance_timeout_seconds),
        child_concurrency=config.answer.agent.child_concurrency,
        lineage_adoption=config.answer.generation.lineage_adoption,
    )


def retrieval_settings(config: DlightragConfig) -> RetrievalSettings:
    """Snapshot caller-awaited Retrieval policy."""
    return RetrievalSettings(
        default_top_k=config.corpus.retrieval.top_k,
        default_chunk_top_k=config.corpus.retrieval.chunk_top_k,
        federation_min_chunks_per_workspace=(
            config.corpus.retrieval.federation_min_chunks_per_workspace
        ),
        timeout_seconds=config.corpus.retrieval.timeout,
        query_image_limit=MAX_QUERY_IMAGES,
    )


def corpus_admin_settings(
    config: DlightragConfig, *, default_embedding_model: Callable[[], str]
) -> CorpusAdminSettings:
    """Snapshot root corpus administration policy into immutable settings."""
    return CorpusAdminSettings(
        default_workspace_id=config.deployment.workspace_id,
        default_display_name=config.deployment.workspace,
        default_embedding_model=default_embedding_model,
        read_only=config.is_reader,
    )


def rag_settings(config: DlightragConfig) -> RagSettings:
    """Compose runtime RAG ownership from canonical settings by reference."""
    return RagSettings(
        models=config.models,
        corpus=config.corpus,
        input_root=config.corpus_dir_path,
        read_only=config.is_reader,
    )


__all__ = ["rag_settings"]
