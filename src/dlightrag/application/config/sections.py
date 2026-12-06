# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Self-contained configuration for dlightrag.

Configuration sources (highest → lowest precedence):
    1. Constructor arguments (when used as library)
    2. Environment variables (DLIGHTRAG_ prefix)
    3. .env file (secrets + deployment-only overrides)
    4. config.yaml (structured app settings)
    5. Default values

Configuration only holds validated settings. Turning them into connections, TLS
contexts, or LightRAG's environment variables belongs to the adapters that use
them, so constructing a configuration never mutates the process environment.
"""

import json
import math
import os
import re
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, DotEnvSettingsSource, NoDecode, SettingsConfigDict

from dlightrag.application.access.control import ACTION_PRESETS, unknown_action_patterns
from dlightrag.application.config.yaml_source import Yaml12ConfigSettingsSource
from dlightrag.application.connections.policy import ConnectionPolicy
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.settings import (
    FrozenSettings,
    ModelsSettings,
    ServiceUrl,
    freeze_settings_value,
    thaw_settings_value,
)
from dlightrag.engine.ai.telemetry import hides_secret_value, is_secret_key
from dlightrag.engine.rag.workspace.settings import RERANK_DEADLINE_SECONDS, CorpusSettings
from dlightrag.engine.rag.workspace.workspaces import (
    normalize_workspace,
    require_canonical_workspace_id,
)

type ServiceRole = Literal["writer", "reader"]

_YAML_FILE = "config.yaml"
_ENV_FILE = ".env"
_LOCAL_MCP_ALLOWED_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
_LOCAL_MCP_ALLOWED_ORIGINS = [
    "http://127.0.0.1:*",
    "http://localhost:*",
    "http://[::1]:*",
]
_LOCAL_API_HOSTS = {"127.0.0.1", "localhost", "::1"}
#: The HTTP client's names, and the operator's trace-export key that the host tool
#: `scripts/export_traces.py` reads from the same .env (ADR 0044), share the reserved
#: namespace without being settings; the process environment and a .env shared with them may
#: carry them. Test suites and Compose-only inputs never join them: they use their own names.
_AUXILIARY_ENV_NAMES = frozenset(
    {
        "DLIGHTRAG_API_TOKEN",
        "DLIGHTRAG_API_URL",
        "DLIGHTRAG_CLIENT_TIMEOUT",
        "DLIGHTRAG_EXPORT_KEY",
    }
)


def _is_auxiliary_env_name(name: str) -> bool:
    return name.upper() in _AUXILIARY_ENV_NAMES


#: The variables ADR 0127 retired: which endpoint, key and model each role calls, and the Web search
#: keys and chain orders, are Model Connections and Model Bindings in PostgreSQL now. Their section
#: is still a setting, so the generic gates would only say that `models.chat` is not permitted.
RETIRED_ENV_ROOTS = tuple(
    f"DLIGHTRAG_{path}"
    for path in (
        "MODELS__CHAT",
        "MODELS__EMBEDDING",
        "MODELS__RERANK",
        "MODELS__CATALOGUE",
        "ANSWER__WEB_SOURCES",
    )
)


def retired_variable_names(names: Iterable[str]) -> list[str]:
    """The names among ``names`` that are a retired root or one of its nested variables, upper-cased
    and sorted: ``DLIGHTRAG_MODELS__CHAT`` itself (a JSON value) as well as
    ``DLIGHTRAG_MODELS__CHAT__DEFAULT__API_KEY``, and nothing that merely starts with the same letters."""
    return sorted(
        {
            name.upper()
            for name in names
            if any(
                name.upper() == root or name.upper().startswith(f"{root}__")
                for root in RETIRED_ENV_ROOTS
            )
        }
    )


def _refuse_retired_names(names: Iterable[str]) -> None:
    """Refuse a variable ADR 0127 retired, naming it and where its value goes now."""
    if retired := retired_variable_names(names):
        raise ValueError(
            f"Retired DlightRAG environment variables: {retired}. Model and Web search "
            "endpoints, keys and roles are Model Connections and Model Bindings in the database "
            "now: write them in one `dlightrag-models apply` document and remove these "
            "(docs/operations.md, Moving to Model Connections)"
        )


def _drop_auxiliary_dotenv_names(source: DotEnvSettingsSource) -> None:
    """Let a .env shared with clients carry their names; they are not settings.

    Only this source is filtered: constructor values and config.yaml keep rejecting
    unknown keys.
    """
    source.env_vars = {
        name: value for name, value in source.env_vars.items() if not _is_auxiliary_env_name(name)
    }


PostgresSSLMode = Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"]


def _validate_oauth_endpoint_url(value: str, field_name: str) -> None:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError(f"{field_name} must be an absolute HTTP(S) URL")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{field_name} must not include query or fragment components")
    if parsed.scheme != "https" and parsed.hostname not in _LOCAL_API_HOSTS:
        raise ValueError(f"{field_name} must use HTTPS except on loopback")


def _find_env_file() -> Path | None:
    """Locate .env in the current working directory only."""
    candidate = Path(_ENV_FILE)
    return candidate if candidate.is_file() else None


def _find_yaml_config() -> Path | None:
    """Locate config.yaml in the current working directory."""
    cwd = Path(_YAML_FILE)
    if cwd.is_file():
        return cwd
    return None


class CitationHighlightConfig(BaseModel):
    """Optional semantic highlighting for cited source snippets."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    enabled: bool = True
    timeout: float = Field(default=10.0, gt=0)
    max_concurrency: int = Field(default=8, ge=1)
    batch_size: int = Field(default=8, ge=1)
    max_input_chars: int = Field(default=4096, ge=1)
    cache_size: int = Field(default=500, ge=1)


class CitationsConfig(BaseModel):
    """Citation validation and UI enrichment configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    highlights: CitationHighlightConfig = Field(default_factory=CitationHighlightConfig)


class AnswerConfig(BaseModel):
    """Final answer generation controls."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    max_attachments: int = Field(
        default=6,
        ge=0,
        description="Maximum answer attachments admitted per request.",
    )
    max_attachment_bytes: int = Field(
        default=100 * 1024 * 1024,
        ge=1,
        description="Maximum bytes accepted for a single answer attachment (100 MiB).",
    )
    max_total_attachment_bytes: int = Field(
        default=128 * 1024 * 1024,
        ge=1,
        description="Maximum total bytes accepted across all answer attachments (128 MiB).",
    )
    max_images: int = Field(
        default=12,
        ge=0,
        description="Maximum current and retrieved image blocks sent to the answer LLM.",
    )
    lineage_adoption: bool = Field(
        default=True,
        description=(
            "Let a Run adopt a Resource an earlier Run on the same Agent Session "
            "registered, on first use, by reusing that Run's stored conversion view."
        ),
    )

    # Vision support is runtime Answer state, not config. Users do not set it
    # in config.yaml; the startup probe records it on Application health.
    image_max_bytes: int = Field(
        default=3_000_000,
        ge=1,
        description="Maximum compressed binary bytes per answer image.",
    )
    image_max_total_bytes: int = Field(
        default=24_000_000,
        ge=1,
        description="Maximum total compressed binary image bytes per answer request.",
    )
    image_max_px: int = Field(
        default=1536,
        ge=1,
        description="Maximum image long edge sent to the answer LLM.",
    )
    image_max_pixels: int = Field(
        default=40_000_000,
        ge=1,
        description="Maximum decoded source pixels accepted for answer and Web images.",
    )
    image_min_px: int = Field(
        default=1024,
        ge=1,
        description="Minimum long edge preserved before skipping oversized answer images.",
    )
    image_quality: int = Field(
        default=89,
        ge=1,
        le=95,
        description="Initial JPEG quality for answer LLM image previews.",
    )
    image_min_quality: int = Field(
        default=79,
        ge=1,
        le=95,
        description="Minimum JPEG quality before skipping oversized answer images.",
    )


class LaneRuntimeConfig(BaseModel):
    """Per-lane local workers and deployment-wide nonterminal admission limit."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    worker_concurrency: int = Field(ge=1)
    max_nonterminal_runs: int = Field(ge=1)


class RuntimeConfig(BaseModel):
    """Operation-neutral durable RunRuntime admission and retention."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    query: LaneRuntimeConfig = LaneRuntimeConfig(
        worker_concurrency=16,
        max_nonterminal_runs=30_000,
    )
    corpus_mutation: LaneRuntimeConfig = LaneRuntimeConfig(
        worker_concurrency=2,
        max_nonterminal_runs=1_000,
    )
    run_retention_days: int = Field(
        default=365,
        ge=1,
        description=(
            "Retention floor for terminal Answer Runs and their event logs, "
            "counted from finished_at; top-level Retrieval uses seven days. "
            "Also the retention clock for memory: superseded profile history "
            "is purged after the same span. A conversation whose last turn's "
            "Run ages out becomes empty and is then reclaimed."
        ),
    )


class ArtifactPublicationConfig(BaseModel):
    """Independent Agent workspace, publication, and browser-preview budgets."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    max_artifacts: int = Field(default=20, ge=1)
    max_file_bytes: int = Field(default=30 * 1024 * 1024, ge=1)
    max_total_bytes: int = Field(default=100 * 1024 * 1024, ge=1)
    workspace_max_bytes: int = Field(
        default=1024 * 1024 * 1024,
        ge=1,
        le=5 * 1024 * 1024 * 1024,
    )
    preview_image_max_pixels: int = Field(default=16_000_000, ge=1)
    preview_image_max_edge: int = Field(default=4096, ge=1)
    original_image_max_pixels: int = Field(default=64_000_000, ge=1)
    original_image_max_edge: int = Field(default=8000, ge=1)
    active_html_max_bytes: int = Field(default=20 * 1024 * 1024, ge=1)


class SessionNotesConfig(BaseModel):
    """Bounds on the durable memory one Agent Session keeps.

    Memory belongs to the Session (ADR 0022), so these bound the Session's notes
    plane rather than any Run's workspace: a note outlives the Run that wrote it, and
    the plane stays small enough to be memory rather than a second transcript. A note
    that does not fit is refused for that note alone — never truncated, never evicted.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    max_count: int = Field(
        default=64,
        ge=1,
        le=1_024,
        description=(
            "How many notes one Agent Session's plane holds. The compaction summary "
            "names at most eight of them, so a larger plane keeps memory that later "
            "turns can still read with read(path=...) without spending prompt budget."
        ),
    )
    max_bytes: int = Field(
        default=256 * 1024,
        ge=1_024,
        le=16 * 1024 * 1024,
        description=(
            "Total bytes one Agent Session's notes may hold. A note larger than this "
            "whole budget can never be remembered: it is refused by name on the Run's "
            "trace and stays in the Run's own working copy."
        ),
    )


class MemoryConsolidationConfig(BaseModel):
    """The Session Memory Pass (ADR 0045): a Session's conversation, consolidated into memory.

    After a successful Answer Run the pass reads the Session's own user and assistant
    turns past its watermark, however few, and asks the query role's model, at the
    reasoning level set here, what is worth remembering across conversations. Text
    longer than one model call takes is read in several calls within the same pass.
    Each owner's Profile Memory switch still governs that owner; this switch governs
    the deployment.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    enabled: bool = Field(
        default=True,
        description="Whether this deployment consolidates Sessions into Profile Memory.",
    )
    max_batch_tokens: int = Field(
        default=40_000,
        ge=1,
        description=(
            "The most estimated tokens of new user and assistant text one model call is "
            "fed; a longer conversation is read in several calls, in order, within one pass."
        ),
    )
    session_record_limit: int = Field(
        default=5,
        ge=1,
        le=50,
        description=(
            "The most records one model call of a Session Memory Pass may add, across every "
            "kind; a pass that reads a long conversation in several calls gives each its own "
            "allowance. Updating or fusing records the owner already holds never counts "
            "against it."
        ),
    )
    reasoning: ReasoningLevel = Field(
        default="low",
        description=(
            "The reasoning level the pass asks of the query role's model, whatever levels "
            "that role sets for its own work; the model profile clamps a level it does "
            "not support."
        ),
    )


class AgentBrowserLiveBudgetConfig(BaseModel):
    """What one watcher of a Run's browser may cost.

    The frame rate is a ceiling, never a pace: frames come from the page's own screencast,
    which encodes when the page changes and nothing when it does not. One budget serves the
    whole session whoever drives; a session whose viewers cannot keep up steps itself down
    from these numbers rather than being configured with a second, cheaper set.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    frames_per_second: float = Field(
        default=24.0,
        gt=0,
        le=60,
        description="The most frames one watcher is sent per second.",
    )
    max_width: int = Field(
        default=1280,
        ge=320,
        le=3840,
        description="The widest frame the browser encodes; the page's aspect ratio is kept.",
    )
    jpeg_quality: int = Field(
        default=70,
        ge=10,
        le=95,
        description="The JPEG quality every frame is encoded with.",
    )


class AgentBrowserLiveConfig(BaseModel):
    """The live preview and co-drive of the browser a Run already leases (ADR 0032).

    A live session only exists while somebody is watching it, so these bounds are what one
    watcher may cost: frames come from the page's own screencast, are encoded once, and are
    delivered to every watcher at one budget, whoever drives. There is no idle rate: an
    unchanged page produces no frame. Who holds the driving seat is authority over the page
    rather than an allowance of frames, so it changes nothing here.

    Twenty-four frames is what a co-drive is meant to feel like, and it is a ceiling the
    mechanism reaches: measured through the real frames socket on the bundled pool, a page
    repainting every 50 ms arrives at 93–97 % of the budget in force, 22.6 fps under this
    one, and what limits a stream at this rate is bytes rather than frames
    (``docs/configuration.md`` has the table). A page the browser cannot encode that fast is
    served more slowly, never with a frame it did not produce.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    budget: AgentBrowserLiveBudgetConfig = Field(
        default_factory=AgentBrowserLiveBudgetConfig,
        description="What one watcher costs while the session can deliver it.",
    )
    session_seconds: float = Field(
        default=1800.0,
        gt=0,
        le=14400,
        description=(
            "The hard cap on one live session, however it is used. Reaching it ends the "
            "session; the browser stays the Run's."
        ),
    )
    control_idle_seconds: float = Field(
        default=90.0,
        gt=0,
        le=3600,
        description=(
            "How long a person may hold control of the page without touching it before it "
            "goes back to the agent, so a forgotten handover cannot strand the Run."
        ),
    )


class AgentBrowserConfig(BaseModel):
    """The Agent Browser pool (ADR 0032): Research renders and drives pages in a browser it leases.

    No endpoint means no Agent Browser. The endpoints and the proxy are Compose Service
    names, so ``docker-compose.yml`` binds them (ADR 0006) and ``config.yaml`` leaves
    them unset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    endpoints: tuple[ServiceUrl, ...] = Field(
        default=(),
        description=(
            "One Playwright run-server WebSocket URL per pool container; each serves one "
            "Run at a time. Empty disables the Agent Browser."
        ),
    )
    egress_proxy: ServiceUrl | None = Field(
        default=None,
        description=(
            "The HTTP proxy every browser launch uses. It is the pool's only way out, so "
            "endpoints require it."
        ),
    )
    headed_endpoints: tuple[ServiceUrl, ...] = Field(
        default=(),
        description=(
            "The pool members that run a headed browser with a display server, as their own "
            "Playwright run-server WebSocket URLs. Empty leases headless browsers alone, and "
            "a Run may then ask for no headed one. Every URL here must also be in endpoints."
        ),
    )
    chromium_sandbox: bool = Field(
        default=True,
        description=(
            "Whether every browser launches inside Chromium's own process sandbox. Whether "
            "a pool host can start it is the operator's to state: a host whose user "
            "namespaces or seccomp profile forbid the sandbox cannot launch any browser "
            "while this is true, and renders fail as unreachable until the host is relaxed "
            "or this is set false. False runs Chromium with --no-sandbox, so the container "
            "and its network are the only isolation."
        ),
    )
    lease_wait_seconds: float = Field(
        default=10.0,
        ge=0,
        le=120,
        description="How long a render waits for a free browser before it reports the pool busy.",
    )
    connect_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120,
        description="How long connecting to one browser may take.",
    )
    navigation_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
        description=(
            "How long a page may take to load, and how long a wait for text, a screenshot, "
            "a capture, or the save of one downloaded file may take."
        ),
    )
    settle_timeout_seconds: float = Field(
        default=5.0,
        ge=0,
        le=60,
        description="How long a loaded page may take to go quiet; a page that never does is read.",
    )
    action_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        le=120,
        description=(
            "How long one element action, one snapshot, or one find may take on a page the "
            "browser tool drives."
        ),
    )
    snapshot_depth: int = Field(
        default=12,
        ge=1,
        le=64,
        description=(
            "How many levels of the page the browser tool's accessibility snapshot shows; "
            "deeper elements keep their refs, and find locates them."
        ),
    )
    idle_release_seconds: float = Field(
        default=30.0,
        ge=0,
        le=600,
        description=(
            "A Run gives its browser back once it has gone this long with no page open and no "
            "render in flight; its next page or render leases one again. 0 releases at once."
        ),
    )
    account_registration: bool = Field(
        default=True,
        description=(
            "Whether the Agent may register new Agent Accounts on third-party sites (ADR 0034). "
            "False withdraws register alone: the Agent still logs in with the accounts its "
            "owner has. An owner's own switch can only turn registration off further."
        ),
    )
    live: AgentBrowserLiveConfig = Field(
        default_factory=AgentBrowserLiveConfig,
        description="The live preview of a Run's browser, and the co-drive that follows it.",
    )

    @field_validator("endpoints", "headed_endpoints")
    @classmethod
    def _websocket_endpoints(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        field = info.field_name
        identities = []
        for endpoint in value:
            try:
                parts = urlsplit(endpoint)
                port = parts.port
            except ValueError:
                raise ValueError(f"{field} must be valid URLs") from None
            if parts.scheme not in {"ws", "wss"} or not parts.hostname:
                raise ValueError(f"{field} must be ws:// or wss:// URLs with a host")
            if parts.query or parts.fragment:
                raise ValueError(f"{field} must not carry a query or a fragment")
            identities.append((parts.scheme, parts.hostname.lower(), port, parts.path or "/"))
        if len(set(identities)) != len(identities):
            raise ValueError(f"{field} must be unique")
        return value

    @field_validator("egress_proxy")
    @classmethod
    def _http_proxy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parts = urlsplit(value)
            _ = parts.port
        except ValueError:
            raise ValueError("egress_proxy must be a valid URL") from None
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("egress_proxy must be an http:// URL with a host")
        if parts.path not in {"", "/"} or parts.query or parts.fragment:
            raise ValueError("egress_proxy must name a host and port only")
        return value

    @model_validator(mode="after")
    def _endpoints_have_a_proxy(self) -> Self:
        if self.endpoints and self.egress_proxy is None:
            raise ValueError("answer.agent.browser.endpoints require egress_proxy")
        if headed := [url for url in self.headed_endpoints if url not in self.endpoints]:
            raise ValueError(
                "answer.agent.browser.headed_endpoints must also be in endpoints: "
                + ", ".join(headed)
            )
        return self

    @property
    def enabled(self) -> bool:
        return bool(self.endpoints)


class AgentMailboxConfig(BaseModel):
    """The Agent Mailbox (ADR 0034): mail to the Agent's mailbox aliases, read from an S3-compatible
    bucket the deployment fills. No bucket means no Agent Mailbox.

    The bucket's layout is the contract: each message whole, as one object, under
    ``<prefix>/<envelope recipient, lower case>/``. How mail gets there is the deployment's.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    endpoint: ServiceUrl | None = Field(
        default=None,
        description="The bucket's S3 endpoint. Unset, AWS S3's own endpoint for the region.",
    )
    region: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "The bucket's region as its endpoint names it, such as us-east-1 on AWS S3 or auto "
            "on Cloudflare R2. Unset, the AWS SDK resolves it as it does for any S3 client."
        ),
    )
    bucket: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$",
        description="The bucket the deployment's mail routing writes to. Unset disables the mailbox.",
    )
    prefix: str = Field(
        default="mail",
        pattern=r"^([A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*)?$",
        description="The key prefix the routing writes under; empty puts alias folders at the root.",
    )
    alias_domain: str | None = Field(
        default=None,
        max_length=253,
        pattern=(r"^([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9][a-z0-9-]{0,61}[a-z0-9]$"),
        description="The domain the Agent's addresses are minted on, which the routing delivers.",
    )
    access_key_id: str | None = Field(default=None, repr=False)
    secret_access_key: str | None = Field(default=None, repr=False)

    @field_validator(
        "endpoint",
        "region",
        "bucket",
        "alias_domain",
        "access_key_id",
        "secret_access_key",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        """A blank variable in ``.env`` is an unset setting."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @model_validator(mode="after")
    def _a_bucket_comes_with_what_reads_it(self) -> Self:
        if self.bucket is None:
            if any(
                (
                    self.endpoint,
                    self.region,
                    self.alias_domain,
                    self.access_key_id,
                    self.secret_access_key,
                )
            ):
                raise ValueError("answer.agent.mailbox settings require bucket")
        elif not (self.alias_domain and self.access_key_id and self.secret_access_key):
            raise ValueError(
                "answer.agent.mailbox.bucket requires alias_domain, access_key_id and "
                "secret_access_key"
            )
        return self

    @property
    def enabled(self) -> bool:
        return self.bucket is not None


#: What a Docker named volume or a Kubernetes claim may be called (OpenSandbox's ``claimName``).
_VOLUME_NAME = r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$"


def _volume_name(value: object) -> object:
    """Refuse a bad volume name with the cause, which is usually the Compose project's name."""
    if isinstance(value, str) and not re.fullmatch(_VOLUME_NAME, value):
        raise ValueError(
            f"volume name {value!r} must be lowercase letters, digits and hyphens; Compose "
            "builds it from the project name, so a project name with an underscore or an "
            "uppercase letter is refused (set COMPOSE_PROJECT_NAME to one with hyphens)"
        )
    return value


_VolumeName = Annotated[str, BeforeValidator(_volume_name)]


class SandboxStorageConfig(BaseModel):
    """Where a Run's sandbox finds the trees the application holds (ADR 0122).

    The sandbox mounts each tree at the same absolute path the application uses, so no path is
    translated. ``volume`` names the Docker volumes the application's own mounts come from, and
    each is mounted by ``subPath`` from the path the application sees it at; ``host`` binds the
    application's own paths, which is the application's host paths when it runs natively.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    backend: Literal["volume", "host"] = Field(
        default="host",
        description=(
            "volume | host. Compose uses volume; a natively running application, whose paths "
            "are the Docker host's, uses host and the server's storage.allowed_host_paths."
        ),
    )
    agentspaces_volume: _VolumeName = Field(
        default="dlightrag-agentspaces",
        pattern=_VOLUME_NAME,
        description="The volume mounted at answer.agent.workspace_root (volume backend).",
    )
    owner_skills_volume: _VolumeName = Field(
        default="dlightrag-owner-skills",
        pattern=_VOLUME_NAME,
        description="The volume mounted at answer.agent.owner_skills_root (volume backend).",
    )
    global_skills_host_path: str | None = Field(
        default=None,
        description=(
            "The Docker host's path of answer.agent.skills_root, which Compose bind-mounts "
            "from the host rather than a volume (volume backend). Unset, the operator-global "
            "Skills are not mounted into a sandbox. The server's storage.allowed_host_paths "
            "must allow it."
        ),
    )

    @field_validator("global_skills_host_path")
    @classmethod
    def _absolute_host_path(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("/"):
            raise ValueError("global_skills_host_path must be an absolute path")
        return value or None


class AgentSandboxConfig(BaseModel):
    """The sandbox service an enabled execution environment runs the Agent's processes in."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    url: ServiceUrl = Field(
        default="http://localhost:8090",
        description="The OpenSandbox server. Compose binds it to the opensandbox service.",
    )
    api_key: str | None = Field(
        default=None,
        repr=False,
        description="The server's API key; a secret, so it stays in .env.",
    )
    image: str = Field(
        default="dlightrag:local",
        min_length=1,
        description=(
            "The sandbox image. It is the application's own image, so the interpreter, the "
            "packages the built-in Skills call and the search tools are the ones the application "
            "ships (ADR 0122)."
        ),
    )
    runtime: Literal["docker", "kubernetes"] = Field(
        default="docker",
        description="The server's runtime, as /health reports it.",
    )
    secure_runtime: Literal["kata"] | None = Field(
        default=None,
        description=(
            "The secure runtime the server is configured with, as /health reports it. Kata is the "
            "only one that works: the server refuses gVisor together with the network policy every "
            "sandbox is created with."
        ),
    )
    storage: SandboxStorageConfig = Field(default_factory=SandboxStorageConfig)
    egress_allow: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        description=(
            "The domains a sandbox may reach under the allowlist egress profile, beside the "
            "non-public floor every profile denies. The profile itself is the sandbox_egress "
            "Runtime Policy."
        ),
    )
    cpu: str = Field(default="1", min_length=1, description="CPU limit of one sandbox.")
    memory: str = Field(default="2Gi", min_length=1, description="Memory limit of one sandbox.")
    ttl_seconds: int = Field(
        default=3600,
        ge=60,
        le=86_400,
        description=(
            "How long a sandbox lives with no process running in it and none called to renew "
            "it. It is the backstop for a Run that dies; it must not exceed the server's "
            "max_sandbox_timeout_seconds."
        ),
    )

    @field_validator("egress_allow", mode="before")
    @classmethod
    def _split_egress_allow(cls, value: Any) -> tuple[str, ...]:
        """Accept the environment's comma-separated run, or a sequence from YAML."""
        if value is None:
            return ()
        if isinstance(value, str):
            value = value.replace("\n", ",").split(",")
        if not isinstance(value, list | tuple):
            raise ValueError("egress_allow must be a comma-separated list of domains")
        return tuple(dict.fromkeys(item.strip().lower() for item in value if item.strip()))


class AgentExecutionConfig(BaseModel):
    """Optional Agent execution: no environment, or one sandbox per Run."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    @field_validator("skills_root", "owner_skills_root")
    @classmethod
    def _validate_skills_roots(cls, value: str | None) -> str | None:
        if value is not None and not Path(value).expanduser().is_absolute():
            raise ValueError("skill roots must be absolute paths when set")
        return value

    execution_environment: Literal["disabled", "sandbox"] = Field(
        default="sandbox",
        description=(
            "disabled | sandbox. Default sandbox runs every Agent process in a sandbox of "
            "the Run's own, which sees its Agent Workspace and the layers capabilities "
            "declare; set disabled to expose no path or Bash tools. There is no mode that "
            "runs an Agent process beside the application."
        ),
    )
    sandbox: AgentSandboxConfig = Field(default_factory=AgentSandboxConfig)
    child_guidance_timeout_seconds: int = Field(
        default=300,
        ge=1,
        le=86_400,
        description="Default expiry for a durable ask_parent request.",
    )
    child_concurrency: int = Field(
        default=16,  # DEFAULT_CHILD_CONCURRENCY, which this layer may not import
        ge=1,
        description=(
            "How many Child Sessions one Run runs at once. Children beyond this wait for a "
            "slot while their roster status already reads running."
        ),
    )
    session_notes: SessionNotesConfig = Field(default_factory=SessionNotesConfig)
    memory_consolidation: MemoryConsolidationConfig = Field(
        default_factory=MemoryConsolidationConfig
    )
    workspace_root: str | None = Field(
        default=None,
        description=(
            "Absolute Agent Workspace root. When execution is enabled and unset, "
            "defaults to ~/.dlightrag/agent_workspaces. Multi-host deployments "
            "must set the same absolute path on every worker."
        ),
    )
    skills_root: str | None = Field(
        default=None,
        description=(
            "Absolute global Agent Skills root. When unset, defaults to "
            "~/.dlightrag/skills. Multi-host deployments must set the same "
            "shared absolute path on every worker."
        ),
    )
    owner_skills_root: str | None = Field(
        default=None,
        description=(
            "Absolute per-owner Agent Skills root. When unset, defaults to "
            "~/.dlightrag/owner_skills. Users publish their own skills here "
            "through the validated publish_skill tool; the global root stays "
            "operator-provisioned and read-only."
        ),
    )
    disabled_builtin_skills: tuple[str, ...] = Field(
        default=(),
        description=(
            "Names of packaged built-in Agent Skills to hide. Global and owner skills "
            "with the same names remain discoverable."
        ),
    )
    publication: ArtifactPublicationConfig = Field(default_factory=ArtifactPublicationConfig)
    connections: ConnectionPolicy = Field(default_factory=ConnectionPolicy)
    browser: AgentBrowserConfig = Field(default_factory=AgentBrowserConfig)
    mailbox: AgentMailboxConfig = Field(default_factory=AgentMailboxConfig)


class WebConversationsConfig(BaseModel):
    """Browser conversation surface; retention follows RuntimeConfig."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    active_html_preview_enabled: bool = Field(
        default=True,
        description="Allow explicit opaque-origin execution of self-contained HTML Artifacts.",
    )


class AccessControlRuleConfig(BaseModel):
    """Map one verified JWT claim value to DlightRAG actions."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    claim: str
    value: str
    workspaces: list[str] = Field(default_factory=lambda: ["*"])
    actions: list[str]

    @field_validator("actions")
    @classmethod
    def _actions_can_match(cls, value: list[str]) -> list[str]:
        """Refuse a pattern that names nothing, which denies its callers in silence.

        An Access Rule matches an Action through a preset, an Action's own name, or
        an Action namespace. Anything else — a mistyped preset, a preset this
        deployment no longer has, a stale action name — matches no Action at all, so
        the rule would grant nothing and no request would say why. The deployment
        fails to start instead.
        """
        unknown = unknown_action_patterns(value)
        if unknown:
            raise ValueError(
                f"actions name no preset or Action: {', '.join(sorted(set(unknown)))}; "
                f"the presets are {', '.join(sorted(ACTION_PRESETS))}, and any other "
                "pattern must be an Action name or an Action namespace such as workspace.*"
            )
        return value


class AccessControlConfig(BaseModel):
    """DlightRAG resource authorization settings.

    Without rules every authenticated caller holds everything; with rules, the
    rules (and each workspace's creator) decide.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    rules: list[AccessControlRuleConfig] = Field(default_factory=list)


def _redact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact values whose keys name secrets (see ``is_secret_key``)."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        if is_secret_key(key):
            result[key] = "***" if hides_secret_value(key, value) else value
        elif isinstance(value, dict):
            result[key] = _redact_dict(value)
        elif isinstance(value, list | tuple):
            result[key] = type(value)(
                _redact_dict(item) if isinstance(item, dict) else item for item in value
            )
        else:
            result[key] = value
    return result


def _mask_hidden_fields(model: BaseModel, data: dict[str, Any]) -> dict[str, Any]:
    """Mask every field a settings model declares ``repr=False`` in its dump."""
    for name, field in type(model).model_fields.items():
        if name not in data:
            continue
        value = getattr(model, name)
        if not field.repr:
            data[name] = "***" if data[name] else data[name]
        elif isinstance(value, BaseModel) and isinstance(data[name], dict):
            data[name] = _mask_hidden_fields(value, data[name])
        elif isinstance(value, tuple | list) and isinstance(data[name], list | tuple):
            data[name] = type(data[name])(
                _mask_hidden_fields(item, dumped)
                if isinstance(item, BaseModel) and isinstance(dumped, dict)
                else dumped
                for item, dumped in zip(value, data[name], strict=False)
            )
    return data


class WebIdentitySettings(BaseModel):
    """Edge-asserted identity source for the Web surface.

    The browser front door already authenticated the human (Cloudflare Access,
    Azure Easy Auth, or AWS Amplify/CloudFront); the Web surface verifies the
    edge credential per request and never renders a login page or issues a
    token of its own. The edge token is verified like an API bearer: each unset
    field below is the API verifier's own (``jwt_issuer``, ``jwt_audience``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    edge: Literal["cloudflare", "azure", "aws"] | None = Field(
        default=None,
        description=(
            "Edge identity provider. None keeps the existing pasted-token Web "
            "login (development/operator hatch)."
        ),
    )
    issuer: ServiceUrl | None = Field(
        default=None,
        description="Edge-token issuer when it differs from jwt_issuer.",
    )
    audience: Annotated[str | list[str] | None, NoDecode] = Field(
        default=None,
        description="Edge-token audience when it differs from jwt_audience (e.g. an AAD client id).",
    )
    jwks_url: ServiceUrl | None = Field(
        default=None,
        description=(
            "Edge-token keys when the issuer's OpenID discovery cannot name them. "
            "Unset, the edge issuer's discovery document does."
        ),
    )

    @field_validator("audience", mode="before")
    @classmethod
    def _normalize_audience(cls, value: Any) -> str | list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if not text.startswith("["):
                return text
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "web_identity.audience string must be a plain audience or a JSON array"
                ) from exc
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
        raise ValueError("web_identity.audience must be a string or a list of strings")


class DeploymentSettings(FrozenSettings):
    service_role: ServiceRole = "writer"
    # The default workspace's display name; `workspace_id` is its canonical id.
    workspace: str = "default"
    working_dir: str = "./dlightrag_storage"
    #: Whether this process takes up active goals when it starts. Goals continue automatically,
    #: so a restart resumes them from the durable row; only the process that serves the Web/API
    #: surface runs the startup scan, and the MCP service sets this false in Compose so two
    #: processes do not scan the same goals at once (ADR 0077).
    goal_recovery: bool = True
    #: Whether this process looks for due Schedules and starts their Runs (ADR 0103). A fire
    #: becomes a Web conversation turn, so only a process that hosts Web conversations runs it
    #: even when this is true; any number of processes may, since the database fences each slot.
    #: The MCP-only service sets this false in Compose, as it does for goal recovery.
    schedules: bool = True

    @field_validator("workspace")
    @classmethod
    def _names_a_canonical_workspace(cls, value: str) -> str:
        require_canonical_workspace_id(normalize_workspace(value))
        return value

    @property
    def workspace_id(self) -> str:
        """The default workspace's canonical id, derived here once for every caller."""
        return normalize_workspace(self.workspace)

    @field_validator("working_dir")
    @classmethod
    def _absolute_working_dir(cls, value: str) -> str:
        return str(Path(value).resolve())

    @property
    def working_dir_path(self) -> Path:
        return Path(self.working_dir)


class SchedulesSettings(FrozenSettings):
    """The bounds a Schedule runs under (ADR 0103): spend guards, failure handling, and the look."""

    min_interval_minutes: int = Field(
        default=60,
        ge=1,
        description="The closest two slots of a recurrence may be; a spend guard, not a technical limit.",
    )
    max_active_per_owner: int = Field(
        default=20, ge=1, description="Active Schedules one owner may hold."
    )
    default_max_tokens_per_day: int = Field(
        default=2_000_000,
        ge=1,
        le=2**63 - 1,
        description="The rolling 24-hour token ceiling a new Schedule starts with.",
    )
    principal_max_age_days: int = Field(
        default=30,
        ge=1,
        description=(
            "How long a signed-in Schedule's stored identity is trusted without its owner "
            "creating, editing or resuming it again."
        ),
    )
    failure_streak: int = Field(
        default=3,
        ge=1,
        description="Consecutive failed or refused Fires that pause a Schedule.",
    )
    fires_kept: int = Field(
        default=200, ge=1, description="Fires of one Schedule kept; older ones are trimmed."
    )
    look_interval_seconds: float = Field(
        default=30.0, gt=0, description="How often a process looks for due Schedules."
    )


DEFAULT_PUSH_ENDPOINT_HOSTS: tuple[str, ...] = (
    "fcm.googleapis.com",
    "updates.push.services.mozilla.com",
    "web.push.apple.com",
    "notify.windows.com",
)


class NoticesPushConfig(FrozenSettings):
    """Web Push security boundary (ADR 0131 Decisions 12 & 13)."""

    endpoint_hosts: tuple[str, ...] = Field(
        default=DEFAULT_PUSH_ENDPOINT_HOSTS,
        description=(
            "Allowed push service hostnames; an endpoint is accepted only on https default port "
            "whose host equals or is a subdomain of one of these."
        ),
    )

    @field_validator("endpoint_hosts", mode="before")
    @classmethod
    def _normalize_endpoint_hosts(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            raw_items = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, (list, tuple)):
            raw_items = [str(item).strip() for item in value]
        else:
            raise ValueError("notices.push.endpoint_hosts must be a list of hostnames")
        normalized: list[str] = []
        for item in raw_items:
            host = item.lower().rstrip(".")
            if (
                not host
                or "://" in host
                or "/" in host
                or ":" in host
                or " " in host
                or host.startswith(".")
                or ".." in host
            ):
                raise ValueError(f"Invalid push endpoint host: {item!r}")
            if host not in normalized:
                normalized.append(host)
        return tuple(normalized)


class NoticesConfig(FrozenSettings):
    """Deployment-level Notices configuration (ADR 0131 Decision 13)."""

    push: NoticesPushConfig = Field(default_factory=NoticesPushConfig)


class PostgresSettings(FrozenSettings):
    host: str = "localhost"
    port: int = Field(default=5432, ge=1, le=65535)
    user: str = "dlightrag"
    password: str = Field(default="dlightrag", repr=False)  # local development default
    database: str = "dlightrag"
    ssl_mode: PostgresSSLMode | None = None
    ssl_cert: str | None = None
    ssl_key: str | None = None
    ssl_root_cert: str | None = None
    ssl_crl: str | None = None
    pool_min_size: int = 2
    pool_max_size: int = 16
    command_timeout: float | None = Field(default=60.0, gt=0)
    acquire_timeout: float = Field(default=30.0, gt=0)
    lightrag_pool_max_size: int = Field(default=16, ge=1)
    session_settings: Mapping[str, str | int | float | bool] = Field(default_factory=dict)
    statement_cache_size: int | None = None
    connection_retries: int = Field(default=10, ge=1, le=100)
    connection_retry_backoff: float = Field(default=3.0, ge=0, le=300)
    connection_retry_backoff_max: float = Field(default=30.0, ge=0, le=600)
    pool_close_timeout: float = Field(default=5.0, ge=0, le=30)

    @field_validator("session_settings", mode="after")
    @classmethod
    def _freeze_session_settings(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return freeze_settings_value(value)

    @field_serializer("session_settings")
    def _serialize_session_settings(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_settings_value(value)


class LightRAGStorageSettings(FrozenSettings):
    """Deployment-static LightRAG storage names and narrow vector bindings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    vector_index_type: Literal["HNSW", "HNSW_HALFVEC", "IVFFLAT", "VCHORDRQ"] = "HNSW_HALFVEC"
    hnsw_m: int = 32
    hnsw_ef_construction: int = 256
    hnsw_ef_search: int = 256
    vector_storage: Literal["PGVectorStorage", "MilvusVectorDBStorage"] = "PGVectorStorage"
    graph_storage: Literal["PGTableGraphStorage"] = "PGTableGraphStorage"
    kv_storage: Literal["PGKVStorage"] = "PGKVStorage"
    doc_status_storage: Literal["PGDocStatusStorage"] = "PGDocStatusStorage"
    milvus_uri: ServiceUrl | None = Field(default=None, repr=False)
    milvus_token: str | None = Field(default=None, repr=False)
    milvus_db_name: str | None = None
    vector_db_kwargs: Mapping[str, Any] = Field(default_factory=dict)

    @field_validator("milvus_uri", "milvus_token", "milvus_db_name", mode="before")
    @classmethod
    def _normalize_optional_milvus_binding(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        return value.strip() or None

    @field_validator("vector_db_kwargs", mode="after")
    @classmethod
    def _freeze_vector_kwargs(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        if len(value) > 16:
            raise ValueError("vector_db_kwargs accepts at most 16 entries")
        normalized: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key).strip()
            if not key or len(key) > 64:
                raise ValueError("vector_db_kwargs keys must contain 1 to 64 characters")
            if any(marker in key.lower() for marker in ("password", "secret", "token", "uri")):
                raise ValueError("vector_db_kwargs must not contain credentials or endpoint URIs")
            if item is not None and not isinstance(item, str | int | float | bool):
                raise ValueError("vector_db_kwargs values must be scalar")
            if isinstance(item, str) and len(item) > 128:
                raise ValueError("vector_db_kwargs string values must not exceed 128 characters")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("vector_db_kwargs numeric values must be finite")
            normalized[key] = item
        if len(json.dumps(normalized, separators=(",", ":"), default=str).encode()) > 4096:
            raise ValueError("vector_db_kwargs exceeds the 4096-byte configuration bound")
        return freeze_settings_value(normalized)

    @model_validator(mode="after")
    def _validate_vector_kwargs(self) -> Self:
        if self.vector_storage != "MilvusVectorDBStorage":
            if any((self.milvus_uri, self.milvus_token, self.milvus_db_name)):
                raise ValueError(
                    "milvus_uri, milvus_token, and milvus_db_name require "
                    "vector_storage='MilvusVectorDBStorage'"
                )
            return self
        supported = {
            "cosine_better_than_threshold",
            "index_type",
            "metric_type",
            "hnsw_m",
            "hnsw_ef_construction",
            "hnsw_ef",
            "sq_type",
            "sq_refine",
            "sq_refine_type",
            "sq_refine_k",
            "ivf_nlist",
            "ivf_nprobe",
        }
        unknown = sorted(set(self.vector_db_kwargs).difference(supported))
        if unknown:
            raise ValueError(
                "Milvus vector_db_kwargs contains unsupported keys: " + ", ".join(unknown)
            )
        return self

    @field_serializer("vector_db_kwargs")
    def _serialize_vector_kwargs(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_settings_value(value)


class StorageSettings(FrozenSettings):
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    lightrag: LightRAGStorageSettings = Field(default_factory=LightRAGStorageSettings)


class AnswerSectionSettings(FrozenSettings):
    generation: AnswerConfig = Field(default_factory=AnswerConfig)
    agent: AgentExecutionConfig = Field(default_factory=AgentExecutionConfig)
    citations: CitationsConfig = Field(default_factory=CitationsConfig)
    conversations: WebConversationsConfig = Field(default_factory=WebConversationsConfig)


type JwtAlgorithm = Literal["HS256", "HS384", "HS512", "RS256", "RS384", "RS512", "ES256"]


class AccessSectionSettings(FrozenSettings):
    auth_mode: Literal["none", "simple", "jwt"] = "none"
    api_token: str | None = Field(default=None, repr=False)
    allow_insecure_no_auth: bool = False
    jwt_verification_key: str | None = Field(default=None, repr=False)
    jwt_jwks_url: ServiceUrl | None = None
    jwt_issuer: ServiceUrl | None = None
    jwt_audience: Annotated[str | tuple[str, ...] | None, NoDecode] = None
    # Pins the signing algorithm. Unset, a published key names its own and
    # jwt_verification_key is HS256.
    jwt_algorithm: JwtAlgorithm | None = None
    # The Web is same-origin and REST/MCP clients are not browsers, so no origin
    # is allowed unless one is named.
    cors_allow_origins: tuple[str, ...] = ()
    web_identity: WebIdentitySettings = Field(default_factory=WebIdentitySettings)
    control: AccessControlConfig = Field(default_factory=AccessControlConfig)

    @field_validator("jwt_audience", mode="before")
    @classmethod
    def _normalize_audience(cls, value: Any) -> str | tuple[str, ...] | None:
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if not text.startswith("["):
                return text
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("jwt_audience must be a plain audience or JSON array") from exc
        if isinstance(value, (list, tuple)):
            items = tuple(str(item).strip() for item in value if str(item).strip())
            return items or None
        raise ValueError("jwt_audience must be a string or sequence of strings")


class ApiInterfaceSettings(FrozenSettings):
    host: str = "127.0.0.1"
    port: int = Field(default=8100, ge=1, le=65535)


class McpInterfaceSettings(FrozenSettings):
    transport: Literal["stdio", "streamable-http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = Field(default=8101, ge=1, le=65535)
    allowed_hosts: tuple[str, ...] = tuple(_LOCAL_MCP_ALLOWED_HOSTS)
    allowed_origins: tuple[str, ...] = tuple(_LOCAL_MCP_ALLOWED_ORIGINS)
    resource_server_url: ServiceUrl | None = None


class InterfacesSettings(FrozenSettings):
    api: ApiInterfaceSettings = Field(default_factory=ApiInterfaceSettings)
    mcp: McpInterfaceSettings = Field(default_factory=McpInterfaceSettings)
    max_upload_size_mb: int = Field(default=512, ge=1)


class TelemetryErasureSettings(FrozenSettings):
    """The delete-capable ClickHouse endpoint an owner erase reaches telemetry through.

    The collector's own user is write-only, so erasing one owner's spans before
    their TTL needs credentials of its own (ADR 0049).
    """

    url: str | None = Field(
        default=None,
        description=(
            "ClickHouse HTTP endpoint of the deployment's own telemetry store, such as "
            "http://clickhouse:8123/. Unset leaves an owner erase unable to reach spans, "
            "which the operator command refuses rather than silently half-erasing."
        ),
    )
    user: str | None = Field(
        default=None, repr=False, description="A user that may run ALTER TABLE ... DELETE."
    )
    password: str | None = Field(default=None, repr=False, description="That user's password.")


class ObservabilitySettings(FrozenSettings):
    """Where telemetry goes, and what identifies the process that sends it.

    There is no switch here: monitoring is always on, and the only keys are
    operational (ADR 0039). A process that names no endpoint starts with no-op
    telemetry and one info line, rather than failing to boot.
    """

    log_level: str = "info"
    # The OTLP/HTTP destination, such as http://otel-collector:4318. The signal
    # path (/v1/traces) is the exporter's to append.
    otlp_endpoint: ServiceUrl | None = None
    # The ingestion credential rides here, never in the URL: DlightRAG sends
    # `authorization`, and ClickStack's ingestion key is the value.
    otlp_headers: dict[str, str] = Field(default_factory=dict, repr=False)
    telemetry_erasure: TelemetryErasureSettings = Field(default_factory=TelemetryErasureSettings)
    # The service.name every span carries; a deployment sets one per process so
    # the service map separates the API from the MCP server and the reader.
    service_name: str = "dlightrag"
    environment: str | None = None
    release: str | None = None
    sample_rate: float = Field(default=1.0, ge=0, le=1)
    timeout: int | None = Field(default=None, ge=1, le=300)
    # The browser channel (RUM, errors, session replay). It exists only where both are set,
    # because a page can send nowhere without a destination and nothing without a key.
    browser_otlp_url: str | None = None
    browser_api_key: str | None = Field(default=None, repr=False)
    # Replay is the one signal whose volume grows with a session rather than with the
    # work in it, so it is the one signal a deployment may sample. Errors and RUM are
    # never sampled: the page decides once per session, and a session the coin flip
    # passed over reports everything except the recording.
    browser_replay_sample_rate: float = Field(default=1.0, ge=0, le=1)


class DlightragConfig(BaseSettings):
    """The ten-section immutable DlightRAG configuration."""

    model_config = SettingsConfigDict(
        env_prefix="DLIGHTRAG_",
        env_nested_delimiter="__",
        nested_model_default_partial_update=True,
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        dotenv_filtering="match_prefix",
        case_sensitive=False,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    def __init__(self, **values: Any) -> None:
        _refuse_retired_names(os.environ)
        allowed = {name.upper() for name in self.__class__.model_fields}
        # Settings read the environment case-insensitively, so the gate does too.
        unknown = sorted(
            key
            for key in os.environ
            if key.upper().startswith("DLIGHTRAG_")
            and not _is_auxiliary_env_name(key)
            and key.upper().removeprefix("DLIGHTRAG_").split("__", 1)[0] not in allowed
        )
        if unknown:
            raise ValueError(f"Unknown DlightRAG environment variables: {unknown}")
        super().__init__(**values)
        # BaseSettings serializes constructor-supplied nested models through its
        # source pipeline. Restore the already-validated canonical instances so
        # explicit-field provenance and object identity survive composition.
        for field_name in self.__class__.model_fields:
            supplied = values.get(field_name)
            if isinstance(supplied, BaseModel):
                object.__setattr__(self, field_name, supplied)

    deployment: DeploymentSettings = Field(default_factory=DeploymentSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    corpus: CorpusSettings = Field(default_factory=CorpusSettings)
    answer: AnswerSectionSettings = Field(default_factory=AnswerSectionSettings)
    runtime: RuntimeConfig = RuntimeConfig()
    schedules: SchedulesSettings = Field(default_factory=SchedulesSettings)
    notices: NoticesConfig = Field(default_factory=NoticesConfig)
    access: AccessSectionSettings = Field(default_factory=AccessSectionSettings)
    interfaces: InterfacesSettings = Field(default_factory=InterfacesSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        if isinstance(dotenv_settings, DotEnvSettingsSource):
            _drop_auxiliary_dotenv_names(dotenv_settings)
            _refuse_retired_names(dotenv_settings.env_vars)
        sources = [init_settings, env_settings, dotenv_settings]
        if (yaml_path := _find_yaml_config()) is not None:
            sources.append(Yaml12ConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        sources.append(file_secret_settings)
        return tuple(sources)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        dumped = _mask_hidden_fields(self, super().model_dump(**kwargs))
        return _redact_dict(dumped)

    def model_dump_json(self, **kwargs: Any) -> str:
        indent = kwargs.pop("indent", None)
        return json.dumps(self.model_dump(**kwargs), default=str, indent=indent)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(f'{k}={v!r}' for k, v in self.model_dump().items())})"

    def __str__(self) -> str:
        return repr(self)

    @model_validator(mode="after")
    def _validate_config(self) -> Self:
        profiles = self.corpus.retrieval.bm25_profiles
        if len({profile.name for profile in profiles}) != len(profiles):
            raise ValueError("bm25_profiles names must be unique")
        if self.corpus.retrieval.bm25_enabled and not any(p.fallback for p in profiles):
            raise ValueError("bm25_profiles must include at least one fallback profile")
        if self.corpus.retrieval.timeout <= RERANK_DEADLINE_SECONDS:
            # Otherwise the run cancels a hanging rerank first, and the breaker sees no failure.
            raise ValueError(
                f"corpus.retrieval.timeout must exceed the {RERANK_DEADLINE_SECONDS}-second "
                "rerank deadline"
            )
        self._validate_auth()
        self._validate_storage_composition()
        return self

    def _validate_storage_composition(self) -> None:
        lightrag = self.storage.lightrag
        if lightrag.vector_storage != "MilvusVectorDBStorage":
            return
        if self.is_reader:
            raise ValueError(
                "service_role='reader' does not support MilvusVectorDBStorage; "
                "use the writer role or PGVectorStorage"
            )
        promotion = self.corpus.promotion
        if promotion.doc_threshold is not None or promotion.chunk_threshold is not None:
            raise ValueError(
                "workspace promotion thresholds require PGVectorStorage and cannot be used "
                "with MilvusVectorDBStorage"
            )

    def _validate_auth(self) -> None:
        access, api, mcp = self.access, self.interfaces.api, self.interfaces.mcp
        if access.auth_mode == "none" and access.api_token:
            raise ValueError("api_token is set; configure auth_mode='simple' explicitly")
        if access.auth_mode == "simple" and not access.api_token:
            raise ValueError("auth_mode='simple' requires api_token")
        if access.auth_mode == "jwt":
            if not (access.jwt_verification_key or access.jwt_jwks_url or access.jwt_issuer):
                raise ValueError("auth_mode='jwt' requires jwt_issuer or jwt_verification_key")
            # Published keys verify any token the issuer signs, so the audience pins ours.
            published = access.jwt_jwks_url or not access.jwt_verification_key
            if published and not (access.jwt_issuer and access.jwt_audience):
                raise ValueError("verifying published keys requires jwt_issuer and jwt_audience")
        web = access.web_identity
        if web.edge:
            if access.auth_mode != "jwt":
                raise ValueError("web_identity.edge requires auth_mode='jwt'")
            if not ((web.issuer or access.jwt_issuer) and (web.audience or access.jwt_audience)):
                raise ValueError("web_identity.edge requires an issuer and an audience")
        if mcp.resource_server_url:
            if access.auth_mode != "jwt" or mcp.transport != "streamable-http":
                raise ValueError("mcp.resource_server_url requires JWT and streamable-http")
            if not access.jwt_issuer:
                raise ValueError("mcp.resource_server_url requires jwt_issuer")
            _validate_oauth_endpoint_url(mcp.resource_server_url, "mcp.resource_server_url")
            _validate_oauth_endpoint_url(access.jwt_issuer, "jwt_issuer")
        insecure = []
        if api.host not in _LOCAL_API_HOSTS:
            insecure.append(f"REST host={api.host}")
        if mcp.transport == "streamable-http" and mcp.host not in _LOCAL_API_HOSTS:
            insecure.append(f"MCP host={mcp.host}")
        if access.auth_mode == "none" and insecure:
            if not access.allow_insecure_no_auth:
                raise ValueError("auth_mode='none' with non-loopback listeners is refused")
            warnings.warn(
                "auth_mode='none' on non-loopback listeners (allow_insecure_no_auth=true)",
                stacklevel=2,
            )
        if access.auth_mode != "none" and access.cors_allow_origins == ("*",):
            warnings.warn(
                "auth_mode is enabled but wildcard CORS rejects credentials", stacklevel=2
            )
        if access.control.rules and access.auth_mode != "jwt":
            raise ValueError("access.control.rules require auth_mode='jwt'")

    @property
    def working_dir_path(self) -> Path:
        return Path(self.deployment.working_dir)

    @property
    def input_dir_path(self) -> Path:
        """Where operators place local sources, per workspace; DlightRAG only reads it."""
        return self.working_dir_path / "inputs"

    @property
    def corpus_dir_path(self) -> Path:
        """This service's own corpus files and Run stages: LightRAG's ``INPUT_DIR``."""
        return self.working_dir_path / "corpus"

    @property
    def is_reader(self) -> bool:
        return self.deployment.service_role == "reader"

    @property
    def max_upload_batch_bytes(self) -> int:
        return self.interfaces.max_upload_size_mb * 1024 * 1024

    @property
    def parser_rules(self) -> str:
        return self.corpus.parser_rules
