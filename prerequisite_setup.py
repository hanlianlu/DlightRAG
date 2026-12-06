#!/usr/bin/env python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["dlightrag", "dlightrag-memory", "questionary>=2", "rich>=13", "ruamel.yaml>=0.19.1"]
# [tool.uv.sources]
# dlightrag = { path = ".", editable = true }
# dlightrag-memory = { path = "packages/memory", editable = true }
# ///
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""DlightRAG one-command onboarding wizard.

Run with:  uv run prerequisite_setup.py

Module-level imports stay limited to the stdlib so the pure logic is importable
under pytest; ruamel.yaml is imported lazily in the config writer, and
questionary/rich are imported lazily inside the interactive functions.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import fnmatch
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "config.yaml"
ENV_PATH = REPO_ROOT / ".env"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"
MINERU_ENV_PATH = REPO_ROOT / ".env.mineru"
MINERU_ENV_EXAMPLE_PATH = REPO_ROOT / "packages" / "mineru" / ".env.example"
API_READY_URL = "http://localhost:8100/ready"
WEB_URL = "http://localhost:8100/web/"
HEALTH_URL = "http://localhost:8100/health"


DOCLING_EXTERNAL_CHOICE = "Docling external endpoint"
DOCLING_MPS_DEVICE_CHOICE = "Apple Silicon MPS (granite_docling)"
DOCLING_SERVICE_DEFAULT_DEVICE_CHOICE = "CUDA, XPU, or CPU (service default)"


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProviderSpec:
    """Maps a novice-friendly provider name to a Model Connection and a provider of DlightRAG."""

    provider: str  # DlightRAG provider enum value
    base_url: str | None  # the Connection's endpoint; None => the provider's own default
    requires_url: bool = False  # user MUST supply (Azure / Other, tenant-specific)
    requires_key: bool = True
    default_model: str = ""  # "" => no safe default; the user must name the model
    # DeepSeek rejects the json_schema response_format type, so a role on it says json_object.
    structured_output: str | None = None


# LLM roles: openai-compatible => provider "openai" + base_url; else native.
# Azure and "Other" get no default model: the name is the caller's own deployment.
PROVIDERS_LLM: dict[str, ProviderSpec] = {
    "OpenAI": ProviderSpec("openai", None, default_model="gpt-6.2-sol"),
    "DeepSeek": ProviderSpec(
        "openai",
        "https://api.deepseek.com",
        default_model="deepseek-flash",
        structured_output="json_object",
    ),
    "OpenRouter": ProviderSpec(
        "openai", "https://openrouter.ai/api/v1", default_model="google/gemini-4-hydrogen"
    ),
    "Anthropic": ProviderSpec("anthropic", None, default_model="claude-sonnet-5"),
    "Gemini": ProviderSpec("gemini", None, default_model="gemini-4-hydrogen"),
    "Azure OpenAI": ProviderSpec("openai", None, requires_url=True),
    "Other (OpenAI-compatible)": ProviderSpec(
        "openai", None, requires_url=True, requires_key=False
    ),
}

# Embedding providers. Defaults are the current first-class model for each
# wire protocol; Jina v4 remains intentional because v5 does not expose the
# native single-vector text+image fusion DlightRAG's canonical chunk needs. A vendor with a
# host of its own has no base_url here: that is the Connection's default endpoint, which the same
# vendor's LLM or reranker shares, so one account is one Connection.
PROVIDERS_EMBED: dict[str, ProviderSpec] = {
    "Voyage": ProviderSpec("voyage", None, default_model="voyage-multimodal-3.5"),
    "OpenAI": ProviderSpec("openai", None, default_model="text-embedding-3-large"),
    "Gemini": ProviderSpec("gemini", None, default_model="gemini-embedding-2"),
    "Jina": ProviderSpec("jina", None, default_model="jina-embeddings-v4"),
    "Cohere": ProviderSpec("cohere", None, default_model="embed-v4.0"),
    "Azure OpenAI": ProviderSpec("openai", None, requires_url=True),
    "Azure Cohere": ProviderSpec(
        "azure_cohere", None, requires_url=True, default_model="Cohere-embed-v4"
    ),
    "Other (OpenAI-compatible)": ProviderSpec(
        "openai_compatible", None, requires_url=True, requires_key=False
    ),
}

# Known first-class embedding model -> native output dimension.
EMBED_DIMS: dict[str, int] = {
    "voyage-multimodal-3.5": 1024,
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "gemini-embedding-2": 3072,
    "jina-embeddings-v4": 2048,
    "embed-v4.0": 1536,
    "Cohere-embed-v4": 1536,
}

# Rerank menu label -> (strategy, default model). "Reuse my LLM" scores with the default chat model.
RERANK_CHOICES: dict[str, tuple[str, str]] = {
    "Reuse my LLM": ("chat_llm_reranker", ""),
    "Voyage": ("voyage_reranker", "rerank-3-lite"),
    "Jina": ("jina_reranker", ""),
    "Cohere": ("cohere_reranker", ""),
    "Azure Cohere": ("azure_cohere", ""),
}

DEEPSEEK_URL = "https://api.deepseek.com"

# A Model Connection holds at least one key; an endpoint that needs none is given this one.
KEYLESS_KEY = "not-needed"

# The first-start seed (ADR 0127, Decision 9): the document `dlightrag-models apply` reads, with
# the keys inline. The wizard writes it into the application's working directory, which in the
# bundled stack is the Compose volume mounted here; a writer that starts with no Model Bindings
# applies it and deletes it.
SEED_FILE = "model-seed.yaml"
KEYRING_FILE = "connection-keyring.json"
SEED_CONTAINER_PATH = f"/app/dlightrag_storage/{SEED_FILE}"
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
BROWSER_ENDPOINTS_ENV = "DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS"


class SeedDraft:
    """The wizard's model answers, as the seed's Connections, Model Bindings and keys.

    One account at one endpoint is one Connection however many roles use it: the same key for the
    four DeepSeek roles, or for Voyage's embedding and reranker, is entered per role and written
    once.
    """

    def __init__(self) -> None:
        self.bindings: dict = {}
        #: What the MinerU title-aided heading detection calls (the default LLM), or None.
        self.title_aided: dict | None = None
        self._connections: list[dict] = []
        self._secrets: dict[str, list[str]] = {}
        self._identities: dict[tuple[str, str | None, tuple[str, ...]], str] = {}

    def connection(self, label: str, base_url: str | None, keys: Sequence[str]) -> str:
        """The name of the Connection for this account at this endpoint, made if it is new."""
        keys = tuple(keys) or (KEYLESS_KEY,)
        identity = (label, base_url, keys)
        if identity not in self._identities:
            names = {entry["name"] for entry in self._connections}
            name, number = label, 2
            while name in names:
                name, number = f"{label} {number}", number + 1
            self._connections.append({"name": name, **({"base_url": base_url} if base_url else {})})
            self._secrets[name] = list(keys)
            self._identities[identity] = name
        return self._identities[identity]

    @property
    def endpoints(self) -> list[str]:
        """The endpoint of every Connection that has one."""
        return [entry["base_url"] for entry in self._connections if "base_url" in entry]

    def keys_of(self, label: str) -> tuple[str, ...] | None:
        """The keys of the first Connection made for this label, or None."""
        return next((keys for (made, _, keys) in self._identities if made == label), None)

    def chat(
        self, label: str, spec: ProviderSpec, model: str, base_url: str | None, key: str | None
    ) -> dict:
        """One complete chat assignment. Sampling is never written: a provider's default applies,
        and some model APIs refuse a temperature."""
        block = {
            "connection": self.connection(label, base_url or spec.base_url, [key] if key else []),
            "provider": spec.provider,
            "model": model,
        }
        if spec.structured_output is not None:
            block["structured_output"] = spec.structured_output
        return block

    def document(self, *, browser: bool) -> dict:
        """The seed. With an Agent Browser the Extract chain ends in it: nothing appends it."""
        web = self.bindings.get("web", {"search": [], "extract": []})
        extract = [*web["extract"], *([{"adapter": "browser"}] if browser else [])]
        return {
            "connections": self._connections,
            "bindings": {**self.bindings, "web": {"search": web["search"], "extract": extract}},
            "secrets": self._secrets,
        }


# ---------------------------------------------------------------------------
# config.yaml writer (comment-preserving) and .env upsert
# ---------------------------------------------------------------------------
def _yaml():
    from ruamel.yaml import YAML  # lazy: PEP 723 runtime dep / dev-test dep

    y = YAML()  # round-trip mode by default: preserves comments
    y.allow_duplicate_keys = False
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def _load_yaml12(yaml, path: Path):
    """Load one round-trip document and reject an explicit legacy directive."""
    data = yaml.load(path)
    document_version = yaml.doc_infos[0].doc_version if yaml.doc_infos else None
    if document_version is not None and (
        document_version.major,
        document_version.minor,
    ) != (1, 2):
        raise ValueError(f"{path.name} must use YAML 1.2")
    return data


def write_config_yaml(
    path: Path,
    *,
    parser_kind: str | None = None,
    mineru_api_mode: str | None = None,
    docling_endpoint: str | None = None,
    docling_code_formula_preset: str | None = None,
    endpoint_policy: dict | None = None,
) -> None:
    yaml = _yaml()
    data = _load_yaml12(yaml, path)
    answer = data.setdefault("answer", {})
    agent = answer.setdefault("agent", {})
    agent.setdefault("execution_environment", "sandbox")
    agent.setdefault("workspace_root", None)
    if endpoint_policy is not None:
        policy = data.setdefault("models", {}).setdefault("endpoint_policy", {})
        policy.clear()
        policy.update(endpoint_policy)
    if parser_kind is not None:
        if parser_kind not in {"mineru", "docling"}:
            raise ValueError(f"Unsupported parser kind: {parser_kind}")
        corpus = data.setdefault("corpus", {})
        parser = corpus.get("parser")
        if isinstance(parser, dict):
            parser.pop("rules", None)
            if not parser:
                corpus.pop("parser", None)
        sidecars = corpus.setdefault("sidecars", {})
        if parser_kind == "mineru":
            sidecars.pop("docling", None)
            mineru = sidecars.setdefault("mineru", {})
            mineru["api_mode"] = mineru_api_mode or "local"
            if mineru["api_mode"] == "local":
                mineru["local_endpoint"] = "http://host.docker.internal:8210"
            mineru.setdefault("language", "ch")
        else:
            sidecars.pop("mineru", None)
            docling = sidecars.setdefault("docling", {})
            docling["endpoint"] = docling_endpoint or "http://docling:5001"
            docling["code_formula_preset"] = docling_code_formula_preset
    yaml.dump(data, path)


def upsert_env(path: Path, values: dict[str, str], *, remove_keys: tuple[str, ...] = ()) -> None:
    """Insert/replace KEY=value lines; remove requested active keys."""
    remaining = dict(values)
    keys_to_remove = set(remove_keys) - set(remaining)
    lines: list[str] = []
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            key = raw.split("=", 1)[0].strip() if "=" in raw else ""
            if key in keys_to_remove:
                continue
            if key in remaining:
                lines.append(f"{key}={remaining.pop(key)}")
            elif key in values:
                continue
            else:
                lines.append(raw)
    for key, value in remaining.items():
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Backup + validation
# ---------------------------------------------------------------------------
MAX_BACKUPS = 1  # keep only the most recent <file>.bak-<timestamp> per file


def _prune_backups(path: Path, *, keep: int) -> None:
    """Delete all but the newest ``keep`` ``<name>.bak-*`` siblings of ``path``."""
    if keep < 0:
        return
    backups = sorted(path.parent.glob(f"{path.name}.bak-*"), key=lambda p: p.name)
    for old in backups[: len(backups) - keep]:
        old.unlink(missing_ok=True)


def backup_file(path: Path, *, keep: int = MAX_BACKUPS) -> Path | None:
    if not path.exists():
        return None
    stamp = _dt.datetime.now().strftime("%Y%m%d%H%M%S")
    backup = path.with_name(f"{path.name}.bak-{stamp}")
    backup.write_bytes(path.read_bytes())
    _prune_backups(path, keep=keep)
    return backup


def _load_effective_config(config_path: Path, env_path: Path):
    """Load one explicit repository config with normal env-over-dotenv precedence."""
    if config_path.name != "config.yaml":
        raise ValueError("canonical configuration file must be named config.yaml")
    from dlightrag.application.config.loading import load_config

    previous = Path.cwd()
    try:
        os.chdir(config_path.parent)
        return load_config(env_path)
    finally:
        os.chdir(previous)


def validate_config() -> None:
    """Load and validate the exact files written by this wizard."""
    _load_effective_config(CONFIG_PATH, ENV_PATH)


def _restore_file(path: Path, existed: bool, backup: Path | None) -> None:
    if existed:
        if backup is None:
            raise RuntimeError(f"missing rollback backup for {path}")
        path.write_bytes(backup.read_bytes())
    else:
        path.unlink(missing_ok=True)


def _apply_parser_change(
    configure: Callable[[], None],
    *,
    after_validation: Callable[[], None] | None = None,
) -> None:
    """Back up, apply, validate, and fully roll back one parser reconfiguration."""
    snapshots = [
        (path, path.exists(), backup_file(path))
        for path in (CONFIG_PATH, ENV_PATH, MINERU_ENV_PATH)
    ]
    try:
        configure()
        validate_config()
        if after_validation is not None:
            after_validation()
    except Exception:
        for path, existed, backup in snapshots:
            _restore_file(path, existed, backup)
        raise


# ---------------------------------------------------------------------------
# Platform / GPU / WSL2 detection and preflight
# ---------------------------------------------------------------------------
_PROC_VERSION = Path("/proc/version")


@dataclass(frozen=True)
class PlatformInfo:
    os: str  # "macos" | "linux" | "windows"
    arch: str  # "arm64" | "x86_64" | ...
    is_wsl: bool


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    hint: str = ""


def detect_platform() -> PlatformInfo:
    system = platform.system()
    os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(
        system, system.lower()
    )
    is_wsl = False
    if os_name == "linux" and _PROC_VERSION.exists():
        is_wsl = "microsoft" in _PROC_VERSION.read_text(encoding="utf-8", errors="ignore").lower()
    return PlatformInfo(os=os_name, arch=platform.machine().lower(), is_wsl=is_wsl)


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def run_preflight() -> list[Check]:
    info = detect_platform()
    checks: list[Check] = []
    for tool, hint in (
        ("uv", "https://docs.astral.sh/uv/"),
        ("docker", "https://docs.docker.com/get-docker/"),
        ("make", "macOS: xcode-select --install | Debian: apt-get install make"),
    ):
        checks.append(Check(tool, shutil.which(tool) is not None, hint))
    if info.os == "windows" and not info.is_wsl:
        checks.append(
            Check(
                "wsl2",
                False,
                "Run this wizard inside WSL2 (Docker Desktop WSL2 backend).",
            )
        )
    return checks


# ---------------------------------------------------------------------------
# MinerU extras + hybrid service-model resolution
# ---------------------------------------------------------------------------
def select_mineru_extras(info: PlatformInfo, *, has_gpu: bool) -> str:
    if info.os == "macos" and info.arch in ("arm64", "aarch64"):
        return "core,mlx"
    if has_gpu:
        return "core,vllm"
    return "core"


def resolve_service_model(info: PlatformInfo, *, systemd_available: bool) -> str:
    """Hybrid: background where a first-class mechanism exists, else foreground."""
    if info.os == "macos":
        return "launchd"
    if info.os == "linux" and systemd_available:
        return "systemd-user"
    return "foreground"


def systemd_user_available() -> bool:
    if shutil.which("systemctl") is None:
        return False
    result = subprocess.run(
        ["systemctl", "--user", "is-system-running"],  # noqa: S607 - fixed argv on PATH
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 or "running" in result.stdout or "degraded" in result.stdout


# ---------------------------------------------------------------------------
# MinerU parser: official cloud vs local install + hybrid background service
# ---------------------------------------------------------------------------
def configure_mineru_official(token: str) -> None:
    write_config_yaml(CONFIG_PATH, parser_kind="mineru", mineru_api_mode="official")
    upsert_env(
        ENV_PATH,
        {"DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN": token},
        remove_keys=("COMPOSE_PROFILES",),
    )


def configure_mineru_local_env(extras: str, *, title_aided: dict | None = None) -> None:
    if not MINERU_ENV_PATH.exists() and MINERU_ENV_EXAMPLE_PATH.exists():
        MINERU_ENV_PATH.write_bytes(MINERU_ENV_EXAMPLE_PATH.read_bytes())
    values = {"MINERU_INSTALL_EXTRAS": extras}
    remove_keys = ()
    if title_aided:
        values["MINERU_TITLE_AIDED_ENABLE"] = "true"
        values["MINERU_TITLE_AIDED_API_KEY"] = title_aided["api_key"]
        values["MINERU_TITLE_AIDED_BASE_URL"] = title_aided["base_url"]
        values["MINERU_TITLE_AIDED_MODEL"] = title_aided["model"]
    else:
        values["MINERU_TITLE_AIDED_ENABLE"] = "false"
        remove_keys = (
            "MINERU_TITLE_AIDED_API_KEY",
            "MINERU_TITLE_AIDED_BASE_URL",
            "MINERU_TITLE_AIDED_MODEL",
            "MINERU_TITLE_AIDED_ENABLE_THINKING",
        )
    upsert_env(MINERU_ENV_PATH, values, remove_keys=remove_keys)
    write_config_yaml(CONFIG_PATH, parser_kind="mineru", mineru_api_mode="local")
    upsert_env(
        ENV_PATH,
        {},
        remove_keys=(
            "COMPOSE_PROFILES",
            "DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN",
        ),
    )


def configure_docling(
    endpoint: str,
    *,
    bundled: bool,
    code_formula_preset: str | None = "granite_docling",
) -> None:
    write_config_yaml(
        CONFIG_PATH,
        parser_kind="docling",
        docling_endpoint=endpoint,
        docling_code_formula_preset=None if bundled else code_formula_preset,
    )
    values = {"COMPOSE_PROFILES": "docling"} if bundled else {}
    remove_keys = (
        ("DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN",)
        if bundled
        else (
            "COMPOSE_PROFILES",
            "DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN",
        )
    )
    upsert_env(ENV_PATH, values, remove_keys=remove_keys)


def build_mineru_local_commands(service_model: str) -> list[list[str]]:
    cmds: list[list[str]] = [["make", "mineru-install"], ["make", "mineru-title-aided"]]
    if service_model in ("launchd", "systemd-user"):
        cmds.append(["make", "mineru-service-install"])
    return cmds


def _default_runner(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)  # noqa: S603 - fixed make/docker/uv argv


def _note_foreground_mineru() -> None:
    from rich.console import Console

    Console().print(
        "[yellow]No background service available.[/yellow] Start MinerU in another "
        "terminal with:  make mineru-api"
    )


def run_parser_step(
    prompter: Prompter,
    info: PlatformInfo,
    *,
    has_gpu: bool,
    llm_title_aided: dict | None = None,
    runner=_default_runner,
    require_confirm: bool = False,
) -> str | None:
    choice = prompter.select(
        "Document parser",
        [
            "MinerU local",
            "MinerU official cloud API",
            DOCLING_EXTERNAL_CHOICE,
            "Docling bundled (Compose)",
        ],
    )
    if choice == "MinerU official cloud API":
        token = _ask_required(lambda: prompter.password("MinerU API token (required)"))
        if require_confirm and not prompter.confirm(PARSER_OVERWRITE_CONFIRM, default=False):
            return None
        _apply_parser_change(lambda: configure_mineru_official(token))
        return "mineru"

    if choice in {"Docling bundled (Compose)", DOCLING_EXTERNAL_CHOICE}:
        endpoint = "http://docling:5001"
        code_formula_preset = None
        if choice == DOCLING_EXTERNAL_CHOICE:
            endpoint = _ask_required(
                lambda: prompter.text(
                    "Docling endpoint (required)",
                    default="http://host.docker.internal:5001",
                )
            )
            device = prompter.select(
                "Docling service device",
                [DOCLING_MPS_DEVICE_CHOICE, DOCLING_SERVICE_DEFAULT_DEVICE_CHOICE],
            )
            if device == DOCLING_MPS_DEVICE_CHOICE:
                code_formula_preset = "granite_docling"
        if require_confirm and not prompter.confirm(PARSER_OVERWRITE_CONFIRM, default=False):
            return None
        bundled = choice == "Docling bundled (Compose)"
        _apply_parser_change(
            lambda: configure_docling(
                endpoint,
                bundled=bundled,
                code_formula_preset=code_formula_preset,
            )
        )
        return "docling" if bundled else "external"

    extras = select_mineru_extras(info, has_gpu=has_gpu)
    title_aided = None
    if (
        llm_title_aided
        and llm_title_aided.get("base_url")
        and prompter.confirm("Improve heading detection with your LLM (title-aided)?", default=True)
    ):
        title_aided = llm_title_aided
    # Confirm AFTER collecting choices, right before overwriting existing settings.
    if require_confirm and not prompter.confirm(PARSER_OVERWRITE_CONFIRM, default=False):
        return None
    service_model = resolve_service_model(info, systemd_available=systemd_user_available())

    def configure_and_install() -> None:
        configure_mineru_local_env(extras, title_aided=title_aided)

    def install() -> None:
        for cmd in build_mineru_local_commands(service_model):
            runner(cmd)

    _apply_parser_change(configure_and_install, after_validation=install)
    if service_model == "foreground":
        _note_foreground_mineru()
    return "mineru"


# ---------------------------------------------------------------------------
# Interactive Models step (thin shell over the pure logic above)
# ---------------------------------------------------------------------------
class Prompter:
    """Minimal prompt surface; the questionary impl is created lazily in main()."""

    def select(self, message: str, choices: list[str]) -> str:
        raise NotImplementedError

    def text(self, message: str, default: str = "") -> str:
        raise NotImplementedError

    def password(self, message: str) -> str:
        raise NotImplementedError

    def confirm(self, message: str, default: bool = False) -> bool:
        raise NotImplementedError


def _ask_required(ask: Callable[[], str]) -> str:
    while True:
        value = ask().strip()
        if value:
            return value


def _ask_web_keys(prompter: Prompter, label: str) -> list[str]:
    """One provider's interchangeable keys as a comma-separated run; at least one is required.

    The pool is what the provider rotates over; the ordered chain falls through to the next
    provider only once every key in it has refused.
    """
    while True:
        raw = prompter.password(
            f"{label} API keys, comma-separated (required) · {label} API 密钥（逗号分隔，必填）"
        )
        keys = list(dict.fromkeys(key.strip() for key in raw.replace("\n", ",").split(",")))
        keys = [key for key in keys if key]
        if keys:
            return keys


_THIS_MACHINE = frozenset({"localhost", "127.0.0.1", "::1"})
CONTAINER_HOST = "host.docker.internal"


def _localize_endpoint(prompter: Prompter, url: str) -> str:
    """The service runs in a container, where ``localhost`` is the container itself: offer the name
    that reaches this machine from it."""
    parts = urlsplit(url)
    if parts.hostname not in _THIS_MACHINE:
        return url
    port = f":{parts.port}" if parts.port else ""
    rewritten = parts._replace(netloc=f"{CONTAINER_HOST}{port}").geturl()
    if prompter.confirm(
        f"{url} is this machine, which the service cannot reach as localhost from its container. "
        f"Use {rewritten} instead? · 服务在容器内，localhost 指向容器自身，改用 {CONTAINER_HOST}？",
        default=True,
    ):
        return rewritten
    return url


def _ask_model(
    prompter: Prompter, providers: dict[str, ProviderSpec], role_label: str
) -> tuple[str, str, str | None, str | None]:
    name = prompter.select(f"{role_label} provider", list(providers))
    spec = providers[name]
    model = _ask_required(
        lambda: prompter.text(f"{role_label} model name (required)", default=spec.default_model)
    )
    if spec.requires_url:
        base_url = _ask_required(
            lambda: prompter.text(f"{role_label} base URL (required for {name})")
        )
    else:
        base_url = prompter.text(f"{role_label} base URL", default=spec.base_url or "")
    if base_url:
        base_url = _localize_endpoint(prompter, base_url)
    if spec.requires_key:
        key = _ask_required(lambda: prompter.password(f"{role_label} API key (required)"))
    else:
        key = prompter.password(f"{role_label} API key (optional)").strip() or None
    return name, model, (base_url or None), key


def run_models_step(prompter: Prompter) -> SeedDraft:
    """Ask for the models and draft the seed. Nothing is written: the seed is staged once every
    step has answered (see ``stage_seed``)."""
    from rich.console import Console

    console = Console()
    console.print(
        "[dim]Provider = API protocol (openai / anthropic / gemini). Pick your vendor below — "
        "DeepSeek, OpenRouter, Azure, etc. map to the OpenAI-compatible protocol automatically.[/dim]"
    )
    console.print(SEED_NOTE)

    mode = prompter.select(MODEL_MODE_PROMPT, MODEL_MODE_CHOICES)
    draft = SeedDraft()

    name, model, base_url, key = _ask_model(prompter, PROVIDERS_LLM, "LLM")
    default = draft.chat(name, PROVIDERS_LLM[name], model, base_url, key)
    roles: dict[str, dict | str] = {role: "inherit" for role in ROLES}
    if mode == MODEL_MODE_CUSTOM:
        for role in ("extract", "keyword"):
            rn, rm, rurl, rk = _ask_model(prompter, PROVIDERS_LLM, f"{role} LLM")
            roles[role] = draft.chat(rn, PROVIDERS_LLM[rn], rm, rurl, rk)
    draft.title_aided = {
        "api_key": key,
        "base_url": base_url or PROVIDERS_LLM[name].base_url,
        "model": model,
    }

    console.print(EMBEDDING_MODALITY_NOTE)
    ename, emodel, ebase, ekey = _ask_model(prompter, PROVIDERS_EMBED, "Embedding")
    dim = EMBED_DIMS.get(emodel) or int(prompter.text("Embedding dimension (dim)", default="1024"))
    espec = PROVIDERS_EMBED[ename]
    embedding = {
        "connection": draft.connection(ename, ebase or espec.base_url, [ekey] if ekey else []),
        "provider": espec.provider,
        "model": emodel,
        "dim": dim,
    }

    rerank: dict = {"enabled": True, "strategy": "chat_llm_reranker", "scorer": "inherit"}
    if mode == MODEL_MODE_CUSTOM:
        choice = prompter.select("Reranker", list(RERANK_CHOICES))
        strategy, default_model = RERANK_CHOICES[choice]
        if strategy != "chat_llm_reranker":
            endpoint = None
            if choice == "Azure Cohere":
                endpoint = _ask_required(lambda: prompter.text("Azure Cohere endpoint (required)"))
            rerank_model = _ask_required(
                lambda: prompter.text("Reranker model name (required)", default=default_model)
            )
            rerank_key = _ask_required(lambda: prompter.password("Reranker API key (required)"))
            rerank = {
                "enabled": True,
                "strategy": strategy,
                "connection": draft.connection(choice, endpoint, [rerank_key]),
                "model": rerank_model,
            }

    draft.bindings = {
        "chat": {"default": default, "roles": roles},
        "embedding": embedding,
        "rerank": rerank,
        "web": {"search": [], "extract": []},
    }
    return draft


def run_web_research_step(prompter: Prompter, draft: SeedDraft, *, optional: bool) -> bool:
    """Add the Web Search and Extract chains to the draft. A provider's keys are checked by the
    live check the seed passes when the service starts, not here."""
    choices = ([WEB_SKIP] if optional else []) + [WEB_EXA, WEB_TAVILY, WEB_BOTH, WEB_DISABLE]
    choice = prompter.select("Web research provider · 网络研究服务", choices)
    if choice == WEB_SKIP:
        return False

    providers: list[str]
    if choice == WEB_DISABLE:
        providers = []
    elif choice == WEB_EXA:
        providers = ["exa"]
    elif choice == WEB_TAVILY:
        providers = ["tavily"]
    else:
        providers = ["exa", "tavily"]

    search_order = list(providers)
    extract_order = list(providers)
    if len(providers) == 2:
        primary = prompter.select(
            "Provider order · 服务顺序",
            [WEB_COMMON_EXA, WEB_COMMON_TAVILY, WEB_INDEPENDENT],
        )
        if primary == WEB_COMMON_TAVILY:
            search_order = extract_order = ["tavily", "exa"]
        elif primary == WEB_INDEPENDENT:
            search_first = prompter.select("Search first · 搜索优先", [WEB_EXA, WEB_TAVILY])
            extract_first = prompter.select("Extract first · 网页提取优先", [WEB_EXA, WEB_TAVILY])
            search_order = [
                search_first.lower(),
                WEB_TAVILY.lower() if search_first == WEB_EXA else WEB_EXA.lower(),
            ]
            extract_order = [
                extract_first.lower(),
                WEB_TAVILY.lower() if extract_first == WEB_EXA else WEB_EXA.lower(),
            ]

    if choice != WEB_DISABLE and prompter.confirm(
        "Add DeepSeek as the last Web search/extract fallback? · "
        "加入 DeepSeek 作为网络搜索/提取的最后一层？",
        default=False,
    ):
        providers.append("deepseek")
        search_order.append("deepseek")
        extract_order.append("deepseek")

    accounts: dict[str, str] = {}
    for provider in ("exa", "tavily"):
        if provider in providers:
            accounts[provider] = draft.connection(
                provider.capitalize(), None, _ask_web_keys(prompter, provider.capitalize())
            )
    if "deepseek" in providers:
        model_keys = draft.keys_of("DeepSeek")
        if model_keys is not None and prompter.confirm(
            "Reuse the DeepSeek model key? · 复用模型的 DeepSeek key？", default=True
        ):
            keys = list(model_keys)
        else:
            keys = _ask_web_keys(prompter, "DeepSeek")
        accounts["deepseek"] = draft.connection("DeepSeek", DEEPSEEK_URL, keys)

    def chain(order: list[str]) -> list[dict]:
        return [{"adapter": name, "connection": accounts[name]} for name in order]

    draft.bindings["web"] = {"search": chain(search_order), "extract": chain(extract_order)}
    return True


def _dotenv_value(path: Path, key: str) -> str | None:
    if not path.exists():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#") or "=" not in raw:
            continue
        candidate, value = raw.split("=", 1)
        if candidate.strip() == key:
            return value
    return None


def _compose_browser_endpoints() -> bool:
    """Whether the Compose file binds a non-empty Agent Browser pool in the application's environment."""
    if not COMPOSE_PATH.exists():
        return False
    for line in COMPOSE_PATH.read_text(encoding="utf-8").splitlines():
        name, _, value = line.strip().partition(":")
        if name == BROWSER_ENDPOINTS_ENV:
            return value.strip().strip("\"'").strip() not in ("", "[]")
    return False


def agent_browser_enabled() -> bool:
    """Whether the deployment has an Agent Browser, which an Extract chain may then end in: the
    bundled Compose stack binds its pool in the application's environment, and a hand-built
    deployment names its endpoints in config.yaml or .env."""
    with contextlib.suppress(Exception):  # an unreadable config only means the Compose file decides
        if _load_effective_config(CONFIG_PATH, ENV_PATH).answer.agent.browser.enabled:
            return True
    return _compose_browser_endpoints()


def _effective_endpoint_policy():
    """The deployment's ``models.endpoint_policy`` as config.yaml and .env state it."""
    from dlightrag.engine.endpoint_policy import EndpointPolicy

    try:
        return _load_effective_config(CONFIG_PATH, ENV_PATH).models.endpoint_policy
    except Exception:  # noqa: BLE001 - an unreadable config is judged by the default policy
        return EndpointPolicy()


def required_endpoint_policy(urls: Sequence[str], current):
    """The smallest widening of ``current`` that admits every URL, as the keys to write under
    ``models.endpoint_policy``, or None where it already does: ``require_https: false`` only for an
    http URL, and the host name of a host the policy refuses as private (the policy matches a host
    name, not ``host:port``)."""
    from dlightrag.engine.endpoint_policy import EndpointPolicy

    def admitted(url: str, allow: list[str], https: bool) -> bool:
        host = urlsplit(url).hostname or ""
        try:
            EndpointPolicy(allow_private_hosts=tuple(allow), require_https=https).admit(url)
        except ValueError:
            return False
        # The container's name for this machine passes the text check, and the service resolves it
        # to a private address before it sends a key.
        return host != CONTAINER_HOST or any(fnmatch.fnmatchcase(host, p.lower()) for p in allow)

    allow, https = list(current.allow_private_hosts), current.require_https
    widened = False
    for url in urls:
        if admitted(url, allow, https):
            continue
        widened = True
        parts = urlsplit(url)
        if parts.scheme == "http":
            https = False
        if not admitted(url, allow, https):
            allow.append(parts.hostname or "")
    if not widened:
        return None
    keys: dict = {"allow_private_hosts": allow}
    if not https:
        keys["require_https"] = False
    return keys


def ensure_endpoint_policy(console, prompter: Prompter, draft: SeedDraft) -> None:
    """Where a Connection's endpoint is http or on a private network, the deployment refuses it
    unless ``models.endpoint_policy`` allows it: say so, and write exactly what the URLs need."""
    needed = required_endpoint_policy(draft.endpoints, _effective_endpoint_policy())
    if needed is None:
        return
    console.print(ENDPOINT_POLICY_NOTE.format(needed=json.dumps(needed)))
    if prompter.confirm("Write this to config.yaml? · 写入 config.yaml？", default=True):
        write_config_yaml(CONFIG_PATH, endpoint_policy=needed)


def validate_seed(document: dict) -> None:
    """Judge the seed as the service will before it is staged (its schema, its keys, and the
    bindings against the engine's own validators); the live check waits for the first start.
    The error names where and never a key."""
    from dlightrag.application.errors import ApplicationError
    from dlightrag.application.model_connections.apply import check_document
    from dlightrag.application.model_connections.document import (
        SeedDocument,
        parse_document,
        parse_secrets,
    )

    try:
        seed = parse_document(SeedDocument, document, what="seed")
        parse_secrets(seed.secrets)
    except ApplicationError as exc:
        raise ValueError(str(exc)) from None
    if problems := check_document(seed):
        raise ValueError("; ".join(f"{item.where}: {item.reason}" for item in problems))
    policy = _effective_endpoint_policy()
    for connection in seed.connections:
        if connection.base_url is None:
            continue
        try:
            policy.admit(connection.base_url)
        except ValueError:
            raise ValueError(
                f"Connection {connection.name!r}: its endpoint is refused by models.endpoint_policy "
                "(http, or a private host, needs it to say so)"
            ) from None


def _stage_runner(command: list[str], text: str) -> None:
    subprocess.run(command, cwd=REPO_ROOT, input=text, text=True, check=True)  # noqa: S603 - fixed argv


def stage_seed(draft: SeedDraft, *, runner=_stage_runner) -> None:
    """Write the seed, owner-only, into the application's working directory (the Compose volume).

    The seed holds keys, so it travels on standard input and never in an argument, is created with
    mode 0600 by the user the service runs as, and is read once: the first writer that starts with
    no Model Bindings applies it and deletes it; where Model Bindings already exist it is deleted
    unread (the database is the configuration from then on).
    """
    document = draft.document(browser=agent_browser_enabled())
    validate_seed(document)
    _prepare_compose()
    runner(
        [
            *docker_compose_run(),
            "-c",
            f"umask 077 && cat > {SEED_CONTAINER_PATH}.tmp && mv {SEED_CONTAINER_PATH}.tmp {SEED_CONTAINER_PATH}",
        ],
        # JSON is YAML 1.2, which the seed loader reads, and needs no quoting of a key.
        json.dumps(document, indent=2) + "\n",
    )


def docker_compose_run(entrypoint: str = "sh") -> list[str]:
    """``docker compose run`` of the application image with ``entrypoint``, no dependency started."""
    return [
        "docker",
        "compose",
        "run",
        "--rm",
        "--no-deps",
        "-T",
        "--entrypoint",
        entrypoint,
        "dlightrag-api",
    ]


APP_IMAGE = "dlightrag:local"


def _capture_runner(command: list[str]) -> str:
    return subprocess.run(  # noqa: S603 - fixed argv
        command, cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout


def models_status(*, runner=_capture_runner) -> dict | None:
    """Where the deployment's models are, read by the application image without a key: the
    ``dlightrag-models status`` answer (``state`` is ``head`` once the database has Model
    Bindings, ``seed`` while only a first-start seed waits, ``none`` before either), or None where
    it cannot be asked. No image yet is no stack, so nothing is built to ask."""
    try:
        runner(["docker", "image", "inspect", APP_IMAGE])
    except Exception:  # noqa: BLE001 - the image is not built: the stack was never started here
        return {"state": "none"}
    try:
        _prepare_compose()
        output = runner([*docker_compose_run("dlightrag-models"), "status"])
        return json.loads(next(line for line in reversed(output.splitlines()) if "{" in line))
    except Exception:  # noqa: BLE001 - docker or the database is down: say nothing is known
        return None


def is_configured(status: dict | None, env_path: Path | None = None) -> bool:
    """Whether models are already set: published in the database, or waiting as a seed. Where the
    stack cannot be asked (it is down), the sandbox key setup writes just before it first launches
    the stack says that setup has been through."""
    if status is not None and status["state"] in ("head", "seed"):
        return True
    if status is not None and status["state"] == "none":
        return False
    value = _dotenv_value(env_path or ENV_PATH, SANDBOX_API_KEY_ENV)
    return bool(value and value.strip().strip("\"'"))


def describe_models(status: dict) -> str:
    """The roles of a status, one line each and no key, for the settings summary."""
    roles = status.get("roles") or {}
    source = {"head": "database", "seed": "pending seed", "none": "not set"}.get(
        status["state"], "unknown: the database does not answer"
    )
    return "\n".join([source, *(f"{role}: {value}" for role, value in roles.items())])


class SetupCancelled(Exception):
    """Raised when the user picks the in-menu Quit option (a clean, non-error exit)."""


QUIT_CHOICE = "✕ Quit · 退出"


# Home menu — shown only when DlightRAG is already configured (see is_configured).
MENU_START = "Start DlightRAG · 启动"
MENU_CHANGE = "Change settings · 修改设置"
MENU_SHOW = "Show settings · 查看设置"
MENU_RESET = "Start over · 重新配置"
HOME_CHOICES = [MENU_SHOW, MENU_START, MENU_CHANGE, MENU_RESET]
HOME_PROMPT = "DlightRAG is already set up — what next? · DlightRAG 已配置，接下来做什么？"

# "Change settings" sub-menu (section-level, per the design).
SEC_MODELS = "Models, API keys & Web research · 模型、密钥与网络研究"
SEC_PARSER = "Document parser · 文档解析器"
SEC_BACK = "← Back · 返回"
CHANGE_CHOICES = [
    SEC_MODELS,
    SEC_PARSER,
    SEC_BACK,
]
CHANGE_PROMPT = "What do you want to change? · 你想修改什么？"

MODEL_MODE_MINIMUM = "Minimum · one LLM + one embedding"
MODEL_MODE_CUSTOM = "Custom · separate extraction/keyword models"
MODEL_MODE_CHOICES = [MODEL_MODE_MINIMUM, MODEL_MODE_CUSTOM]
MODEL_MODE_PROMPT = "Model setup mode · 模型配置模式"
ROLES = ("extract", "keyword", "query", "vlm")

# What the answers become, and where they go on from there.
SEED_NOTE = (
    "[dim]These answers are written as the first-start seed: the service applies them once, when "
    "it starts with no models published, then deletes the file. After that, models, keys and Web "
    "research are changed in Settings → Models or with `dlightrag-models apply`, not here.[/dim]"
)
SEED_STAGED = (
    "Model seed written (owner-only) to the service's working directory; it is applied, and "
    "deleted, when the service starts. · 模型种子已写入服务工作目录，服务启动时应用并删除"
)
MODELS_ELSEWHERE = (
    "Models, API keys and Web research are kept in the database once the service has started: "
    "change them in Settings → Models, or apply a document with `dlightrag-models apply` "
    "(docs/operations.md, Model Configuration). · "
    "模型、密钥与网络研究已存入数据库：请在“设置 → 模型”修改"
)

# Shown before the embedding provider list: the choice silently decides whether
# fused visual retrieval is available at all.
EMBEDDING_MODALITY_NOTE = (
    "[dim]A native-fusion model (Voyage multimodal 3.5, Gemini Embedding 2, "
    "Jina v4, or Cohere Embed v4) upgrades each visual chunk to one canonical "
    "text+image vector. A text-only model still works, but visual evidence is then "
    "retrieved through its VLM description alone.[/dim]"
)

WEB_SKIP = "Skip Web research · 暂不配置"
WEB_EXA = "Exa"
WEB_TAVILY = "Tavily"
WEB_BOTH = "Exa + Tavily"
WEB_DISABLE = "Disable Web research · 停用网络研究"
WEB_COMMON_EXA = "Exa first for Search and Extract"
WEB_COMMON_TAVILY = "Tavily first for Search and Extract"
WEB_INDEPENDENT = "Choose Search and Extract order independently"

PARSER_OVERWRITE_CONFIRM = (
    "Overwrite your current document-parser settings? · 覆盖当前的文档解析器设置？"
)
RESET_WIPE_CONFIRM = (
    "Delete ALL documents you've already added (vectors, graph, files)? The key ring (connection-keyring.json) and a model seed that waits are kept. This cannot be undone. · "
    "删除所有已导入的文档（向量、图谱、文件）？密钥环与待应用的模型种子会保留。此操作不可恢复"
)
START_OVER_APPLY_CONFIRM = (
    "Re-enter settings, and optionally erase ingested data? Models are asked only while the "
    "service has none published. · 重新输入设置，并可清除已导入数据？仅在服务尚无模型时才询问模型"
)
MODELS_KEPT_NOTE = (
    "The database already has models (or cannot be reached to say), so they are not asked "
    "again here: change them in Settings → Models. · 数据库已有模型（或无法查询），此处不再询问"
)
ENDPOINT_POLICY_NOTE = (
    "An endpoint you gave is http or on this machine or a private network, which the "
    "deployment refuses unless models.endpoint_policy allows it. Needed: {needed} · "
    "你给的端点是 http 或内网地址，需要 models.endpoint_policy 允许"
)
# What a newcomer may set next, each where it is documented.
OPTIONAL_FEATURES = (
    "Optional next steps · 可选的后续设置:\n"
    "  • Access before you expose it beyond localhost: docs/security.md#authentication-modes, "
    "docs/configuration.md#access-and-interfaces\n"
    "  • Agent mailbox (S3): docs/operations.md#agent-mailbox\n"
    "  • Observability (OTLP): docs/configuration.md#observability, "
    "docs/operations.md#local-clickstack-observability\n"
    "  • Blob and AWS sources: docs/configuration.md#remote-sources\n"
    "  • The global skills directory: docs/configuration.md#research-agent"
)


def with_quit(choices: list[str]) -> list[str]:
    """Append the Quit sentinel so every menu offers a no-Ctrl+C way out."""
    return [*choices, QUIT_CHOICE]


def check_quit(answer: str) -> str:
    """Turn a Quit selection into a clean SetupCancelled; pass everything else through."""
    if answer == QUIT_CHOICE:
        raise SetupCancelled
    return answer


def _questionary_prompter() -> Prompter:
    import questionary

    # unsafe_ask(): let Ctrl+C / Ctrl+D propagate as KeyboardInterrupt / EOFError
    # (caught once in main) instead of silently returning None and crashing later.
    class _Q(Prompter):
        def select(self, message: str, choices: list[str]) -> str:
            return check_quit(questionary.select(message, choices=with_quit(choices)).unsafe_ask())

        def text(self, message: str, default: str = "") -> str:
            return questionary.text(message, default=default).unsafe_ask()

        def password(self, message: str) -> str:
            return questionary.password(message).unsafe_ask()

        def confirm(self, message: str, default: bool = False) -> bool:
            return questionary.confirm(message, default=default).unsafe_ask()

    return _Q()


# ---------------------------------------------------------------------------
# Docker bring-up + readiness poll
# ---------------------------------------------------------------------------
def docker_up_command(*, profile: str | None = None) -> list[str]:
    command = ["docker", "compose"]
    if profile is not None:
        command.extend(["--profile", profile])
    return [*command, "up", "-d"]


def probe_readiness(url: str, *, opener=None) -> bool:
    import urllib.request

    opener = opener or urllib.request.urlopen
    try:
        with opener(url, timeout=5) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def wait_for_readiness(
    url: str, *, attempts=60, delay=2.0, probe=probe_readiness, sleep=None
) -> bool:
    sleep = sleep or time.sleep
    for i in range(attempts):
        if probe(url):
            return True
        if i < attempts - 1:
            sleep(delay)
    return False


# ---------------------------------------------------------------------------
# Re-run menu: view / change / start over (shown only when already configured)
# ---------------------------------------------------------------------------
def read_config_summary(config_path: Path, env_path: Path, models: dict | None = None) -> dict:
    """Build a display-ready, secret-free summary from effective canonical settings."""
    config = _load_effective_config(config_path, env_path)
    answer = config.answer.generation
    sidecars = config.corpus.sidecars
    if sidecars.active_parser == "mineru":
        parser = {
            "name": "MinerU",
            "detail": sidecars.mineru.api_mode if sidecars.mineru is not None else "local",
        }
    else:
        parser = {
            "name": "Docling",
            "detail": sidecars.docling.endpoint if sidecars.docling is not None else "?",
        }
    return {
        "answer": {
            "max_attachments": answer.max_attachments,
            "max_attachment_bytes": answer.max_attachment_bytes,
            "max_total_attachment_bytes": answer.max_total_attachment_bytes,
            "max_images": answer.max_images,
        },
        "parser": parser,
        "workspace": config.deployment.workspace,
        "models": models,
    }


def render_summary(console, summary: dict) -> None:
    from rich.table import Table

    table = Table(title="Current settings · 当前配置", show_header=False)
    models = summary["models"]
    table.add_row(
        "Models",
        describe_models(models) if models else "unknown: the stack cannot be asked · 无法查询",
    )
    parser = summary["parser"]
    table.add_row("Parser", f"{parser['name']} · {parser['detail']}")
    answer = summary["answer"]
    per_mib = answer["max_attachment_bytes"] // (1024 * 1024)
    total_mib = answer["max_total_attachment_bytes"] // (1024 * 1024)
    table.add_row(
        "Answer attachments",
        f"{answer['max_attachments']} max · ≤ {per_mib} MiB each · ≤ {total_mib} MiB total",
    )
    table.add_row("Answer images", f"{answer['max_images']} max")
    table.add_row("Workspace", summary["workspace"])
    console.print(table)


def _prepare_compose_bind_sources(
    *,
    env_path: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Create operator-owned bind sources before Compose can run as root."""
    env_path = ENV_PATH if env_path is None else env_path
    environment = os.environ if environment is None else environment
    configured = environment.get("COMPOSE_GLOBAL_SKILLS_DIR") or _dotenv_value(
        env_path, "COMPOSE_GLOBAL_SKILLS_DIR"
    )
    raw_path = configured.strip() if configured else ""
    if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in {'"', "'"}:
        raw_path = raw_path[1:-1]
    if raw_path:
        path = Path(os.path.expandvars(raw_path)).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
    else:
        path = Path.home() / ".dlightrag" / "skills"
    path.mkdir(parents=True, exist_ok=True)
    return path.absolute()


SANDBOX_API_KEY_ENV = "DLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY"


def ensure_sandbox_api_key(env_path: Path | None = None) -> bool:
    """Write a random sandbox service API key into .env unless one is set; True when written.

    Compose refuses to start the sandbox service without it. An existing value is never replaced,
    and the key is never printed.
    """
    env_path = ENV_PATH if env_path is None else env_path
    current = _dotenv_value(env_path, SANDBOX_API_KEY_ENV)
    if current is not None and current.strip().strip("\"'"):
        return False
    upsert_env(env_path, {SANDBOX_API_KEY_ENV: secrets.token_hex(32)})
    return True


POSTGRES_PASSWORD_ENV = "DLIGHTRAG_STORAGE__POSTGRES__PASSWORD"  # noqa: S105 - a variable name
LEGACY_POSTGRES_PASSWORD = "dlightrag"  # noqa: S105 - the old documented default
PG_DATA_VOLUME = "postgres_data"


def compose_project_name(
    env_path: Path | None = None, environment: Mapping[str, str] | None = None
) -> str:
    """The Compose project the stack runs under: ``COMPOSE_PROJECT_NAME``, else the checkout's folder."""
    environment = os.environ if environment is None else environment
    named = environment.get("COMPOSE_PROJECT_NAME") or _dotenv_value(
        ENV_PATH if env_path is None else env_path, "COMPOSE_PROJECT_NAME"
    )
    return re.sub(r"[^a-z0-9_-]", "", (named or REPO_ROOT.name).strip().strip("\"'").lower())


def _volume_exists(name: str) -> bool:
    result = subprocess.run(  # noqa: S603 - fixed argv
        ["docker", "volume", "inspect", name],  # noqa: S607 - docker on PATH
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def ensure_postgres_password(
    env_path: Path | None = None, *, volume_exists: Callable[[str], bool] = _volume_exists
) -> str | None:
    """Compose refuses to start without ``DLIGHTRAG_STORAGE__POSTGRES__PASSWORD``. Where it is
    unset, a database volume that exists was initialised with the old default, which is written
    back (and returned as a note to say); a fresh checkout gets a random password. A value that is
    set is never replaced, and no password is ever printed."""
    env_path = ENV_PATH if env_path is None else env_path
    current = _dotenv_value(env_path, POSTGRES_PASSWORD_ENV)
    if current is not None and current.strip().strip("\"'"):
        return None
    if volume_exists(f"{compose_project_name(env_path)}_{PG_DATA_VOLUME}"):
        upsert_env(env_path, {POSTGRES_PASSWORD_ENV: LEGACY_POSTGRES_PASSWORD})
        return (
            "The existing database keeps the password it was created with: .env now says "
            f"{POSTGRES_PASSWORD_ENV}={LEGACY_POSTGRES_PASSWORD}. Change it in the database "
            "first, then here. · 已有数据库沿用原密码，写入 .env"
        )
    upsert_env(env_path, {POSTGRES_PASSWORD_ENV: secrets.token_hex(32)})
    return None


def _prepare_compose(
    *, say: Callable[[str], None] = print, volume_exists: Callable[[str], bool] = _volume_exists
) -> None:
    """Everything ``docker compose`` refuses to run without, before any invocation of it: .env from
    its template, the sandbox service's key, the PostgreSQL password, and the bind sources a missing
    host path would fail on. Idempotent; a value that is set is never replaced."""
    _ensure_env_file()
    ensure_sandbox_api_key()
    if note := ensure_postgres_password(volume_exists=volume_exists):
        say(note)
    _prepare_compose_bind_sources()


def docker_recreate_writers_command(*, profile: str | None = None) -> list[str]:
    """Recreate the services that apply a first-start seed when they start: a re-staged seed is read
    only by a writer that starts, and ``up -d`` leaves a running one alone."""
    command = ["docker", "compose"]
    if profile is not None:
        command.extend(["--profile", profile])
    return [*command, "up", "-d", "--force-recreate", *WRITER_SERVICES]


WRITER_SERVICES = ("dlightrag-api", "dlightrag-mcp")


def _bring_up_stack(console, *, profile: str | None = None, recreate_writers: bool = False) -> int:
    console.print("Starting DlightRAG + PostgreSQL… · 正在启动…")
    try:
        _prepare_compose(say=console.print)
        if recreate_writers:
            _default_runner(docker_recreate_writers_command(profile=profile))
        _default_runner(docker_up_command(profile=profile))
    except Exception as exc:
        console.print(f"[red]docker compose up failed:[/red] {exc}")
        return 1
    if wait_for_readiness(API_READY_URL):
        console.print(f"[green]Ready![/green] Open [link={WEB_URL}]{WEB_URL}[/link] · 已就绪")
        _report_models(console)
    else:
        console.print(
            f"[yellow]Not ready yet — check `docker compose ps`, then open[/yellow] {WEB_URL}"
        )
    return 0


def read_health_models(url: str = HEALTH_URL) -> dict | None:
    """The ``models`` object of ``/health`` (open to anyone who reaches the port), or None."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - the local /health
            body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
    except Exception:  # noqa: BLE001 - nothing answers: nothing is reported
        return None
    try:
        models = json.loads(body).get("models")
    except ValueError, AttributeError:
        return None
    return models if isinstance(models, dict) else None


_MODEL_STATE_NOTES = {
    "unconfigured": "No models are set yet: open Settings → Models. · 尚未设置模型",
    "unreadable": (
        "The published models are in a form this release cannot read: publish them again in "
        "Settings → Models. · 已发布的模型当前版本无法读取，请重新发布"
    ),
    "sealed_unreadable": (
        "The models are set, but the key ring cannot open a Connection's keys: restore the ring "
        "(docs/operations.md, Backup) or enter the keys again in Settings → Models. · 密钥环无法打开密钥"
    ),
    "embedding_mismatch": (
        "The models are set, but the embedding cannot serve an existing workspace: rebuild its "
        "vectors (docs/operations.md, Offline Vector Storage Rebuild). · 嵌入模型与已有数据不一致"
    ),
}


def _report_models(console, *, health=read_health_models) -> None:
    """Say how the models stand from ``/health``, which the service itself answers: whether the seed
    was applied, or what it failed at. The reason is in the writer's log, never in the report."""
    found = health()
    if found is None:
        return
    state = found.get("state")
    if state == "ready":
        console.print(f"[green]Models are set[/green] ({found.get('revision')}). · 模型已就绪")
    elif state == "seed_failed":
        where = ", ".join(
            f"{item.get('where')} ({item.get('step')})" for item in found.get("failures") or ()
        )
        console.print(
            f"[yellow]The model seed was not applied:[/yellow] it stays in place because it failed "
            f"at {where}. Why is in `docker compose logs dlightrag-api`; see {HEALTH_URL} and "
            "Settings → Models, or re-enter it with 'Start over'. · 种子未应用，见日志、/health 与设置"
        )
    elif note := _MODEL_STATE_NOTES.get(str(state)):
        console.print(f"[yellow]{note}[/yellow]")


def _ensure_env_file() -> None:
    """Compose reads .env, so one exists from the template before the stack or the seed does."""
    if not ENV_PATH.exists() and ENV_EXAMPLE_PATH.exists():
        ENV_PATH.write_bytes(ENV_EXAMPLE_PATH.read_bytes())


def _stage_or_say(console, prompter: Prompter, draft: SeedDraft) -> bool:
    """Allow the endpoints the answers need, stage the seed and make the writers read it."""
    try:
        ensure_endpoint_policy(console, prompter, draft)
        stage_seed(draft)
    except Exception as exc:  # noqa: BLE001 - say what failed, never what the seed holds
        console.print(f"[red]Could not write the model seed:[/red] {type(exc).__name__}: {exc}")
        return False
    console.print(SEED_STAGED)
    return True


def run_first_time_setup(
    console,
    prompter: Prompter,
    info: PlatformInfo,
    *,
    launch: bool = True,
    models: bool = True,
) -> int | None:
    """Everything a newcomer must set. ``models`` is False where the database has models already,
    so a seed would only be deleted."""
    draft = run_models_step(prompter) if models else None
    _ensure_env_file()
    parser_mode = run_parser_step(
        prompter,
        info,
        has_gpu=has_nvidia_gpu(),
        llm_title_aided=draft.title_aided if draft else None,
    )
    if draft is not None:
        run_web_research_step(prompter, draft, optional=True)
    if draft is not None and not _stage_or_say(console, prompter, draft):
        return 1
    if not launch:
        return 0
    rc = _bring_up_stack(
        console,
        profile="docling" if parser_mode == "docling" else None,
        recreate_writers=draft is not None,
    )
    console.print(OPTIONAL_FEATURES)
    return rc


def models_command_hint() -> str:
    """The exact command that changes published models: a document mounted into the container, and
    its keys on standard input from a file only you can read (docs/operations.md)."""
    return (
        'docker compose run --rm -T -v "$PWD/models.yaml:/tmp/models.yaml:ro" dlightrag-api '
        "dlightrag-models apply /tmp/models.yaml < keys.json"
    )


def run_change_models(console, prompter: Prompter, *, status: dict | None) -> bool:
    """Models and Web research are one seed. Where the database has Model Bindings a seed would be
    ignored and deleted, so this writes none and says where they change; before that it asks again
    and writes the seed again."""
    if status is None or status["state"] == "unknown":
        console.print(
            "Cannot reach the database to see whether models are published; start the stack "
            "('Start DlightRAG') and try again, or change them in Settings → Models. · "
            "无法查询模型状态，请先启动"
        )
        return False
    if status["state"] == "head":
        console.print(f"{MODELS_ELSEWHERE}\n{models_command_hint()}")
        return False
    draft = run_models_step(prompter)
    run_web_research_step(prompter, draft, optional=True)
    if not _stage_or_say(console, prompter, draft):
        return False
    try:
        _default_runner(docker_recreate_writers_command())
    except Exception as exc:  # noqa: BLE001 - the seed is staged; say how to apply it by hand
        console.print(
            f"[yellow]The seed is written, but the services could not be restarted ({exc}); run "
            "`docker compose up -d --force-recreate dlightrag-api dlightrag-mcp`.[/yellow]"
        )
    return True


def run_change_settings(console, prompter: Prompter, info: PlatformInfo) -> None:
    section = prompter.select(CHANGE_PROMPT, CHANGE_CHOICES)
    if section == SEC_BACK:
        return
    changed = False
    if section == SEC_MODELS:
        changed = run_change_models(console, prompter, status=models_status())
    elif run_parser_step(prompter, info, has_gpu=has_nvidia_gpu(), require_confirm=True):
        changed = True
    if changed:
        console.print(
            "[green]Saved.[/green] Pick 'Start DlightRAG' to (re)launch. · 已保存，选择“启动”重新运行"
        )
    else:
        console.print("No changes made. · 未做任何更改")


# Everything in the working directory but the key ring, which opens every sealed key and password,
# and a seed that waits, which holds the answers just given.
WIPE_COMMAND = (
    f"find /app/dlightrag_storage -mindepth 1 ! -name {KEYRING_FILE} ! -name {SEED_FILE} -delete"
)


def _wipe_data(console, *, runner=_default_runner) -> bool:
    console.print("Erasing ingested data… · 正在清除已导入数据…")
    try:
        _prepare_compose(say=console.print)
        runner(["uv", "run", "scripts/reset_workspace.py", "--all", "-y"])
        runner([*docker_compose_run(), "-c", WIPE_COMMAND])
    except Exception as exc:
        console.print(
            f"[yellow]Couldn't erase data automatically ({exc}); "
            f"run `uv run scripts/reset_workspace.py --all` yourself.[/yellow]"
        )
        return False
    return True


def run_start_over(console, prompter: Prompter, info: PlatformInfo) -> int | None:
    console.print(
        "[bold]Start over[/bold] — re-enter settings; nothing changes until you confirm. · "
        "[bold]重新配置[/bold]：重新输入设置，确认前不会改动"
    )
    if not prompter.confirm(START_OVER_APPLY_CONFIRM, default=False):
        console.print("No changes made. · 未做任何更改")
        return None
    status = models_status()
    models = status is not None and status["state"] in ("seed", "none")
    if not models:
        console.print(MODELS_KEPT_NOTE)
    # The erase comes first: the key ring and a staged seed survive it, and a seed staged below is
    # not in its way.
    if prompter.confirm(RESET_WIPE_CONFIRM, default=False):
        _wipe_data(console)
    rc = run_first_time_setup(console, prompter, info, launch=False, models=models)
    if rc != 0:
        return rc
    return _bring_up_stack(console, recreate_writers=models)


def run_home(console, prompter: Prompter, info: PlatformInfo) -> int:
    while True:
        choice = prompter.select(HOME_PROMPT, HOME_CHOICES)
        if choice == MENU_START:
            return _bring_up_stack(console)
        if choice == MENU_RESET:
            rc = run_start_over(console, prompter, info)
            if rc is not None:
                return rc
        elif choice == MENU_CHANGE:
            run_change_settings(console, prompter, info)
        elif choice == MENU_SHOW:
            try:
                summary = read_config_summary(CONFIG_PATH, ENV_PATH, models_status())
            except ValueError as exc:
                console.print(f"[red]The configuration does not load:[/red] {exc}")
                continue
            render_summary(console, summary)


def retired_settings(env_path: Path | None = None, config_path: Path | None = None) -> list[str]:
    """The settings ADR 0127 retired that .env or config.yaml still carries, by name."""
    from dlightrag.application.config.sections import retired_variable_names

    env_path = ENV_PATH if env_path is None else env_path
    config_path = CONFIG_PATH if config_path is None else config_path
    found: list[str] = []
    if env_path.exists():
        names = [
            line.split("=", 1)[0].strip()
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        ]
        found += retired_variable_names(names)
    if config_path.exists():
        data = _load_yaml12(_yaml(), config_path) or {}
        models, answer = data.get("models") or {}, data.get("answer") or {}
        found += [
            f"models.{key}" for key in ("chat", "embedding", "rerank", "catalogue") if key in models
        ]
        found += ["answer.web_sources"] if "web_sources" in answer else []
    return found


def main(prompter: Prompter | None = None) -> int:
    from rich.console import Console

    console = Console()
    console.rule("[bold]DlightRAG setup")
    console.print("[dim]Pick '✕ Quit · 退出' in any menu, or press Ctrl+C, to cancel.[/dim]")
    if prompter is None and not sys.stdin.isatty():
        console.print(
            "[red]Interactive terminal required.[/red] Run "
            "[bold]uv run prerequisite_setup.py[/bold] from a terminal."
        )
        return 2
    failed = [c for c in run_preflight() if not c.ok]
    for c in failed:
        console.print(f"[red]missing[/red] {c.name} — {c.hint}")
    if failed:
        return 1

    if retired := retired_settings():
        console.print(
            f"[red]This configuration still sets {', '.join(retired)}.[/red] Model and Web search "
            "keys and roles live in the database now: move them with one `dlightrag-models apply` "
            "document (docs/operations.md, Moving To Model Connections), then remove these. · "
            "模型与网络搜索的密钥和角色已迁入数据库，请先迁移再删除这些设置"
        )
        return 1
    prompter = prompter or _questionary_prompter()
    info = detect_platform()
    try:
        if is_configured(models_status()):
            return run_home(console, prompter, info)
        rc = run_first_time_setup(console, prompter, info)
        return 0 if rc is None else rc
    except KeyboardInterrupt, EOFError, SetupCancelled:
        console.print(
            "\n[yellow]Setup cancelled.[/yellow] Re-run any time with "
            "[bold]uv run prerequisite_setup.py[/bold]"
        )
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
