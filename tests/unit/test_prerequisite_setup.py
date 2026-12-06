# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for the prerequisite_setup.py onboarding wizard (ADR 0127, Decision 9)."""

import importlib.util
import io
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request
from email.message import Message
from types import SimpleNamespace

import pytest

from dlightrag.adapters.models_cli import summarize_bindings
from dlightrag.application.model_connections import seed
from dlightrag.application.model_connections.document import SeedDocument, parse_secrets
from dlightrag.engine import credential_cipher
from dlightrag.engine.endpoint_policy import EndpointPolicy

_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def wiz():
    spec = importlib.util.spec_from_file_location(
        "prerequisite_setup", _ROOT / "prerequisite_setup.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so dataclass/typing annotation resolution can find it.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def real_prepare_compose(wiz):
    """The wizard's own ``_prepare_compose``, taken before each test stubs it."""
    return wiz._prepare_compose


def _repository_mineru_backup_names() -> set[str]:
    return {path.name for path in _ROOT.glob(".env.mineru.bak-*")}


@pytest.fixture(autouse=True)
def _isolate_wizard_mutable_paths(wiz, tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Keep every setup-managed repository file inside the test sandbox."""
    repository_backups_before = _repository_mineru_backup_names()
    isolated_repo = tmp_path / "setup-repository"
    isolated_repo.mkdir()
    monkeypatch.setattr(wiz, "REPO_ROOT", isolated_repo)
    for name, filename in {
        "CONFIG_PATH": "config.yaml",
        "ENV_PATH": ".env",
        "ENV_EXAMPLE_PATH": ".env.example",
        "MINERU_ENV_PATH": ".env.mineru",
        "MINERU_ENV_EXAMPLE_PATH": ".env.mineru.example",
        "COMPOSE_PATH": "docker-compose.yml",
    }.items():
        monkeypatch.setattr(wiz, name, isolated_repo / filename)
    # Nothing reaches Docker or the home directory unless a test replaces these (see `events`).
    monkeypatch.setattr(wiz, "_prepare_compose", lambda **_: None)
    monkeypatch.setattr(wiz, "_default_runner", lambda cmd: pytest.fail(f"unexpected {cmd}"))
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    monkeypatch.delenv("COMPOSE_GLOBAL_SKILLS_DIR", raising=False)

    yield

    assert _repository_mineru_backup_names() == repository_backups_before


class _ScriptedPrompter:
    """Feeds pre-scripted answers to the Models step without a TTY."""

    def __init__(self, answers):
        self._a = list(answers)
        self.select_choices = []

    def select(self, message, choices):
        self.select_choices.append(list(choices))
        return self._a.pop(0)

    def text(self, message, default=""):
        value = self._a.pop(0)
        return value if value != "" else default

    def password(self, message):
        return self._a.pop(0)

    def confirm(self, message, default=False):
        return self._a.pop(0)


@pytest.fixture
def events(wiz, monkeypatch: pytest.MonkeyPatch) -> list:
    """What ran, in order: ``"prepare"`` for the compose prerequisites, then each command."""
    log: list = []
    monkeypatch.setattr(wiz, "_prepare_compose", lambda **_: log.append("prepare"))
    monkeypatch.setattr(wiz, "_default_runner", log.append)
    return log


def test_module_imports(wiz):
    assert wiz.CONFIG_PATH.name == "config.yaml"
    assert wiz.ENV_PATH.name == ".env"


def test_parser_backups_stay_in_test_sandbox(wiz, monkeypatch: pytest.MonkeyPatch):
    for path in (wiz.CONFIG_PATH, wiz.ENV_PATH, wiz.MINERU_ENV_PATH):
        path.write_text("test-only\n", encoding="utf-8")
    repository_backups_before = _repository_mineru_backup_names()
    monkeypatch.setattr(wiz, "validate_config", lambda: None)

    wiz._apply_parser_change(lambda: None)

    assert _repository_mineru_backup_names() == repository_backups_before
    assert len(list(wiz.MINERU_ENV_PATH.parent.glob(".env.mineru.bak-*"))) == 1


def test_inline_script_environment_installs_the_local_product() -> None:
    source = (_ROOT / "prerequisite_setup.py").read_text(encoding="utf-8")
    assert '# dependencies = ["dlightrag", "dlightrag-memory",' in source
    assert '# dlightrag = { path = ".", editable = true }' in source
    assert '# dlightrag-memory = { path = "packages/memory", editable = true }' in source


def test_memory_compose_healthcheck_uses_configured_database_identity() -> None:
    compose = (_ROOT / "packages/memory/compose.yaml").read_text(encoding="utf-8")
    assert 'pg_isready -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"' in compose


def test_mineru_template_lets_the_installer_derive_the_extras() -> None:
    """An active line here would override the platform derivation, so the template has
    none: copying it verbatim is safe on Apple Silicon and elsewhere alike."""
    template = (_ROOT / "packages" / "mineru" / ".env.example").read_text(encoding="utf-8")
    active = [line for line in template.splitlines() if line.startswith("MINERU_INSTALL_EXTRAS=")]
    assert active == []
    assert "# MINERU_INSTALL_EXTRAS=core,mlx" in template
    assert "# MINERU_TITLE_AIDED_MODEL=deepseek-flash" in template
    assert "# MINERU_TITLE_AIDED_MODEL=deepseek-v4.1-flash" not in template


def test_local_ci_installs_playwright_chromium() -> None:
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "frontend-browser-install: frontend-install" in makefile
    assert "npx playwright install chromium" in makefile
    assert "frontend-browser-test: frontend-browser-install" in makefile


def test_validation_reads_the_written_repo_config_from_any_cwd(
    wiz, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "config.yaml").write_text("llm:\n  invalid: true\n", encoding="utf-8")
    (repo / ".env").write_text("", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(wiz, "REPO_ROOT", repo)
    monkeypatch.setattr(wiz, "CONFIG_PATH", repo / "config.yaml")
    monkeypatch.setattr(wiz, "ENV_PATH", repo / ".env")
    monkeypatch.chdir(elsewhere)

    with pytest.raises(ValueError, match="Invalid dlightrag configuration"):
        wiz.validate_config()


# --- provider registry ------------------------------------------------------
def test_ask_model_reprompts_for_required_values(wiz):
    # Azure has no default model and demands its own URL, so every answer is required.
    prompter = _ScriptedPrompter(
        [
            "Azure OpenAI",
            "",
            "gpt-5.4",
            "",
            "https://x.openai.azure.com/v1",
            "",
            "sk-valid",
        ]
    )

    assert wiz._ask_model(prompter, wiz.PROVIDERS_LLM, "LLM") == (
        "Azure OpenAI",
        "gpt-5.4",
        "https://x.openai.azure.com/v1",
        "sk-valid",
    )


def test_ask_model_accepts_provider_default_model_and_url(wiz):
    # Empty answers mean "keep what you were shown" for a known vendor.
    prompter = _ScriptedPrompter(["DeepSeek", "", "", "sk-valid"])

    assert wiz._ask_model(prompter, wiz.PROVIDERS_LLM, "LLM") == (
        "DeepSeek",
        "deepseek-flash",
        "https://api.deepseek.com",
        "sk-valid",
    )


def test_embedding_defaults_are_first_class_models_with_known_dimensions(wiz):
    defaults = {
        name: spec.default_model for name, spec in wiz.PROVIDERS_EMBED.items() if spec.default_model
    }
    assert defaults == {
        "Voyage": "voyage-multimodal-3.5",
        "OpenAI": "text-embedding-3-large",
        "Gemini": "gemini-embedding-2",
        "Jina": "jina-embeddings-v4",
        "Cohere": "embed-v4.0",
        "Azure Cohere": "Cohere-embed-v4",
    }
    assert all(wiz.EMBED_DIMS.get(model) for model in defaults.values())


def test_tenant_specific_models_are_explicit_except_fixed_azure_cohere_offer(wiz):
    for providers in (wiz.PROVIDERS_LLM, wiz.PROVIDERS_EMBED):
        for name, spec in providers.items():
            if spec.requires_url and name != "Azure Cohere":
                assert spec.default_model == "", name
    assert wiz.PROVIDERS_EMBED["Azure Cohere"].default_model == "Cohere-embed-v4"


def test_ask_model_reprompts_for_required_custom_url(wiz):
    prompter = _ScriptedPrompter(
        ["Azure OpenAI", "gpt-5.4", "", "https://example.openai.azure.com/v1", "sk-azure"]
    )

    assert wiz._ask_model(prompter, wiz.PROVIDERS_LLM, "LLM") == (
        "Azure OpenAI",
        "gpt-5.4",
        "https://example.openai.azure.com/v1",
        "sk-azure",
    )


def test_ask_model_returns_none_for_unauthenticated_local_provider(wiz):
    # The localhost endpoint is asked about (see the localize test) and kept as typed on a no.
    prompter = _ScriptedPrompter(
        ["Other (OpenAI-compatible)", "local-model", "http://localhost:8000/v1", False, ""]
    )

    assert wiz._ask_model(prompter, wiz.PROVIDERS_LLM, "LLM") == (
        "Other (OpenAI-compatible)",
        "local-model",
        "http://localhost:8000/v1",
        None,
    )


@pytest.mark.parametrize(
    ("url", "answers", "expected"),
    [
        ("http://localhost:8000/v1", [True], "http://host.docker.internal:8000/v1"),
        ("http://127.0.0.1/v1", [True], "http://host.docker.internal/v1"),
        ("http://[::1]:1234/v1", [True], "http://host.docker.internal:1234/v1"),
        ("http://localhost:8000/v1", [False], "http://localhost:8000/v1"),
        ("https://api.example.com/v1", [], "https://api.example.com/v1"),  # not asked
    ],
)
def test_a_localhost_endpoint_is_offered_the_name_that_reaches_this_machine_from_the_container(
    wiz, url, answers, expected
):
    assert wiz._localize_endpoint(_ScriptedPrompter(answers), url) == expected


# --- config.yaml writer (parser settings only) ------------------------------
def test_write_config_rejects_explicit_yaml_1_1(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text("%YAML 1.1\n---\nanswer: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must use YAML 1.2"):
        wiz.write_config_yaml(src, parser_kind="mineru")


def test_write_config_preserves_comments_and_writes_no_models(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text(
        "# curated header comment\n"
        "corpus:\n"
        "  sidecars:\n"
        "    mineru:\n"
        "      api_mode: official  # inline note\n",
        encoding="utf-8",
    )

    wiz.write_config_yaml(src, parser_kind="mineru", mineru_api_mode="local")

    text = src.read_text(encoding="utf-8")
    assert "# curated header comment" in text
    assert "# inline note" in text
    data = wiz._yaml().load(text)
    assert data["answer"]["agent"] == {"execution_environment": "sandbox", "workspace_root": None}
    assert "models" not in data and "web_sources" not in data["answer"], "models are not here"
    from dlightrag.application.config.sections import DlightragConfig

    generated = DlightragConfig.model_validate(data)
    assert generated.answer.agent.connections.call_timeout == 60
    assert "outbound_mcp" not in generated.answer.agent.model_dump()


def test_write_config_selects_docling_and_removes_mineru(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text(
        "# parser comment\n"
        "corpus:\n"
        '  parser:\n    rules: "*:mineru-iteP"\n'
        "  sidecars:\n"
        "    mineru:\n      api_mode: local\n      language: ch\n",
        encoding="utf-8",
    )

    wiz.write_config_yaml(
        src,
        parser_kind="docling",
        docling_endpoint="https://docling.example.com",
    )

    data = wiz._yaml().load(src)
    assert "parser" not in data["corpus"]
    assert data["corpus"]["sidecars"] == {
        "docling": {
            "endpoint": "https://docling.example.com",
            "code_formula_preset": None,
        }
    }
    assert "# parser comment" in src.read_text(encoding="utf-8")


def test_write_config_clears_stale_mps_preset_for_cpu_service(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text(
        "corpus:\n"
        "  sidecars:\n"
        "    docling:\n"
        "      endpoint: http://host.docker.internal:5001\n"
        "      code_formula_preset: granite_docling\n",
        encoding="utf-8",
    )

    wiz.write_config_yaml(
        src,
        parser_kind="docling",
        docling_endpoint="https://docling.example.com",
    )

    assert wiz._yaml().load(src)["corpus"]["sidecars"]["docling"] == {
        "endpoint": "https://docling.example.com",
        "code_formula_preset": None,
    }


def test_write_config_selects_mineru_and_removes_docling(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text(
        "corpus:\n"
        '  parser:\n    rules: "*:docling-iteP"\n'
        "  sidecars:\n    docling:\n      endpoint: http://docling:5001\n",
        encoding="utf-8",
    )

    wiz.write_config_yaml(src, parser_kind="mineru", mineru_api_mode="local")

    data = wiz._yaml().load(src)
    assert "parser" not in data["corpus"]
    assert data["corpus"]["sidecars"] == {
        "mineru": {
            "api_mode": "local",
            "local_endpoint": "http://host.docker.internal:8210",
            "language": "ch",
        }
    }


def test_write_config_replaces_native_mineru_endpoint_for_compose(wiz, tmp_path):
    src = tmp_path / "config.yaml"
    src.write_text(
        "corpus:\n"
        "  sidecars:\n"
        "    mineru:\n"
        "      api_mode: local\n"
        "      local_endpoint: http://127.0.0.1:8210\n",
        encoding="utf-8",
    )

    wiz.write_config_yaml(src, parser_kind="mineru", mineru_api_mode="local")

    data = wiz._yaml().load(src)
    assert (
        data["corpus"]["sidecars"]["mineru"]["local_endpoint"] == "http://host.docker.internal:8210"
    )


# --- .env upsert -----------------------------------------------------------
def test_upsert_env_preserves_and_updates(wiz, tmp_path):
    env = tmp_path / ".env"
    env.write_text("EXISTING=keep\nREPLACED=old\n", encoding="utf-8")
    wiz.upsert_env(env, {"REPLACED": "new", "ADDED": "e"})
    lines = env.read_text(encoding="utf-8").splitlines()
    assert "EXISTING=keep" in lines
    assert "REPLACED=new" in lines
    assert "ADDED=e" in lines
    assert sum(line.startswith("REPLACED=") for line in lines) == 1


def test_upsert_env_collapses_duplicate_keys(wiz, tmp_path):
    env = tmp_path / ".env"
    env.write_text("K=stale-first\nK=stale-last\n", encoding="utf-8")

    wiz.upsert_env(env, {"K": "current"})

    assert env.read_text(encoding="utf-8").splitlines() == ["K=current"]


def test_upsert_env_creates_from_missing(wiz, tmp_path):
    env = tmp_path / ".env"
    wiz.upsert_env(env, {"K": "v"})
    assert env.read_text(encoding="utf-8").strip() == "K=v"


# --- backup ----------------------------------------------------------------
def test_backup_file_creates_timestamped_copy(wiz, tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text("x: 1\n", encoding="utf-8")
    backup = wiz.backup_file(f)
    assert backup is not None
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == "x: 1\n"
    assert backup.name.startswith("config.yaml.bak-")


def test_backup_file_missing_returns_none(wiz, tmp_path):
    assert wiz.backup_file(tmp_path / "nope.yaml") is None


def test_backup_file_keeps_only_latest(wiz, tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text("current\n", encoding="utf-8")
    # Two pre-existing older backups (older timestamps sort first).
    (tmp_path / "config.yaml.bak-20200101000000").write_text("old0\n", encoding="utf-8")
    (tmp_path / "config.yaml.bak-20200101000001").write_text("old1\n", encoding="utf-8")
    backup = wiz.backup_file(f)
    assert backup is not None
    remaining = sorted(p.name for p in tmp_path.glob("config.yaml.bak-*"))
    assert remaining == [backup.name]  # only the freshly-created backup survives
    assert backup.read_text(encoding="utf-8") == "current\n"


# --- detection + preflight --------------------------------------------------
def test_detect_platform_apple_silicon(wiz, monkeypatch):
    monkeypatch.setattr(wiz.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(wiz.platform, "machine", lambda: "arm64")
    info = wiz.detect_platform()
    assert info.os == "macos"
    assert info.arch == "arm64"
    assert info.is_wsl is False


def test_detect_platform_linux_wsl(wiz, monkeypatch, tmp_path):
    monkeypatch.setattr(wiz.platform, "system", lambda: "Linux")
    monkeypatch.setattr(wiz.platform, "machine", lambda: "x86_64")
    proc = tmp_path / "version"
    proc.write_text("Linux version 5.x microsoft-standard-WSL2", encoding="utf-8")
    monkeypatch.setattr(wiz, "_PROC_VERSION", proc)
    info = wiz.detect_platform()
    assert info.os == "linux"
    assert info.is_wsl is True


def test_has_nvidia_gpu(wiz, monkeypatch):
    monkeypatch.setattr(
        wiz.shutil,
        "which",
        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
    )
    assert wiz.has_nvidia_gpu() is True


def test_preflight_flags_missing_tool(wiz, monkeypatch):
    monkeypatch.setattr(
        wiz.shutil, "which", lambda name: None if name == "docker" else "/usr/bin/" + name
    )
    checks = wiz.run_preflight()
    docker = next(c for c in checks if c.name == "docker")
    assert docker.ok is False


# --- MinerU extras + service model ------------------------------------------
@pytest.mark.parametrize(
    "os_name,arch,gpu,expected",
    [
        ("macos", "arm64", False, "core,mlx"),
        ("linux", "x86_64", True, "core,vllm"),
        ("linux", "x86_64", False, "core"),
    ],
)
def test_select_mineru_extras(wiz, os_name, arch, gpu, expected):
    info = wiz.PlatformInfo(os=os_name, arch=arch, is_wsl=False)
    assert wiz.select_mineru_extras(info, has_gpu=gpu) == expected


@pytest.mark.parametrize(
    "os_name,is_wsl,systemd,expected",
    [
        ("macos", False, False, "launchd"),
        ("linux", False, True, "systemd-user"),
        ("linux", True, True, "systemd-user"),
        ("linux", False, False, "foreground"),
    ],
)
def test_resolve_service_model(wiz, os_name, is_wsl, systemd, expected):
    info = wiz.PlatformInfo(os=os_name, arch="x86_64", is_wsl=is_wsl)
    assert wiz.resolve_service_model(info, systemd_available=systemd) == expected


# --- MinerU config helpers --------------------------------------------------
def test_configure_mineru_official(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n", encoding="utf-8")
    env = tmp_path / ".env"
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", env)
    wiz.configure_mineru_official("tok-123")
    assert "api_mode: official" in cfg.read_text(encoding="utf-8")
    assert "DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN=tok-123" in env.read_text(
        encoding="utf-8"
    )


def test_configure_external_docling_default_uses_host_mps_service(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n",
        encoding="utf-8",
    )
    env = tmp_path / ".env"
    env.write_text("COMPOSE_PROFILES=docling\n", encoding="utf-8")
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", env)

    wiz.configure_docling("http://host.docker.internal:5001", bundled=False)

    assert wiz._yaml().load(cfg)["corpus"]["sidecars"] == {
        "docling": {
            "endpoint": "http://host.docker.internal:5001",
            "code_formula_preset": "granite_docling",
        }
    }
    assert "COMPOSE_PROFILES" not in env.read_text(encoding="utf-8")


def test_configure_mineru_local_env_writes_extras_and_title_aided(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: official\n", encoding="utf-8"
    )
    mineru_env = tmp_path / ".env.mineru"
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", mineru_env)
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")
    wiz.configure_mineru_local_env(
        "core,mlx",
        title_aided={
            "api_key": "sk",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-flash",
        },
    )
    text = mineru_env.read_text(encoding="utf-8")
    assert "MINERU_INSTALL_EXTRAS=core,mlx" in text
    assert "MINERU_TITLE_AIDED_ENABLE=true" in text
    assert "MINERU_TITLE_AIDED_MODEL=deepseek-flash" in text
    assert "api_mode: local" in cfg.read_text(encoding="utf-8")


def test_configure_mineru_local_env_disables_and_scrubs_stale_title_aided(
    wiz, tmp_path, monkeypatch
):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n", encoding="utf-8")
    mineru_env = tmp_path / ".env.mineru"
    mineru_env.write_text(
        "MINERU_INSTALL_EXTRAS=core\n"
        "MINERU_TITLE_AIDED_ENABLE=true\n"
        "MINERU_TITLE_AIDED_API_KEY=stale-secret\n"
        "MINERU_TITLE_AIDED_BASE_URL=https://stale.example\n"
        "MINERU_TITLE_AIDED_MODEL=stale-model\n"
        "MINERU_TITLE_AIDED_ENABLE_THINKING=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", mineru_env)
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")

    wiz.configure_mineru_local_env("core,mlx")

    text = mineru_env.read_text(encoding="utf-8")
    assert "MINERU_TITLE_AIDED_ENABLE=false" in text
    assert "stale-secret" not in text
    assert "stale.example" not in text
    assert "stale-model" not in text
    assert "MINERU_TITLE_AIDED_ENABLE_THINKING" not in text


@pytest.mark.parametrize(
    "service_model,expected",
    [
        (
            "launchd",
            [
                ["make", "mineru-install"],
                ["make", "mineru-title-aided"],
                ["make", "mineru-service-install"],
            ],
        ),
        (
            "systemd-user",
            [
                ["make", "mineru-install"],
                ["make", "mineru-title-aided"],
                ["make", "mineru-service-install"],
            ],
        ),
        ("foreground", [["make", "mineru-install"], ["make", "mineru-title-aided"]]),
    ],
)
def test_build_mineru_local_commands(wiz, service_model, expected):
    assert wiz.build_mineru_local_commands(service_model) == expected


# --- parser step ------------------------------------------------------------
def test_run_parser_step_mineru_official(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n", encoding="utf-8")
    env = tmp_path / ".env"
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "ENV_PATH", env)
    ran: list = []
    info = wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False)
    prompter = _ScriptedPrompter(["MinerU official cloud API", "", "tok-xyz"])
    wiz.run_parser_step(prompter, info, has_gpu=False, runner=lambda cmd: ran.append(cmd))
    assert "api_mode: official" in cfg.read_text(encoding="utf-8")
    assert ran == []


def test_run_parser_step_mineru_local_runs_commands(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: official\n", encoding="utf-8"
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", tmp_path / ".env.mineru")
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")
    monkeypatch.setattr(wiz, "systemd_user_available", lambda: False)
    ran: list = []
    info = wiz.PlatformInfo(os="macos", arch="arm64", is_wsl=False)
    prompter = _ScriptedPrompter(["MinerU local", False])
    wiz.run_parser_step(prompter, info, has_gpu=False, runner=lambda cmd: ran.append(cmd))
    assert ["make", "mineru-install"] in ran
    assert ["make", "mineru-title-aided"] in ran
    assert ["make", "mineru-service-install"] in ran
    assert "MINERU_INSTALL_EXTRAS=core,mlx" in (tmp_path / ".env.mineru").read_text(
        encoding="utf-8"
    )


def test_run_parser_step_configures_bundled_docling(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        'corpus:\n  parser:\n    rules: "*:mineru-iteP"\n  sidecars:\n    mineru:\n      api_mode: local\n',
        encoding="utf-8",
    )
    env = tmp_path / ".env"
    env.write_text("DLIGHTRAG_CORPUS__SIDECARS__MINERU__API_TOKEN=stale\n", encoding="utf-8")
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "ENV_PATH", env)
    info = wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False)

    mode = wiz.run_parser_step(
        _ScriptedPrompter(["Docling bundled (Compose)"]),
        info,
        has_gpu=False,
    )

    assert mode == "docling"
    assert wiz._yaml().load(cfg)["corpus"]["sidecars"] == {
        "docling": {
            "endpoint": "http://docling:5001",
            "code_formula_preset": None,
        }
    }
    env_text = env.read_text(encoding="utf-8")
    assert "MINERU__API_TOKEN" not in env_text
    assert "COMPOSE_PROFILES=docling" in env_text


def test_run_parser_step_configures_external_docling(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        'corpus:\n  parser:\n    rules: "*:mineru-iteP"\n  sidecars:\n    mineru:\n      api_mode: local\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    env = tmp_path / ".env"
    env.write_text("COMPOSE_PROFILES=docling\n", encoding="utf-8")
    monkeypatch.setattr(wiz, "ENV_PATH", env)
    info = wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False)

    prompter = _ScriptedPrompter(
        [
            wiz.DOCLING_EXTERNAL_CHOICE,
            "https://docling.example.com",
            wiz.DOCLING_SERVICE_DEFAULT_DEVICE_CHOICE,
        ]
    )
    mode = wiz.run_parser_step(prompter, info, has_gpu=False)

    assert prompter.select_choices[1][0] == wiz.DOCLING_MPS_DEVICE_CHOICE
    assert mode == "external"
    docling = wiz._yaml().load(cfg)["corpus"]["sidecars"]["docling"]
    assert docling["endpoint"] == "https://docling.example.com"
    assert docling["code_formula_preset"] is None
    assert "COMPOSE_PROFILES" not in env.read_text(encoding="utf-8")


def test_parser_change_rolls_back_all_files_when_validation_fails(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    env = tmp_path / ".env"
    mineru_env = tmp_path / ".env.mineru"
    originals = {
        cfg: "corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n",
        env: "KEEP=env\n",
        mineru_env: "KEEP=mineru\n",
    }
    for path, content in originals.items():
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", env)
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", mineru_env)
    monkeypatch.setattr(
        wiz,
        "validate_config",
        lambda: (_ for _ in ()).throw(ValueError("invalid parser config")),
    )

    with pytest.raises(ValueError, match="invalid parser config"):
        wiz.run_parser_step(
            _ScriptedPrompter(["Docling bundled (Compose)"]),
            wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False),
            has_gpu=False,
        )

    for path, content in originals.items():
        assert path.read_text(encoding="utf-8") == content


# --- title-aided reuse, docker bring-up -------------------------------------
def test_run_parser_step_mineru_local_title_aided(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: official\n", encoding="utf-8"
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", tmp_path / ".env.mineru")
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")
    monkeypatch.setattr(wiz, "systemd_user_available", lambda: True)
    ran: list = []
    info = wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False)
    prompter = _ScriptedPrompter(["MinerU local", True])
    creds = {
        "api_key": "sk",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
    }
    wiz.run_parser_step(
        prompter, info, has_gpu=False, llm_title_aided=creds, runner=lambda cmd: ran.append(cmd)
    )
    assert ["make", "mineru-title-aided"] in ran
    assert "MINERU_TITLE_AIDED_MODEL=deepseek-flash" in (tmp_path / ".env.mineru").read_text(
        encoding="utf-8"
    )


def test_prepare_compose_bind_sources_creates_configured_skills_directory(wiz, tmp_path):
    skills_dir = tmp_path / "operator-skills"
    env_path = tmp_path / ".env"
    env_path.write_text(f"COMPOSE_GLOBAL_SKILLS_DIR={skills_dir}\n", encoding="utf-8")

    resolved = wiz._prepare_compose_bind_sources(env_path=env_path, environment={})

    assert resolved == skills_dir
    assert skills_dir.is_dir()


def test_ensure_sandbox_api_key_generates_once_and_never_replaces(wiz, tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("OTHER=1\nDLIGHTRAG_ANSWER__AGENT__SANDBOX__API_KEY=\n", encoding="utf-8")

    assert wiz.ensure_sandbox_api_key(env_path) is True
    written = wiz._dotenv_value(env_path, wiz.SANDBOX_API_KEY_ENV)
    assert written is not None
    assert len(written) == 64
    assert "OTHER=1" in env_path.read_text(encoding="utf-8")

    assert wiz.ensure_sandbox_api_key(env_path) is False
    assert wiz._dotenv_value(env_path, wiz.SANDBOX_API_KEY_ENV) == written

    fresh = tmp_path / "fresh.env"  # no .env yet
    assert wiz.ensure_sandbox_api_key(fresh) is True
    assert wiz._dotenv_value(fresh, wiz.SANDBOX_API_KEY_ENV)


def test_postgres_password_is_kept_inherited_from_an_existing_volume_or_random(wiz, tmp_path):
    env, asked, key = tmp_path / ".env", [], wiz.POSTGRES_PASSWORD_ENV

    def volume_exists(volume):
        asked.append(volume)
        return True

    env.write_text(f"{key}=chosen\n", encoding="utf-8")
    assert wiz.ensure_postgres_password(env, volume_exists=volume_exists) is None
    assert wiz._dotenv_value(env, key) == "chosen" and asked == []

    env.write_text(f"{key}=\nKEEP=1\n", encoding="utf-8")
    note = wiz.ensure_postgres_password(env, volume_exists=volume_exists)
    assert wiz._dotenv_value(env, key) == "dlightrag" and "KEEP=1" in env.read_text("utf-8")
    assert asked == ["setup-repository_postgres_data"]
    assert note is not None and f"{key}=dlightrag" in note  # the legacy default, by name

    env.write_text("", encoding="utf-8")
    assert wiz.ensure_postgres_password(env, volume_exists=lambda volume: False) is None
    assert re.fullmatch(r"[0-9a-f]{64}", wiz._dotenv_value(env, key) or "")


def test_compose_project_name_comes_from_the_environment_then_dotenv_then_the_folder(wiz, tmp_path):
    env = tmp_path / ".env"
    env.write_text("COMPOSE_PROJECT_NAME='My Project_1'\n", encoding="utf-8")

    assert wiz.compose_project_name(env, {"COMPOSE_PROJECT_NAME": "From-Env!"}) == "from-env"
    assert wiz.compose_project_name(env, {}) == "myproject_1"
    assert wiz.compose_project_name(tmp_path / "none.env", {}) == "setup-repository"


def test_prepare_compose_makes_what_compose_refuses_to_run_without_and_is_idempotent(
    wiz, real_prepare_compose, tmp_path
):
    skills = tmp_path / "skills"
    wiz.ENV_EXAMPLE_PATH.write_text(
        f"KEEP=1\nCOMPOSE_GLOBAL_SKILLS_DIR={skills}\n", encoding="utf-8"
    )
    said: list[str] = []

    real_prepare_compose(say=said.append, volume_exists=lambda volume: False)

    env = wiz.ENV_PATH.read_text(encoding="utf-8")
    assert "KEEP=1" in env and skills.is_dir() and said == []
    for name in (wiz.SANDBOX_API_KEY_ENV, wiz.POSTGRES_PASSWORD_ENV):
        assert re.fullmatch(r"[0-9a-f]{64}", wiz._dotenv_value(wiz.ENV_PATH, name) or "")

    real_prepare_compose(say=said.append, volume_exists=lambda v: pytest.fail("password is set"))
    assert wiz.ENV_PATH.read_text(encoding="utf-8") == env


@pytest.mark.parametrize("action", ["stage", "status", "up"])
def test_every_compose_invocation_is_preceded_by_the_prerequisites(
    wiz, events, monkeypatch, action
):
    monkeypatch.setattr(wiz, "agent_browser_enabled", lambda: False)
    monkeypatch.setattr(wiz, "wait_for_readiness", lambda url: False)
    actions = {
        "stage": lambda: wiz.stage_seed(
            _draft(wiz, _minimum(wiz)), runner=lambda command, text: events.append(command)
        ),
        "status": lambda: wiz.models_status(
            runner=lambda command: events.append(command) or '{"state": "none"}'
        ),
        "up": lambda: wiz._bring_up_stack(_NullConsole()),
    }

    actions[action]()

    first_compose = next(i for i, event in enumerate(events) if event[:2] == ["docker", "compose"])
    assert events.count("prepare") == 1 and events.index("prepare") < first_compose


def test_docker_up_command(wiz):
    assert wiz.docker_up_command() == ["docker", "compose", "up", "-d"]
    assert wiz.docker_up_command(profile="docling") == [
        "docker",
        "compose",
        "--profile",
        "docling",
        "up",
        "-d",
    ]


def test_docker_recreate_writers_command(wiz):
    command = wiz.docker_recreate_writers_command()
    assert command == ["docker", "compose", "up", "-d", "--force-recreate", *wiz.WRITER_SERVICES]
    assert wiz.WRITER_SERVICES == ("dlightrag-api", "dlightrag-mcp")
    assert wiz.docker_recreate_writers_command(profile="docling")[2:4] == ["--profile", "docling"]


def test_wait_for_readiness_success(wiz):
    calls = {"n": 0}

    def probe(url):
        calls["n"] += 1
        return calls["n"] >= 2

    assert (
        wiz.wait_for_readiness("u", attempts=5, delay=0, probe=probe, sleep=lambda _: None) is True
    )


def test_wait_for_readiness_gives_up(wiz):
    assert (
        wiz.wait_for_readiness(
            "u", attempts=3, delay=0, probe=lambda url: False, sleep=lambda _: None
        )
        is False
    )


@pytest.mark.parametrize("ready", [True, False])
def test_bring_up_stack_waits_for_strict_readiness_and_reports_models_only_once_ready(
    wiz, events, monkeypatch, ready
):
    urls: list[str] = []
    monkeypatch.setattr(wiz, "wait_for_readiness", lambda url: urls.append(url) or ready)
    monkeypatch.setattr(wiz, "_report_models", lambda console: events.append("report"))

    assert wiz._bring_up_stack(_NullConsole()) == 0
    assert events == ["prepare", wiz.docker_up_command(), *(["report"] if ready else [])]
    assert urls == ["http://localhost:8100/ready"]


@pytest.mark.parametrize("profile", [None, "docling"])
def test_bring_up_stack_recreates_the_writers_before_the_ordinary_up(
    wiz, events, monkeypatch, profile
):
    monkeypatch.setattr(wiz, "wait_for_readiness", lambda url: False)

    wiz._bring_up_stack(_NullConsole(), profile=profile, recreate_writers=True)

    assert events == [
        "prepare",
        wiz.docker_recreate_writers_command(profile=profile),
        wiz.docker_up_command(profile=profile),
    ]


def test_with_quit_appends_sentinel(wiz):
    assert wiz.with_quit(["A", "B"]) == ["A", "B", wiz.QUIT_CHOICE]


def test_check_quit_passes_through_normal_answer(wiz):
    assert wiz.check_quit("A") == "A"


def test_check_quit_raises_setup_cancelled(wiz):
    with pytest.raises(wiz.SetupCancelled):
        wiz.check_quit(wiz.QUIT_CHOICE)


@pytest.mark.parametrize("kind", ["ctrl_c", "ctrl_d", "menu_quit"])
def test_main_cancel_exits_cleanly(wiz, tmp_path, monkeypatch, kind):
    """Ctrl+C, Ctrl+D, or the in-menu Quit all exit 130 with no traceback."""
    monkeypatch.setattr(wiz, "run_preflight", lambda: [])  # pretend all tools present
    cfg = tmp_path / "config.yaml"
    cfg.write_text("answer: {}\n", encoding="utf-8")
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "ENV_EXAMPLE_PATH", tmp_path / "missing")
    monkeypatch.setattr(wiz, "models_status", lambda: {"state": "none"})
    exc = {"ctrl_c": KeyboardInterrupt, "ctrl_d": EOFError, "menu_quit": wiz.SetupCancelled}[kind]

    class _Cancel(wiz.Prompter):
        def select(self, message, choices):
            raise exc

        def text(self, message, default=""):
            raise exc

        def password(self, message):
            raise exc

        def confirm(self, message, default=False):
            raise exc

    assert wiz.main(prompter=_Cancel()) == 130


def test_main_without_tty_exits_without_opening_questionary(wiz, monkeypatch):
    monkeypatch.setattr(wiz, "run_preflight", lambda: [])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        wiz,
        "_questionary_prompter",
        lambda: pytest.fail("questionary must not open without an interactive terminal"),
    )

    assert wiz.main() == 2


# --- re-run menu: detection / summary / dispatch ---------------------------
class _NullConsole:
    """A console that keeps what it was told to print, for the tests that read it."""

    def __init__(self):
        self.printed: list[str] = []

    @property
    def text(self) -> str:
        return "\n".join(self.printed)

    def print(self, *args, **kwargs):
        self.printed.extend(str(arg) for arg in args)

    def rule(self, *args, **kwargs):
        pass


def _info(wiz):
    return wiz.PlatformInfo(os="linux", arch="x86_64", is_wsl=False)


def test_read_config_summary_uses_answer_defaults_when_absent(wiz, tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n"
        "deployment:\n  workspace: default\n",
        encoding="utf-8",
    )
    env = tmp_path / ".env"
    env.write_text("", encoding="utf-8")

    s = wiz.read_config_summary(cfg, env)

    # Absent answer block falls back to attachment/image product defaults only.
    assert s["answer"]["max_attachments"] == 6
    assert s["answer"]["max_attachment_bytes"] == 100 * 1024 * 1024
    assert s["answer"]["max_total_attachment_bytes"] == 128 * 1024 * 1024
    assert s["models"] is None  # the stack was not asked


def test_home_start_brings_up_stack(wiz, monkeypatch):
    ups: list = []
    monkeypatch.setattr(wiz, "_report_models", lambda console: None)
    monkeypatch.setattr(wiz, "_default_runner", lambda cmd: ups.append(cmd))
    monkeypatch.setattr(wiz, "wait_for_readiness", lambda url, **k: True)
    prompter = _ScriptedPrompter([wiz.MENU_START])
    rc = wiz.run_home(_NullConsole(), prompter, _info(wiz))
    assert rc == 0
    assert ups == [["docker", "compose", "up", "-d"]]


def test_home_choices_prioritize_show_before_start(wiz):
    assert wiz.HOME_CHOICES == [wiz.MENU_SHOW, wiz.MENU_START, wiz.MENU_CHANGE, wiz.MENU_RESET]


def test_home_show_then_start(wiz, monkeypatch):
    shown: list = []
    monkeypatch.setattr(wiz, "models_status", lambda: {"state": "head"})
    monkeypatch.setattr(wiz, "read_config_summary", lambda c, e, models: {"models": models})
    monkeypatch.setattr(wiz, "render_summary", lambda console, s: shown.append(s))
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console: 0)
    prompter = _ScriptedPrompter([wiz.MENU_SHOW, wiz.MENU_START])
    rc = wiz.run_home(_NullConsole(), prompter, _info(wiz))
    assert rc == 0
    assert shown == [{"models": {"state": "head"}}]


def test_home_change_then_start(wiz, monkeypatch):
    changed: list = []
    monkeypatch.setattr(wiz, "run_change_settings", lambda console, p, info: changed.append(True))
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console: 0)
    prompter = _ScriptedPrompter([wiz.MENU_CHANGE, wiz.MENU_START])
    rc = wiz.run_home(_NullConsole(), prompter, _info(wiz))
    assert rc == 0
    assert changed == [True]


def test_wipe_data_keeps_the_key_ring_and_a_waiting_seed(wiz, events):
    assert wiz.WIPE_COMMAND == (
        "find /app/dlightrag_storage -mindepth 1 "
        "! -name connection-keyring.json ! -name model-seed.yaml -delete"
    )
    assert wiz._wipe_data(_NullConsole(), runner=events.append) is True

    assert events == [
        "prepare",
        ["uv", "run", "scripts/reset_workspace.py", "--all", "-y"],
        [*wiz.docker_compose_run(), "-c", wiz.WIPE_COMMAND],
    ]
    assert "-T" in events[2], "no terminal: the wizard may run without one"
    assert "connection-keyring.json" in wiz.RESET_WIPE_CONFIRM and "seed" in wiz.RESET_WIPE_CONFIRM


def test_home_reset_declined_returns_to_menu(wiz, monkeypatch):
    monkeypatch.setattr(wiz, "run_first_time_setup", lambda console, p, info, **k: None)
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console: 0)
    wiped: list = []
    monkeypatch.setattr(wiz, "_wipe_data", lambda console, **k: wiped.append(True))
    prompter = _ScriptedPrompter([wiz.MENU_RESET, False, wiz.MENU_START])
    rc = wiz.run_home(_NullConsole(), prompter, _info(wiz))
    assert rc == 0
    assert wiped == []


def test_change_parser_only(wiz, monkeypatch):
    models: list = []
    monkeypatch.setattr(wiz, "run_models_step", lambda p, **k: models.append(True))
    monkeypatch.setattr(wiz, "models_status", lambda: pytest.fail("the parser needs no database"))
    parser: list = []
    monkeypatch.setattr(wiz, "run_parser_step", lambda *a, **k: parser.append(True) or "mineru")
    wiz.run_change_settings(_NullConsole(), _ScriptedPrompter([wiz.SEC_PARSER]), _info(wiz))
    assert models == []
    assert parser == [True]


def test_change_back_does_nothing(wiz, monkeypatch):
    touched: list = []
    monkeypatch.setattr(wiz, "run_models_step", lambda p, **k: touched.append("models"))
    monkeypatch.setattr(wiz, "run_parser_step", lambda *a, **k: touched.append("parser"))
    wiz.run_change_settings(_NullConsole(), _ScriptedPrompter([wiz.SEC_BACK]), _info(wiz))
    assert touched == []


def test_parser_step_confirm_declined_skips_write(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: official\n", encoding="utf-8"
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", tmp_path / ".env.mineru")
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")
    ran: list = []
    info = wiz.PlatformInfo(os="macos", arch="arm64", is_wsl=False)
    prompter = _ScriptedPrompter(["MinerU local", False])
    applied = wiz.run_parser_step(
        prompter, info, has_gpu=False, runner=lambda c: ran.append(c), require_confirm=True
    )
    assert applied is None
    assert ran == []
    assert "api_mode: official" in cfg.read_text(encoding="utf-8")


# --- the seed the wizard drafts (ADR 0127, Decision 9) ----------------------
def _minimum(wiz, llm="DeepSeek"):
    """The answers of a Minimum run: mode, LLM (provider, model, base URL, key), embedding."""
    return [wiz.MODEL_MODE_MINIMUM, llm, "", "", "sk-llm", "Voyage", "", "", "sk-embed"]


def _custom(wiz, *rerank):
    """The answers of a Custom run with DeepSeek for the default, extract and keyword models."""
    llm = ["DeepSeek", "", "", "sk-llm"]
    return [wiz.MODEL_MODE_CUSTOM, *llm, *llm, *llm, "Voyage", "", "", "sk-embed", *rerank]


def _draft(wiz, answers):
    return wiz.run_models_step(_ScriptedPrompter(answers))


def _names(document):
    return [connection["name"] for connection in document["connections"]]


def _allow_endpoints(wiz, draft):
    """Write the ``models.endpoint_policy`` the draft's endpoints need, as the wizard does on a yes."""
    needed = wiz.required_endpoint_policy(draft.endpoints, EndpointPolicy())
    wiz.CONFIG_PATH.write_text("answer: {}\n", encoding="utf-8")
    wiz.write_config_yaml(wiz.CONFIG_PATH, endpoint_policy=needed)


def test_a_minimum_run_drafts_a_seed_the_service_accepts(wiz):
    draft = _draft(wiz, _minimum(wiz))

    document = draft.document(browser=False)

    assert document == {
        "connections": [
            {"name": "DeepSeek", "base_url": "https://api.deepseek.com"},
            {"name": "Voyage"},
        ],
        "bindings": {
            "chat": {
                "default": {
                    "connection": "DeepSeek",
                    "provider": "openai",
                    "model": "deepseek-flash",
                    "structured_output": "json_object",
                },
                "roles": {role: "inherit" for role in wiz.ROLES},
            },
            "embedding": {
                "connection": "Voyage",
                "provider": "voyage",
                "model": "voyage-multimodal-3.5",
                "dim": 1024,
            },
            "rerank": {"enabled": True, "strategy": "chat_llm_reranker", "scorer": "inherit"},
            "web": {"search": [], "extract": []},
        },
        "secrets": {"DeepSeek": ["sk-llm"], "Voyage": ["sk-embed"]},
    }
    wiz.validate_seed(document)
    keys = parse_secrets(SeedDocument.model_validate(document).secrets)
    assert [key.get_secret_value() for key in keys["DeepSeek"].keys] == ["sk-llm"]


def test_a_connection_is_one_account_at_one_endpoint(wiz):
    draft = wiz.SeedDraft()

    assert draft.connection("Exa", None, ["k1"]) == "Exa"
    assert draft.connection("Exa", None, ["k1"]) == "Exa", "the same account is one Connection"
    assert draft.connection("Exa", None, ["k2"]) == "Exa 2", "another key is another Connection"
    assert draft.connection("Local", "http://localhost:1/v1", []) == "Local"

    assert draft.keys_of("Exa") == ("k1",)
    assert draft.keys_of("Tavily") is None
    assert draft.document(browser=False)["secrets"] == {
        "Exa": ["k1"],
        "Exa 2": ["k2"],
        "Local": [wiz.KEYLESS_KEY],
    }


def test_a_chat_assignment_names_json_object_for_deepseek_only(wiz):
    draft = wiz.SeedDraft()

    deepseek = draft.chat("DeepSeek", wiz.PROVIDERS_LLM["DeepSeek"], "deepseek-flash", None, "k")
    other = draft.chat("OpenAI", wiz.PROVIDERS_LLM["OpenAI"], "gpt-x", None, "k")

    assert deepseek == {
        "connection": "DeepSeek",
        "provider": "openai",
        "model": "deepseek-flash",
        "structured_output": "json_object",
    }
    assert other == {"connection": "OpenAI", "provider": "openai", "model": "gpt-x"}


def test_a_custom_run_shares_one_connection_among_the_roles_on_one_account(wiz):
    draft = _draft(wiz, _custom(wiz, "Reuse my LLM"))

    document = draft.document(browser=False)

    assert _names(document) == ["DeepSeek", "Voyage"]
    chat = document["bindings"]["chat"]
    assigned = [chat["default"], chat["roles"]["extract"], chat["roles"]["keyword"]]
    assert {role["connection"] for role in assigned} == {"DeepSeek"}
    assert {role["structured_output"] for role in assigned} == {"json_object"}
    assert chat["roles"]["query"] == chat["roles"]["vlm"] == "inherit"
    assert document["bindings"]["rerank"] == {
        "enabled": True,
        "strategy": "chat_llm_reranker",
        "scorer": "inherit",
    }
    text = json.dumps(document)
    assert not any(word in text for word in ("temperature", "top_p", "top_k"))
    wiz.validate_seed(document)


def test_another_key_for_a_role_is_another_connection_at_the_same_vendor(wiz):
    answers = _custom(wiz, "Reuse my LLM")
    answers[8] = "sk-extract"  # the extract role's key

    document = _draft(wiz, answers).document(browser=False)

    assert _names(document) == ["DeepSeek", "DeepSeek 2", "Voyage"]
    assert document["bindings"]["chat"]["roles"]["extract"]["connection"] == "DeepSeek 2"
    assert document["secrets"]["DeepSeek 2"] == ["sk-extract"]
    wiz.validate_seed(document)


@pytest.mark.parametrize(
    ("rerank_key", "names", "connection"),
    [
        ("sk-embed", ["DeepSeek", "Voyage"], "Voyage"),
        ("sk-other", ["DeepSeek", "Voyage", "Voyage 2"], "Voyage 2"),
    ],
)
def test_a_voyage_reranker_shares_the_embedding_connection_only_with_the_same_key(
    wiz, rerank_key, names, connection
):
    document = _draft(wiz, _custom(wiz, "Voyage", "", rerank_key)).document(browser=False)

    assert _names(document) == names
    assert document["bindings"]["rerank"] == {
        "enabled": True,
        "strategy": "voyage_reranker",
        "connection": connection,
        "model": "rerank-3-lite",
    }
    wiz.validate_seed(document)


def test_azure_cohere_asks_its_endpoint_and_model_for_the_reranker(wiz):
    endpoint = "https://example.services.ai.azure.com/models"
    # The model has no default, so an empty answer is asked again.
    answers = _custom(wiz, "Azure Cohere", endpoint, "", "Cohere-rerank-v4", "sk-azure")

    document = _draft(wiz, answers).document(browser=False)

    assert {"name": "Azure Cohere", "base_url": endpoint} in document["connections"]
    assert document["secrets"]["Azure Cohere"] == ["sk-azure"]
    assert document["bindings"]["rerank"] == {
        "enabled": True,
        "strategy": "azure_cohere",
        "connection": "Azure Cohere",
        "model": "Cohere-rerank-v4",
    }
    wiz.validate_seed(document)


def test_a_keyless_endpoint_gets_the_placeholder_key_and_an_unknown_embedding_asks_its_dim(wiz):
    other = "Other (OpenAI-compatible)"
    answers = [
        wiz.MODEL_MODE_MINIMUM,
        *[other, "local-chat", "http://localhost:8000/v1", False, ""],
        *[other, "local-embed", "http://localhost:1234/v1", False, "", "768"],
    ]
    draft = _draft(wiz, answers)

    document = draft.document(browser=False)

    assert document["connections"] == [
        {"name": other, "base_url": "http://localhost:8000/v1"},
        {"name": f"{other} 2", "base_url": "http://localhost:1234/v1"},
    ]
    assert document["secrets"] == {other: [wiz.KEYLESS_KEY], f"{other} 2": [wiz.KEYLESS_KEY]}
    assert document["bindings"]["chat"]["default"] == {
        "connection": other,
        "provider": "openai",
        "model": "local-chat",
    }
    assert document["bindings"]["embedding"] == {
        "connection": f"{other} 2",
        "provider": "openai_compatible",
        "model": "local-embed",
        "dim": 768,
    }
    _allow_endpoints(wiz, draft)
    wiz.validate_seed(document)


def test_the_mineru_title_aided_variables_come_from_the_models_answer(wiz, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: official\n", encoding="utf-8"
    )
    monkeypatch.setattr(wiz, "CONFIG_PATH", cfg)
    monkeypatch.setattr(wiz, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(wiz, "MINERU_ENV_PATH", tmp_path / ".env.mineru")
    monkeypatch.setattr(wiz, "MINERU_ENV_EXAMPLE_PATH", tmp_path / "missing")
    monkeypatch.setattr(wiz, "systemd_user_available", lambda: True)
    draft = _draft(wiz, _minimum(wiz))
    assert draft.title_aided == {
        "api_key": "sk-llm",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
    }

    wiz.run_parser_step(
        _ScriptedPrompter(["MinerU local", True]),
        _info(wiz),
        has_gpu=False,
        llm_title_aided=draft.title_aided,
        runner=lambda command: None,
    )

    mineru_env = (tmp_path / ".env.mineru").read_text(encoding="utf-8")
    assert "MINERU_TITLE_AIDED_API_KEY=sk-llm" in mineru_env
    assert "MINERU_TITLE_AIDED_BASE_URL=https://api.deepseek.com" in mineru_env
    assert "MINERU_TITLE_AIDED_MODEL=deepseek-flash" in mineru_env
    assert "sk-llm" not in (tmp_path / ".env").read_text(encoding="utf-8")


# --- endpoints the deployment's policy must admit ---------------------------
def test_required_endpoint_policy_is_the_smallest_widening_the_policy_can_read(wiz):
    need, default = wiz.required_endpoint_policy, EndpointPolicy()

    assert need(["https://api.deepseek.com"], default) is None
    assert need(["http://api.example.com/v1"], default) == {
        "allow_private_hosts": [],
        "require_https": False,
    }
    # The policy matches a host name, never host:port. The container's name for this machine
    # passes the text check and is refused once resolved, so it is allowed by name.
    assert need(["http://host.docker.internal:8000/v1"], default) == {
        "allow_private_hosts": ["host.docker.internal"],
        "require_https": False,
    }
    allowed = EndpointPolicy(allow_private_hosts=("host.docker.internal",), require_https=False)
    assert need(["http://host.docker.internal:8000/v1"], allowed) is None
    kept = EndpointPolicy(allow_private_hosts=("a.internal",))
    urls = ["https://localhost:9000/v1", "https://localhost:9001/v1"]
    assert need(urls, kept) == {"allow_private_hosts": ["a.internal", "localhost"]}
    for url in ("http://localhost:8000/v1", "http://10.0.0.5:9000/v1"):
        EndpointPolicy(**need([url], default)).admit(url)


@pytest.mark.parametrize("confirm", [True, False])
def test_endpoint_policy_is_written_to_config_only_on_a_yes_and_keeps_its_comments(wiz, confirm):
    wiz.CONFIG_PATH.write_text("# keep me\nanswer: {}\n", encoding="utf-8")
    draft = wiz.SeedDraft()
    draft.connection("Local", "http://host.docker.internal:8000/v1", [])
    console = _NullConsole()

    wiz.ensure_endpoint_policy(console, _ScriptedPrompter([confirm]), draft)

    text = wiz.CONFIG_PATH.read_text(encoding="utf-8")
    assert "host.docker.internal" in console.text and "# keep me" in text
    written = wiz._yaml().load(text).get("models", {}).get("endpoint_policy")
    assert written == (
        {"allow_private_hosts": ["host.docker.internal"], "require_https": False}
        if confirm
        else None
    )


def test_validate_seed_refuses_an_endpoint_the_policy_refuses_until_config_allows_it(wiz):
    other = "Other (OpenAI-compatible)"
    url = "http://host.docker.internal:8000/v1"
    draft = _draft(wiz, [wiz.MODEL_MODE_MINIMUM, other, "m", url, "", "Voyage", "", "", "sk-e"])
    document = draft.document(browser=False)

    with pytest.raises(ValueError, match=r"Connection 'Other \(OpenAI-compatible\)'") as refused:
        wiz.validate_seed(document)
    assert "8000" not in str(refused.value)

    _allow_endpoints(wiz, draft)
    wiz.validate_seed(document)


def test_the_wizards_paths_are_the_ones_the_service_and_the_compose_file_use(wiz):
    assert (wiz.SEED_FILE, wiz.KEYRING_FILE) == (seed.SEED_FILE, credential_cipher.KEYRING_FILE)
    working_dir = wiz._yaml().load(_ROOT / "config.yaml")["deployment"]["working_dir"]
    container_dir = str(
        pathlib.PurePosixPath("/app") / working_dir
    )  # the image's working directory
    compose = (_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert wiz.SEED_CONTAINER_PATH == f"{container_dir}/{wiz.SEED_FILE}"
    assert re.search(rf"^\s*- \S+:{re.escape(container_dir)}$", compose, re.MULTILINE)


# --- Web research and the Agent Browser -------------------------------------
@pytest.mark.parametrize(
    ("answers", "search", "extract"),
    [
        (["WEB_COMMON_EXA"], ["exa", "tavily"], ["exa", "tavily"]),
        (["WEB_COMMON_TAVILY"], ["tavily", "exa"], ["tavily", "exa"]),
        (["WEB_INDEPENDENT", "WEB_TAVILY", "WEB_EXA"], ["tavily", "exa"], ["exa", "tavily"]),
    ],
    ids=["exa first", "tavily first", "independent"],
)
def test_web_research_orders_search_and_extract_as_chosen(wiz, answers, search, extract):
    draft = _draft(wiz, _minimum(wiz))
    chosen = [getattr(wiz, name) for name in answers]
    prompter = _ScriptedPrompter([wiz.WEB_BOTH, *chosen, False, "exa-key", "tavily-key"])

    assert wiz.run_web_research_step(prompter, draft, optional=False) is True

    def chain(order):
        return [{"adapter": name, "connection": name.capitalize()} for name in order]

    assert draft.bindings["web"] == {"search": chain(search), "extract": chain(extract)}
    document = draft.document(browser=False)
    assert document["secrets"]["Exa"] == ["exa-key"]
    assert document["secrets"]["Tavily"] == ["tavily-key"]
    wiz.validate_seed(document)


def test_several_keys_of_one_provider_are_one_connection_holding_the_pool(wiz):
    draft = _draft(wiz, _minimum(wiz))
    # A run holding no key is asked again; the pool is deduplicated and trimmed.
    prompter = _ScriptedPrompter([wiz.WEB_EXA, False, " ,, ", " exa-one , exa-two ,exa-one"])

    wiz.run_web_research_step(prompter, draft, optional=False)

    document = draft.document(browser=False)
    assert _names(document).count("Exa") == 1
    assert document["secrets"]["Exa"] == ["exa-one", "exa-two"]
    wiz.validate_seed(document)


@pytest.mark.parametrize(
    ("llm", "answers", "names", "connection", "keys"),
    [
        ("DeepSeek", [True], ["DeepSeek", "Voyage", "Exa"], "DeepSeek", ["sk-llm"]),
        (
            "DeepSeek",
            [False, "ds-web"],
            ["DeepSeek", "Voyage", "Exa", "DeepSeek 2"],
            "DeepSeek 2",
            ["ds-web"],
        ),
        ("OpenAI", ["ds-web"], ["OpenAI", "Voyage", "Exa", "DeepSeek"], "DeepSeek", ["ds-web"]),
    ],
    ids=["reused", "not reused", "models not on DeepSeek"],
)
def test_the_deepseek_fallback_shares_the_models_connection_or_asks_for_its_own_key(
    wiz, llm, answers, names, connection, keys
):
    draft = _draft(wiz, _minimum(wiz, llm))
    prompter = _ScriptedPrompter([wiz.WEB_EXA, True, "exa-key", *answers])

    wiz.run_web_research_step(prompter, draft, optional=False)

    document = draft.document(browser=False)
    assert _names(document) == names
    fallback = {"adapter": "deepseek", "connection": connection}
    assert draft.bindings["web"]["search"][-1] == draft.bindings["web"]["extract"][-1] == fallback
    assert document["secrets"][connection] == keys
    assert {"name": connection, "base_url": wiz.DEEPSEEK_URL} in document["connections"]
    wiz.validate_seed(document)


def test_skipping_web_research_changes_nothing_and_disabling_empties_it_without_a_fallback(wiz):
    draft = _draft(wiz, _minimum(wiz))
    skipped = _ScriptedPrompter([wiz.WEB_SKIP])

    assert wiz.run_web_research_step(skipped, draft, optional=True) is False
    assert skipped.select_choices[0][0] == wiz.WEB_SKIP
    assert draft.bindings["web"] == {"search": [], "extract": []}

    disabled = _ScriptedPrompter([wiz.WEB_DISABLE])  # any further question runs it dry
    assert wiz.run_web_research_step(disabled, draft, optional=False) is True
    assert wiz.WEB_SKIP not in disabled.select_choices[0]
    assert draft.bindings["web"] == {"search": [], "extract": []}


@pytest.mark.parametrize("web", [False, True], ids=["web skipped", "web chosen"])
def test_an_agent_browser_ends_the_extract_chain_even_where_it_was_empty(wiz, web):
    draft = _draft(wiz, _minimum(wiz))
    if web:
        prompter = _ScriptedPrompter([wiz.WEB_EXA, False, "exa-key"])
        wiz.run_web_research_step(prompter, draft, optional=False)
    plain = draft.document(browser=False)["bindings"]["web"]

    with_browser = draft.document(browser=True)

    assert {"adapter": "browser"} not in plain["extract"]
    assert with_browser["bindings"]["web"]["extract"] == [*plain["extract"], {"adapter": "browser"}]
    assert with_browser["bindings"]["web"]["search"] == plain["search"]
    wiz.validate_seed(with_browser)


_COMPOSE_BINDS = (
    "services:\n  dlightrag-api:\n    environment:\n"
    "      DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS: '[\"http://browser:9222\"]'\n"
)
_COMPOSE_NO_POOL = (
    "services:\n  dlightrag-api:\n    environment:\n"
    "      DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS: '[]'\n"
)
_COMPOSE_EMPTY_VALUE = (
    "services:\n  dlightrag-api:\n    environment:\n"
    "      DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS:\n"
)
_COMPOSE_COMMENTED = (
    "services:\n  dlightrag-api:\n    environment:\n"
    "      # DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS: '[]'\n"
)


@pytest.mark.parametrize(
    ("config", "compose", "expected"),
    [
        ("enabled", None, True),
        ("disabled", _COMPOSE_BINDS, True),
        ("unreadable", _COMPOSE_BINDS, True),
        ("disabled", _COMPOSE_COMMENTED, False),
        ("disabled", _COMPOSE_NO_POOL, False),
        ("disabled", _COMPOSE_EMPTY_VALUE, False),
        ("disabled", None, False),
    ],
)
def test_agent_browser_enabled_reads_the_effective_config_then_the_compose_file(
    wiz, monkeypatch, config, compose, expected
):
    def load(config_path, env_path):
        if config == "unreadable":
            raise ValueError("invalid config")
        browser = SimpleNamespace(enabled=config == "enabled")
        return SimpleNamespace(answer=SimpleNamespace(agent=SimpleNamespace(browser=browser)))

    monkeypatch.setattr(wiz, "_load_effective_config", load)
    if compose is not None:
        wiz.COMPOSE_PATH.write_text(compose, encoding="utf-8")

    assert wiz.agent_browser_enabled() is expected


def test_the_shipped_compose_file_binds_the_agent_browser_pool_the_wizard_looks_for(
    wiz, monkeypatch
):
    monkeypatch.setattr(wiz, "COMPOSE_PATH", _ROOT / "docker-compose.yml")
    browser = SimpleNamespace(enabled=False)
    config = SimpleNamespace(answer=SimpleNamespace(agent=SimpleNamespace(browser=browser)))
    monkeypatch.setattr(wiz, "_load_effective_config", lambda *args: config)

    assert wiz.agent_browser_enabled() is True


# --- staging the seed -------------------------------------------------------
@pytest.mark.parametrize("browser", [False, True])
def test_stage_seed_pipes_the_seed_owner_only_and_keeps_every_key_out_of_the_command(
    wiz, monkeypatch, browser
):
    monkeypatch.setattr(wiz, "agent_browser_enabled", lambda: browser)
    draft = _draft(wiz, _minimum(wiz))
    calls = []

    wiz.stage_seed(draft, runner=lambda command, text: calls.append((command, text)))

    ((command, text),) = calls
    assert wiz.SEED_CONTAINER_PATH == "/app/dlightrag_storage/model-seed.yaml"
    assert command == [
        *wiz.docker_compose_run(),
        "-c",
        f"umask 077 && cat > {wiz.SEED_CONTAINER_PATH}.tmp "
        f"&& mv {wiz.SEED_CONTAINER_PATH}.tmp {wiz.SEED_CONTAINER_PATH}",
    ]
    assert json.loads(text) == draft.document(browser=browser)
    assert ({"adapter": "browser"} in json.loads(text)["bindings"]["web"]["extract"]) is browser
    assert "sk-llm" in text and "sk-embed" in text
    assert not any("sk-" in part for part in command)


def test_an_invalid_seed_raises_before_anything_is_staged_and_never_echoes_a_key(wiz, monkeypatch):
    monkeypatch.setattr(wiz, "agent_browser_enabled", lambda: False)
    draft = _draft(wiz, _minimum(wiz))
    draft.bindings["embedding"]["connection"] = "Nowhere"
    calls = []

    with pytest.raises(ValueError, match="embedding") as refused:
        wiz.stage_seed(draft, runner=lambda command, text: calls.append(text))

    assert calls == []
    assert "sk-" not in str(refused.value)


# --- where the models are ---------------------------------------------------
def test_models_status_without_the_image_is_none_and_runs_no_compose(wiz, events):
    def runner(command):
        events.append(command)
        raise RuntimeError("No such image")

    assert wiz.models_status(runner=runner) == {"state": "none"}
    assert events == [["docker", "image", "inspect", wiz.APP_IMAGE]], "no prepare, no compose"


def test_models_status_reads_the_json_line_out_of_noisy_output(wiz):
    answer = {"state": "head", "revision": "sha256:abc", "roles": {"default": "openai · gpt"}}
    calls = []

    def runner(command):
        calls.append(command)
        if command[1] == "image":
            return ""
        return f"Container db Running\n{json.dumps(answer)}\ndone\n"

    assert wiz.models_status(runner=runner) == answer
    assert calls[1] == [*wiz.docker_compose_run("dlightrag-models"), "status"]


@pytest.mark.parametrize("output", [RuntimeError("docker is down"), "nothing but noise\n"])
def test_models_status_is_none_where_the_stack_cannot_be_asked(wiz, output):
    def runner(command):
        if command[1] == "image":
            return ""
        if isinstance(output, Exception):
            raise output
        return output

    assert wiz.models_status(runner=runner) is None


def test_is_configured_trusts_the_database_and_the_seed_over_the_env_file(wiz, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"{wiz.SANDBOX_API_KEY_ENV}=abc\n", encoding="utf-8")

    assert wiz.is_configured({"state": "head"}, tmp_path / "missing.env") is True
    assert wiz.is_configured({"state": "seed"}, tmp_path / "missing.env") is True
    assert wiz.is_configured({"state": "none"}, env) is False


@pytest.mark.parametrize("status", [None, {"state": "unknown"}])
@pytest.mark.parametrize(
    ("env", "expected"),
    [(None, False), ("", False), ("{key}=\n", False), ('{key}="abc"\n', True)],
)
def test_is_configured_falls_back_to_the_sandbox_key_where_the_stack_cannot_be_asked(
    wiz, tmp_path, status, env, expected
):
    path = tmp_path / ".env"
    if env is not None:
        path.write_text(env.format(key=wiz.SANDBOX_API_KEY_ENV), encoding="utf-8")

    assert wiz.is_configured(status, path) is expected


def test_describe_models_lists_the_source_and_each_role_and_no_key(wiz):
    roles = {"default": "openai · deepseek-flash", "embedding": "voyage · voyage-x (dim 1024)"}

    assert wiz.describe_models({"state": "head", "roles": roles}) == (
        "database\ndefault: openai · deepseek-flash\nembedding: voyage · voyage-x (dim 1024)"
    )
    assert wiz.describe_models({"state": "seed", "roles": roles}).splitlines()[0] == "pending seed"
    assert wiz.describe_models({"state": "none", "roles": None}) == "not set"
    assert wiz.describe_models({"state": "unknown"}).startswith("unknown")


def test_the_summary_shows_the_roles_of_the_seed_and_never_a_key(wiz, tmp_path):
    from rich.console import Console

    draft = _draft(wiz, _minimum(wiz))
    web = _ScriptedPrompter([wiz.WEB_EXA, False, "exa-secret"])
    wiz.run_web_research_step(web, draft, optional=False)
    roles = summarize_bindings(draft.document(browser=True)["bindings"])
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "corpus:\n  sidecars:\n    mineru:\n      api_mode: local\n"
        "deployment:\n  workspace: default\n"
        "answer:\n  generation:\n    max_attachments: 7\n    max_attachment_bytes: 3145728\n",
        encoding="utf-8",
    )
    env = tmp_path / ".env"
    env.write_text("", encoding="utf-8")
    summary = wiz.read_config_summary(cfg, env, {"state": "seed", "roles": roles})

    console = Console(record=True, width=160)
    wiz.render_summary(console, summary)

    text = console.export_text()
    for shown in (
        "pending seed",
        "default: openai · deepseek-flash",
        "embedding: voyage · voyage-multimodal-3.5 (dim 1024)",
        "rerank: chat_llm_reranker",
        "web extract: exa, browser",
        "7 max",
        "3 MiB each",
    ):
        assert shown in text
    assert not any(key in text + repr(summary) for key in ("sk-llm", "sk-embed", "exa-secret"))

    unreachable = Console(record=True, width=160)
    wiz.render_summary(unreachable, wiz.read_config_summary(cfg, env, None))
    assert "unknown" in unreachable.export_text()


# --- changing models, and the first-time flow -------------------------------
@pytest.mark.parametrize("state", ["seed", "none"])
def test_change_models_asks_again_and_rewrites_the_seed_where_no_head_exists(
    wiz, events, monkeypatch, state
):
    monkeypatch.setattr(
        wiz, "stage_seed", lambda draft: events.append(draft.document(browser=False)["secrets"])
    )
    console = _NullConsole()
    prompter = _ScriptedPrompter([*_minimum(wiz), wiz.WEB_SKIP])

    assert wiz.run_change_models(console, prompter, status={"state": state}) is True

    assert events == [
        {"DeepSeek": ["sk-llm"], "Voyage": ["sk-embed"]},
        wiz.docker_recreate_writers_command(),
    ], "the writers restart to read the seed, after it is staged"
    assert wiz.SEED_STAGED in console.text


def test_change_models_survives_a_restart_that_fails_and_says_the_command(wiz, monkeypatch):
    def refuse(command):
        raise RuntimeError("docker is down")

    monkeypatch.setattr(wiz, "stage_seed", lambda draft: None)
    monkeypatch.setattr(wiz, "_default_runner", refuse)
    console = _NullConsole()
    prompter = _ScriptedPrompter([*_minimum(wiz), wiz.WEB_SKIP])

    assert wiz.run_change_models(console, prompter, status={"state": "none"}) is True

    assert "docker is down" in console.text
    assert "docker compose up -d --force-recreate dlightrag-api dlightrag-mcp" in console.text


def test_change_models_where_a_head_exists_writes_no_seed_and_prints_the_commands(wiz, monkeypatch):
    monkeypatch.setattr(
        wiz, "stage_seed", lambda draft: pytest.fail("a seed would be deleted unread")
    )
    console, prompter = _NullConsole(), _ScriptedPrompter([])

    assert wiz.run_change_models(console, prompter, status={"state": "head"}) is False

    assert prompter.select_choices == []
    assert wiz.MODELS_ELSEWHERE in console.text
    assert wiz.models_command_hint() in console.text
    assert "dlightrag-api dlightrag-models apply /tmp/models.yaml < keys.json" in console.text


@pytest.mark.parametrize("status", [None, {"state": "unknown"}])
def test_change_models_writes_nothing_where_the_database_cannot_be_asked(wiz, monkeypatch, status):
    monkeypatch.setattr(wiz, "stage_seed", lambda draft: pytest.fail("nothing is known"))
    console, prompter = _NullConsole(), _ScriptedPrompter([])

    assert wiz.run_change_models(console, prompter, status=status) is False

    assert prompter.select_choices == []
    assert "Cannot reach the database" in console.text


def test_change_models_reports_a_seed_that_could_not_be_written_without_its_keys(wiz, monkeypatch):
    def refuse(draft):
        raise RuntimeError("docker is down")

    monkeypatch.setattr(wiz, "stage_seed", refuse)
    console = _NullConsole()
    prompter = _ScriptedPrompter([*_minimum(wiz), wiz.WEB_SKIP])

    assert wiz.run_change_models(console, prompter, status={"state": "none"}) is False

    assert "Could not write the model seed" in console.text and "docker is down" in console.text
    assert "sk-" not in console.text


@pytest.mark.parametrize(("changed", "said"), [(True, "Saved."), (False, "No changes made.")])
def test_change_settings_models_section_asks_the_stack_and_reports_what_changed(
    wiz, monkeypatch, changed, said
):
    asked = []
    monkeypatch.setattr(wiz, "models_status", lambda: {"state": "seed"})
    monkeypatch.setattr(
        wiz, "run_change_models", lambda console, p, *, status: asked.append(status) or changed
    )
    monkeypatch.setattr(wiz, "run_parser_step", lambda *a, **k: pytest.fail("not the parser"))
    console, prompter = _NullConsole(), _ScriptedPrompter([wiz.SEC_MODELS])

    wiz.run_change_settings(console, prompter, _info(wiz))

    sections = [wiz.SEC_MODELS, wiz.SEC_PARSER]
    assert prompter.select_choices == [[*sections, wiz.SEC_BACK]]
    assert asked == [{"state": "seed"}]
    assert said in console.text


@pytest.mark.parametrize(
    ("health", "said"),
    [
        ({"state": "ready", "revision": "sha256:abc"}, ["Models are set", "sha256:abc"]),
        (
            {
                "state": "seed_failed",
                "failures": [
                    {"where": "embedding", "step": "probe", "reason": "bad key sk-secret"},
                    {"where": "web.search", "step": "check", "reason": "x"},
                ],
            },
            ["embedding (probe)", "web.search (check)", "docker compose logs", "Settings → Models"],
        ),
        ({"state": "unconfigured"}, ["No models are set yet"]),
        ({"state": "unreadable"}, ["cannot read"]),
        ({"state": "sealed_unreadable"}, ["key ring"]),
        ({"state": "embedding_mismatch"}, ["rebuild its vectors"]),
        ({"state": "a_state_from_a_newer_release"}, []),
        (None, []),
    ],
)
def test_report_models_says_how_models_stand_from_health_and_never_why(wiz, health, said):
    console = _NullConsole()

    wiz._report_models(console, health=lambda: health)

    assert all(piece in console.text for piece in said)
    assert (console.text == "") is (not said)
    assert "sk-secret" not in console.text


def _health_failure(body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", 503, "down", Message(), io.BytesIO(body))


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (b'{"models": {"state": "ready"}}', {"state": "ready"}),
        (_health_failure(b'{"models": {"state": "unconfigured"}}'), {"state": "unconfigured"}),
        (OSError("refused"), None),
        (b"not json", None),
        (b'{"status": "ok"}', None),
    ],
    ids=["ok", "non-2xx body", "unreachable", "not json", "no models"],
)
def test_read_health_models_reads_the_models_object_or_nothing(
    wiz, monkeypatch: pytest.MonkeyPatch, answer, expected
):
    def urlopen(url, timeout):
        if isinstance(answer, BaseException):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    assert wiz.read_health_models() == expected


@pytest.mark.parametrize(
    ("parser_mode", "launch", "up"),
    [("mineru", True, [None]), ("docling", True, ["docling"]), ("mineru", False, [])],
)
def test_first_time_setup_runs_models_parser_web_investment_then_stages_the_seed_then_starts(
    wiz, monkeypatch, parser_mode, launch, up
):
    log, parser_calls, seeds, started = [], [], [], []

    def traced(name, step):
        def run(*args, **kwargs):
            log.append(name)
            return step(*args, **kwargs)

        return run

    def parser(prompter, info, **kwargs):
        parser_calls.append(kwargs)
        return parser_mode

    def start(console, *, profile=None, recreate_writers=False):
        started.append((profile, recreate_writers))
        return 0

    def stage(draft):
        seeds.append(draft.document(browser=False))

    monkeypatch.setattr(wiz, "run_models_step", traced("models", wiz.run_models_step))
    monkeypatch.setattr(wiz, "_ensure_env_file", traced("env", lambda: None))
    monkeypatch.setattr(wiz, "run_parser_step", traced("parser", parser))
    monkeypatch.setattr(wiz, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(wiz, "run_web_research_step", traced("web", wiz.run_web_research_step))
    answers, steps = (
        [*_minimum(wiz), wiz.WEB_EXA, False, "exa-key"],
        ["models", "env", "parser", "web"],
    )
    monkeypatch.setattr(wiz, "stage_seed", traced("stage", stage))
    monkeypatch.setattr(wiz, "_bring_up_stack", start)
    prompter = _ScriptedPrompter(answers)
    console = _NullConsole()

    assert wiz.run_first_time_setup(console, prompter, _info(wiz), launch=launch) == 0

    assert log == [*steps, "stage"]
    assert parser_calls[0]["llm_title_aided"] == {
        "api_key": "sk-llm",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
    }
    assert seeds[0]["bindings"]["web"]["search"] == [{"adapter": "exa", "connection": "Exa"}]
    assert started == [(profile, True) for profile in up], "a seed was staged: the writers restart"
    assert (wiz.OPTIONAL_FEATURES in console.text) is launch


def test_first_time_setup_without_models_asks_none_and_stages_none(wiz, monkeypatch):
    parser_calls, started = [], []
    monkeypatch.setattr(wiz, "run_models_step", lambda p: pytest.fail("the database has models"))
    monkeypatch.setattr(wiz, "stage_seed", lambda draft: pytest.fail("nothing to stage"))
    monkeypatch.setattr(wiz, "run_web_research_step", lambda *a, **k: pytest.fail("a model answer"))
    monkeypatch.setattr(wiz, "run_parser_step", lambda p, i, **kw: parser_calls.append(kw) or "x")
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console, **kw: started.append(kw) or 0)

    answers = []
    prompter = _ScriptedPrompter(answers)
    assert wiz.run_first_time_setup(_NullConsole(), prompter, _info(wiz), models=False) == 0

    assert parser_calls[0]["llm_title_aided"] is None
    assert started == [{"profile": None, "recreate_writers": False}]


def test_first_time_setup_stops_with_one_where_the_seed_cannot_be_staged(wiz, monkeypatch):
    def refuse(draft):
        raise RuntimeError("docker is down")

    monkeypatch.setattr(wiz, "_ensure_env_file", lambda: None)
    monkeypatch.setattr(wiz, "run_parser_step", lambda *a, **k: "mineru")
    monkeypatch.setattr(wiz, "stage_seed", refuse)
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda *a, **k: pytest.fail("no stack, no seed"))
    console = _NullConsole()
    prompter = _ScriptedPrompter([*_minimum(wiz), wiz.WEB_SKIP, False])

    assert wiz.run_first_time_setup(console, prompter, _info(wiz)) == 1

    assert "Could not write the model seed" in console.text and "docker is down" in console.text
    assert "sk-" not in console.text


@pytest.mark.parametrize(
    ("status", "models"),
    [
        ({"state": "head"}, False),
        ({"state": "unknown"}, False),
        (None, False),
        ({"state": "seed"}, True),
        ({"state": "none"}, True),
    ],
)
@pytest.mark.parametrize("wipe", [True, False])
def test_start_over_wipes_before_the_questions_and_asks_models_only_where_none_are_published(
    wiz, monkeypatch, status, models, wipe
):
    log = []
    monkeypatch.setattr(wiz, "models_status", lambda: log.append("status") or status)
    monkeypatch.setattr(wiz, "_wipe_data", lambda console, **kw: log.append("wipe"))
    monkeypatch.setattr(
        wiz, "run_first_time_setup", lambda console, p, info, **kw: log.append(("setup", kw)) or 0
    )
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console, **kw: log.append(("up", kw)) or 0)
    console = _NullConsole()

    assert wiz.run_start_over(console, _ScriptedPrompter([True, wipe]), _info(wiz)) == 0

    assert log == [
        "status",
        *(["wipe"] if wipe else []),
        ("setup", {"launch": False, "models": models}),
        ("up", {"recreate_writers": models}),
    ]
    assert (wiz.MODELS_KEPT_NOTE in console.text) is (not models)


@pytest.mark.parametrize(
    ("answers", "setup", "expected"), [([False], 0, None), ([True, False], 1, 1)]
)
def test_start_over_stops_where_declined_or_where_the_setup_fails(
    wiz, monkeypatch, answers, setup, expected
):
    monkeypatch.setattr(wiz, "models_status", lambda: {"state": "none"})
    monkeypatch.setattr(wiz, "run_first_time_setup", lambda console, p, info, **kw: setup)
    monkeypatch.setattr(wiz, "_wipe_data", lambda *a, **kw: pytest.fail("nothing to wipe"))
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda *a, **kw: pytest.fail("nothing to start"))

    assert wiz.run_start_over(_NullConsole(), _ScriptedPrompter(answers), _info(wiz)) == expected


# --- retired settings, and a configuration that does not load ---------------
def test_retired_settings_names_what_env_and_config_still_carry(wiz, tmp_path):
    env, cfg = tmp_path / ".env", tmp_path / "config.yaml"
    env.write_text(
        "# DLIGHTRAG_MODELS__RERANK__X=1\nDLIGHTRAG_MODELS__CHAT=\n"
        "DLIGHTRAG_ANSWER__WEB_SOURCES__EXA__API_KEYS=k\nDLIGHTRAG_MODELS__CHATTER=1\nKEEP=1\n",
        encoding="utf-8",
    )
    cfg.write_text(
        "models:\n  chat: {}\n  endpoint_policy: {}\nanswer:\n  web_sources: {}\n", encoding="utf-8"
    )

    assert wiz.retired_settings(env, cfg) == [
        "DLIGHTRAG_ANSWER__WEB_SOURCES__EXA__API_KEYS",
        "DLIGHTRAG_MODELS__CHAT",
        "models.chat",
        "answer.web_sources",
    ]

    env.write_text("KEEP=1\n", encoding="utf-8")
    cfg.write_text("models:\n  endpoint_policy: {}\n", encoding="utf-8")
    assert wiz.retired_settings(env, cfg) == []
    assert wiz.retired_settings(tmp_path / "none.env", tmp_path / "none.yaml") == []


def test_main_names_the_retired_settings_before_asking_anything(wiz, monkeypatch, capsys):
    monkeypatch.setattr(wiz, "run_preflight", lambda: [])
    monkeypatch.setattr(wiz, "models_status", lambda: pytest.fail("nothing is asked of the stack"))
    wiz.ENV_PATH.write_text("DLIGHTRAG_MODELS__CHAT=\n", encoding="utf-8")

    assert wiz.main(prompter=_ScriptedPrompter([])) == 1  # asked anything, it would run dry

    said = " ".join(capsys.readouterr().out.split())
    assert "DLIGHTRAG_MODELS__CHAT" in said and "Moving To Model Connections" in said


def test_show_settings_prints_a_configuration_that_does_not_load_instead_of_raising(
    wiz, monkeypatch
):
    monkeypatch.setattr(wiz, "models_status", lambda: None)
    monkeypatch.setattr(wiz, "_bring_up_stack", lambda console: 0)
    wiz.CONFIG_PATH.write_text("llm:\n  invalid: true\n", encoding="utf-8")
    wiz.ENV_PATH.write_text("", encoding="utf-8")
    console = _NullConsole()

    prompter = _ScriptedPrompter([wiz.MENU_SHOW, wiz.MENU_START])
    assert wiz.run_home(console, prompter, _info(wiz)) == 0

    assert "The configuration does not load" in console.text


# --- the closing list -------------------------------------------------------
def test_every_link_in_the_closing_list_resolves_to_a_heading_of_that_doc(wiz):
    links = re.findall(r"(docs/[\w-]+\.md)#([\w-]+)", wiz.OPTIONAL_FEATURES)
    assert len(links) == 7

    for doc, anchor in links:
        text = (_ROOT / doc).read_text(encoding="utf-8")
        headings = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
        slugs = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in headings}
        assert anchor in slugs, f"{doc}#{anchor}"
