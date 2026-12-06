# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical ten-section configuration contracts."""

import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.application.config.loading import load_config
from dlightrag.application.config.sections import (
    AccessControlRuleConfig,
    AccessSectionSettings,
    DeploymentSettings,
    DlightragConfig,
    PostgresSettings,
    StorageSettings,
)
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.rag.workspace.settings import (
    CorpusSettings,
    MinerUSidecarSettings,
    ParserSidecarsSettings,
)
from tests.support.settings_models import names_a_config_field

_REPO = Path(__file__).resolve().parents[2]


def test_session_notes_bounds_are_configurable_and_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory bounds ride the canonical config, with the ADR's defaults and a floor."""
    from dlightrag.application.config.sections import SessionNotesConfig

    defaults = DlightragConfig(_env_file=None)
    assert defaults.answer.agent.session_notes == SessionNotesConfig(
        max_count=64, max_bytes=256 * 1024
    )

    monkeypatch.setenv("DLIGHTRAG_ANSWER__AGENT__SESSION_NOTES__MAX_COUNT", "8")
    monkeypatch.setenv("DLIGHTRAG_ANSWER__AGENT__SESSION_NOTES__MAX_BYTES", "4096")
    tuned = DlightragConfig(_env_file=None)
    assert tuned.answer.agent.session_notes.max_count == 8
    assert tuned.answer.agent.session_notes.max_bytes == 4096

    with pytest.raises(ValidationError):
        SessionNotesConfig(max_count=0)
    with pytest.raises(ValidationError):
        SessionNotesConfig(max_bytes=16)  # below the floor: a note could never fit


def test_nested_environment_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLIGHTRAG_STORAGE__POSTGRES__HOST", "db.internal")
    monkeypatch.setenv("DLIGHTRAG_MODELS__MAX_CONCURRENCY", "4")
    monkeypatch.setenv("DLIGHTRAG_CORPUS__RETRIEVAL__TOP_K", "42")
    monkeypatch.setenv("DLIGHTRAG_CORPUS__PROMOTION__DOC_THRESHOLD", "3")
    config = DlightragConfig()
    assert config.storage.postgres.host == "db.internal"
    assert config.models.max_concurrency == 4
    assert config.corpus.retrieval.top_k == 42
    assert config.corpus.promotion.doc_threshold == 3


@pytest.mark.parametrize(
    "source", ["constructor", "config.yaml", ".env", "environment", "lowercase environment"]
)
def test_an_unknown_top_level_key_is_refused_from_every_source(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A top-level key outside the ten sections is refused whichever source brings it."""
    monkeypatch.chdir(tmp_path)
    load: Callable[[], object] = DlightragConfig
    match source:
        case "constructor":
            load = partial(DlightragConfig, unknown_setting="old")
        case "config.yaml":
            (tmp_path / "config.yaml").write_text("unknown_setting: old\n", encoding="utf-8")
        case ".env":
            (tmp_path / ".env").write_text("DLIGHTRAG_UNKNOWN_SETTING=old\n", encoding="utf-8")
            load = partial(load_config, tmp_path / ".env")
        case "environment":
            monkeypatch.setenv("DLIGHTRAG_UNKNOWN_SETTING", "old")
        case "lowercase environment":
            monkeypatch.setenv("dlightrag_unknown_setting", "old")

    with pytest.raises(ValueError, match="(?i)unknown_setting"):
        load()


def test_auxiliary_environment_is_not_misread_as_server_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DLIGHTRAG_API_URL", "https://client.example")
    monkeypatch.setenv("DLIGHTRAG_API_TOKEN", "client-token")
    monkeypatch.setenv("DLIGHTRAG_EXPORT_KEY", "k" * 40)
    monkeypatch.setenv("COMPOSE_POSTGRES_SHARED_BUFFERS", "8GB")
    monkeypatch.setenv("COMPOSE_GLOBAL_SKILLS_DIR", "/srv/operator-skills")

    assert DlightragConfig().interfaces.api.host == "127.0.0.1"

    # The operator keeps the export key in the .env the application itself starts from.
    monkeypatch.delenv("DLIGHTRAG_EXPORT_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text(f"DLIGHTRAG_EXPORT_KEY={'k' * 40}\n", encoding="utf-8")

    assert load_config(env_file).interfaces.api.host == "127.0.0.1"


@pytest.mark.parametrize(
    "shared_file", ["docker-compose.yml", "packages/memory/compose.yaml", ".env.example"]
)
def test_the_shared_env_uses_the_reserved_namespace_only_for_config_fields(
    shared_file: str,
) -> None:
    """A .env shared by Compose and the application may hold only names the application accepts.

    Compose-only inputs use COMPOSE_*; any DLIGHTRAG_* name Compose reads or sets, or the
    .env template offers, must be a configuration field, or the application refuses to
    start from that .env.
    """
    text = (_REPO / shared_file).read_text(encoding="utf-8")
    names = set(re.findall(r"\$\{?(DLIGHTRAG_[A-Z0-9_]+)", text))
    names |= set(re.findall(r"^[\s#-]*(DLIGHTRAG_[A-Z0-9_]+)[:=]", text, re.M))

    assert sorted(name for name in names if not names_a_config_field(name)) == []


def test_settings_are_deeply_immutable() -> None:
    config = DlightragConfig()
    with pytest.raises(ValidationError, match="frozen"):
        config.models.max_concurrency = 2
    settings = ModelSettings(model="x", model_kwargs={"nested": {"enabled": True}})
    with pytest.raises(TypeError):
        settings.model_kwargs["x"] = 1  # type: ignore[index]
    nested = settings.model_kwargs["nested"]
    with pytest.raises(TypeError):
        nested["enabled"] = False  # type: ignore[index]


#: The settings ADR 0127 moved into the database, and where a deployment may still be writing them.
_RETIRED_VARIABLES = (
    "DLIGHTRAG_MODELS__CHAT__DEFAULT__API_KEY",
    *(
        f"DLIGHTRAG_MODELS__CHAT__ROLES__{role}__API_KEY"
        for role in ("EXTRACT", "KEYWORD", "QUERY", "VLM")
    ),
    "DLIGHTRAG_MODELS__EMBEDDING__API_KEY",
    "DLIGHTRAG_MODELS__RERANK__API_KEY",
    *(f"DLIGHTRAG_ANSWER__WEB_SOURCES__{name}__API_KEYS" for name in ("EXA", "TAVILY", "DEEPSEEK")),
    # A whole section written as one JSON value, and the startup catalogue.
    "DLIGHTRAG_MODELS__CHAT",
    "DLIGHTRAG_MODELS__CATALOGUE",
    "DLIGHTRAG_ANSWER__WEB_SOURCES",
)


@pytest.mark.parametrize("source", [".env", "environment"])
@pytest.mark.parametrize("variable", _RETIRED_VARIABLES)
def test_a_retired_model_or_web_variable_is_refused_naming_it_and_never_its_value(
    variable: str, source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "retired-secret-value-0123"
    monkeypatch.chdir(tmp_path)
    load: Callable[[], object] = DlightragConfig
    if source == ".env":
        (tmp_path / ".env").write_text(f"{variable}={secret}\n", encoding="utf-8")
        load = partial(load_config, tmp_path / ".env")
    else:
        monkeypatch.setenv(variable, secret)

    with pytest.raises(ValueError, match="Retired DlightRAG environment variables") as refused:
        load()

    assert variable in str(refused.value)
    assert secret not in str(refused.value)


def test_only_the_retired_roots_are_named() -> None:
    from dlightrag.application.config.sections import retired_variable_names

    assert retired_variable_names(
        [
            "dlightrag_models__chat__default__api_key",
            "DLIGHTRAG_MODELS__CHATTER",
            "DLIGHTRAG_MODELS__MAX_CONCURRENCY",
        ]
    ) == ["DLIGHTRAG_MODELS__CHAT__DEFAULT__API_KEY"]


@pytest.mark.parametrize(
    ("document", "key"),
    [
        ("models:\n  chat:\n    default:\n      model: m\n", "models.chat"),
        ("models:\n  embedding:\n    dim: 8\n", "models.embedding"),
        ("models:\n  rerank:\n    enabled: false\n", "models.rerank"),
        ("models:\n  catalogue: []\n", "models.catalogue"),
        ("answer:\n  web_sources:\n    exa:\n      api_keys: [k]\n", "answer.web_sources"),
    ],
)
def test_a_retired_model_or_web_key_in_config_yaml_is_refused_naming_it(
    document: str, key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text(document, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(DlightragConfig.model_config, "env_file", None)

    with pytest.raises(ValueError, match=re.escape(key)):
        load_config()


def test_model_provider_validation_and_mutable_provider_copy() -> None:
    settings = ModelSettings(
        provider="OpenAI",  # type: ignore[arg-type]
        model="x",
        model_kwargs={"reasoning": {"enabled": True}},
    )
    assert settings.provider == "openai"
    copied = settings.model_kwargs_copy()
    copied["reasoning"]["enabled"] = False
    assert settings.model_kwargs["reasoning"]["enabled"] is True


def test_auth_validation_uses_nested_access() -> None:
    with pytest.raises(ValidationError, match="requires api_token"):
        DlightragConfig(access=AccessSectionSettings(auth_mode="simple"))
    config = DlightragConfig(access=AccessSectionSettings(auth_mode="simple", api_token="secret"))
    assert config.access.auth_mode == "simple"


def test_an_access_rule_that_names_no_action_is_refused() -> None:
    """A preset that no longer exists, or a typo, would deny its callers in silence."""
    for stale in ("reader", "editor", "commom_user", "workpsace.query", ""):
        with pytest.raises(ValidationError, match="name no preset or Action"):
            AccessControlRuleConfig(claim="iss", value="https://team.example", actions=[stale])
    # A preset, an Action, an Action namespace, and the catch-all all stay accepted.
    accepted = AccessControlRuleConfig(
        claim="iss",
        value="https://team.example",
        actions=["common_user", "admin", "workspace.query", "workspace.*", "*"],
    )
    assert accepted.actions == ["common_user", "admin", "workspace.query", "workspace.*", "*"]


def test_postgres_projection_and_reader_settings() -> None:
    from dlightrag.adapters.postgres.core._connection import pg_connection_kwargs
    from dlightrag.adapters.postgres.core._session_settings import (
        lightrag_pool_server_settings,
    )

    config = DlightragConfig(
        deployment=DeploymentSettings(service_role="reader"),
        storage=StorageSettings(
            postgres=PostgresSettings(host="db", port=5433, user="u", password="p", database="d")
        ),
    )
    assert pg_connection_kwargs(config.storage.postgres) == {
        "host": "db",
        "port": 5433,
        "user": "u",
        "password": "p",
        "database": "d",
    }
    assert lightrag_pool_server_settings(config)["default_transaction_read_only"] == "on"


def test_dump_redacts_nested_secrets() -> None:
    config = DlightragConfig(
        storage=StorageSettings(postgres=PostgresSettings(password="long-secret-value")),
        access=AccessSectionSettings(auth_mode="simple", api_token="bearer-secret-value"),
        corpus=CorpusSettings(
            sidecars=ParserSidecarsSettings(
                mineru=MinerUSidecarSettings(api_mode="official", api_token="mineru-secret-value")
            )
        ),
    )
    rendered = f"{config!r}\n{config.model_dump_json()}"
    assert "long-secret-value" not in rendered
    assert "bearer-secret-value" not in rendered
    assert "mineru-secret-value" not in rendered


def test_load_config_redacts_invalid_secret_input() -> None:
    with pytest.raises(ValueError) as caught:
        load_config(access={"unknown_secret": "do-not-echo"})
    assert "do-not-echo" not in str(caught.value)


@pytest.mark.parametrize(
    "invalid",
    [
        {"sample_rate": 1.5},
        # The endpoint is non-secret; the ingestion key rides in a header, never in the URL.
        {"otlp_endpoint": "http://user:secret@127.0.0.1:4318"},
    ],
)
def test_observability_settings_refuse_an_out_of_range_rate_and_a_credentialed_endpoint(
    invalid: dict[str, Any],
) -> None:
    from dlightrag.application.config.sections import ObservabilitySettings

    with pytest.raises(ValidationError):
        ObservabilitySettings(**invalid)
