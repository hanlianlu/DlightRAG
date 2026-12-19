# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical configuration contracts."""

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
    """A top-level key outside the configuration's sections is refused whichever source brings it."""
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


@pytest.mark.parametrize(
    "written",
    [
        "fcm.googleapis.com, Web.Push.Apple.com.",
        '["fcm.googleapis.com", "web.push.apple.com"]',
        "fcm.googleapis.com,,web.push.apple.com,",
    ],
)
def test_the_push_hosts_are_read_from_the_environment_as_a_comma_list_or_a_json_array(
    written: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DLIGHTRAG_NOTICES__PUSH__ENDPOINT_HOSTS", written)

    assert DlightragConfig().notices.push.endpoint_hosts == (
        "fcm.googleapis.com",
        "web.push.apple.com",
    )


@pytest.mark.parametrize("written", ["https://fcm.googleapis.com", '["fcm.googleapis.com"'])
def test_a_push_host_list_that_names_no_host_is_refused_from_the_environment(
    written: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DLIGHTRAG_NOTICES__PUSH__ENDPOINT_HOSTS", written)

    with pytest.raises(ValueError, match="(?i)endpoint_hosts|push endpoint host"):
        DlightragConfig()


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


@pytest.mark.parametrize("source", ["config.yaml", ".env", "environment"])
@pytest.mark.parametrize(
    ("path", "yaml"),
    [
        ("MODELS__NO_SUCH_SETTING", "models:\n  no_such_setting: {value}\n"),
        (
            "ANSWER__AGENT__SANDBOX__NO_SUCH__DEEP",
            "answer:\n  agent:\n    sandbox:\n      no_such:\n        deep: {value}\n",
        ),
    ],
    ids=["one level down", "several levels down"],
)
def test_an_unknown_nested_key_is_refused_naming_it_and_never_its_value(
    source: str, path: str, yaml: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setting a section does not have is refused whichever source brings it, so a removed one
    needs no refusal of its own."""
    secret = "nested-secret-value-0123"
    variable = f"DLIGHTRAG_{path}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(DlightragConfig.model_config, "env_file", None)
    load: Callable[[], object] = DlightragConfig
    match source:
        case "config.yaml":
            (tmp_path / "config.yaml").write_text(yaml.format(value=secret), encoding="utf-8")
            load = load_config
        case ".env":
            (tmp_path / ".env").write_text(f"{variable}={secret}\n", encoding="utf-8")
            load = partial(load_config, tmp_path / ".env")
        case "environment":
            monkeypatch.setenv(variable, secret)

    with pytest.raises(ValueError, match="(?i)no_such") as refused:
        load()

    assert secret not in str(refused.value)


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
