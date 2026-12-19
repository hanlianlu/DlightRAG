# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Startup validation for the optional Agent execution environment."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from dlightrag.application.config.sections import (
    AgentBrowserConfig,
    AgentExecutionConfig,
    AgentMailboxConfig,
    DlightragConfig,
    MemoryConsolidationConfig,
)
from dlightrag.application.settings.projections import agent_browser_settings
from dlightrag.engine.agent.run.execution_settings import (
    default_local_agentspace_root,
    validate_agent_execution,
)


def test_the_memory_pass_asks_for_low_reasoning_unless_the_operator_names_another() -> None:
    assert AgentExecutionConfig().memory_consolidation.reasoning == "low"
    assert MemoryConsolidationConfig(reasoning="medium").reasoning == "medium"


@pytest.mark.parametrize("level", ["extreme", "", "LOW", None])
def test_a_memory_pass_reasoning_that_is_not_a_level_is_refused(level: object) -> None:
    with pytest.raises(ValidationError, match="reasoning"):
        MemoryConsolidationConfig.model_validate({"reasoning": level})


def test_child_concurrency_is_at_least_one() -> None:
    assert AgentExecutionConfig(child_concurrency=1).child_concurrency == 1
    with pytest.raises(ValidationError):
        AgentExecutionConfig(child_concurrency=0)


def test_disabled_ignores_workspace_root(tmp_path: Path) -> None:
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={
            "working_dir": str(tmp_path / "corpus"),
        },
        answer={
            "agent": AgentExecutionConfig(
                execution_environment="disabled", workspace_root=str(tmp_path / "ws")
            ),
        },
    )
    assert (
        validate_agent_execution(
            execution_environment=config.answer.agent.execution_environment,
            workspace_root=config.answer.agent.workspace_root,
            working_dir=config.deployment.working_dir,
        )
        is None
    )


def test_an_enabled_environment_without_a_root_uses_the_home_default(tmp_path: Path) -> None:
    resolved = validate_agent_execution(
        execution_environment="sandbox",
        workspace_root=None,
        working_dir=str(tmp_path / "corpus"),
    )
    assert resolved == default_local_agentspace_root()
    assert resolved is not None
    assert resolved.is_dir()


def test_an_enabled_environment_rejects_a_relative_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute path"):
        validate_agent_execution(
            execution_environment="sandbox",
            workspace_root="relative/workspaces",
            working_dir=str(tmp_path / "corpus"),
        )


def test_workspace_root_must_not_overlap_working_dir(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={
            "working_dir": str(corpus),
        },
        answer={
            "agent": AgentExecutionConfig(
                execution_environment="sandbox", workspace_root=str(corpus / "nested")
            ),
        },
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_agent_execution(
            execution_environment=config.answer.agent.execution_environment,
            workspace_root=config.answer.agent.workspace_root,
            working_dir=config.deployment.working_dir,
        )


def test_the_sandbox_is_the_default_and_trust_is_gone() -> None:
    """There is no mode that runs an Agent process beside the application, and no alias for one."""
    assert AgentExecutionConfig().execution_environment == "sandbox"
    with pytest.raises(ValidationError, match="execution_environment"):
        AgentExecutionConfig.model_validate({"execution_environment": "trust"})


def test_the_sandbox_section_defaults_to_one_core_two_gigabytes_and_an_hour() -> None:
    sandbox = AgentExecutionConfig().sandbox
    assert (sandbox.cpu, sandbox.memory, sandbox.ttl_seconds) == ("1", "2Gi", 3600)
    assert sandbox.image == "dlightrag:local"
    assert sandbox.storage.backend == "host"
    assert sandbox.egress_allow == ()


def test_kata_is_the_only_secure_runtime_and_gvisor_is_refused() -> None:
    """The server refuses gVisor together with a network policy, and every sandbox has one."""
    kata = AgentExecutionConfig.model_validate({"sandbox": {"secure_runtime": "kata"}}).sandbox
    assert kata.secure_runtime == "kata"
    with pytest.raises(ValidationError, match="secure_runtime"):
        AgentExecutionConfig.model_validate({"sandbox": {"secure_runtime": "gvisor"}})


def test_the_sandbox_api_key_is_a_secret_that_never_renders() -> None:
    sandbox = AgentExecutionConfig.model_validate({"sandbox": {"api_key": "s3cret-key"}}).sandbox
    assert sandbox.api_key == "s3cret-key"
    assert "s3cret-key" not in repr(sandbox)


def test_the_egress_allow_list_reads_the_environments_comma_separated_run() -> None:
    sandbox = AgentExecutionConfig.model_validate(
        {"sandbox": {"egress_allow": " PyPI.org, files.pythonhosted.org ,,pypi.org"}}
    ).sandbox
    assert sandbox.egress_allow == ("pypi.org", "files.pythonhosted.org")


@pytest.mark.parametrize("name", ["Has_Underscore", "-leading", "trailing-", "has space"])
def test_a_volume_name_the_sandbox_service_cannot_reference_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="agentspaces_volume") as refused:
        AgentExecutionConfig.model_validate({"sandbox": {"storage": {"agentspaces_volume": name}}})
    assert "project name" in str(refused.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("skills_root", "skills"),
        ("owner_skills_root", "owner_skills"),
    ],
)
def test_configured_skill_roots_must_be_absolute(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        AgentExecutionConfig.model_validate({field: value})


_POOL = {
    "endpoints": ("ws://agent-browser-1:3000/", "ws://agent-browser-2:3000/"),
    "egress_proxy": "http://agent-browser-egress:3128",
}


def test_the_agent_browser_pool_is_bound_through_the_environment_as_compose_binds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS",
        '["ws://agent-browser-1:3000/","ws://agent-browser-2:3000/"]',
    )
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__EGRESS_PROXY", "http://agent-browser-egress:3128"
    )

    browser = DlightragConfig().answer.agent.browser  # pyright: ignore[reportCallIssue]

    assert browser.endpoints == _POOL["endpoints"]
    assert browser.egress_proxy == _POOL["egress_proxy"]


@pytest.mark.parametrize(
    ("bound", "sandboxed"),
    [(None, True), ("true", True), ("false", False)],
    ids=["by-default", "on", "off"],
)
def test_chromiums_sandbox_is_on_unless_the_operator_turns_it_off_and_reaches_the_settings(
    monkeypatch: pytest.MonkeyPatch, bound: str | None, sandboxed: bool
) -> None:
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS", '["ws://agent-browser-1:3000/"]'
    )
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__EGRESS_PROXY", "http://agent-browser-egress:3128"
    )
    if bound is not None:
        monkeypatch.setenv("DLIGHTRAG_ANSWER__AGENT__BROWSER__CHROMIUM_SANDBOX", bound)

    config = DlightragConfig()  # pyright: ignore[reportCallIssue]
    settings = agent_browser_settings(config)

    assert config.answer.agent.browser.chromium_sandbox is sandboxed
    assert settings is not None and settings.chromium_sandbox is sandboxed


def test_the_headed_members_are_some_of_the_pool_and_not_all_of_it() -> None:
    from dlightrag.application.config.sections import AgentBrowserConfig

    pool = {**_POOL, "headed_endpoints": ("ws://agent-browser-2:3000/",)}
    assert AgentBrowserConfig(**pool).headed_endpoints == pool["headed_endpoints"]  # pyright: ignore[reportArgumentType]
    # A headless lease never takes a headed member, so a pool that is all headed serves none.
    with pytest.raises(ValidationError, match="must leave a member of endpoints for headless"):
        AgentBrowserConfig(**{**_POOL, "headed_endpoints": _POOL["endpoints"]})  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError, match="must also be in endpoints"):
        AgentBrowserConfig(**{**_POOL, "headed_endpoints": ("ws://elsewhere:3000/",)})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("bound", "registers"),
    [(None, True), ("true", True), ("false", False)],
    ids=["by-default", "on", "off"],
)
def test_the_agent_may_register_unless_the_operator_turns_registration_off(
    monkeypatch: pytest.MonkeyPatch, bound: str | None, registers: bool
) -> None:
    if bound is not None:
        monkeypatch.setenv("DLIGHTRAG_ANSWER__AGENT__BROWSER__ACCOUNT_REGISTRATION", bound)

    browser = DlightragConfig().answer.agent.browser  # pyright: ignore[reportCallIssue]

    assert browser.account_registration is registers


_MAILBOX = {
    "bucket": "agent-mail",
    "alias_domain": "mail.example",
    "access_key_id": "fixture-key-id",
    "secret_access_key": "fixture-secret-key",
}


def test_without_a_bucket_there_is_no_agent_mailbox() -> None:
    mailbox = AgentMailboxConfig()

    assert (mailbox.enabled, mailbox.region, mailbox.prefix) == (False, None, "mail")
    assert AgentExecutionConfig().mailbox == mailbox


def test_a_bucket_comes_with_the_domain_and_the_keys_that_read_it() -> None:
    assert AgentMailboxConfig(**_MAILBOX).enabled is True
    for missing in ("alias_domain", "access_key_id", "secret_access_key"):
        with pytest.raises(
            ValidationError,
            match="answer.agent.mailbox.bucket requires alias_domain, access_key_id and "
            "secret_access_key",
        ):
            AgentMailboxConfig(**{k: v for k, v in _MAILBOX.items() if k != missing})


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("endpoint", "https://account.r2.cloudflarestorage.com"),
        ("region", "us-east-1"),
        ("alias_domain", "mail.example"),
        ("access_key_id", "fixture-key-id"),
        ("secret_access_key", "fixture-secret-key"),
    ],
)
def test_mailbox_settings_without_a_bucket_are_refused(setting: str, value: str) -> None:
    with pytest.raises(ValidationError, match="answer.agent.mailbox settings require bucket"):
        AgentMailboxConfig(**{setting: value})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("bucket", "Agent-Mail"),
        ("bucket", "ab"),
        ("alias_domain", "localhost"),
        ("alias_domain", "Mail.Example.com"),
        ("prefix", "/mail"),
        ("prefix", "a//b"),
        ("region", "r" * 65),
        ("endpoint", "https://user:secret@account.r2.cloudflarestorage.com"),
    ],
)
def test_a_mailbox_value_outside_what_it_names_is_refused(setting: str, value: str) -> None:
    with pytest.raises(ValidationError):
        AgentMailboxConfig(**{**_MAILBOX, setting: value})  # pyright: ignore[reportArgumentType]


def test_a_blank_mailbox_variable_is_an_unset_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ENDPOINT",
        "REGION",
        "BUCKET",
        "ALIAS_DOMAIN",
        "ACCESS_KEY_ID",
        "SECRET_ACCESS_KEY",
    ):
        monkeypatch.setenv(f"DLIGHTRAG_ANSWER__AGENT__MAILBOX__{name}", "")

    mailbox = DlightragConfig().answer.agent.mailbox  # pyright: ignore[reportCallIssue]

    assert (mailbox.enabled, mailbox.endpoint, mailbox.region, mailbox.alias_domain) == (
        False,
        None,
        None,
        None,
    )


def test_the_agent_mailbox_is_bound_through_the_environment_and_its_keys_never_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = {
        **{name.upper(): value for name, value in _MAILBOX.items()},
        "ENDPOINT": "https://account.r2.cloudflarestorage.com",
        "REGION": "auto",
        "PREFIX": "inbound",
    }
    for name, value in bound.items():
        monkeypatch.setenv(f"DLIGHTRAG_ANSWER__AGENT__MAILBOX__{name}", value)

    config = DlightragConfig()  # pyright: ignore[reportCallIssue]
    mailbox = config.answer.agent.mailbox

    assert (
        mailbox.bucket,
        mailbox.alias_domain,
        mailbox.endpoint,
        mailbox.region,
        mailbox.prefix,
    ) == (
        "agent-mail",
        "mail.example",
        "https://account.r2.cloudflarestorage.com",
        "auto",
        "inbound",
    )
    rendered = f"{config!r} {config} {config.model_dump()} {mailbox!r}"
    assert "fixture-key-id" not in rendered and "fixture-secret-key" not in rendered


@pytest.mark.parametrize(
    ("bound", "action_timeout", "depth"),
    [(None, 10.0, 12), ({"ACTION_TIMEOUT_SECONDS": "30", "SNAPSHOT_DEPTH": "20"}, 30.0, 20)],
    ids=["by-default", "bound"],
)
def test_the_browser_tools_bounds_reach_the_settings_with_downloads_under_the_attachment_limit(
    monkeypatch: pytest.MonkeyPatch,
    bound: dict[str, str] | None,
    action_timeout: float,
    depth: int,
) -> None:
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__ENDPOINTS", '["ws://agent-browser-1:3000/"]'
    )
    monkeypatch.setenv(
        "DLIGHTRAG_ANSWER__AGENT__BROWSER__EGRESS_PROXY", "http://agent-browser-egress:3128"
    )
    monkeypatch.setenv("DLIGHTRAG_ANSWER__GENERATION__MAX_ATTACHMENT_BYTES", "4096")
    for name, value in (bound or {}).items():
        monkeypatch.setenv(f"DLIGHTRAG_ANSWER__AGENT__BROWSER__{name}", value)

    settings = agent_browser_settings(DlightragConfig())  # pyright: ignore[reportCallIssue]

    assert settings is not None
    assert (settings.action_timeout_seconds, settings.snapshot_depth) == (action_timeout, depth)
    assert settings.max_download_bytes == 4096


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("action_timeout_seconds", 0),
        ("action_timeout_seconds", 121),
        ("snapshot_depth", 0),
        ("snapshot_depth", 65),
    ],
)
def test_a_browser_bound_outside_its_range_is_refused_naming_the_setting(
    field: str, value: float
) -> None:
    with pytest.raises(ValidationError, match=field):
        AgentBrowserConfig.model_validate({field: value})


def test_endpoints_without_an_egress_proxy_are_refused() -> None:
    with pytest.raises(
        ValidationError, match="answer.agent.browser.endpoints require egress_proxy"
    ):
        AgentBrowserConfig(endpoints=_POOL["endpoints"])


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("endpoints", ("http://secret-host:3000/",), "ws:// or wss:// URLs with a host"),
        ("endpoints", ("ws://",), "ws:// or wss:// URLs with a host"),
        ("endpoints", ("ws://secret-host:3000/?token=1",), "query or a fragment"),
        ("endpoints", ("ws://secret-host:3000/#x",), "query or a fragment"),
        ("endpoints", ("ws://secret-host:3000/", "WS://SECRET-HOST:3000"), "must be unique"),
        ("endpoints", ("ws://secret-host:99999999/",), "must be valid URLs"),
        ("egress_proxy", "https://secret-host:3128", "http:// URL with a host"),
        ("egress_proxy", "http://secret-host:3128/path", "a host and port only"),
        ("egress_proxy", "http://", "http:// URL with a host"),
    ],
)
def test_a_malformed_pool_address_is_refused_naming_the_setting_and_never_echoing_it(
    field: str, value: object, problem: str
) -> None:
    settings = {"egress_proxy": "http://agent-browser-egress:3128", field: value}
    if field == "egress_proxy":
        settings["endpoints"] = _POOL["endpoints"]

    with pytest.raises(ValidationError, match=problem) as caught:
        AgentBrowserConfig.model_validate(settings)

    assert field in str(caught.value)
    assert "secret-host" not in str(caught.value)
