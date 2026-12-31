# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The MCP Resource tools' pinned contracts and their dispatch to one Run's host."""

import asyncio
from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError

from dlightrag.agent_modules.connections.mcp_resource_host import RunMcpResourceHost
from dlightrag.agent_modules.connections.tools import (
    MCP_LIST_RESOURCE_TEMPLATES,
    MCP_LIST_RESOURCES,
    MCP_READ_RESOURCE,
    ListInput,
    McpResourceHost,
    ReadResourceInput,
    mcp_resource_declarations,
    mcp_resource_tools,
)
from dlightrag.application.connections.models import (
    CatalogueTool,
    DispatchCredentials,
)
from dlightrag.application.connections.service import Connections
from dlightrag.engine.agent.run.bindings import ConnectionSurface, RunToolClaim
from dlightrag.engine.agent.session.plan import AgentToolPlan
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved
from tests.support.tool_helpers import tool_runtime

_NAMES = (MCP_LIST_RESOURCES, MCP_LIST_RESOURCE_TEMPLATES, MCP_READ_RESOURCE)


class _FakeHost:
    """A host that records each dispatch and answers with one prepared result."""

    def __init__(self, result: ToolResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def list_resources(
        self, *, connection: str, cursor: str | None, runtime: ToolRuntime
    ) -> ToolResult:
        self.calls.append(
            {
                "tool": "list_resources",
                "connection": connection,
                "cursor": cursor,
                "runtime": runtime,
            }
        )
        return self.result

    async def list_resource_templates(
        self, *, connection: str, cursor: str | None, runtime: ToolRuntime
    ) -> ToolResult:
        self.calls.append(
            {
                "tool": "list_resource_templates",
                "connection": connection,
                "cursor": cursor,
                "runtime": runtime,
            }
        )
        return self.result

    async def read_resource(self, *, connection: str, uri: str, runtime: ToolRuntime) -> ToolResult:
        self.calls.append(
            {"tool": "read_resource", "connection": connection, "uri": uri, "runtime": runtime}
        )
        return self.result


def _host(result: ToolResult | None = None) -> McpResourceHost:
    return _FakeHost(ToolResult.text("unused") if result is None else result)


def test_the_three_tools_are_offered_in_contract_order() -> None:
    tools = mcp_resource_tools(_host())

    assert tuple(tool.name for tool in tools) == _NAMES
    assert all(isinstance(tool, AgentTool) for tool in tools)
    assert [declaration.name for declaration in mcp_resource_declarations()] == list(_NAMES)


def test_the_listing_arguments_are_required_bounded_and_paginated() -> None:
    list_tools = mcp_resource_tools(_host())[:2]

    for tool in list_tools:
        parameters = tool.definition.parameters
        assert parameters["required"] == ["connection"]
        assert parameters["properties"]["connection"]["maxLength"] == 80
        cursor = parameters["properties"]["cursor"]
        assert cursor["default"] is None
        assert {"type": "string", "maxLength": 2048} in cursor["anyOf"]
        assert ListInput.model_fields["cursor"].default is None

    assert ListInput(connection="docs").cursor is None
    assert ListInput(connection="docs", cursor="next").cursor == "next"
    with pytest.raises(ValidationError):
        ListInput(connection="")
    with pytest.raises(ValidationError):
        ListInput(connection="c" * 81)
    with pytest.raises(ValidationError):
        ListInput(connection="docs", cursor="c" * 2049)


def test_the_read_arguments_require_a_bounded_uri() -> None:
    read = mcp_resource_tools(_host())[2]

    parameters = read.definition.parameters
    assert parameters["required"] == ["connection", "uri"]
    assert parameters["properties"]["uri"]["maxLength"] == 4096
    assert ReadResourceInput(connection="docs", uri="mcp://doc/1").uri == "mcp://doc/1"
    with pytest.raises(ValidationError):
        ReadResourceInput(connection="docs", uri="")
    with pytest.raises(ValidationError):
        ReadResourceInput(connection="docs", uri="u" * 4097)
    with pytest.raises(ValidationError):
        ReadResourceInput(connection="docs")  # type: ignore[call-arg]


def test_each_tool_replays_reads_only_and_keeps_its_declared_contract() -> None:
    tools = mcp_resource_tools(_host())

    assert [AgentToolPlan.from_tool(tool) for tool in tools] == [
        AgentToolPlan.from_tool(declaration) for declaration in mcp_resource_declarations()
    ]
    for tool in tools:
        assert tool.replay_policy == "replayable"
        assert tool.read_only is True
        assert tool.contract_version == 1


async def test_the_factory_passes_arguments_and_returns_the_host_result_unchanged() -> None:
    listed = ToolResult.text("documents", subject="docs")
    host = _FakeHost(listed)
    list_resources, list_templates, read_resource = mcp_resource_tools(host)
    runtime = tool_runtime(tool_name=MCP_LIST_RESOURCES)

    assert await list_resources.execute(ListInput(connection="docs"), runtime) is listed
    assert (
        await list_templates.execute(ListInput(connection="docs", cursor="page-2"), runtime)
        is listed
    )
    assert (
        await read_resource.execute(
            ReadResourceInput(connection="docs", uri="mcp://doc/1"), runtime
        )
        is listed
    )
    assert host.calls == [
        {
            "tool": "list_resources",
            "connection": "docs",
            "cursor": None,
            "runtime": runtime,
        },
        {
            "tool": "list_resource_templates",
            "connection": "docs",
            "cursor": "page-2",
            "runtime": runtime,
        },
        {"tool": "read_resource", "connection": "docs", "uri": "mcp://doc/1", "runtime": runtime},
    ]


async def test_a_host_failure_result_propagates_unchanged() -> None:
    failure = ToolResult.text("The server refused the read.", is_error=True)
    host = _FakeHost(failure)
    read_resource = mcp_resource_tools(host)[2]

    result = await read_resource.execute(
        ReadResourceInput(connection="docs", uri="mcp://missing"), tool_runtime()
    )

    assert result is failure
    assert result.is_error is True
    assert result.text_content == "The server refused the read."


_STOPS = [RunCancellationObserved(), LeaseLostError(), asyncio.CancelledError()]


class _Store:
    """The store's side of one call: it gates it, watches it, and keeps what is observed."""

    def __init__(self) -> None:
        self.observed: list[str | None] = []

    async def resource_gate(self, **_: Any) -> DispatchCredentials:
        return DispatchCredentials("c" * 32, 1, 1, "https://fixture.example/mcp", None, 0, None)

    dispatch_gate = resource_gate

    async def dispatch_alive(self, **_: Any) -> bool:
        return True

    async def wait_dispatch_change(self, timeout: float) -> None:
        await asyncio.sleep(timeout)

    async def observe_call(self, *, error: str | None, **_: Any) -> None:
        self.observed.append(error)


@pytest.mark.parametrize("stop", _STOPS, ids=lambda stop: type(stop).__name__)
@pytest.mark.parametrize("path", ["resource read", "tool call"])
async def test_a_stop_met_at_a_gate_passes_through_and_says_nothing_of_the_connection(
    path: str, stop: BaseException
) -> None:
    store = _Store()
    connections = Connections(
        store=cast(Any, store),
        mcp=cast(Any, None),
        cipher=CredentialCipher(None),
        resources=cast(Any, object()),
    )
    connections._validate_endpoint = lambda _endpoint: None  # type: ignore[method-assign]
    # The last check before the remote call, which is the one after the gate answered.
    checks_left = 2 if path == "resource read" else 3

    async def check_cancelled() -> None:
        nonlocal checks_left
        checks_left -= 1
        if not checks_left:
            raise stop

    claim = RunToolClaim("owner-1", "run-1", "worker-1", 1, check_cancelled)
    runtime = tool_runtime()

    with pytest.raises(type(stop)):
        if path == "resource read":
            await connections.list_resources(claim=claim, runtime=runtime, connection_id="c" * 32)
        else:
            tool = CatalogueTool("get", "Get", {"type": "object"}, local_name="mcp__x__get")
            await connections._dispatch(tool, claim, (), _NoArguments(), runtime)

    assert store.observed == []


class _NoArguments(BaseModel):
    pass


@pytest.mark.parametrize("stop", _STOPS[:2], ids=lambda stop: type(stop).__name__)
async def test_the_host_does_not_answer_a_stop_with_a_tool_error(stop: Exception) -> None:
    class _Operations:
        async def list_resources(self, **_: Any) -> ToolResult:
            raise stop

    host = RunMcpResourceHost(
        surface=(ConnectionSurface(connection_id="c" * 32, token="docs", label="Docs"),),
        operations=cast(Any, _Operations()),
        claim=cast(Any, None),
    )

    with pytest.raises(type(stop)):
        await host.list_resources(connection="docs", cursor=None, runtime=tool_runtime())


async def test_malformed_resource_uri_and_cursor_are_rejected_without_degrading_connection() -> (
    None
):
    from unittest.mock import AsyncMock

    from dlightrag.application.connections.models import ConnectionsError

    store = _Store()
    connections = Connections(
        store=cast(Any, store),
        mcp=cast(Any, None),
        cipher=CredentialCipher(None),
        resources=cast(Any, object()),
    )
    claim = RunToolClaim("owner-1", "run-1", "worker-1", 1, AsyncMock())
    runtime = tool_runtime()

    with pytest.raises(ConnectionsError) as uri_err:
        await connections.read_resource(
            claim=claim,
            runtime=runtime,
            connection_id="c" * 32,
            uri="mcp://doc/1\nmalicious",
        )
    assert uri_err.value.status == 422
    assert store.observed == []

    with pytest.raises(ConnectionsError) as cursor_err:
        await connections.list_resources(
            claim=claim,
            runtime=runtime,
            connection_id="c" * 32,
            cursor="x" * 2049,
        )
    assert cursor_err.value.status == 422
    assert store.observed == []


async def test_oauth_inflight_cap_is_per_owner_not_global() -> None:
    import base64
    import json
    import os

    from pydantic import SecretStr

    from dlightrag.application.connections.models import (
        ConnectionsError,
        OAuthResult,
        StoredConnection,
    )
    from dlightrag.application.connections.policy import ConnectionPolicy
    from dlightrag.engine.credential_cipher import CredentialCipher

    class _OAuthStore:
        async def read(self, owner_id: str) -> tuple[str, tuple[StoredConnection, ...]]:
            return (
                "rev-1",
                (
                    StoredConnection(
                        owner_id=owner_id,
                        connection_id="c" * 32,
                        label="Docs",
                        endpoint="https://mcp.example/mcp",
                        revision=1,
                        enabled=True,
                        activation_epoch=1,
                        generation=1,
                        authentication="oauth",
                        authorization_status="needs_authorization",
                        status="needs_authorization",
                        grant_id=None,
                        envelope=None,
                        catalogue=(),
                        catalogue_created_at=None,
                        last_error_kind=None,
                    ),
                ),
            )

        async def create_oauth_flow(self, **_kwargs: Any) -> None:
            return None

        async def oauth_redirect(self, **_kwargs: Any) -> None:
            return None

        async def renew_oauth_flow(self, **_kwargs: Any) -> bool:
            return True

        async def finish_oauth_flow(self, **_kwargs: Any) -> None:
            return None

        async def stop_notifications(self) -> None:
            return None

    class _BlockingOAuth:
        async def authorize(self, *, redirect: Any, **_kwargs: Any) -> OAuthResult:
            await redirect("https://as.example/authorize?state=s1")
            await asyncio.sleep(60)
            raise AssertionError("unreachable")

    key = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")
    cipher = CredentialCipher(SecretStr(json.dumps({"active": "k1", "keys": {"k1": key}})))
    connections = Connections(
        store=cast(Any, _OAuthStore()),
        mcp=cast(Any, None),
        oauth=cast(Any, _BlockingOAuth()),
        policy=ConnectionPolicy(),
        cipher=cipher,
    )
    callback = "https://app.example/web/oauth/connections/mcp/callback"
    try:
        for _ in range(4):
            started = await connections.begin_authorization(
                owner_id="owner-a",
                connection_id="c" * 32,
                expected_revision="rev-1",
                callback_url=callback,
            )
            assert started.authorization_url.startswith("https://as.example/authorize")

        with pytest.raises(ConnectionsError) as capped:
            await connections.begin_authorization(
                owner_id="owner-a",
                connection_id="c" * 32,
                expected_revision="rev-1",
                callback_url=callback,
            )
        assert capped.value.status == 429

        # Another owner is not blocked by owner-a's 4 in-flight flows.
        other = await connections.begin_authorization(
            owner_id="owner-b",
            connection_id="c" * 32,
            expected_revision="rev-1",
            callback_url=callback,
        )
        assert other.authorization_url.startswith("https://as.example/authorize")
    finally:
        await connections.aclose()


async def test_concurrent_begin_authorization_cannot_exceed_per_owner_cap() -> None:
    """Concurrent callers racing across store awaits still obey the per-owner cap of 4."""
    import base64
    import json
    import os

    from pydantic import SecretStr

    from dlightrag.application.connections.models import (
        AuthorizationStart,
        ConnectionsError,
        OAuthResult,
        StoredConnection,
    )
    from dlightrag.application.connections.policy import ConnectionPolicy
    from dlightrag.engine.credential_cipher import CredentialCipher

    class _SlowOAuthStore:
        async def read(self, owner_id: str) -> tuple[str, tuple[StoredConnection, ...]]:
            # Yield across the event loop so concurrent begin_authorization calls overlap.
            await asyncio.sleep(0.01)
            return (
                "rev-1",
                (
                    StoredConnection(
                        owner_id=owner_id,
                        connection_id="c" * 32,
                        label="Docs",
                        endpoint="https://mcp.example/mcp",
                        revision=1,
                        enabled=True,
                        activation_epoch=1,
                        generation=1,
                        authentication="oauth",
                        authorization_status="needs_authorization",
                        status="needs_authorization",
                        grant_id=None,
                        envelope=None,
                        catalogue=(),
                        catalogue_created_at=None,
                        last_error_kind=None,
                    ),
                ),
            )

        async def create_oauth_flow(self, **_kwargs: Any) -> None:
            await asyncio.sleep(0.01)

        async def oauth_redirect(self, **_kwargs: Any) -> None:
            return None

        async def renew_oauth_flow(self, **_kwargs: Any) -> bool:
            return True

        async def finish_oauth_flow(self, **_kwargs: Any) -> None:
            return None

        async def stop_notifications(self) -> None:
            return None

    class _BlockingOAuth:
        async def authorize(self, *, redirect: Any, **_kwargs: Any) -> OAuthResult:
            await redirect("https://as.example/authorize?state=s1")
            await asyncio.sleep(60)
            raise AssertionError("unreachable")

    key = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")
    cipher = CredentialCipher(SecretStr(json.dumps({"active": "k1", "keys": {"k1": key}})))
    connections = Connections(
        store=cast(Any, _SlowOAuthStore()),
        mcp=cast(Any, None),
        oauth=cast(Any, _BlockingOAuth()),
        policy=ConnectionPolicy(),
        cipher=cipher,
    )
    callback = "https://app.example/web/oauth/connections/mcp/callback"
    try:
        # A pre-task failure must release its reservation cleanly.
        with pytest.raises(ConnectionsError, match="revision changed"):
            await connections.begin_authorization(
                owner_id="owner-a",
                connection_id="c" * 32,
                expected_revision="stale-rev",
                callback_url=callback,
            )
        assert connections._reserved_authorizations == {}

        results = await asyncio.gather(
            *(
                connections.begin_authorization(
                    owner_id="owner-a",
                    connection_id="c" * 32,
                    expected_revision="rev-1",
                    callback_url=callback,
                )
                for _ in range(10)
            ),
            return_exceptions=True,
        )
        succeeded = [r for r in results if isinstance(r, AuthorizationStart)]
        rejected = [r for r in results if isinstance(r, ConnectionsError)]
        assert len(succeeded) == 4
        assert len(rejected) == 6
        assert all(err.status == 429 for err in rejected)
        assert len(connections._authorizations) == 4
        assert connections._reserved_authorizations == {}
    finally:
        await connections.aclose()
